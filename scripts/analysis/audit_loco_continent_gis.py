#!/usr/bin/env python3
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src.data import load_dataset  # noqa: E402


SHAPE_PATH = ROOT / "data" / "Maps" / "110m_cultural" / "ne_110m_admin_0_countries_lakes.shp"
DBF_PATH = SHAPE_PATH.with_suffix(".dbf")
CURRENT_ASSIGNMENTS = ROOT / "AMF_analysis_ML" / "configs" / "continent_assignments.csv"
OUTPUT_DIR = ROOT / "results" / "loco_gis_audit"

# Coordinate geography differs from 1:110m country classification for these sites.
# The 1:110m polygons omit several small islands/coastal points and label all Russia as Europe.
GEOGRAPHIC_OVERRIDES = {
    "D068N2": "Asia",  # Caucasus point; Natural Earth assigns the Russia polygon to Europe.
    "D072N2": "Europe",  # Saaremaa, Estonia; absent from the coarse polygon.
    "D091N1": "Oceania",  # Australia; absent from the coarse polygon.
    "D107N1": "Europe",  # Rhodes, Greece; absent from the coarse polygon.
    "D108N1": "Oceania",  # Australia; absent from the coarse polygon.
    "D113N2": "Africa",  # Canary Islands; geographic Africa rather than sovereign Spain/Europe.
    "D138N1": "Europe",  # Venice Lagoon, Italy; absent from the coarse polygon.
    "D143N1": "Europe",  # Swedish island/coastal point; absent from the coarse polygon.
    "D149N1": "Asia",  # Sakhalin; Natural Earth assigns the Russia polygon to Europe.
    "D163N1": "Europe",  # Denmark; absent from the coarse polygon.
    "D182N1": "Europe",  # Norway; absent from the coarse polygon.
}


def _read_dbf(path: Path) -> list[dict[str, str]]:
    with path.open("rb") as handle:
        header = handle.read(32)
        n_records = struct.unpack("<I", header[4:8])[0]
        header_length = struct.unpack("<H", header[8:10])[0]
        record_length = struct.unpack("<H", header[10:12])[0]
        fields: list[tuple[str, int]] = []
        while True:
            descriptor = handle.read(32)
            if descriptor[0] == 0x0D:
                break
            fields.append((descriptor[:11].split(b"\0", 1)[0].decode("ascii"), descriptor[16]))
        handle.seek(header_length)
        rows: list[dict[str, str]] = []
        for _ in range(n_records):
            record = handle.read(record_length)
            if not record or record[0:1] == b"*":
                continue
            position = 1
            row: dict[str, str] = {}
            for name, width in fields:
                row[name] = record[position : position + width].decode("latin1").replace("\0", "").strip()
                position += width
            rows.append(row)
    return rows


def _read_polygons(path: Path) -> list[list[np.ndarray]]:
    polygons: list[list[np.ndarray]] = []
    with path.open("rb") as handle:
        handle.read(100)
        while True:
            record_header = handle.read(8)
            if len(record_header) < 8:
                break
            _, content_words = struct.unpack(">2i", record_header)
            content = handle.read(content_words * 2)
            shape_type = struct.unpack("<i", content[:4])[0]
            if shape_type != 5:
                polygons.append([])
                continue
            n_parts, n_points = struct.unpack("<2i", content[36:44])
            parts = struct.unpack(f"<{n_parts}i", content[44 : 44 + n_parts * 4])
            points_start = 44 + n_parts * 4
            points = np.frombuffer(content[points_start : points_start + n_points * 16], dtype="<f8").reshape(-1, 2)
            polygons.append([points[start : parts[index + 1] if index + 1 < n_parts else n_points] for index, start in enumerate(parts)])
    return polygons


def _inside_ring(lon: float, lat: float, ring: np.ndarray) -> bool:
    x1, y1 = ring[-1]
    inside = False
    for x2, y2 in ring:
        if (y2 > lat) != (y1 > lat) and lon < (x1 - x2) * (lat - y2) / (y1 - y2) + x2:
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _country_for_point(lon: float, lat: float, records: list[dict[str, str]], polygons: list[list[np.ndarray]]) -> dict[str, str] | None:
    for record, parts in zip(records, polygons, strict=True):
        if any(_inside_ring(lon, lat, ring) for ring in parts):
            return record
    return None


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = _read_dbf(DBF_PATH)
    polygons = _read_polygons(SHAPE_PATH)
    if len(records) != len(polygons):
        raise ValueError(f"Natural Earth record/geometry count mismatch: {len(records)} != {len(polygons)}")
    metadata = load_dataset().copy()
    current = pd.read_csv(CURRENT_ASSIGNMENTS, dtype=str).set_index("sample_id")["continent"]
    rows: list[dict[str, object]] = []
    for row in metadata.itertuples(index=False):
        sample_id = str(row.SampleID_x)
        match = _country_for_point(float(row.lon), float(row.lat), records, polygons)
        country_continent = match["CONTINENT"] if match else ""
        geographic_continent = GEOGRAPHIC_OVERRIDES.get(sample_id, country_continent)
        rows.append(
            {
                "sample_id": sample_id,
                "lat": row.lat,
                "lon": row.lon,
                "country_admin": match["ADMIN"] if match else "",
                "country_iso_a3": match["ISO_A3"] if match else "",
                "natural_earth_continent": country_continent,
                "geographic_continent": geographic_continent,
                "override_applied": sample_id in GEOGRAPHIC_OVERRIDES,
                "classification_method": "documented_coordinate_override" if sample_id in GEOGRAPHIC_OVERRIDES else "natural_earth_country_polygon",
                "current_loco_continent": current.get(sample_id, ""),
            }
        )
    audit = pd.DataFrame(rows)
    audit["matches_current_loco"] = audit["geographic_continent"].eq(audit["current_loco_continent"])
    audit.to_csv(OUTPUT_DIR / "site_country_continent_assignment.csv", index=False)
    audit.loc[~audit["matches_current_loco"], :].to_csv(OUTPUT_DIR / "differences_from_current_loco.csv", index=False)
    audit["geographic_continent"].value_counts().rename_axis("continent").reset_index(name="n_model_eligible_sites").to_csv(OUTPUT_DIR / "geographic_continent_counts.csv", index=False)
    unmatched = audit["country_admin"].eq("").sum()
    print(f"Audited {len(audit)} model-eligible sites; unmatched country polygons: {unmatched}")
    print(audit["geographic_continent"].value_counts().sort_index().to_string())
    print(f"Differences from current LOCO mapping: {(~audit['matches_current_loco']).sum()}")


if __name__ == "__main__":
    main()
