#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import struct
import sys

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config
from src.data import load_dataset
from src.labels import display_feature


OUTPUT_PATH = config.FINAL_MAIN_DIR / "Figure1_sampling_and_predictors.png"
FONT_SCALE = 1.3


def _scaled_font(size: float) -> float:
    return float(size) * FONT_SCALE


def _read_shapefile_segments(shapefile_path: Path) -> list[np.ndarray]:
    segments: list[np.ndarray] = []
    with shapefile_path.open("rb") as handle:
        if len(handle.read(100)) < 100:
            return segments
        while True:
            record_header = handle.read(8)
            if len(record_header) < 8:
                break
            _, content_words = struct.unpack(">2i", record_header)
            content = handle.read(content_words * 2)
            if len(content) < 44 or struct.unpack("<i", content[:4])[0] not in (3, 5):
                continue
            n_parts, n_points = struct.unpack("<2i", content[36:44])
            parts_end = 44 + n_parts * 4
            points_end = parts_end + n_points * 16
            if len(content) < points_end:
                continue
            parts = struct.unpack(f"<{n_parts}i", content[44:parts_end])
            points = np.frombuffer(content[parts_end:points_end], dtype="<f8").reshape(-1, 2)
            for index, start in enumerate(parts):
                end = parts[index + 1] if index + 1 < n_parts else n_points
                if end - start >= 2:
                    segments.append(points[start:end].copy())
    return segments


def _get_country_boundary_segments() -> list[np.ndarray]:
    map_dir = ROOT / "data" / "Maps"
    candidates = [
        map_dir / "110m_cultural" / "ne_110m_admin_0_countries_lakes.shp",
        map_dir / "110m_cultural" / "ne_110m_admin_0_countries.shp",
        map_dir / "110m_cultural" / "ne_110m_admin_0_boundary_lines_land.shp",
    ]
    for shapefile_path in candidates:
        if shapefile_path.exists():
            segments = _read_shapefile_segments(shapefile_path)
            if segments:
                return segments
    return []


def _draw_basemap(ax: plt.Axes, boundary_segments: list[np.ndarray]) -> None:
    for segment in boundary_segments:
        ax.plot(segment[:, 0], segment[:, 1], color="#8f948f", linewidth=0.45, alpha=0.9, zorder=0)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#fcfcfa")
    for spine in ax.spines.values():
        spine.set_visible(False)


def _format_colorbar_value(value: float) -> str:
    return f"{value:.1f}"


def _map_panel(
    ax: plt.Axes,
    metadata: pd.DataFrame,
    feature: str,
    title: str,
    boundary_segments: list[np.ndarray],
    cmap_colors: list[str],
) -> tuple[int, np.ndarray]:
    _draw_basemap(ax, boundary_segments)
    values = pd.to_numeric(metadata[feature], errors="coerce")
    valid = values.notna() & metadata["lat"].notna() & metadata["lon"].notna()
    subset = metadata.loc[valid, ["lon", "lat"]].copy()
    subset[feature] = values.loc[valid].to_numpy(dtype=float)
    if subset.empty:
        raise ValueError(f"No mappable values found for {feature}.")

    quartile_rank = subset[feature].rank(method="first")
    subset["quartile"] = pd.qcut(quartile_rank, q=4, labels=False).astype(float) + 1.0
    quartiles = subset[feature].quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_numpy(dtype=float)
    cmap = ListedColormap(cmap_colors)
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
    scatter = ax.scatter(
        subset["lon"],
        subset["lat"],
        c=subset["quartile"],
        cmap=cmap,
        norm=norm,
        s=34,
        alpha=0.94,
        edgecolors="#1f1f1f",
        linewidths=0.35,
        zorder=2,
    )
    ax.set_title(title, fontsize=_scaled_font(11), weight="semibold")
    colorbar_axis = inset_axes(ax, width="46%", height="6%", loc="lower left", borderpad=0.8)
    colorbar = plt.colorbar(scatter, cax=colorbar_axis, orientation="horizontal", ticks=[0.5, 1.5, 2.5, 3.5, 4.5])
    colorbar.ax.set_xticklabels([_format_colorbar_value(value) for value in quartiles])
    colorbar.ax.tick_params(labelsize=_scaled_font(8), length=2)
    return len(subset), quartiles


def _rank_association(x_values: pd.Series, y_values: pd.Series) -> tuple[int, float, float]:
    from scipy.stats import spearmanr

    work = pd.DataFrame({"x": pd.to_numeric(x_values, errors="coerce"), "y": pd.to_numeric(y_values, errors="coerce")}).dropna()
    if len(work) < 3 or work["x"].nunique() < 2 or work["y"].nunique() < 2:
        return len(work), float("nan"), float("nan")
    rho, p_value = spearmanr(work["x"], work["y"])
    return len(work), float(rho), float(p_value)


def _format_p_value(p_value: float) -> str:
    if np.isnan(p_value):
        return "p=NA"
    if p_value < 1e-3:
        return "p < 0.001"
    return f"p={p_value:.3f}"


def _normalize_svg(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def main() -> None:
    metadata = load_dataset()
    boundary_segments = _get_country_boundary_segments()
    plant_features = ["alpha", "dark", "compl.perc"]
    plant_labels = {
        "alpha": "Local plant richness",
        "dark": "Plant dark diversity",
        "compl.perc": "Plant community completeness (%)",
    }
    response_features = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
    response_pairs = [
        ("nlfa_16_1w5", "plfa_s16_1w5"),
        ("AMF_AMF", "nlfa_16_1w5"),
        ("AMF_AMF", "plfa_s16_1w5"),
    ]
    plant_cmap = ["#f7fcf0", "#ccebc5", "#7bccc4", "#2b8cbe"]
    response_cmap = ["#fef0d9", "#fdcc8a", "#fc8d59", "#d7301f"]

    fig, axes = plt.subplots(3, 3, figsize=(14.2, 10.2), dpi=220, gridspec_kw={"height_ratios": [0.78, 0.78, 0.92]})
    dark_count = 0
    dark_quartiles = np.array([])
    for index, feature in enumerate(plant_features):
        count, quartiles = _map_panel(
            axes[0, index],
            metadata,
            feature,
            f"{chr(65 + index)}) {plant_labels[feature]}",
            boundary_segments,
            plant_cmap,
        )
        if feature == "dark":
            dark_count, dark_quartiles = count, quartiles

    for index, feature in enumerate(response_features):
        _map_panel(
            axes[1, index],
            metadata,
            feature,
            f"{chr(68 + index)}) {display_feature(feature)}",
            boundary_segments,
            response_cmap,
        )

    for index, (x_feature, y_feature) in enumerate(response_pairs):
        ax = axes[2, index]
        work = metadata[[x_feature, y_feature]].copy()
        work[x_feature] = pd.to_numeric(work[x_feature], errors="coerce")
        work[y_feature] = pd.to_numeric(work[y_feature], errors="coerce")
        work = work.dropna(subset=[x_feature, y_feature])
        ax.scatter(work[x_feature], work[y_feature], s=18, alpha=0.58, color="#2f6f62", edgecolors="none")
        n_obs, rho, p_value = _rank_association(work[x_feature], work[y_feature])
        ax.set_title(f"{chr(71 + index)}) {display_feature(y_feature)} vs {display_feature(x_feature)}", fontsize=_scaled_font(10))
        ax.set_xlabel(display_feature(x_feature), fontsize=_scaled_font(9))
        ax.set_ylabel(display_feature(y_feature), fontsize=_scaled_font(9))
        ax.text(
            0.03,
            0.97,
            f"n={n_obs}\nSpearman ρ={rho:.2f}\n{_format_p_value(p_value)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=_scaled_font(8),
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
        ax.grid(alpha=0.16, linewidth=0.55)

    fig.subplots_adjust(left=0.04, right=0.985, top=0.975, bottom=0.04, wspace=0.22, hspace=0.045)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_PATH.with_suffix(".svg"), bbox_inches="tight")
    _normalize_svg(OUTPUT_PATH.with_suffix(".svg"))
    plt.close(fig)
    print(f"Wrote {OUTPUT_PATH}")
    print(f"Plant dark diversity sites: {dark_count}")
    print("Plant dark diversity quartiles: " + ", ".join(f"{value:.12g}" for value in dark_quartiles))


if __name__ == "__main__":
    main()
