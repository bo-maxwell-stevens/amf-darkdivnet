#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
import struct

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.labels import display_response  # noqa: E402
from src.utils import ensure_dir  # noqa: E402


SUPP_DIR = config.FINAL_SUPPLEMENT_DIR
TABLES_DIR = config.TABLES_DIR
MODELS_DIR = config.MODELS_ROOT
BEST_MODELS_PATH = TABLES_DIR / "best_models_by_response.csv"
METADATA_PATH = ROOT / "Output_AMF_Metadata" / "darkdivnet_amf_merged_metadata.csv"

FIGURE_RESPONSES = ["AMF_AMF", "plfa_s16_1w5", "nlfa_16_1w5"]
K_NEIGHBORS = 8
N_MORAN_PERMUTATIONS = 499


def _save_figure(fig: plt.Figure, out_path: Path, dpi: int = 300) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")


def _read_shapefile_segments(shp_path: Path) -> list[np.ndarray]:
    segments: list[np.ndarray] = []
    with shp_path.open("rb") as fh:
        header = fh.read(100)
        if len(header) < 100:
            return segments

        while True:
            record_header = fh.read(8)
            if not record_header or len(record_header) < 8:
                break

            _, content_words = struct.unpack(">2i", record_header)
            content = fh.read(content_words * 2)
            if len(content) < 44:
                continue

            shape_type = struct.unpack("<i", content[:4])[0]
            if shape_type not in (3, 5):
                continue

            num_parts, num_points = struct.unpack("<2i", content[36:44])
            parts_start = 44
            parts_end = parts_start + num_parts * 4
            points_start = parts_end
            points_end = points_start + num_points * 16
            if len(content) < points_end:
                continue

            parts = struct.unpack(f"<{num_parts}i", content[parts_start:parts_end])
            points = np.frombuffer(content[points_start:points_end], dtype="<f8").reshape(-1, 2)

            for idx, start in enumerate(parts):
                end = parts[idx + 1] if idx + 1 < num_parts else num_points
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
    for shp_path in candidates:
        if shp_path.exists():
            segments = _read_shapefile_segments(shp_path)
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


def _plot_spatial_residual_maps(panel_data: list[dict[str, object]], out_path: Path) -> None:
    boundary_segments = _get_country_boundary_segments()
    fig, axes = plt.subplots(1, len(panel_data), figsize=(15.8, 6.0), dpi=220)
    axes = np.atleast_1d(axes)

    residual_arrays = [
        np.asarray(panel["site_df"]["residual_mean"], dtype=float)
        for panel in panel_data
        if len(panel["site_df"]) > 0
    ]
    all_residuals = np.concatenate(residual_arrays) if residual_arrays else np.asarray([0.0], dtype=float)
    max_abs = float(np.nanmax(np.abs(all_residuals))) if all_residuals.size else 1.0
    max_abs = max(max_abs, 1e-6)
    norm = colors.TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
    cmap = colors.LinearSegmentedColormap.from_list(
        "residual_diverging",
        ["#2c7bb6", "#f7f7f7", "#f46d43"],
        N=256,
    )

    scatter = None
    for idx, panel in enumerate(panel_data):
        ax = axes[idx]
        _draw_basemap(ax, boundary_segments)
        site_df = panel["site_df"]
        scatter = ax.scatter(
            site_df["lon"],
            site_df["lat"],
            c=site_df["residual_mean"],
            cmap=cmap,
            norm=norm,
            s=36,
            alpha=0.92,
            edgecolors="#1f1f1f",
            linewidths=0.35,
            zorder=2,
        )
        ax.text(
            0.03,
            0.97,
            f"{chr(65 + idx)}) {panel['response_label']}\nMoran's I={panel['morans_i']:.2f}, p={panel['morans_p']:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        )
        ax.tick_params(labelsize=9)

    if scatter is not None:
        cbar = fig.colorbar(scatter, ax=axes.tolist(), fraction=0.025, pad=0.02)
        cbar.set_label("Mean residual", fontsize=11)
        cbar.ax.tick_params(labelsize=9)

    fig.subplots_adjust(left=0.03, right=0.965, top=0.97, bottom=0.04, wspace=0.05)
    _save_figure(fig, out_path)
    plt.close(fig)

def _response_label(response: str) -> str:
    return display_response(response)


def haversine_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return 6371.0088 * c


def make_spatial_weights(lat: np.ndarray, lon: np.ndarray, k_neighbors: int) -> np.ndarray:
    n_obs = len(lat)
    if n_obs < 3:
        raise ValueError("Need at least 3 observations for spatial weights")
    k_use = min(k_neighbors, n_obs - 1)
    distances = haversine_km(lat, lon)
    np.fill_diagonal(distances, np.inf)
    weights = np.zeros((n_obs, n_obs), dtype=float)
    for idx in range(n_obs):
        nbr_idx = np.argsort(distances[idx])[:k_use]
        weights[idx, nbr_idx] = 1.0
    weights = np.maximum(weights, weights.T)
    return weights


def morans_i(values: np.ndarray, weights: np.ndarray) -> float:
    centered = values - values.mean()
    denom = float(np.sum(centered**2))
    if denom <= 0:
        return float("nan")
    s0 = float(weights.sum())
    if s0 <= 0:
        return float("nan")
    numer = float(np.sum(weights * np.outer(centered, centered)))
    return float((len(values) / s0) * (numer / denom))


def morans_i_permutation_p(values: np.ndarray, weights: np.ndarray, rng: np.random.Generator, n_perm: int) -> tuple[float, float]:
    observed = morans_i(values, weights)
    if np.isnan(observed):
        return observed, float("nan")
    permuted = np.empty(n_perm, dtype=float)
    for idx in range(n_perm):
        permuted[idx] = morans_i(rng.permutation(values), weights)
    p_two_sided = (1.0 + float(np.sum(np.abs(permuted) >= abs(observed)))) / (n_perm + 1.0)
    return observed, p_two_sided


def compute_residual_panels(best_models: pd.DataFrame, meta: pd.DataFrame) -> list[dict[str, object]]:
    panels: list[dict[str, object]] = []
    rng = np.random.default_rng(config.RANDOM_SEED_BASE)

    for row in best_models.itertuples(index=False):
        pred_path = MODELS_DIR / row.experiment_id / "test_predictions_repeated.csv"
        pred = pd.read_csv(pred_path)
        site_resid = (
            pred.groupby("canonical", as_index=False)
            .agg(
                residual_mean=("residual", "mean"),
                residual_abs_mean=("residual", lambda x: float(np.mean(np.abs(x)))),
                n_test_appearances=("repeat", "count"),
            )
        )
        merged = site_resid.merge(meta[["canonical", "lat", "lon"]], on="canonical", how="inner")
        weights = make_spatial_weights(
            merged["lat"].to_numpy(dtype=float),
            merged["lon"].to_numpy(dtype=float),
            k_neighbors=K_NEIGHBORS,
        )
        moran_i, moran_p = morans_i_permutation_p(
            merged["residual_mean"].to_numpy(dtype=float),
            weights,
            rng=rng,
            n_perm=N_MORAN_PERMUTATIONS,
        )
        panels.append(
            {
                "response": row.target_col,
                "response_label": _response_label(row.target_col),
                "experiment_id": row.experiment_id,
                "predictor_set": row.predictor_set,
                "n_sites": int(len(merged)),
                "mean_abs_residual": float(merged["residual_abs_mean"].mean()),
                "mean_test_appearances": float(merged["n_test_appearances"].mean()),
                "morans_i": moran_i,
                "morans_p": moran_p,
                "site_df": merged,
            }
        )

    return sorted(panels, key=lambda item: str(item["response_label"]))


def compute_residual_diagnostics(best_models: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    panels = compute_residual_panels(best_models=best_models, meta=meta)
    rows: list[dict[str, object]] = []
    for panel in panels:
        rows.append(
            {
                "response": panel["response"],
                "response_label": panel["response_label"],
                "experiment_id": panel["experiment_id"],
                "predictor_set": panel["predictor_set"],
                "n_sites": panel["n_sites"],
                "mean_abs_residual": panel["mean_abs_residual"],
                "mean_test_appearances": panel["mean_test_appearances"],
                "morans_i": panel["morans_i"],
                "morans_p": panel["morans_p"],
            }
        )
    return pd.DataFrame(rows).sort_values("response_label").reset_index(drop=True)


def main() -> None:
    ensure_dir(SUPP_DIR)
    ensure_dir(TABLES_DIR)

    meta = pd.read_csv(METADATA_PATH)
    meta = meta[["canonical", "lat", "lon"]].copy()
    meta["lat"] = pd.to_numeric(meta["lat"], errors="coerce")
    meta["lon"] = pd.to_numeric(meta["lon"], errors="coerce")
    meta = meta.dropna(subset=["canonical", "lat", "lon"]).drop_duplicates(subset=["canonical"]).copy()

    best_models = pd.read_csv(BEST_MODELS_PATH)
    best_models = best_models[best_models["target_col"].isin(FIGURE_RESPONSES)].copy()

    panel_data = compute_residual_panels(best_models=best_models, meta=meta)
    residual_df = pd.DataFrame(
        [
            {
                "response": panel["response"],
                "response_label": panel["response_label"],
                "experiment_id": panel["experiment_id"],
                "predictor_set": panel["predictor_set"],
                "n_sites": panel["n_sites"],
                "mean_abs_residual": panel["mean_abs_residual"],
                "mean_test_appearances": panel["mean_test_appearances"],
                "morans_i": panel["morans_i"],
                "morans_p": panel["morans_p"],
            }
            for panel in panel_data
        ]
    ).sort_values("response_label").reset_index(drop=True)
    residual_df.to_csv(TABLES_DIR / "spatial_residual_diagnostics.csv", index=False)
    _plot_spatial_residual_maps(panel_data=panel_data, out_path=SUPP_DIR / "FigureS7_spatial_residual_maps.png")
    print(f"Wrote {TABLES_DIR / 'spatial_residual_diagnostics.csv'}")
    print(f"Wrote {SUPP_DIR / 'FigureS7_spatial_residual_maps.png'}")


if __name__ == "__main__":
    main()
