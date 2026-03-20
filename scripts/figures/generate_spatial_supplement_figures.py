#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.utils import ensure_dir  # noqa: E402


SUPP_DIR = config.SHAREABLE_SUPPLEMENT_DIR
TABLES_DIR = config.TABLES_DIR
MODELS_DIR = config.MODELS_ROOT
BEST_MODELS_PATH = TABLES_DIR / "best_models_by_response.csv"
METADATA_PATH = ROOT / "Output_AMF_Metadata" / "darkdivnet_amf_merged_metadata.csv"

FIGURE_RESPONSES = [
    "AMF_AMF",
    "amf_cwm_bai_log_reads",
    "amf_log_prop_cultured",
    "amf_prop_reads_strong_edaphophilic",
    "amf_prop_reads_strong_rhizophilic",
    "nlfa_16_1w5",
    "plfa_s16_1w5",
]
K_NEIGHBORS = 8
N_MORAN_PERMUTATIONS = 499

RESPONSE_LABELS = {
    "AMF_AMF": "AMF richness",
    "amf_cwm_bai_log_reads": "BAI CWM",
    "amf_log_prop_cultured": "Log cultured reads",
    "amf_prop_reads_strong_edaphophilic": "Strong edaphophilic",
    "amf_prop_reads_strong_rhizophilic": "Strong rhizophilic",
    "nlfa_16_1w5": "NLFA 16:1w5",
    "plfa_s16_1w5": "PLFA 16:1w5",
}


def _response_label(response: str) -> str:
    return RESPONSE_LABELS.get(response, response)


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


def compute_residual_diagnostics(best_models: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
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
        rows.append(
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
            }
        )

    return pd.DataFrame(rows).sort_values("response_label").reset_index(drop=True)


def plot_residual_diagnostics(residual_df: pd.DataFrame) -> Path:
    plot_df = residual_df.sort_values("morans_i").reset_index(drop=True)
    colors = ["#b55d4c" if p < 0.05 else "#7b8f8a" for p in plot_df["morans_p"]]

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=220)
    ax.barh(plot_df["response_label"], plot_df["morans_i"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    for idx, row in plot_df.iterrows():
        label = f"p={row['morans_p']:.3f}"
        x_pos = row["morans_i"] + (0.01 if row["morans_i"] >= 0 else -0.01)
        ha = "left" if row["morans_i"] >= 0 else "right"
        ax.text(x_pos, idx, label, va="center", ha=ha, fontsize=8)
    ax.set_xlabel("Moran's I of mean held-out residuals")
    ax.set_title("Residual spatial autocorrelation by response")
    fig.tight_layout()
    out_path = SUPP_DIR / "FigureS4_residual_spatial_autocorrelation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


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

    residual_df = compute_residual_diagnostics(best_models=best_models, meta=meta)
    residual_df.to_csv(TABLES_DIR / "spatial_residual_diagnostics.csv", index=False)

    path = plot_residual_diagnostics(residual_df)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
