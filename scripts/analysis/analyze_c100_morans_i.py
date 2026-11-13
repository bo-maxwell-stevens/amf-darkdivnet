#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config
from src.common_splits import read_split
from src.data import load_dataset
from src.labels import display_response


RUNS_ROOT = ROOT / "results" / "common_split_runs" / "C_100"
SUMMARY_PATH = ROOT / "results" / "common_split_reports" / "summary_C100.csv"
DEFAULT_OUTPUT_DIR = ROOT / "diagnostics" / "c100_morans_i"
K_NEIGHBORS = 8
N_PERMUTATIONS = 499


def _haversine_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def _spatial_weights(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    if len(lat) < 3:
        raise ValueError("Moran's I requires at least three sites with coordinates.")
    distances = _haversine_km(lat, lon)
    np.fill_diagonal(distances, np.inf)
    weights = np.zeros((len(lat), len(lat)), dtype=float)
    for index in range(len(lat)):
        weights[index, np.argsort(distances[index])[: min(K_NEIGHBORS, len(lat) - 1)]] = 1.0
    return np.maximum(weights, weights.T)


def _morans_i(values: np.ndarray, weights: np.ndarray) -> float:
    centered = values - values.mean()
    denominator = float(np.sum(centered**2))
    if denominator <= 0:
        raise ValueError("Moran's I is undefined for constant residuals.")
    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        raise ValueError("Moran's I requires nonzero spatial weights.")
    numerator = float(np.sum(weights * np.outer(centered, centered)))
    return float((len(values) / weight_sum) * (numerator / denominator))


def _permutation_p_value(values: np.ndarray, weights: np.ndarray, random_state: int) -> tuple[float, float]:
    observed = _morans_i(values, weights)
    rng = np.random.default_rng(random_state)
    permuted = np.array([_morans_i(rng.permutation(values), weights) for _ in range(N_PERMUTATIONS)])
    p_value = (1.0 + float(np.sum(np.abs(permuted) >= abs(observed)))) / (N_PERMUTATIONS + 1.0)
    return observed, p_value


def _best_models() -> pd.DataFrame:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing C_100 summary: {SUMMARY_PATH}")
    summary = pd.read_csv(SUMMARY_PATH)
    required = {"response", "predictor_set", "r2_mean"}
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"C_100 summary missing columns: {sorted(missing)}")
    return summary.loc[summary.groupby("response")["r2_mean"].idxmax()].sort_values("response").reset_index(drop=True)


def _site_residuals(experiment_id: str, response: str) -> pd.DataFrame:
    predictions: list[pd.DataFrame] = []
    for split_id in range(1, 101):
        path = RUNS_ROOT / experiment_id / f"split_{split_id:03d}" / "test_predictions.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing C_100 test predictions: {path}")
        prediction = pd.read_csv(path)
        required = {"sample_id", "residual"}
        missing = required - set(prediction.columns)
        if missing:
            raise ValueError(f"C_100 prediction file missing columns {sorted(missing)}: {path}")
        _, expected_test_ids = read_split(config.REPO_ROOT / "results" / "common_splits", response, split_id)
        observed_ids = prediction["sample_id"].astype(str).tolist()
        if observed_ids != expected_test_ids:
            raise ValueError(f"C_100 prediction membership mismatch: {path}")
        prediction = prediction[["sample_id", "residual"]].copy()
        prediction["sample_id"] = prediction["sample_id"].astype(str)
        prediction["split_id"] = split_id
        predictions.append(prediction)

    repeated = pd.concat(predictions, ignore_index=True)
    return (
        repeated.groupby("sample_id", as_index=False)
        .agg(
            mean_signed_residual=("residual", "mean"),
            mean_absolute_residual=("residual", lambda values: float(np.mean(np.abs(values)))),
            n_test_appearances=("split_id", "count"),
        )
        .sort_values("sample_id")
        .reset_index(drop=True)
    )


def _coordinates(sample_ids: pd.Series) -> pd.DataFrame:
    metadata = load_dataset()[["SampleID_x", "lat", "lon"]].copy()
    metadata["sample_id"] = metadata["SampleID_x"].astype(str)
    metadata["lat"] = pd.to_numeric(metadata["lat"], errors="coerce")
    metadata["lon"] = pd.to_numeric(metadata["lon"], errors="coerce")
    metadata = metadata.dropna(subset=["lat", "lon"])
    if metadata["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs in coordinate metadata.")
    coordinates = pd.DataFrame({"sample_id": sample_ids}).merge(
        metadata[["sample_id", "lat", "lon"]], on="sample_id", how="left", validate="one_to_one"
    )
    if coordinates[["lat", "lon"]].isna().any().any():
        missing = coordinates.loc[coordinates[["lat", "lon"]].isna().any(axis=1), "sample_id"].tolist()
        raise ValueError(f"Missing coordinates for C_100 residual sites: {missing}")
    return coordinates


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate Moran's I on site-mean repeated held-out C_100 residuals.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []
    site_rows: list[pd.DataFrame] = []
    for index, model in _best_models().iterrows():
        response = str(model["response"])
        predictor_set = str(model["predictor_set"])
        experiment_id = f"{response}__{predictor_set}"
        site_residuals = _site_residuals(experiment_id, response)
        site_residuals = site_residuals.merge(_coordinates(site_residuals["sample_id"]), on="sample_id", validate="one_to_one")
        weights = _spatial_weights(site_residuals["lat"].to_numpy(), site_residuals["lon"].to_numpy())
        morans_i, p_value = _permutation_p_value(
            site_residuals["mean_signed_residual"].to_numpy(), weights, config.RANDOM_SEED_BASE + int(index)
        )
        site_residuals.insert(0, "response", response)
        site_residuals.insert(1, "experiment_id", experiment_id)
        site_residuals.insert(2, "predictor_set", predictor_set)
        site_rows.append(site_residuals)
        summaries.append(
            {
                "response": response,
                "response_label": display_response(response),
                "experiment_id": experiment_id,
                "predictor_set": predictor_set,
                "c100_mean_held_out_r2": float(model["r2_mean"]),
                "n_sites": int(len(site_residuals)),
                "mean_test_appearances": float(site_residuals["n_test_appearances"].mean()),
                "spatial_weights": f"symmetric binary {K_NEIGHBORS}-nearest-neighbor haversine graph",
                "residual_definition": "mean signed residual across repeated held-out C_100 appearances per site",
                "n_permutations": N_PERMUTATIONS,
                "morans_i": morans_i,
                "two_sided_permutation_p": p_value,
            }
        )

    summary = pd.DataFrame(summaries).sort_values("response").reset_index(drop=True)
    summary.to_csv(args.output_dir / "morans_i_summary.csv", index=False)
    pd.concat(site_rows, ignore_index=True).to_csv(args.output_dir / "site_mean_residuals.csv", index=False)
    print(summary[["response", "predictor_set", "n_sites", "morans_i", "two_sided_permutation_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
