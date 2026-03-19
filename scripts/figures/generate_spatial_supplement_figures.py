#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.data import apply_clr  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.data import prepare_experiment_data  # noqa: E402
from src.features import correlation_prune_train_only  # noqa: E402
from src.model import build_preprocessor  # noqa: E402
from src.model import build_rf  # noqa: E402
from src.utils import ensure_dir  # noqa: E402
from src.utils import loky_backend  # noqa: E402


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

CONTINENT_COLORS = {
    "Europe": "#355c7d",
    "Asia": "#6c8f47",
    "Africa": "#bc6c25",
    "North America": "#7f5539",
    "South America": "#b56576",
    "Oceania": "#6d597a",
    "Unknown": "#7b8f8a",
}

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


def assign_continent(lat: float, lon: float) -> str:
    if np.isnan(lat) or np.isnan(lon):
        return "Unknown"
    if -170 <= lon <= -30 and 5 <= lat <= 85:
        return "North America"
    if -95 <= lon <= -30 and -60 <= lat <= 15:
        return "South America"
    if -20 <= lon <= 55 and -35 <= lat <= 37:
        return "Africa"
    if -25 <= lon <= 45 and 35 <= lat <= 85:
        return "Europe"
    if 25 <= lon <= 180 and -10 <= lat <= 80:
        return "Asia"
    if 110 <= lon <= 180 and -50 <= lat <= 0:
        return "Oceania"
    if lat >= 66 and -25 <= lon <= 45:
        return "Europe"
    return "Unknown"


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


def summarize(values: pd.Series, prefix: str) -> dict[str, float]:
    clean = values.dropna().astype(float)
    if clean.empty:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_median": float("nan"),
            f"{prefix}_sd": float("nan"),
            f"{prefix}_iqr": float("nan"),
        }
    q25 = float(clean.quantile(0.25))
    q75 = float(clean.quantile(0.75))
    return {
        f"{prefix}_mean": float(clean.mean()),
        f"{prefix}_median": float(clean.median()),
        f"{prefix}_sd": float(clean.std(ddof=0)),
        f"{prefix}_iqr": float(q75 - q25),
    }


def build_continent_lookup(meta: pd.DataFrame) -> pd.DataFrame:
    out = meta[["canonical", "lat", "lon", "continent"]].copy()
    return out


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
        merged = site_resid.merge(meta[["canonical", "lat", "lon", "continent"]], on="canonical", how="inner")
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
                "continent_max_share": float(merged["continent"].value_counts(normalize=True).max()),
            }
        )

    return pd.DataFrame(rows).sort_values("response_label").reset_index(drop=True)


def fit_continent_holdout_cv(best_models: pd.DataFrame, df_raw: pd.DataFrame, continent_lookup: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []

    for row in best_models.itertuples(index=False):
        model_bundle = joblib.load(MODELS_DIR / row.experiment_id / "model_bundle.joblib")
        selected_features = list(model_bundle["selected_features"])
        best_params = dict(model_bundle["best_params"])

        df = df_raw.copy()
        df = df[df[row.target_col].notna()].copy()
        df = df.merge(continent_lookup[["canonical", "continent"]], on="canonical", how="inner")
        df = df[df["continent"] != "Unknown"].copy()

        prepared = prepare_experiment_data(
            df_raw=df,
            target_col=row.target_col,
            predictor_set=row.predictor_set,
        )
        df = prepared.df
        x_all = prepared.x
        micro_cols = prepared.micro_cols
        y = prepared.y
        block_groups = df["continent"].astype(str)

        n_blocks = int(block_groups.nunique())
        if n_blocks < 3:
            raise ValueError(f"Need at least 3 continents for {row.experiment_id}; found {n_blocks}")

        splitter = GroupKFold(n_splits=n_blocks)
        response_fold_rows: list[dict[str, object]] = []

        for fold_id, (train_idx, test_idx) in enumerate(splitter.split(x_all, y, groups=block_groups), start=1):
            x_train_raw = x_all.iloc[train_idx].copy()
            x_test_raw = x_all.iloc[test_idx].copy()
            y_train = y.iloc[train_idx].copy()
            y_test = y.iloc[test_idx].copy()

            x_train_corr, x_test_corr, corr_dropped = correlation_prune_train_only(
                x_train=x_train_raw,
                x_test=x_test_raw,
                threshold=config.CORR_THRESHOLD,
            )
            micro_after_corr = [col for col in micro_cols if col in x_train_corr.columns]
            x_train = apply_clr(x_train_corr, micro_after_corr, config.CLR_PSEUDOCOUNT)
            x_test = apply_clr(x_test_corr, micro_after_corr, config.CLR_PSEUDOCOUNT)

            use_features = [feature for feature in selected_features if feature in x_train.columns]
            if not use_features:
                use_features = x_train.columns.tolist()

            x_train_sel = x_train[use_features].copy()
            x_test_sel = x_test[use_features].copy()

            model = build_rf(random_state=config.RANDOM_SEED_BASE + fold_id, n_jobs=1)
            pipe = build_preprocessor(x_train_sel)
            pipeline = Pipeline(
                [
                    ("preprocess", pipe),
                    ("regressor", model),
                ]
            )
            pipeline.set_params(**best_params)
            with loky_backend(n_jobs=1):
                pipeline.fit(x_train_sel, y_train)
            y_pred = pipeline.predict(x_test_sel)

            rho, _ = spearmanr(y_test, y_pred, nan_policy="omit")
            if np.isnan(rho):
                rho = 0.0

            fold_row = {
                "response": row.target_col,
                "response_label": _response_label(row.target_col),
                "experiment_id": row.experiment_id,
                "predictor_set": row.predictor_set,
                "fold": int(fold_id),
                "test_continent": str(block_groups.iloc[test_idx].iloc[0]),
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_features": int(len(use_features)),
                "n_corr_dropped": int(len(corr_dropped)),
                "continent_test_r2": float(r2_score(y_test, y_pred)),
                "continent_test_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                "continent_test_mae": float(mean_absolute_error(y_test, y_pred)),
                "continent_test_spearman": float(rho),
            }
            response_fold_rows.append(fold_row)
            fold_rows.append(fold_row)

        response_df = pd.DataFrame(response_fold_rows)
        summary_rows.append(
            {
                "response": row.target_col,
                "response_label": _response_label(row.target_col),
                "experiment_id": row.experiment_id,
                "predictor_set": row.predictor_set,
                "n_sites": int(len(df)),
                "n_continents": int(n_blocks),
                "baseline_test_r2_mean": float(row.test_r2_mean),
                "baseline_test_rmse_mean": float(row.test_rmse_mean),
                "baseline_test_mae_mean": float(row.test_mae_mean),
                **summarize(response_df["continent_test_r2"], "continent_test_r2"),
                **summarize(response_df["continent_test_rmse"], "continent_test_rmse"),
                **summarize(response_df["continent_test_mae"], "continent_test_mae"),
                **summarize(response_df["continent_test_spearman"], "continent_test_spearman"),
                "delta_r2_mean": float(response_df["continent_test_r2"].mean() - row.test_r2_mean),
                "delta_rmse_mean": float(response_df["continent_test_rmse"].mean() - row.test_rmse_mean),
                "delta_mae_mean": float(response_df["continent_test_mae"].mean() - row.test_mae_mean),
            }
        )

    return (
        pd.DataFrame(summary_rows).sort_values("response_label").reset_index(drop=True),
        pd.DataFrame(fold_rows).sort_values(["response_label", "fold"]).reset_index(drop=True),
    )


def plot_sampling_summary(continent_lookup: pd.DataFrame) -> Path:
    continent_order = ["Europe", "Asia", "Africa", "North America", "South America", "Oceania", "Unknown"]
    continent_counts = (
        continent_lookup["continent"].value_counts().reindex(continent_order).dropna().astype(int)
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=220)

    for continent in continent_counts.index:
        sub = continent_lookup[continent_lookup["continent"] == continent]
        axes[0].scatter(
            sub["lon"],
            sub["lat"],
            s=45,
            edgecolor="black",
            linewidth=0.4,
            alpha=0.9,
            color=CONTINENT_COLORS.get(continent, "#7b8f8a"),
            label=f"{continent} (n={len(sub)})",
        )
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    axes[0].set_title("A) Continents used for leave-one-continent-out CV")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")

    axes[1].barh(continent_counts.index, continent_counts.values, color="#668f80")
    for idx, value in enumerate(continent_counts.values):
        axes[1].text(value + 0.5, idx, str(int(value)), va="center", fontsize=9)
    axes[1].set_xlabel("Site count")
    axes[1].set_title("B) Site distribution by continent")

    fig.tight_layout()
    out_path = SUPP_DIR / "FigureS3_spatial_blocks_and_site_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_residual_diagnostics(residual_df: pd.DataFrame) -> Path:
    plot_df = residual_df.sort_values("morans_i").reset_index(drop=True)
    colors = ["#b55d4c" if p < 0.05 else "#7b8f8a" for p in plot_df["morans_p"]]

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=220)
    ax.barh(plot_df["response_label"], plot_df["morans_i"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    for idx, row in plot_df.iterrows():
        label = f"p={row['morans_p']:.3f}"
        ax.text(row["morans_i"] + (0.01 if row["morans_i"] >= 0 else -0.01), idx, label, va="center", ha="left" if row["morans_i"] >= 0 else "right", fontsize=8)
    ax.set_xlabel("Moran's I of mean held-out residuals")
    ax.set_title("Residual spatial autocorrelation by response")
    fig.tight_layout()
    out_path = SUPP_DIR / "FigureS4_residual_spatial_autocorrelation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_spatial_cv(summary_df: pd.DataFrame) -> Path:
    plot_df = summary_df.sort_values("baseline_test_r2_mean").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=220)
    y = np.arange(len(plot_df))
    ax.hlines(y, plot_df["continent_test_r2_mean"], plot_df["baseline_test_r2_mean"], color="#a4b8b1", linewidth=2)
    ax.scatter(plot_df["baseline_test_r2_mean"], y, color="#2c6e63", label="Current repeated random split", s=42)
    ax.scatter(plot_df["continent_test_r2_mean"], y, color="#c76b50", label="Leave-one-continent-out CV", s=42)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["response_label"])
    ax.set_xlabel("Mean held-out R2")
    ax.set_title("Performance under ordinary vs continent-held-out validation")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    out_path = SUPP_DIR / "FigureS5_spatial_block_cv_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def write_summary_json(residual_df: pd.DataFrame, spatial_df: pd.DataFrame) -> Path:
    sig = residual_df[residual_df["morans_p"] < 0.05].copy()
    payload = {
        "responses_analyzed": residual_df["response"].tolist(),
        "n_significant_morans_i": int(len(sig)),
        "significant_morans_i_responses": sig["response"].tolist(),
        "largest_positive_morans_i": (
            sig.sort_values("morans_i", ascending=False).head(1)[["response", "morans_i", "morans_p"]].to_dict(orient="records")
            if not sig.empty
            else []
        ),
        "mean_delta_r2": float(spatial_df["delta_r2_mean"].mean()),
        "median_delta_r2": float(spatial_df["delta_r2_mean"].median()),
        "responses_with_r2_drop_gt_0p1": spatial_df.loc[spatial_df["delta_r2_mean"] < -0.1, "response"].tolist(),
        "responses_with_continent_r2_below_zero": spatial_df.loc[spatial_df["continent_test_r2_mean"] < 0, "response"].tolist(),
    }
    out_path = TABLES_DIR / "spatial_supplement_summary.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    ensure_dir(SUPP_DIR)
    ensure_dir(TABLES_DIR)

    df_raw = load_dataset()
    meta = pd.read_csv(METADATA_PATH)
    meta = meta[["canonical", "lat", "lon"]].copy()
    meta["lat"] = pd.to_numeric(meta["lat"], errors="coerce")
    meta["lon"] = pd.to_numeric(meta["lon"], errors="coerce")
    meta = meta.dropna(subset=["canonical", "lat", "lon"]).drop_duplicates(subset=["canonical"]).copy()
    meta["continent"] = [assign_continent(float(lat), float(lon)) for lat, lon in zip(meta["lat"], meta["lon"])]

    best_models = pd.read_csv(BEST_MODELS_PATH)
    best_models = best_models[best_models["target_col"].isin(FIGURE_RESPONSES)].copy()

    continent_lookup = build_continent_lookup(meta)
    residual_df = compute_residual_diagnostics(best_models=best_models, meta=continent_lookup)
    spatial_summary_df, spatial_fold_df = fit_continent_holdout_cv(best_models=best_models, df_raw=df_raw, continent_lookup=continent_lookup)

    continent_lookup.to_csv(TABLES_DIR / "spatial_block_assignments.csv", index=False)
    residual_df.to_csv(TABLES_DIR / "spatial_residual_diagnostics.csv", index=False)
    spatial_summary_df.to_csv(TABLES_DIR / "spatial_block_cv_summary.csv", index=False)
    spatial_fold_df.to_csv(TABLES_DIR / "spatial_block_cv_folds.csv", index=False)
    write_summary_json(residual_df=residual_df, spatial_df=spatial_summary_df)

    paths = [
        plot_sampling_summary(continent_lookup),
        plot_residual_diagnostics(residual_df),
        plot_spatial_cv(spatial_summary_df),
    ]
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
