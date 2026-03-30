#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import shutil
import sys

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.data import apply_clr  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.data import prepare_experiment_data  # noqa: E402
from src.labels import display_feature  # noqa: E402
from src.labels import display_model_label  # noqa: E402
from src.shap_utils import generate_spatial_decomposition  # noqa: E402


FIGURE_RESPONSES = set(config.SHAREABLE_FIGURE_RESPONSES)


def _find_incompatible_experiments(summary_df: pd.DataFrame, df_raw: pd.DataFrame) -> list[str]:
    incompatible: list[str] = []
    for row in summary_df.itertuples(index=False):
        bundle_path = config.MODELS_ROOT / str(row.experiment_id) / "model_bundle.joblib"
        if not bundle_path.exists():
            incompatible.append(str(row.experiment_id))
            continue
        bundle = joblib.load(bundle_path)
        prepared = prepare_experiment_data(
            df_raw=df_raw,
            target_col=str(bundle["target_col"]),
            predictor_set=str(bundle["predictor_set"]),
        )
        x_pruned = prepared.x.drop(columns=bundle["corr_dropped"], errors="ignore")
        micro_cols = [col for col in bundle["micro_cols_after_corr"] if col in x_pruned.columns]
        x_clr = apply_clr(x_pruned, micro_cols, bundle["clr_pseudocount"])
        selected = {str(feature) for feature in bundle.get("selected_features", [])}
        if not selected.issubset(set(x_clr.columns)):
            incompatible.append(str(row.experiment_id))
    return incompatible


def _write_normalized_heatmap_matrix(summary_df: pd.DataFrame, shap_data_dir: Path) -> None:
    recs = []
    for row in summary_df.itertuples(index=False):
        p = shap_data_dir / f"shap_importance_{row.experiment_id}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if d.empty:
            continue
        d = d[d["feature"].map(config.is_shareable_figure_column)].copy()
        if d.empty:
            continue
        total = float(d["mean_abs_shap"].sum())
        d["norm_shap"] = 0.0 if total <= 0 else d["mean_abs_shap"] / total
        d["feature"] = d["feature"].map(display_feature)
        d["label"] = f"{display_model_label(row.target_col, row.predictor_set)}\nMean test R²={row.test_r2_mean:.2f}"
        recs.append(d[["feature", "label", "norm_shap"]])

    if not recs:
        return

    all_df = pd.concat(recs, ignore_index=True)
    heat = all_df.pivot_table(
        index="feature",
        columns="label",
        values="norm_shap",
        aggfunc="mean",
        fill_value=0.0,
    )
    heat = heat.loc[heat.mean(axis=1).sort_values(ascending=False).index]

    csv_out = shap_data_dir / "shap_importance_heatmap_normalized.csv"
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    heat.to_csv(csv_out)


def main() -> None:
    summary_path = config.TABLES_DIR / "model_comparison_summary.csv"
    summary = pd.read_csv(summary_path)
    summary = summary[summary["target_col"].isin(FIGURE_RESPONSES)].copy()

    best_idx = summary.groupby("target_col")["test_r2_mean"].idxmax()
    best_by_target = summary.loc[best_idx].copy()
    top4 = best_by_target.sort_values("test_r2_mean", ascending=False).head(4)
    top4_ids = top4["experiment_id"].tolist()

    r2_filtered = summary[summary["test_r2_mean"] > 0.1].copy()
    r2_ids = r2_filtered["experiment_id"].tolist()

    shap_data_dir = config.SHAP_DATA_DIR
    if shap_data_dir.exists():
        shutil.rmtree(shap_data_dir)
    shap_data_dir.mkdir(parents=True, exist_ok=True)

    for interaction_dir in config.SHAREABLE_INTERACTIONS_DIR.iterdir():
        if not interaction_dir.is_dir():
            continue
        for path in interaction_dir.glob("shap_spatial_decomposition_*.png"):
            path.unlink()

    raw = load_dataset()
    incompatible = _find_incompatible_experiments(r2_filtered, raw)
    if incompatible:
        preview = ", ".join(incompatible[:5])
        raise RuntimeError(
            "Current model bundles do not match the refreshed metadata columns "
            f"(for example: {preview}). Re-run the ML models with C_pct before regenerating SHAP outputs."
        )

    for exp_id in r2_ids:
        response = config.get_experiment_by_id(exp_id)["response"]
        fig_path = config.get_shareable_interaction_dir(response) / f"shap_spatial_decomposition_{exp_id}.png"
        imp = generate_spatial_decomposition(df_raw=raw, experiment_id=exp_id, out_path=fig_path)
        imp.to_csv(shap_data_dir / f"shap_importance_{exp_id}.csv", index=False)

    stale_heatmap = config.SHAREABLE_DESCRIPTIVE_DIR / "shap_importance_heatmap.png"
    if stale_heatmap.exists():
        stale_heatmap.unlink()

    _write_normalized_heatmap_matrix(r2_filtered, shap_data_dir)

    note_path = shap_data_dir / "top4_models_for_panels.csv"
    top4[["experiment_id", "target_col", "predictor_set", "test_r2_mean"]].to_csv(
        note_path,
        index=False,
    )

    print(f"Generated SHAP for {len(r2_ids)} models with test_r2_mean > 0.1")
    print("Top-4 models (best one per response, then rank by performance):")
    for exp_id in top4_ids:
        print(f"- {exp_id}")


if __name__ == "__main__":
    main()
