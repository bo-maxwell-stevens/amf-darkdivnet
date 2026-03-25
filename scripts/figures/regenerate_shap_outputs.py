#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.labels import display_feature  # noqa: E402
from src.labels import display_model_label  # noqa: E402
from src.shap_utils import generate_spatial_decomposition  # noqa: E402


FIGURE_RESPONSES = set(config.SHAREABLE_FIGURE_RESPONSES)


def _heatmap_from_shap(summary_df: pd.DataFrame, shap_data_dir: Path, out_path: Path) -> None:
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
    heat.to_csv(csv_out)

    fig_w = max(14, 0.52 * heat.shape[1] + 6)
    fig_h = max(6, 0.5 * heat.shape[0] + 2)
    plt.figure(figsize=(fig_w, fig_h))
    vmax = np.nanmax(heat.values) if heat.values.size else 1.0
    vmax = float(np.nanquantile(heat.values, 0.95)) if heat.values.size else vmax
    vmax = max(vmax, float(np.nanmax(heat.values)) * 0.55 if heat.values.size else 1.0)
    im = plt.imshow(heat.values, aspect="auto", cmap="YlGn", vmin=0, vmax=vmax)
    plt.colorbar(im, fraction=0.025, pad=0.02, label="Normalized mean |SHAP| (within model)")
    plt.xticks(np.arange(heat.shape[1]), heat.columns, rotation=90, fontsize=7)
    plt.yticks(np.arange(heat.shape[0]), heat.index, fontsize=9)
    plt.title("SHAP feature importance across stronger models")
    plt.xlabel("Model")
    plt.ylabel("Feature")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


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
    for exp_id in r2_ids:
        response = config.get_experiment_by_id(exp_id)["response"]
        fig_path = config.get_shareable_interaction_dir(response) / f"shap_spatial_decomposition_{exp_id}.png"
        imp = generate_spatial_decomposition(df_raw=raw, experiment_id=exp_id, out_path=fig_path)
        imp.to_csv(shap_data_dir / f"shap_importance_{exp_id}.csv", index=False)

    _heatmap_from_shap(
        r2_filtered,
        shap_data_dir,
        config.SHAREABLE_DESCRIPTIVE_DIR / "shap_importance_heatmap.png",
    )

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
