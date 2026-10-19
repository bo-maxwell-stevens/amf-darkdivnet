#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config  # noqa: E402
from src.plotting import plot_r2_heatmap  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate preliminary LOSO Figure 2 and held-out SHAP summaries.")
    parser.add_argument("--design-root", type=Path, default=ROOT / "results" / "loso_shap")
    args = parser.parse_args()
    reports = args.design_root / "reports"
    figures = config.FINAL_MAIN_DIR
    metrics = pd.read_csv(reports / "oof_metrics_by_experiment.csv").rename(columns={"response": "target_col", "pooled_oof_r2": "loso_pooled_oof_r2"})
    plot_r2_heatmap(
        summary_df=metrics,
        out_path=figures / "Figure2_loso_pooled_oof_r2.png",
        responses=["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"],
        predictor_sets=list(config.DIVERSITY_FEATURE_SETS),
        value_col="loso_pooled_oof_r2",
        show_colorbar=True,
        variability_col=None,
        highlight_best_by_response=True,
    )
    shap = pd.read_csv(reports / "held_out_shap_long.csv")
    top = shap.groupby(["response", "predictor_set", "feature"], as_index=False)["shap_value"].apply(lambda values: values.abs().mean()).rename(columns={"shap_value": "mean_abs_shap"})
    top.sort_values(["response", "predictor_set", "mean_abs_shap"], ascending=[True, True, False]).to_csv(reports / "held_out_shap_feature_summary_by_model.csv", index=False)
    selected = top.loc[top["predictor_set"].eq("alpha__dark")].sort_values("mean_abs_shap", ascending=False).groupby("response").head(6)
    fig, ax = plt.subplots(figsize=(10, 7), dpi=220)
    for response, group in selected.groupby("response"):
        ax.scatter(group["mean_abs_shap"], group["feature"], label=response, alpha=0.8)
    ax.set_xlabel("Mean absolute held-out SHAP value")
    ax.set_ylabel("Feature")
    ax.legend(title="Response")
    fig.tight_layout()
    figure3_path = figures / "Figure3_loso_held_out_shap_summary.png"
    fig.savefig(figure3_path, dpi=250, bbox_inches="tight")
    fig.savefig(figure3_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
