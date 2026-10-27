#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config  # noqa: E402
from src.labels import display_predictor_set  # noqa: E402
from src.labels import display_response  # noqa: E402
from src.plotting import plot_r2_heatmap  # noqa: E402
from scripts.figures.generate_manuscript_figures import _plot_dependence  # noqa: E402
from scripts.figures.generate_manuscript_figures import _save_figure  # noqa: E402


RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
PLANT_FEATURES = {"alpha", "dark", "pool", "compl"}


def _dependence_features(features: pd.DataFrame, shap_values: pd.DataFrame) -> list[dict[str, object]]:
    available = [column for column in shap_values.columns if column in features.columns]
    mean_abs = shap_values[available].abs().mean().sort_values(ascending=False)
    selected = [feature for feature in ["alpha", "dark"] if feature in mean_abs.index]
    selected.extend(
        feature
        for feature in mean_abs.index
        if feature not in PLANT_FEATURES and config.is_shareable_figure_column(feature)
    )
    return [
        {
            "feature": feature,
            "rank": int(mean_abs.index.get_loc(feature) + 1),
            "mean_abs_shap": float(mean_abs[feature]),
            "in_model": True,
        }
        for feature in selected[:4]
    ]


def _generate_dependence_panels(reports: Path, figures: Path, metrics: pd.DataFrame) -> Path:
    feature_data = pd.read_csv(reports / "held_out_features_wide.csv")
    shap_data = pd.read_csv(reports / "held_out_shap_wide.csv")
    metadata = {"sample_id", "design", "experiment_id", "response", "predictor_set", "fold_id", "held_out_site_id", "shap_expected_value"}
    panels: list[dict[str, object]] = []
    for response in RESPONSES:
        feature_subset = feature_data.loc[feature_data["response"].eq(response) & feature_data["predictor_set"].eq("alpha__dark")].reset_index(drop=True)
        shap_subset = shap_data.loc[shap_data["response"].eq(response) & shap_data["predictor_set"].eq("alpha__dark")].reset_index(drop=True)
        if not feature_subset["sample_id"].equals(shap_subset["sample_id"]):
            raise ValueError(f"LOSO held-out SHAP IDs do not align for response={response}")
        features = feature_subset.drop(columns=[column for column in metadata if column in feature_subset.columns])
        shap_values = shap_subset.drop(columns=[column for column in metadata if column in shap_subset.columns])
        panels.append(
            {
                "response": response,
                "features": features,
                "shap_values": shap_values,
                "feature_panels": _dependence_features(features, shap_values),
                "pooled_oof_r2": float(metrics.loc[(metrics["response"].eq(response)) & (metrics["predictor_set"].eq("alpha__dark")), "pooled_oof_r2"].iloc[0]),
            }
        )
    fig, axes = plt.subplots(len(panels), 4, figsize=(16.4, 13.0), dpi=220)
    for row_index, panel in enumerate(panels):
        for column_index, feature_info in enumerate(panel["feature_panels"]):
            _plot_dependence(axes[row_index, column_index], panel["features"], panel["shap_values"], feature_info, "")
        axes[row_index, 0].text(
            0.03,
            0.97,
            f"{display_response(panel['response'])}\n{display_predictor_set('alpha__dark')}\nLOSO held-out SHAP; pooled OOF R²={panel['pooled_oof_r2']:.2f}",
            transform=axes[row_index, 0].transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
        for column_index in range(1, 4):
            axes[row_index, column_index].set_ylabel("")
            axes[row_index, column_index].tick_params(labelleft=False)
    fig.tight_layout(rect=(0.03, 0.03, 1.0, 0.985))
    output_path = figures / "Figure3_loso_held_out_shap_dependence_panels.png"
    _save_figure(fig, output_path)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate preliminary LOSO Figure 2 and held-out SHAP summaries.")
    parser.add_argument("--design-root", type=Path, default=ROOT / "results" / "loso_shap")
    args = parser.parse_args()
    reports = args.design_root / "reports"
    figures = config.FINAL_MAIN_DIR
    metrics = pd.read_csv(reports / "oof_metrics_by_experiment.csv")
    heatmap_metrics = metrics.rename(columns={"response": "target_col", "pooled_oof_r2": "loso_pooled_oof_r2"})
    plot_r2_heatmap(
        summary_df=heatmap_metrics,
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
    print(f"Wrote {_generate_dependence_panels(reports, figures, metrics)}")


if __name__ == "__main__":
    main()
