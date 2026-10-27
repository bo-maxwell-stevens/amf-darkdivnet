#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.labels import display_predictor_set  # noqa: E402
from src.labels import display_response  # noqa: E402
from scripts.figures.generate_manuscript_figures import _plot_dependence  # noqa: E402
from scripts.figures.generate_manuscript_figures import _save_figure  # noqa: E402


RUNS_ROOT = ROOT / "results" / "common_split_runs" / "C_100"
SUMMARY_PATH = ROOT / "results" / "common_split_reports" / "summary_B_10_and_C_100.csv"
OUTPUT_PATH = config.FINAL_MAIN_DIR / "Figure3_c100_held_out_shap_dependence_panels.png"
RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
EXPERIMENTS = {response: f"{response}__alpha__dark" for response in RESPONSES}
PLANT_FEATURES = {"alpha", "dark", "pool", "compl"}


def _load_held_out_data(experiment_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    features: list[pd.DataFrame] = []
    shap_values: list[pd.DataFrame] = []
    for split_id in range(1, 101):
        split_dir = RUNS_ROOT / experiment_id / f"split_{split_id:03d}"
        feature_path = split_dir / "held_out_features.csv"
        shap_path = split_dir / "held_out_shap.csv"
        if not feature_path.exists() or not shap_path.exists():
            raise FileNotFoundError(
                f"Missing held-out SHAP artifacts for {experiment_id} split {split_id:03d}. "
                "Run AMF_analysis_ML/scripts/submit_common_split_shap.sh first."
            )
        feature_frame = pd.read_csv(feature_path)
        shap_frame = pd.read_csv(shap_path)
        if not feature_frame["sample_id"].equals(shap_frame["sample_id"]):
            raise ValueError(f"Mismatched sample IDs in {split_dir}")
        features.append(feature_frame.drop(columns="sample_id"))
        shap_values.append(shap_frame.drop(columns="sample_id"))
    return pd.concat(features, ignore_index=True), pd.concat(shap_values, ignore_index=True)


def _feature_panels(features: pd.DataFrame, shap_values: pd.DataFrame) -> list[dict[str, object]]:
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


def main() -> None:
    summary = pd.read_csv(SUMMARY_PATH)
    summary = summary[summary["analysis_set"].eq("C_100")].set_index(["response", "predictor_set"])
    panels: list[dict[str, object]] = []
    for response in RESPONSES:
        features, shap_values = _load_held_out_data(EXPERIMENTS[response])
        panels.append(
            {
                "response": response,
                "features": features,
                "shap_values": shap_values,
                "feature_panels": _feature_panels(features, shap_values),
                "test_r2_mean": float(summary.loc[(response, "alpha__dark"), "r2_mean"]),
            }
        )

    fig, axes = plt.subplots(len(panels), 4, figsize=(16.4, 13.0), dpi=220)
    for row_index, panel in enumerate(panels):
        for column_index, feature_info in enumerate(panel["feature_panels"]):
            _plot_dependence(
                ax=axes[row_index, column_index],
                x_df=panel["features"],
                shap_df=panel["shap_values"],
                feature_info=feature_info,
                row_label="",
            )
        axes[row_index, 0].text(
            0.03,
            0.97,
            (
                f"{display_response(panel['response'])}\n"
                f"{display_predictor_set('alpha__dark')}\n"
                f"C_100 held-out SHAP; mean test R²={panel['test_r2_mean']:.2f}"
            ),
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
    _save_figure(fig, OUTPUT_PATH)
    plt.close(fig)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
