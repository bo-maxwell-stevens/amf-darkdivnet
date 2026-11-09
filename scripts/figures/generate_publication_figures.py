#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.data import select_predictors  # noqa: E402
from src.labels import display_feature  # noqa: E402
from src.labels import display_predictor_set  # noqa: E402
from src.labels import display_response  # noqa: E402
from src.plotting import plot_r2_heatmap  # noqa: E402


RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
PREDICTOR_SETS = list(config.DIVERSITY_FEATURE_SETS)
PLANT_FEATURES = {"alpha", "dark", "pool", "compl"}
MAIN_DIR = config.FINAL_MAIN_DIR
SUPPLEMENT_DIR = config.FINAL_SUPPLEMENT_DIR


def _c100_summary() -> pd.DataFrame:
    path = ROOT / "results" / "common_split_reports" / "summary_C100.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing active C_100 summary: {path}")
    summary = pd.read_csv(path)
    return summary.rename(columns={"response": "target_col", "r2_mean": "r2_value"})


def _oof_summary(design: str) -> pd.DataFrame:
    path = ROOT / "results" / f"{design}_shap" / "reports" / "oof_metrics_by_experiment.csv"
    return pd.read_csv(path).rename(columns={"response": "target_col", "pooled_oof_r2": "r2_value"})


def _save(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _plot_dependence(ax: plt.Axes, features: pd.DataFrame, shap_values: pd.DataFrame, feature: str, rank: int, mean_abs: float) -> None:
    x = pd.to_numeric(features[feature], errors="coerce")
    y = pd.to_numeric(shap_values[feature], errors="coerce")
    valid = x.notna() & y.notna()
    ax.scatter(x.loc[valid], y.loc[valid], s=16, alpha=0.5, color="#2f6f62", edgecolors="none")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.55)
    if valid.sum() >= 6 and x.loc[valid].nunique() >= 5:
        trend = pd.DataFrame({"x": x.loc[valid], "y": y.loc[valid]}).sort_values("x")
        trend["bin"] = pd.qcut(trend["x"], q=min(12, max(5, len(trend) // 8)), duplicates="drop")
        binned = trend.groupby("bin", observed=False).agg(x=("x", "median"), y=("y", "median"), n=("y", "size")).reset_index(drop=True)
        binned = binned.loc[binned["n"].ge(3)]
        if len(binned) >= 4:
            ax.plot(binned["x"], binned["y"], color="#b4543a", linewidth=1.5, marker="o", markersize=2.8)
    ax.set_title(f"#{rank} {display_feature(feature)}  |SHAP|={mean_abs:.3f}", fontsize=11)
    ax.set_ylabel("SHAP contribution", fontsize=10)
    ax.tick_params(labelsize=8)


def _selected_features(features: pd.DataFrame, shap_values: pd.DataFrame) -> list[tuple[str, int, float]]:
    available = [column for column in shap_values.columns if column in features.columns]
    importance = shap_values[available].abs().mean().sort_values(ascending=False)
    selected = [feature for feature in ["alpha", "dark"] if feature in importance.index]
    selected.extend(feature for feature in importance.index if feature not in PLANT_FEATURES and config.is_shareable_figure_column(feature))
    return [(feature, int(importance.index.get_loc(feature) + 1), float(importance[feature])) for feature in selected[:4]]


def _c100_shap_data(response: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    experiment_id = f"{response}__alpha__dark"
    root = ROOT / "results" / "common_split_runs" / "C_100" / experiment_id
    features: list[pd.DataFrame] = []
    shap_values: list[pd.DataFrame] = []
    for split_id in range(1, 101):
        split_dir = root / f"split_{split_id:03d}"
        feature_path = split_dir / "held_out_features.csv"
        shap_path = split_dir / "held_out_shap.csv"
        if not feature_path.exists() or not shap_path.exists():
            raise FileNotFoundError(f"Missing C_100 held-out SHAP artifact: {split_dir}")
        feature_frame = pd.read_csv(feature_path)
        shap_frame = pd.read_csv(shap_path)
        if not feature_frame["sample_id"].equals(shap_frame["sample_id"]):
            raise ValueError(f"Mismatched C_100 held-out SHAP IDs: {split_dir}")
        features.append(feature_frame.drop(columns="sample_id"))
        shap_values.append(shap_frame.drop(columns="sample_id"))
    return pd.concat(features, ignore_index=True), pd.concat(shap_values, ignore_index=True)


def _loso_shap_data(response: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    reports = ROOT / "results" / "loso_shap" / "reports"
    features = pd.read_csv(reports / "held_out_features_wide.csv")
    shap_values = pd.read_csv(reports / "held_out_shap_wide.csv")
    subset = (features["response"].eq(response) & features["predictor_set"].eq("alpha__dark"))
    feature_subset = features.loc[subset].reset_index(drop=True)
    shap_subset = shap_values.loc[(shap_values["response"].eq(response) & shap_values["predictor_set"].eq("alpha__dark"))].reset_index(drop=True)
    if not feature_subset["sample_id"].equals(shap_subset["sample_id"]):
        raise ValueError(f"Mismatched LOSO held-out SHAP IDs for response={response}")
    metadata = {"sample_id", "design", "experiment_id", "response", "predictor_set", "fold_id", "held_out_site_id", "shap_expected_value"}
    return feature_subset.drop(columns=[column for column in metadata if column in feature_subset.columns]), shap_subset.drop(columns=[column for column in metadata if column in shap_subset.columns])


def _shap_panels(design: str, summary: pd.DataFrame, output_path: Path) -> None:
    loader = _c100_shap_data if design == "C_100" else _loso_shap_data
    metric_col = "r2_value"
    fig, axes = plt.subplots(len(RESPONSES), 4, figsize=(16.4, 13.0), dpi=220)
    for row_index, response in enumerate(RESPONSES):
        features, shap_values = loader(response)
        for column_index, (feature, rank, mean_abs) in enumerate(_selected_features(features, shap_values)):
            _plot_dependence(axes[row_index, column_index], features, shap_values, feature, rank, mean_abs)
        r2 = float(summary.loc[(summary["target_col"].eq(response)) & (summary["predictor_set"].eq("alpha__dark")), metric_col].iloc[0])
        label = "Mean test R²" if design == "C_100" else "Pooled OOF R²"
        axes[row_index, 0].text(0.03, 0.97, f"{display_response(response)}\n{display_predictor_set('alpha__dark')}\n{design} held-out SHAP; {label}={r2:.2f}", transform=axes[row_index, 0].transAxes, ha="left", va="top", fontsize=9, bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        for column_index in range(1, 4):
            axes[row_index, column_index].set_ylabel("")
            axes[row_index, column_index].tick_params(labelleft=False)
    fig.tight_layout(rect=(0.03, 0.03, 1.0, 0.985))
    _save(fig, output_path)


def _table_s1(c100: pd.DataFrame) -> None:
    data = load_dataset()
    rows: list[dict[str, object]] = []
    for response in RESPONSES:
        for predictor_set in PREDICTOR_SETS:
            _, predictors, _, _ = select_predictors(data, predictor_set)
            values = c100.loc[(c100["target_col"].eq(response)) & (c100["predictor_set"].eq(predictor_set))].iloc[0]
            rows.append({"Response": display_response(response), "Predictor set": display_predictor_set(predictor_set), "Model predictors": "; ".join(display_feature(predictor) for predictor in predictors), "Mean held-out R²": float(values["r2_value"]), "Split-level SD": float(values["r2_sd"])})
    pd.DataFrame(rows).to_csv(SUPPLEMENT_DIR / "TableS1_model_summary.csv", index=False)


def _r2_heatmap(summary: pd.DataFrame, output_path: Path, colorbar_label: str) -> None:
    plot_r2_heatmap(summary, output_path, responses=RESPONSES, predictor_sets=PREDICTOR_SETS, value_col="r2_value", positive_legend_max=0.35, bottom_span_label="Plant-diversity models (all include Environment + ITS)", bottom_span_columns=["alpha", "dark", "alpha__dark", "pool", "completeness", "pool__completeness"], show_colorbar=False, show_colorbar_label=False, xlabel_text="", bottom_span_y=-0.43, variability_col=None, highlight_best_by_response=False, colorbar_label=colorbar_label)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication C_100, LOSO, and LOCO figures.")
    parser.add_argument("--figures", nargs="+", choices=["all", "figure2", "figure3", "supplement", "table"], default=["all"])
    args = parser.parse_args()
    requested = set(args.figures)
    if "all" in requested:
        requested = {"figure2", "figure3", "supplement", "table"}
    c100 = _c100_summary()
    if "figure2" in requested:
        _r2_heatmap(c100, MAIN_DIR / "Figure2_model_heatmap.png", "Mean C_100 held-out R²")
    if "figure3" in requested:
        _shap_panels("C_100", c100, MAIN_DIR / "Figure3_shap_dependence_panels.png")
    if "supplement" in requested:
        _r2_heatmap(_oof_summary("loso"), SUPPLEMENT_DIR / "FigureS6_loso_pooled_oof_r2.png", "LOSO pooled out-of-fold R²")
        _r2_heatmap(_oof_summary("loco"), SUPPLEMENT_DIR / "FigureS7_loco_pooled_oof_r2.png", "LOCO pooled out-of-fold R²")
        _shap_panels("LOSO", _oof_summary("loso"), SUPPLEMENT_DIR / "FigureS8_loso_held_out_shap_dependence_panels.png")
    if "table" in requested:
        _table_s1(c100)


if __name__ == "__main__":
    main()
