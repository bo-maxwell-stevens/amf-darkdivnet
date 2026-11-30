#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src.labels import display_feature  # noqa: E402
from src.labels import display_predictor_set  # noqa: E402
from src.labels import display_response  # noqa: E402


RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
PLANT_FEATURES = {"alpha", "dark", "pool", "compl"}
METADATA_COLUMNS = {
    "design",
    "response",
    "predictor_set",
    "experiment_id",
    "fold_id",
    "held_out_site_id",
    "held_out_continent",
    "sample_id",
    "SampleID_x",
    "shap_expected_value",
}
DESIGNS = {
    "loso": {
        "name": "LOSO",
        "reports": ROOT / "results" / "loso_shap" / "reports",
        "output": ROOT / "final_figures" / "supplement" / "FigureS4_loso_held_out_shap_dependence_panels.png",
    },
    "loco": {
        "name": "LOCO",
        "reports": ROOT / "results" / "loco_shap" / "reports",
        "output": ROOT / "final_figures" / "supplement" / "FigureS5_loco_held_out_shap_dependence_panels.png",
    },
}


def _selected_features(features: pd.DataFrame, shap_values: pd.DataFrame) -> list[tuple[str, int, float]]:
    available = [column for column in shap_values.columns if column in features.columns]
    importance = shap_values[available].abs().mean().sort_values(ascending=False)
    selected = [feature for feature in ["alpha", "dark"] if feature in importance.index]
    selected.extend(feature for feature in importance.index if feature not in PLANT_FEATURES)
    return [
        (feature, int(importance.index.get_loc(feature) + 1), float(importance[feature]))
        for feature in selected[:4]
    ]


def _plot_dependence(
    ax: plt.Axes,
    features: pd.DataFrame,
    shap_values: pd.DataFrame,
    feature: str,
    rank: int,
    mean_abs: float,
) -> None:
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
    ax.set_title(f"#{rank} {display_feature(feature)}  |SHAP|={mean_abs:.2f}", fontsize=11)
    ax.set_ylabel("SHAP contribution", fontsize=10)
    ax.tick_params(labelsize=8)


def _load_design(key: str) -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    design = DESIGNS[key]
    reports = Path(design["reports"])
    features = pd.read_csv(reports / "held_out_features_wide.csv")
    shap_values = pd.read_csv(reports / "held_out_shap_wide.csv")
    metrics = pd.read_csv(reports / "oof_metrics_by_experiment.csv")
    required = {"response", "predictor_set", "pooled_oof_r2"}
    if missing := required.difference(metrics.columns):
        raise ValueError(f"Missing {sorted(missing)} in {reports / 'oof_metrics_by_experiment.csv'}")
    return str(design["name"]), features, shap_values, metrics, Path(design["output"])


def _normalize_svg(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def _plot_design(key: str) -> None:
    design_name, features, shap_values, metrics, output = _load_design(key)
    fig, axes = plt.subplots(len(RESPONSES), 4, figsize=(16.4, 13.0), dpi=220)
    for row_index, response in enumerate(RESPONSES):
        feature_subset = features.loc[
            features["response"].eq(response) & features["predictor_set"].eq("alpha__dark")
        ].reset_index(drop=True)
        shap_subset = shap_values.loc[
            shap_values["response"].eq(response) & shap_values["predictor_set"].eq("alpha__dark")
        ].reset_index(drop=True)
        sample_id_column = "SampleID_x" if "SampleID_x" in feature_subset.columns else "sample_id"
        if sample_id_column not in shap_subset.columns:
            raise ValueError(f"Missing {sample_id_column} in held-out SHAP values for {design_name} {response}")
        if not feature_subset[sample_id_column].equals(shap_subset[sample_id_column]):
            raise ValueError(f"Mismatched held-out SHAP sample IDs for {design_name} {response}")
        feature_subset = feature_subset.drop(columns=METADATA_COLUMNS.intersection(feature_subset.columns))
        shap_subset = shap_subset.drop(columns=METADATA_COLUMNS.intersection(shap_subset.columns))
        for column_index, (feature, rank, mean_abs) in enumerate(_selected_features(feature_subset, shap_subset)):
            _plot_dependence(axes[row_index, column_index], feature_subset, shap_subset, feature, rank, mean_abs)
        r2 = float(
            metrics.loc[
                metrics["response"].eq(response) & metrics["predictor_set"].eq("alpha__dark"),
                "pooled_oof_r2",
            ].iloc[0]
        )
        axes[row_index, 0].text(
            0.03,
            0.97,
            f"{display_response(response)}\n{display_predictor_set('alpha__dark')}\n{design_name} held-out SHAP; Pooled OOF R²={r2:.2f}",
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
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    _normalize_svg(output.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    for key in DESIGNS:
        _plot_design(key)


if __name__ == "__main__":
    main()
