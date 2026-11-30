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
from src.labels import display_feature  # noqa: E402
from src.labels import display_predictor_set  # noqa: E402
from src.labels import display_response  # noqa: E402


RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
PLANT_FEATURES = {"alpha", "dark", "pool", "compl"}


def _held_out_data(response: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = ROOT / "results" / "common_split_runs" / "C_100" / f"{response}__alpha__dark"
    features: list[pd.DataFrame] = []
    shap_values: list[pd.DataFrame] = []
    for split_id in range(1, 101):
        split_dir = root / f"split_{split_id:03d}"
        feature = pd.read_csv(split_dir / "held_out_features.csv")
        shap = pd.read_csv(split_dir / "held_out_shap.csv")
        if not feature["sample_id"].equals(shap["sample_id"]):
            raise ValueError(f"Mismatched C_100 held-out SHAP IDs: {split_dir}")
        features.append(feature.drop(columns="sample_id"))
        shap_values.append(shap.drop(columns="sample_id"))
    return pd.concat(features, ignore_index=True), pd.concat(shap_values, ignore_index=True)


def _selected_features(features: pd.DataFrame, shap_values: pd.DataFrame) -> list[tuple[str, int, float]]:
    available = [column for column in shap_values.columns if column in features.columns]
    importance = shap_values[available].abs().mean().sort_values(ascending=False)
    selected = [feature for feature in ["alpha", "dark"] if feature in importance.index]
    selected.extend(feature for feature in importance.index if feature not in PLANT_FEATURES and config.is_shareable_figure_column(feature))
    return [(feature, int(importance.index.get_loc(feature) + 1), float(importance[feature])) for feature in selected[:4]]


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
    ax.set_title(f"#{rank} {display_feature(feature)}  |SHAP|={mean_abs:.2f}", fontsize=11)
    ax.set_ylabel("SHAP contribution", fontsize=10)
    ax.tick_params(labelsize=8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate Figure 3 from saved C_100 held-out SHAP artifacts.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = pd.read_csv(ROOT / "results" / "common_split_reports" / "summary_C100.csv")
    fig, axes = plt.subplots(len(RESPONSES), 4, figsize=(16.4, 13.0), dpi=220)
    for row_index, response in enumerate(RESPONSES):
        features, shap_values = _held_out_data(response)
        for column_index, (feature, rank, mean_abs) in enumerate(_selected_features(features, shap_values)):
            _plot_dependence(axes[row_index, column_index], features, shap_values, feature, rank, mean_abs)
        r2 = float(summary.loc[summary["response"].eq(response) & summary["predictor_set"].eq("alpha__dark"), "r2_mean"].iloc[0])
        axes[row_index, 0].text(0.03, 0.97, f"{display_response(response)}\n{display_predictor_set('alpha__dark')}\n80/20 held-out SHAP; Mean test R²={r2:.2f}", transform=axes[row_index, 0].transAxes, ha="left", va="top", fontsize=9, bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        for column_index in range(1, 4):
            axes[row_index, column_index].set_ylabel("")
            axes[row_index, column_index].tick_params(labelleft=False)
    fig.tight_layout(rect=(0.03, 0.03, 1.0, 0.985))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "Figure3_shap_dependence_panels.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
