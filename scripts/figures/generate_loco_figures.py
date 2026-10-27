#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import colors


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config  # noqa: E402


RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]


def _heatmap(frame: pd.DataFrame, value: str, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    pivot = frame.pivot(index="response", columns="predictor_set", values=value)
    image = ax.imshow(pivot, aspect="auto", cmap="RdBu_r")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for row_index, row in enumerate(pivot.to_numpy()):
        for column_index, cell in enumerate(row):
            ax.text(column_index, row_index, f"{cell:.2f}" if pd.notna(cell) else "NA", ha="center", va="center")
    fig.colorbar(image, ax=ax, label=value)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _continent_r2_panel(ax: plt.Axes, pivot: pd.DataFrame) -> None:
    positive = pivot.where(pivot > 0)
    vmax = max(float(positive.max().max()), 1e-6)
    cmap = colors.LinearSegmentedColormap.from_list("white_green", ["#ffffff", "#006d2c"])
    norm = colors.Normalize(vmin=0, vmax=vmax)
    for row_index, row in enumerate(pivot.to_numpy()):
        for column_index, value in enumerate(row):
            facecolor = "#bdbdbd" if pd.isna(value) or value <= 0 else cmap(norm(value))
            ax.add_patch(
                plt.Rectangle((column_index - 0.5, row_index - 0.5), 1, 1, facecolor=facecolor, edgecolor="white")
            )
    ax.set_xlim(-0.5, len(pivot.columns) - 0.5)
    ax.set_ylim(len(pivot.index) - 0.5, -0.5)
    colorbar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar.set_array([])
    return colorbar


def _continent_performance_figure(frame: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for column_index, response in enumerate(RESPONSES):
        subset = frame.loc[frame["response"].eq(response)]
        for row_index, metric in enumerate(["r2", "rmse"]):
            pivot = subset.pivot(index="continent", columns="predictor_set", values=metric)
            ax = axes[row_index, column_index]
            if metric == "r2":
                image = _continent_r2_panel(ax, pivot)
            else:
                image = ax.imshow(pivot, aspect="auto", cmap="viridis")
            ax.set_title(f"{response}: {metric.upper()}")
            ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(
                range(len(pivot.index)),
                [f"{continent} (n={int(subset.loc[subset['continent'].eq(continent), 'n_test'].iloc[0])})" for continent in pivot.index],
                fontsize=8,
            )
            for metric_row, values in enumerate(pivot.to_numpy()):
                for metric_column, value in enumerate(values):
                    ax.text(metric_column, metric_row, "NA" if pd.isna(value) else f"{value:.2f}", ha="center", va="center", fontsize=7)
            label = "Positive R² (white to green); ≤0/NA (grey)" if metric == "r2" else "RMSE"
            fig.colorbar(image, ax=ax, fraction=0.04, label=label)
    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LOCO performance figures.")
    parser.add_argument("--design-root", type=Path, default=ROOT / "results" / "loco_shap")
    args = parser.parse_args()
    reports = args.design_root / "reports"
    metrics = pd.read_csv(reports / "oof_metrics_by_experiment.csv")
    continent_metrics = pd.read_csv(reports / "continent_metrics.csv")
    output_dir = config.FINAL_MAIN_DIR
    _heatmap(metrics, "pooled_oof_r2", output_dir / "FigureA_loco_pooled_oof_r2.png", "LOCO pooled out-of-fold R²")
    _heatmap(metrics, "pooled_oof_rmse", output_dir / "FigureB_loco_pooled_rmse.png", "LOCO pooled out-of-fold RMSE")
    _continent_performance_figure(continent_metrics, output_dir / "FigureC_loco_continent_performance.png")


if __name__ == "__main__":
    main()
