#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src.labels import display_predictor_set
from src.labels import display_response


REPORTS_DIR = ROOT / "results" / "loco_shap" / "reports"
DEFAULT_OUTPUT_DIR = ROOT / "final_figures" / "main"
RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _heatmap(ax: plt.Axes, data: pd.DataFrame, value_column: str, title: str) -> None:
    matrix = data.pivot(index="response", columns="predictor_set", values=value_column).reindex(RESPONSES)
    values = matrix.to_numpy(dtype=float)
    image = ax.imshow(values, aspect="auto", cmap="coolwarm")
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            ax.text(column_index, row_index, f"{value:.2f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(matrix.columns)), [display_predictor_set(name) for name in matrix.columns], rotation=35, ha="right")
    ax.set_yticks(range(len(RESPONSES)), [display_response(name) for name in RESPONSES])
    ax.set_title(title)
    fig = ax.get_figure()
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03, label=value_column)


def _continent_panel(ax: plt.Axes, data: pd.DataFrame, response: str, value_column: str, cmap: str) -> None:
    subset = data.loc[data["response"].eq(response)].copy()
    matrix = subset.pivot(index="continent", columns="predictor_set", values=value_column)
    matrix = matrix.reindex(columns=sorted(matrix.columns))
    values = matrix.to_numpy(dtype=float)
    if value_column == "r2":
        image_values = np.ma.masked_less_equal(values, 0.0)
        color_map = plt.colormaps[cmap].copy()
        color_map.set_bad("#bdbdbd")
        positive = values[values > 0]
        norm = Normalize(vmin=0.0, vmax=float(positive.max()) if len(positive) else 1.0)
    else:
        image_values = values
        color_map = plt.colormaps[cmap]
        norm = None
    image = ax.imshow(image_values, aspect="auto", cmap=color_map, norm=norm)
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            label = "NA" if np.isnan(value) else f"{value:.2f}"
            ax.text(column_index, row_index, label, ha="center", va="center", fontsize=7)
    counts = subset.groupby("continent")["n_test"].first()
    ax.set_xticks(range(len(matrix.columns)), [display_predictor_set(name) for name in matrix.columns], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(matrix.index)), [f"{continent} (n={int(counts[continent])})" for continent in matrix.index], fontsize=8)
    ax.set_title(f"{display_response(response)}: {value_column.upper()}")
    ax.get_figure().colorbar(image, ax=ax, fraction=0.04, pad=0.03, label="Positive R2" if value_column == "r2" else "RMSE")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate LOCO figure replacements as PNG and SVG files.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pooled = pd.read_csv(REPORTS_DIR / "oof_metrics_by_experiment.csv")
    continent = pd.read_csv(REPORTS_DIR / "continent_metrics.csv")

    fig, ax = plt.subplots(figsize=(12, 4.8))
    _heatmap(ax, pooled, "pooled_oof_r2", "LOCO pooled out-of-fold R2")
    fig.tight_layout()
    _save(fig, args.output_dir / "FigureA_loco_pooled_oof_r2.png")

    fig, ax = plt.subplots(figsize=(12, 4.8))
    _heatmap(ax, pooled, "pooled_oof_rmse", "LOCO pooled out-of-fold RMSE")
    fig.tight_layout()
    _save(fig, args.output_dir / "FigureB_loco_pooled_rmse.png")

    fig, axes = plt.subplots(2, len(RESPONSES), figsize=(17, 9))
    for column_index, response in enumerate(RESPONSES):
        _continent_panel(axes[0, column_index], continent, response, "r2", "Greens")
        _continent_panel(axes[1, column_index], continent, response, "rmse", "viridis")
    fig.suptitle("LOCO continent-specific performance", y=1.01)
    fig.tight_layout()
    _save(fig, args.output_dir / "FigureC_loco_continent_performance.png")


if __name__ == "__main__":
    main()
