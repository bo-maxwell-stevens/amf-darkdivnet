#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config
from src.data import load_dataset


OUTPUT_PATH = config.FINAL_SUPPLEMENT_DIR / "FigureS3_response_correlation_matrix.png"
RESPONSES = [
    ("AMF_AMF", "AM fungal diversity"),
    ("nlfa_16_1w5", "Biomass (NLFA)"),
    ("plfa_s16_1w5", "Biomass (PLFA)"),
]


def _format_p_value(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def _pair_data(data: pd.DataFrame, x_column: str, y_column: str) -> pd.DataFrame:
    pair = data[[x_column, y_column]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 3 or pair[x_column].nunique() < 2 or pair[y_column].nunique() < 2:
        raise ValueError(f"Insufficient variation for {x_column} and {y_column}.")
    return pair


def _normalize_svg(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def main() -> None:
    data = load_dataset()
    response_columns = [column for column, _ in RESPONSES]
    missing = sorted(set(response_columns).difference(data.columns))
    if missing:
        raise ValueError(f"Missing response columns: {missing}")

    fig, axes = plt.subplots(3, 3, figsize=(10.2, 9.6), dpi=300)
    for row_index, (y_column, y_label) in enumerate(RESPONSES):
        for column_index, (x_column, x_label) in enumerate(RESPONSES):
            ax = axes[row_index, column_index]
            if row_index == column_index:
                values = pd.to_numeric(data[x_column], errors="coerce").dropna()
                ax.hist(values, bins=16, color="#9abbb2", edgecolor="white", linewidth=0.5)
                ax.text(0.5, 0.92, x_label, transform=ax.transAxes, ha="center", va="top", fontsize=11, fontweight="semibold")
            else:
                pair = _pair_data(data, x_column, y_column)
                pearson_r, pearson_p = pearsonr(pair[x_column], pair[y_column])
                spearman_rho, spearman_p = spearmanr(pair[x_column], pair[y_column])
                if row_index > column_index:
                    coefficients = np.polyfit(pair[x_column], pair[y_column], deg=1)
                    x_values = np.linspace(pair[x_column].min(), pair[x_column].max(), 200)
                    ax.scatter(pair[x_column], pair[y_column], s=22, alpha=0.7, color="#2f6f62", edgecolors="white", linewidths=0.3)
                    ax.plot(x_values, np.polyval(coefficients, x_values), color="#b4543a", linewidth=1.7)
                else:
                    ax.text(
                        0.5,
                        0.56,
                        f"n = {len(pair)}\nPearson r = {pearson_r:.2f}\n{_format_p_value(float(pearson_p))}\n\nSpearman ρ = {spearman_rho:.2f}\n{_format_p_value(float(spearman_p))}",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=10,
                    )
                    ax.set_axis_off()

            if row_index == len(RESPONSES) - 1 and row_index != column_index:
                ax.set_xlabel(x_label, fontsize=10)
            else:
                ax.set_xticklabels([])
            if column_index == 0 and row_index != column_index:
                ax.set_ylabel(y_label, fontsize=10)
            elif row_index == 0 and column_index == 0:
                ax.set_ylabel("Count", fontsize=10)
            else:
                ax.set_yticklabels([])
            if row_index >= column_index:
                ax.grid(alpha=0.16, linewidth=0.5)
                ax.tick_params(labelsize=8)

    fig.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.1, wspace=0.08, hspace=0.08)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_PATH.with_suffix(".svg"), bbox_inches="tight")
    _normalize_svg(OUTPUT_PATH.with_suffix(".svg"))
    plt.close(fig)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
