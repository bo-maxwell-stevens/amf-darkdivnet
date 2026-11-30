#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


ROOT = Path(__file__).resolve().parents[2]


PANELS = [
    ("dark", "pool", "Dark diversity", "Species pool"),
    ("alpha", "pool", "Alpha diversity", "Species pool"),
    ("P_Mehlich3_mg_100g", "K_Mehlich3_mg_100g", "Soil P", "Soil K"),
    ("alpha", "compl", "Alpha diversity", "Completeness"),
    ("C_pct", "pH_KCl", "Soil C", "Soil pH"),
]


def _format_p_value(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate Figure S1 from merged metadata.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(ROOT / "Output_AMF_Metadata" / "darkdivnet_amf_merged_metadata.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=220)
    for axis, (x_column, y_column, x_label, y_label) in zip(axes.ravel(), PANELS):
        frame = data[[x_column, y_column]].apply(pd.to_numeric, errors="coerce").dropna()
        correlation, p_value = pearsonr(frame[x_column], frame[y_column])
        coefficients = np.polyfit(frame[x_column], frame[y_column], deg=1)
        x_values = np.linspace(frame[x_column].min(), frame[x_column].max(), 200)
        axis.scatter(frame[x_column], frame[y_column], s=22, alpha=0.6, color="#4f7f75", edgecolors="none")
        axis.plot(x_values, np.polyval(coefficients, x_values), color="#d35f3d", linewidth=1.7)
        axis.set_title(f"{y_label} vs {x_label}")
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.text(0.03, 0.97, f"R²={correlation ** 2:.2f}\n{_format_p_value(float(p_value))}", transform=axis.transAxes, ha="left", va="top")
        axis.grid(alpha=0.16, linewidth=0.5)
    axes[1, 2].set_axis_off()
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "FigureS1_predictor_correlations.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
