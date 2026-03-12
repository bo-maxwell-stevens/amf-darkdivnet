#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _r2(x: pd.Series, y: pd.Series) -> float:
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(pair) < 3:
        return float("nan")
    corr = pair["x"].corr(pair["y"])
    if pd.isna(corr):
        return float("nan")
    return float(corr * corr)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data_path = root / "Output_AMF_Metadata" / "darkdivnet_amf_merged_metadata.csv"
    out_dir = root / "Output_AMF_analysis_ML" / "Figures_Supplement"
    out_repo_dir = root / "manuscript" / "figures" / "supplement"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_repo_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    columns = [
        "N_pct",
        "pH_KCl",
        "P_Mehlich3_mg_100g",
        "K_Mehlich3_mg_100g",
        "hfp.300",
        "bio1now.100",
        "bio12now.100",
        "ITS_soil_saprotroph",
        "ITS_plant_pathogen",
        "ITS_ectomycorrhizal",
        "alpha",
        "dark",
        "pool",
        "compl",
    ]

    keep = [col for col in columns if col in df.columns]
    plot_df = df[keep].apply(pd.to_numeric, errors="coerce")
    n = len(keep)

    fig, axes = plt.subplots(n, n, figsize=(2.0 * n, 2.0 * n), dpi=220)

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            x_col = keep[j]
            y_col = keep[i]

            if i > j:
                ax.scatter(
                    plot_df[x_col],
                    plot_df[y_col],
                    s=8,
                    alpha=0.55,
                    color="#4f7f75",
                    edgecolors="none",
                )
            elif i < j:
                val = _r2(plot_df[x_col], plot_df[y_col])
                txt = "NA" if np.isnan(val) else f"R²={val:.2f}"
                ax.text(0.5, 0.5, txt, ha="center", va="center", fontsize=11)
            else:
                ax.hist(plot_df[x_col].dropna(), bins=20, color="#b7c9c3", edgecolor="#7f9b92")

            if i == n - 1:
                ax.set_xlabel(x_col, fontsize=11, rotation=90)
            else:
                ax.set_xticks([])

            if j == 0:
                ax.set_ylabel(y_col, fontsize=11)
            else:
                ax.set_yticks([])

    fig.suptitle("Supplementary Predictor Correlation Matrix", y=0.995, fontsize=12)
    fig.tight_layout()
    out_path = out_dir / "supp_predictor_correlation_matrix_scatter_r2.png"
    out_repo_path = out_repo_dir / "FigureS1_predictor_correlation_matrix_scatter_r2.png"
    fig.savefig(out_path)
    fig.savefig(out_repo_path)
    plt.close(fig)
    print(f"Wrote {out_path}")
    print(f"Wrote {out_repo_path}")


if __name__ == "__main__":
    main()
