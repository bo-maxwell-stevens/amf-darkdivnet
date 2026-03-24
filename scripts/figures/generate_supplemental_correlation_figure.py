#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.labels import display_feature  # noqa: E402
from src.labels import display_response  # noqa: E402


SUPP_DIR = config.SHAREABLE_SUPPLEMENT_DIR
DESC_CORR_DIR = config.SHAREABLE_DESCRIPTIVE_DIR / "correlations"
TABLES_DIR = config.TABLES_DIR
FIGURE_RESPONSES = ["AMF_AMF", "plfa_s16_1w5", "nlfa_16_1w5"]

PREDICTOR_COLUMNS = [
    "N_pct",
    "C_pct",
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


def _r2(x: pd.Series, y: pd.Series) -> float:
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(pair) < 3:
        return float("nan")
    corr = pair["x"].corr(pair["y"])
    if pd.isna(corr):
        return float("nan")
    return float(corr * corr)


def _corrgram(df: pd.DataFrame, columns: list[str], title: str, out_path: Path) -> None:
    keep = [col for col in columns if col in df.columns]
    plot_df = df[keep].apply(pd.to_numeric, errors="coerce")
    n = len(keep)
    fig, axes = plt.subplots(n, n, figsize=(2.0 * n, 2.0 * n), dpi=220)
    axes = np.atleast_2d(axes)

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
                ax.hist(plot_df[x_col].dropna(), bins=20, color="#c3d2cd", edgecolor="#829f95")

            if i == n - 1:
                ax.set_xlabel(display_feature(x_col), fontsize=10, rotation=90)
            else:
                ax.set_xticks([])

            if j == 0:
                ax.set_ylabel(display_feature(y_col), fontsize=10)
            else:
                ax.set_yticks([])

    fig.suptitle(title, y=0.995, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _predictor_response_heatmap(df: pd.DataFrame, predictors: list[str], responses: list[str], out_path: Path) -> None:
    records = []
    for response in responses:
        if response not in df.columns:
            continue
        y = pd.to_numeric(df[response], errors="coerce")
        for predictor in predictors:
            if predictor not in df.columns:
                continue
            x = pd.to_numeric(df[predictor], errors="coerce")
            pair = pd.DataFrame({"x": x, "y": y}).dropna()
            if len(pair) < 3:
                corr = np.nan
            else:
                corr = pair["x"].corr(pair["y"])
            records.append({"predictor": predictor, "response": response, "pearson_r": corr})

    heat = pd.DataFrame(records).pivot(index="predictor", columns="response", values="pearson_r")
    heat.index = [display_feature(predictor) for predictor in heat.index]
    heat.columns = [display_response(response) for response in heat.columns]
    fig_w = max(8, 1.1 * heat.shape[1] + 4)
    fig_h = max(5, 0.45 * heat.shape[0] + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    im = ax.imshow(heat.values, aspect="auto", cmap="BrBG", vmin=-1, vmax=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Pearson r")
    ax.set_xticks(np.arange(heat.shape[1]))
    ax.set_xticklabels(heat.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(heat.shape[0]))
    ax.set_yticklabels(heat.index, fontsize=9)
    ax.set_title("Predictor-response Pearson correlation atlas")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.iat[i, j]
            if np.isnan(val):
                continue
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    data_path = ROOT / "Output_AMF_Metadata" / "darkdivnet_amf_merged_metadata.csv"
    summary_path = TABLES_DIR / "best_models_by_response.csv"
    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    DESC_CORR_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    best_models = pd.read_csv(summary_path)
    response_cols = [
        response for response in best_models["target_col"].drop_duplicates().tolist() if response in FIGURE_RESPONSES
    ]

    _corrgram(
        df=df,
        columns=PREDICTOR_COLUMNS,
        title="Supplementary Predictor Correlation Matrix",
        out_path=SUPP_DIR / "FigureS1_predictor_correlations.png",
    )
    _corrgram(
        df=df,
        columns=response_cols,
        title="Supplementary Response Correlation Matrix",
        out_path=SUPP_DIR / "FigureS2_response_correlations.png",
    )
    _predictor_response_heatmap(
        df=df,
        predictors=[col for col in PREDICTOR_COLUMNS if col in df.columns],
        responses=[col for col in response_cols if col in df.columns],
        out_path=DESC_CORR_DIR / "predictor_response_correlations.png",
    )

    print(f"Wrote {SUPP_DIR / 'FigureS1_predictor_correlations.png'}")
    print(f"Wrote {SUPP_DIR / 'FigureS2_response_correlations.png'}")
    print(f"Wrote {DESC_CORR_DIR / 'predictor_response_correlations.png'}")


if __name__ == "__main__":
    main()
