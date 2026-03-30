#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.labels import display_feature  # noqa: E402


SUPP_DIR = config.SHAREABLE_SUPPLEMENT_DIR
DESC_CORR_DIR = config.SHAREABLE_DESCRIPTIVE_DIR / "correlations"
TABLES_DIR = config.TABLES_DIR
FIGURE_RESPONSES = config.SHAREABLE_FIGURE_RESPONSES

PREDICTOR_COLUMNS = [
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


def _pearson_r(x: pd.Series, y: pd.Series) -> float:
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(pair) < 3:
        return float("nan")
    corr = pair["x"].corr(pair["y"])
    if pd.isna(corr):
        return float("nan")
    return float(corr)


def _r2(x: pd.Series, y: pd.Series) -> float:
    corr = _pearson_r(x, y)
    if np.isnan(corr):
        return float("nan")
    return float(corr * corr)


def _pairwise_predictor_stats(df: pd.DataFrame, columns: list[str], min_r2: float) -> list[dict[str, object]]:
    keep = [col for col in columns if col in df.columns and config.is_shareable_figure_column(col)]
    plot_df = df[keep].apply(pd.to_numeric, errors="coerce")
    pairs: list[dict[str, object]] = []
    for idx, x_col in enumerate(keep):
        for y_col in keep[idx + 1 :]:
            work = plot_df[[x_col, y_col]].dropna().copy()
            if len(work) < 3 or work[x_col].nunique() <= 1 or work[y_col].nunique() <= 1:
                continue
            corr, pval = pearsonr(work[x_col], work[y_col])
            r2 = float(corr * corr)
            if r2 <= min_r2:
                continue
            coeffs = np.polyfit(work[x_col], work[y_col], deg=1)
            pairs.append(
                {
                    "x_col": x_col,
                    "y_col": y_col,
                    "r2": r2,
                    "pval": float(pval),
                    "coeffs": coeffs,
                    "work": work,
                }
            )
    return sorted(pairs, key=lambda item: float(item["r2"]), reverse=True)


def _plot_high_correlation_pairs(df: pd.DataFrame, columns: list[str], min_r2: float, out_path: Path) -> None:
    pairs = _pairwise_predictor_stats(df=df, columns=columns, min_r2=min_r2)
    if not pairs:
        raise ValueError(f"No predictor pairs exceeded R² > {min_r2:.2f}")

    n_panels = len(pairs)
    n_cols = min(4, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.8 * n_rows), dpi=220)
    axes = np.atleast_1d(axes).ravel()

    for idx, pair in enumerate(pairs):
        ax = axes[idx]
        work = pd.DataFrame(pair["work"])
        x_col = str(pair["x_col"])
        y_col = str(pair["y_col"])
        coeffs = np.asarray(pair["coeffs"], dtype=float)
        ax.scatter(work[x_col], work[y_col], s=16, alpha=0.58, color="#2f6f62", edgecolors="none")
        xx = np.linspace(work[x_col].min(), work[x_col].max(), 100)
        ax.plot(xx, np.poly1d(coeffs)(xx), color="#c76b50", linewidth=1.4)
        ax.set_title(f"{display_feature(y_col)} vs {display_feature(x_col)}", fontsize=10)
        ax.set_xlabel(display_feature(x_col), fontsize=9)
        ax.set_ylabel(display_feature(y_col), fontsize=9)
        ax.text(
            0.03,
            0.97,
            f"R²={float(pair['r2']):.2f}\np < 0.001" if float(pair["pval"]) < 1e-3 else f"R²={float(pair['r2']):.2f}\np={float(pair['pval']):.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
        ax.grid(alpha=0.16, linewidth=0.55)

    for ax in axes[n_panels:]:
        ax.set_visible(False)

    fig.suptitle("Supplementary Predictor Pairs with R² > 0.20", y=0.995, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _corrgram(
    df: pd.DataFrame,
    columns: list[str],
    title: str,
    out_path: Path,
    stat_func,
    stat_label: str,
) -> None:
    keep = [col for col in columns if col in df.columns and config.is_shareable_figure_column(col)]
    if not keep:
        raise ValueError(f"No eligible columns available for corrgram: {title}")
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
                val = stat_func(plot_df[x_col], plot_df[y_col])
                txt = "NA" if np.isnan(val) else f"{stat_label}={val:.2f}"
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

            ax.tick_params(length=0)

    fig.suptitle(title, y=0.995, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _predictor_response_corrgram(df: pd.DataFrame, predictors: list[str], responses: list[str], out_path: Path) -> None:
    ordered_columns = [
        *[col for col in predictors if col in df.columns and config.is_shareable_figure_column(col)],
        *[col for col in responses if col in df.columns and config.is_shareable_figure_column(col)],
    ]
    ordered_columns = list(dict.fromkeys(ordered_columns))
    _corrgram(
        df=df,
        columns=ordered_columns,
        title="Predictor-response Pearson corrgram",
        out_path=out_path,
        stat_func=_pearson_r,
        stat_label="r",
    )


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

    _plot_high_correlation_pairs(
        df=df,
        columns=PREDICTOR_COLUMNS,
        min_r2=0.2,
        out_path=SUPP_DIR / "FigureS1_predictor_correlations.png",
    )
    _corrgram(
        df=df,
        columns=response_cols,
        title="Supplementary Response Correlation Matrix",
        out_path=SUPP_DIR / "FigureS2_response_correlations.png",
        stat_func=_r2,
        stat_label="R²",
    )
    _predictor_response_corrgram(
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
