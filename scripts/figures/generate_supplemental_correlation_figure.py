#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import Circle
from scipy.stats import pearsonr
from scipy.stats import kendalltau
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.labels import display_feature  # noqa: E402
from src.labels import display_response  # noqa: E402


SUPP_DIR = config.SHAREABLE_SUPPLEMENT_DIR
DESC_CORR_DIR = config.SHAREABLE_DESCRIPTIVE_DIR / "correlations"
TABLES_DIR = config.TABLES_DIR
FIGURE_RESPONSES = config.SHAREABLE_FIGURE_RESPONSES
RESPONSE_TRIO = ["AMF_AMF", "plfa_s16_1w5", "nlfa_16_1w5"]

PREDICTOR_COLUMNS = [
    "C_pct",
    "pH_KCl",
    "P_Mehlich3_mg_100g",
    "K_Mehlich3_mg_100g",
    "hfp.300",
    "bio1now.100",
    "bio12now.100",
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


def _format_p_value(pval: float) -> str:
    if np.isnan(pval):
        return "p=NA"
    if pval < 1e-3:
        return "p<0.001"
    return f"p={pval:.3f}"


def _response_pair_metrics(df: pd.DataFrame, x_col: str, y_col: str) -> dict[str, float | int]:
    work = df[[x_col, y_col]].copy()
    work[x_col] = pd.to_numeric(work[x_col], errors="coerce")
    work[y_col] = pd.to_numeric(work[y_col], errors="coerce")
    work = work.dropna().copy()
    if len(work) < 3:
        raise ValueError(f"Not enough overlapping values for {x_col} vs {y_col}")

    pearson_r, pearson_p = pearsonr(work[x_col], work[y_col])
    spearman_rho, spearman_p = spearmanr(work[x_col], work[y_col])
    kendall_tau, kendall_p = kendalltau(work[x_col], work[y_col])
    return {
        "n": int(len(work)),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_rho": float(spearman_rho),
        "spearman_p": float(spearman_p),
        "kendall_tau": float(kendall_tau),
        "kendall_p": float(kendall_p),
    }


def _draw_association_network(df: pd.DataFrame, response_cols: list[str], out_path: Path) -> None:
    positions = {
        "AMF_AMF": (0.50, 0.78),
        "plfa_s16_1w5": (0.24, 0.30),
        "nlfa_16_1w5": (0.76, 0.30),
    }
    pair_specs = [
        ("AMF_AMF", "plfa_s16_1w5"),
        ("AMF_AMF", "nlfa_16_1w5"),
        ("plfa_s16_1w5", "nlfa_16_1w5"),
    ]

    metrics = {(a, b): _response_pair_metrics(df, a, b) for a, b in pair_specs}
    max_abs_rho = max(abs(float(item["spearman_rho"])) for item in metrics.values())
    max_abs_rho = max(max_abs_rho, 1e-6)

    fig, ax = plt.subplots(figsize=(10.5, 8.2), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    for left, right in pair_specs:
        x1, y1 = positions[left]
        x2, y2 = positions[right]
        vals = metrics[(left, right)]
        rho = float(vals["spearman_rho"])
        width = 1.8 + 9.5 * (abs(rho) / max_abs_rho)
        color = "#2f6f62" if rho >= 0 else "#b4543a"
        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-",
            linewidth=width,
            color=color,
            alpha=0.72,
            shrinkA=28,
            shrinkB=28,
            capstyle="round",
            joinstyle="round",
        )
        ax.add_patch(arrow)

        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        dx = x2 - x1
        dy = y2 - y1
        norm = max((dx**2 + dy**2) ** 0.5, 1e-6)
        perp_x = -dy / norm
        perp_y = dx / norm
        label_x = mid_x + 0.04 * perp_x
        label_y = mid_y + 0.04 * perp_y
        ax.text(
            label_x,
            label_y,
            f"Spearman ρ={vals['spearman_rho']:.2f}\n{_format_p_value(float(vals['spearman_p']))}\nKendall τ={vals['kendall_tau']:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        )

    for response in response_cols:
        x, y = positions[response]
        node = Circle((x, y), radius=0.12, facecolor="#f5efe6", edgecolor="#6b7d75", linewidth=1.6)
        ax.add_patch(node)
        ax.text(
            x,
            y + 0.015,
            display_response(response),
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
        )
        if response == "AMF_AMF":
            subtitle = "Hill-q1 diversity"
        elif response == "plfa_s16_1w5":
            subtitle = "Lipid biomass proxy"
        else:
            subtitle = "Lipid biomass proxy"
        ax.text(x, y - 0.045, subtitle, ha="center", va="center", fontsize=9, color="#4d5c56")

    ax.text(
        0.02,
        0.98,
        "Arrow thickness scales with |Spearman ρ|. Green = positive association, orange = negative association.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )
    ax.set_title("Supplementary nonparametric association diagram for AMF diversity and lipid proxies", fontsize=14, pad=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_response_pair_scatterplots(df: pd.DataFrame, out_path: Path) -> None:
    pair_specs = [
        ("AMF_AMF", "plfa_s16_1w5"),
        ("AMF_AMF", "nlfa_16_1w5"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)

    for ax, (x_col, y_col) in zip(np.atleast_1d(axes), pair_specs, strict=False):
        work = df[[x_col, y_col]].copy()
        work[x_col] = pd.to_numeric(work[x_col], errors="coerce")
        work[y_col] = pd.to_numeric(work[y_col], errors="coerce")
        work = work.dropna().copy()
        vals = _response_pair_metrics(df, x_col, y_col)

        ax.scatter(work[x_col], work[y_col], s=22, alpha=0.62, color="#2f6f62", edgecolors="white", linewidths=0.25)
        coeffs = np.polyfit(work[x_col], work[y_col], deg=1)
        xx = np.linspace(work[x_col].min(), work[x_col].max(), 100)
        ax.plot(xx, np.poly1d(coeffs)(xx), color="#b4543a", linewidth=1.6, alpha=0.9)
        ax.set_xlabel(display_response(x_col), fontsize=10)
        ax.set_ylabel(display_response(y_col), fontsize=10)
        ax.set_title(f"{display_response(y_col)} vs {display_response(x_col)}", fontsize=11)
        ax.text(
            0.03,
            0.97,
            "\n".join(
                [
                    f"n={vals['n']}",
                    f"Pearson r={vals['pearson_r']:.2f}, {_format_p_value(float(vals['pearson_p']))}",
                    f"Spearman ρ={vals['spearman_rho']:.2f}, {_format_p_value(float(vals['spearman_p']))}",
                    f"Kendall τ={vals['kendall_tau']:.2f}, {_format_p_value(float(vals['kendall_p']))}",
                ]
            ),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        )
        ax.grid(alpha=0.18, linewidth=0.55)

    fig.suptitle("Supplementary scatterplots for AMF diversity and lipid biomass proxies", y=0.99, fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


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
    _draw_association_network(
        df=df,
        response_cols=[col for col in RESPONSE_TRIO if col in df.columns],
        out_path=SUPP_DIR / "FigureS5_response_association_network.png",
    )
    _plot_response_pair_scatterplots(
        df=df,
        out_path=SUPP_DIR / "FigureS6_amf_biomass_proxy_scatterplots.png",
    )

    print(f"Wrote {SUPP_DIR / 'FigureS1_predictor_correlations.png'}")
    print(f"Wrote {SUPP_DIR / 'FigureS2_response_correlations.png'}")
    print(f"Wrote {DESC_CORR_DIR / 'predictor_response_correlations.png'}")
    print(f"Wrote {SUPP_DIR / 'FigureS5_response_association_network.png'}")
    print(f"Wrote {SUPP_DIR / 'FigureS6_amf_biomass_proxy_scatterplots.png'}")


if __name__ == "__main__":
    main()
