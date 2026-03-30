from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib import patches
from matplotlib.ticker import FormatStrFormatter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.labels import display_feature
from src.labels import display_predictor_set
from src.labels import display_response


def plot_top10_permutation(perm_df: pd.DataFrame, model_name: str, out_path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top_df = perm_df.head(10).copy().sort_values("perm_importance_mean", ascending=True)
    top_df["feature_label"] = top_df["feature"].map(display_feature)
    plt.figure(figsize=(8.0, 5.2))
    plt.barh(top_df["feature_label"], top_df["perm_importance_mean"], color="#386cb0")
    plt.xlabel("Permutation importance (mean R² drop)")
    plt.title(f"Top permutation features - {model_name}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_r2_heatmap(
    summary_df: pd.DataFrame,
    out_path,
    responses: list[str],
    predictor_sets: list[str],
    value_col: str = "R2_test",
    positive_legend_max: float = 0.4,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap_df = pd.DataFrame(index=responses, columns=predictor_sets, dtype=float)
    for _, row in summary_df.iterrows():
        response = str(row["target_col"])
        predictor_set = str(row["predictor_set"])
        if response in heatmap_df.index and predictor_set in heatmap_df.columns:
            heatmap_df.loc[response, predictor_set] = float(row[value_col])

    raw_columns = list(heatmap_df.columns)

    display_df = heatmap_df.copy()
    display_df.index = [display_response(response) for response in display_df.index]
    display_df.columns = [display_predictor_set(predictor_set) for predictor_set in raw_columns]
    matrix = display_df.to_numpy(dtype=float)

    positive_ramp = colors.LinearSegmentedColormap.from_list(
        "white_to_sage",
        ["#ffffff", "#f4f6f2", "#e3ece4", "#c8dacc", "#92b2a4"],
        N=256,
    )
    positive_norm = colors.Normalize(vmin=0.0, vmax=positive_legend_max, clip=True)

    fig, ax = plt.subplots(figsize=(max(9.5, len(display_df.columns) * 1.2), max(6, len(responses) * 0.55)))

    gap_width = 0.9 if "baseline_only" in raw_columns else 0.0
    x_positions = []
    x = 0.0
    for col in raw_columns:
        x_positions.append(x)
        x += 1.0
        if col == "baseline_only":
            x += gap_width

    cell_w = 1.0
    cell_h = 1.0
    baseline_idx = raw_columns.index("baseline_only") if "baseline_only" in raw_columns else None

    for i in range(len(responses)):
        y = len(responses) - 1 - i
        for j, x0 in enumerate(x_positions):
            val = matrix[i, j]
            if np.isnan(val):
                facecolor = "#ffffff"
            elif val < 0:
                facecolor = "#bdbdbd"
            else:
                facecolor = positive_ramp(positive_norm(val))
            rect = patches.Rectangle((x0 - 0.5, y - 0.5), cell_w, cell_h, facecolor=facecolor, edgecolor="none")
            ax.add_patch(rect)
            if np.isnan(val):
                continue
            ax.text(x0, y, f"{val:.2f}", ha="center", va="center", fontsize=8, color="black")

    if baseline_idx is not None:
        baseline_x = x_positions[baseline_idx] - 0.5
        ax.add_patch(
            patches.Rectangle(
                (baseline_x, -0.5),
                cell_w,
                len(responses),
                fill=False,
                edgecolor="black",
                linewidth=1.6,
            )
        )
        if baseline_idx + 1 < len(x_positions):
            other_x = x_positions[baseline_idx + 1] - 0.5
            other_w = (x_positions[-1] - x_positions[baseline_idx + 1]) + cell_w
            ax.add_patch(
                patches.Rectangle(
                    (other_x, -0.5),
                    other_w,
                    len(responses),
                    fill=False,
                    edgecolor="black",
                    linewidth=1.6,
                )
            )

    sm = plt.cm.ScalarMappable(cmap=positive_ramp, norm=positive_norm)
    sm.set_array([])
    colorbar_label = "Repeated-split test R² (cells < 0 shown in grey)" if value_col == "test_r2_mean" else value_col
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, label=colorbar_label)
    cbar.minorticks_off()
    cbar.set_ticks(np.arange(0.1, positive_legend_max + 0.001, 0.1))
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    ax.set_xticks(x_positions)
    ax.set_xticklabels(display_df.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(display_df.index)))
    ax.set_yticklabels(list(reversed(display_df.index)))
    ax.set_xlim(min(x_positions) - 0.6, max(x_positions) + 0.6)
    ax.set_ylim(-0.6, len(responses) - 0.4)
    ax.set_xlabel("Predictor set")
    ax.set_ylabel("Response variable")
    ax.set_title("Repeated-split test R² across response variables and predictor sets")

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=190)
    plt.close(fig)
