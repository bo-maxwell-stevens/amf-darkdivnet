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


def plot_top10_permutation(perm_df: pd.DataFrame, model_name: str, out_path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top_df = perm_df.head(10).copy().sort_values("perm_importance_mean", ascending=True)
    plt.figure(figsize=(8.0, 5.2))
    plt.barh(top_df["feature"], top_df["perm_importance_mean"], color="#386cb0")
    plt.xlabel("Permutation importance (mean R2 drop)")
    plt.title(f"Top 10 repeated-split permutation features - {model_name}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_r2_heatmap(
    summary_df: pd.DataFrame,
    out_path,
    responses: list[str],
    predictor_sets: list[str],
    value_col: str = "R2_test",
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap_df = pd.DataFrame(index=responses, columns=predictor_sets, dtype=float)
    for _, row in summary_df.iterrows():
        response = str(row["target_col"])
        predictor_set = str(row["predictor_set"])
        if response in heatmap_df.index and predictor_set in heatmap_df.columns:
            heatmap_df.loc[response, predictor_set] = float(row[value_col])

    display_df = heatmap_df.copy()
    matrix = display_df.to_numpy(dtype=float)

    finite_vals = matrix[np.isfinite(matrix)]
    max_pos = float(np.nanmax(finite_vals[finite_vals > 0])) if np.any(finite_vals > 0) else 0.0

    if max_pos > 0:
        pos_boundaries = np.linspace(0.0, max_pos, 256)
    else:
        pos_boundaries = np.array([0.0, 1.0])

    min_bound = float(np.nanmin(finite_vals)) if finite_vals.size else -1.0
    if min_bound >= 0:
        min_bound = -1e-9

    boundaries = np.concatenate(([min_bound, 0.0], pos_boundaries[1:]))

    positive_ramp = colors.LinearSegmentedColormap.from_list(
        "white_to_sage",
        ["#ffffff", "#f4f6f2", "#e3ece4", "#c8dacc", "#92b2a4"],
        N=max(2, len(boundaries) - 1),
    )
    positive_colors = positive_ramp(np.linspace(0, 1, max(1, len(boundaries) - 2)))
    cmap = colors.ListedColormap(np.vstack((np.array([[0.74, 0.74, 0.74, 1.0]]), positive_colors)))
    cmap.set_bad(color="#ffffff")
    norm = colors.BoundaryNorm(boundaries, cmap.N)

    fig, ax = plt.subplots(figsize=(max(9.5, len(display_df.columns) * 1.2), max(6, len(responses) * 0.55)))

    gap_width = 0.9 if "baseline_only" in display_df.columns else 0.0
    x_positions = []
    x = 0.0
    for col in display_df.columns:
        x_positions.append(x)
        x += 1.0
        if col == "baseline_only":
            x += gap_width

    cell_w = 1.0
    cell_h = 1.0
    baseline_idx = list(display_df.columns).index("baseline_only") if "baseline_only" in display_df.columns else None

    for i in range(len(responses)):
        y = len(responses) - 1 - i
        for j, x0 in enumerate(x_positions):
            val = matrix[i, j]
            facecolor = "#ffffff" if np.isnan(val) else cmap(norm(val))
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

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, label=f"{value_col} (negatives in grey)")
    cbar.minorticks_off()
    cbar.set_ticks([0.1, 0.2, 0.3, 0.4, 0.5])
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    ax.set_xticks(x_positions)
    ax.set_xticklabels(display_df.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(responses)))
    ax.set_yticklabels(list(reversed(responses)))
    ax.set_xlim(min(x_positions) - 0.6, max(x_positions) + 0.6)
    ax.set_ylim(-0.6, len(responses) - 0.4)
    ax.set_xlabel("Predictor set")
    ax.set_ylabel("Response variable")
    ax.set_title("Selected Responses: Repeated-split test R2 heatmap")

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=190)
    plt.close(fig)
