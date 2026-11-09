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
    response_label_overrides: dict[str, str] | None = None,
    font_scale: float = 1.0,
    bottom_span_label: str | None = None,
    bottom_span_columns: list[str] | None = None,
    bottom_span_outline: bool = True,
    show_colorbar: bool = True,
    show_colorbar_label: bool = True,
    xlabel_text: str = "Predictor set",
    bottom_span_y: float = -0.23,
    reverse_response_rows: bool = True,
    variability_col: str | None = None,
    highlight_best_by_response: bool = False,
    colorbar_label: str | None = None,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap_df = pd.DataFrame(index=responses, columns=predictor_sets, dtype=float)
    variability_df = pd.DataFrame(index=responses, columns=predictor_sets, dtype=float)
    for _, row in summary_df.iterrows():
        response = str(row["target_col"])
        predictor_set = str(row["predictor_set"])
        if response in heatmap_df.index and predictor_set in heatmap_df.columns:
            heatmap_df.loc[response, predictor_set] = float(row[value_col])
            if variability_col is not None:
                variability_df.loc[response, predictor_set] = float(row[variability_col])

    raw_columns = list(heatmap_df.columns)

    display_df = heatmap_df.copy()
    response_label_overrides = response_label_overrides or {}
    display_df.index = [response_label_overrides.get(response, display_response(response)) for response in display_df.index]
    display_df.columns = [display_predictor_set(predictor_set) for predictor_set in raw_columns]
    matrix = display_df.to_numpy(dtype=float)

    gap_after_cols = {"env_only", "baseline_only"}

    divergent_ramp = colors.LinearSegmentedColormap.from_list(
        "red_white_blue",
        ["#d73027", "#f7f7f7", "#2c7bb6"],
        N=256,
    )
    finite_vals = matrix[np.isfinite(matrix)]
    if finite_vals.size:
        vmin = float(np.nanmin(finite_vals))
        vmax = float(np.nanmax(finite_vals))
    else:
        vmin = 0.0
        vmax = float(positive_legend_max)
    vmin = min(vmin, -1e-6)
    vmax = max(vmax, float(positive_legend_max), 1e-6)
    norm = colors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(max(10.5, len(display_df.columns) * 1.3), max(6.5, len(responses) * 0.7)))

    gap_width = 0.9 if any(col in gap_after_cols for col in raw_columns) else 0.0
    x_positions = []
    x = 0.0
    for col in raw_columns:
        x_positions.append(x)
        x += 1.0
        if col in gap_after_cols:
            x += gap_width

    cell_w = 1.0
    cell_h = 1.0

    for i in range(len(responses)):
        y = len(responses) - 1 - i if reverse_response_rows else i
        for j, x0 in enumerate(x_positions):
            val = matrix[i, j]
            if np.isnan(val):
                facecolor = "#ffffff"
            elif val < 0:
                facecolor = divergent_ramp(norm(val))
            else:
                facecolor = divergent_ramp(norm(val))
            rect = patches.Rectangle((x0 - 0.5, y - 0.5), cell_w, cell_h, facecolor=facecolor, edgecolor="none")
            ax.add_patch(rect)
            if np.isnan(val):
                continue
            annotation = f"{val:.2f}"
            if variability_col is not None:
                annotation = f"{annotation}\nSD {variability_df.iloc[i, j]:.2f}"
            ax.text(x0, y, annotation, ha="center", va="center", fontsize=8.5 * font_scale, color="black")
            if highlight_best_by_response and np.isclose(val, np.nanmax(matrix[i])):
                ax.add_patch(
                    patches.Rectangle(
                        (x0 - 0.5, y - 0.5),
                        cell_w,
                        cell_h,
                        fill=False,
                        edgecolor="#1f1f1f",
                        linewidth=2.2,
                    )
                )

    group_start = 0
    for idx, col in enumerate(raw_columns):
        is_group_end = idx == len(raw_columns) - 1 or col in gap_after_cols
        if not is_group_end:
            continue
        start_x = x_positions[group_start] - 0.5
        end_x = x_positions[idx] + 0.5
        group_cols = raw_columns[group_start : idx + 1]
        draw_group = True
        if not bottom_span_outline and bottom_span_columns:
            draw_group = list(group_cols) != list(bottom_span_columns)
        if draw_group:
            ax.add_patch(
                patches.Rectangle(
                    (start_x, -0.5),
                    end_x - start_x,
                    len(responses),
                    fill=False,
                    edgecolor="black",
                    linewidth=1.6,
                )
            )
        group_start = idx + 1

    sm = plt.cm.ScalarMappable(cmap=divergent_ramp, norm=norm)
    sm.set_array([])
    colorbar_label = colorbar_label or ("Repeated-split test R²" if value_col == "test_r2_mean" else value_col)
    if show_colorbar:
        cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.03, label=colorbar_label)
        cbar.minorticks_off()
        tick_min = min(vmin, 0.0)
        tick_max = max(vmax, 0.0)
        cbar.set_ticks(np.linspace(tick_min, tick_max, 5))
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        cbar.ax.tick_params(labelsize=10 * font_scale)
        cbar.set_label(colorbar_label, fontsize=11 * font_scale)
    elif show_colorbar_label:
        fig.text(
            1.03,
            0.65,
            colorbar_label,
            rotation=90,
            ha="right",
            va="center",
            fontsize=11 * font_scale,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(display_df.columns, rotation=35, ha="right", fontsize=10 * font_scale)
    ax.set_yticks(np.arange(len(display_df.index)))
    ax.set_yticklabels(list(reversed(display_df.index)) if reverse_response_rows else list(display_df.index), fontsize=10 * font_scale)
    ax.set_xlim(min(x_positions) - 0.6, max(x_positions) + 0.6)
    ax.set_ylim(-0.6, len(responses) - 0.4)
    ax.set_xlabel(xlabel_text, fontsize=11 * font_scale)
    ax.set_ylabel("Response variable", fontsize=11 * font_scale)
    ax.tick_params(length=0, labelsize=10 * font_scale)

    if bottom_span_label and bottom_span_columns:
        label_cols = [col for col in bottom_span_columns if col in raw_columns]
        if label_cols:
            label_positions = [x_positions[raw_columns.index(col)] for col in label_cols]
            center_x = float(sum(label_positions) / len(label_positions))
            ax.text(
                center_x,
                bottom_span_y,
                bottom_span_label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=10 * font_scale,
                clip_on=False,
            )

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
