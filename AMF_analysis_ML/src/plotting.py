from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_top10_permutation(perm_df: pd.DataFrame, model_name: str, out_path) -> None:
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
    heatmap_df = pd.DataFrame(index=responses, columns=predictor_sets, dtype=float)
    for _, row in summary_df.iterrows():
        response = str(row["target_col"])
        predictor_set = str(row["predictor_set"])
        if response in heatmap_df.index and predictor_set in heatmap_df.columns:
            heatmap_df.loc[response, predictor_set] = float(row[value_col])

    display_df = heatmap_df.copy()
    if "baseline_only" in display_df.columns:
        insert_at = list(display_df.columns).index("baseline_only") + 1
        left = display_df.iloc[:, :insert_at]
        right = display_df.iloc[:, insert_at:]
        spacer = pd.DataFrame({" ": np.nan}, index=display_df.index)
        display_df = pd.concat([left, spacer, right], axis=1)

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
        "white_to_purple",
        ["#ffffff", "#4a1486"],
        N=max(2, len(boundaries) - 1),
    )
    positive_colors = positive_ramp(np.linspace(0, 1, max(1, len(boundaries) - 2)))
    cmap = colors.ListedColormap(np.vstack((np.array([[0.70, 0.70, 0.70, 1.0]]), positive_colors)))
    cmap.set_bad(color="#ffffff")
    norm = colors.BoundaryNorm(boundaries, cmap.N)

    plt.figure(figsize=(max(9.5, len(display_df.columns) * 1.15), max(6, len(responses) * 0.55)))
    im = plt.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm, aspect="auto")
    plt.colorbar(im, fraction=0.035, pad=0.02, label=f"{value_col} (negatives in grey)")

    plt.xticks(np.arange(len(display_df.columns)), display_df.columns, rotation=35, ha="right")
    plt.yticks(np.arange(len(responses)), responses)
    plt.xlabel("Predictor set")
    plt.ylabel("Response variable")
    plt.title("Selected Responses: Repeated-split test R2 heatmap")

    for i in range(len(responses)):
        for j in range(len(display_df.columns)):
            val = matrix[i, j]
            if np.isnan(val):
                continue
            text = f"{val:.2f}"
            plt.text(j, i, text, ha="center", va="center", fontsize=8, color="black")

    plt.tight_layout()
    plt.savefig(out_path, dpi=190)
    plt.close()
