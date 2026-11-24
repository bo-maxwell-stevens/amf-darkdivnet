#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config


C100_PATH = ROOT / "results" / "common_split_reports" / "summary_C100.csv"
LOSO_PATH = ROOT / "results" / "loso_shap" / "reports" / "oof_metrics_by_experiment.csv"
LOCO_PATH = ROOT / "results" / "loco_shap" / "reports" / "oof_metrics_by_experiment.csv"
OUTPUT_STEM = config.FINAL_MAIN_DIR / "Figure2_model_performance"
VALUES_PATH = config.FINAL_MAIN_DIR / "Figure2_model_performance_values.csv"

RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
RESPONSE_LABELS = {
    "AMF_AMF": "AM fungal diversity",
    "nlfa_16_1w5": "Storage-associated biomass (NLFA)",
    "plfa_s16_1w5": "Structural biomass (PLFA)",
}
PREDICTOR_SETS = [
    "env_only",
    "baseline_only",
    "alpha",
    "dark",
    "alpha__dark",
    "pool",
    "completeness",
    "pool__completeness",
]
PREDICTOR_LABELS = {
    "env_only": "Environment only",
    "baseline_only": "Environment + ITS",
    "alpha": "Local richness",
    "dark": "Dark diversity",
    "alpha__dark": "Richness + dark",
    "pool": "Species pool",
    "completeness": "Completeness",
    "pool__completeness": "Pool + completeness",
}
PLOT_PREDICTOR_LABELS = {
    "env_only": "Environment\nonly",
    "baseline_only": "Environment\n+ ITS",
    "alpha": "Local\nrichness",
    "dark": "Dark\ndiversity",
    "alpha__dark": "Richness\n+ dark",
    "pool": "Species\npool",
    "completeness": "Completeness",
    "pool__completeness": "Pool +\ncompleteness",
}
VALIDATIONS = ["80/20", "LOSO", "LOCO"]
VALIDATION_COLORS = {"80/20": "#0072B2", "LOSO": "#E69F00", "LOCO": "#009E73"}
VALIDATION_LABELS = {
    "80/20": "80/20 repeated splits",
    "LOSO": "LOSO",
    "LOCO": "LOCO",
}
Y_LIMITS = (-0.25, 0.37)


def _read_results() -> pd.DataFrame:
    sources = [
        (C100_PATH, "80/20", "r2_mean"),
        (LOSO_PATH, "LOSO", "pooled_oof_r2"),
        (LOCO_PATH, "LOCO", "pooled_oof_r2"),
    ]
    tables = []
    for path, validation, value_column in sources:
        if not path.exists():
            raise FileNotFoundError(f"Required Figure 2 analytical output is missing: {path}")
        table = pd.read_csv(path)
        required_columns = {"response", "predictor_set", value_column}
        missing_columns = required_columns.difference(table.columns)
        if missing_columns:
            raise ValueError(f"{path} is missing required columns: {sorted(missing_columns)}")
        table = table[["response", "predictor_set", value_column]].copy()
        table = table.rename(columns={value_column: "r2"})
        table["validation_approach"] = validation
        tables.append(table)

    results = pd.concat(tables, ignore_index=True)
    results["r2"] = pd.to_numeric(results["r2"], errors="raise")
    expected = pd.MultiIndex.from_product(
        [RESPONSES, PREDICTOR_SETS, VALIDATIONS],
        names=["response", "predictor_set", "validation_approach"],
    )
    observed = pd.MultiIndex.from_frame(results[["response", "predictor_set", "validation_approach"]])
    if observed.has_duplicates:
        duplicates = results.loc[observed.duplicated(keep=False), ["response", "predictor_set", "validation_approach"]]
        raise ValueError(f"Duplicate Figure 2 result rows found:\n{duplicates.to_string(index=False)}")
    if set(observed) != set(expected):
        missing = expected.difference(observed)
        unexpected = observed.difference(expected)
        raise ValueError(
            "Figure 2 result grid does not contain exactly 72 expected values. "
            f"Missing: {list(missing)}; unexpected: {list(unexpected)}"
        )

    results["response"] = pd.Categorical(results["response"], categories=RESPONSES, ordered=True)
    results["predictor_set"] = pd.Categorical(results["predictor_set"], categories=PREDICTOR_SETS, ordered=True)
    results["validation_approach"] = pd.Categorical(
        results["validation_approach"], categories=VALIDATIONS, ordered=True
    )
    results = results.sort_values(["response", "predictor_set", "validation_approach"]).reset_index(drop=True)
    max_r2 = results.groupby(["response", "validation_approach"], observed=True)["r2"].transform("max")
    results["is_best_model"] = results["r2"].eq(max_r2)
    results["response_label"] = results["response"].map(RESPONSE_LABELS)
    results["predictor_label"] = results["predictor_set"].map(PREDICTOR_LABELS)
    return results


def _group_positions() -> np.ndarray:
    return np.array([0.0, 1.65, 3.45, 4.70, 5.95, 7.20, 8.45, 9.70])


def _draw_group_annotations(ax: plt.Axes, positions: np.ndarray) -> None:
    transform = ax.get_xaxis_transform()
    annotation_y = -0.29
    text_y = -0.38
    for start, end, label in [
        (positions[0] - 0.48, positions[1] + 0.48, "Baseline models"),
        (positions[2] - 0.48, positions[-1] + 0.48, "Plant diversity models (all include Environment + ITS)"),
    ]:
        ax.plot([start, end], [annotation_y, annotation_y], color="#4a4a4a", linewidth=0.8, transform=transform, clip_on=False)
        ax.plot([start, start], [annotation_y, annotation_y + 0.035], color="#4a4a4a", linewidth=0.8, transform=transform, clip_on=False)
        ax.plot([end, end], [annotation_y, annotation_y + 0.035], color="#4a4a4a", linewidth=0.8, transform=transform, clip_on=False)
        ax.text((start + end) / 2, text_y, label, transform=transform, ha="center", va="top", fontsize=7.6)


def _normalize_svg(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def _plot(results: pd.DataFrame) -> None:
    positions = _group_positions()
    offsets = np.array([-0.25, 0.0, 0.25])
    bar_width = 0.22
    marker_offset = 0.013

    fig, axes = plt.subplots(3, 1, figsize=(7.15, 8.45), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.99, bottom=0.245, top=0.875, hspace=0.42)

    for panel_index, (ax, response) in enumerate(zip(axes, RESPONSES, strict=True)):
        panel_data = results.loc[results["response"].eq(response)]
        for method_index, validation in enumerate(VALIDATIONS):
            method_data = panel_data.loc[panel_data["validation_approach"].eq(validation)].set_index("predictor_set")
            values = method_data.loc[PREDICTOR_SETS, "r2"].to_numpy(dtype=float)
            ax.bar(
                positions + offsets[method_index],
                values,
                width=bar_width,
                color=VALIDATION_COLORS[validation],
                edgecolor="none",
                zorder=3,
            )
            best_indices = np.flatnonzero(method_data.loc[PREDICTOR_SETS, "is_best_model"].to_numpy(dtype=bool))
            for best_index in best_indices:
                marker_y = values[best_index] + marker_offset if values[best_index] >= 0 else marker_offset
                ax.scatter(
                    positions[best_index] + offsets[method_index],
                    marker_y,
                    marker="D",
                    s=19,
                    color="black",
                    linewidths=0,
                    zorder=5,
                )

        ax.axhline(0, color="#4a4a4a", linewidth=0.9, linestyle=(0, (4, 3)), zorder=4)
        ax.axvline((positions[1] + positions[2]) / 2, color="#a8a8a8", linewidth=0.7, linestyle=(0, (2, 3)), zorder=2)
        ax.set_ylim(Y_LIMITS)
        ax.set_yticks(np.arange(-0.2, 0.31, 0.1))
        ax.grid(axis="y", color="#d9d9d9", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=8.5, length=2.5, color="#777777")
        ax.tick_params(axis="x", length=0)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#777777")
        ax.spines["left"].set_linewidth(0.65)
        ax.text(
            0.0,
            1.045,
            f"{'ABC'[panel_index]}. {RESPONSE_LABELS[response]}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10.2,
            fontweight="bold",
        )

    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels([PLOT_PREDICTOR_LABELS[item] for item in PREDICTOR_SETS], fontsize=8.2, linespacing=0.95)
    _draw_group_annotations(axes[-1], positions)
    axes[-1].set_xlim(positions[0] - 0.65, positions[-1] + 0.65)
    fig.supylabel("Out-of-sample R²", x=0.015, fontsize=10.5)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=VALIDATION_COLORS[validation], label=VALIDATION_LABELS[validation])
        for validation in VALIDATIONS
    ]
    legend_handles.append(Line2D([0], [0], marker="D", color="black", linestyle="None", markersize=4.3, label="Highest R²"))
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=8.6,
        handlelength=1.15,
        handletextpad=0.45,
        columnspacing=1.35,
        bbox_to_anchor=(0.55, 0.985),
    )

    OUTPUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    _normalize_svg(OUTPUT_STEM.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    results = _read_results()
    values = results[
        [
            "response",
            "response_label",
            "predictor_set",
            "predictor_label",
            "validation_approach",
            "r2",
            "is_best_model",
        ]
    ].copy()
    values.to_csv(VALUES_PATH, index=False)
    _plot(results)
    print(f"Validated and wrote {len(values)} Figure 2 values to {VALUES_PATH}")
    print(f"Wrote {OUTPUT_STEM.with_suffix('.png')}")


if __name__ == "__main__":
    main()
