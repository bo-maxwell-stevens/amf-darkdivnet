#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config
from src.common_splits import eligible_sample_ids
from src.data import load_dataset


SUPPLEMENT_DIR = config.FINAL_SUPPLEMENT_DIR
OUTPUT_PATH = SUPPLEMENT_DIR / "FigureS2_amf_biomass_proxy_scatterplots.png"
EXPECTED_COHORT_SIZES = {"AMF_AMF": 78, "plfa_s16_1w5": 69}


def _cohort(response: str) -> pd.DataFrame:
    data = load_dataset()
    sample_ids = data["SampleID_x"].astype(str)
    if sample_ids.duplicated().any():
        raise ValueError("Model dataset contains duplicate SampleID_x values.")
    eligible_ids = eligible_sample_ids(data, response)
    cohort = data.loc[sample_ids.isin(eligible_ids)].copy()
    if len(cohort) != EXPECTED_COHORT_SIZES[response]:
        raise ValueError(
            f"Unexpected C_100 cohort size for {response}: {len(cohort)} "
            f"(expected {EXPECTED_COHORT_SIZES[response]})."
        )
    if set(cohort["SampleID_x"].astype(str)) != set(eligible_ids):
        raise ValueError(f"C_100 cohort membership mismatch for {response}.")
    return cohort


def _format_p_value(value: float) -> str:
    return "p<0.001" if value < 0.001 else f"p={value:.3f}"


def _plot_panel(
    ax: plt.Axes,
    panel_label: str,
    cohort: pd.DataFrame,
    predictor: str,
    response: str,
    x_label: str,
    y_label: str,
) -> dict[str, object]:
    frame = cohort[[predictor, response]].copy()
    frame[predictor] = pd.to_numeric(frame[predictor], errors="coerce")
    frame[response] = pd.to_numeric(frame[response], errors="coerce")
    frame = frame.dropna()
    if len(frame) != len(cohort):
        raise ValueError(f"Missing plotted values for {predictor} versus {response}.")
    if frame[predictor].nunique() < 2 or frame[response].nunique() < 2:
        raise ValueError(f"Insufficient variation for {predictor} versus {response}.")

    correlation, p_value = pearsonr(frame[predictor], frame[response])
    coefficients = np.polyfit(frame[predictor], frame[response], deg=1)
    x_values = np.linspace(frame[predictor].min(), frame[predictor].max(), 200)

    ax.scatter(
        frame[predictor],
        frame[response],
        s=30,
        alpha=0.72,
        color="#2f6f62",
        edgecolors="white",
        linewidths=0.35,
    )
    ax.plot(x_values, np.polyval(coefficients, x_values), color="#b4543a", linewidth=2.0)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.text(0.02, 0.98, panel_label, transform=ax.transAxes, ha="left", va="top", fontsize=14, fontweight="bold")
    ax.text(
        0.98,
        0.98,
        f"n={len(frame)}\nPearson r={correlation:.2f}\n{_format_p_value(float(p_value))}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
    )
    ax.grid(alpha=0.18, linewidth=0.55)
    ax.tick_params(labelsize=9)
    ax.margins(x=0.04, y=0.07)
    return {
        "panel": panel_label,
        "predictor": predictor,
        "response": response,
        "n": len(frame),
        "pearson_r": float(correlation),
        "pearson_p": float(p_value),
    }


def main() -> None:
    amf_cohort = _cohort("AMF_AMF")
    plfa_cohort = _cohort("plfa_s16_1w5")
    panels = [
        ("A", amf_cohort, "alpha", "AMF_AMF", "Local plant richness", "AM fungal effective number of species (Hill q = 1)"),
        ("B", amf_cohort, "dark", "AMF_AMF", "Plant dark diversity", "AM fungal effective number of species (Hill q = 1)"),
        ("C", amf_cohort, "pool", "AMF_AMF", "Plant species-pool size", "AM fungal effective number of species (Hill q = 1)"),
        ("D", plfa_cohort, "C_pct", "plfa_s16_1w5", "Soil carbon (%)", "PLFA 16:1ω5 concentration"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0), dpi=300)
    results = []
    for ax, panel in zip(axes.ravel(), panels, strict=True):
        results.append(_plot_panel(ax, *panel))
    fig.tight_layout()
    SUPPLEMENT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_PATH.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    for result in results:
        print(
            f"{result['panel']}: n={result['n']}, r={result['pearson_r']:.6f}, "
            f"p={result['pearson_p']:.6g}"
        )
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
