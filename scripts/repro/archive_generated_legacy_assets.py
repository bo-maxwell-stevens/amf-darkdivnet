#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "archive" / "generated" / "publication_cleanup_2026-10-27"


def _move(relative_path: str) -> None:
    source = ROOT / relative_path
    if not source.exists():
        return
    destination = ARCHIVE / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Archive destination already exists: {destination}")
    shutil.move(str(source), str(destination))


def _archive_b10() -> None:
    reports = ROOT / "results" / "common_split_reports"
    destination = ARCHIVE / "b10_nested_sensitivity"
    destination.mkdir(parents=True, exist_ok=True)
    summary = reports / "summary_B_10_and_C_100.csv"
    paired = reports / "paired_predictor_set_comparisons.csv"
    if summary.exists():
        pd.read_csv(summary).query("analysis_set == 'B_10'").to_csv(destination / "summary_B10.csv", index=False)
        _move("results/common_split_reports/summary_B_10_and_C_100.csv")
    if paired.exists():
        pd.read_csv(paired).query("analysis_set == 'B_10'").to_csv(destination / "paired_comparisons_B10.csv", index=False)
        _move("results/common_split_reports/paired_predictor_set_comparisons.csv")
    _move("results/common_split_reports/final_comparison")


def main() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    _archive_b10()
    for relative_path in [
        "Output_AMF_analysis_ML",
        "Output_AMF_analysis_ML_no_clr",
        "comparison_outputs",
        "results/archive_10_splits_unpaired",
        "results/its_sensitivity_design",
        "results/its_sensitivity_models",
        "results/loso_smoke",
        "results/loso_smoke_v2",
        "results/loco_smoke",
        "AMF_analysis_ML/logs",
        "diagnostics/amf_audit_output",
    ]:
        _move(relative_path)


if __name__ == "__main__":
    main()
