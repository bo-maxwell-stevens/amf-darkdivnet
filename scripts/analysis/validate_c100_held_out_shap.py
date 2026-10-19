#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config  # noqa: E402


EXPERIMENTS = ["AMF_AMF__alpha__dark", "nlfa_16_1w5__alpha__dark", "plfa_s16_1w5__alpha__dark"]
EXPECTED_TEST_ROWS = {"AMF_AMF__alpha__dark": 16, "nlfa_16_1w5__alpha__dark": 14, "plfa_s16_1w5__alpha__dark": 14}


def main() -> None:
    runs_root = ROOT / "results" / "common_split_runs" / "C_100"
    summary_path = ROOT / "results" / "common_split_reports" / "summary_B_10_and_C_100.csv"
    failures: list[str] = []
    metrics_rows: list[dict[str, object]] = []
    for experiment_id in EXPERIMENTS:
        for split_id in range(1, 101):
            split_dir = runs_root / experiment_id / f"split_{split_id:03d}"
            required = ["metrics.json", "test_predictions.csv", "held_out_features.csv", "held_out_shap.csv", "complete.json"]
            missing = [name for name in required if not (split_dir / name).exists()]
            if missing:
                failures.append(f"{experiment_id} split {split_id:03d}: missing {', '.join(missing)}")
                continue
            complete = json.loads((split_dir / "complete.json").read_text(encoding="utf-8"))
            if not complete.get("held_out_shap_saved"):
                failures.append(f"{experiment_id} split {split_id:03d}: completion marker lacks held-out SHAP")
            predictions = pd.read_csv(split_dir / "test_predictions.csv")
            features = pd.read_csv(split_dir / "held_out_features.csv")
            shap_values = pd.read_csv(split_dir / "held_out_shap.csv")
            ids = predictions["sample_id"].astype(str)
            if len(predictions) != EXPECTED_TEST_ROWS[experiment_id] or not ids.equals(features["sample_id"].astype(str)) or not ids.equals(shap_values["sample_id"].astype(str)):
                failures.append(f"{experiment_id} split {split_id:03d}: held-out IDs or row counts differ")
            metrics_rows.append({"experiment_id": experiment_id, "test_r2": json.loads((split_dir / "metrics.json").read_text(encoding="utf-8"))["test_r2"]})
    if failures:
        raise RuntimeError("C_100 held-out SHAP validation failed:\n" + "\n".join(failures[:20]))
    actual = pd.DataFrame(metrics_rows).groupby("experiment_id")["test_r2"].mean()
    summary = pd.read_csv(summary_path)
    stored = summary.loc[(summary["analysis_set"].eq("C_100")) & (summary["predictor_set"].eq("alpha__dark"))].assign(experiment_id=lambda frame: frame["response"] + "__" + frame["predictor_set"]).set_index("experiment_id")["r2_mean"]
    if not actual.index.equals(stored.index) or not (actual - stored).abs().lt(1e-12).all():
        raise RuntimeError(f"C_100 metric mismatch:\nactual={actual}\nstored={stored}")
    print(f"Validated {len(metrics_rows)} held-out SHAP tasks; C_100 mean test R2 values are unchanged.")


if __name__ == "__main__":
    main()
