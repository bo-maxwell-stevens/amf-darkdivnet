#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config


RUNS_ROOT = config.REPO_ROOT / "results" / "common_split_runs" / "C_100"
TABLES_ROOT = config.REPO_ROOT / "results" / "common_split_reports"


def _summary(tasks: pd.DataFrame, label: str) -> pd.DataFrame:
    subset = tasks.loc[tasks["split_id"] <= (10 if label == "B_10" else 100)].copy()
    rows: list[dict[str, object]] = []
    for (response, predictor_set), group in subset.groupby(["response", "predictor_set"]):
        row: dict[str, object] = {
            "analysis_set": label,
            "response": response,
            "predictor_set": predictor_set,
            "n_completed": int(group["split_id"].nunique()),
        }
        for metric in ["test_r2", "test_rmse", "test_mae", "test_spearman", "best_cv_r2"]:
            values = group[metric]
            label_prefix = metric.replace("test_", "")
            row[f"{label_prefix}_mean"] = float(values.mean())
            row[f"{label_prefix}_sd"] = float(values.std(ddof=0))
            row[f"{label_prefix}_median"] = float(values.median())
            row[f"{label_prefix}_q025"] = float(values.quantile(0.025))
            row[f"{label_prefix}_q975"] = float(values.quantile(0.975))
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_comparisons(tasks: pd.DataFrame, label: str) -> pd.DataFrame:
    subset = tasks.loc[tasks["split_id"] <= (10 if label == "B_10" else 100)].copy()
    rows: list[dict[str, object]] = []
    for response, response_tasks in subset.groupby("response"):
        predictor_sets = sorted(response_tasks["predictor_set"].unique())
        for left_idx, left in enumerate(predictor_sets):
            for right in predictor_sets[left_idx + 1 :]:
                left_scores = response_tasks.loc[response_tasks["predictor_set"] == left].set_index("split_id")
                right_scores = response_tasks.loc[response_tasks["predictor_set"] == right].set_index("split_id")
                shared = left_scores.index.intersection(right_scores.index)
                if shared.empty:
                    continue
                r2_delta = left_scores.loc[shared, "test_r2"] - right_scores.loc[shared, "test_r2"]
                rmse_delta = left_scores.loc[shared, "test_rmse"] - right_scores.loc[shared, "test_rmse"]
                rows.append(
                    {
                        "analysis_set": label,
                        "response": response,
                        "model_a": left,
                        "model_b": right,
                        "n_paired_splits": len(shared),
                        "r2_delta_mean": float(r2_delta.mean()),
                        "r2_delta_sd": float(r2_delta.std(ddof=0)),
                        "r2_delta_median": float(r2_delta.median()),
                        "model_a_r2_wins": int((r2_delta > 0).sum()),
                        "model_b_r2_wins": int((r2_delta < 0).sum()),
                        "r2_ties": int((r2_delta == 0).sum()),
                        "model_a_r2_win_pct": float((r2_delta > 0).mean() * 100),
                        "rmse_delta_mean": float(rmse_delta.mean()),
                        "rmse_delta_sd": float(rmse_delta.std(ddof=0)),
                        "rmse_delta_median": float(rmse_delta.median()),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    rows: list[dict[str, object]] = []
    missing: list[dict[str, object]] = []
    for experiment in config.EXPERIMENTS:
        for split_id in range(1, 101):
            metrics_path = RUNS_ROOT / experiment["experiment_id"] / f"split_{split_id:03d}" / "metrics.json"
            if not metrics_path.exists():
                missing.append({"experiment_id": experiment["experiment_id"], "split_id": split_id})
                continue
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            rows.append({**experiment, "split_id": split_id, **metrics})
    TABLES_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(missing).to_csv(TABLES_ROOT / "missing_tasks.csv", index=False)
    if not rows:
        raise RuntimeError(f"No completed common-split tasks found under {RUNS_ROOT}")
    tasks = pd.DataFrame(rows).sort_values(["response", "predictor_set", "split_id"])
    tasks.to_csv(TABLES_ROOT / "task_metrics_C_100.csv", index=False)
    summaries = pd.concat([_summary(tasks, "B_10"), _summary(tasks, "C_100")], ignore_index=True)
    summaries.to_csv(
        TABLES_ROOT / "summary_B_10_and_C_100.csv", index=False
    )
    best = summaries.loc[summaries.groupby(["analysis_set", "response"])["r2_mean"].idxmax()]
    best.to_csv(TABLES_ROOT / "best_predictor_set_by_response.csv", index=False)
    pd.concat([_paired_comparisons(tasks, "B_10"), _paired_comparisons(tasks, "C_100")], ignore_index=True).to_csv(
        TABLES_ROOT / "paired_predictor_set_comparisons.csv", index=False
    )
    print(f"Wrote common-split reports to {TABLES_ROOT}; missing tasks: {len(missing)}")


if __name__ == "__main__":
    main()
