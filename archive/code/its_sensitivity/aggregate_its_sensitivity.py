#!/usr/bin/env python3
"""Aggregate raw-ITS sensitivity tasks and paired C_100 reference comparisons."""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.common_splits import read_split
from src.data import load_dataset


RESULTS_ROOT = config.REPO_ROOT / "results" / "its_sensitivity_models"
RUNS_ROOT = RESULTS_ROOT / "runs"
REPORTS_ROOT = RESULTS_ROOT / "reports"
PRIMARY_RUNS_ROOT = config.REPO_ROOT / "results" / "common_split_runs" / "C_100"
TASK_MANIFEST = RESULTS_ROOT / "task_manifest.csv"
PREDICTOR_SETS = ["baseline_only", "alpha", "dark", "alpha__dark", "pool", "pool__completeness"]
PRIMARY_RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]


def _valid_sensitivity_task(path: Path) -> bool:
    required = [path / name for name in ["complete.json", "metrics.json", "test_predictions.csv"]]
    if not all(item.exists() for item in required):
        return False
    try:
        return json.loads(required[0].read_text(encoding="utf-8")).get("smoke_test") is False
    except (json.JSONDecodeError, OSError):
        return False


def _read_sensitivity_tasks(manifest: pd.DataFrame) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[tuple[str, str, str, int], pd.DataFrame]]:
    rows: list[dict[str, object]] = []
    missing: list[dict[str, object]] = []
    predictions: dict[tuple[str, str, str, int], pd.DataFrame] = {}
    for task in manifest.itertuples(index=False):
        output_dir = RUNS_ROOT / task.scenario / task.experiment_id / f"split_{task.split_id:03d}"
        if not _valid_sensitivity_task(output_dir):
            missing.append({"task_id": task.task_id, "expected_output_dir": str(output_dir)})
            continue
        metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        prediction = pd.read_csv(output_dir / "test_predictions.csv", dtype={"sample_id": str})
        key = (task.scenario, task.response, task.predictor_set, task.split_id)
        predictions[key] = prediction
        rows.append({"task_source": "new", **task._asdict(), **metrics})
    return rows, missing, predictions


def _read_primary_reference(predictions: dict[tuple[str, str, str, int], pd.DataFrame]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    primary_data = load_dataset().set_index("SampleID_x")
    for response in PRIMARY_RESPONSES:
        for predictor_set in PREDICTOR_SETS:
            experiment_id = f"{response}__{predictor_set}"
            for split_id in range(1, 21):
                output_dir = PRIMARY_RUNS_ROOT / experiment_id / f"split_{split_id:03d}"
                metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
                prediction = pd.read_csv(output_dir / "test_predictions.csv", dtype={"sample_id": str})
                train_ids, test_ids = read_split(config.REPO_ROOT / "results" / "common_splits", response, split_id)
                y_train = pd.to_numeric(primary_data.loc[train_ids, response], errors="coerce")
                y_test = pd.to_numeric(primary_data.loc[test_ids, response], errors="coerce")
                if y_train.isna().any() or y_test.isna().any():
                    raise ValueError(f"Primary C_100 split has missing response values: {response} split {split_id}")
                baseline_prediction = np.full(len(y_test), float(y_train.mean()))
                baseline = {
                    "train_mean": float(y_train.mean()),
                    "test_r2": float(r2_score(y_test, baseline_prediction)),
                    "test_rmse": float(mean_squared_error(y_test, baseline_prediction) ** 0.5),
                    "test_mae": float(np.abs(y_test - baseline_prediction).mean()),
                }
                key = ("S0", response, predictor_set, split_id)
                predictions[key] = prediction
                rows.append(
                    {
                        "task_source": "reused_C100",
                        "task_id": np.nan,
                        "scenario": "S0",
                        "response": response,
                        "predictor_set": predictor_set,
                        "split_id": split_id,
                        "experiment_id": f"S0__{experiment_id}",
                        "training_mean_baseline": baseline,
                        **metrics,
                    }
                )
    return rows


def _summary(tasks: pd.DataFrame, predictions: dict[tuple[str, str, str, int], pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scenario, response, predictor_set), frame in tasks.groupby(["scenario", "response", "predictor_set"]):
        frames = [predictions[(scenario, response, predictor_set, int(split_id))] for split_id in frame["split_id"]]
        pooled = pd.concat(frames, ignore_index=True)
        baseline_source = frame.get("training_mean_baseline", pd.Series(np.nan, index=frame.index))
        baseline_r2 = baseline_source.map(lambda value: value.get("test_r2") if isinstance(value, dict) else np.nan)
        row = {
            "scenario": scenario,
            "response": response,
            "predictor_set": predictor_set,
            "n_completed_splits": int(frame["split_id"].nunique()),
            "r2_mean": float(frame["test_r2"].mean()),
            "r2_median": float(frame["test_r2"].median()),
            "r2_sd": float(frame["test_r2"].std(ddof=0)),
            "rmse_mean": float(frame["test_rmse"].mean()),
            "rmse_median": float(frame["test_rmse"].median()),
            "pooled_r2": float(r2_score(pooled["y_true"], pooled["y_pred"])),
            "pooled_rmse": float(mean_squared_error(pooled["y_true"], pooled["y_pred"]) ** 0.5),
            "n_splits_r2_positive": int(frame["test_r2"].gt(0).sum()),
            "training_mean_baseline_r2_mean": float(baseline_r2.mean()),
            "model_minus_training_mean_baseline_r2": float(frame["test_r2"].mean() - baseline_r2.mean()),
        }
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["model_rank"] = summary.groupby(["scenario", "response"])["r2_mean"].rank(ascending=False, method="min").astype(int)
    return summary.sort_values(["scenario", "response", "model_rank"])


def _paired(tasks: pd.DataFrame, predictions: dict[tuple[str, str, str, int], pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    comparisons: list[tuple[str, str, str, str, str]] = []
    for response in sorted(tasks["response"].unique()):
        for predictor_set in PREDICTOR_SETS:
            for left, right in [("S0", "S1_raw_q1"), ("S0", "S2_raw_q0"), ("S1_raw_q1", "S2_raw_q0")]:
                comparisons.append(("its_scenario", response, left, right, predictor_set))
    plant_pairs = [("alpha__dark", "pool"), ("alpha__dark", "pool__completeness"), ("alpha__dark", "alpha"), ("alpha__dark", "dark")]
    for scenario, response in tasks[["scenario", "response"]].drop_duplicates().itertuples(index=False):
        for left, right in plant_pairs:
            comparisons.append(("plant_representation", response, left, right, scenario))
        comparisons.append(("plant_vs_baseline", response, "alpha__dark", "baseline_only", scenario))
    for comparison_type, response, left, right, context in comparisons:
        if comparison_type == "its_scenario":
            left_rows = tasks.loc[(tasks["scenario"] == left) & (tasks["response"] == response) & (tasks["predictor_set"] == context)]
            right_rows = tasks.loc[(tasks["scenario"] == right) & (tasks["response"] == response) & (tasks["predictor_set"] == context)]
            label = context
        else:
            left_rows = tasks.loc[(tasks["scenario"] == context) & (tasks["response"] == response) & (tasks["predictor_set"] == left)]
            right_rows = tasks.loc[(tasks["scenario"] == context) & (tasks["response"] == response) & (tasks["predictor_set"] == right)]
            label = context
        left_rows = left_rows.set_index("split_id")
        right_rows = right_rows.set_index("split_id")
        shared = left_rows.index.intersection(right_rows.index)
        if not len(shared):
            continue
        for split_id in shared:
            left_key = (left_rows.loc[split_id, "scenario"], response, left_rows.loc[split_id, "predictor_set"], int(split_id))
            right_key = (right_rows.loc[split_id, "scenario"], response, right_rows.loc[split_id, "predictor_set"], int(split_id))
            if set(predictions[left_key]["sample_id"]) != set(predictions[right_key]["sample_id"]):
                raise ValueError(f"Paired comparison has different held-out IDs: {left_key} vs {right_key}")
        delta_r2 = left_rows.loc[shared, "test_r2"] - right_rows.loc[shared, "test_r2"]
        delta_rmse = left_rows.loc[shared, "test_rmse"] - right_rows.loc[shared, "test_rmse"]
        rows.append(
            {
                "comparison_type": comparison_type,
                "response": response,
                "comparison_context": label,
                "model_a": left,
                "model_b": right,
                "n_paired_splits": len(shared),
                "r2_delta_mean": float(delta_r2.mean()),
                "r2_delta_median": float(delta_r2.median()),
                "r2_delta_sd": float(delta_r2.std(ddof=0)),
                "model_a_wins": int(delta_r2.gt(0).sum()),
                "model_b_wins": int(delta_r2.lt(0).sum()),
                "ties": int(delta_r2.eq(0).sum()),
                "rmse_delta_mean": float(delta_rmse.mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    manifest = pd.read_csv(TASK_MANIFEST)
    new_rows, missing, predictions = _read_sensitivity_tasks(manifest)
    reference_rows = _read_primary_reference(predictions)
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(missing).to_csv(REPORTS_ROOT / "missing_new_tasks.csv", index=False)
    tasks = pd.DataFrame([*new_rows, *reference_rows])
    if tasks.empty:
        raise RuntimeError("No tasks available for aggregation.")
    tasks.to_csv(REPORTS_ROOT / "task_metrics.csv", index=False)
    summary = _summary(tasks, predictions)
    summary.to_csv(REPORTS_ROOT / "model_summary.csv", index=False)
    _paired(tasks, predictions).to_csv(REPORTS_ROOT / "paired_comparisons.csv", index=False)
    if not summary.empty:
        pivot = summary.pivot(index="predictor_set", columns=["scenario", "response"], values="r2_mean")
        fig, ax = plt.subplots(figsize=(max(9, len(pivot.columns) * 1.1), 4.5))
        image = ax.imshow(pivot, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(pivot.columns)), [f"{scenario}\n{response}" for scenario, response in pivot.columns], rotation=45, ha="right")
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        ax.set_title("Mean held-out R2 across 20 overlapping common splits")
        fig.colorbar(image, ax=ax, label="Mean held-out R2")
        fig.tight_layout()
        fig.savefig(REPORTS_ROOT / "mean_r2_heatmap.png", dpi=180)
        plt.close(fig)
    print(f"Wrote sensitivity reports to {REPORTS_ROOT}; missing new tasks: {len(missing)}")


if __name__ == "__main__":
    main()
