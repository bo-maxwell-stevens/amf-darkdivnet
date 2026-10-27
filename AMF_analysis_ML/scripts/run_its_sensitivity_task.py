#!/usr/bin/env python3
"""Run one restartable raw-ITS sensitivity model task on a saved common split."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.common_splits import read_split
from src.data import prepare_experiment_data
from src.model import TrainingOptions
from src.model import run_common_split_task
from src.utils import get_slurm_cpus
from src.utils import set_thread_env_vars
from src.utils import setup_logger


RESULTS_ROOT = config.REPO_ROOT / "results" / "its_sensitivity_models"
MANIFEST_PATH = RESULTS_ROOT / "task_manifest.csv"
INPUTS_ROOT = RESULTS_ROOT / "inputs"
RUNS_ROOT = RESULTS_ROOT / "runs"


def _normalize_id(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _task_is_valid(output_dir: Path, task: pd.Series) -> bool:
    complete_path = output_dir / "complete.json"
    metrics_path = output_dir / "metrics.json"
    predictions_path = output_dir / "test_predictions.csv"
    if not all(path.exists() for path in [complete_path, metrics_path, predictions_path]):
        return False
    try:
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        predictions = pd.read_csv(predictions_path)
    except (json.JSONDecodeError, OSError, ValueError):
        return False
    expected = {key: str(task[key]) for key in ["scenario", "response", "predictor_set", "experiment_id"]}
    if any(str(complete.get(key)) != value for key, value in expected.items()):
        return False
    if complete.get("smoke_test") is not False:
        return False
    if int(complete.get("split_id", -1)) != int(task["split_id"]):
        return False
    required_metrics = {"test_r2", "test_rmse", "test_mae", "best_params", "training_mean_baseline"}
    return required_metrics.issubset(metrics) and {"sample_id", "y_true", "y_pred", "residual"}.issubset(predictions.columns)


def _input_path(scenario: str) -> Path:
    return INPUTS_ROOT / ("model_input_S0_amf_q0.csv" if scenario == "S0" else f"model_input_{scenario}.csv")


def _load_task(task_id: int) -> pd.Series:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Task manifest not found: {MANIFEST_PATH}")
    manifest = pd.read_csv(MANIFEST_PATH)
    matches = manifest.loc[manifest["task_id"].eq(task_id)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one task_id={task_id} in {MANIFEST_PATH}")
    return matches.iloc[0]


def _baseline_metrics(y_train: pd.Series, y_test: pd.Series) -> dict[str, float]:
    predicted = np.full(len(y_test), float(y_train.mean()))
    return {
        "train_mean": float(y_train.mean()),
        "test_r2": float(r2_score(y_test, predicted)),
        "test_rmse": float(mean_squared_error(y_test, predicted) ** 0.5),
        "test_mae": float(mean_absolute_error(y_test, predicted)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one ITS sensitivity task.")
    parser.add_argument("--task-id", required=True, type=int)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    task = _load_task(args.task_id)
    output_dir = RUNS_ROOT / str(task["scenario"]) / str(task["experiment_id"]) / f"split_{int(task['split_id']):03d}"
    if _task_is_valid(output_dir, task):
        print(f"Already complete and valid; skipping {output_dir}")
        return
    lock_dir = output_dir.with_name(output_dir.name + ".lock")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_dir.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Task is already running or has a stale lock: {lock_dir}") from exc
    try:
        input_path = _input_path(str(task["scenario"]))
        if not input_path.exists():
            raise FileNotFoundError(f"Scenario input missing: {input_path}")
        df_raw = pd.read_csv(input_path)
        if "SampleID_x" not in df_raw.columns:
            raise ValueError(f"Scenario input lacks SampleID_x: {input_path}")
        sample_keys = df_raw["SampleID_x"].map(_normalize_id)
        if sample_keys.duplicated().any():
            raise ValueError(f"Scenario input duplicates SampleID_x after normalization: {input_path}")
        df_raw = df_raw.loc[~sample_keys.eq("d122n1")].copy()
        split_response = str(task["split_source_response"])
        train_ids, test_ids = read_split(config.REPO_ROOT / "results" / "common_splits", split_response, int(task["split_id"]))
        cohort_ids: set[str] = set()
        for split_id in range(1, 21):
            train, test = read_split(config.REPO_ROOT / "results" / "common_splits", split_response, split_id)
            cohort_ids.update(train)
            cohort_ids.update(test)
        df_raw = df_raw.loc[df_raw["SampleID_x"].astype(str).isin(cohort_ids)].copy()
        prepared = prepare_experiment_data(df_raw, str(task["response"]), str(task["predictor_set"]))
        sample_ids = prepared.df["SampleID_x"].astype(str)
        if set(sample_ids) != cohort_ids:
            missing = sorted(cohort_ids - set(sample_ids))
            unexpected = sorted(set(sample_ids) - cohort_ids)
            raise ValueError(
                f"Scenario cohort differs from saved {split_response} split cohort; missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        indexed_x = prepared.x.copy()
        indexed_x.index = sample_ids
        indexed_y = prepared.y.copy()
        indexed_y.index = sample_ids
        missing_ids = (set(train_ids) | set(test_ids)) - set(sample_ids)
        if missing_ids:
            raise ValueError(f"Saved split contains unavailable scenario IDs: {sorted(missing_ids)[:5]}")
        options = TrainingOptions(
            n_iter=config.SMOKE_N_ITER if args.smoke_test else config.DEFAULT_N_ITER,
            n_perm_repeats=config.SMOKE_N_PERM_REPEATS if args.smoke_test else config.DEFAULT_N_PERM_REPEATS,
            n_repeats=1,
            smoke_test=args.smoke_test,
        )
        set_thread_env_vars()
        logger = setup_logger("run_its_sensitivity_task")
        logger.info("Running sensitivity task %s", task["experiment_id"])
        started = time.monotonic()
        result = run_common_split_task(
            x_train_raw=indexed_x.loc[train_ids],
            x_test_raw=indexed_x.loc[test_ids],
            y_train=indexed_y.loc[train_ids],
            y_test=indexed_y.loc[test_ids],
            test_sample_ids=pd.Series(test_ids),
            n_jobs=get_slurm_cpus(default=1),
            options=options,
            random_state=config.RANDOM_SEED_BASE + int(task["split_id"]),
        )
        metrics = result["metrics"]
        metrics["selected_features_post_corr"] = [
            predictor for predictor in prepared.predictors if predictor not in set(metrics["corr_dropped"])
        ]
        metrics["training_mean_baseline"] = _baseline_metrics(indexed_y.loc[train_ids], indexed_y.loc[test_ids])
        metrics["scenario"] = str(task["scenario"])
        metrics["response"] = str(task["response"])
        metrics["predictor_set"] = str(task["predictor_set"])
        metrics["experiment_id"] = str(task["experiment_id"])
        metrics["split_id"] = int(task["split_id"])
        metrics["runtime_seconds"] = time.monotonic() - started
        output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(metrics, output_dir / "metrics.json")
        _atomic_csv(result["predictions"], output_dir / "test_predictions.csv")
        _atomic_csv(result["permutation_importance"], output_dir / "permutation_importance.csv")
        pd.DataFrame({"sample_id": [*train_ids, *test_ids], "subset": ["train"] * len(train_ids) + ["test"] * len(test_ids)}).to_csv(
            output_dir / "split_membership.csv", index=False
        )
        _atomic_json(
            {
                "task_id": int(task["task_id"]),
                "scenario": str(task["scenario"]),
                "response": str(task["response"]),
                "predictor_set": str(task["predictor_set"]),
                "experiment_id": str(task["experiment_id"]),
                "split_id": int(task["split_id"]),
                "smoke_test": args.smoke_test,
            },
            output_dir / "complete.json",
        )
    finally:
        shutil.rmtree(lock_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
