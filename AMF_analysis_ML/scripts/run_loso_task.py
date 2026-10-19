#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import load_dataset
from src.data import prepare_experiment_data
from src.loso import DESIGN
from src.loso import read_fold
from src.model import TrainingOptions
from src.model import run_external_fold_task
from src.utils import get_slurm_cpus
from src.utils import set_thread_env_vars


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one manifest-defined LOSO task.")
    parser.add_argument("--design-root", type=Path, required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    tasks = pd.read_csv(args.design_root / "task_manifest.csv")
    task = tasks.loc[tasks["task_index"].eq(args.task_index)]
    if len(task) != 1:
        raise ValueError(f"Task index not found or duplicated: {args.task_index}")
    row = task.iloc[0]
    experiment_id = str(row.experiment_id)
    fold_id = int(row.fold_id)
    output_dir = args.design_root / "runs" / experiment_id / f"fold_{fold_id:03d}"
    complete_path = output_dir / "complete.json"
    if complete_path.exists():
        payload = json.loads(complete_path.read_text(encoding="utf-8"))
        if payload.get("state") == "complete" and not args.smoke_test:
            print(f"Already complete; skipping {output_dir}")
            return
    train_ids, test_ids, held_out_site_id = read_fold(args.design_root, str(row.response), fold_id)
    prepared = prepare_experiment_data(load_dataset(), str(row.response), str(row.predictor_set))
    sample_ids = prepared.df["SampleID_x"].astype(str)
    indexed_x = prepared.x.copy()
    indexed_x.index = sample_ids
    indexed_y = prepared.y.copy()
    indexed_y.index = sample_ids
    if (set(train_ids) | set(test_ids)) - set(sample_ids):
        raise ValueError(f"Fold IDs unavailable to {experiment_id} fold={fold_id}")
    seed_digest = hashlib.sha256(f"{config.RANDOM_SEED_BASE}::{experiment_id}::{fold_id}".encode()).digest()
    random_state = int.from_bytes(seed_digest[:4], "big")
    set_thread_env_vars()
    options = TrainingOptions(
        n_iter=config.SMOKE_N_ITER if args.smoke_test else config.DEFAULT_N_ITER,
        n_perm_repeats=0,
        n_repeats=1,
        smoke_test=args.smoke_test,
    )
    result = run_external_fold_task(
        x_train_raw=indexed_x.loc[train_ids],
        x_test_raw=indexed_x.loc[test_ids],
        y_train=indexed_y.loc[train_ids],
        y_test=indexed_y.loc[test_ids],
        test_sample_ids=pd.Series(test_ids),
        n_jobs=get_slurm_cpus(default=1),
        options=options,
        random_state=random_state,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction = result["predictions"].copy()
    prediction.insert(0, "design", DESIGN)
    prediction.insert(1, "experiment_id", experiment_id)
    prediction.insert(2, "response", str(row.response))
    prediction.insert(3, "predictor_set", str(row.predictor_set))
    prediction.insert(4, "fold_id", fold_id)
    prediction.insert(5, "held_out_site_id", held_out_site_id)
    prediction["site_id"] = prediction["sample_id"]
    features = result["held_out_features"].copy()
    features.insert(0, "sample_id", test_ids)
    shap_values = result["held_out_shap"].copy()
    shap_values.insert(0, "sample_id", test_ids)
    for frame in (features, shap_values):
        frame.insert(1, "design", DESIGN)
        frame.insert(2, "experiment_id", experiment_id)
        frame.insert(3, "response", str(row.response))
        frame.insert(4, "predictor_set", str(row.predictor_set))
        frame.insert(5, "fold_id", fold_id)
        frame.insert(6, "held_out_site_id", held_out_site_id)
    shap_values.insert(7, "shap_expected_value", result["metrics"]["shap_expected_value"])
    metrics = {**result["metrics"], "design": DESIGN, "experiment_id": experiment_id, "response": str(row.response), "predictor_set": str(row.predictor_set), "fold_id": fold_id, "held_out_site_id": held_out_site_id, "smoke_test": bool(args.smoke_test)}
    paths = {"metrics.json": output_dir / "metrics.json", "test_predictions.csv": output_dir / "test_predictions.csv", "held_out_features.csv": output_dir / "held_out_features.csv", "held_out_shap.csv": output_dir / "held_out_shap.csv", "shap_feature_map.csv": output_dir / "shap_feature_map.csv"}
    _atomic_json(metrics, paths["metrics.json"])
    _atomic_csv(prediction, paths["test_predictions.csv"])
    _atomic_csv(features, paths["held_out_features.csv"])
    _atomic_csv(shap_values, paths["held_out_shap.csv"])
    _atomic_csv(result["shap_feature_map"], paths["shap_feature_map.csv"])
    _atomic_json({"state": "complete", "task_index": args.task_index, "artifacts": {name: _sha256(path) for name, path in paths.items()}, "n_test_rows": len(test_ids)}, complete_path)


if __name__ == "__main__":
    main()
