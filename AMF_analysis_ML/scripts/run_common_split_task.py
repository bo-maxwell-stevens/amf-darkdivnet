#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.common_splits import COMMON_SPLITS_ROOT
from src.common_splits import read_split
from src.data import load_dataset
from src.data import prepare_experiment_data
from src.model import TrainingOptions
from src.model import run_common_split_task
from src.utils import get_slurm_cpus
from src.utils import set_thread_env_vars
from src.utils import setup_logger


RUNS_ROOT = config.REPO_ROOT / "results" / "common_split_runs" / "C_100"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one response/predictor-set/common-split task.")
    parser.add_argument("--experiment-id", choices=config.EXPERIMENT_IDS)
    parser.add_argument("--split-id", type=int, choices=range(1, 101))
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--save-held-out-shap", action="store_true")
    return parser.parse_args()


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def main() -> None:
    args = parse_args()
    if args.task_index is not None:
        max_tasks = len(config.EXPERIMENT_IDS) * 100
        if not 0 <= args.task_index < max_tasks:
            raise ValueError(f"--task-index must be in 0..{max_tasks - 1}")
        if args.experiment_id is not None or args.split_id is not None:
            raise ValueError("Use either --task-index or --experiment-id with --split-id, not both.")
        args.experiment_id = config.EXPERIMENT_IDS[args.task_index // 100]
        args.split_id = args.task_index % 100 + 1
    if args.experiment_id is None or args.split_id is None:
        raise ValueError("Provide --task-index or both --experiment-id and --split-id.")
    output_dir = RUNS_ROOT / args.experiment_id / f"split_{args.split_id:03d}"
    complete_path = output_dir / "complete.json"
    shap_path = output_dir / "held_out_shap.csv"
    if complete_path.exists() and (not args.save_held_out_shap or shap_path.exists()):
        print(f"Already complete; skipping {output_dir}")
        return
    add_shap_to_existing_task = complete_path.exists()
    experiment = config.get_experiment_by_id(args.experiment_id)
    train_ids, test_ids = read_split(COMMON_SPLITS_ROOT, experiment["response"], args.split_id)
    prepared = prepare_experiment_data(load_dataset(), experiment["response"], experiment["predictor_set"])
    sample_ids = prepared.df["SampleID_x"].astype("string").str.strip().astype(str)
    if sample_ids.duplicated().any():
        raise ValueError(f"Duplicate SampleID_x for {args.experiment_id}")
    indexed_x = prepared.x.copy()
    indexed_x.index = sample_ids
    indexed_y = prepared.y.copy()
    indexed_y.index = sample_ids
    missing = (set(train_ids) | set(test_ids)) - set(sample_ids)
    if missing:
        raise ValueError(f"Saved split contains IDs unavailable to {args.experiment_id}: {sorted(missing)[:5]}")
    options = TrainingOptions(
        n_iter=config.SMOKE_N_ITER if args.smoke_test else config.DEFAULT_N_ITER,
        n_perm_repeats=config.SMOKE_N_PERM_REPEATS if args.smoke_test else config.DEFAULT_N_PERM_REPEATS,
        n_repeats=1,
        smoke_test=args.smoke_test,
    )
    set_thread_env_vars()
    logger = setup_logger("run_common_split_task")
    logger.info("Running %s split %03d", args.experiment_id, args.split_id)
    result = run_common_split_task(
        x_train_raw=indexed_x.loc[train_ids],
        x_test_raw=indexed_x.loc[test_ids],
        y_train=indexed_y.loc[train_ids],
        y_test=indexed_y.loc[test_ids],
        test_sample_ids=pd.Series(test_ids),
        n_jobs=get_slurm_cpus(default=1),
        options=options,
        random_state=config.RANDOM_SEED_BASE + args.split_id,
        save_held_out_shap=args.save_held_out_shap,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if not add_shap_to_existing_task:
        _atomic_json(result["metrics"], output_dir / "metrics.json")
        _atomic_csv(result["predictions"], output_dir / "test_predictions.csv")
        _atomic_csv(result["permutation_importance"], output_dir / "permutation_importance.csv")
    if args.save_held_out_shap:
        held_out_features = result["held_out_features"].copy()
        held_out_features.insert(0, "sample_id", pd.Series(test_ids, dtype=str).values)
        held_out_shap = result["held_out_shap"].copy()
        held_out_shap.insert(0, "sample_id", pd.Series(test_ids, dtype=str).values)
        _atomic_csv(held_out_features, output_dir / "held_out_features.csv")
        _atomic_csv(held_out_shap, shap_path)
    _atomic_json(
        {
            "experiment_id": args.experiment_id,
            "split_id": args.split_id,
            "smoke_test": args.smoke_test,
            "held_out_shap_saved": bool(args.save_held_out_shap),
        },
        complete_path,
    )


if __name__ == "__main__":
    main()
