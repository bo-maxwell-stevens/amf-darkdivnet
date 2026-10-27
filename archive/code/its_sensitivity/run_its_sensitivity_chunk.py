#!/usr/bin/env python3
"""Run one sequential, restartable Slurm chunk of ITS sensitivity tasks."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results" / "its_sensitivity_models"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one ITS sensitivity task chunk.")
    parser.add_argument("--chunk-id", type=int, required=True)
    args = parser.parse_args()
    chunks = pd.read_csv(RESULTS_ROOT / "chunk_manifest.csv")
    matches = chunks.loc[chunks["chunk_id"].eq(args.chunk_id)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one chunk_id={args.chunk_id}")
    task_ids = [int(value) for value in str(matches.iloc[0]["task_ids"]).split(",")]
    log_dir = RESULTS_ROOT / "task_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    failures: list[int] = []
    task_script = REPO_ROOT / "AMF_analysis_ML" / "scripts" / "run_its_sensitivity_task.py"
    for task_id in task_ids:
        log_path = log_dir / f"task_{task_id:04d}.log"
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run([sys.executable, str(task_script), "--task-id", str(task_id)], stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            failures.append(task_id)
    if failures:
        raise RuntimeError(f"Chunk {args.chunk_id} completed with failed task IDs: {failures}")


if __name__ == "__main__":
    main()
