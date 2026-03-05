from __future__ import annotations

import importlib
import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def setup_logger(name: str = "amf_analysis_ml") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def set_thread_env_vars() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")


def get_slurm_cpus(default: int = 1) -> int:
    value = os.getenv("SLURM_CPUS_PER_TASK")
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return max(1, parsed)


@contextmanager
def loky_backend(n_jobs: int) -> Iterator[None]:
    parallel_backend = importlib.import_module("joblib").parallel_backend
    try:
        with parallel_backend("loky", n_jobs=n_jobs, inner_max_num_threads=1):
            yield
    except TypeError:
        with parallel_backend("loky", n_jobs=n_jobs):
            yield
