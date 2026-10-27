from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import ShuffleSplit

from src import config
from src.data import prepare_experiment_data


COMMON_SPLITS_ROOT = config.REPO_ROOT / "results" / "common_splits"


def _sample_ids(frame: pd.DataFrame) -> pd.Series:
    if "SampleID_x" not in frame.columns:
        raise ValueError("Common splits require the SampleID_x column.")
    values = frame["SampleID_x"].astype("string").str.strip()
    if values.isna().any() or (values == "").any() or values.duplicated().any():
        raise ValueError("SampleID_x must be non-empty and unique after model filtering.")
    return values.astype(str)


def eligible_sample_ids(df_raw: pd.DataFrame, response: str) -> list[str]:
    eligible: set[str] | None = None
    for predictor_set in config.DIVERSITY_FEATURE_SETS:
        prepared = prepare_experiment_data(df_raw, response, predictor_set)
        ids = set(_sample_ids(prepared.df))
        eligible = ids if eligible is None else eligible & ids
    if not eligible or len(eligible) < 3:
        raise ValueError(f"Too few common eligible samples for response={response}: {len(eligible or [])}")
    return sorted(eligible)


def _response_seed(response: str) -> int:
    digest = hashlib.sha256(f"{config.RANDOM_SEED_BASE}::{response}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big")


def write_common_splits(df_raw: pd.DataFrame, root: Path, n_splits: int = 100) -> None:
    if n_splits < 10:
        raise ValueError("n_splits must be >= 10 so B is derivable as C's first 10 splits.")
    root.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, object] = {
        "design": "C_100",
        "n_splits": n_splits,
        "test_size": config.TEST_SIZE,
        "b_definition": "B is split_001 through split_010 of C_100; no separate B splits exist.",
        "responses": {},
    }
    for response in config.TARGET_COLUMNS:
        ids = eligible_sample_ids(df_raw, response)
        response_dir = root / response
        response_dir.mkdir()
        splitter = ShuffleSplit(n_splits=n_splits, test_size=config.TEST_SIZE, random_state=_response_seed(response))
        for split_number, (train_idx, test_idx) in enumerate(splitter.split(ids), start=1):
            rows = pd.DataFrame(
                {
                    "response": response,
                    "split_id": split_number,
                    "master_seed": _response_seed(response),
                    "subset": ["train"] * len(train_idx) + ["test"] * len(test_idx),
                    "sample_id": [ids[idx] for idx in train_idx] + [ids[idx] for idx in test_idx],
                }
            )
            rows.to_csv(response_dir / f"split_{split_number:03d}.csv", index=False)
        manifest["responses"][response] = {
            "n_eligible_samples": len(ids),
            "eligible_sample_ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
        }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def validate_common_splits(df_raw: pd.DataFrame, root: Path) -> dict[str, int]:
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    n_splits = int(manifest["n_splits"])
    counts: dict[str, int] = {}
    for response in config.TARGET_COLUMNS:
        eligible = set(eligible_sample_ids(df_raw, response))
        for split_id in range(1, n_splits + 1):
            path = root / response / f"split_{split_id:03d}.csv"
            split = pd.read_csv(path, dtype={"sample_id": str})
            if list(split.columns) != ["response", "split_id", "master_seed", "subset", "sample_id"]:
                raise ValueError(f"Unexpected split columns in {path}")
            train = set(split.loc[split["subset"] == "train", "sample_id"])
            test = set(split.loc[split["subset"] == "test", "sample_id"])
            if set(split["subset"]) != {"train", "test"} or train & test or train | test != eligible:
                raise ValueError(f"Invalid train/test membership in {path}")
            if (
                split["sample_id"].duplicated().any()
                or set(split["response"]) != {response}
                or set(split["split_id"]) != {split_id}
                or set(split["master_seed"]) != {_response_seed(response)}
            ):
                raise ValueError(f"Invalid metadata or duplicate IDs in {path}")
        counts[response] = len(eligible)
    return counts


def read_split(root: Path, response: str, split_id: int) -> tuple[list[str], list[str]]:
    path = root / response / f"split_{split_id:03d}.csv"
    split = pd.read_csv(path, dtype={"sample_id": str})
    train = split.loc[split["subset"] == "train", "sample_id"].tolist()
    test = split.loc[split["subset"] == "test", "sample_id"].tolist()
    if not train or not test or set(train) & set(test):
        raise ValueError(f"Invalid split file: {path}")
    return train, test
