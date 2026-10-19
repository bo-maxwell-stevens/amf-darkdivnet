from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime
from datetime import timezone
from pathlib import Path

import pandas as pd
import sklearn

from src import config
from src.data import EXCLUDED_MODEL_SAMPLE_IDS
from src.data import prepare_experiment_data


DESIGN = "LOSO_v1"
SITE_ID_COLUMN = "SampleID_x"


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _eligible_ids(df_raw: pd.DataFrame, response: str) -> list[str]:
    eligible: set[str] | None = None
    for predictor_set in config.DIVERSITY_FEATURE_SETS:
        prepared = prepare_experiment_data(df_raw, response, predictor_set)
        ids = set(prepared.df[SITE_ID_COLUMN].astype(str))
        eligible = ids if eligible is None else eligible & ids
    if not eligible:
        raise ValueError(f"No common eligible observations for response={response}")
    return sorted(eligible)


def write_loso_design(df_raw: pd.DataFrame, root: Path) -> dict[str, object]:
    if root.exists():
        raise FileExistsError(f"LOSO root already exists: {root}")
    root.mkdir(parents=True)
    c100_manifest = json.loads((config.REPO_ROOT / "results" / "common_splits" / "manifest.json").read_text(encoding="utf-8"))
    responses: dict[str, object] = {}
    for response in config.TARGET_COLUMNS:
        ids = _eligible_ids(df_raw, response)
        # Site ID was audited as unique and equivalent to the model sample identifier.
        folds_dir = root / "folds" / response
        folds_dir.mkdir(parents=True)
        for fold_id, held_out_id in enumerate(ids, start=1):
            frame = pd.DataFrame(
                {
                    "design": DESIGN,
                    "response": response,
                    "fold_id": fold_id,
                    "held_out_site_id": held_out_id,
                    "subset": ["test" if sample_id == held_out_id else "train" for sample_id in ids],
                    "sample_id": ids,
                    "site_id": ids,
                }
            )
            frame.to_csv(folds_dir / f"fold_{fold_id:03d}.csv", index=False)
        eligible_hash = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        c100_hash = str(c100_manifest["responses"][response]["eligible_sample_ids_sha256"])
        if eligible_hash != c100_hash:
            raise ValueError(f"LOSO cohort differs from validated C_100 cohort for response={response}")
        responses[response] = {
            "n_eligible_observations": len(ids),
            "n_unique_sites": len(ids),
            "n_multi_observation_sites": 0,
            "eligible_sample_ids_sha256": eligible_hash,
            "c100_eligible_sample_ids_sha256": c100_hash,
        }
    manifest = {
        "schema_version": 1,
        "design": DESIGN,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "site_id_column": SITE_ID_COLUMN,
        "site_id_definition": "SampleID_x; audited unique in every eligible response cohort.",
        "metadata_path": str(config.DATA_PATH),
        "metadata_sha256": _sha256_path(config.DATA_PATH),
        "config_path": str(config.CONFIG_PATH),
        "config_sha256": _sha256_path(config.CONFIG_PATH),
        "config_snapshot": json.loads(config.CONFIG_PATH.read_text(encoding="utf-8")),
        "software_versions": {"python": sys.version, "platform": platform.platform(), "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "excluded_model_sample_ids": sorted(EXCLUDED_MODEL_SAMPLE_IDS),
        "predictor_sets": list(config.DIVERSITY_FEATURE_SETS),
        "responses": responses,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tasks = []
    task_index = 0
    for experiment in config.EXPERIMENTS:
        for fold_id in range(1, int(responses[experiment["response"]]["n_unique_sites"]) + 1):
            tasks.append({"task_index": task_index, **experiment, "fold_id": fold_id})
            task_index += 1
    pd.DataFrame(tasks).to_csv(root / "task_manifest.csv", index=False)
    return manifest


def read_fold(root: Path, response: str, fold_id: int) -> tuple[list[str], list[str], str]:
    path = root / "folds" / response / f"fold_{fold_id:03d}.csv"
    frame = pd.read_csv(path, dtype=str)
    required = {"design", "response", "fold_id", "held_out_site_id", "subset", "sample_id", "site_id"}
    if set(frame.columns) != required or set(frame["subset"]) != {"train", "test"}:
        raise ValueError(f"Invalid LOSO fold file: {path}")
    test = frame.loc[frame["subset"].eq("test"), "sample_id"].tolist()
    train = frame.loc[frame["subset"].eq("train"), "sample_id"].tolist()
    held_out_site = str(frame["held_out_site_id"].iloc[0])
    if len(test) != 1 or test[0] != held_out_site or set(train) & set(test):
        raise ValueError(f"Invalid LOSO membership in {path}")
    return train, test, held_out_site


def validate_loso_design(df_raw: pd.DataFrame, root: Path) -> dict[str, object]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("design") != DESIGN:
        raise ValueError(f"Unexpected LOSO design: {manifest.get('design')}")
    report: dict[str, object] = {"design": DESIGN, "responses": {}}
    for response in config.TARGET_COLUMNS:
        eligible = _eligible_ids(df_raw, response)
        held_out: list[str] = []
        for fold_id in range(1, len(eligible) + 1):
            train, test, site = read_fold(root, response, fold_id)
            if set(train) | set(test) != set(eligible) or site in train:
                raise ValueError(f"LOSO fold does not match eligible cohort: {response} fold {fold_id}")
            held_out.extend(test)
        if sorted(held_out) != eligible:
            raise ValueError(f"LOSO held-out coverage is invalid for response={response}")
        if manifest["responses"][response]["eligible_sample_ids_sha256"] != hashlib.sha256("\n".join(eligible).encode()).hexdigest():
            raise ValueError(f"LOSO eligible-ID digest mismatch for response={response}")
        report["responses"][response] = {"n_eligible_observations": len(eligible), "n_folds": len(held_out)}
    return report
