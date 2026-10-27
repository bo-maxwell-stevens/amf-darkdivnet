#!/usr/bin/env python3
"""Create the fixed task and chunk manifests for the raw-ITS sensitivity screen."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config


RESULTS_ROOT = config.REPO_ROOT / "results" / "its_sensitivity_models"
INPUTS_ROOT = RESULTS_ROOT / "inputs"
SPLITS_ROOT = config.REPO_ROOT / "results" / "common_splits"
PREDICTOR_SETS = ["baseline_only", "alpha", "dark", "alpha__dark", "pool", "pool__completeness"]
PRIMARY_RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
ALL_RESPONSES = ["AMF_AMF", "AMF_q0_raw", "nlfa_16_1w5", "plfa_s16_1w5"]
SPLITS_PER_CHUNK = 20


def _input_path(scenario: str) -> Path:
    return INPUTS_ROOT / ("model_input_S0_amf_q0.csv" if scenario == "S0" else f"model_input_{scenario}.csv")


def _split_response(response: str) -> str:
    return "AMF_AMF" if response == "AMF_q0_raw" else response


def _verify_input_and_cohort(scenario: str, response: str) -> None:
    input_path = _input_path(scenario)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing generated scenario input: {input_path}")
    data = pd.read_csv(input_path, usecols=["SampleID_x", response])
    if data["SampleID_x"].isna().any() or data["SampleID_x"].duplicated().any():
        raise ValueError(f"Scenario input has missing or duplicated SampleID_x: {input_path}")
    sample_ids = set(data["SampleID_x"].astype(str))
    expected_ids: set[str] = set()
    for split_id in range(1, 21):
        split_path = SPLITS_ROOT / _split_response(response) / f"split_{split_id:03d}.csv"
        split = pd.read_csv(split_path, dtype={"sample_id": str})
        expected_ids.update(split["sample_id"])
    missing = sorted(expected_ids - sample_ids)
    if missing:
        raise ValueError(f"{scenario}/{response} misses saved common-split IDs: {missing[:5]}")
    indexed = data.set_index("SampleID_x")[response]
    missing_target = sorted(sample_id for sample_id in expected_ids if pd.isna(indexed.loc[sample_id]))
    if missing_target:
        raise ValueError(f"{scenario}/{response} has missing target values in saved cohort: {missing_target[:5]}")


def main() -> None:
    for scenario in ["S1_raw_q1", "S2_raw_q0"]:
        for response in ALL_RESPONSES:
            _verify_input_and_cohort(scenario, response)
    _verify_input_and_cohort("S0", "AMF_q0_raw")

    tasks: list[dict[str, object]] = []
    for scenario in ["S1_raw_q1", "S2_raw_q0"]:
        for response in ALL_RESPONSES:
            for predictor_set in PREDICTOR_SETS:
                for split_id in range(1, 21):
                    tasks.append(
                        {
                            "scenario": scenario,
                            "response": response,
                            "predictor_set": predictor_set,
                            "split_id": split_id,
                        }
                    )
    for predictor_set in PREDICTOR_SETS:
        for split_id in range(1, 21):
            tasks.append(
                {"scenario": "S0", "response": "AMF_q0_raw", "predictor_set": predictor_set, "split_id": split_id}
            )
    task_frame = pd.DataFrame(tasks)
    task_frame.insert(0, "task_id", range(len(task_frame)))
    task_frame["experiment_id"] = (
        task_frame["scenario"] + "__" + task_frame["response"] + "__" + task_frame["predictor_set"]
    )
    task_frame["split_source_response"] = task_frame["response"].map(_split_response)
    task_frame["expected_output_dir"] = task_frame.apply(
        lambda row: str(Path("runs") / row["scenario"] / row["experiment_id"] / f"split_{row['split_id']:03d}"), axis=1
    )
    task_frame["input_csv"] = task_frame["scenario"].map(lambda scenario: str(_input_path(scenario).relative_to(RESULTS_ROOT)))
    if len(task_frame) != 1080 or task_frame["task_id"].duplicated().any() or task_frame.duplicated(
        ["scenario", "response", "predictor_set", "split_id"]
    ).any():
        raise AssertionError("Sensitivity task manifest does not contain exactly 1,080 unique tasks.")
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    task_frame.to_csv(RESULTS_ROOT / "task_manifest.csv", index=False)

    chunks = []
    for chunk_id, start in enumerate(range(0, len(task_frame), SPLITS_PER_CHUNK)):
        ids = task_frame.iloc[start : start + SPLITS_PER_CHUNK]["task_id"].tolist()
        chunks.append(
            {
                "chunk_id": chunk_id,
                "first_task_id": ids[0],
                "last_task_id": ids[-1],
                "n_tasks": len(ids),
                "task_ids": ",".join(map(str, ids)),
            }
        )
    chunk_frame = pd.DataFrame(chunks)
    if len(chunk_frame) != 54 or (chunk_frame["n_tasks"] != 20).any():
        raise AssertionError("Expected 54 chunks with 20 tasks each.")
    chunk_frame.to_csv(RESULTS_ROOT / "chunk_manifest.csv", index=False)
    (RESULTS_ROOT / "expected_outputs.json").write_text(
        json.dumps(
            {
                "planned_model_fits": 1080,
                "planned_slurm_jobs": 54,
                "new_s1_s2_fits": 960,
                "new_s0_amf_q0_fits": 120,
                "reused_s0_primary_fits": 360,
                "splits": list(range(1, 21)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(task_frame)} tasks in {len(chunk_frame)} chunks to {RESULTS_ROOT}")


if __name__ == "__main__":
    main()
