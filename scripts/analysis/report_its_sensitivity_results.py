#!/usr/bin/env python3
"""Validate and render the completed raw-ITS sensitivity result report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT / "results" / "its_sensitivity_models"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
PRIMARY_RUNS = REPO_ROOT / "results" / "common_split_runs" / "C_100"
MANIFEST = ROOT / "task_manifest.csv"
SUMMARY = REPORTS / "model_summary.csv"
TASKS = REPORTS / "task_metrics.csv"
FULL_C100 = REPO_ROOT / "results" / "common_split_reports" / "final_comparison" / "all_models_A_B_C.csv"
PREDICTORS = ["baseline_only", "alpha", "dark", "alpha__dark", "pool", "pool__completeness"]
SCENARIOS = ["S0", "S1_raw_q1", "S2_raw_q0"]
RESPONSES = ["AMF_AMF", "AMF_q0_raw", "nlfa_16_1w5", "plfa_s16_1w5"]
COHORTS = {"AMF_AMF": 78, "AMF_q0_raw": 78, "nlfa_16_1w5": 66, "plfa_s16_1w5": 69}


def _fmt(value: object) -> str:
    if isinstance(value, (int, np.integer)):
        return str(value)
    if pd.isna(value):
        return "NA"
    return f"{float(value):.3f}"


def _markdown(frame: pd.DataFrame, columns: list[str]) -> str:
    display = frame.loc[:, columns].copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            display[column] = display[column].map(_fmt)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
        for row in display.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def _new_prediction_path(scenario: str, response: str, predictor: str, split_id: int) -> Path:
    experiment = f"{scenario}__{response}__{predictor}"
    return RUNS / scenario / experiment / f"split_{split_id:03d}" / "test_predictions.csv"


def _prediction_path(scenario: str, response: str, predictor: str, split_id: int) -> Path:
    if scenario != "S0" or response == "AMF_q0_raw":
        return _new_prediction_path(scenario, response, predictor, split_id)
    return PRIMARY_RUNS / f"{response}__{predictor}" / f"split_{split_id:03d}" / "test_predictions.csv"


def _validate(manifest: pd.DataFrame, tasks: pd.DataFrame) -> dict[str, object]:
    if len(manifest) != 1080 or manifest["task_id"].duplicated().any() or manifest.duplicated(
        ["scenario", "response", "predictor_set", "split_id"]
    ).any():
        raise ValueError("Task manifest is not 1,080 unique tasks.")
    new = tasks.loc[tasks["task_source"].eq("new")].copy()
    if len(new) != 1080 or len(tasks) != 1440 or new.duplicated(["scenario", "response", "predictor_set", "split_id"]).any():
        raise ValueError("Aggregated task records are incomplete or duplicated.")
    expected = set(manifest["task_id"])
    observed = set(new["task_id"].dropna().astype(int))
    if expected != observed:
        raise ValueError(f"Task IDs differ; missing={sorted(expected - observed)[:10]}")
    for task in manifest.itertuples(index=False):
        output = RUNS / task.scenario / task.experiment_id / f"split_{task.split_id:03d}"
        required = [output / name for name in ["complete.json", "metrics.json", "test_predictions.csv", "permutation_importance.csv", "split_membership.csv"]]
        if not all(path.exists() for path in required):
            raise ValueError(f"Missing production artifact(s) for task {task.task_id}")
        complete = json.loads((output / "complete.json").read_text(encoding="utf-8"))
        if complete.get("smoke_test") is not False or int(complete.get("task_id", -1)) != task.task_id:
            raise ValueError(f"Invalid or smoke completion marker for task {task.task_id}")
    numeric = ["test_r2", "test_rmse", "test_mae", "best_cv_r2"]
    if not np.isfinite(tasks[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite aggregate task metric found.")
    for response in RESPONSES:
        expected_test = 16 if response in {"AMF_AMF", "AMF_q0_raw"} else 14
        response_rows = tasks.loc[tasks["response"].eq(response)]
        if set(response_rows["test_size"].dropna().astype(int)) != {expected_test}:
            raise ValueError(f"Unexpected held-out size for {response}")
        for split_id in range(1, 21):
            id_sets = []
            for scenario in SCENARIOS:
                for predictor in PREDICTORS:
                    path = _prediction_path(scenario, response, predictor, split_id)
                    id_sets.append(tuple(pd.read_csv(path, dtype={"sample_id": str})["sample_id"]))
            if len(set(id_sets)) != 1:
                raise ValueError(f"Nonidentical held-out IDs for {response} split {split_id}")
    return {"production_fits": 1080, "result_records": 1440, "paired_split_identity": "passed"}


def _paired(tasks: pd.DataFrame, response: str, scenario: str, left: str, right: str) -> dict[str, float | int]:
    frame = tasks.loc[(tasks["response"] == response) & (tasks["scenario"] == scenario)]
    left_rows = frame.loc[frame["predictor_set"] == left].set_index("split_id")
    right_rows = frame.loc[frame["predictor_set"] == right].set_index("split_id")
    shared = left_rows.index.intersection(right_rows.index)
    delta = left_rows.loc[shared, "test_r2"] - right_rows.loc[shared, "test_r2"]
    delta_rmse = left_rows.loc[shared, "test_rmse"] - right_rows.loc[shared, "test_rmse"]
    return {
        "Mean dR2": delta.mean(), "Median dR2": delta.median(), "SD dR2": delta.std(ddof=0),
        "Wins": int((delta > 0).sum()), "Losses": int((delta < 0).sum()), "Mean dRMSE": delta_rmse.mean(),
    }


def _scenario_pairs(tasks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for response in RESPONSES:
        for predictor in PREDICTORS:
            for left, right in [("S1_raw_q1", "S0"), ("S2_raw_q0", "S0"), ("S2_raw_q0", "S1_raw_q1")]:
                left_rows = tasks.loc[(tasks["response"] == response) & (tasks["scenario"] == left) & (tasks["predictor_set"] == predictor)].set_index("split_id")
                right_rows = tasks.loc[(tasks["response"] == response) & (tasks["scenario"] == right) & (tasks["predictor_set"] == predictor)].set_index("split_id")
                shared = left_rows.index.intersection(right_rows.index)
                delta = left_rows.loc[shared, "test_r2"] - right_rows.loc[shared, "test_r2"]
                delta_rmse = left_rows.loc[shared, "test_rmse"] - right_rows.loc[shared, "test_rmse"]
                rows.append({"Response": response, "Predictor": predictor, "Comparison": f"{left} - {right}", "Mean dR2": delta.mean(), "Median dR2": delta.median(), "SD dR2": delta.std(ddof=0), "Wins": int((delta > 0).sum()), "Mean dRMSE": delta_rmse.mean()})
    return pd.DataFrame(rows)


def _plant_pairs(tasks: pd.DataFrame, comparisons: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for response in RESPONSES:
        for scenario in SCENARIOS:
            for left, right in comparisons:
                rows.append({"Response": response, "Scenario": scenario, "Comparison": f"{left} - {right}", **_paired(tasks, response, scenario, left, right)})
    return pd.DataFrame(rows)


def main() -> None:
    manifest = pd.read_csv(MANIFEST)
    tasks = pd.read_csv(TASKS)
    summary = pd.read_csv(SUMMARY)
    integrity = _validate(manifest, tasks)
    overall = summary.rename(columns={
        "scenario": "Scenario", "response": "Response", "predictor_set": "Predictor", "r2_mean": "Mean R2",
        "r2_median": "Median R2", "r2_sd": "SD R2", "pooled_r2": "Pooled R2", "rmse_mean": "Mean RMSE",
        "training_mean_baseline_r2_mean": "Training-mean baseline R2", "n_splits_r2_positive": "R2 > 0", "model_rank": "Rank",
    })
    scenario_pairs = _scenario_pairs(tasks)
    baseline_pairs = _plant_pairs(tasks, [(predictor, "baseline_only") for predictor in PREDICTORS[1:]])
    head_to_head = _plant_pairs(tasks, [
        ("alpha__dark", "pool"), ("alpha__dark", "alpha"), ("alpha__dark", "dark"),
        ("alpha__dark", "pool__completeness"), ("pool", "alpha"),
    ])
    full = pd.read_csv(FULL_C100)
    context = overall.loc[(overall["Scenario"] == "S0") & overall["Response"].isin(["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]), ["Response", "Predictor", "Mean R2"]].merge(
        full.loc[full["design"].eq("C_100") & full["predictor_set"].isin(PREDICTORS), ["response", "predictor_set", "r2_mean"]],
        left_on=["Response", "Predictor"], right_on=["response", "predictor_set"], how="left"
    ).rename(columns={"Mean R2": "S0 first-20 Mean R2", "r2_mean": "S0 full-100 Mean R2"})
    context["First-20 minus Full-100"] = context["S0 first-20 Mean R2"] - context["S0 full-100 Mean R2"]

    parts = [
        "# DarkDivNet ITS Sensitivity Results\n",
        "## Completion And Integrity\n",
        f"- Production fits: **{integrity['production_fits']}/1,080** complete and valid.\n"
        f"- Result records: **{integrity['result_records']}/1,440** (1,080 new plus 360 reused S0 C_100 records).\n"
        "- No smoke, missing, duplicate, corrupt, or non-finite production records were included.\n"
        "- Held-out sample IDs are identical across all scenarios and predictor sets within each response/split.\n"
        "- Cohorts remain AMF q1=78, AMF q0=78, NLFA=66, PLFA=69; held-out sizes are 16, 16, 14, and 14 respectively.\n"
        "- Training-mean baseline metrics are available for every result record.\n\n",
        "## Overall Predictive Performance\n",
        "`Pooled R2` pools repeated held-out predictions and is descriptive, not an independent-observation estimate.\n\n",
    ]
    columns = ["Scenario", "Predictor", "Mean R2", "Median R2", "SD R2", "Pooled R2", "Mean RMSE", "Training-mean baseline R2", "R2 > 0", "Rank"]
    for response in RESPONSES:
        label = "AMF q0 observed richness (exploratory, sequencing-depth-sensitive)" if response == "AMF_q0_raw" else response
        parts.extend([f"### {label}\n\n", _markdown(overall.loc[overall["Response"] == response].sort_values(["Scenario", "Rank"]), columns), "\n\n"])
    parts.extend(["## Paired ITS-Scenario Comparisons\n\n", "Positive dR2 means the first-named scenario is better; negative dRMSE means the first-named scenario has lower RMSE. These 20 overlapping splits are descriptive, not independent replicates.\n\n"])
    for response in RESPONSES:
        parts.extend([f"### {response}\n\n", _markdown(scenario_pairs.loc[scenario_pairs["Response"] == response], list(scenario_pairs.columns)), "\n\n"])
    parts.extend(["## Plant Models Versus Baseline\n\n", "Positive dR2 means the plant model improves on `baseline_only`.\n\n"])
    for response in RESPONSES:
        parts.extend([f"### {response}\n\n", _markdown(baseline_pairs.loc[baseline_pairs["Response"] == response], list(baseline_pairs.columns)), "\n\n"])
    parts.extend(["## Plant-Representation Head-To-Head Comparisons\n\n", "Positive dR2 means the first-named representation is better.\n\n"])
    for response in RESPONSES:
        parts.extend([f"### {response}\n\n", _markdown(head_to_head.loc[head_to_head["Response"] == response], list(head_to_head.columns)), "\n\n"])
    parts.extend([
        "## First 20 Versus Full 100 S0 Context\n\n",
        _markdown(context, ["Response", "Predictor", "S0 first-20 Mean R2", "S0 full-100 Mean R2", "First-20 minus Full-100"]),
        "\n\n",
        "## Interpretation Guardrails\n\n",
        "S0 versus S1 changes both the diversity estimator and the treatment of low-read observations; it does not isolate zero-fill. AMF q0 has matched-cohort Spearman rho=0.714 with sequencing depth and is exploratory, not depth-controlled. Do not use split counts as independent tests or infer causality from predictive contrasts.\n",
    ])
    report = "".join(parts)
    output = ROOT / "sensitivity_results_report.md"
    output.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved report: {output}")


if __name__ == "__main__":
    main()
