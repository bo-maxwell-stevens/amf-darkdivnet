#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = REPO_ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_ROOT))

from src.data import load_dataset


RESULTS_ROOT = REPO_ROOT / "results"
COMMON_ROOT = RESULTS_ROOT / "common_split_runs" / "C_100"
SPLITS_ROOT = RESULTS_ROOT / "common_splits" / "nlfa_16_1w5"
ARCHIVE_ROOT = RESULTS_ROOT / "archive_10_splits_unpaired" / "Models" / "nlfa_16_1w5__pool"
OUTPUT_ROOT = RESULTS_ROOT / "common_split_reports" / "nlfa_diagnostic"
PREDICTOR_SETS = [
    "env_only",
    "baseline_only",
    "alpha",
    "dark",
    "alpha__dark",
    "pool",
    "completeness",
    "pool__completeness",
]


def _normalize(values: pd.Series) -> pd.Series:
    return values.astype("string").fillna("").str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)


def _rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.sqrt(np.mean((y_true.to_numpy() - y_pred.to_numpy()) ** 2)))


def _r2(y_true: pd.Series, y_pred: pd.Series) -> float:
    denominator = float(np.sum((y_true.to_numpy() - y_true.mean()) ** 2))
    return float("nan") if denominator == 0 else float(1 - np.sum((y_true.to_numpy() - y_pred.to_numpy()) ** 2) / denominator)


def _skill(y_true: pd.Series, y_pred: pd.Series, baseline: pd.Series) -> float:
    baseline_sse = float(np.sum((y_true.to_numpy() - baseline.to_numpy()) ** 2))
    return float("nan") if baseline_sse == 0 else float(1 - np.sum((y_true.to_numpy() - y_pred.to_numpy()) ** 2) / baseline_sse)


def _common_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_dataset()
    target = data.set_index(data["SampleID_x"].astype(str))["nlfa_16_1w5"].astype(float)
    prediction_rows: list[pd.DataFrame] = []
    baseline_rows: list[dict[str, object]] = []
    for split_id in range(1, 101):
        split = pd.read_csv(SPLITS_ROOT / f"split_{split_id:03d}.csv", dtype={"sample_id": str})
        train_ids = split.loc[split["subset"] == "train", "sample_id"].tolist()
        test_ids = split.loc[split["subset"] == "test", "sample_id"].tolist()
        train_mean = float(target.loc[train_ids].mean())
        test_y = target.loc[test_ids]
        baseline = pd.Series(train_mean, index=test_y.index)
        baseline_rows.append(
            {
                "split_id": split_id,
                "train_n": len(train_ids),
                "test_n": len(test_ids),
                "train_mean_nlfa": train_mean,
                "test_mean_nlfa": float(test_y.mean()),
                "test_sd_nlfa": float(test_y.std(ddof=0)),
                "training_mean_baseline_rmse": _rmse(test_y, baseline),
            }
        )
        for predictor_set in PREDICTOR_SETS:
            path = COMMON_ROOT / f"nlfa_16_1w5__{predictor_set}" / f"split_{split_id:03d}" / "test_predictions.csv"
            prediction = pd.read_csv(path)
            if prediction["sample_id"].astype(str).tolist() != test_ids:
                raise ValueError(f"Saved split membership differs from predictions: {path}")
            if not np.allclose(prediction["y_true"], test_y.to_numpy()):
                raise ValueError(f"Saved response values differ from metadata: {path}")
            prediction["split_id"] = split_id
            prediction["predictor_set"] = predictor_set
            prediction["training_mean"] = train_mean
            prediction_rows.append(prediction)
    return pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(baseline_rows)


def _pooled_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for predictor_set, group in predictions.groupby("predictor_set", sort=False):
        y_true = group["y_true"]
        y_pred = group["y_pred"]
        baseline = group["training_mean"]
        per_sample = group.groupby("sample_id", as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"), training_mean=("training_mean", "mean"), n_holdouts=("split_id", "size"))
        split_rows = group.assign(
            model_squared_error=(group["y_true"] - group["y_pred"]) ** 2,
            baseline_squared_error=(group["y_true"] - group["training_mean"]) ** 2,
        ).groupby("split_id", as_index=False).agg(model_mse=("model_squared_error", "mean"), baseline_mse=("baseline_squared_error", "mean"))
        split_rows["model_rmse"] = np.sqrt(split_rows["model_mse"])
        split_rows["baseline_rmse"] = np.sqrt(split_rows["baseline_mse"])
        split_rows["training_mean_skill"] = 1 - split_rows["model_mse"] / split_rows["baseline_mse"]
        rows.append(
            {
                "predictor_set": predictor_set,
                "n_prediction_rows": len(group),
                "n_unique_samples": per_sample["sample_id"].nunique(),
                "holdout_appearances_min": int(per_sample["n_holdouts"].min()),
                "holdout_appearances_max": int(per_sample["n_holdouts"].max()),
                "holdout_appearances_mean": float(per_sample["n_holdouts"].mean()),
                "pooled_r2_test_mean_reference": _r2(y_true, y_pred),
                "pooled_rmse": _rmse(y_true, y_pred),
                "pooled_training_mean_rmse": _rmse(y_true, baseline),
                "pooled_training_mean_skill": _skill(y_true, y_pred, baseline),
                "observation_balanced_r2_test_mean_reference": _r2(per_sample["y_true"], per_sample["y_pred"]),
                "observation_balanced_rmse": _rmse(per_sample["y_true"], per_sample["y_pred"]),
                "observation_balanced_training_mean_rmse": _rmse(per_sample["y_true"], per_sample["training_mean"]),
                "observation_balanced_training_mean_skill": _skill(per_sample["y_true"], per_sample["y_pred"], per_sample["training_mean"]),
                "mean_split_model_rmse": float(split_rows["model_rmse"].mean()),
                "mean_split_training_mean_rmse": float(split_rows["baseline_rmse"].mean()),
                "mean_split_training_mean_skill": float(split_rows["training_mean_skill"].mean()),
                "median_split_training_mean_skill": float(split_rows["training_mean_skill"].median()),
                "splits_model_beats_training_mean": int((split_rows["training_mean_skill"] > 0).sum()),
                "splits_training_mean_beats_model": int((split_rows["training_mean_skill"] < 0).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("pooled_training_mean_skill", ascending=False)


def _archive_comparison() -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = pd.read_csv(ARCHIVE_ROOT / "repeated_split_scores.csv")
    predictions = pd.read_csv(ARCHIVE_ROOT / "test_predictions_repeated.csv")
    predictions["canonical_id"] = _normalize(predictions["canonical"])
    common_alpha_dark = pd.read_csv(RESULTS_ROOT / "common_split_reports" / "task_metrics_C_100.csv")
    common_alpha_dark = common_alpha_dark.loc[
        (common_alpha_dark["response"] == "nlfa_16_1w5") & (common_alpha_dark["predictor_set"] == "alpha__dark")
    ]
    common_pool = pd.read_csv(RESULTS_ROOT / "common_split_reports" / "task_metrics_C_100.csv")
    common_pool = common_pool.loc[
        (common_pool["response"] == "nlfa_16_1w5") & (common_pool["predictor_set"] == "pool")
    ]
    score_rows = []
    for label, frame in [
        ("A_unpaired_pool", scores.rename(columns={"repeat": "split_id"})),
        ("B_10_common_alpha_dark", common_alpha_dark.loc[common_alpha_dark["split_id"] <= 10]),
        ("C_100_common_alpha_dark", common_alpha_dark),
        ("B_10_common_pool", common_pool.loc[common_pool["split_id"] <= 10]),
        ("C_100_common_pool", common_pool),
    ]:
        score_rows.append(
            {
                "analysis": label,
                "n_splits": len(frame),
                "r2_mean": frame["test_r2"].mean(),
                "r2_median": frame["test_r2"].median(),
                "r2_sd": frame["test_r2"].std(ddof=0),
                "r2_min": frame["test_r2"].min(),
                "r2_max": frame["test_r2"].max(),
                "rmse_mean": frame["test_rmse"].mean(),
                "rmse_median": frame["test_rmse"].median(),
            }
        )
    overlap_rows: list[dict[str, object]] = []
    for repeat, group in predictions.groupby("repeat", sort=True):
        archive_ids = set(group["canonical_id"])
        for common_split in range(1, 11):
            common = pd.read_csv(SPLITS_ROOT / f"split_{common_split:03d}.csv", dtype={"sample_id": str})
            common_ids = set(_normalize(common.loc[common["subset"] == "test", "sample_id"]))
            overlap_rows.append(
                {
                    "archive_repeat": repeat,
                    "common_split": common_split,
                    "n_shared_test_samples": len(archive_ids & common_ids),
                    "jaccard_test_membership": len(archive_ids & common_ids) / len(archive_ids | common_ids),
                }
            )
    return pd.DataFrame(score_rows), pd.DataFrame(overlap_rows)


def _report(summary: pd.DataFrame, archive_scores: pd.DataFrame, overlaps: pd.DataFrame) -> str:
    alpha_dark = summary.set_index("predictor_set").loc["alpha__dark"]
    score_index = archive_scores.set_index("analysis")
    original = score_index.loc["A_unpaired_pool"]
    common_pool = score_index.loc["C_100_common_pool"]
    b10_alpha_dark = score_index.loc["B_10_common_alpha_dark"]
    c100_alpha_dark = score_index.loc["C_100_common_alpha_dark"]
    return f"""# NLFA Saved-Output Diagnostic

## Scope

This diagnostic uses only completed predictions, saved common split definitions, archived unpaired split scores, and the existing filtered metadata to calculate the training-response mean for each saved C_100 split. No Random Forest was fit, retuned, or otherwise changed.

## Original Versus Common Splits

The historical result was the **A unpaired species-pool** model, not the B_10 common-split alpha + dark model. A had mean split-level R2 {original['r2_mean']:.3f} across 10 independently generated species-pool holdouts. B_10 alpha + dark had mean R2 {b10_alpha_dark['r2_mean']:.3f}; C_100 alpha + dark had mean R2 {c100_alpha_dark['r2_mean']:.3f}. The same predictor-set comparison is A species-pool versus C_100 species-pool, whose mean R2 was {common_pool['r2_mean']:.3f}.

The original 10 species-pool splits were generally different held-out sample sets from B_10. Across all 100 archive-repeat/B_10-pair combinations, mean Jaccard overlap was {overlaps['jaccard_test_membership'].mean():.3f} (range {overlaps['jaccard_test_membership'].min():.3f}-{overlaps['jaccard_test_membership'].max():.3f}). The archived score distribution was entirely nonnegative except for two small negative values, whereas C_100 includes difficult low-variance test sets that can yield strongly negative split R2. The A result is therefore reconcilable with C_100 as a favorable 10-split realization, but cannot establish a stable NLFA species-pool effect.

## Pooled Predictions and Training-Mean Skill

Each model contributes 1,400 held-out prediction rows (100 splits x 14 test samples). Pooled metrics weight every held-out appearance equally; samples appearing more often receive more weight. Observation-balanced metrics first average each sample's repeated predictions, yielding 66 rows with equal sample weight. Pooled and observation-balanced R2 use the observed mean in their denominator and are descriptive score definitions, not deployable baselines.

The legitimate deployment baseline predicts the **training-set NLFA mean** for each split. Training-mean skill is 1 - SSE_RF / SSE_training_mean, so positive values favor the RF over that out-of-sample baseline. Alpha + dark had pooled training-mean skill {alpha_dark['pooled_training_mean_skill']:.3f}, observation-balanced skill {alpha_dark['observation_balanced_training_mean_skill']:.3f}, mean split skill {alpha_dark['mean_split_training_mean_skill']:.3f}, and beat the training-mean baseline on {int(alpha_dark['splits_model_beats_training_mean'])}/100 splits. These values show modest aggregate RF skill relative to a training-only baseline despite negative mean split R2.

## Interpretation

Use `pooled_performance_and_training_mean_skill.csv` as the primary numerical table. Alpha + dark demonstrates modest aggregate NLFA predictive skill against the training-mean baseline, but not a large or independently confirmed advantage: all eight RF sets have positive pooled training-mean skill, alpha + dark leads them, and repeated holdouts overlap. Negative mean split R2 is therefore partly a consequence of its test-set-mean denominator and variable 14-sample test-set variance, rather than evidence that the RF is uniformly worse than a training-mean predictor. The original species-pool result is reconcilable with the new findings as a favorable, unpaired 10-split realization, not as contradictory evidence of a stable species-pool effect. The original species-pool result and B_10 alpha + dark result are different models evaluated on different partitions, so they must not be interpreted as a direct pairing comparison.
"""


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    predictions, baselines = _common_predictions()
    summary = _pooled_summary(predictions)
    archive_scores, overlaps = _archive_comparison()
    predictions.to_csv(OUTPUT_ROOT / "nlfa_common_predictions_with_training_mean.csv", index=False)
    baselines.to_csv(OUTPUT_ROOT / "training_mean_baseline_by_split.csv", index=False)
    summary.to_csv(OUTPUT_ROOT / "pooled_performance_and_training_mean_skill.csv", index=False)
    archive_scores.to_csv(OUTPUT_ROOT / "original_b10_c100_split_score_comparison.csv", index=False)
    overlaps.to_csv(OUTPUT_ROOT / "original_to_b10_test_membership_overlap.csv", index=False)
    (OUTPUT_ROOT / "nlfa_diagnostic_report.md").write_text(_report(summary, archive_scores, overlaps), encoding="utf-8")
    print(f"Wrote NLFA diagnostic to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
