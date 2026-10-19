#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import load_dataset
from src.loso import validate_loso_design
from src.loso import read_fold


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(group: pd.DataFrame) -> dict[str, float | int]:
    y_true = group["y_true"].to_numpy()
    y_pred = group["y_pred"].to_numpy()
    reference = group["training_mean_prediction"].to_numpy()
    return {
        "n_oof_rows": len(group),
        "n_unique_sample_ids": int(group["sample_id"].nunique()),
        "n_unique_site_ids": int(group["site_id"].nunique()),
        "pooled_oof_r2": float(r2_score(y_true, y_pred)),
        "pooled_oof_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "pooled_oof_mae": float(mean_absolute_error(y_true, y_pred)),
        "training_mean_reference_r2": float(r2_score(y_true, reference)),
        "mean_residual": float(group["residual"].mean()),
        "median_absolute_error": float(group["absolute_error"].median()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and aggregate LOSO held-out artifacts.")
    parser.add_argument("--design-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.design_root
    report_dir = root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    design_report = validate_loso_design(load_dataset(), root)
    tasks = pd.read_csv(root / "task_manifest.csv")
    predictions: list[pd.DataFrame] = []
    features: list[pd.DataFrame] = []
    shap_values: list[pd.DataFrame] = []
    metrics_rows: list[dict[str, object]] = []
    invalid: list[dict[str, object]] = []
    for task in tasks.itertuples(index=False):
        task_dir = root / "runs" / task.experiment_id / f"fold_{task.fold_id:03d}"
        required = ["complete.json", "metrics.json", "test_predictions.csv", "held_out_features.csv", "held_out_shap.csv", "shap_feature_map.csv"]
        missing = [name for name in required if not (task_dir / name).exists()]
        if missing:
            invalid.append({"task_index": task.task_index, "reason": f"missing: {','.join(missing)}"})
            continue
        complete = json.loads((task_dir / "complete.json").read_text(encoding="utf-8"))
        if complete.get("state") != "complete":
            invalid.append({"task_index": task.task_index, "reason": "not complete"})
            continue
        if any(_sha256(task_dir / name) != digest for name, digest in complete.get("artifacts", {}).items()):
            invalid.append({"task_index": task.task_index, "reason": "artifact digest mismatch"})
            continue
        prediction = pd.read_csv(task_dir / "test_predictions.csv")
        feature = pd.read_csv(task_dir / "held_out_features.csv")
        shap = pd.read_csv(task_dir / "held_out_shap.csv")
        _, expected_test, held_out_site = read_fold(root, task.response, int(task.fold_id))
        if prediction["sample_id"].tolist() != expected_test or prediction["held_out_site_id"].nunique() != 1 or prediction["held_out_site_id"].iloc[0] != held_out_site:
            invalid.append({"task_index": task.task_index, "reason": "prediction membership mismatch"})
            continue
        if feature["sample_id"].tolist() != expected_test or shap["sample_id"].tolist() != expected_test:
            invalid.append({"task_index": task.task_index, "reason": "SHAP membership mismatch"})
            continue
        shap_feature_columns = [column for column in shap.columns if column not in {"sample_id", "design", "experiment_id", "response", "predictor_set", "fold_id", "held_out_site_id", "shap_expected_value"}]
        reconstructed = shap["shap_expected_value"] + shap[shap_feature_columns].sum(axis=1)
        if not np.allclose(reconstructed.to_numpy(), prediction["y_pred"].to_numpy(), rtol=0.0, atol=1e-8):
            invalid.append({"task_index": task.task_index, "reason": "SHAP additivity mismatch"})
            continue
        artifact_metadata = {"sample_id", "design", "experiment_id", "response", "predictor_set", "fold_id", "held_out_site_id", "shap_expected_value"}
        if set(feature.columns) - artifact_metadata != set(shap.columns) - artifact_metadata:
            invalid.append({"task_index": task.task_index, "reason": "feature/SHAP schema mismatch"})
            continue
        metric = json.loads((task_dir / "metrics.json").read_text(encoding="utf-8"))
        if metric.get("smoke_test"):
            invalid.append({"task_index": task.task_index, "reason": "smoke output"})
            continue
        predictions.append(prediction)
        features.append(feature)
        shap_values.append(shap)
        metrics_rows.append(metric)
    pd.DataFrame(invalid).to_csv(report_dir / "missing_or_invalid_tasks.csv", index=False)
    if invalid:
        raise RuntimeError(f"LOSO aggregation blocked: {len(invalid)} missing or invalid tasks")
    oof = pd.concat(predictions, ignore_index=True)
    for (response, predictor_set), group in oof.groupby(["response", "predictor_set"]):
        expected = design_report["responses"][response]["n_eligible_observations"]
        if len(group) != expected or group["sample_id"].nunique() != expected:
            raise ValueError(f"LOSO OOF coverage invalid for {response}/{predictor_set}")
    oof.to_csv(report_dir / "oof_predictions_long.csv", index=False)
    pd.concat(features, ignore_index=True).to_csv(report_dir / "held_out_features_wide.csv", index=False)
    pd.concat(shap_values, ignore_index=True).to_csv(report_dir / "held_out_shap_wide.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(report_dir / "task_metrics.csv", index=False)
    summaries = []
    for (response, predictor_set), group in oof.groupby(["response", "predictor_set"]):
        summaries.append({"response": response, "predictor_set": predictor_set, **_metrics(group)})
    summary = pd.DataFrame(summaries)
    baseline = summary.loc[summary["predictor_set"].eq("baseline_only"), ["response", "pooled_oof_r2", "pooled_oof_rmse", "pooled_oof_mae"]].rename(columns={"pooled_oof_r2": "baseline_oof_r2", "pooled_oof_rmse": "baseline_oof_rmse", "pooled_oof_mae": "baseline_oof_mae"})
    summary = summary.merge(baseline, on="response", validate="many_to_one")
    summary["delta_oof_r2_vs_baseline"] = summary["pooled_oof_r2"] - summary["baseline_oof_r2"]
    summary["delta_oof_rmse_vs_baseline"] = summary["pooled_oof_rmse"] - summary["baseline_oof_rmse"]
    summary["delta_oof_mae_vs_baseline"] = summary["pooled_oof_mae"] - summary["baseline_oof_mae"]
    summary.to_csv(report_dir / "oof_metrics_by_experiment.csv", index=False)
    paired = []
    for response, group in oof.groupby("response"):
        wide = group.pivot(index="sample_id", columns="predictor_set", values="squared_error")
        for predictor_set in wide.columns:
            if predictor_set == "baseline_only":
                continue
            delta = wide[predictor_set] - wide["baseline_only"]
            paired.append({"response": response, "predictor_set": predictor_set, "comparison": "model - baseline_only", "n_pairs": int(delta.notna().sum()), "mean_squared_error_delta": float(delta.mean()), "model_squared_error_wins": int((delta < 0).sum()), "baseline_squared_error_wins": int((delta > 0).sum())})
    pd.DataFrame(paired).to_csv(report_dir / "paired_oof_comparisons.csv", index=False)
    c100 = pd.read_csv(config.REPO_ROOT / "results" / "common_split_reports" / "summary_B_10_and_C_100.csv")
    c100 = c100.loc[c100["analysis_set"].eq("C_100"), ["response", "predictor_set", "r2_mean"]]
    summary.merge(c100, on=["response", "predictor_set"], validate="one_to_one").rename(columns={"r2_mean": "c100_mean_split_r2"}).to_csv(report_dir / "c100_vs_loso_r2.csv", index=False)
    shap_wide = pd.concat(shap_values, ignore_index=True)
    metadata_cols = {"sample_id", "design", "experiment_id", "response", "predictor_set", "fold_id", "held_out_site_id", "shap_expected_value"}
    shap_features = [column for column in shap_wide.columns if column not in metadata_cols]
    shap_wide.melt(id_vars=list(metadata_cols), value_vars=shap_features, var_name="feature", value_name="shap_value").to_csv(report_dir / "held_out_shap_long.csv", index=False)
    shap_wide.melt(id_vars=["response", "predictor_set"], value_vars=shap_features, var_name="feature", value_name="shap_value").groupby(["response", "predictor_set", "feature"], as_index=False)["shap_value"].apply(lambda values: values.abs().mean()).rename(columns={"shap_value": "mean_abs_shap"}).to_csv(report_dir / "held_out_shap_feature_summary.csv", index=False)
    (report_dir / "validation_report.json").write_text(json.dumps({"design_validation": design_report, "n_tasks": len(tasks), "status": "complete"}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
