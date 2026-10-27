#!/usr/bin/env python3
"""Run an isolated, fixed-parameter AMF diagnostic that includes D122N1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import ShuffleSplit


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "AMF_analysis_ML" / "configs" / "config.json"
METRICS_ROOT = REPO_ROOT / "Output_AMF_analysis_ML" / "Models"
DEFAULT_DATA_PATH = REPO_ROOT / "Output_AMF_Metadata" / "darkdivnet_amf_merged_metadata.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "diagnostics" / "amf_audit_output"
TARGET = "AMF_AMF"
N_SPLITS = 100
PRIMARY_SPLITS = 10
SPLIT_SEED = 20261007
POOLED_PREDICTOR_SETS = {"alpha", "dark", "alpha__dark", "pool", "completeness", "pool__completeness"}
INFLUENCE_PREDICTOR_SETS = ("alpha__dark", "pool__completeness", "dark", "pool")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--metrics-root", type=Path, default=METRICS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--influence-splits", type=int, default=PRIMARY_SPLITS)
    parser.add_argument("--influence-top-sites", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=1)
    return parser.parse_args()


def normalize_sample_id(value: object) -> str:
    return "".join(char for char in str(value).lower() if char.isalnum())


def correlation_prune_train_only(
    x_train: pd.DataFrame, x_test: pd.DataFrame, threshold: float
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    corr = x_train.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    dropped = [column for column in upper.columns if (upper[column] > threshold).any()]
    return x_train.drop(columns=dropped), x_test.drop(columns=dropped), dropped


def summary(values: pd.Series, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_sd": float(values.std(ddof=0)),
        f"{prefix}_median": float(values.median()),
        f"{prefix}_q025": float(values.quantile(0.025)),
        f"{prefix}_q975": float(values.quantile(0.975)),
    }


def load_config() -> dict[str, object]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def build_predictors(df: pd.DataFrame, cfg: dict[str, object]) -> dict[str, list[str]]:
    soil = list(cfg["soil_features"])
    microbiome = ["ITS_soil_saprotroph", "ITS_plant_pathogen", "ITS_ectomycorrhizal"]
    sets = dict(cfg["diversity_feature_sets"])
    predictors: dict[str, list[str]] = {}
    for name, diversity in sets.items():
        base = soil if name == "env_only" else [*soil, *microbiome]
        columns = list(dict.fromkeys([*base, *diversity]))
        missing = [column for column in columns if column not in df.columns]
        if missing:
            raise ValueError(f"Predictor set {name} has missing columns: {missing}")
        predictors[name] = columns
    return predictors


def prepare_common_data(
    df: pd.DataFrame, predictor_sets: dict[str, list[str]]
) -> tuple[pd.DataFrame, pd.Series, list[str], pd.DataFrame]:
    if "SampleID_x" not in df or TARGET not in df:
        raise ValueError("Merged metadata must contain SampleID_x and AMF_AMF.")
    all_predictors = list(dict.fromkeys(column for columns in predictor_sets.values() for column in columns))
    working = df.copy()
    working[TARGET] = pd.to_numeric(working[TARGET], errors="coerce")
    working.loc[:, all_predictors] = working[all_predictors].apply(pd.to_numeric, errors="coerce")
    its_columns = [column for column in all_predictors if column.startswith("ITS_")]
    working.loc[:, its_columns] = working[its_columns].fillna(0.0)
    usable = working[[TARGET, *all_predictors]].notna().all(axis=1)
    retained = working.loc[usable].copy().reset_index(drop=True)
    excluded = working.loc[~usable, ["SampleID_x", TARGET, *all_predictors]].copy()
    return retained, retained[TARGET].astype(float), all_predictors, excluded


def d122_outlier_facts(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    d122 = data.loc[data["SampleID_x"].map(normalize_sample_id).eq("d122n1")]
    if len(d122) != 1:
        raise ValueError(f"Expected exactly one usable D122N1 row; found {len(d122)}.")
    rows: list[dict[str, object]] = []
    for column in [TARGET, *columns]:
        values = pd.to_numeric(data[column], errors="coerce")
        value = float(d122.iloc[0][column])
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        std = values.std(ddof=0)
        rows.append(
            {
                "column": column,
                "d122_value": value,
                "dataset_min": float(values.min()),
                "dataset_max": float(values.max()),
                "d122_percentile": float((values <= value).mean()),
                "d122_zscore": float((value - values.mean()) / std) if std else np.nan,
                "outside_1_5_iqr": bool(value < q1 - 1.5 * iqr or value > q3 + 1.5 * iqr),
            }
        )
    return pd.DataFrame(rows)


def fit_and_score(
    data: pd.DataFrame,
    y: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    columns: list[str],
    params: dict[str, object],
    threshold: float,
    random_state: int,
    n_jobs: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    x_train, x_test, corr_dropped = correlation_prune_train_only(
        data.loc[train_idx, columns], data.loc[test_idx, columns], threshold
    )
    model_params = {key.removeprefix("regressor__"): value for key, value in params.items()}
    model = RandomForestRegressor(random_state=random_state, n_jobs=n_jobs, **model_params)
    model.fit(x_train, y.iloc[train_idx])
    prediction = model.predict(x_test)
    y_test = y.iloc[test_idx]
    score = {
        "test_r2": r2_score(y_test, prediction),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, prediction))),
        "test_mae": mean_absolute_error(y_test, prediction),
        "n_features_raw": len(columns),
        "n_features_post_corr": x_train.shape[1],
        "corr_dropped": ";".join(corr_dropped),
    }
    predictions = pd.DataFrame(
        {
            "SampleID_x": data.loc[test_idx, "SampleID_x"].to_numpy(),
            "canonical": data.loc[test_idx, "canonical"].to_numpy() if "canonical" in data else data.loc[test_idx, "SampleID_x"].to_numpy(),
            "y_true": y_test.to_numpy(),
            "y_pred": prediction,
        }
    )
    predictions["residual"] = predictions["y_true"] - predictions["y_pred"]
    predictions["absolute_residual"] = predictions["residual"].abs()
    return score, predictions


def run_matched_d122_comparison(
    data: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    predictor_sets: dict[str, list[str]],
    fixed_params: dict[str, dict[str, object]],
    threshold: float,
    args: argparse.Namespace,
    d122_position: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    retained_idx = np.delete(np.arange(len(data)), d122_position)
    excluded_data = data.iloc[retained_idx].reset_index(drop=True)
    excluded_y = y.iloc[retained_idx].reset_index(drop=True)
    regenerated_splits = list(
        ShuffleSplit(n_splits=PRIMARY_SPLITS, test_size=0.2, random_state=SPLIT_SEED).split(excluded_data, excluded_y)
    )
    score_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    for split_id, (train_idx, test_idx) in enumerate(splits[:PRIMARY_SPLITS], start=1):
        matched_train = train_idx[train_idx != d122_position]
        matched_test = test_idx[test_idx != d122_position]
        for predictor_set in ("alpha__dark", "pool__completeness"):
            for variant, variant_data, variant_y, variant_train, variant_test in (
                ("include_d122", data, y, train_idx, test_idx),
                ("matched_exclude_d122", data, y, matched_train, matched_test),
                ("regenerated_exclude_d122", excluded_data, excluded_y, regenerated_splits[split_id - 1][0], regenerated_splits[split_id - 1][1]),
            ):
                score, predictions = fit_and_score(
                    variant_data, variant_y, variant_train, variant_test, predictor_sets[predictor_set],
                    fixed_params[predictor_set], threshold, SPLIT_SEED + split_id, args.n_jobs,
                )
                score_rows.append({"split": split_id, "predictor_set": predictor_set, "variant": variant, **score})
                predictions.insert(0, "variant", variant)
                predictions.insert(0, "predictor_set", predictor_set)
                predictions.insert(0, "split", split_id)
                prediction_frames.append(predictions)
    scores = pd.DataFrame(score_rows)
    comparisons: list[dict[str, object]] = []
    for predictor_set, group in scores.groupby("predictor_set", sort=False):
        wide = group.pivot(index="split", columns="variant", values=["test_r2", "test_rmse"])
        for metric in ("test_r2", "test_rmse"):
            for contrast, left, right in (
                ("include_minus_matched_exclude", "include_d122", "matched_exclude_d122"),
                ("matched_exclude_minus_regenerated_exclude", "matched_exclude_d122", "regenerated_exclude_d122"),
            ):
                difference = wide[metric][left] - wide[metric][right]
                comparisons.append(
                    {"predictor_set": predictor_set, "metric": metric, "contrast": contrast, "n_splits": len(difference), **summary(difference, "difference")}
                )
    return scores, pd.concat(prediction_frames, ignore_index=True), pd.DataFrame(comparisons)


def run_influence_diagnostic(
    data: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    predictor_sets: dict[str, list[str]],
    fixed_params: dict[str, dict[str, object]],
    threshold: float,
    args: argparse.Namespace,
    targeted_sample_ids: set[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for split_id, (train_idx, test_idx) in enumerate(splits[: args.influence_splits], start=1):
        for predictor_set in INFLUENCE_PREDICTOR_SETS:
            baseline, _ = fit_and_score(data, y, train_idx, test_idx, predictor_sets[predictor_set], fixed_params[predictor_set], threshold, SPLIT_SEED + split_id, args.n_jobs)
            for removed_idx in train_idx:
                if normalize_sample_id(data.loc[removed_idx, "SampleID_x"]) not in targeted_sample_ids:
                    continue
                reduced_train = train_idx[train_idx != removed_idx]
                reduced, _ = fit_and_score(data, y, reduced_train, test_idx, predictor_sets[predictor_set], fixed_params[predictor_set], threshold, SPLIT_SEED + split_id, args.n_jobs)
                rows.append(
                    {
                        "split": split_id,
                        "predictor_set": predictor_set,
                        "removed_sample_id": data.loc[removed_idx, "SampleID_x"],
                        "removed_canonical": data.loc[removed_idx, "canonical"] if "canonical" in data else data.loc[removed_idx, "SampleID_x"],
                        "baseline_r2": baseline["test_r2"],
                        "loo_r2": reduced["test_r2"],
                        "delta_r2_remove_minus_baseline": reduced["test_r2"] - baseline["test_r2"],
                        "baseline_rmse": baseline["test_rmse"],
                        "loo_rmse": reduced["test_rmse"],
                        "delta_rmse_remove_minus_baseline": reduced["test_rmse"] - baseline["test_rmse"],
                    }
                )
    return pd.DataFrame(rows)


def write_report(output_dir: Path, args: argparse.Namespace, n_rows: int, dropped: int) -> None:
    (output_dir / "README.md").write_text(
        "# AMF D122 Audit\n\n"
        "This isolated diagnostic loads the raw merged metadata directly and intentionally retains "
        "`D122N1`; it does not call the primary pipeline loader, create primary outputs, or alter figures.\n\n"
        "## Method\n\n"
        f"- Common 80/20 `ShuffleSplit` partitions: {args.n_splits}, random seed `{SPLIT_SEED}`.\n"
        f"- Common complete-case analysis set: {n_rows} rows; {dropped} rows excluded for missing target/non-ITS predictors. Missing ITS functional-group values are set to zero, matching the primary model rule.\n"
        "- Eight configured AMF predictor sets are fitted on every partition. Correlation pruning uses only each training partition and the configured 0.8 threshold.\n"
        "- Each predictor set uses the recorded `final_best_params` from its current primary AMF model metrics file. No tuning is performed here.\n\n"
        "## Critical Caveat\n\n"
        "These are sensitivity diagnostics, not replacement model results: hyperparameters were selected in the original analysis without D122N1 and are reused here. The 100 repeated holdouts overlap and are not independent replicates; paired p-values are descriptive rather than confirmatory inference.\n\n"
        "`scores_100_splits.csv` contains split-level scores; `summary_100_splits.csv` and `summary_primary_10_splits.csv` summarize all and first ten common splits; `paired_alpha_dark_comparisons.csv` contrasts `alpha__dark` against every other set; `d122_split_membership.csv` and `d122_outlier_facts.csv` document D122N1. `matched_d122_*` separates D122 removal from regenerated-partition effects. `influence_leave_one_train_sample.csv` removes one training sample at a time on the first limited common splits. `pooled_*` and `alpha_dark_residual_*` provide repeated-holdout prediction and residual diagnostics.\n\n"
        f"Matched D122 exclusion can change the held-out sample set when D122N1 was in test, so it is not a pure training-only influence estimate. The influence diagnostic uses fixed models and {args.influence_splits} limited, overlapping split(s), targeting D122N1 plus the {args.influence_top_sites} sites with the largest mean alpha/dark residual; it measures local prediction sensitivity, not population-level case-deletion inference.\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.n_splits < PRIMARY_SPLITS:
        raise ValueError(f"--n-splits must be at least {PRIMARY_SPLITS}.")
    if not 1 <= args.influence_splits <= args.n_splits:
        raise ValueError("--influence-splits must be between 1 and --n-splits.")
    if not args.data_path.exists():
        raise FileNotFoundError(f"Merged metadata not found: {args.data_path}")

    cfg = load_config()
    df = pd.read_csv(args.data_path)
    predictor_sets = build_predictors(df, cfg)
    data, y, all_predictors, excluded = prepare_common_data(df, predictor_sets)
    if not data["SampleID_x"].map(normalize_sample_id).eq("d122n1").any():
        raise ValueError("D122N1 was not retained in the common diagnostic data set.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed_params: dict[str, dict[str, object]] = {}
    for predictor_set in predictor_sets:
        metrics_path = args.metrics_root / f"{TARGET}__{predictor_set}" / "metrics_repeated_splits.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Current model metrics not found: {metrics_path}")
        fixed_params[predictor_set] = json.loads(metrics_path.read_text(encoding="utf-8"))["final_best_params"]

    splits = list(
        ShuffleSplit(n_splits=args.n_splits, test_size=float(cfg["test_size"]), random_state=SPLIT_SEED).split(data, y)
    )
    score_rows: list[dict[str, object]] = []
    pooled_prediction_frames: list[pd.DataFrame] = []
    membership_rows: list[dict[str, object]] = []
    d122_position = int(np.flatnonzero(data["SampleID_x"].map(normalize_sample_id).eq("d122n1"))[0])
    for split_id, (train_idx, test_idx) in enumerate(splits, start=1):
        membership_rows.append(
            {
                "split": split_id,
                "d122_partition": "test" if d122_position in test_idx else "train",
                "train_size": len(train_idx),
                "test_size": len(test_idx),
            }
        )
        for predictor_set, columns in predictor_sets.items():
            score, predictions = fit_and_score(
                data, y, train_idx, test_idx, columns, fixed_params[predictor_set],
                float(cfg["correlation_prune_threshold"]), SPLIT_SEED + split_id, args.n_jobs,
            )
            score_rows.append({"split": split_id, "predictor_set": predictor_set, **score})
            if predictor_set in POOLED_PREDICTOR_SETS:
                predictions.insert(0, "predictor_set", predictor_set)
                predictions.insert(0, "split", split_id)
                pooled_prediction_frames.append(predictions)

    scores = pd.DataFrame(score_rows)
    scores.to_csv(output_dir / "scores_100_splits.csv", index=False)
    pd.DataFrame(membership_rows).to_csv(output_dir / "d122_split_membership.csv", index=False)
    d122_outlier_facts(data, all_predictors).to_csv(output_dir / "d122_outlier_facts.csv", index=False)
    excluded.to_csv(output_dir / "excluded_from_common_data.csv", index=False)
    pd.DataFrame(
        [{"predictor_set": name, **params} for name, params in fixed_params.items()]
    ).to_csv(output_dir / "fixed_parameters_from_current_metrics.csv", index=False)

    def make_summary(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"predictor_set": name, "n_splits": len(group), **summary(group["test_r2"], "r2"), **summary(group["test_rmse"], "rmse"), **summary(group["test_mae"], "mae")}
                for name, group in frame.groupby("predictor_set", sort=False)
            ]
        )

    make_summary(scores).to_csv(output_dir / "summary_100_splits.csv", index=False)
    make_summary(scores.loc[scores["split"] <= PRIMARY_SPLITS]).to_csv(
        output_dir / "summary_primary_10_splits.csv", index=False
    )
    pooled_predictions = pd.concat(pooled_prediction_frames, ignore_index=True)
    pooled_predictions.to_csv(output_dir / "pooled_predictions_alpha_dark_pool_completeness.csv", index=False)
    pooled_rows: list[dict[str, object]] = []
    for predictor_set, group in pooled_predictions.groupby("predictor_set", sort=False):
        pooled_rows.append(
            {
                "predictor_set": predictor_set,
                "n_predictions": len(group),
                "n_unique_samples": group["SampleID_x"].nunique(),
                "pooled_r2": r2_score(group["y_true"], group["y_pred"]),
                "pooled_rmse": float(np.sqrt(mean_squared_error(group["y_true"], group["y_pred"]))),
                "pooled_mae": mean_absolute_error(group["y_true"], group["y_pred"]),
                "mean_residual": float(group["residual"].mean()),
            }
        )
    pd.DataFrame(pooled_rows).to_csv(output_dir / "pooled_prediction_summary_alpha_dark_pool_completeness.csv", index=False)
    alpha_dark_predictions = pooled_predictions.loc[pooled_predictions["predictor_set"].eq("alpha__dark")].copy()
    alpha_dark_predictions.to_csv(output_dir / "alpha_dark_residual_predictions.csv", index=False)
    residual_sites = (
        alpha_dark_predictions.groupby(["SampleID_x", "canonical"], as_index=False)
        .agg(
            n_test_predictions=("residual", "size"),
            y_true=("y_true", "first"),
            mean_prediction=("y_pred", "mean"),
            mean_residual=("residual", "mean"),
            mean_absolute_residual=("absolute_residual", "mean"),
            max_absolute_residual=("absolute_residual", "max"),
        )
        .sort_values(["mean_absolute_residual", "n_test_predictions"], ascending=[False, False])
    )
    residual_sites.to_csv(output_dir / "alpha_dark_residual_sites.csv", index=False)
    d122_residuals = pooled_predictions.loc[
        pooled_predictions["SampleID_x"].map(normalize_sample_id).eq("d122n1")
    ].copy()
    d122_residuals.to_csv(output_dir / "d122_test_residuals.csv", index=False)
    wide = scores.pivot(index="split", columns="predictor_set", values="test_r2")
    paired_rows: list[dict[str, object]] = []
    for comparator in predictor_sets:
        if comparator == "alpha__dark":
            continue
        difference = wide["alpha__dark"] - wide[comparator]
        try:
            wilcoxon_p = float(wilcoxon(difference).pvalue)
        except ValueError:
            wilcoxon_p = np.nan
        paired_rows.append(
            {
                "comparison": f"alpha__dark - {comparator}",
                "n_splits": len(difference),
                **summary(difference, "r2_difference"),
                "alpha_dark_better_splits": int((difference > 0).sum()),
                "paired_ttest_pvalue": float(ttest_rel(wide["alpha__dark"], wide[comparator]).pvalue),
                "wilcoxon_pvalue": wilcoxon_p,
            }
        )
    pd.DataFrame(paired_rows).to_csv(output_dir / "paired_alpha_dark_comparisons.csv", index=False)
    matched_scores, matched_predictions, matched_summary = run_matched_d122_comparison(
        data, y, splits, predictor_sets, fixed_params, float(cfg["correlation_prune_threshold"]), args, d122_position
    )
    matched_scores.to_csv(output_dir / "matched_d122_scores.csv", index=False)
    matched_predictions.to_csv(output_dir / "matched_d122_predictions.csv", index=False)
    matched_summary.to_csv(output_dir / "matched_d122_effect_summary.csv", index=False)
    targeted_ids = {"d122n1"}
    targeted_ids.update(
        residual_sites.head(args.influence_top_sites)["SampleID_x"].map(normalize_sample_id).tolist()
    )
    influence = run_influence_diagnostic(
        data, y, splits, predictor_sets, fixed_params, float(cfg["correlation_prune_threshold"]), args, targeted_ids
    )
    influence.to_csv(output_dir / "influence_leave_one_train_sample.csv", index=False)
    influence_summary = (
        influence.groupby(["predictor_set", "removed_sample_id", "removed_canonical"], as_index=False)
        .agg(
            n_train_splits=("split", "size"),
            mean_delta_r2=("delta_r2_remove_minus_baseline", "mean"),
            mean_delta_rmse=("delta_rmse_remove_minus_baseline", "mean"),
            max_abs_delta_r2=("delta_r2_remove_minus_baseline", lambda values: float(values.abs().max())),
        )
        .sort_values(["predictor_set", "mean_delta_r2"], ascending=[True, True])
    )
    influence_summary.to_csv(output_dir / "influence_leave_one_train_sample_summary.csv", index=False)
    write_report(output_dir, args, len(data), len(excluded))
    print(f"Wrote diagnostic results to {output_dir}")


if __name__ == "__main__":
    main()
