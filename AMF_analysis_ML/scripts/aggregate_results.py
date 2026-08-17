#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import load_dataset
from src.data import prepare_experiment_data
from src.data import resolve_column_sets
from src.plotting import plot_r2_heatmap
from src.utils import ensure_dir
from src.utils import read_json
from src.utils import setup_logger


FIGURE_EXCLUDED_RESPONSES = {"amf_prop_reads_cultured"}


def _write_column_selection_report(df: pd.DataFrame, out_path: Path) -> None:
    selection = resolve_column_sets(df)
    lines = [
        "# Column Selection Report",
        "",
        "## Baseline predictors (soil/environment + microbiome functional groups)",
        f"- Count: {len(selection.baseline_cols)}",
        f"- Columns: {', '.join(selection.baseline_cols)}",
        "",
        "## Microbiome functional group columns",
    ]
    for key, value in selection.microbiome_cols.items():
        lines.append(f"- {key}: {value}")

    lines.append("")
    lines.append("## Diversity predictor sets")
    for set_name, columns in selection.diversity_cols.items():
        lines.append(f"- {set_name}: {', '.join(columns)}")

    lines.append("")
    lines.append("## Ambiguity resolution")
    if selection.ambiguous_notes:
        for note in selection.ambiguous_notes:
            lines.append(f"- {note}")
    else:
        lines.append("- No ambiguous column matches detected")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    logger = setup_logger("aggregate_results")

    ensure_dir(config.TABLES_DIR)
    ensure_dir(config.FIGURES_DIR)
    ensure_dir(config.FINAL_MAIN_DIR)

    deprecated_tables = [
        config.TABLES_DIR / "average_train_test_split_results.csv",
        config.TABLES_DIR / "best_vs_average_split_differences.csv",
    ]
    for path in deprecated_tables:
        if path.exists():
            path.unlink()

    df = load_dataset()
    _write_column_selection_report(df, config.TABLES_DIR / "column_selection_report.md")

    summary_rows: list[dict[str, object]] = []
    missing: list[str] = []
    predictor_rows: list[dict[str, object]] = []
    dry_run_rows: list[dict[str, object]] = []

    for exp in config.EXPERIMENTS:
        exp_id = exp["experiment_id"]
        response = exp["response"]
        predictor_set = exp["predictor_set"]

        try:
            prepared = prepare_experiment_data(
                df_raw=df,
                target_col=response,
                predictor_set=predictor_set,
            )
            predictors = prepared.predictors
            n_samples_target = int(prepared.n_rows_after_target_filter)
            n_samples_complete = int(prepared.n_rows_complete_cases)
            dropped_missing = int(prepared.n_rows_dropped_missing_predictors)
        except Exception:
            predictors = []
            n_samples_target = 0
            n_samples_complete = 0
            dropped_missing = 0

        predictor_rows.append(
            {
                "experiment_id": exp_id,
                "target_col": response,
                "predictor_set": predictor_set,
                "n_predictors": len(predictors),
                "predictors": "|".join(predictors),
            }
        )
        dry_run_rows.append(
            {
                "response": response,
                "predictor_set": predictor_set,
                "n_samples_after_target_filter": n_samples_target,
                "n_samples_dropped_missing_predictors": dropped_missing,
                "n_samples_complete_cases": n_samples_complete,
                "n_predictors": len(predictors),
            }
        )

        exp_dir = config.MODELS_ROOT / exp_id
        metrics_path = exp_dir / "metrics_repeated_splits.json"
        cv_summary_path = exp_dir / "cv_summary.json"
        if not cv_summary_path.exists():
            legacy_cv_summary_path = exp_dir / "cv_summary_groupkfold.json"
            if legacy_cv_summary_path.exists():
                cv_summary_path = legacy_cv_summary_path
        if not metrics_path.exists() or not cv_summary_path.exists():
            missing.append(exp_id)
            continue

        metrics = read_json(metrics_path)
        cv_summary = read_json(cv_summary_path)

        summary_rows.append(
            {
                "experiment_id": exp_id,
                "target_col": response,
                "predictor_set": predictor_set,
                "n_samples_used": metrics.get("n_rows"),
                "n_repeats": metrics.get("n_repeats"),
                "test_r2_mean": metrics.get("test_r2_mean"),
                "test_r2_sd": metrics.get("test_r2_sd"),
                "test_r2_median": metrics.get("test_r2_median"),
                "test_r2_iqr": metrics.get("test_r2_iqr"),
                "test_rmse_mean": metrics.get("test_rmse_mean"),
                "test_rmse_sd": metrics.get("test_rmse_sd"),
                "test_rmse_median": metrics.get("test_rmse_median"),
                "test_rmse_iqr": metrics.get("test_rmse_iqr"),
                "test_mae_mean": metrics.get("test_mae_mean"),
                "test_mae_sd": metrics.get("test_mae_sd"),
                "test_mae_median": metrics.get("test_mae_median"),
                "test_mae_iqr": metrics.get("test_mae_iqr"),
                "test_spearman_mean": metrics.get("test_spearman_mean"),
                "test_spearman_sd": metrics.get("test_spearman_sd"),
                "test_spearman_median": metrics.get("test_spearman_median"),
                "test_spearman_iqr": metrics.get("test_spearman_iqr"),
                "cv_r2_mean": cv_summary.get("cv_r2_mean"),
                "cv_r2_sd": cv_summary.get("cv_r2_sd"),
                "cv_r2_median": cv_summary.get("cv_r2_median"),
                "cv_r2_iqr": cv_summary.get("cv_r2_iqr"),
                "cv_rmse_mean": cv_summary.get("cv_rmse_mean"),
                "cv_rmse_sd": cv_summary.get("cv_rmse_sd"),
                "cv_rmse_median": cv_summary.get("cv_rmse_median"),
                "cv_rmse_iqr": cv_summary.get("cv_rmse_iqr"),
                "cv_mae_mean": cv_summary.get("cv_mae_mean"),
                "cv_mae_sd": cv_summary.get("cv_mae_sd"),
                "cv_mae_median": cv_summary.get("cv_mae_median"),
                "cv_mae_iqr": cv_summary.get("cv_mae_iqr"),
            }
        )

    predictor_df = pd.DataFrame(predictor_rows)
    dry_df = pd.DataFrame(dry_run_rows)
    summary_df = pd.DataFrame(summary_rows)

    dry_df.to_csv(config.TABLES_DIR / "dry_run_response_predictor_counts.csv", index=False)
    predictor_df.to_csv(config.TABLES_DIR / "model_predictors_by_experiment.csv", index=False)

    if summary_df.empty:
        logger.warning("No completed repeated-split outputs found. Wrote predictor and dry-run tables only.")
        return

    summary_df = summary_df.sort_values(["target_col", "predictor_set"]).reset_index(drop=True)
    summary_df.to_csv(config.TABLES_DIR / "model_comparison_summary.csv", index=False)

    key_cols = [
        "experiment_id",
        "target_col",
        "predictor_set",
        "test_r2_mean",
        "test_r2_sd",
        "test_rmse_mean",
        "test_mae_mean",
        "cv_r2_mean",
        "cv_r2_sd",
        "n_samples_used",
        "n_repeats",
    ]
    summary_df[key_cols].to_csv(config.TABLES_DIR / "model_comparison_key_metrics.csv", index=False)

    metric = config.BEST_MODEL_METRIC
    best_idx = summary_df.groupby("target_col")[metric].idxmax()
    best_df = summary_df.loc[best_idx].sort_values("target_col").reset_index(drop=True)
    best_df.to_csv(config.TABLES_DIR / "best_models_by_response.csv", index=False)

    missing_count = len(missing)
    expected_count = len(config.EXPERIMENTS)
    if missing_count > 0:
        logger.warning(
            "Partial outputs detected: missing %s of %s experiments. Heatmap will include NA cells.",
            missing_count,
            expected_count,
        )
        pd.DataFrame({"missing_experiment_id": missing}).to_csv(
            config.TABLES_DIR / "missing_experiments.csv",
            index=False,
        )
    else:
        missing_path = config.TABLES_DIR / "missing_experiments.csv"
        if missing_path.exists():
            missing_path.unlink()

    heatmap_path = config.FINAL_MAIN_DIR / "Figure2_model_heatmap.png"
    main_predictor_sets = [
        "env_only",
        "baseline_only",
        "alpha",
        "pool",
        "completeness",
        "pool__completeness",
    ]
    plot_r2_heatmap(
        summary_df=summary_df,
        out_path=heatmap_path,
        responses=[resp for resp in config.TARGET_COLUMNS if resp not in FIGURE_EXCLUDED_RESPONSES],
        predictor_sets=main_predictor_sets,
        value_col="test_r2_mean",
        bottom_span_label="Plant models (all include Environment + ITS)",
        bottom_span_columns=["alpha", "pool", "completeness", "pool__completeness"],
        bottom_span_outline=False,
        xlabel_text="",
        bottom_span_y=-0.31,
    )

    logger.info("Wrote summary table: %s", config.TABLES_DIR / "model_comparison_summary.csv")
    logger.info("Wrote key metrics table: %s", config.TABLES_DIR / "model_comparison_key_metrics.csv")
    logger.info("Wrote best-model table: %s", config.TABLES_DIR / "best_models_by_response.csv")
    logger.info("Wrote predictor table: %s", config.TABLES_DIR / "model_predictors_by_experiment.csv")
    logger.info("Wrote dry-run table: %s", config.TABLES_DIR / "dry_run_response_predictor_counts.csv")
    logger.info("Wrote heatmap (test_r2_mean): %s", heatmap_path)


if __name__ == "__main__":
    main()
