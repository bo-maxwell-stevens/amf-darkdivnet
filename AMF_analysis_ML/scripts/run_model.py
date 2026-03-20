#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import load_dataset
from src.data import prepare_experiment_data
from src.labels import display_model_label
from src.model import TrainingOptions
from src.model import run_model_pipeline
from src.plotting import plot_top10_permutation
from src.utils import ensure_dir
from src.utils import get_slurm_cpus
from src.utils import set_thread_env_vars
from src.utils import setup_logger


LEGACY_ARTIFACTS = [
    "metrics.json",
    "permutation_importance_cv.csv",
    "test_predictions.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one AMF model pipeline.")
    parser.add_argument("--experiment_id", required=True, choices=config.EXPERIMENT_IDS)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--n_repeats", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = config.get_experiment_by_id(args.experiment_id)
    target_col = experiment["response"]
    predictor_set = experiment["predictor_set"]

    logger = setup_logger("run_model")
    set_thread_env_vars()
    n_jobs = get_slurm_cpus(default=1)

    logger.info(
        "Experiment=%s | target=%s | predictor_set=%s | n_jobs=%s | smoke_test=%s | n_repeats=%s",
        args.experiment_id,
        target_col,
        predictor_set,
        n_jobs,
        args.smoke_test,
        args.n_repeats,
    )

    if args.smoke_test:
        options = TrainingOptions(
            n_iter=config.SMOKE_N_ITER,
            n_perm_repeats=config.SMOKE_N_PERM_REPEATS,
            n_repeats=config.SMOKE_N_REPEATS,
            smoke_test=True,
        )
    else:
        options = TrainingOptions()

    if args.n_repeats is not None:
        if args.n_repeats < 1:
            raise ValueError("--n_repeats must be >= 1")
        options.n_repeats = int(args.n_repeats)

    df = load_dataset()
    prepared = prepare_experiment_data(df_raw=df, target_col=target_col, predictor_set=predictor_set)
    logger.info("Predictor count=%s", len(prepared.predictors))
    logger.info("Predictors: %s", prepared.predictors)
    logger.info("Microbiome columns used: %s", prepared.selection.microbiome_cols)
    logger.info(
        "Rows after target filter=%s | ITS missing values set to zero=%s | dropped for remaining missing predictors=%s | rows used=%s",
        prepared.n_rows_after_target_filter,
        prepared.its_missing_filled_to_zero_counts,
        prepared.n_rows_dropped_missing_predictors,
        prepared.n_rows_complete_cases,
    )
    if prepared.missing_predictor_counts:
        logger.info("Remaining predictor missingness after ITS zero-fill: %s", prepared.missing_predictor_counts)

    model_dir = ensure_dir(config.MODELS_ROOT / args.experiment_id)
    ensure_dir(config.FIGURES_DIR)
    ensure_dir(config.TABLES_DIR)
    response_figure_dir = ensure_dir(config.get_shareable_response_dir(target_col))
    legacy_response_figure = response_figure_dir / f"top10_features_repeated_{args.experiment_id}.png"
    if legacy_response_figure.exists():
        legacy_response_figure.unlink()

    for legacy_name in LEGACY_ARTIFACTS:
        legacy_path = model_dir / legacy_name
        if legacy_path.exists():
            legacy_path.unlink()

    result = run_model_pipeline(
        df_raw=df,
        target_col=target_col,
        predictor_set=predictor_set,
        experiment_id=args.experiment_id,
        output_dir=model_dir,
        n_jobs=n_jobs,
        options=options,
        persist_artifacts=True,
    )

    perm_df = pd.DataFrame(result["permutation_importance_repeated"])
    perm_df.head(30).to_csv(
        config.TABLES_DIR / f"top_features_repeated_{args.experiment_id}.csv",
        index=False,
    )
    perm_df.head(30).to_csv(model_dir / "top_features_repeated.csv", index=False)
    plot_top10_permutation(
        perm_df=perm_df,
        model_name=display_model_label(target_col, predictor_set),
        out_path=response_figure_dir / f"top_features_{args.experiment_id}.png",
    )
    plot_top10_permutation(
        perm_df=perm_df,
        model_name=display_model_label(target_col, predictor_set),
        out_path=model_dir / "top10_features_repeated.png",
    )

    logger.info("Completed model %s", args.experiment_id)
    logger.info("Outputs in %s", model_dir)


if __name__ == "__main__":
    main()
