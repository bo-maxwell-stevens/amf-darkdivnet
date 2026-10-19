from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline

from src import config
from src.data import prepare_experiment_data
from src.features import correlation_prune_train_only
from src.utils import loky_backend
from src.utils import write_json


@dataclass
class TrainingOptions:
    n_iter: int = config.DEFAULT_N_ITER
    n_perm_repeats: int = config.DEFAULT_N_PERM_REPEATS
    n_repeats: int = config.N_REPEATS
    smoke_test: bool = False


def build_preprocessor(x_frame: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = x_frame.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [col for col in x_frame.columns if col not in numeric_cols]
    transformers: list[tuple[str, object, list[str]]] = []

    if numeric_cols:
        transformers.append(("num", "passthrough", numeric_cols))

    if categorical_cols:
        from sklearn.preprocessing import OneHotEncoder

        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
        transformers.append(("cat", ohe, categorical_cols))

    if not transformers:
        raise ValueError("No predictors available to build the preprocessing pipeline.")

    return ColumnTransformer(transformers)


def build_rf(random_state: int, n_jobs: int) -> RandomForestRegressor:
    return RandomForestRegressor(random_state=random_state, n_jobs=n_jobs)


def _safe_kfold(n_rows: int, random_state: int, context: str) -> KFold:
    n_splits = min(config.N_FOLDS, n_rows)
    if n_splits < 2:
        raise ValueError(
            f"Cannot run KFold for {context}: need at least 2 rows, found {n_rows}."
        )
    if n_splits != config.N_FOLDS:
        warnings.warn(
            (
                f"Reduced KFold n_splits from {config.N_FOLDS} to {n_splits} "
                f"for {context} (n_rows={n_rows})."
            ),
            RuntimeWarning,
        )
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _param_dist() -> dict[str, object]:
    rf_cfg = config.RF_PARAM_DISTRIBUTIONS
    return {
        "regressor__n_estimators": randint(*rf_cfg["n_estimators"]),
        "regressor__max_depth": randint(*rf_cfg["max_depth"]),
        "regressor__min_samples_split": randint(*rf_cfg["min_samples_split"]),
        "regressor__min_samples_leaf": randint(*rf_cfg["min_samples_leaf"]),
        "regressor__max_features": list(rf_cfg["max_features"]),
    }


def _stable_repeat_seed(experiment_id: str, repeat_idx: int) -> int:
    digest = hashlib.sha256(f"{experiment_id}::{repeat_idx}".encode("utf-8")).digest()
    hashed = int.from_bytes(digest[:4], byteorder="big", signed=False)
    return int((config.RANDOM_SEED_BASE + hashed + repeat_idx) % (2**32 - 1))


def _summarize(values: pd.Series, prefix: str) -> dict[str, float]:
    clean = values.dropna().astype(float)
    if clean.empty:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_sd": float("nan"),
            f"{prefix}_median": float("nan"),
            f"{prefix}_iqr": float("nan"),
            f"{prefix}_ci95_low": float("nan"),
            f"{prefix}_ci95_high": float("nan"),
        }

    q25 = float(clean.quantile(0.25))
    q75 = float(clean.quantile(0.75))
    return {
        f"{prefix}_mean": float(clean.mean()),
        f"{prefix}_sd": float(clean.std(ddof=0)),
        f"{prefix}_median": float(clean.median()),
        f"{prefix}_iqr": float(q75 - q25),
        f"{prefix}_ci95_low": float(clean.quantile(0.025)),
        f"{prefix}_ci95_high": float(clean.quantile(0.975)),
    }


def _base_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    rho, _ = spearmanr(y_true, y_pred, nan_policy="omit")
    if np.isnan(rho):
        rho = 0.0
    return {
        "test_r2": float(r2_score(y_true, y_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "test_mae": float(mean_absolute_error(y_true, y_pred)),
        "test_spearman": float(rho),
    }


def _tune_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_jobs: int,
    options: TrainingOptions,
    random_state: int,
    context: str,
) -> RandomizedSearchCV:
    pipe = Pipeline(
        [
            ("preprocess", build_preprocessor(x_train)),
            ("regressor", build_rf(random_state=random_state, n_jobs=n_jobs)),
        ]
    )
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=_param_dist(),
        n_iter=options.n_iter,
        scoring="r2",
        cv=_safe_kfold(n_rows=len(y_train), random_state=random_state, context=context),
        random_state=random_state,
        n_jobs=n_jobs,
        refit=True,
    )
    with loky_backend(n_jobs=n_jobs):
        search.fit(x_train, y_train)
    return search


def _evaluate_kfold(
    x_full: pd.DataFrame,
    y_full: pd.Series,
    best_params: dict[str, object],
    n_jobs: int,
    random_state: int,
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    cv = _safe_kfold(n_rows=len(y_full), random_state=random_state, context="full-data-kfold")
    for fold_id, (train_idx, valid_idx) in enumerate(cv.split(x_full, y_full), start=1):
        x_train = x_full.iloc[train_idx].copy()
        x_valid = x_full.iloc[valid_idx].copy()
        y_train = y_full.iloc[train_idx].copy()
        y_valid = y_full.iloc[valid_idx].copy()

        fold_model = Pipeline(
            [
                ("preprocess", build_preprocessor(x_train)),
                ("regressor", build_rf(random_state=random_state + fold_id, n_jobs=n_jobs)),
            ]
        )
        fold_model.set_params(**best_params)
        with loky_backend(n_jobs=n_jobs):
            fold_model.fit(x_train, y_train)

        y_pred = fold_model.predict(x_valid)
        metrics = _base_metrics(y_valid, y_pred)
        rows.append(
            {
                "fold": int(fold_id),
                "n_train": int(len(train_idx)),
                "n_valid": int(len(valid_idx)),
                "r2": metrics["test_r2"],
                "rmse": metrics["test_rmse"],
                "mae": metrics["test_mae"],
                "spearman": metrics["test_spearman"],
            }
        )
    return pd.DataFrame(rows)


def _held_out_shap_values(estimator: Pipeline, x_test: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transformed-feature SHAP values back to input predictor columns."""
    import shap

    preprocessor = estimator.named_steps["preprocess"]
    regressor = estimator.named_steps["regressor"]
    transformed = preprocessor.transform(x_test)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    transformed_names = [str(name).split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    shap_values = np.asarray(shap.TreeExplainer(regressor).shap_values(transformed))
    grouped: dict[str, np.ndarray] = {}
    source_columns = sorted(x_test.columns, key=len, reverse=True)
    for index, transformed_name in enumerate(transformed_names):
        source = next(
            (
                column
                for column in source_columns
                if transformed_name == column or transformed_name.startswith(f"{column}_")
            ),
            transformed_name,
        )
        grouped[source] = grouped.get(source, np.zeros(len(x_test), dtype=float)) + shap_values[:, index]
    return pd.DataFrame(grouped, index=x_test.index)


def run_common_split_task(
    x_train_raw: pd.DataFrame,
    x_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    test_sample_ids: pd.Series,
    n_jobs: int,
    options: TrainingOptions,
    random_state: int,
    save_held_out_shap: bool = False,
) -> dict[str, object]:
    """Fit and evaluate one externally defined split without using test labels for fitting."""
    x_train, x_test, corr_dropped = correlation_prune_train_only(
        x_train=x_train_raw,
        x_test=x_test_raw,
        threshold=config.CORR_THRESHOLD,
    )
    search = _tune_model(
        x_train=x_train,
        y_train=y_train,
        n_jobs=n_jobs,
        options=options,
        random_state=random_state,
        context="common-split-task",
    )
    with loky_backend(n_jobs=n_jobs):
        perm = permutation_importance(
            estimator=search.best_estimator_,
            X=x_test,
            y=y_test,
            scoring="r2",
            n_repeats=options.n_perm_repeats,
            random_state=random_state + 17,
            n_jobs=n_jobs,
        )
    y_pred = search.best_estimator_.predict(x_test)
    metrics = _base_metrics(y_test, y_pred)
    metrics.update(
        {
            "train_size": int(len(y_train)),
            "test_size": int(len(y_test)),
            "n_features_raw": int(x_train_raw.shape[1]),
            "n_corr_dropped": int(len(corr_dropped)),
            "n_features_post_corr": int(x_train.shape[1]),
            "best_cv_r2": float(search.best_score_),
            "random_state": int(random_state),
            "corr_dropped": corr_dropped,
            "best_params": {
                key: (int(value) if isinstance(value, np.integer) else value)
                for key, value in search.best_params_.items()
            },
        }
    )
    result: dict[str, object] = {
        "metrics": metrics,
        "predictions": pd.DataFrame(
            {
                "sample_id": test_sample_ids.astype(str).values,
                "y_true": y_test.values,
                "y_pred": y_pred,
                "residual": y_test.values - y_pred,
            }
        ),
        "permutation_importance": pd.DataFrame(
            {
                "feature": x_test.columns,
                "perm_importance_mean": perm.importances_mean,
                "perm_importance_sd": perm.importances_std,
            }
        ),
    }
    if save_held_out_shap:
        result["held_out_features"] = x_test.reset_index(drop=True)
        result["held_out_shap"] = _held_out_shap_values(search.best_estimator_, x_test).reset_index(drop=True)
    return result


def run_external_fold_task(
    x_train_raw: pd.DataFrame,
    x_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    test_sample_ids: pd.Series,
    n_jobs: int,
    options: TrainingOptions,
    random_state: int,
) -> dict[str, object]:
    """Fit one externally defined fold and return only held-out prediction primitives."""
    x_train, x_test, corr_dropped = correlation_prune_train_only(
        x_train=x_train_raw,
        x_test=x_test_raw,
        threshold=config.CORR_THRESHOLD,
    )
    search = _tune_model(
        x_train=x_train,
        y_train=y_train,
        n_jobs=n_jobs,
        options=options,
        random_state=random_state,
        context="external-fold-task",
    )
    y_pred = search.best_estimator_.predict(x_test)
    from src.heldout_shap import explain_tree_pipeline_inputs

    shap_result = explain_tree_pipeline_inputs(search.best_estimator_, x_test)
    if shap_result.reconstruction_max_abs_error > 1e-8:
        raise ValueError(
            f"Held-out SHAP additivity failed: max absolute reconstruction error "
            f"{shap_result.reconstruction_max_abs_error:.3e}"
        )
    predictions = pd.DataFrame(
        {
            "sample_id": test_sample_ids.astype(str).to_numpy(),
            "y_true": y_test.to_numpy(),
            "y_pred": y_pred,
            "training_mean_prediction": float(y_train.mean()),
        }
    )
    predictions["residual"] = predictions["y_true"] - predictions["y_pred"]
    predictions["absolute_error"] = predictions["residual"].abs()
    predictions["squared_error"] = predictions["residual"] ** 2
    metrics = {
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "n_features_raw": int(x_train_raw.shape[1]),
        "n_corr_dropped": int(len(corr_dropped)),
        "n_features_post_corr": int(x_train.shape[1]),
        "corr_dropped": corr_dropped,
        "best_cv_r2": float(search.best_score_),
        "random_state": int(random_state),
        "best_params": {
            key: (int(value) if isinstance(value, np.integer) else value)
            for key, value in search.best_params_.items()
        },
        "shap_expected_value": shap_result.expected_value,
        "shap_reconstruction_max_abs_error": shap_result.reconstruction_max_abs_error,
    }
    return {
        "metrics": metrics,
        "predictions": predictions,
        "held_out_features": shap_result.feature_values.reset_index(drop=True),
        "held_out_shap": shap_result.shap_values.reset_index(drop=True),
        "shap_feature_map": shap_result.feature_map,
    }


def run_model_pipeline(
    df_raw: pd.DataFrame,
    target_col: str,
    predictor_set: str,
    experiment_id: str,
    output_dir: Path,
    n_jobs: int,
    options: TrainingOptions,
    persist_artifacts: bool = True,
) -> dict[str, object]:
    prepared = prepare_experiment_data(
        df_raw=df_raw,
        target_col=target_col,
        predictor_set=predictor_set,
    )
    df = prepared.df
    y = prepared.y
    x_all = prepared.x
    predictors = prepared.predictors
    micro_cols = prepared.micro_cols

    split_rows: list[dict[str, object]] = []
    pred_frames: list[pd.DataFrame] = []
    perm_frames: list[pd.DataFrame] = []

    for repeat_idx in range(options.n_repeats):
        seed = _stable_repeat_seed(experiment_id=experiment_id, repeat_idx=repeat_idx)
        splitter = ShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=seed)
        train_idx, test_idx = next(splitter.split(x_all, y))

        x_train_raw = x_all.iloc[train_idx].copy()
        x_test_raw = x_all.iloc[test_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        x_train_corr, x_test_corr, corr_dropped = correlation_prune_train_only(
            x_train=x_train_raw,
            x_test=x_test_raw,
            threshold=config.CORR_THRESHOLD,
        )
        x_train = x_train_corr.copy()
        x_test = x_test_corr.copy()

        search = _tune_model(
            x_train=x_train,
            y_train=y_train,
            n_jobs=n_jobs,
            options=options,
            random_state=seed,
            context=f"repeat={repeat_idx + 1}",
        )

        with loky_backend(n_jobs=n_jobs):
            perm = permutation_importance(
                estimator=search.best_estimator_,
                X=x_test,
                y=y_test,
                scoring="r2",
                n_repeats=options.n_perm_repeats,
                random_state=seed + 17,
                n_jobs=n_jobs,
            )
        perm_df = pd.DataFrame(
            {
                "feature": x_test.columns,
                "perm_importance_mean": perm.importances_mean,
                "perm_importance_sd": perm.importances_std,
                "repeat": int(repeat_idx + 1),
                "seed": int(seed),
            }
        )
        perm_frames.append(perm_df)

        y_pred = search.best_estimator_.predict(x_test)
        metrics = _base_metrics(y_test, y_pred)
        split_rows.append(
            {
                "repeat": int(repeat_idx + 1),
                "seed": int(seed),
                "train_size": int(len(train_idx)),
                "test_size": int(len(test_idx)),
                "n_features_raw": int(x_train_raw.shape[1]),
                "n_corr_dropped": int(len(corr_dropped)),
                "n_features_post_corr": int(x_train.shape[1]),
                "best_cv_r2": float(search.best_score_),
                "test_r2": metrics["test_r2"],
                "test_rmse": metrics["test_rmse"],
                "test_mae": metrics["test_mae"],
                "test_spearman": metrics["test_spearman"],
            }
        )

        pred_frames.append(
            pd.DataFrame(
                {
                    "repeat": int(repeat_idx + 1),
                    "seed": int(seed),
                    "canonical": (
                        df.loc[y_test.index, "canonical"].astype(str).values
                        if "canonical" in df.columns
                        else y_test.index.astype(str)
                    ),
                    "y_true": y_test.values,
                    "y_pred": y_pred,
                    "residual": y_test.values - y_pred,
                }
            )
        )

    split_df = pd.DataFrame(split_rows)
    predictions_df = pd.concat(pred_frames, ignore_index=True)
    perm_all_df = pd.concat(perm_frames, ignore_index=True)
    perm_agg = (
        perm_all_df.groupby("feature", as_index=False)
        .agg(
            perm_importance_mean=("perm_importance_mean", "mean"),
            perm_importance_sd=("perm_importance_mean", "std"),
            perm_importance_median=("perm_importance_mean", "median"),
            perm_importance_q25=("perm_importance_mean", lambda x: float(pd.Series(x).quantile(0.25))),
            perm_importance_q75=("perm_importance_mean", lambda x: float(pd.Series(x).quantile(0.75))),
        )
        .sort_values("perm_importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    perm_agg["perm_importance_iqr"] = (
        perm_agg["perm_importance_q75"] - perm_agg["perm_importance_q25"]
    )

    x_full_corr, _, corr_dropped_full = correlation_prune_train_only(
        x_train=x_all,
        x_test=x_all,
        threshold=config.CORR_THRESHOLD,
    )
    x_full = x_full_corr.copy()
    modeled_features = x_full.columns.tolist()

    final_seed = _stable_repeat_seed(experiment_id=experiment_id, repeat_idx=100000)
    search_full = _tune_model(
        x_train=x_full,
        y_train=y,
        n_jobs=n_jobs,
        options=options,
        random_state=final_seed,
        context="final-full-data-tuning",
    )

    final_model = Pipeline(
        [
            ("preprocess", build_preprocessor(x_full)),
            ("regressor", build_rf(random_state=final_seed, n_jobs=n_jobs)),
        ]
    )
    final_model.set_params(**search_full.best_params_)
    with loky_backend(n_jobs=n_jobs):
        final_model.fit(x_full, y)

    cv_df = _evaluate_kfold(
        x_full=x_full,
        y_full=y,
        best_params=search_full.best_params_,
        n_jobs=n_jobs,
        random_state=final_seed,
    )
    cv_summary = {
        "experiment_id": experiment_id,
        "target_col": target_col,
        "predictor_set": predictor_set,
        "cv_n_folds": int(cv_df["fold"].nunique()),
        **_summarize(cv_df["r2"], "cv_r2"),
        **_summarize(cv_df["rmse"], "cv_rmse"),
        **_summarize(cv_df["mae"], "cv_mae"),
        **_summarize(cv_df["spearman"], "cv_spearman"),
    }

    metrics_repeated = {
        "experiment_id": experiment_id,
        "target_col": target_col,
        "predictor_set": predictor_set,
        "n_rows_after_target_filter": int(prepared.n_rows_after_target_filter),
        "n_rows_dropped_missing_predictors": int(prepared.n_rows_dropped_missing_predictors),
        "n_rows": int(len(y)),
        "n_rows_complete_cases": int(prepared.n_rows_complete_cases),
        "n_repeats": int(options.n_repeats),
        "test_size": float(config.TEST_SIZE),
        "n_iter_randomized_search": int(options.n_iter),
        "n_perm_repeats": int(options.n_perm_repeats),
        "corr_threshold": float(config.CORR_THRESHOLD),
        "n_features_raw": int(x_all.shape[1]),
        "n_corr_dropped_full": int(len(corr_dropped_full)),
        "n_features_post_corr_full": int(x_full.shape[1]),
        "n_features_modeled_final": int(len(modeled_features)),
        **_summarize(split_df["test_r2"], "test_r2"),
        **_summarize(split_df["test_rmse"], "test_rmse"),
        **_summarize(split_df["test_mae"], "test_mae"),
        **_summarize(split_df["test_spearman"], "test_spearman"),
        **_summarize(split_df["best_cv_r2"], "split_tuning_cv_r2"),
        "final_model_cv_r2": float(search_full.best_score_),
        "final_best_params": {
            key: (int(value) if isinstance(value, np.integer) else value)
            for key, value in search_full.best_params_.items()
        },
        "its_missing_filled_to_zero_counts": prepared.its_missing_filled_to_zero_counts,
        "missing_predictor_counts": prepared.missing_predictor_counts,
        "predictor_missing_value_rule": "Set missing ITS microbiome predictors to 0.0 before modeling; drop rows only if non-ITS predictors remain missing.",
        "smoke_test": bool(options.smoke_test),
    }

    result = {
        "metrics_repeated": metrics_repeated,
        "repeated_split_scores": split_df,
        "predictions_repeated": predictions_df,
        "permutation_importance_repeated": perm_agg,
        "permutation_importance_repeated_long": perm_all_df,
        "cv_scores": cv_df,
        "cv_summary": cv_summary,
        "modeled_features": modeled_features,
        "model_bundle": {
            "model": final_model,
            "experiment_id": experiment_id,
            "target_col": target_col,
            "predictor_set": predictor_set,
            "predictors": predictors,
            "modeled_features": modeled_features,
            "selected_features": modeled_features,
            "corr_dropped": corr_dropped_full,
            "best_params": search_full.best_params_,
            "n_rows_after_target_filter": int(prepared.n_rows_after_target_filter),
            "n_rows_dropped_missing_predictors": int(prepared.n_rows_dropped_missing_predictors),
            "n_rows_complete_cases": int(prepared.n_rows_complete_cases),
            "its_missing_filled_to_zero_counts": prepared.its_missing_filled_to_zero_counts,
            "missing_predictor_counts": prepared.missing_predictor_counts,
            "predictor_missing_value_rule": metrics_repeated["predictor_missing_value_rule"],
            "soil_features": config.SOIL_FEATURES,
            "corr_threshold": config.CORR_THRESHOLD,
        },
    }

    if persist_artifacts:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "metrics_repeated_splits.json", metrics_repeated)
        split_df.to_csv(output_dir / "repeated_split_scores.csv", index=False)
        predictions_df.to_csv(output_dir / "test_predictions_repeated.csv", index=False)
        perm_agg.to_csv(output_dir / "permutation_importance_repeated.csv", index=False)
        perm_all_df.to_csv(output_dir / "permutation_importance_repeated_long.csv", index=False)
        cv_df.to_csv(output_dir / "cv_scores.csv", index=False)
        write_json(output_dir / "cv_summary.json", cv_summary)
        joblib.dump(result["model_bundle"], output_dir / "model_bundle.joblib")

    return result
