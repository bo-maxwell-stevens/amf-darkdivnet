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
from sklearn.model_selection import GroupKFold
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src import config
from src.data import apply_clr
from src.data import prepare_experiment_data
from src.data import group_weights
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


def _safe_groupkfold(groups: pd.Series, context: str) -> GroupKFold:
    n_groups = int(groups.nunique())
    n_rows = int(len(groups))
    n_splits = min(config.N_FOLDS, n_groups, n_rows)
    if n_splits < 2:
        raise ValueError(
            f"Cannot run GroupKFold for {context}: need at least 2 groups, found {n_groups}."
        )
    if n_splits != config.N_FOLDS:
        warnings.warn(
            (
                f"Reduced GroupKFold n_splits from {config.N_FOLDS} to {n_splits} "
                f"for {context} (n_groups={n_groups}, n_rows={n_rows})."
            ),
            RuntimeWarning,
        )
    return GroupKFold(n_splits=n_splits)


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
    groups_train: pd.Series,
    sample_weight: pd.Series,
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
        cv=_safe_groupkfold(groups_train, context=context),
        random_state=random_state,
        n_jobs=n_jobs,
        refit=True,
    )
    with loky_backend(n_jobs=n_jobs):
        search.fit(
            x_train,
            y_train,
            groups=groups_train,
            regressor__sample_weight=sample_weight.to_numpy(),
        )
    return search


def _select_features(perm_agg: pd.DataFrame, n_available: int) -> list[str]:
    if n_available <= config.MIN_SELECTED_FEATURES:
        n_selected = n_available
    else:
        n_positive = int((perm_agg["perm_importance_mean"] > 0).sum())
        n_selected = max(config.MIN_SELECTED_FEATURES, n_positive)
        n_selected = min(config.MAX_SELECTED_FEATURES, n_selected, n_available)
    return perm_agg.head(n_selected)["feature"].tolist()


def _evaluate_groupkfold(
    x_full: pd.DataFrame,
    y_full: pd.Series,
    groups_full: pd.Series,
    best_params: dict[str, object],
    n_jobs: int,
    random_state: int,
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    group_cv = _safe_groupkfold(groups_full, context="full-data-groupkfold")
    for fold_id, (train_idx, valid_idx) in enumerate(
        group_cv.split(x_full, y_full, groups=groups_full),
        start=1,
    ):
        x_train = x_full.iloc[train_idx].copy()
        x_valid = x_full.iloc[valid_idx].copy()
        y_train = y_full.iloc[train_idx].copy()
        y_valid = y_full.iloc[valid_idx].copy()
        g_train = groups_full.iloc[train_idx].copy()
        weights_train = group_weights(g_train)

        fold_model = Pipeline(
            [
                ("preprocess", build_preprocessor(x_train)),
                ("regressor", build_rf(random_state=random_state + fold_id, n_jobs=n_jobs)),
            ]
        )
        fold_model.set_params(**best_params)
        with loky_backend(n_jobs=n_jobs):
            fold_model.fit(
                x_train,
                y_train,
                regressor__sample_weight=weights_train.to_numpy(),
            )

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
    groups = prepared.groups
    x_all = prepared.x
    predictors = prepared.predictors
    micro_cols = prepared.micro_cols

    split_rows: list[dict[str, object]] = []
    pred_frames: list[pd.DataFrame] = []
    perm_frames: list[pd.DataFrame] = []

    for repeat_idx in range(options.n_repeats):
        seed = _stable_repeat_seed(experiment_id=experiment_id, repeat_idx=repeat_idx)
        splitter = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=seed)
        train_idx, test_idx = next(splitter.split(x_all, y, groups=groups))

        x_train_raw = x_all.iloc[train_idx].copy()
        x_test_raw = x_all.iloc[test_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()
        groups_train = groups.iloc[train_idx].copy()
        groups_test = groups.iloc[test_idx].copy()

        x_train_corr, x_test_corr, corr_dropped = correlation_prune_train_only(
            x_train=x_train_raw,
            x_test=x_test_raw,
            threshold=config.CORR_THRESHOLD,
        )
        micro_after_corr = [col for col in micro_cols if col in x_train_corr.columns]
        x_train = apply_clr(x_train_corr, micro_after_corr, config.CLR_PSEUDOCOUNT)
        x_test = apply_clr(x_test_corr, micro_after_corr, config.CLR_PSEUDOCOUNT)

        weights_train = group_weights(groups_train)
        search = _tune_model(
            x_train=x_train,
            y_train=y_train,
            groups_train=groups_train,
            sample_weight=weights_train,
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

        selected_features = _select_features(
            perm_agg=perm_df.sort_values("perm_importance_mean", ascending=False).reset_index(drop=True),
            n_available=x_train.shape[1],
        )

        x_train_sel = x_train[selected_features].copy()
        x_test_sel = x_test[selected_features].copy()
        repeat_model = Pipeline(
            [
                ("preprocess", build_preprocessor(x_train_sel)),
                ("regressor", build_rf(random_state=seed, n_jobs=n_jobs)),
            ]
        )
        repeat_model.set_params(**search.best_params_)
        with loky_backend(n_jobs=n_jobs):
            repeat_model.fit(
                x_train_sel,
                y_train,
                regressor__sample_weight=weights_train.to_numpy(),
            )

        y_pred = repeat_model.predict(x_test_sel)
        metrics = _base_metrics(y_test, y_pred)
        split_rows.append(
            {
                "repeat": int(repeat_idx + 1),
                "seed": int(seed),
                "train_size": int(len(train_idx)),
                "test_size": int(len(test_idx)),
                "n_groups_train": int(groups_train.nunique()),
                "n_groups_test": int(groups_test.nunique()),
                "n_features_raw": int(x_train_raw.shape[1]),
                "n_corr_dropped": int(len(corr_dropped)),
                "n_features_post_corr": int(x_train.shape[1]),
                "n_features_selected": int(len(selected_features)),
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
                    "group": groups_test.values,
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

    selected_features_final = _select_features(perm_agg=perm_agg, n_available=x_all.shape[1])

    x_full_corr, _, corr_dropped_full = correlation_prune_train_only(
        x_train=x_all,
        x_test=x_all,
        threshold=config.CORR_THRESHOLD,
    )
    micro_after_corr_full = [col for col in micro_cols if col in x_full_corr.columns]
    x_full = apply_clr(x_full_corr, micro_after_corr_full, config.CLR_PSEUDOCOUNT)
    selected_features_final = [col for col in selected_features_final if col in x_full.columns]
    if not selected_features_final:
        selected_features_final = x_full.columns.tolist()[: min(config.MIN_SELECTED_FEATURES, x_full.shape[1])]
    x_full_sel = x_full[selected_features_final].copy()
    weights_full = group_weights(groups)

    final_seed = _stable_repeat_seed(experiment_id=experiment_id, repeat_idx=100000)
    search_full = _tune_model(
        x_train=x_full_sel,
        y_train=y,
        groups_train=groups,
        sample_weight=weights_full,
        n_jobs=n_jobs,
        options=options,
        random_state=final_seed,
        context="final-full-data-tuning",
    )

    final_model = Pipeline(
        [
            ("preprocess", build_preprocessor(x_full_sel)),
            ("regressor", build_rf(random_state=final_seed, n_jobs=n_jobs)),
        ]
    )
    final_model.set_params(**search_full.best_params_)
    with loky_backend(n_jobs=n_jobs):
        final_model.fit(
            x_full_sel,
            y,
            regressor__sample_weight=weights_full.to_numpy(),
        )

    cv_df = _evaluate_groupkfold(
        x_full=x_full_sel,
        y_full=y,
        groups_full=groups,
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
        "n_rows_after_target_group_filter": int(prepared.n_rows_after_target_group_filter),
        "n_rows_dropped_missing_predictors": int(prepared.n_rows_dropped_missing_predictors),
        "n_rows": int(len(y)),
        "n_rows_complete_cases": int(prepared.n_rows_complete_cases),
        "n_groups": int(groups.nunique()),
        "n_repeats": int(options.n_repeats),
        "test_size": float(config.TEST_SIZE),
        "n_iter_randomized_search": int(options.n_iter),
        "n_perm_repeats": int(options.n_perm_repeats),
        "corr_threshold": float(config.CORR_THRESHOLD),
        "clr_pseudocount": float(config.CLR_PSEUDOCOUNT),
        "n_features_raw": int(x_all.shape[1]),
        "n_corr_dropped_full": int(len(corr_dropped_full)),
        "n_features_post_corr_full": int(x_full.shape[1]),
        "n_features_selected_final": int(len(selected_features_final)),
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
        "predictor_missing_value_rule": "Set missing ITS microbiome predictors to 0.0 before CLR preprocessing; drop rows only if non-ITS predictors remain missing.",
        "smoke_test": bool(options.smoke_test),
    }

    result = {
        "metrics_repeated": metrics_repeated,
        "repeated_split_scores": split_df,
        "predictions_repeated": predictions_df,
        "permutation_importance_repeated": perm_agg,
        "permutation_importance_repeated_long": perm_all_df,
        "cv_scores_groupkfold": cv_df,
        "cv_summary_groupkfold": cv_summary,
        "selected_features": selected_features_final,
        "model_bundle": {
            "model": final_model,
            "experiment_id": experiment_id,
            "target_col": target_col,
            "predictor_set": predictor_set,
            "predictors": predictors,
            "selected_features": selected_features_final,
            "corr_dropped": corr_dropped_full,
            "micro_cols_after_corr": micro_after_corr_full,
            "best_params": search_full.best_params_,
            "n_rows_after_target_group_filter": int(prepared.n_rows_after_target_group_filter),
            "n_rows_dropped_missing_predictors": int(prepared.n_rows_dropped_missing_predictors),
            "n_rows_complete_cases": int(prepared.n_rows_complete_cases),
            "its_missing_filled_to_zero_counts": prepared.its_missing_filled_to_zero_counts,
            "missing_predictor_counts": prepared.missing_predictor_counts,
            "predictor_missing_value_rule": metrics_repeated["predictor_missing_value_rule"],
            "group_col": config.GROUP_COL,
            "soil_features": config.SOIL_FEATURES,
            "corr_threshold": config.CORR_THRESHOLD,
            "clr_pseudocount": config.CLR_PSEUDOCOUNT,
        },
    }

    if persist_artifacts:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "metrics_repeated_splits.json", metrics_repeated)
        split_df.to_csv(output_dir / "repeated_split_scores.csv", index=False)
        predictions_df.to_csv(output_dir / "test_predictions_repeated.csv", index=False)
        perm_agg.to_csv(output_dir / "permutation_importance_repeated.csv", index=False)
        perm_all_df.to_csv(output_dir / "permutation_importance_repeated_long.csv", index=False)
        cv_df.to_csv(output_dir / "cv_scores_groupkfold.csv", index=False)
        write_json(output_dir / "cv_summary_groupkfold.json", cv_summary)
        joblib.dump(result["model_bundle"], output_dir / "model_bundle.joblib")

    return result
