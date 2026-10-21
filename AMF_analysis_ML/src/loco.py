from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline

from src import config
from src.data import prepare_experiment_data
from src.features import correlation_prune_train_only
from src.heldout_shap import explain_tree_pipeline_inputs
from src.loso import _eligible_ids
from src.model import _param_dist
from src.model import build_preprocessor
from src.model import build_rf
from src.model import TrainingOptions


DESIGN = "LOCO_v1"
ASSIGNMENTS_PATH = config.BASE_DIR / "configs" / "continent_assignments.csv"


def continent_assignments(df_raw: pd.DataFrame) -> pd.Series:
    assignments = pd.read_csv(ASSIGNMENTS_PATH, dtype=str).set_index("sample_id")["continent"]
    sample_ids = df_raw["SampleID_x"].astype(str)
    continents = sample_ids.map(assignments)
    if continents.isna().any():
        raise ValueError(f"Missing curated continent assignment for: {sample_ids[continents.isna()].tolist()}")
    return continents.astype(str)


def write_loco_design(df_raw: pd.DataFrame, root: Path) -> None:
    if root.exists():
        raise FileExistsError(f"LOCO root already exists: {root}")
    root.mkdir(parents=True)
    continents = continent_assignments(df_raw)
    c100 = json.loads((config.REPO_ROOT / "results" / "common_splits" / "manifest.json").read_text())
    responses: dict[str, object] = {}
    tasks: list[dict[str, object]] = []
    task_index = 0
    for response in config.TARGET_COLUMNS:
        ids = _eligible_ids(df_raw, response)
        eligible = df_raw.loc[df_raw["SampleID_x"].astype(str).isin(ids), ["SampleID_x", "lat", "lon"]].copy()
        eligible["sample_id"] = eligible["SampleID_x"].astype(str)
        eligible["continent"] = eligible.index.map(continents)
        counts = eligible["continent"].value_counts().sort_index()
        if len(counts) < 3:
            raise ValueError(f"LOCO requires at least 3 continents for {response}")
        digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        if digest != c100["responses"][response]["eligible_sample_ids_sha256"]:
            raise ValueError(f"LOCO cohort differs from C100 for {response}")
        fold_dir = root / "folds" / response
        fold_dir.mkdir(parents=True)
        for fold_id, continent in enumerate(counts.index, start=1):
            frame = eligible[["sample_id", "continent"]].copy()
            frame.insert(0, "design", DESIGN)
            frame.insert(1, "response", response)
            frame.insert(2, "fold_id", fold_id)
            frame.insert(3, "held_out_continent", continent)
            frame.insert(4, "subset", np.where(frame["continent"].eq(continent), "test", "train"))
            frame.to_csv(fold_dir / f"fold_{fold_id:03d}.csv", index=False)
            for experiment in [item for item in config.EXPERIMENTS if item["response"] == response]:
                tasks.append({"task_index": task_index, **experiment, "fold_id": fold_id, "held_out_continent": continent})
                task_index += 1
        eligible[["sample_id", "continent", "lat", "lon"]].to_csv(root / f"eligible_sites_{response}.csv", index=False)
        responses[response] = {"n_eligible_observations": len(ids), "continents": counts.to_dict(), "n_outer_folds": len(counts), "n_inner_folds_per_outer": len(counts) - 1, "eligible_sample_ids_sha256": digest}
    manifest = {"design": DESIGN, "assignment_file": str(ASSIGNMENTS_PATH), "assignment_sha256": hashlib.sha256(ASSIGNMENTS_PATH.read_bytes()).hexdigest(), "continent_convention": "Geographic coordinate assignment; Canary Islands=Africa, Greenland=North America, Anatolian Turkey=Asia, Caucasus D068N2=Asia.", "responses": responses, "predictor_sets": list(config.DIVERSITY_FEATURE_SETS), "inner_cv": "leave-one-training-continent-out; equal-continent mean MSE", "s0_its_specification": "C100 primary iNEXT q1 predictors with model-side zero fill"}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    pd.DataFrame(tasks).to_csv(root / "task_manifest.csv", index=False)


def read_fold(root: Path, response: str, fold_id: int) -> pd.DataFrame:
    frame = pd.read_csv(root / "folds" / response / f"fold_{fold_id:03d}.csv", dtype=str)
    if set(frame["subset"]) != {"train", "test"} or frame["sample_id"].duplicated().any():
        raise ValueError(f"Invalid LOCO fold {response}/{fold_id}")
    held_out = frame.loc[frame["subset"].eq("test"), "held_out_continent"].unique()
    if len(held_out) != 1 or not frame.loc[frame["subset"].eq("test"), "continent"].eq(held_out[0]).all() or frame.loc[frame["subset"].eq("train"), "continent"].eq(held_out[0]).any():
        raise ValueError(f"Continent leakage in LOCO fold {response}/{fold_id}")
    return frame


def run_loco_fold(x: pd.DataFrame, y: pd.Series, groups: pd.Series, test_ids: list[str], options: TrainingOptions, random_state: int) -> dict[str, object]:
    x_train, x_test = x.drop(index=test_ids), x.loc[test_ids]
    y_train, y_test = y.drop(index=test_ids), y.loc[test_ids]
    groups_train = groups.drop(index=test_ids)
    inner_groups = sorted(groups_train.unique())
    if len(inner_groups) < 2:
        raise ValueError("Too few training continents for nested LOCO tuning")
    candidates = list(ParameterSampler(_param_dist(), n_iter=options.n_iter, random_state=random_state))
    scores: list[dict[str, object]] = []
    for candidate_id, params in enumerate(candidates):
        mse_by_continent: list[float] = []
        for continent in inner_groups:
            valid_ids = groups_train.index[groups_train.eq(continent)].tolist()
            inner_train_ids = groups_train.index[~groups_train.eq(continent)].tolist()
            inner_x_train, inner_x_valid, _ = correlation_prune_train_only(x_train.loc[inner_train_ids], x_train.loc[valid_ids], config.CORR_THRESHOLD)
            model = Pipeline([("preprocess", build_preprocessor(inner_x_train)), ("regressor", build_rf(random_state + candidate_id, 1))])
            model.set_params(**params)
            model.fit(inner_x_train, y_train.loc[inner_train_ids])
            mse_by_continent.append(float(np.mean((y_train.loc[valid_ids].to_numpy() - model.predict(inner_x_valid)) ** 2)))
        scores.append({"candidate_id": candidate_id, "params": params, "mean_continent_mse": float(np.mean(mse_by_continent)), "pooled_inner_mse": float(np.mean(mse_by_continent))})
    best = min(scores, key=lambda item: float(item["mean_continent_mse"]))
    outer_x_train, outer_x_test, dropped = correlation_prune_train_only(x_train, x_test, config.CORR_THRESHOLD)
    final = Pipeline([("preprocess", build_preprocessor(outer_x_train)), ("regressor", build_rf(random_state, 1))])
    final.set_params(**best["params"])
    final.fit(outer_x_train, y_train)
    prediction = final.predict(outer_x_test)
    shap = explain_tree_pipeline_inputs(final, outer_x_test)
    if shap.reconstruction_max_abs_error > 1e-8:
        raise ValueError("LOCO SHAP additivity failure")
    return {"prediction": prediction, "features": shap.feature_values, "shap": shap.shap_values, "feature_map": shap.feature_map, "metrics": {"train_size": len(y_train), "test_size": len(y_test), "training_mean_prediction": float(y_train.mean()), "best_params": best["params"], "inner_scores": scores, "n_inner_continents": len(inner_groups), "corr_dropped": dropped, "shap_expected_value": shap.expected_value, "shap_reconstruction_max_abs_error": shap.reconstruction_max_abs_error}}
