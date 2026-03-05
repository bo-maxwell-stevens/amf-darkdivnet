from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config


@dataclass
class ColumnSelectionResult:
    baseline_cols: list[str]
    microbiome_cols: dict[str, str]
    diversity_cols: dict[str, list[str]]
    ambiguous_notes: list[str]


def load_dataset() -> pd.DataFrame:
    if not config.DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {config.DATA_PATH}")
    return pd.read_csv(config.DATA_PATH)


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _resolve_exact_or_contains(
    columns: list[str],
    preferred_exact: list[str],
    contains_tokens: list[str],
    exclude_tokens: list[str] | None = None,
) -> tuple[str, list[str]]:
    exclude_tokens = [] if exclude_tokens is None else exclude_tokens
    normalized = {_normalize(col): col for col in columns}
    notes: list[str] = []

    for cand in preferred_exact:
        key = _normalize(cand)
        if key in normalized:
            return normalized[key], notes

    matches = []
    for col in columns:
        norm = _normalize(col)
        if all(token in norm for token in contains_tokens) and all(
            token not in norm for token in exclude_tokens
        ):
            matches.append(col)

    if not matches:
        raise ValueError(
            "Could not resolve column with contains_tokens="
            f"{contains_tokens} and exclude_tokens={exclude_tokens}"
        )

    chosen = sorted(matches, key=lambda item: (len(item), item))[0]
    if len(matches) > 1:
        notes.append(f"Ambiguous matches for {contains_tokens}: {matches}; chose {chosen}")
    return chosen, notes


def resolve_column_sets(df: pd.DataFrame) -> ColumnSelectionResult:
    columns = [str(col) for col in df.columns]
    notes: list[str] = []

    missing_soil = [col for col in config.SOIL_FEATURES if col not in columns]
    if missing_soil:
        raise ValueError(f"Missing required soil/environment columns: {missing_soil}")

    sap_col, sap_notes = _resolve_exact_or_contains(
        columns=columns,
        preferred_exact=["ITS_soil_saprotroph"],
        contains_tokens=["saprotroph"],
        exclude_tokens=["wood", "litter", "dung", "pollen", "nectar"],
    )
    notes.extend(sap_notes)

    pathogen_col, pathogen_notes = _resolve_exact_or_contains(
        columns=columns,
        preferred_exact=["ITS_plant_pathogen"],
        contains_tokens=["pathogen"],
    )
    notes.extend(pathogen_notes)

    ecto_col, ecto_notes = _resolve_exact_or_contains(
        columns=columns,
        preferred_exact=["ITS_ectomycorrhizal"],
        contains_tokens=["ectomycorrh"],
    )
    notes.extend(ecto_notes)

    microbiome = {
        "soil_saprotroph": sap_col,
        "plant_pathogen": pathogen_col,
        "ectomycorrhizal": ecto_col,
    }

    diversity_cols: dict[str, list[str]] = {}
    normalized_lookup = {_normalize(col): col for col in columns}
    for set_name, requested_cols in config.DIVERSITY_FEATURE_SETS.items():
        resolved: list[str] = []
        for req in requested_cols:
            key = _normalize(req)
            if key in normalized_lookup:
                resolved.append(normalized_lookup[key])
                continue

            if key == "compl":
                fallback = [col for col in columns if _normalize(col) in {"completeness", "compl"}]
                if fallback:
                    chosen = sorted(fallback, key=lambda item: (len(item), item))[0]
                    resolved.append(chosen)
                    if len(fallback) > 1:
                        notes.append(
                            f"Ambiguous completeness columns {fallback}; chose {chosen} for set {set_name}"
                        )
                    continue
            raise ValueError(f"Could not resolve diversity column '{req}' for set {set_name}")
        diversity_cols[set_name] = resolved

    baseline = [*config.SOIL_FEATURES, *microbiome.values()]
    baseline = [col for col in baseline if col in columns]

    return ColumnSelectionResult(
        baseline_cols=baseline,
        microbiome_cols=microbiome,
        diversity_cols=diversity_cols,
        ambiguous_notes=notes,
    )


def select_predictors(df: pd.DataFrame, predictor_set: str) -> tuple[pd.DataFrame, list[str], list[str], ColumnSelectionResult]:
    selection = resolve_column_sets(df)
    if predictor_set not in selection.diversity_cols:
        raise ValueError(f"Unknown predictor_set: {predictor_set}")

    predictors = [*selection.baseline_cols, *selection.diversity_cols[predictor_set]]
    predictors = [col for col in predictors if col in df.columns]
    predictors = list(dict.fromkeys(predictors))

    x = df[predictors].copy()
    micro_cols = list(selection.microbiome_cols.values())
    micro_cols = [col for col in micro_cols if col in x.columns]
    return x, predictors, micro_cols, selection


def build_target_and_groups(df: pd.DataFrame, target_col: str) -> tuple[pd.Series, pd.Series, pd.Index]:
    if target_col not in df.columns:
        raise ValueError(f"Target column not found: {target_col}")
    if config.GROUP_COL not in df.columns:
        raise ValueError(f"Group column not found: {config.GROUP_COL}")

    y_raw = pd.to_numeric(df[target_col], errors="coerce")
    valid_target = y_raw.notna()
    valid_group = df[config.GROUP_COL].notna()
    valid = valid_target & valid_group
    if valid.sum() == 0:
        raise ValueError(f"No rows with non-null target and group for target {target_col}")

    y = y_raw.loc[valid].astype(float)
    groups = df.loc[valid, config.GROUP_COL].astype(str)
    return y, groups, df.index[valid]


def apply_clr(df_x: pd.DataFrame, micro_cols: list[str], pseudocount: float) -> pd.DataFrame:
    if not micro_cols:
        return df_x.copy()

    output = df_x.copy()
    micro_df = output[micro_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    micro_vals = np.clip(micro_df.to_numpy(dtype=float), a_min=0.0, a_max=None)
    log_vals = np.log(micro_vals + pseudocount)
    clr_vals = log_vals - log_vals.mean(axis=1, keepdims=True)
    output.loc[:, micro_cols] = clr_vals
    return output


def group_weights(groups: pd.Series) -> pd.Series:
    counts = groups.value_counts()
    weights = groups.map(lambda g: 1.0 / counts[g]).astype(float)
    return weights / weights.mean()
