#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import load_dataset
from src.data import prepare_experiment_data
from src.data import select_predictors


def main() -> int:
    df = load_dataset()

    errors: list[str] = []
    warnings: list[str] = []

    if config.GROUP_COL not in df.columns:
        errors.append(f"Missing required group column: {config.GROUP_COL}")

    missing_targets = [col for col in config.TARGET_COLUMNS if col not in df.columns]
    if missing_targets:
        errors.append(f"Missing target columns: {missing_targets}")

    for target in config.TARGET_COLUMNS:
        if target not in df.columns:
            continue
        non_null = int(df[target].notna().sum())
        if non_null == 0:
            errors.append(f"Target has zero non-null rows: {target}")
        elif non_null < 20:
            warnings.append(f"Target has low non-null rows ({non_null}): {target}")

    for predictor_set in config.DIVERSITY_FEATURE_SETS:
        try:
            _, predictors, _, _ = select_predictors(df=df, predictor_set=predictor_set)
        except Exception as exc:  # pragma: no cover
            errors.append(f"Predictor-set build failed for {predictor_set}: {exc}")
            continue

        missing_predictors = [col for col in predictors if col not in df.columns]
        if missing_predictors:
            errors.append(
                f"Predictor set '{predictor_set}' missing columns: {missing_predictors}"
            )

    for exp in config.EXPERIMENTS:
        try:
            prepared = prepare_experiment_data(
                df_raw=df,
                target_col=exp["response"],
                predictor_set=exp["predictor_set"],
            )
        except Exception as exc:  # pragma: no cover
            errors.append(f"Experiment prep failed for {exp['experiment_id']}: {exc}")
            continue

        if prepared.n_rows_complete_cases < 20:
            warnings.append(
                "Experiment has low rows after ITS zero-fill and remaining missing-predictor filtering "
                f"({prepared.n_rows_complete_cases}): {exp['experiment_id']}"
            )
        if prepared.groups.nunique() < 2:
            errors.append(
                "Experiment has fewer than 2 groups after ITS zero-fill and remaining missing-predictor filtering: "
                f"{exp['experiment_id']}"
            )

    if warnings:
        print("Preflight warnings:")
        for msg in warnings:
            print(f"- {msg}")

    if errors:
        print("Preflight FAILED:")
        for msg in errors:
            print(f"- {msg}")
        return 1

    print("Preflight OK: targets and predictors are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
