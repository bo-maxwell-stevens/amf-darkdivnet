#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import build_target_and_groups
from src.data import load_dataset
from src.data import resolve_column_sets
from src.data import select_predictors


def main() -> None:
    df = load_dataset()
    selection = resolve_column_sets(df)

    print("COLUMN_SELECTION")
    print(f"baseline_predictor_count={len(selection.baseline_cols)}")
    print(f"baseline_predictors={selection.baseline_cols}")
    print(f"microbiome_functional_columns={selection.microbiome_cols}")
    print(f"ambiguity_notes={selection.ambiguous_notes if selection.ambiguous_notes else 'None'}")
    print("DIVERSITY_SETS")
    for set_name, cols in selection.diversity_cols.items():
        print(f"{set_name}={cols}")

    print("\nJOBS")
    for exp in config.EXPERIMENTS:
        print(f"{exp['experiment_id']}")

    rows = []
    for response in config.TARGET_COLUMNS:
        y, _, idx = build_target_and_groups(df, target_col=response)
        df_valid = df.loc[idx].copy()
        for set_name in config.DIVERSITY_FEATURE_SETS:
            _, predictors, _, _ = select_predictors(df_valid, predictor_set=set_name)
            rows.append(
                {
                    "response": response,
                    "predictor_set": set_name,
                    "n_samples_after_target_dropna": len(y),
                    "n_predictors": len(predictors),
                }
            )

    report_df = pd.DataFrame(rows)
    report_path = config.TABLES_DIR / "dry_run_response_predictor_counts.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(report_path, index=False)

    print("\nDRY_RUN_COUNTS")
    print(report_df.to_string(index=False))
    print(f"\nWROTE={report_path}")


if __name__ == "__main__":
    main()
