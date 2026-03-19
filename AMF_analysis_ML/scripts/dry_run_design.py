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
        for set_name in config.DIVERSITY_FEATURE_SETS:
            prepared = prepare_experiment_data(df_raw=df, target_col=response, predictor_set=set_name)
            rows.append(
                {
                    "response": response,
                    "predictor_set": set_name,
                    "n_samples_after_target_group_filter": prepared.n_rows_after_target_group_filter,
                    "its_missing_filled_to_zero_counts": prepared.its_missing_filled_to_zero_counts,
                    "n_samples_dropped_missing_predictors": prepared.n_rows_dropped_missing_predictors,
                    "n_samples_used": prepared.n_rows_complete_cases,
                    "n_predictors": len(prepared.predictors),
                    "remaining_missing_predictor_counts": prepared.missing_predictor_counts,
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
