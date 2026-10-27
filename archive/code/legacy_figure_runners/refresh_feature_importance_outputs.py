#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import shutil
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.labels import display_model_label  # noqa: E402
from src.plotting import plot_top10_permutation  # noqa: E402


FIGURE_RESPONSES = set(config.SHAREABLE_FIGURE_RESPONSES)


def main() -> None:
    valid_ids = {
        exp_id
        for exp_id in config.EXPERIMENT_IDS
        if config.get_experiment_by_id(exp_id)["response"] in FIGURE_RESPONSES
    }

    models_root = config.MODELS_ROOT
    for p in config.TABLES_DIR.glob("top_features_repeated_*.csv"):
        p.unlink()
    for response_dir in config.SHAREABLE_RESPONSES_DIR.iterdir():
        if not response_dir.is_dir():
            continue
        for p in response_dir.glob("top10_features_repeated_*.png"):
            p.unlink()
        for p in response_dir.glob("top_features_*.png"):
            p.unlink()

    written = 0
    for exp_id in sorted(valid_ids):
        perm_path = models_root / exp_id / "permutation_importance_repeated.csv"
        if not perm_path.exists():
            continue
        perm_df = pd.read_csv(perm_path)
        if perm_df.empty:
            continue
        perm_df = perm_df[perm_df["feature"].map(config.is_shareable_figure_column)].copy()
        if perm_df.empty:
            continue

        top_path = config.TABLES_DIR / f"top_features_repeated_{exp_id}.csv"
        perm_df.head(30).to_csv(top_path, index=False)

        experiment = config.get_experiment_by_id(exp_id)
        response = experiment["response"]
        fig_path = config.get_shareable_response_dir(response) / f"top_features_{exp_id}.png"
        plot_top10_permutation(
            perm_df=perm_df,
            model_name=display_model_label(response, experiment["predictor_set"]),
            out_path=fig_path,
        )
        written += 1

    print(f"Wrote refreshed feature-importance outputs for {written} experiments")


if __name__ == "__main__":
    main()
