#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import load_dataset
from src.shap_utils import generate_spatial_decomposition
from src.utils import ensure_dir
from src.utils import setup_logger


def main() -> None:
    logger = setup_logger("run_shap")
    logger.warning(
        "scripts/run_shap.py is deprecated. Use scripts/run_shap_on_demand.py for user-triggered SHAP runs."
    )

    summary_path = config.TABLES_DIR / "best_models_by_response.csv"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing best-model summary table: {summary_path}. Run aggregate_results first."
        )

    df_best = pd.read_csv(summary_path)
    if df_best.empty:
        logger.warning("No best-model rows available for SHAP generation.")
        return

    df_raw = load_dataset()
    for _, row in df_best.iterrows():
        experiment_id = str(row["experiment_id"])
        response = str(row["target_col"])
        out_dir = ensure_dir(config.get_shareable_interaction_dir(response))
        out_path = out_dir / f"shap_spatial_decomposition_{experiment_id}.png"
        logger.info("Generating SHAP decomposition for %s", experiment_id)
        generate_spatial_decomposition(df_raw=df_raw, experiment_id=experiment_id, out_path=out_path)
        logger.info("Wrote SHAP figure: %s", out_path)


if __name__ == "__main__":
    main()
