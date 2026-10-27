#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import load_dataset
from src.shap_utils import generate_spatial_decomposition
from src.utils import ensure_dir
from src.utils import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SHAP decomposition for one experiment on demand.")
    parser.add_argument("--experiment_id", default=None)
    parser.add_argument("--response", default=None)
    parser.add_argument("--predictor_set", default=None)
    parser.add_argument("--n_samples_background", type=int, default=None)
    parser.add_argument(
        "--output_dir",
        default=None,
    )
    parser.add_argument(
        "--csv_dir",
        default=str(config.SHAP_DATA_DIR),
    )
    args = parser.parse_args()

    has_id = args.experiment_id is not None
    has_pair = args.response is not None or args.predictor_set is not None
    if has_id and has_pair:
        parser.error("Use either --experiment_id OR (--response and --predictor_set), not both.")
    if not has_id and not (args.response and args.predictor_set):
        parser.error("Provide --experiment_id OR both --response and --predictor_set.")
    return args


def resolve_experiment_id(args: argparse.Namespace) -> str:
    if args.experiment_id:
        if args.experiment_id not in config.EXPERIMENT_IDS:
            raise ValueError(f"Unknown experiment_id: {args.experiment_id}")
        return args.experiment_id
    experiment_id = f"{args.response}__{args.predictor_set}"
    if experiment_id not in config.EXPERIMENT_IDS:
        raise ValueError(f"Unknown response/predictor_set combination: {experiment_id}")
    return experiment_id


def main() -> None:
    args = parse_args()
    logger = setup_logger("run_shap_on_demand")
    experiment_id = resolve_experiment_id(args)

    model_bundle_path = config.MODELS_ROOT / experiment_id / "model_bundle.joblib"
    if not model_bundle_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found for experiment_id={experiment_id}: {model_bundle_path}"
        )

    response = config.get_experiment_by_id(experiment_id)["response"]
    if args.output_dir is None:
        output_dir = ensure_dir(config.get_shareable_interaction_dir(response))
    else:
        output_dir = ensure_dir(Path(args.output_dir))
    csv_dir = ensure_dir(Path(args.csv_dir))
    fig_path = output_dir / f"shap_spatial_decomposition_{experiment_id}.png"
    csv_path = csv_dir / f"shap_importance_{experiment_id}.csv"

    df_raw = load_dataset()
    shap_imp = generate_spatial_decomposition(
        df_raw=df_raw,
        experiment_id=experiment_id,
        out_path=fig_path,
        n_samples_background=args.n_samples_background,
    )
    shap_imp.to_csv(csv_path, index=False)

    logger.info("Wrote SHAP figure: %s", fig_path)
    logger.info("Wrote SHAP importance table: %s", csv_path)


if __name__ == "__main__":
    main()
