#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AMF_analysis_ML"))

from src import config  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.data import select_predictors  # noqa: E402
from src.labels import display_feature  # noqa: E402
from src.labels import display_predictor_set  # noqa: E402
from src.labels import display_response  # noqa: E402


RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
PUBLICATION_RESPONSES = {"AMF_AMF": "AMF Hill-q1 diversity"}
PUBLICATION_PREDICTOR_SETS = {"alpha": "Alpha diversity", "alpha__dark": "Alpha + dark diversity"}
PUBLICATION_FEATURES = {"alpha": "Alpha diversity"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate Table S1 from saved C_100 summaries.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = load_dataset()
    summary = pd.read_csv(ROOT / "results" / "common_split_reports" / "summary_C100.csv")
    rows: list[dict[str, object]] = []
    for response in RESPONSES:
        for predictor_set in config.DIVERSITY_FEATURE_SETS:
            _, predictors, _, _ = select_predictors(data, predictor_set)
            values = summary.loc[summary["response"].eq(response) & summary["predictor_set"].eq(predictor_set)].iloc[0]
            rows.append({"Response": PUBLICATION_RESPONSES.get(response, display_response(response)), "Predictor set": PUBLICATION_PREDICTOR_SETS.get(predictor_set, display_predictor_set(predictor_set)), "Model predictors": "; ".join(PUBLICATION_FEATURES.get(predictor, display_feature(predictor)) for predictor in predictors), "Mean held-out R²": float(values["r2_mean"]), "Split-level SD": float(values["r2_sd"])})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "TableS1_model_summary.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
