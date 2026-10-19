#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_dataset
from src.loso import validate_loso_design
from src.loso import write_loso_design


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or validate the independent LOSO fold design.")
    parser.add_argument("--design-root", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    df_raw = load_dataset()
    if args.validate_only:
        report = validate_loso_design(df_raw, args.design_root)
    else:
        write_loso_design(df_raw, args.design_root)
        report = validate_loso_design(df_raw, args.design_root)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
