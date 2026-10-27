#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common_splits import COMMON_SPLITS_ROOT
from src.common_splits import validate_common_splits
from src.common_splits import write_common_splits
from src.data import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic common response-specific splits.")
    parser.add_argument("--n-splits", type=int, default=100)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_dataset()
    if not args.validate_only:
        write_common_splits(df, COMMON_SPLITS_ROOT, n_splits=args.n_splits)
    counts = validate_common_splits(df, COMMON_SPLITS_ROOT)
    print(f"Validated common splits at {COMMON_SPLITS_ROOT}: {counts}")


if __name__ == "__main__":
    main()
