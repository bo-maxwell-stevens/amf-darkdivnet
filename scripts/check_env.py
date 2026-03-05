#!/usr/bin/env python3
from __future__ import annotations

import importlib
import sys


REQUIRED_MODULES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "joblib",
    "matplotlib",
    "openpyxl",
    "shap",
]


def main() -> int:
    print(f"python: {sys.version.split()[0]}")
    failed: list[str] = []
    for module_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover
            failed.append(f"{module_name}: {exc}")
            continue

        version = getattr(module, "__version__", "unknown")
        print(f"{module_name}: {version}")

    if failed:
        print("\nMissing or broken Python dependencies:")
        for item in failed:
            print(f"- {item}")
        return 1

    print("\nPython environment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
