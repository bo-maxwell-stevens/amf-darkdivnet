#!/usr/bin/env python3
from __future__ import annotations

import importlib
import subprocess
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
REQUIRED_R_PACKAGES = [
    "readr",
    "dplyr",
    "purrr",
    "stringr",
    "iNEXT",
    "rlang",
    "tibble",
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

    try:
        rscript_version = subprocess.run(
            ["Rscript", "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
        rscript_text = (rscript_version.stdout or rscript_version.stderr).strip()
        print(rscript_text)
    except Exception as exc:  # pragma: no cover
        failed.append(f"Rscript: {exc}")
    else:
        r_expr = "pkgs <- c({}); missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly=TRUE)]; if (length(missing)) stop(paste(missing, collapse=','))".format(
            ", ".join(f'\"{pkg}\"' for pkg in REQUIRED_R_PACKAGES)
        )
        try:
            subprocess.run(["Rscript", "-e", r_expr], check=True, capture_output=True, text=True)
            print("R packages: OK")
        except Exception as exc:  # pragma: no cover
            failed.append(f"R packages: {exc}")

    if failed:
        print("\nMissing or broken Python dependencies:")
        for item in failed:
            print(f"- {item}")
        return 1

    print("\nPython environment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
