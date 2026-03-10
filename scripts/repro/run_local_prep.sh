#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_NAME="${ENV_NAME:-amf-darkdivnet}"
RSCRIPT_BIN="${RSCRIPT_BIN:-Rscript}"

echo "[1/4] Checking Python environment"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/scripts/check_env.py"

echo "[2/4] Rebuilding iNEXT diversity inputs"
"${RSCRIPT_BIN}" "${REPO_ROOT}/scripts/prep/iNEXT_split_communities_amf_its.R"

echo "[3/4] Building merged metadata"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/build_amf_metadata.py"

echo "[4/4] Validating merged metadata"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/validate_amf_outputs.py"

echo "Local reproducibility prep complete."
