#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_NAME="${ENV_NAME:-amf-darkdivnet}"

echo "[1/5] Checking Python environment"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/scripts/check_env.py"

echo "[2/5] Checking R environment"
conda run -n "${ENV_NAME}" Rscript "${REPO_ROOT}/scripts/check_env.R"

echo "[3/5] Building merged metadata"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/build_amf_metadata.py"

echo "[4/5] Validating merged metadata"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/validate_amf_outputs.py"

echo "[5/5] Regenerating iNEXT outputs and comparison report"
conda run -n "${ENV_NAME}" Rscript "${REPO_ROOT}/scripts/prep/iNEXT_split_communities_amf_its.R"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/scripts/prep/compare_inext_with_existing.py"

echo "Local reproducibility prep complete."
