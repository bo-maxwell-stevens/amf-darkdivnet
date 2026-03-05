#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_NAME="${ENV_NAME:-amf-darkdivnet}"

echo "[1/3] Checking Python environment"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/scripts/check_env.py"

echo "[2/3] Building merged metadata"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/build_amf_metadata.py"

echo "[3/3] Validating merged metadata"
conda run -n "${ENV_NAME}" python "${REPO_ROOT}/validate_amf_outputs.py"

echo "Local reproducibility prep complete."
