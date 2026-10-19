#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
SBATCH_CMD="${SBATCH_CMD:-sbatch}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-2}"
EXPERIMENT_IDS=(
  "AMF_AMF__alpha__dark"
  "nlfa_16_1w5__alpha__dark"
  "plfa_s16_1w5__alpha__dark"
)

if ! command -v "${SBATCH_CMD}" >/dev/null 2>&1; then
  echo "ERROR: sbatch is not available." >&2
  exit 1
fi
if ! [[ "${ARRAY_CONCURRENCY}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: ARRAY_CONCURRENCY must be a positive integer, got '${ARRAY_CONCURRENCY}'." >&2
  exit 1
fi
"${PYTHON_BIN}" scripts/generate_common_splits.py --validate-only

for experiment_id in "${EXPERIMENT_IDS[@]}"; do
  "${SBATCH_CMD}" \
    --array="0-99%${ARRAY_CONCURRENCY}" \
    --export="ALL,AMF_EXPERIMENT_ID=${experiment_id},PYTHON_BIN=${PYTHON_BIN}" \
    slurm/run_common_split_shap_array.slurm
done
