#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SBATCH_CMD="${SBATCH_CMD:-sbatch}"
LOSO_ROOT="${LOSO_ROOT:-${PROJECT_ROOT}/../results/loso_shap}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-2}"

if ! command -v "${SBATCH_CMD}" >/dev/null 2>&1; then
  echo "ERROR: sbatch is not available." >&2
  exit 1
fi
if [[ -e "${LOSO_ROOT}" ]]; then
  "${PYTHON_BIN}" scripts/generate_loso_design.py --design-root "${LOSO_ROOT}" --validate-only
else
  "${PYTHON_BIN}" scripts/generate_loso_design.py --design-root "${LOSO_ROOT}"
fi
TASK_COUNT="$(${PYTHON_BIN} -c "import pandas as pd; print(len(pd.read_csv('${LOSO_ROOT}/task_manifest.csv')))")"
job_output="$("${SBATCH_CMD}" --array="0-$((TASK_COUNT - 1))%${ARRAY_CONCURRENCY}" --export="ALL,LOSO_ROOT=${LOSO_ROOT},PYTHON_BIN=${PYTHON_BIN}" slurm/run_loso_array.slurm)"
job_id="${job_output##* }"
"${SBATCH_CMD}" --dependency="afterok:${job_id}" --export="ALL,LOSO_ROOT=${LOSO_ROOT},PYTHON_BIN=${PYTHON_BIN}" slurm/aggregate_loso.slurm
printf 'Submitted LOSO array job %s with %s tasks.\n' "${job_id}" "${TASK_COUNT}"
