#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SBATCH_CMD="${SBATCH_CMD:-sbatch}"
LOSO_ROOT="${LOSO_ROOT:-${PROJECT_ROOT}/../results/loso_shap}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-2}"
MAX_ARRAY_SIZE=100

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
JOB_IDS=()
for ((offset=0; offset<TASK_COUNT; offset+=MAX_ARRAY_SIZE)); do
  array_size=$((TASK_COUNT - offset))
  if ((array_size > MAX_ARRAY_SIZE)); then
    array_size=${MAX_ARRAY_SIZE}
  fi
  job_output="$("${SBATCH_CMD}" --array="0-$((array_size - 1))%${ARRAY_CONCURRENCY}" --export="ALL,LOSO_ROOT=${LOSO_ROOT},LOSO_TASK_OFFSET=${offset},PYTHON_BIN=${PYTHON_BIN}" slurm/run_loso_array.slurm)"
  job_id="${job_output##* }"
  JOB_IDS+=("${job_id}")
  printf 'Submitted LOSO array job %s for task indices %s-%s.\n' "${job_id}" "${offset}" "$((offset + array_size - 1))"
done
dependency="afterok:$(IFS=:; printf '%s' "${JOB_IDS[*]}")"
"${SBATCH_CMD}" --dependency="${dependency}" --export="ALL,LOSO_ROOT=${LOSO_ROOT},PYTHON_BIN=${PYTHON_BIN}" slurm/aggregate_loso.slurm
