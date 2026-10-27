#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
SBATCH_CMD="${SBATCH_CMD:-sbatch}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "${SBATCH_CMD}" >/dev/null 2>&1; then
  echo "ERROR: sbatch is not available." >&2
  exit 1
fi
"${PYTHON_BIN}" scripts/generate_common_splits.py --validate-only

EXPERIMENT_COUNT="$(${PYTHON_BIN} -c 'from src.config import EXPERIMENT_IDS; print(len(EXPERIMENT_IDS))')"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-2}"
if ! [[ "${ARRAY_CONCURRENCY}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: ARRAY_CONCURRENCY must be a positive integer, got '${ARRAY_CONCURRENCY}'." >&2
  exit 1
fi
JOB_IDS=()
for ((experiment_index=0; experiment_index<EXPERIMENT_COUNT; experiment_index++)); do
  model_job="$(AMF_EXPERIMENT_INDEX="${experiment_index}" ${SBATCH_CMD} --array="0-99%${ARRAY_CONCURRENCY}" --export="ALL,AMF_EXPERIMENT_INDEX=${experiment_index}" slurm/run_common_splits_array.slurm)"
  printf '%s\n' "${model_job}"
  job_id="$(printf '%s\n' "${model_job}" | sed -n 's/^Submitted batch job \([0-9]\+\)$/\1/p')"
  if [[ -z "${job_id}" ]]; then
    echo "ERROR: could not parse model array job ID for experiment index ${experiment_index}." >&2
    exit 1
  fi
  JOB_IDS+=("${job_id}")
done

dependency="afterok:$(IFS=:; printf '%s' "${JOB_IDS[*]}")"
"${SBATCH_CMD}" --dependency="${dependency}" slurm/aggregate_common_splits.slurm
