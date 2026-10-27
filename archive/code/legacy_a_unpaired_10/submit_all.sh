#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

SBATCH_CMD="${SBATCH_CMD:-sbatch}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "${SBATCH_CMD}" >/dev/null 2>&1; then
  echo "ERROR: '${SBATCH_CMD}' command not found. Run this on a Slurm login node or set SBATCH_CMD." >&2
  exit 1
fi

EXPERIMENT_COUNT="$(${PYTHON_BIN} - <<'PY'
from src.config import EXPERIMENTS
print(len(EXPERIMENTS))
PY
)"
LAST_IDX="$(${PYTHON_BIN} - <<'PY'
from src.config import EXPERIMENTS
print(len(EXPERIMENTS)-1)
PY
)"
OUTPUT_ROOT="$(${PYTHON_BIN} - <<'PY'
from src.config import OUTPUT_ROOT
print(OUTPUT_ROOT)
PY
)"
FIGURES_DIR="$(${PYTHON_BIN} - <<'PY'
from src.config import FIGURES_DIR
print(FIGURES_DIR)
PY
)"
TABLES_DIR="$(${PYTHON_BIN} - <<'PY'
from src.config import TABLES_DIR
print(TABLES_DIR)
PY
)"
MODELS_ROOT="$(${PYTHON_BIN} - <<'PY'
from src.config import MODELS_ROOT
print(MODELS_ROOT)
PY
)"

mkdir -p \
  "./logs" \
  "${FIGURES_DIR}" \
  "${TABLES_DIR}" \
  "${MODELS_ROOT}"

echo "Running preflight checks..."
${PYTHON_BIN} "scripts/preflight_check.py"

echo "Cleaning prior ML outputs under: ${OUTPUT_ROOT}"
rm -rf "${MODELS_ROOT}"
mkdir -p "${MODELS_ROOT}"
rm -rf "${FIGURES_DIR}"/*
rm -rf "${TABLES_DIR}"/*

extract_job_id() {
  local sbatch_output="$1"
  local job_id
  job_id="$(printf '%s\n' "${sbatch_output}" | sed -n 's/^Submitted batch job \([0-9]\+\)$/\1/p')"
  if [[ -z "${job_id}" ]]; then
    echo "ERROR: Could not parse SLURM job id from output: ${sbatch_output}" >&2
    exit 1
  fi
  printf '%s' "${job_id}"
}

submit_job() {
  local dependency="$1"
  local script_path="$2"
  local output
  local job_id
  if [[ -n "${dependency}" ]]; then
    output="$(${SBATCH_CMD} --dependency="${dependency}" "${script_path}")"
  else
    output="$(${SBATCH_CMD} "${script_path}")"
  fi
  job_id="$(extract_job_id "${output}")"
  printf '%s\n' "${output}"
  printf 'JOB_ID=%s\n' "${job_id}"
}

echo "Submitting AMF_analysis_ML workflow from: ${PROJECT_ROOT}"
echo "Total response x predictor-set jobs: ${EXPERIMENT_COUNT}"

models_raw_and_id="$(
  output="$(${SBATCH_CMD} --array="0-${LAST_IDX}" "slurm/run_models_array.slurm")"
  job_id="$(extract_job_id "${output}")"
  printf '%s\n' "${output}"
  printf 'JOB_ID=%s\n' "${job_id}"
)"
models_sbatch_output="$(printf '%s\n' "${models_raw_and_id}" | sed '/^JOB_ID=/d')"
models_job_id="$(printf '%s\n' "${models_raw_and_id}" | sed -n 's/^JOB_ID=//p')"
echo "Models submission: ${models_sbatch_output}"
echo "Models job id: ${models_job_id}"

agg_dependency="afterok:${models_job_id}"
agg_raw_and_id="$(submit_job "${agg_dependency}" "slurm/aggregate_results.slurm")"
agg_sbatch_output="$(printf '%s\n' "${agg_raw_and_id}" | sed '/^JOB_ID=/d')"
agg_job_id="$(printf '%s\n' "${agg_raw_and_id}" | sed -n 's/^JOB_ID=//p')"
echo "Aggregate submission: ${agg_sbatch_output}"
echo "Aggregate job id: ${agg_job_id}"

echo
echo "Submission summary"
echo "- models array job id: ${models_job_id}"
echo "- models array task count: ${EXPERIMENT_COUNT} (indices 0-${LAST_IDX})"
echo "- aggregate job id: ${agg_job_id} (dependency: ${agg_dependency})"
echo "- slurm logs: ./logs/%x_%A_%a.out and ./logs/%x_%A_%a.err"
echo "- outputs: ${OUTPUT_ROOT}"
echo "- on-demand SHAP: python scripts/run_shap_on_demand.py --experiment_id <id>"
