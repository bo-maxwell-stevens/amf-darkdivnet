#!/bin/bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python}"
SBATCH_CMD="${SBATCH_CMD:-sbatch}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-18}"

"${PYTHON_BIN}" ../scripts/analysis/generate_raw_its_sensitivity_inputs.py
"${PYTHON_BIN}" scripts/generate_its_sensitivity_tasks.py
"${SBATCH_CMD}" --array="0-53%${ARRAY_CONCURRENCY}" slurm/run_its_sensitivity_chunks.slurm
