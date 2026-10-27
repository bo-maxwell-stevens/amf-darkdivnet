#!/bin/bash
#SBATCH --job-name=amfml_common_agg
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=./logs/%x_%A.out
#SBATCH --error=./logs/%x_%A.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python}"
"${PYTHON_BIN}" scripts/aggregate_common_splits.py
