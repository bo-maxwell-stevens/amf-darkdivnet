#!/bin/bash
#SBATCH --job-name=amfml_loso_agg
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=./logs/%x_%A.out
#SBATCH --error=./logs/%x_%A.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python}"
"${PYTHON_BIN}" scripts/aggregate_loso.py --design-root "${LOSO_ROOT:?LOSO_ROOT must be set}"
