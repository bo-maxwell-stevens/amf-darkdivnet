#!/bin/bash
#SBATCH --job-name=amfml_loco_agg
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python}"
"${PYTHON_BIN}" scripts/aggregate_loco.py --design-root "${LOCO_ROOT}"
