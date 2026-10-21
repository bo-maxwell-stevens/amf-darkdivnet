#!/bin/bash
#SBATCH --job-name=amfml_loco
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=./logs/%x_%A_%a.out
#SBATCH --error=./logs/%x_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHON_BIN="${PYTHON_BIN:-/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python}"
"${PYTHON_BIN}" scripts/run_loco_task.py --design-root "${LOCO_ROOT}" --task-index "$((LOCO_TASK_OFFSET + SLURM_ARRAY_TASK_ID))"
