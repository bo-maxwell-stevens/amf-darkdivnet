#!/bin/bash
#SBATCH --job-name=amfml_its_raw
#SBATCH --array=0-53%18
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=./logs/%x_%A_%a.out
#SBATCH --error=./logs/%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p "./logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python}"
"${PYTHON_BIN}" scripts/run_its_sensitivity_chunk.py --chunk-id "${SLURM_ARRAY_TASK_ID}"
