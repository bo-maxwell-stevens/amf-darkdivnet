#!/bin/bash
#SBATCH --job-name=amfml_models
#SBATCH --array=0-47
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=./logs/%x_%A_%a.out
#SBATCH --error=./logs/%x_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p "./logs"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-8}"

export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python"

EXPERIMENT_ID="$(${PYTHON_BIN} -c 'from src.config import EXPERIMENT_IDS; import os; idx=int(os.environ["SLURM_ARRAY_TASK_ID"]); print(EXPERIMENT_IDS[idx])')"
if [[ -n "${AMF_N_REPEATS:-}" ]]; then
  "${PYTHON_BIN}" scripts/run_model.py --experiment_id "${EXPERIMENT_ID}" --n_repeats "${AMF_N_REPEATS}"
else
  "${PYTHON_BIN}" scripts/run_model.py --experiment_id "${EXPERIMENT_ID}"
fi
