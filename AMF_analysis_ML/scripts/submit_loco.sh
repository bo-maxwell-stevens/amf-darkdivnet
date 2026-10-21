#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"; LOCO_ROOT="${LOCO_ROOT:-${ROOT}/../results/loco_shap}"; ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-2}"
if [[ -e "${LOCO_ROOT}" ]]; then echo "ERROR: LOCO root exists; validate/resume manually after reviewing it: ${LOCO_ROOT}" >&2; exit 1; fi
"${PYTHON_BIN}" scripts/generate_loco_design.py --design-root "${LOCO_ROOT}"
N="$(${PYTHON_BIN} -c "import pandas as pd; print(len(pd.read_csv('${LOCO_ROOT}/task_manifest.csv')))")"; IDS=()
for ((o=0;o<N;o+=100)); do s=$((N-o)); ((s>100)) && s=100; out="$(sbatch --array="0-$((s-1))%${ARRAY_CONCURRENCY}" --export="ALL,LOCO_ROOT=${LOCO_ROOT},LOCO_TASK_OFFSET=${o},PYTHON_BIN=${PYTHON_BIN}" slurm/run_loco_array.slurm)"; IDS+=("${out##* }"); done
dep="afterok:$(IFS=:; printf '%s' "${IDS[*]}")"; sbatch --dependency="${dep}" --export="ALL,LOCO_ROOT=${LOCO_ROOT},PYTHON_BIN=${PYTHON_BIN}" slurm/aggregate_loco.slurm
