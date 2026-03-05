#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALIDATION_DIR="${SCRIPT_DIR}/Output_AMF_Metadata/Validation"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
RUNLOG="${VALIDATION_DIR}/runlog_validate_${TIMESTAMP}.txt"

mkdir -p "${VALIDATION_DIR}"

if command -v conda >/dev/null 2>&1 && conda run -n py313 python -c "import pandas, numpy, openpyxl" >/dev/null 2>&1; then
  conda run -n py313 python "${SCRIPT_DIR}/validate_amf_outputs.py" 2>&1 | tee "${RUNLOG}"
else
  python3 "${SCRIPT_DIR}/validate_amf_outputs.py" 2>&1 | tee "${RUNLOG}"
fi
