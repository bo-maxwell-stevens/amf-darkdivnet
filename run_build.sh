#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/Output_AMF_Metadata"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
RUNLOG="${OUTPUT_DIR}/runlog_${TIMESTAMP}.txt"

mkdir -p "${OUTPUT_DIR}"

if command -v conda >/dev/null 2>&1 && conda run -n py313 python -c "import pandas, numpy, openpyxl" >/dev/null 2>&1; then
  conda run -n py313 python "${SCRIPT_DIR}/build_amf_metadata.py" 2>&1 | tee "${RUNLOG}"
else
  python3 "${SCRIPT_DIR}/build_amf_metadata.py" 2>&1 | tee "${RUNLOG}"
fi
