#!/usr/bin/env bash
set -euo pipefail

cat <<'EOF'
Publication HPC workflow

From the repository root, first rebuild metadata locally:

  bash scripts/repro/run_local_prep.sh

Sync the repository and refreshed derived inputs to Rocket, then on Rocket run:

  module load miniconda3/22.11.1
  cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/AMF_analysis_ML
  PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_common_splits.sh

C_100 is the primary performance analysis. Submit held-out C_100 SHAP separately when needed:

  PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_common_split_shap.sh

LOSO and LOCO are separate supplemental validation workflows:

  PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loso.sh
  PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loco.sh

Pull only the resulting validation trees back to local `results/`, then regenerate publication figures:

  conda run -n amf-darkdivnet python scripts/figures/generate_publication_figures.py

Historical A/unpaired-10 and ITS sensitivity workflows are archived and are not publication commands.
EOF
