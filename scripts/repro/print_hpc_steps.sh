#!/usr/bin/env bash
set -euo pipefail

cat <<'EOF'
HPC run sequence (from repo root):

1) Sync repository to HPC work area
   - Use your existing rsync/scp workflow

2) Verify environment on HPC
   conda run -n amf-darkdivnet python scripts/check_env.py
   conda run -n amf-darkdivnet Rscript scripts/check_env.R

3) Ensure metadata file is synced from local
   Required file:
   Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv

4) Submit model workflow
   cd AMF_analysis_ML
   PYTHON_BIN="conda run -n amf-darkdivnet python" bash scripts/submit_all.sh

   If conda-run is broken on the login node, use direct Python path:
   PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_all.sh

5) Optional on-demand SHAP for one model
   cd AMF_analysis_ML
   conda run -n amf-darkdivnet python scripts/run_shap_on_demand.py --experiment_id <experiment_id>

6) Pull outputs back to local machine (if needed)
   - Use your existing sync script

Notes:
- Model outputs are intentionally not tracked in git.
- Keep final manuscript figures/tables under a tracked folder if you want versioned results.
EOF
