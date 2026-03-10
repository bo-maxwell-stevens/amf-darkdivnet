#!/usr/bin/env bash
set -euo pipefail

cat <<'EOF'
HPC run sequence (from repo root):

1) Sync repository to HPC work area
   - Use your existing rsync/scp workflow

2) Verify environment on HPC
   conda run -n amf-darkdivnet python scripts/check_env.py

3) Ensure local reproducible prep has already been run
   Local command:
   bash scripts/repro/run_local_prep.sh

4) Sync the refreshed repository and metadata to HPC
   Required tracked/untracked assets on HPC include:
   - Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv
   - data/derived/iNEXT/inext_amf_its_q1_coverage.csv

5) Submit model workflow
   cd AMF_analysis_ML
   PYTHON_BIN="conda run -n amf-darkdivnet python" bash scripts/submit_all.sh

   If conda-run is broken on the login node, use direct Python path:
   PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_all.sh

6) Optional on-demand SHAP for one model
   cd AMF_analysis_ML
   conda run -n amf-darkdivnet python scripts/run_shap_on_demand.py --experiment_id <experiment_id>

7) Pull outputs back to local machine (if needed)
   - Use your existing sync script

Notes:
- Model outputs are intentionally not tracked in git.
- HPC model reruns do not need to rerun iNEXT if the refreshed merged metadata is synced from local.
- Keep final manuscript figures/tables under a tracked folder if you want versioned results.
EOF
