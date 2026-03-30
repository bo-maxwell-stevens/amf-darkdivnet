#!/usr/bin/env bash
set -euo pipefail

cat <<'EOF'
HPC run sequence (from repo root):

1) Sync repository to HPC work area
   This copies the codebase plus tracked input data needed for the ML workflow.
   It intentionally excludes generated ML outputs and local validation byproducts.
   rsync -av --delete \
     --exclude ".git/" \
     --exclude "__pycache__/" \
     --exclude ".pytest_cache/" \
     --exclude "Output_AMF_analysis_ML/" \
     --exclude "Output_AMF_Metadata/Validation/" \
     "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/" \
     "stevens@rocket.hpc.ut.ee:/gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/"

   Sync only the refreshed metadata and tracked derived diversity input needed on HPC:
   rsync -av \
     "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv" \
     "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/data/derived/iNEXT/inext_amf_its_q1_coverage.csv" \
     "stevens@rocket.hpc.ut.ee:/gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/"

2) Load the HPC module and verify environment on HPC
   module load miniconda3/22.11.1
   cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis
   conda run -n amf-darkdivnet python scripts/check_env.py

   On Rocket this may fail with:
   EnvironmentLocationNotFound: Not a conda environment: /gpfs/helios/home/stevens/.conda/envs/amf-darkdivnet

   If that happens on the login node, continue with the direct Python path used below for submission.

3) Ensure local reproducible prep has already been run
   Local command:
   bash scripts/repro/run_local_prep.sh

4) Required local-derived assets on HPC include:
   - Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv
   - data/derived/iNEXT/inext_amf_its_q1_coverage.csv

5) Submit model workflow
   module load miniconda3/22.11.1
   cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/AMF_analysis_ML
   PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_all.sh

   This is the tested working command on Rocket.

   Optional alternative only if `conda run` works on the login node:
   cd AMF_analysis_ML
   PYTHON_BIN="conda run -n amf-darkdivnet python" bash scripts/submit_all.sh

6) Optional on-demand SHAP for one model
   cd AMF_analysis_ML
   conda run -n amf-darkdivnet python scripts/run_shap_on_demand.py --experiment_id <experiment_id>

7) Pull outputs back to local machine (if needed)
   rsync -av \
     "stevens@rocket.hpc.ut.ee:/gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/Output_AMF_analysis_ML/" \
     "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/Output_AMF_analysis_ML/"

Notes:
- Model outputs are intentionally not tracked in git.
- Do not sync `Output_AMF_analysis_ML/` to HPC before submission; `submit_all.sh` clears and regenerates those outputs on-cluster.
- The tested Rocket sequence is `module load miniconda3/22.11.1` followed by the direct `rf_env` Python path for submission.
- HPC model reruns do not need to rerun iNEXT if the refreshed merged metadata is synced from local.
- Keep final manuscript figures/tables under a tracked folder if you want versioned results.
EOF
