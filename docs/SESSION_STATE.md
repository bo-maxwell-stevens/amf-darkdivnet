# Session State

Last updated: 2026-03-05

## Current Branch

- `main`

## Completed in this session

- Initialized git repository and pushed baseline snapshot to GitHub.
- Added `.gitignore` to exclude generated outputs/logs/artifacts.
- Updated metadata builder to add:
  - `amf_cwm_bai_log_logreads` (true log(read+1)-weighted BAI CWM)
  - `amf_prop_reads_cultured` (raw cultured-read proportion)
- Updated model config:
  - removed targets: `amf_nlfa_plfa_logratio`, `amf_total_reads`
  - added targets: `amf_cwm_bai_log_reads`, `amf_cwm_bai_log_logreads`, `amf_prop_reads_cultured`, `amf_log_prop_cultured`
  - added predictor set: `baseline_only` (no plant diversity metrics)
- Added dedicated conda environment spec: `environment.yml` (`amf-darkdivnet`).
- Added reproducibility scripts:
  - `scripts/check_env.py`
  - `scripts/check_env.R`
  - `scripts/repro/run_local_prep.sh`
  - `scripts/repro/print_hpc_steps.sh`
- Added reproducibility docs:
  - `docs/reproducibility.md`
  - `docs/data_manifest.csv`

## Pending

- Run updated model suite on HPC with the v2 target set and baseline predictor set.
- Regenerate model summary tables/figures from updated runs.

## Important Paths

- Metadata builder: `build_amf_metadata.py`
- Model config: `AMF_analysis_ML/configs/config.json`
- Old iNEXT source script copied from: `~/projects/darkdivnet/Manuscript/Code/iNEXT_split_communities.R`
