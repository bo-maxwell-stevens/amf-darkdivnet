# Workflow Log

## 2026-03-05

- Initialized git repo in `AMF_analysis` and pushed `main` to GitHub.
- Added `.gitignore` to avoid tracking generated outputs and HPC artifacts.
- Updated metadata generation to include:
  - `amf_cwm_bai_log_logreads`
  - `amf_prop_reads_cultured`
- Updated model target set and added `baseline_only` predictor set.
- Rebuilt metadata with `bash run_build.sh`.
- Validated outputs with `bash run_validate.sh` (PASS=9, FAIL=0, WARN=1).
- Ran dry-run model design with updated config.
- Added repo-local iNEXT prep script:
  - `scripts/prep/iNEXT_split_communities_amf_its.R`
- Added iNEXT comparison utility:
  - `scripts/prep/compare_inext_with_existing.py`
- Wrote comparison report:
  - `docs/reports/metadata_rebuild_comparison.md`
  - `docs/reports/inext_comparison_report.md`
- Added environment spec:
  - `environment.yml`
- Added reproducibility checks and run helpers:
  - `scripts/check_env.py`
  - `scripts/check_env.R`
  - `scripts/repro/run_local_prep.sh`
  - `scripts/repro/print_hpc_steps.sh`
- Added reproducibility documentation and input manifest:
  - `docs/reproducibility.md`
  - `docs/data_manifest.csv`
- Added HPC fallback command docs for clusters where `conda run` is unavailable:
  - use `PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python"`

## Pending follow-up

- Run updated model suite on HPC and regenerate result tables/figures.
