# Session State

Last updated: 2026-03-10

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
  - `scripts/repro/run_local_prep.sh`
  - `scripts/repro/print_hpc_steps.sh`
- Added reproducibility docs:
  - `docs/reproducibility.md`
  - `docs/data_manifest.csv`
- Synced updated model outputs from HPC and regenerated tracked manuscript figures.
- Updated Figure 2 to report a distance-based Spearman annotation rather than `PCoA1 vs pH`.
- Updated Figure 3 to separate `baseline_only` from plant-diversity-augmented models with real whitespace and separate borders.
- Excluded `amf_prop_reads_cultured` from the current manuscript figure set while keeping it in the modeled response set.

## Pending

- Review coauthor feedback on the refreshed figure set.
- Update captions / manuscript text as interpretation decisions settle.

## Important Paths

- Metadata builder: `build_amf_metadata.py`
- Model config: `AMF_analysis_ML/configs/config.json`
