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

## Pending

- Add/verify iNEXT prep script for this repo inputs.
- Run iNEXT and produce an old-vs-new comparison report (requires R+iNEXT).
- Rebuild merged metadata and validate.
- Finalize directory conventions for manuscript figures/tables export.

## Important Paths

- Metadata builder: `build_amf_metadata.py`
- Model config: `AMF_analysis_ML/configs/config.json`
- Old iNEXT source script copied from: `~/projects/darkdivnet/Manuscript/Code/iNEXT_split_communities.R`
