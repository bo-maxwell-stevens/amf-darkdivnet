# Session State

Last updated: 2026-04-23

## Current Branch

- `main`

## Completed in this session

- Initialized git repository and pushed baseline snapshot to GitHub.
- Added `.gitignore` to exclude generated outputs/logs/artifacts.
- Updated metadata builder to add:
  - `amf_prop_reads_cultured` (raw cultured-read proportion)
- Updated model config:
  - removed targets: `amf_nlfa_plfa_logratio`, `amf_total_reads`
  - added targets: `amf_cwm_bai_log_reads`, `amf_prop_reads_cultured`, `amf_log_prop_cultured`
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
- Updated Figure 2 to use curated Pearson panels focused on the plant-diversity story:
  - `AMF diversity (Hill q=1)` vs `Species pool`
  - `AMF diversity (Hill q=1)` vs `pH_KCl`
- `PLFA 16:1w5` vs `C_pct`
  - `PLFA 16:1w5` vs `Species pool`
- Updated Figure 2 p-value labels to display `p < 0.001` for very small values.
- Updated Figure 3 to separate `baseline_only` from plant-diversity-augmented models with real whitespace and separate borders.
- Added predictor set `env_only` for soil/environment-only models and redefined `baseline_only` as the environment + ITS functional-group baseline.
- Updated Figure 3 to show `env_only`, whitespace, `baseline_only`, whitespace, then the plant-diversity models.
- Updated Figure 3 to use a grey-for-negative and white-to-light-sage positive ramp with a fixed `0.00-0.30` colorbar.
- Synced fresh `Output_AMF_analysis_ML/` results back from Rocket and regenerated the tracked manuscript, supplement, SHAP, and feature-importance figures.
- Renumbered the SHAP dependence grid as `Figure 4`.
- Excluded `amf_prop_reads_cultured` from the current manuscript figure set while keeping it in the modeled response set.
- Narrowed the tracked figure outputs to `AMF_AMF` (AMF Hill-q1 diversity), `plfa_s16_1w5`, and `nlfa_16_1w5`, removing culturability and AM functional-trait response figures from the shareable figure tree.
- Updated the descriptive shareable correlation figure to use a scatterplot / Pearson-`r` corrgram and added an explicit shareable-figure exclusion guard for BAI, edaphophilic, rhizophilic, and culturability variables.

## Pending

- Review coauthor feedback on the refreshed figure set.
- Update captions / manuscript text as interpretation decisions settle.

## Important Paths

- Metadata builder: `build_amf_metadata.py`
- Model config: `AMF_analysis_ML/configs/config.json`
