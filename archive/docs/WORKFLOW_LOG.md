# Workflow Log

## 2026-03-05

- Initialized git repo in `AMF_analysis` and pushed `main` to GitHub.
- Added `.gitignore` to avoid tracking generated outputs and HPC artifacts.
- Updated metadata generation to include:
  - `amf_prop_reads_cultured`
- Updated model target set and added `baseline_only` predictor set.
- Rebuilt metadata with `bash run_build.sh`.
- Validated outputs with `bash run_validate.sh` (PASS=9, FAIL=0, WARN=1).
- Ran dry-run model design with updated config.
- Wrote metadata comparison report:
  - `docs/reports/metadata_rebuild_comparison.md`
- Added environment spec:
  - `environment.yml`
- Added reproducibility checks and run helpers:
  - `scripts/check_env.py`
  - `scripts/repro/run_local_prep.sh`
  - `scripts/repro/print_hpc_steps.sh`
- Added reproducibility documentation and input manifest:
  - `docs/reproducibility.md`
  - `docs/data_manifest.csv`
- Added HPC fallback command docs for clusters where `conda run` is unavailable:
  - use `PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python"`
- Removed iNEXT-specific scripts/docs from repo to keep only active pipeline assets.

## 2026-03-10

- Synced the completed HPC model outputs back into the local repository workspace.
- Regenerated the tracked report docs under `docs/reports/` from the synced outputs.
- Regenerated manuscript figures from the synced outputs and refreshed SHAP artifacts.
- Updated Figure 2 to use curated Pearson scatter panels focused on AMF Hill diversity and PLFA 16:1w5.
- Updated Figure 3 to show `baseline_only` as a separate bordered block, visually separated from plant-diversity-augmented models.
- Removed `amf_prop_reads_cultured` from the current manuscript figure set while retaining it in the model target set.
- Replaced the shareable descriptive correlation atlas with a scatterplot / Pearson-`r` corrgram and added figure-output exclusions for BAI, edaphophilic, rhizophilic, and culturability variables.

## 2026-03-18

- Renumbered the main SHAP dependence grid as `Figure 4` and refreshed the shareable figure tree.
- Updated Figure 3 to use a grey-for-negative and white-to-light-sage positive heatmap ramp.
- Fixed the Figure 3 colorbar to use evenly spaced positive ticks and a capped `0.50` legend scale.
- Simplified Figure 2 p-value labels to show `p < 0.001` for very small values.
- Customized Figure 2 panel pairings to highlight `AMF diversity (Hill q=1)` vs `Species pool` / `pH_KCl` and `PLFA 16:1w5` vs `C_pct` / `Species pool`.

## 2026-04-23

- Synced the completed Rocket outputs back into the local repository workspace from `/gpfs/helios/home/stevens/darkdivnet/Code/Output_AMF_analysis_ML/`.
- Added `env_only` as a distinct soil/environment-only predictor set.
- Recast `baseline_only` as the environment + ITS functional-group comparison model.
- Updated Figure 3 to show `env_only`, whitespace, `baseline_only`, whitespace, then the plant-diversity models.
- Regenerated the aggregate results tables, manuscript figures, supplementary figures, SHAP outputs, and top-feature figures.
- Simplified the supplementary response-association figure annotations to show Pearson and Spearman statistics without Kendall metrics.

## Pending follow-up

- Incorporate coauthor feedback into captions, manuscript framing, and any follow-up figure revisions.
