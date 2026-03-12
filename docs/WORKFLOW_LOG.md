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
- Updated Figure 2 to use a distance-based Spearman annotation (`Bray-Curtis` vs `|pH difference|`).
- Updated Figure 3 to show `baseline_only` as a separate bordered block, visually separated from plant-diversity-augmented models.
- Removed `amf_prop_reads_cultured` from the current manuscript figure set while retaining it in the model target set.

## Pending follow-up

- Incorporate coauthor feedback into captions, manuscript framing, and any follow-up figure revisions.
