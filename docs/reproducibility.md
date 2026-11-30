# Reproducibility Guide

This project has two reproducibility pathways. The recommended publication pathway verifies archived processed data and saved results without retraining. The complete pathway rebuilds from raw analytical inputs and runs the HPC workflows.

## 1) Reproduce published results from archived outputs

After extracting the publication archive, create the environment as below, then verify its checksums:

```bash
sha256sum -c provenance/checksums.sha256
```

The archive retains functional repository paths: `Output_AMF_Metadata/` contains merged metadata, `data/derived/iNEXT/` contains coverage-standardized diversity estimates, and `results/` contains C_100, LOSO, and LOCO manifests, predictions, metrics, held-out features, and SHAP values. Recalculate reports and figures from those saved outputs; do not rerun model tasks. Figure scripts are `scripts/figures/generate_figure1_sampling_and_predictors.py`, `generate_figure2_model_performance.py`, `generate_figureS1_predictor_correlations.py`, `generate_figure3_c100_held_out_shap.py`, `generate_supplemental_correlation_figure.py`, `generate_supplemental_response_correlation_matrix.py`, and `generate_supplemental_shap_dependence_panels.py`. Regenerate Table S1 with `generate_tableS1_model_summary.py`. The recovered Figure S1, Figure 3, and Table S1 scripts require `--output-dir` and preserve finalized assets. The expected eligible cohorts are 78 AM fungal-diversity, 66 NLFA, and 69 PLFA samples.

## 2) Reproduce the complete analysis

### Create environment

From repo root:

```bash
conda env create -f environment.yml
```

### Verify environment

```bash
conda run -n amf-darkdivnet python scripts/check_env.py
```

This checks both the Python stack and the required `Rscript` + iNEXT packages.

### Local data prep and validation

```bash
bash scripts/repro/run_local_prep.sh
```

This runs:

- iNEXT diversity regeneration (`scripts/prep/iNEXT_split_communities_amf_its.R`)
- metadata build (`build_amf_metadata.py`)
- metadata validation (`validate_amf_outputs.py`)

The iNEXT step regenerates the reproducible q = 1 coverage-standardized diversity table used to populate `AMF_AMF` and the `ITS_*` diversity columns in merged metadata:

- `data/derived/iNEXT/inext_amf_its_q1_coverage.csv`

Required R packages for that step:

- `readr`, `dplyr`, `purrr`, `stringr`, `iNEXT`, `rlang`, `tibble`

If `Rscript` is not on your path, set it explicitly when running local prep:

```bash
RSCRIPT_BIN=/path/to/Rscript bash scripts/repro/run_local_prep.sh
```

### Publication HPC workflow

The publication workflow is C_100 primary validation, followed by separate LOSO and LOCO validation. Historical A/unpaired-10 and ITS sensitivity workflows are archived under `archive/`. `AMF_analysis_ML/configs/config.json` retains `n_repeats: 10` solely for the archived unpaired-10 runner; the publication C_100, LOSO, and LOCO entrypoints use their saved external partitions/folds and execute one outer fit per task.

Repo sync command from local to HPC, excluding generated outputs and local archive artifacts.

```bash
rsync -av --delete \
  --exclude ".git/" \
  --exclude "__pycache__/" \
  --exclude ".pytest_cache/" \
   --exclude "archive/generated/" \
  --exclude "Output_AMF_Metadata/Validation/" \
  "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/" \
  "stevens@rocket.hpc.ut.ee:/gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/"
```

Then sync only the refreshed local-derived files that the HPC workflow needs:

```bash
rsync -av \
  "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv" \
  "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/data/derived/iNEXT/inext_amf_its_q1_coverage.csv" \
  "stevens@rocket.hpc.ut.ee:/gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/"
```

Do not sync `results/` to HPC before a fresh C_100 run unless resuming existing validated tasks.

On Rocket, first load the Miniconda module:

```bash
module load miniconda3/22.11.1
```

Environment check on the cluster:

```bash
cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis
conda run -n amf-darkdivnet python scripts/check_env.py
```

If that returns `EnvironmentLocationNotFound`, use the tested direct interpreter path for submission instead of `conda run`.

Submit the primary C_100 workflow on Rocket:

```bash
module load miniconda3/22.11.1
cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/AMF_analysis_ML
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_common_splits.sh
```

Submit LOSO and LOCO separately only after C_100:

```bash
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loso.sh
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loco.sh
```

Current HPC model scope is limited to `AMF_AMF`, `plfa_s16_1w5`, and `nlfa_16_1w5`, comparing an `env_only` soil/environment model, a `baseline_only` environment-plus-ITS functional-group model, and the plant-diversity-augmented predictor sets, with `C_pct` replacing `N_pct`.

`D122N1` is excluded from every ML experiment because it has no corresponding raw ITS OTU-table record. ITS diversity predictors are used without CLR or pseudocount transforms.

For HPC-only model runs, local reproducible prep should be run first, and the refreshed metadata should then be synced to HPC. Ensure this file exists on HPC before submission:

- `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv`

The tracked iNEXT file is also part of the reproducible record for those diversity columns:

- `data/derived/iNEXT/inext_amf_its_q1_coverage.csv`

Sync generated validation outputs back to local after each run:

```bash
rsync -av \
  "stevens@rocket.hpc.ut.ee:/gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/results/" \
  "./results/"
```

C_100 is the primary validation design; LOSO and LOCO are supplemental validation designs.

### Input integrity

## Independent LOSO validation

The independent LOSO workflow writes only under `results/loso_shap/`. `SampleID_x` is the audited site identifier: it is unique in the corrected C_100 cohorts, so LOSO has 78 AMF, 66 NLFA, and 69 PLFA one-site folds. The design manifest verifies that every LOSO cohort has the same eligible-ID digest as C_100, retains the `D122N1` exclusion, and records the S0 ITS missing-value zero-fill specification inherited from `src.data.prepare_experiment_data`.

On Rocket, submit LOSO separately from C_100:

```bash
cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/AMF_analysis_ML
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loso.sh
```

The primary LOSO metric is pooled out-of-fold R2 calculated once across all held-out observations per response/model. It is not a mean of one-site fold R2 values. Held-out SHAP outputs contain one explanation per eligible site/model and are separate from the repeated-held-out C_100 SHAP outputs.

## Independent LOCO validation

LOCO holds out one geographically assigned continent at a time and uses nested continent-aware tuning. The audited geographic assignments and documented overrides are stored in `AMF_analysis_ML/configs/continent_assignments.csv`; LOCO outputs write only under `results/loco_shap/`.

```bash
cd AMF_analysis_ML
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loco.sh
```

LOCO pooled OOF R2 is a geographic-transfer estimate and should not be compared numerically as the same estimand as C_100 mean split R2.

Input and tracked derived-file checksums are recorded in `docs/data_manifest.csv`.

To verify one file:

```bash
sha256sum ITS_OTU_table_final.tsv
```

### Tracked vs untracked outputs

- Tracked: code, inputs, docs, run specifications, and the centralized collaborator-facing figure tree in `final_figures/`.
- Untracked: generated model outputs and logs (`Output_*`, joblib artifacts, Slurm logs).
- Tracked derived diversity asset: `data/derived/iNEXT/inext_amf_its_q1_coverage.csv`.

This keeps the repository lean while preserving full regenerate-from-source capability.

## Supplementary Figure Inventory

The active supplementary directory contains only the five submitted figures, in final numbering: S1 predictor correlations; S2 plant diversity and soil carbon versus AM fungal responses; S3 AM fungal response correlations; S4 LOSO held-out SHAP dependence panels; and S5 LOCO held-out SHAP dependence panels. PNG and SVG versions are retained. Duplicate legacy response-correlation images are retained under `final_figures/archive/legacy_supplement/` and are excluded from the publication archive.
