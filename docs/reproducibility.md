# Reproducibility Guide

This project is reproducible from tracked inputs and scripts in this repository.

## 1) Create environment

From repo root:

```bash
conda env create -f environment.yml
```

## 2) Verify environment

```bash
conda run -n amf-darkdivnet python scripts/check_env.py
```

This checks both the Python stack and the required `Rscript` + iNEXT packages.

## 3) Local data prep and validation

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

## 4) HPC workflow

Print the HPC sequence:

```bash
bash scripts/repro/print_hpc_steps.sh
```

Repo sync command from local to HPC, excluding generated ML outputs and validation byproducts. This sync covers the codebase plus the tracked input data needed to run the ML workflow on Rocket.

```bash
rsync -av --delete \
  --exclude ".git/" \
  --exclude "__pycache__/" \
  --exclude ".pytest_cache/" \
  --exclude "Output_AMF_analysis_ML/" \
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

Do not sync `Output_AMF_analysis_ML/` to HPC before submission; the cluster workflow deletes and rebuilds that directory.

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

Tested working submission sequence on Rocket:

```bash
module load miniconda3/22.11.1
cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/AMF_analysis_ML
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_all.sh
```

Alternative HPC submission command only if `conda run` works on the login node:

```bash
cd AMF_analysis_ML
PYTHON_BIN="conda run -n amf-darkdivnet python" bash scripts/submit_all.sh
```

`submit_all.sh` now runs `scripts/preflight_check.py` before cleaning outputs/submitting jobs, so missing target columns are caught early.

On Rocket, `conda run -n amf-darkdivnet python scripts/check_env.py` may fail on the login node with `EnvironmentLocationNotFound` for `/gpfs/helios/home/stevens/.conda/envs/amf-darkdivnet`. The tested working submission path is still:

```bash
cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/AMF_analysis_ML
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_all.sh
```

Current HPC model scope is limited to `AMF_AMF`, `plfa_s16_1w5`, and `nlfa_16_1w5`, comparing an `env_only` soil/environment model, a `baseline_only` environment-plus-ITS functional-group model, and the plant-diversity-augmented predictor sets, with `C_pct` replacing `N_pct`.

`D122N1` is excluded from every ML experiment because it has no corresponding raw ITS OTU-table record. ITS diversity predictors are used without CLR or pseudocount transforms.

For HPC-only model runs, local reproducible prep should be run first, and the refreshed metadata should then be synced to HPC. Ensure this file exists on HPC before submission:

- `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv`

The tracked iNEXT file is also part of the reproducible record for those diversity columns:

- `data/derived/iNEXT/inext_amf_its_q1_coverage.csv`

Sync generated HPC outputs back to local after the run:

```bash
rsync -av \
  "stevens@rocket.hpc.ut.ee:/gpfs/helios/home/stevens/darkdivnet/Code/Output_AMF_analysis_ML/" \
  "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/Output_AMF_analysis_ML/"
```

This pull command is intentionally one-way from Rocket back to local so the HPC-generated `Output_AMF_analysis_ML/` replaces stale local results.

## 5) Input integrity

## Independent LOSO validation

The independent LOSO workflow writes only under `results/loso_shap/`. `SampleID_x` is the audited site identifier: it is unique in the corrected C_100 cohorts, so LOSO has 78 AMF, 66 NLFA, and 69 PLFA one-site folds. The design manifest verifies that every LOSO cohort has the same eligible-ID digest as C_100, retains the `D122N1` exclusion, and records the S0 ITS missing-value zero-fill specification inherited from `src.data.prepare_experiment_data`.

On Rocket, submit LOSO separately from C_100:

```bash
cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/AMF_analysis_ML
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loso.sh
```

The primary LOSO metric is pooled out-of-fold R2 calculated once across all held-out observations per response/model. It is not a mean of one-site fold R2 values. Held-out SHAP outputs contain one explanation per eligible site/model and are separate from the repeated-held-out C_100 SHAP outputs.

Input and tracked derived-file checksums are recorded in `docs/data_manifest.csv`.

To verify one file:

```bash
sha256sum ITS_OTU_table_final.tsv
```

## 6) Tracked vs untracked outputs

- Tracked: code, inputs, docs, run specs, and the centralized collaborator-facing figure tree in `final_figures/`.
- Untracked: generated model outputs and logs (`Output_*`, joblib artifacts, Slurm logs).
- Untracked local assets: `data/Maps/` Natural Earth shapefiles used for Figure 1.
- Tracked derived diversity asset: `data/derived/iNEXT/inext_amf_its_q1_coverage.csv`.

This keeps the repository lean while preserving full regenerate-from-source capability.

## 7) Local map assets for Figure 1

`scripts/figures/generate_manuscript_figures.py` does not require map data to be versioned in Git, but it does expect local Natural Earth shapefiles in `data/Maps/110m_cultural/` when rebuilding `final_figures/main/Figure1_sampling_and_predictors.png`.

Recommended files, in priority order used by the script:

- `ne_110m_admin_0_countries_lakes.shp`
- `ne_110m_admin_0_countries.shp`
- `ne_110m_admin_0_boundary_lines_land.shp`

Download the corresponding Natural Earth 1:110m admin-0 vector bundle and keep the full sidecar set together (`.shp`, `.shx`, `.dbf`, `.prj`, and related metadata files) under `data/Maps/110m_cultural/`.
