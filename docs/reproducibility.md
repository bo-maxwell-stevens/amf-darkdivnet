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

Core HPC submission command (on cluster):

```bash
cd AMF_analysis_ML
PYTHON_BIN="conda run -n amf-darkdivnet python" bash scripts/submit_all.sh
```

If `conda run` is unavailable/broken on the login node, use a direct interpreter path:

```bash
cd AMF_analysis_ML
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_all.sh
```

`submit_all.sh` now runs `scripts/preflight_check.py` before cleaning outputs/submitting jobs, so missing target columns are caught early.

For HPC-only model runs, local reproducible prep should be run first, and the refreshed metadata should then be synced to HPC. Ensure this file exists on HPC before submission:

- `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv`

The tracked iNEXT file is also part of the reproducible record for those diversity columns:

- `data/derived/iNEXT/inext_amf_its_q1_coverage.csv`

## 5) Input integrity

Input and tracked derived-file checksums are recorded in `docs/data_manifest.csv`.

To verify one file:

```bash
sha256sum ITS_OTU_table_final.tsv
```

## 6) Tracked vs untracked outputs

- Tracked: code, inputs, docs, run specs, and the centralized collaborator-facing figure tree in `figures_for_sharing/`.
- Untracked: generated model outputs and logs (`Output_*`, joblib artifacts, Slurm logs).
- Untracked local assets: `data/Maps/` Natural Earth shapefiles used for Figure 1.
- Tracked derived diversity asset: `data/derived/iNEXT/inext_amf_its_q1_coverage.csv`.

This keeps the repository lean while preserving full regenerate-from-source capability.

## 7) Local map assets for Figure 1

`scripts/figures/generate_manuscript_figures.py` does not require map data to be versioned in Git, but it does expect local Natural Earth shapefiles in `data/Maps/110m_cultural/` when rebuilding `figures_for_sharing/main/Figure1_global_sampling_footprint.png`.

Recommended files, in priority order used by the script:

- `ne_110m_admin_0_countries_lakes.shp`
- `ne_110m_admin_0_countries.shp`
- `ne_110m_admin_0_boundary_lines_land.shp`

Download the corresponding Natural Earth 1:110m admin-0 vector bundle and keep the full sidecar set together (`.shp`, `.shx`, `.dbf`, `.prj`, and related metadata files) under `data/Maps/110m_cultural/`.
