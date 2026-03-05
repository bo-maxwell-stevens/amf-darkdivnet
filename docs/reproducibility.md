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
conda run -n amf-darkdivnet Rscript scripts/check_env.R
```

## 3) Local data prep and validation

```bash
bash scripts/repro/run_local_prep.sh
```

This runs:

- metadata build (`build_amf_metadata.py`)
- metadata validation (`validate_amf_outputs.py`)
- iNEXT regeneration (`scripts/prep/iNEXT_split_communities_amf_its.R`)
- iNEXT-vs-existing comparison report (`scripts/prep/compare_inext_with_existing.py`)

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

For HPC-only model runs, metadata should be built locally and synced to HPC. Ensure this file exists on HPC before submission:

- `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv`

## 5) Input integrity

Input checksums are recorded in `docs/data_manifest.csv`.

To verify one file:

```bash
sha256sum ITS_OTU_table_final.tsv
```

## 6) Tracked vs untracked outputs

- Tracked: code, inputs, docs, run specs, and selected manuscript assets.
- Untracked: generated model outputs and logs (`Output_*`, joblib artifacts, Slurm logs).

This keeps the repository lean while preserving full regenerate-from-source capability.
