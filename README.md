# amf-darkdivnet

AMF-focused extension of the dark-diversity framework, with reproducible metadata building, model training, and figure generation.

## Repository Scope

- Build integrated AMF metadata from raw inputs in this directory.
- Train and aggregate AMF ML models in `AMF_analysis_ML/`.
- Generate manuscript-ready outputs from local inputs (HPC used for scale).

## High-Level Layout

- `AMF_analysis_ML/` - model code, Slurm wrappers, config.
- `build_amf_metadata.py` - merges base metadata + AMF/trait/lipid derived metrics.
- `validate_amf_outputs.py` - consistency checks for merged metadata.
- `scripts/prep/` - iNEXT preprocessing utilities and comparison scripts.
- `docs/` - run specs, method notes, handoff/session state.
- root input files (`*.tsv`, `*.xlsx`, `*.csv`) are source inputs required for rebuild.

## Environment Setup

Create the project environment:

- `conda env create -f environment.yml`

Default environment name: `amf-darkdivnet`

## Reproducible Workflow

Detailed run instructions are in `docs/reproducibility.md`.

### Local prep

- `bash scripts/repro/run_local_prep.sh`

### HPC run

- `bash scripts/repro/print_hpc_steps.sh`

1. Rebuild merged metadata:
   - `conda run -n amf-darkdivnet python build_amf_metadata.py`
2. Validate outputs:
   - `conda run -n amf-darkdivnet python validate_amf_outputs.py`
3. Dry-run model design:
   - `conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/dry_run_design.py`
4. Submit HPC run (on cluster):
   - `cd AMF_analysis_ML && PYTHON_BIN="conda run -n amf-darkdivnet python" bash scripts/submit_all.sh`
   - If `conda run` fails on HPC login nodes: `cd AMF_analysis_ML && PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_all.sh`
5. Aggregate results:
   - `conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/aggregate_results.py`

## Notes

- Generated outputs and logs are intentionally git-ignored.
- Old output folders are retained locally for provenance but not tracked.
- Session continuity notes are kept in `docs/SESSION_STATE.md`.
- Input checksums are recorded in `docs/data_manifest.csv`.
