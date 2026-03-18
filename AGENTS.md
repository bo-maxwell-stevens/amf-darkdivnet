# AMF DarkDivNet Agent Guide
This repo builds AMF-enriched metadata, runs repeated-split ML experiments, and generates collaborator-facing figures.
Optimize for reproducibility, small diffs, and preserving existing workflow assumptions.

## Repo Layout
- `build_amf_metadata.py` builds merged metadata from tracked source inputs.
- `validate_amf_outputs.py` validates merged metadata and writes validation outputs.
- `AMF_analysis_ML/` contains ML config, reusable modules, Slurm wrappers, and aggregation scripts.
- `scripts/repro/` contains local prep and HPC handoff helpers.
- `scripts/figures/` contains manuscript, supplement, SHAP, and descriptive figure generation.
- `figures_for_sharing/` is the tracked collaborator-facing figure tree.
- `docs/` contains reproducibility notes, registry files, and workflow/session documentation.
- Root CSV/TSV/XLSX files are canonical inputs and should be treated carefully.

## Environment
- Environment file: `environment.yml`
- Default conda env: `amf-darkdivnet`
- Python: `3.13`
- Core Python deps: `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`, `matplotlib`, `openpyxl`, `shap`
- Local reproducibility also requires `Rscript` plus `readr`, `dplyr`, `purrr`, `stringr`, `iNEXT`, `rlang`, and `tibble`

## Setup
Create the environment:
```bash
conda env create -f environment.yml
```
Verify Python and R dependencies:
```bash
conda run -n amf-darkdivnet python scripts/check_env.py
```

## Build And Verification Commands
There is no formal `pytest`, `unittest`, lint, or formatter setup in this repository.
Use these repo-native commands instead.

Build merged metadata:
```bash
conda run -n amf-darkdivnet python build_amf_metadata.py
```
Validate merged metadata:
```bash
conda run -n amf-darkdivnet python validate_amf_outputs.py
```
Wrapper scripts:
```bash
bash run_build.sh
bash run_validate.sh
```
End-to-end local reproducibility pass:
```bash
bash scripts/repro/run_local_prep.sh
```
This is the closest thing to a full local test pass. It checks the environment, rebuilds iNEXT diversity inputs, rebuilds metadata, and validates the result.

## ML Commands
Dry-run experiment design and predictor resolution:
```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/dry_run_design.py
```
Run preflight checks before larger workflows:
```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/preflight_check.py
```
Aggregate completed ML outputs:
```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/aggregate_results.py
```

## Single-Test Equivalent
When you need a fast, targeted verification for ML code, run one experiment.
Single experiment:
```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/run_model.py --experiment_id AMF_AMF__alpha__dark
```
Smoke-test version:
```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/run_model.py --experiment_id AMF_AMF__alpha__dark --smoke_test
```
Minimal repeated-split version:
```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/run_model.py --experiment_id AMF_AMF__alpha__dark --n_repeats 1
```
Use these when changing code under `AMF_analysis_ML/src/` or `AMF_analysis_ML/scripts/` without needing a full HPC resubmission.

## HPC Workflow
Print the canonical HPC sequence:
```bash
bash scripts/repro/print_hpc_steps.sh
```
Submit the full Slurm workflow from `AMF_analysis_ML/`:
```bash
PYTHON_BIN="conda run -n amf-darkdivnet python" bash scripts/submit_all.sh
```
If `conda run` is broken on the login node, a direct interpreter path may be used instead.
Do not casually change `submit_all.sh`: it runs preflight checks and cleans prior ML outputs before submission.

## SHAP And Figure Commands
Run SHAP for one experiment:
```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/run_shap_on_demand.py --experiment_id AMF_AMF__alpha__dark
```
Regenerate shareable figures when relevant:
```bash
conda run -n amf-darkdivnet python scripts/figures/generate_manuscript_figures.py
conda run -n amf-darkdivnet python scripts/figures/generate_supplemental_correlation_figure.py
conda run -n amf-darkdivnet python scripts/figures/generate_spatial_supplement_figures.py
conda run -n amf-darkdivnet python scripts/figures/regenerate_shap_outputs.py
conda run -n amf-darkdivnet python scripts/figures/refresh_feature_importance_outputs.py
```
Figure 1 depends on local Natural Earth shapefiles under `data/Maps/110m_cultural/`.

## Code Style
- Preserve `from __future__ import annotations` where already present.
- Order imports as stdlib, third-party, then local imports.
- In script entrypoints that need package bootstrapping, `sys.path.insert(...)` appears before `from src ...` imports.
- Prefer `pathlib.Path` over `os.path`.
- Use snake_case for variables and functions.
- Use ALL_CAPS for module constants.
- Use a leading underscore for private helpers.
- Prefer explicit names over abbreviations.

## Types And Data Handling
- Keep strong function signatures and return annotations.
- Use modern built-in generics like `list[str]`, `dict[str, object]`, and `tuple[pd.DataFrame, list[str]]`.
- Preserve explicit `Path`, `pd.DataFrame`, and `pd.Series` annotations when editing signatures.
- Prefer vectorized pandas and NumPy operations.
- Use `.copy()` before mutating filtered DataFrames.
- Use `pd.to_numeric(..., errors="coerce")` when normalizing messy inputs.
- Keep output column names stable; downstream ML config and figure code depend on them.

## Error Handling And Logging
- Validate early and fail with specific exceptions such as `ValueError` and `FileNotFoundError`.
- Keep error messages actionable and include the missing path, column, or parameter.
- ML pipeline scripts use `setup_logger()` with `logger.info()` and `logger.warning()`.
- Small verification scripts may use plain `print()`.
- Preserve `main()` entrypoints and the `if __name__ == "__main__":` pattern.

## Comments, Docs, And Hygiene
- Keep comments sparse.
- Do not add docstrings or explanatory comments unless the logic is genuinely non-obvious.
- Update nearby docs when workflow behavior changes, especially `README.md`, `docs/reproducibility.md`, and `docs/reports/figure_registry.md`.
- Do not delete or overwrite canonical tracked inputs without explicit user instruction.
- Generated model outputs and logs are mostly untracked.
- `figures_for_sharing/` is tracked and should reflect figures that actually exist.
- Keep output paths and filenames stable because collaborator workflows depend on them.

## Agent Working Norms
- Read nearby code before editing to match local conventions.
- Make the smallest safe change that solves the requested problem.
- Prefer repo-native verification commands over generic tooling assumptions.
- If you change metadata schema, inspect downstream ML config and figure scripts for dependent columns.
- If you change figure generation behavior, verify the `figures_for_sharing/` layout and README still match reality.
- Before large HPC-facing edits, inspect `docs/reproducibility.md`, `PIPELINE_NOTES.md`, and the relevant Slurm or wrapper script.

## Rules Scan
- No project `AGENTS.md` existed before this one.
- No Cursor rules were found in `.cursor/rules/` or `.cursorrules`.
- No Copilot instructions were found in `.github/copilot-instructions.md`.
