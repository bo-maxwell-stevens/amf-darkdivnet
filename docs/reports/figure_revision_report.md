# Figure Revision Report

## Subsequent Renumbering
- Figure 2 predictor-response panels were removed.
- Former Figure 3 is now Figure 2 (`Figure2_model_heatmap.png` / `.svg`).
- Former Figure 4 is now Figure 3 (`Figure3_shap_dependence_panels.png` / `.svg`).
- Main figure PDF outputs were replaced with SVG companions.
- Supplement figure PDFs were replaced with SVG companions.
- The Figure 2 and Figure S3 heatmaps now use red for low values, blue for high values, and white at zero.

## Modified Code
- `AMF_analysis_ML/src/config.py`
- `AMF_analysis_ML/src/labels.py`
- `AMF_analysis_ML/src/plotting.py`
- `AMF_analysis_ML/scripts/aggregate_results.py`
- `scripts/figures/generate_manuscript_figures.py`
- `scripts/figures/generate_supplemental_correlation_figure.py`
- `scripts/figures/generate_spatial_supplement_figures.py`

## Output Locations
- Original manuscript figures: `figures_for_sharing/main/`
- Original supplement figures: `figures_for_sharing/supplement/`
- Revised manuscript figures: `final_figures/main/`
- Revised supplement figures: `final_figures/supplement/`
- Revised descriptive corrgram: `final_figures/descriptive/correlations/`

## Figure Changes
- Figure 1: larger fonts, darker point outlines, improved point visibility, corrected map aspect handling, tighter spacing, removed embedded title.
- Figure 2: larger annotations and axis text, removed embedded title, improved heatmap spacing and label sizing.
- Figure 3: larger fonts, removed embedded title, shared axis labels, cleaner row labeling, stronger SHAP readability, no figure-number text inside the panel grid.
- Figure S1: larger fonts, more balanced multi-panel layout, improved spacing.
- Figure S2: removed embedded title, larger labels.
- Figure S3: response labels changed to `Biomass (NLFA)` and `Biomass (PLFA)` in the supplemental heatmap only.
- Figure S4: larger SHAP heatmap labels.
- Figure S5: `temp.` and `precip.` labels expanded via shared label mapping.
- Figure S6: removed embedded title and kept the biomass-proxy wording out of the plot area.
- Figure S7: added new spatial residual map atlas from the existing residual-diagnostics workflow.

## Judgment Calls
- Kept the current lon/lat world map approach for Figure 1 and improved aspect handling rather than introducing a new map projection library.
- Added PDF alongside PNG for the revised figures because the workflow already produces raster outputs and PDF is supported by the plotting stack.
- Added S7 as a residual spatial map figure because the repository had no preexisting S7 artifact, but the residual-diagnostics workflow already existed.

## Regeneration Commands
```bash
conda run -n amf-darkdivnet python scripts/figures/generate_manuscript_figures.py
conda run -n amf-darkdivnet python scripts/figures/generate_supplemental_correlation_figure.py
conda run -n amf-darkdivnet python scripts/figures/generate_spatial_supplement_figures.py
```

## Validation
- `python3 -m py_compile` passed for all modified Python files.
- Figure generation completed successfully for the revised main and supplement figures.
- `git status --short figures_for_sharing` returned clean after rerenders and cleanup.
- Original figure files in `figures_for_sharing/` were preserved unchanged.
- No data tables or statistical outputs were intentionally altered.

## Notes
- The descriptive corrgram was rerouted to `final_figures/descriptive/correlations/` so the tracked shareable copy in `figures_for_sharing/descriptive/correlations/` stays untouched.
