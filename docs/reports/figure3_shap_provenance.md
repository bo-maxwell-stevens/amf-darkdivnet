# Figure 3 SHAP Provenance

## Current Figure

`final_figures/main/Figure3_shap_dependence_panels.{png,svg}` uses held-out TreeSHAP contributions from the C_100 `alpha__dark` models for all three responses. For every saved split, the model is fit on its training partition and SHAP is calculated only for that split's held-out observations. Points recur because C_100 held-out partitions overlap.

## Supplemental LOSO SHAP

`final_figures/supplement/FigureS8_loso_held_out_shap_dependence_panels.{png,svg}` uses the same `alpha__dark` models but contains exactly one held-out SHAP explanation per eligible site. Both figures are predictive attribution summaries, not causal variable-effect estimates.

## Archive

The historical A/unpaired-10 full-cohort SHAP figure and its source runners are retained under `archive/` for provenance only.
