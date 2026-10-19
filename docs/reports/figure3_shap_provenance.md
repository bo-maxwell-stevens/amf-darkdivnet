# Figure 3 SHAP Provenance

## Current Figure

`final_figures/main/Figure3_shap_dependence_panels.{png,svg}` is unchanged by the C_100 update. It is reproducible from the archived unpaired 10-split analysis (`A`) and is not a C_100 or held-out SHAP figure.

The current rows are full-cohort explanations from these final A model bundles:

- AMF diversity: `AMF_AMF__alpha__dark`
- NLFA biomass: `nlfa_16_1w5__pool`
- PLFA biomass: `plfa_s16_1w5__pool__completeness`

The figure generator loads each serialized bundle, rebuilds its full eligible feature matrix from merged metadata, and calculates `shap.TreeExplainer` values at figure-generation time. It does not read persisted SHAP arrays or use a separate background dataset. The repeated-split R2 shown in the row label is an A performance summary; the displayed SHAP points are full-cohort model explanations.

## C_100 Assessment

C_100 identifies `alpha__dark` as the highest mean-R2 predictor set for all three responses. However, C_100 task outputs contain metrics, held-out predictions, and permutation-importance tables only. They do not include fitted estimators, transformed feature matrices, SHAP arrays, or SHAP background data. Held-out predictions cannot be converted to SHAP values without the fitted estimators.

The repository contains full-cohort A `alpha__dark` bundles for AMF, NLFA, and PLFA, but they must not be labelled as C_100 SHAP models. The archived C_100-incompatible SHAP importance table is available only for AMF `alpha__dark`; it is a feature summary, not the dependence-plot inputs.

## Figure 3 Recommendation

Do not replace Figure 3 with C_100-labelled SHAP using the available artifacts. A defensible C_100 SHAP update would require a separately approved workflow that either saves/recreates split-specific C_100 estimators and aggregates out-of-fold SHAP values, or fits clearly labelled full-cohort explanatory `alpha__dark` models for the three responses. Either option changes the interpretation from the present A full-model SHAP figure. Correlated plant-diversity predictors, especially dark diversity and species pool, also require cautious SHAP interpretation regardless of workflow.

## C_100 Held-Out SHAP Workflow

`AMF_analysis_ML/scripts/submit_common_split_shap.sh` retrains the 100 saved C_100 partitions for each response's `alpha__dark` model and saves test-set feature values plus TreeSHAP contributions per split. `scripts/figures/generate_c100_held_out_figure3.py` pools those repeated held-out contributions and writes `final_figures/main/Figure3_c100_held_out_shap_dependence_panels.{png,svg}`. This is deliberately separate from the current Figure 3 until reviewed: sites recur across overlapping held-out partitions, so points are repeated held-out explanations rather than independent observations.

## LOSO Held-Out SHAP Workflow

`final_figures/main/Figure3_loso_held_out_shap_dependence_panels.{png,svg}` is generated from the validated LOSO `held_out_features_wide.csv` and `held_out_shap_wide.csv` reports. It uses the `alpha__dark` model for each response and displays one held-out SHAP explanation per eligible site, rather than repeated explanations across overlapping C_100 holdouts. The panel labels report pooled LOSO out-of-fold R2.
