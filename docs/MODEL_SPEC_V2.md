# Model Spec v2 (Meeting Updates)

## Response Variables

Included:

- `plfa_s16_1w5`
- `nlfa_16_1w5`
- `AMF_AMF`

Removed from v1 target set:

- `amf_nlfa_plfa_logratio`
- `amf_total_reads`

## Predictor Sets

- `baseline_only` (soil + climate + ITS functional diversity predictors only; now includes `C_pct` alongside `N_pct`)
- `alpha`
- `dark`
- `alpha__dark`
- `pool`
- `completeness`
- `pool__completeness`

## Baseline Comparison Goal

`baseline_only` is used to quantify incremental predictive gain from plant-diversity metrics.

## Current Manuscript Figure Scope

- The modeled response set now matches the current manuscript figure scope.
- Figure 3 also displays `baseline_only` as a separate visual block to emphasize comparison against plant-diversity-augmented predictor sets.
