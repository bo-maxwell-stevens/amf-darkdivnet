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

- `env_only` (soil + climate predictors only; now uses `C_pct` instead of `N_pct`)
- `baseline_only` (soil + climate + ITS functional-group predictors)
- `alpha`
- `dark`
- `alpha__dark`
- `pool`
- `completeness`
- `pool__completeness`

## Baseline Comparison Goal

`env_only` quantifies the soil/environment-only baseline, and `baseline_only` quantifies the incremental gain from adding ITS functional-group predictors before comparing against plant-diversity metrics.

## Current Manuscript Figure Scope

- The modeled response set now matches the current manuscript figure scope.
- Figure 2 now shows `env_only`, `baseline_only`, `alpha`, `dark`, `alpha__dark`, `pool`, `completeness`, and `pool__completeness` in the main panel, with whitespace separating the environment-only model, the environment + ITS model, and the plant-diversity models.
