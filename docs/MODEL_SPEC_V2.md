# Model Spec v2 (Meeting Updates)

## Response Variables

Included:

- `amf_prop_reads_strong_rhizophilic`
- `amf_prop_reads_strong_edaphophilic`
- `plfa_s16_1w5`
- `nlfa_16_1w5`
- `AMF_AMF`
- `amf_cwm_bai_log_reads`
- `amf_cwm_bai_log_logreads`
- `amf_prop_reads_cultured`
- `amf_log_prop_cultured`

Removed from v1 target set:

- `amf_nlfa_plfa_logratio`
- `amf_total_reads`

## Predictor Sets

- `baseline_only` (soil + climate + ITS functional diversity predictors only)
- `alpha`
- `dark`
- `alpha__dark`
- `pool`
- `completeness`
- `pool__completeness`

## Added/Adjusted Derived Metrics

- `amf_cwm_bai_log_logreads`: BAI CWM weighted by `log1p(read_count)` within sample.
- `amf_prop_reads_cultured`: cultured read proportion of total AMF reads.
- `amf_log_prop_cultured` retained as log-scaled cultured proportion response.

## Baseline Comparison Goal

`baseline_only` is used to quantify incremental predictive gain from plant-diversity metrics.

## Current Manuscript Figure Scope

- The modeled response set still includes `amf_prop_reads_cultured`.
- The current manuscript figure set excludes `amf_prop_reads_cultured` from the Figure 3 performance heatmap and Figure 4 SHAP-by-response heatmap.
- Figure 3 also displays `baseline_only` as a separate visual block to emphasize comparison against plant-diversity-augmented predictor sets.
