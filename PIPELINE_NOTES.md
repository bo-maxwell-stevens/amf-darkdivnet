# AMF Analysis - Methods and Pipeline Notes

Last updated: 2026-03-03

This file captures the current metadata + ML workflow so we can resume quickly.

## 1) Current Data Flow

- Base metadata input: `Final_data_with_diversity_prefixed.csv`
- OTU table input: `AMF_OTU_table_final.tsv`
- Legacy trait source: `culturable_vt.csv` (still used; not removed)
- New trait source: `Kohout_table.xlsx` (AMF-BAI VT-level ratios)
- Lipid source: `DarkDivNet_PLFA_NLFA.xlsx`
- The manuscript reference PDF formerly kept alongside the Kohout table is not required for rebuilds and is no longer tracked.

Merged metadata output used by ML:

- `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv`

ML config points to this file:

- `AMF_analysis_ML/configs/config.json` -> `input_csv = ../Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv`

## 2) Metadata Build Script

Main script:

- `build_amf_metadata.py`

Wrappers:

- `run_build.sh`
- `run_validate.sh`

Validation script:

- `validate_amf_outputs.py`

## 3) New Kohout/BAI Metrics Added to Metadata

The following sample-level fields are now computed and written to merged metadata:

- `amf_mean_bai_log_present`
- `amf_cwm_bai_log_hellinger`
- `amf_cwm_bai_log_reads`
- `amf_prop_reads_strong_rhizophilic`
- `amf_prop_reads_strong_edaphophilic`
- `amf_prop_reads_rhizophilic_total`
- `amf_prop_reads_edaphophilic_total`
- `amf_bai_trait_coverage_reads`
- `amf_bai_trait_coverage_otus`

### 3.1 VT-level trait definitions (from `Kohout_table.xlsx`)

For each VT (`sp` / VTX id):

- `ratio_median`, `ratio_lwr90`, `ratio_upr90`, `ratio_lwr70`, `ratio_upr70`
- `amf_bai_log_median = log(ratio_median)`

Class rules:

- Strong rhizophilic: `ratio_lwr90 > 1`
- Moderate rhizophilic: `ratio_lwr70 > 1` and not strong
- Strong edaphophilic: `ratio_upr90 < 1`
- Moderate edaphophilic: `ratio_upr70 < 1` and not strong
- Neutral: otherwise

### 3.2 Sample-level formulas

Let `reads_i` be OTU read count for OTU `i` in a sample, `total = sum_i reads_i`,
`p_i = reads_i / total`, `h_i = sqrt(p_i)`, `b_i = amf_bai_log_median_i`.

- `amf_cwm_bai_log_reads = sum_i(reads_i * b_i) / sum_i(reads_i)`
- `amf_cwm_bai_log_hellinger = sum_i(h_i * b_i) / sum_i(h_i)`
- `amf_mean_bai_log_present = mean_{i in present and with trait}(b_i)`
- `amf_prop_reads_strong_rhizophilic = sum_{i in strong_rhizo}(reads_i) / total`
- `amf_prop_reads_strong_edaphophilic = sum_{i in strong_edapho}(reads_i) / total`
- `amf_prop_reads_rhizophilic_total = sum_{i in (strong+moderate rhizo)}(reads_i) / total`
- `amf_prop_reads_edaphophilic_total = sum_{i in (strong+moderate edapho)}(reads_i) / total`
- `amf_bai_trait_coverage_reads = sum_{i with Kohout trait}(reads_i) / total`
- `amf_bai_trait_coverage_otus = (# present OTUs with Kohout trait) / (# present OTUs)`

Notes:

- Coverage/proportion metrics are bounded in `[0,1]`.
- Old guild-derived metrics are preserved (not removed).

## 4) Repeated-Split ML Pipeline (Current)

Primary evaluation is repeated train/test splits (default 10 repeats), with deterministic seeds.

Per experiment output directory:

- `Output_AMF_analysis_ML/Models/<experiment_id>/`

Key artifacts:

- `metrics_repeated_splits.json`
- `repeated_split_scores.csv`
- `test_predictions_repeated.csv`
- `permutation_importance_repeated.csv`
- `top10_features_repeated.png`
- `cv_scores_groupkfold.csv`
- `cv_summary_groupkfold.json`
- `model_bundle.joblib`

Aggregation script:

- `AMF_analysis_ML/scripts/aggregate_results.py`

Main summary outputs:

- `Output_AMF_analysis_ML/Tables/model_comparison_summary.csv`
- `Output_AMF_analysis_ML/Tables/best_models_by_response.csv`
- `figures_for_sharing/main/Figure3_model_performance_heatmap.png`

## 5) Current Model Target Set

Target columns are defined in:

- `AMF_analysis_ML/configs/config.json`

Current HPC target set is intentionally narrowed to the curated response list used in
the selected-response heatmap plus `amf_mean_bai_log_present` (and excludes
`amf_cwm_bai_log_hellinger`).

## 6) SHAP Workflow

SHAP is on-demand only (not auto-submitted in `submit_all.sh`):

- `AMF_analysis_ML/scripts/run_shap_on_demand.py`

Example:

```bash
python AMF_analysis_ML/scripts/run_shap_on_demand.py --experiment_id AMF_AMF__alpha__dark
```

## 7) HPC Run Commands

Submit full model array + aggregation:

```bash
bash AMF_analysis_ML/scripts/submit_all.sh
```

Optional dry-run design check:

```bash
python AMF_analysis_ML/scripts/dry_run_design.py
```

## 8) Figure Curation (Latest)

A curated heatmap style is being used:

- Negative values: grey
- Positive values: white to light sage ramp, capped at `0.50` on the colorbar

Latest selected-response heatmap file:

- `figures_for_sharing/main/Figure3_model_performance_heatmap.png`

Selected responses used in that curated figure:

- `AMF_AMF`
- `amf_cwm_bai_log_reads`
- `amf_log_prop_cultured`
- `amf_prop_reads_strong_rhizophilic`
- `amf_prop_reads_strong_edaphophilic`
- `nlfa_16_1w5`
- `plfa_s16_1w5`

Current main manuscript figures under `figures_for_sharing/main/`:

- `Figure1_global_sampling_footprint.png`
- `Figure2_predictor_response_relationships.png`
- `Figure3_model_performance_heatmap.png`
- `Figure4_shap_dependence_top3x4.png`

Current Figure 2 panels are manually curated to emphasize the plant-diversity story:

- `AMF diversity (Hill q=1)` vs `Species pool`
- `AMF diversity (Hill q=1)` vs `pH_KCl`
- `PLFA 16:1w5` vs `N_pct`
- `PLFA 16:1w5` vs `Species pool`
