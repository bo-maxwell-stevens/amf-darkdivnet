# Figure and Table Registry

## Scope Scanned
- `figures_for_sharing/main`
- `figures_for_sharing/supplement`
- `figures_for_sharing/responses`
- `figures_for_sharing/interactions`
- `figures_for_sharing/descriptive`
- `Output_AMF_analysis_ML/Tables`

## Inventory Counts (current snapshot)
- Shareable figures are now centralized under `figures_for_sharing/`.
- Table/report files in `Output_AMF_analysis_ML/Tables`: 69 (68 CSV + 1 MD)

## Figure Entries

| Figure name | Source script (if identifiable) | Input data | Output file path |
|---|---|---|---|
| Repeated-split top-10 permutation feature bars (per experiment, n=63) | `AMF_analysis_ML/scripts/run_model.py` (also refresh via `scripts/figures/refresh_feature_importance_outputs.py`) | `Output_AMF_analysis_ML/Models/<experiment_id>/permutation_importance_repeated.csv` | `figures_for_sharing/responses/<response>/top10_features_repeated_<experiment_id>.png` |
| Test R2 heatmap across response x predictor sets | `AMF_analysis_ML/scripts/aggregate_results.py` | `Output_AMF_analysis_ML/Tables/model_comparison_summary.csv` | `figures_for_sharing/main/Figure3_model_performance_heatmap_purple_white_grey.png` (excludes `amf_prop_reads_cultured` and separates `baseline_only` as its own bordered block) |
| Main map atlas of biodiversity metrics and key non-diversity predictors | `scripts/figures/generate_manuscript_figures.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` + SHAP importance tables for best overall models | `figures_for_sharing/main/Figure1_global_sampling_footprint.png` |
| Main predictor-response correlation panels | `scripts/figures/generate_manuscript_figures.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` + best overall model list | `figures_for_sharing/main/Figure2_predictor_response_relationships.png` |
| Main SHAP dependence grid (top four models; top two non-pool predictors plus pool and completeness) | `scripts/figures/generate_manuscript_figures.py` | merged metadata + `Output_AMF_analysis_ML/Models/<experiment_id>/model_bundle.joblib` | `figures_for_sharing/main/Figure5_shap_dependence_top3x4.png` |
| SHAP spatial decomposition panels (on-demand/r2-filtered set) | `AMF_analysis_ML/scripts/run_shap_on_demand.py` and `scripts/figures/regenerate_shap_outputs.py` (core function in `AMF_analysis_ML/src/shap_utils.py`) | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` + `Output_AMF_analysis_ML/Models/<experiment_id>/model_bundle.joblib` | `figures_for_sharing/interactions/<response>/shap_spatial_decomposition_<experiment_id>.png` |
| SHAP feature-importance tables (paired with SHAP figures) | `AMF_analysis_ML/scripts/run_shap_on_demand.py` and `scripts/figures/regenerate_shap_outputs.py` | SHAP output from trained model decomposition | `Output_AMF_analysis_ML/Tables/SHAP_OnDemand/shap_importance_<experiment_id>.csv` |
| SHAP importance heatmap for models with `test_r2_mean > 0.1` | `scripts/figures/regenerate_shap_outputs.py` | `Output_AMF_analysis_ML/Tables/model_comparison_summary.csv` + `Output_AMF_analysis_ML/Tables/SHAP_OnDemand/shap_importance_<experiment_id>.csv` | `figures_for_sharing/descriptive/shap_importance_heatmap_r2_gt_0p1.png` |
| Normalized SHAP heatmap matrix (data table) | `scripts/figures/regenerate_shap_outputs.py` | same as above | `Output_AMF_analysis_ML/Tables/SHAP_OnDemand/shap_importance_heatmap_r2_gt_0p1_normalized.csv` |
| Top-4 best model note for panel selection | `scripts/figures/regenerate_shap_outputs.py` | `Output_AMF_analysis_ML/Tables/model_comparison_summary.csv` | `Output_AMF_analysis_ML/Tables/SHAP_OnDemand/top4_models_for_panels.csv` |
| Supplementary predictor correlation matrix figure | `scripts/figures/generate_supplemental_correlation_figure.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` (selected predictor columns) | `figures_for_sharing/supplement/FigureS1_predictor_correlation_matrix_scatter_r2.png` |
| Supplementary response correlation matrix figure | `scripts/figures/generate_supplemental_correlation_figure.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` + active response list | `figures_for_sharing/supplement/FigureS2_response_correlation_matrix_scatter_r2.png` |
| Supplementary continent grouping and site distribution for leave-one-continent-out CV | `scripts/figures/generate_spatial_supplement_figures.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` | `figures_for_sharing/supplement/FigureS3_spatial_blocks_and_site_distribution.png` |
| Supplementary residual spatial autocorrelation summary | `scripts/figures/generate_spatial_supplement_figures.py` | `Output_AMF_analysis_ML/Tables/spatial_residual_diagnostics.csv` | `figures_for_sharing/supplement/FigureS4_residual_spatial_autocorrelation.png` |
| Supplementary leave-one-continent-out validation comparison | `scripts/figures/generate_spatial_supplement_figures.py` | `Output_AMF_analysis_ML/Tables/spatial_block_cv_summary.csv` | `figures_for_sharing/supplement/FigureS5_spatial_block_cv_comparison.png` |
| Supplementary SHAP-by-response heatmap | `scripts/figures/generate_manuscript_figures.py` | `Output_AMF_analysis_ML/Tables/SHAP_OnDemand/shap_importance_<experiment_id>.csv` | `figures_for_sharing/supplement/FigureS6_shap_importance_by_response_r2_gt_0p1.png` |
| Descriptive predictor-response correlation atlas | `scripts/figures/generate_supplemental_correlation_figure.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` | `figures_for_sharing/descriptive/correlations/predictor_response_correlation_atlas.png` |

## Table Entries

| Table name | Source script (if identifiable) | Input data | Output file path |
|---|---|---|---|
| Model comparison summary | `AMF_analysis_ML/scripts/aggregate_results.py` | per-experiment model outputs (`metrics_repeated_splits.json`, `cv_summary_groupkfold.json`) | `Output_AMF_analysis_ML/Tables/model_comparison_summary.csv` |
| Model comparison key metrics | `AMF_analysis_ML/scripts/aggregate_results.py` | `model_comparison_summary.csv` | `Output_AMF_analysis_ML/Tables/model_comparison_key_metrics.csv` |
| Best models by response | `AMF_analysis_ML/scripts/aggregate_results.py` | `model_comparison_summary.csv` | `Output_AMF_analysis_ML/Tables/best_models_by_response.csv` |
| Predictor columns by experiment | `AMF_analysis_ML/scripts/aggregate_results.py` | merged metadata + predictor-set resolver | `Output_AMF_analysis_ML/Tables/model_predictors_by_experiment.csv` |
| Dry-run response/predictor counts | `AMF_analysis_ML/scripts/dry_run_design.py` and `AMF_analysis_ML/scripts/aggregate_results.py` | merged metadata | `Output_AMF_analysis_ML/Tables/dry_run_response_predictor_counts.csv` |
| Column selection report | `AMF_analysis_ML/scripts/aggregate_results.py` | merged metadata + column resolver | `Output_AMF_analysis_ML/Tables/column_selection_report.md` |
| Top-30 repeated permutation features per experiment (n=63) | `AMF_analysis_ML/scripts/run_model.py` (also refresh via `scripts/figures/refresh_feature_importance_outputs.py`) | `Output_AMF_analysis_ML/Models/<experiment_id>/permutation_importance_repeated.csv` | `Output_AMF_analysis_ML/Tables/top_features_repeated_<experiment_id>.csv` |
