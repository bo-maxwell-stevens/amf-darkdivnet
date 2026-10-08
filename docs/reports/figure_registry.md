# Figure and Table Registry

## Scope Scanned
- `final_figures/main`
- `final_figures/supplement`
- `final_figures/interactions`
- `final_figures/responses`
- `final_figures/descriptive`
- `Output_AMF_analysis_ML/Tables`

## Inventory Notes
- Shareable figures are centralized under `final_figures/`.
- Regenerated tables and reports for the ML workflow live under `Output_AMF_analysis_ML/Tables`.

## Figure Entries

| Figure name | Source script (if identifiable) | Input data | Output file path |
|---|---|---|---|
| Mean held-out R2 heatmap across response x predictor sets | `scripts/figures/generate_manuscript_figures.py` using `src.plotting.plot_r2_heatmap` | `results/common_split_reports/summary_B_10_and_C_100.csv`, filtered to `analysis_set=C_100` | `final_figures/main/Figure2_model_heatmap.png` and `.svg` (all eight predictor sets for `AMF_AMF`, `nlfa_16_1w5`, and `plfa_s16_1w5`; cell labels show mean held-out R2 and split-level SD across 100 common 80:20 partitions; outlined cells have the highest mean R2 within response. All predictor sets use identical held-out partitions within a response. SD describes split-to-split variability, not a confidence interval.) |
| Main 3 x 3 atlas of quartile-binned plant/response maps with response scatterplots and Spearman rank associations | `scripts/figures/generate_manuscript_figures.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` | `final_figures/main/Figure1_sampling_and_predictors.png` |
| Main SHAP dependence grid (best A/unpaired-10 model per response) | `scripts/figures/generate_manuscript_figures.py` | merged metadata + archived/current `Output_AMF_analysis_ML/Models/<experiment_id>/model_bundle.joblib` | `final_figures/main/Figure3_shap_dependence_panels.png` and `.svg` (full-cohort SHAP explanation of archived A/unpaired-10 final bundles, not C_100 or held-out SHAP; C_100 saved no fitted estimators or SHAP arrays.) |
| SHAP spatial decomposition panels (on-demand/r2-filtered set) | `AMF_analysis_ML/scripts/run_shap_on_demand.py` and `scripts/figures/regenerate_shap_outputs.py` (core function in `AMF_analysis_ML/src/shap_utils.py`) | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` + `Output_AMF_analysis_ML/Models/<experiment_id>/model_bundle.joblib` | `final_figures/interactions/<response>/shap_spatial_decomposition_<experiment_id>.png` |
| SHAP feature-importance tables (paired with SHAP figures) | `AMF_analysis_ML/scripts/run_shap_on_demand.py` and `scripts/figures/regenerate_shap_outputs.py` | SHAP output from trained model decomposition | `Output_AMF_analysis_ML/Tables/SHAP_OnDemand/shap_importance_<experiment_id>.csv` |
| Normalized SHAP heatmap matrix (data table) | `scripts/figures/regenerate_shap_outputs.py` | same as above | `Output_AMF_analysis_ML/Tables/SHAP_OnDemand/shap_importance_heatmap_normalized.csv` |
| Top-4 best model note for panel selection | `scripts/figures/regenerate_shap_outputs.py` | `Output_AMF_analysis_ML/Tables/model_comparison_summary.csv` | `Output_AMF_analysis_ML/Tables/SHAP_OnDemand/top4_models_for_panels.csv` |
| Supplementary high-correlation predictor pair grid | `scripts/figures/generate_supplemental_correlation_figure.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` (selected predictor columns filtered to pairwise `R² > 0.20`) | `final_figures/supplement/FigureS1_predictor_correlations.png` and `.svg` |
| Supplementary response correlation matrix figure | `scripts/figures/generate_supplemental_correlation_figure.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` + AMF Hill-q1 diversity / lipid response subset (upper triangle shows `R²`, lower triangle shows scatterplots) | `final_figures/supplement/FigureS2_response_correlations.png` and `.svg` |
| Supplementary dark-diversity model heatmap | `scripts/figures/generate_manuscript_figures.py` using `src.plotting.plot_r2_heatmap` | `Output_AMF_analysis_ML/Tables/model_comparison_summary.csv` | `final_figures/supplement/FigureS3_dark_model_heatmap.png` and `.svg` (response order: `AMF_AMF`, `nlfa_16_1w5`, `plfa_s16_1w5`) |
| Supplementary SHAP-by-response heatmap | `scripts/figures/generate_manuscript_figures.py` | `Output_AMF_analysis_ML/Tables/SHAP_OnDemand/shap_importance_<experiment_id>.csv` filtered to `AMF_AMF`, `plfa_s16_1w5`, and `nlfa_16_1w5` | `final_figures/supplement/FigureS4_shap_importance_by_response.png` and `.svg` |
| Supplementary nonparametric response-association diagram | `scripts/figures/generate_supplemental_correlation_figure.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` response trio (`AMF_AMF`, `plfa_s16_1w5`, `nlfa_16_1w5`) with pairwise-complete observations | `final_figures/supplement/FigureS5_response_association_network.png` and `.svg` |
| Supplementary AMF-diversity versus biomass-proxy scatterplots | `scripts/figures/generate_supplemental_correlation_figure.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` pairwise-complete values for `AMF_AMF` vs `plfa_s16_1w5` and `AMF_AMF` vs `nlfa_16_1w5` | `final_figures/supplement/FigureS6_amf_biomass_proxy_scatterplots.png` and `.svg` |
| Supplementary AMF diversity and biomass corrgram | `scripts/figures/generate_supplemental_correlation_figure.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` response trio (`AMF_AMF`, `plfa_s16_1w5`, `nlfa_16_1w5`); diagonal distributions, lower-triangle scatterplots, upper-triangle `R²` | `final_figures/supplement/FigureS10_response_corrgram.png` and `.svg` |
| Residual spatial autocorrelation table | `scripts/figures/generate_spatial_supplement_figures.py` | held-out residuals from `Output_AMF_analysis_ML/Models/<experiment_id>/test_predictions_repeated.csv` plus site coordinates | `Output_AMF_analysis_ML/Tables/spatial_residual_diagnostics.csv` |
| Per-response top-10 permutation plots | `scripts/figures/refresh_feature_importance_outputs.py` | `Output_AMF_analysis_ML/Models/<experiment_id>/permutation_importance_repeated.csv` | `final_figures/responses/<response>/top_features_<experiment_id>.png` for all 24 current response x predictor-set experiments |
| Descriptive predictor-response Pearson corrgram | `scripts/figures/generate_supplemental_correlation_figure.py` | `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv` (shareable predictor + response subset; excludes BAI, edaphophilic, rhizophilic, and culturability variables) | `final_figures/descriptive/correlations/predictor_response_correlations.png` |

## Table Entries

| Table name | Source script (if identifiable) | Input data | Output file path |
|---|---|---|---|
| Model comparison summary | `AMF_analysis_ML/scripts/aggregate_results.py` | per-experiment model outputs (`metrics_repeated_splits.json`, `cv_summary.json`) | `Output_AMF_analysis_ML/Tables/model_comparison_summary.csv` |
| Model comparison key metrics | `AMF_analysis_ML/scripts/aggregate_results.py` | `model_comparison_summary.csv` | `Output_AMF_analysis_ML/Tables/model_comparison_key_metrics.csv` |
| Best models by response | `AMF_analysis_ML/scripts/aggregate_results.py` | `model_comparison_summary.csv` | `Output_AMF_analysis_ML/Tables/best_models_by_response.csv` |
| Predictor columns by experiment | `AMF_analysis_ML/scripts/aggregate_results.py` | merged metadata + predictor-set resolver | `Output_AMF_analysis_ML/Tables/model_predictors_by_experiment.csv` |
| Dry-run response/predictor counts | `AMF_analysis_ML/scripts/dry_run_design.py` and `AMF_analysis_ML/scripts/aggregate_results.py` | merged metadata | `Output_AMF_analysis_ML/Tables/dry_run_response_predictor_counts.csv` |
| Column selection report | `AMF_analysis_ML/scripts/aggregate_results.py` | merged metadata + column resolver | `Output_AMF_analysis_ML/Tables/column_selection_report.md` |
| Top-30 repeated permutation features per experiment (n=24 refreshed figures) | `AMF_analysis_ML/scripts/run_model.py` (also refresh via `scripts/figures/refresh_feature_importance_outputs.py`) | `Output_AMF_analysis_ML/Models/<experiment_id>/permutation_importance_repeated.csv` | `Output_AMF_analysis_ML/Tables/top_features_repeated_<experiment_id>.csv` |
