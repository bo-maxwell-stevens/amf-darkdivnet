# Publication Figure Registry

## Main Figures

| Figure | Validation design | Source | Output |
| --- | --- | --- | --- |
| Figure 1 | Descriptive | merged metadata and Natural Earth boundaries | `final_figures/main/Figure1_sampling_and_predictors.*` |
| Figure 2 | C_100 primary | `results/common_split_reports/summary_C100.csv` | `final_figures/main/Figure2_model_heatmap.*` |
| Figure 3 | C_100 held-out SHAP | saved C_100 held-out SHAP artifacts | `final_figures/main/Figure3_shap_dependence_panels.*` |

Figure 2 cells are mean held-out R2 across 100 saved, paired 80:20 partitions. They are not pooled OOF metrics and have no confidence-interval interpretation.

Figure 3 pools held-out SHAP contributions from C_100 refits. Sites recur because the 100 held-out partitions overlap.

## Supplementary Figures

| Figure | Validation design | Source | Output |
| --- | --- | --- | --- |
| Figure S1 | Descriptive | predictor correlations | `final_figures/supplement/FigureS1_predictor_correlations.*` |
| Figure S2 | Descriptive | response correlations | `final_figures/supplement/FigureS2_response_correlations.*` |
| Figure S3 | Descriptive | response association network | `final_figures/supplement/FigureS3_response_association_network.*` |
| Figure S4 | Descriptive | AMF diversity and biomass scatterplots | `final_figures/supplement/FigureS4_amf_biomass_proxy_scatterplots.*` |
| Figure S5 | Descriptive | response corrgram | `final_figures/supplement/FigureS5_response_corrgram.*` |
| Figure S6 | LOSO | `results/loso_shap/reports/oof_metrics_by_experiment.csv` | `final_figures/supplement/FigureS6_loso_pooled_oof_r2.*` |
| Figure S7 | LOCO | `results/loco_shap/reports/oof_metrics_by_experiment.csv` | `final_figures/supplement/FigureS7_loco_pooled_oof_r2.*` |
| Figure S8 | LOSO held-out SHAP | saved LOSO held-out features and SHAP | `final_figures/supplement/FigureS8_loso_held_out_shap_dependence_panels.*` |

Figures S6 and S7 show pooled OOF R2, with each site predicted once by its relevant held-out model. They are not mean fold-level R2 values.

## Table

| Table | Source | Output |
| --- | --- | --- |
| Table S1 | C_100 summary plus resolved predictor columns | `final_figures/supplement/TableS1_model_summary.csv` |

## Archive

Superseded A/unpaired-10 figures, preliminary validation figures, spatial SHAP figures, permutation figures, and historical supplement assets are retained under `archive/figures/`. They are not part of the publication sequence.
