# Publication Workflow

The publication analysis uses the primary C_100 common-split workflow and two supplemental validation designs.

## Preprocessing

- Rebuild metadata with `bash scripts/repro/run_local_prep.sh`.
- The primary specification uses coverage-standardized iNEXT Hill q1 for AMF and ITS functional groups.
- Missing selected ITS functional-group predictors are filled with zero during model preparation.
- `D122N1` is excluded from all model cohorts.

## Analyses

| Design | Role | Primary output |
| --- | --- | --- |
| C_100 | Main performance analysis | Mean held-out R2 across 100 paired 80:20 splits |
| LOSO | Supplemental site robustness | Pooled out-of-fold R2 |
| LOCO | Supplemental geographic-transfer robustness | Pooled out-of-fold R2 |

Historical A/unpaired-10, B_10, and ITS q0/q1 sensitivity material is archived under `archive/` and is not part of the current publication workflow.

## Figures

- Figure 1: `final_figures/main/Figure1_sampling_and_predictors.*`
- Figure 2: C_100 R2, `final_figures/main/Figure2_model_heatmap.*`
- Figure 3: C_100 held-out SHAP, `final_figures/main/Figure3_shap_dependence_panels.*`
- Figure S6: LOSO pooled OOF R2, `final_figures/supplement/FigureS6_loso_pooled_oof_r2.*`
- Figure S7: LOCO pooled OOF R2, `final_figures/supplement/FigureS7_loco_pooled_oof_r2.*`
- Figure S8: LOSO held-out SHAP, `final_figures/supplement/FigureS8_loso_held_out_shap_dependence_panels.*`
- Table S1: C_100 model predictors and mean R2 with split-level SD, `final_figures/supplement/TableS1_model_summary.csv`

Run `conda run -n amf-darkdivnet python scripts/figures/generate_publication_figures.py` after validated report tables are available.
