# Analysis Pipeline Notes

The active analysis pipeline uses C_100 as primary validation, with LOSO and LOCO as supplemental validation designs.

- Metadata output: `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv`
- Primary model design: C_100 common 80:20 splits under `results/common_splits/`
- Primary C_100 reports: `results/common_split_reports/summary_C100.csv`
- Supplemental validation: `results/loso_shap/` and `results/loco_shap/`
- Collaborator figures: `final_figures/main/` and `final_figures/supplement/`

The primary preprocessing is coverage-standardized iNEXT q1 for AMF and ITS functional groups. Missing selected ITS functional-group predictors are zero-filled in `AMF_analysis_ML/src/data.py`; D122N1 is excluded before modeling.

Historical A/unpaired-10, B_10, ITS sensitivity, and CLR/no-CLR comparisons are retained under `archive/`.
