# Dataset Summary (Output_AMF_Metadata)

## Files Inspected
- `Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv`
- `Output_AMF_Metadata/QA_report.md`
- `Output_AMF_Metadata/Validation/validation_summary.csv`
- `Output_AMF_Metadata/Validation/validation_report.md`

## Core Counts
- Number of samples (rows in merged metadata): **99**
- Number of unique `site.id` values: **99**
- Number of region codes (`region` unique): **99**

`site.id` remains available in the merged metadata, but it is no longer a required grouping field in the current ML pipeline.

Note on regions:
- The `region` field contains site-like codes (e.g., `D009`, `D010`), and appears one-to-one with rows in this dataset snapshot.
- Whether these represent higher-level ecological/geographic regions is not inferable from the inspected files.
- [TBD - requires confirmation]

## Geographic Fields Present
- `lat`: present, 99 non-missing
- `lon`: present, 99 non-missing
- `region`: present, 99 non-missing

## Environmental Variables Used by ML Pipeline
From `AMF_analysis_ML/configs/config.json` and column-selection outputs:

Soil/climate predictors:
- `C_pct`
- `pH_KCl`
- `P_Mehlich3_mg_100g`
- `K_Mehlich3_mg_100g`
- `hfp.300`
- `bio1now.100`
- `bio12now.100`

Microbiome functional predictors:
- `ITS_soil_saprotroph`
- `ITS_plant_pathogen`
- `ITS_ectomycorrhizal`

Diversity covariates (predictor-set dependent):
- `alpha`, `dark`, `pool`, `compl`

## AMF Metrics Included

### Modeled response variables
- `amf_prop_reads_strong_rhizophilic`
- `amf_prop_reads_strong_edaphophilic`
- `plfa_s16_1w5`
- `nlfa_16_1w5`
- `AMF_AMF`
- `amf_cwm_bai_log_reads`
- `amf_prop_reads_cultured`
- `amf_log_prop_cultured`

### Additional AMF-related columns present in merged metadata
Detected `AMF_`/`amf_` prefixed fields include (not exhaustive functional grouping):
- `AMF_AMF`, `amf_total_reads`, `amf_richness_vt`, `amf_shannon`
- `amf_prop_rhizophilic_abund`, `amf_ruderality_logratio_abund`
- `amf_log_prop_cultured`, `amf_prop_reads_cultured`
- `amf_log_prop_ancestral`, `amf_log_prop_edaphophilic`, `amf_log_prop_rhizophilic`
- `amf_bai_trait_coverage_reads`, `amf_bai_trait_coverage_otus`, `amf_mean_bai_log_present`
- `amf_cwm_bai_log_reads`, `amf_cwm_bai_log_hellinger`
- `amf_prop_reads_strong_rhizophilic`, `amf_prop_reads_strong_edaphophilic`
- `amf_prop_reads_rhizophilic_total`, `amf_prop_reads_edaphophilic_total`
- `amf_nlfa_plfa_logratio`

## Coverage / Missingness Notes (from validation artifacts)
- Base metadata rows preserved: 99 -> 99.
- OTU match coverage: 89 samples.
- Lipid match coverage: 69 samples.
- Both OTU and lipid present: 62 samples.
- Example target missingness reported:
  - `plfa_s16_1w5`: 30 missing
  - `nlfa_16_1w5`: 33 missing
