# Final Analysis Verification

## Executive Summary

**Status: BLOCKING ISSUE for Phase 2.** The final C_100, LOSO, and LOCO analyses are complete and internally verified from saved manifests, held-out predictions, and task artifacts. No random forests were rerun and no HPC work was submitted. However, the planned S1/S2 ITS-preprocessing and exploratory AMF-q0 sensitivity fits are absent: all 1,080 new tasks are listed as missing. Therefore the requested cross-scenario sensitivity conclusions cannot be verified or represented as completed analysis. Under the requested stop rule, Methods revision is deferred.

The primary conclusion supported by the completed analyses is narrower: the pre-specified coverage-standardized ITS Hill-q1 / model-side zero-fill specification supports modest prediction of AMF Hill-q1 diversity, strongest for the `alpha__dark` predictor set under C_100 and LOSO. PLFA has modest predictive signal but no stable advantage for `alpha__dark`; NLFA is weak/inconsistent. This is predictive, not causal, evidence.

## Status Key

- **VERIFIED:** recalculated or checked directly from final saved artifacts.
- **VERIFIED WITH QUALIFICATION:** supported, with an important limitation stated below.
- **UNVERIFIED:** artifacts needed to test the claim are unavailable.
- **DISCREPANCY:** a stated or expected claim conflicts with saved outputs.
- **BLOCKING ISSUE:** prevents the requested Methods revision under the Phase 1 stop criterion.

## Analysis Provenance

| Analysis | Final source | Response(s) | Predictor sets | Metric | Status for manuscript |
| --- | --- | --- | --- | --- | --- |
| C_100 | `results/common_splits/manifest.json`; `results/common_split_reports/` | AMF Hill-q1, NLFA 16:1omega5, PLFA 16:1omega5 | all 8 | mean split-level held-out R2, SD and paired split differences | **VERIFIED**; primary |
| LOSO | `results/loso_shap/manifest.json`; `results/loso_shap/reports/` | same 3 | all 8 | pooled out-of-fold R2, RMSE, MAE | **VERIFIED**; supplemental site-level validation |
| LOCO | `results/loco_shap/manifest.json`; `results/loco_shap/reports/` | same 3 | all 8 | pooled held-out-continent R2, RMSE, MAE | **VERIFIED WITH QUALIFICATION**; supplemental geographic-transfer validation |
| C_100 held-out SHAP | `results/common_split_runs/C_100/`; `final_figures/main/Figure3_shap_dependence_panels.*` | same 3 | `alpha__dark` | aggregated held-out TreeSHAP attribution | **VERIFIED WITH QUALIFICATION** |
| LOSO held-out SHAP | `results/loso_shap/`; `final_figures/supplement/FigureS8_loso_held_out_shap_dependence_panels.*` | same 3 | `alpha__dark` | one held-out TreeSHAP explanation per eligible observation | **VERIFIED** |
| ITS sensitivity S0 | `results/its_sensitivity_models/reports/model_summary.csv` | 3 primary responses | 6 | mean held-out R2 over C_100 splits 001-020 | **VERIFIED WITH QUALIFICATION**; partial reference only |
| ITS sensitivity S1/S2 and AMF q0 | `results/its_sensitivity_models/task_manifest.csv`; `reports/missing_new_tasks.csv` | planned 4 responses | 6 | planned C_100 splits 001-020 | **UNVERIFIED / BLOCKING ISSUE**; no new fits completed |
| Historical analyses | `archive/` | varied | varied | varied | **Not appropriate** for current manuscript |

The current publication workflow explicitly identifies C_100 as primary and LOSO/LOCO as supplemental (`docs/publication_workflow.md`). Archived A/unpaired-10, B_10, legacy response grids, CLR-era results, and historical figures are superseded and must not be reported as final.

## Cohorts And Validation Design

### Cohorts

**VERIFIED.** `results/common_splits/manifest.json` records response-specific eligible cohorts of 78 AMF, 66 NLFA, and 69 PLFA observations. The LOSO and LOCO manifests reproduce the same cohort hashes. `D122N1` is excluded before every fit by `AMF_analysis_ML/src/data.py` because it lacks an ITS assay.

All eight predictor sets share the same eligible IDs within each response. C_100 has 100 saved response-specific 80:20 partitions; each predictor set for a response uses identical train/test membership. All 300 partitions were checked for disjoint train/test IDs, full cohort coverage, and no duplicate IDs.

### Outer validation

**VERIFIED.** C_100 contains 2,400 completed model tasks (3 responses x 8 predictor sets x 100 splits) and 35,200 held-out predictions. LOSO contains 1,704 completed tasks (78 + 66 + 69 one-observation folds, each for eight predictor sets). LOCO contains 144 completed tasks (3 responses x 8 predictor sets x six continents). Every LOSO and LOCO predictor-set/response combination supplies exactly one outer held-out prediction for every eligible observation.

The saved C_100, LOSO, and LOCO task artifacts match their supplied outer-fold IDs. No outer-test leakage was detected. In C_100 and LOSO, correlation filtering is fitted on outer-training predictors only. In LOCO, it is fitted separately inside each inner training/validation fold and again on the outer training/test split (`AMF_analysis_ML/src/loco.py`).

### LOCO geography

**VERIFIED WITH QUALIFICATION.** Curated continent assignments are recorded in `AMF_analysis_ML/configs/continent_assignments.csv`; the LOCO manifest hashes that source. Counts are:

| Response | Africa | Asia | Europe | North America | Oceania | South America |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AMF | 2 | 15 | 45 | 9 | 3 | 4 |
| NLFA | 1 | 10 | 44 | 6 | 3 | 2 |
| PLFA | 1 | 10 | 47 | 6 | 3 | 2 |

Continent-specific R2 is unstable or undefined as an interpretable quantity for the 1-4 observation folds (Africa, Oceania, and South America). The pooled LOCO metric remains the intended overall summary. LOCO is a geographic-transfer estimand, not an improved version of C_100; its R2 must not be compared numerically to C_100 mean split R2 as if they estimate the same quantity.

## Predictor Definitions And Preprocessing

**VERIFIED.** The environmental core is soil C, soil pH, Mehlich-3 P, Mehlich-3 K, human footprint, annual mean temperature, and annual precipitation. The ITS functional-group core is soil saprotroph, plant pathogen, and ectomycorrhizal fungal diversity. `baseline_only` comprises the environmental plus ITS core; `env_only` has the environmental core only. The remaining sets append the named plant-diversity metric to `baseline_only`:

| Set | Features beyond the baseline core |
| --- | --- |
| `env_only` | none; excludes the ITS core |
| `baseline_only` | none |
| `alpha` | alpha diversity |
| `dark` | dark diversity |
| `alpha__dark` | alpha diversity and dark diversity |
| `pool` | species pool |
| `completeness` | community completeness |
| `pool__completeness` | species pool and community completeness |

No response transformation, predictor scaling, CLR transform, or pseudocount transformation is applied in the final models. Primary ITS predictors are coverage-standardized iNEXT Hill-q1 estimates. Missing selected ITS predictor values are converted to 0.0 before remaining complete-case filtering. This is a modeling convention, not evidence of biological absence: such values can include zero focal-group reads, low-read exclusions, and estimates unavailable under the iNEXT eligibility rule. D122N1 is excluded as a truly unassayed sample.

Numeric predictors are filtered at absolute Pearson correlation greater than 0.8 using outer-training data. The final RF is a `RandomForestRegressor` in a scikit-learn pipeline. Randomized search uses 25 draws and shuffled five-fold K-fold CV, optimized on R2. The search ranges are: 250-1399 trees, maximum depth 3-19, minimum split 2-13, minimum leaf 1-7, and `max_features` in `sqrt`, 0.5, 0.8, or 1.0. The base seed is 42; C_100 split and task seeds are deterministic from that base. The pinned environment specifies Python 3.13, numpy 2.3, pandas 2.3, scipy 1.16, scikit-learn 1.7, joblib 1.5, and SHAP 0.49.1 (`environment.yml`).

**VERIFIED WITH QUALIFICATION:** for C_100 and LOSO, correlation filtering occurs once on the full outer-training data before the inner randomized-search folds. Thus outer-test performance is protected, but inner-CV tuning scores have seen the full outer-training predictor correlation structure and are mildly optimistic. This does not create outer-test leakage. LOCO performs the filter inside each inner continent-fold, so its inner selection better respects the inner boundaries.

## C_100 Performance

**VERIFIED.** Metrics were recalculated from every saved `test_predictions.csv` and exactly reproduced task `metrics.json`, the 24-row summary, and all 84 paired-comparison rows. The machine-readable subset is `manuscript_revision/01_final_results_verified.csv`.

| Response | `alpha__dark` mean held-out R2 (SD) | Alpha mean R2 | Interpretation |
| --- | ---: | ---: | --- |
| AMF Hill-q1 | 0.207608 (0.197053) | 0.157470 | modest positive primary performance |
| NLFA 16:1omega5 | -0.022602 (0.540878) | -0.043118 | no useful primary predictive performance |
| PLFA 16:1omega5 | 0.224879 (0.355884) | 0.210632 | modest positive primary performance |

For AMF, `alpha__dark` minus `alpha` has mean paired delta R2 = **+0.050138**, SD = **0.091906**, and favors `alpha__dark` in **80/100** matched partitions. These overlapping splits are repeated assessments of a fixed cohort, not 100 independent ecological replicates; no inferential test treating them as independent is appropriate.

## LOSO Performance

**VERIFIED.** Pooled out-of-fold R2, RMSE, and MAE were recalculated from saved one-time held-out predictions and reproduced `results/loso_shap/reports/oof_metrics_by_experiment.csv` exactly. The estimand is pooled predictions, not an average of undefined one-observation-fold R2 values.

| Response | `alpha__dark` pooled OOF R2 | Best LOSO set (R2) |
| --- | ---: | --- |
| AMF Hill-q1 | 0.278385 | `alpha__dark` (0.278385) |
| NLFA 16:1omega5 | 0.118217 | `alpha__dark` (0.118217) |
| PLFA 16:1omega5 | 0.267634 | `env_only` (0.288592) |

## LOCO Performance

**VERIFIED WITH QUALIFICATION.** Pooled held-out-continent metrics were recalculated from saved predictions and exactly reproduced `results/loco_shap/reports/oof_metrics_by_experiment.csv`.

| Response | `alpha__dark` pooled OOF R2 | Best LOCO set (R2) |
| --- | ---: | --- |
| AMF Hill-q1 | 0.280355 | `dark` (0.322123) |
| NLFA 16:1omega5 | 0.075061 | `alpha__dark` (0.075061) |
| PLFA 16:1omega5 | 0.216320 | `dark` (0.216924) |

AMF species-pool performance is 0.300867 for `pool` and 0.310565 for `pool__completeness`. LOCO tuning correctly uses leave-one-training-continent-out evaluation with the arithmetic mean of continent-level MSE, so each training continent has equal weight in hyperparameter selection. Note that `pooled_inner_mse` is a label for the same equal-continent mean, not an observation-weighted pooled MSE.

## Held-Out SHAP

**VERIFIED WITH QUALIFICATION.** Main Figure 3 uses C_100 held-out TreeSHAP from the three `alpha__dark` models; its points recur because outer test partitions overlap. Figure S8 uses LOSO held-out SHAP from the same predictor set, with exactly one explanation per eligible observation. Both figures are predictive-attribution summaries only (`docs/reports/figure3_shap_provenance.md`).

The qualitative rankings are consistent with the requested findings:

- AMF: alpha diversity ranks first, plant-pathogen ITS diversity second, dark diversity third, and soil pH fourth.
- NLFA: alpha diversity ranks first, plant-pathogen ITS diversity second, dark diversity third, and soil pH fourth; its prediction remains weak/inconsistent.
- PLFA: soil C ranks first, dark diversity second, precipitation third, and alpha diversity fifth.

For LOSO and LOCO, SHAP additivity was checked during task execution and LOSO preserves expected values and feature maps. C_100 SHAP artifacts have correct row counts/IDs and a one-to-one numeric feature mapping, but do not preserve SHAP expected values or a feature map and cannot now be independently subjected to an additivity check. C_100 SHAP may also have been regenerated by refitting completed tasks without binding explanations to the saved predictions. This is a provenance limitation, not evidence of an incorrect figure. Figure panels intentionally force alpha and dark diversity into the display, so their panel order is not a feature-importance ranking; notably, PLFA alpha is rank five.

## ITS And Response Sensitivity Analyses

**BLOCKING ISSUE.** The S0/S1/S2 workflow was designed for C_100 splits 001-020 and six predictor sets. S0 reuses the current coverage-standardized iNEXT Hill-q1 predictors with model-side zero-fill; S1 is raw all-read ITS functional-group Hill-q1; S2 is raw all-read ITS functional-group richness (q0). The planned exploratory AMF q0 response is observed VT richness and is explicitly depth-sensitive.

The repository contains 1,080 planned new tasks and exactly 1,080 missing tasks. No S1, S2, or AMF-q0 new model artifacts or completion markers exist. `results/its_sensitivity_models/reports/model_summary.csv` contains only 18 reused S0 rows: the three primary responses, six predictor sets, and first 20 C_100 splits. Those partial S0 results cannot test the sensitivity claims and must not replace full C_100.

S0 versus S1/S2 would not isolate imputation: they also differ in diversity estimator, coverage standardization, and read-depth handling. The raw-input audit properly distinguishes observed zero group reads from missing ITS records, but the final model convention does not preserve that distinction for unavailable coverage-standardized estimates. Exploratory raw AMF q0 must remain separate from the primary AMF Hill-q1 response; its matched-cohort correlation with AMF read depth is Spearman 0.7141.

## Remaining Methodological Concerns

| Status | Finding | Consequence / recommendation |
| --- | --- | --- |
| **BLOCKING ISSUE** | S1/S2 and AMF-q0 sensitivity fits are absent. | Do not state their expected conclusions. Complete them or remove/reframe the sensitivity claims before Methods revision. |
| **VERIFIED WITH QUALIFICATION** | Final selected ITS values missing under the iNEXT process are zero-filled. | State this explicitly; do not call missing estimates confirmed biological zeros. |
| **VERIFIED WITH QUALIFICATION** | C_100/LOSO correlation filter is applied before inner CV. | Report outer-test protection; do not present inner `best_cv_r2` as fully nested unbiased performance. |
| **VERIFIED WITH QUALIFICATION** | C_100 SHAP has no saved additivity primitive/feature map. | Describe Figure 3 as checked held-out attribution, but avoid claims of a fully reproducible additivity audit. |
| **UNVERIFIED** | Existing Moran's I appears only in archived legacy material. | Remove or regenerate the manuscript spatial-diagnostics paragraph; do not retain legacy Moran's I automatically. |
| **VERIFIED WITH QUALIFICATION** | `results/` and merged metadata are ignored from Git. | Preserve/archive the checked local artifacts with the submission package; a clean checkout alone cannot recreate the audit. |

No incorrect sample joins, duplicate outer observations, response transformations, predictor-set cohort mismatches, outer train/test ID mismatches, or metric-calculation errors were detected in the final C_100/LOSO/LOCO artifacts. The historical unpaired-split problem is superseded by the final matched C_100 partitions.

## Recommended Manuscript Interpretation

The supported primary statement is that, under the declared S0 ITS preprocessing and zero-fill convention, alpha plus dark diversity provided modest predictive information for AMF Hill-q1 diversity and was strongest under matched C_100 splits and LOSO. PLFA showed modest prediction but no stable predictor-set winner across validation designs. NLFA was not predictively useful in the primary C_100 analysis, despite weakly positive pooled LOSO/LOCO results. Geographic-transfer evidence should be confined to pooled LOCO performance and described as uneven because of highly imbalanced continents. SHAP identifies features used by fitted predictors, not causal or independent ecological effects.

## Questions Requiring Resolution Before Submission

1. Should the missing S1/S2 and exploratory AMF-q0 fits be completed, or should all claims that rely on cross-scenario ITS/response sensitivity be removed from the manuscript?
2. Does the manuscript currently report Moran's I? If so, provide its source or remove/regenerate it using a declared final-model residual definition.
3. Should collaborators accept the S0 zero-fill convention for iNEXT-unavailable ITS group diversity estimates, or require an additional completed sensitivity analysis that treats these cases differently?
4. Where is the current manuscript DOCX? `manuscript_complete_submission(2).docx` and no other DOCX were found in this repository, so no safe manuscript copy or Methods edit was possible.
