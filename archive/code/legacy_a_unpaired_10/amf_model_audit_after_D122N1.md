# AMF Random Forest Audit After D122N1 Exclusion

## Scope

This audit is diagnostic only. It did not modify primary model code, primary output directories, manuscript files, figure files, or committed outputs. Diagnostic scripts and results are under `diagnostics/`; generated result files are in `diagnostics/amf_audit_output/`.

## Executive conclusion

**Overall pipeline integrity: CONCERN.** Excluding `D122N1` from ITS-based AMF analyses is methodologically correct, and no other response-bearing sample lacks a raw ITS record. However, the primary predictor-set comparison is not a paired comparison: each experiment gets different outer holdout partitions because the split seed is based on `experiment_id`. The post-exclusion AMF ranking is therefore not sufficient by itself to establish that alpha + dark is superior to pool + completeness.

The shared-split 100-repeat sensitivity diagnostic supports alpha + dark, but it reuses fixed parameters from the current models and is not a replacement for fully nested, common-split primary model comparison. Manuscript revision should wait until the paired-comparison design decision is resolved.

## 1. Dataset lineage and missingness

The raw ITS table has 139 samples and 26,285 features. iNEXT functional-group diversity is generated per group and per sample, then merged with AMF and other metadata. The merged metadata has 99 rows. The current model loader removes normalized ID `d122n1`, leaving 98 rows before response filtering.

| Response | Raw nonmissing response | Final model n | Response-bearing samples lacking raw ITS record |
| --- | ---: | ---: | --- |
| AMF diversity | 79 | 78 | None after excluding `D122N1` |
| PLFA 16:1w5 | 69 | 69 | None |
| NLFA 16:1w5 | 66 | 66 | None |

All eight configured candidate models within each response use the same final rows. `D122N1` has AMF diversity 6.817145, missing PLFA/NLFA, no raw ITS row, and missing values for each modeled ITS predictor. The current loader excludes it before target selection for every experiment, including environment-only models. Thus it is absent consistently from every current AMF comparison.

Current remaining ITS zero-fills are not absent raw ITS records:

| Response | Group | Missing values | No group reads | <100 group reads |
| --- | --- | ---: | ---: | ---: |
| AMF | Soil saprotroph | 3 | 0 | 3 |
| AMF | Plant pathogen | 18 | 0 | 18 |
| AMF | Ectomycorrhizal | 39 | 8 | 31 |
| PLFA | Soil saprotroph | 5 | 0 | 5 |
| PLFA | Plant pathogen | 23 | 0 | 23 |
| PLFA | Ectomycorrhizal | 32 | 8 | 24 |
| NLFA | Soil saprotroph | 5 | 0 | 5 |
| NLFA | Plant pathogen | 21 | 0 | 21 |
| NLFA | Ectomycorrhizal | 32 | 8 | 24 |

There are no current `<=1`-functional-unit, absent-raw-record, or unclassified missing ITS cases among the modeled response rows. The iNEXT procedure omits group/sample estimates when the group has no reads, fewer than 100 group-specific reads, or at most one observed functional unit; the current grouped counts contain only the first two categories. These values are zero-filled before modeling. This is a substantive modeling assumption, not statistical imputation: it is defensible for no group reads, but less directly interpretable for below-threshold group estimates. It should be stated precisely in methods.

Exact sample IDs and category assignments are in the data-lineage findings used to produce `diagnostics/amf_audit_output/`; the raw-to-iNEXT logic is `scripts/prep/iNEXT_split_communities_amf_its.R:112-160, 226-240`, and zero-fill is `AMF_analysis_ML/src/data.py:193-200`.

## 2. Pipeline integrity findings

### Passes

- Current scalar ITS Hill-diversity predictors receive no CLR or pseudocount transformation.
- Target filtering, D122 exclusion, and non-ITS complete-case filtering are explicit.
- Outer-test correlation pruning is train-only: each outer train matrix determines dropped columns, which are then removed from its test matrix.
- Hyperparameter tuning occurs within the outer training partition; held-out outer-test labels are not passed to tuning.
- Randomness is deterministic and recorded for each repeat.
- Current submitted outputs are no-CLR and not smoke tests.

### Concerns

- **Primary candidate models use different outer splits.** `_stable_repeat_seed()` hashes `experiment_id`, so `AMF_AMF__alpha__dark` and `AMF_AMF__pool__completeness` receive different 10 holdout partitions. Mean R2 differences are therefore not paired predictor-set contrasts. (`AMF_analysis_ML/src/model.py:94-97, 231-234`.)
- **Inner-CV correlation-selection leakage.** Correlation pruning is fit on all outer-training rows before `RandomizedSearchCV`; inner validation rows contribute to that feature filter. Outer test estimates remain protected, but inner `best_cv_r2` is optimistic. (`AMF_analysis_ML/src/model.py:241-255`.)
- **Final CV is descriptive, not independent validation.** Final parameters and correlation pruning use all rows before K-fold scores are calculated. (`AMF_analysis_ML/src/model.py:334-368`.)
- **Zero-fill semantics remain a modeling assumption.** The 78-row analysis no longer turns absent sequencing into zero, but it does turn below-threshold group estimates into zero.
- **Provenance is incomplete.** Standard artifacts do not record an input checksum, Git revision, full command, or config snapshot; direct smoke runs can overwrite standard artifact paths. The Slurm full-workflow path reduces this risk by cleaning output first.
- **Spatial dependence is not controlled in the primary resampling scheme.** This is not a demonstrated failure, but ordinary shuffled splits can be optimistic if nearby observations are similar.

## 3. Why removing D122N1 changed AMF results

`D122N1` is not a response outlier: its AMF response percentile is 0.392 and response z-score is -0.516. It was in the held-out set in 24 of 100 shared diagnostic splits. When held out, all candidate models overpredicted it on average (actual minus prediction): alpha -1.86, alpha + dark -3.38, dark -4.52, pool -4.15, completeness -3.28, and pool + completeness -4.06.

The matched first-10-split analysis used the same original 79-row partitions, then removed D122 while preserving other assignments. With fixed current hyperparameters:

| Model | Include minus matched-exclude mean R2 | Include minus matched-exclude mean RMSE |
| --- | ---: | ---: |
| Alpha + dark | +0.0086 | -0.0405 |
| Pool + completeness | +0.0217 | -0.0582 |

On those matched partitions, removing D122 slightly worsened rather than improved performance. In contrast, changing from matched partitions to regenerated 78-row partitions produced much larger split-to-split R2 variation: SD 0.328 for alpha + dark and 0.404 for pool + completeness.

**Conclusion:** the large apparent improvement and ranking change are primarily a **resampling effect**, not direct evidence that removing an influential difficult observation improved prediction. D122 is unusual in that it has no raw ITS record and is correctly excluded, but the diagnostic does not support describing it as a uniquely influential AMF response outlier.

The exact historical no-CLR primary split artifacts were not retained, so this is a reproducible matched diagnostic rather than a byte-for-byte replay of historical tuned runs. Its fixed-parameter protocol is documented in `diagnostics/amf_audit_output/README.md`.

## 4. Current primary 10-split AMF results

| Predictor set | Mean R2 | SD R2 | Median R2 | Mean RMSE | SD RMSE | Median RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Environment only | 0.058 | 0.125 | 0.083 | 5.432 | 1.254 | 5.246 |
| Environment + ITS | 0.067 | 0.186 | 0.128 | 6.002 | 1.282 | 5.893 |
| Alpha | 0.175 | 0.272 | 0.257 | 6.069 | 0.908 | 6.391 |
| Dark | 0.245 | 0.164 | 0.273 | 5.038 | 0.528 | 5.117 |
| Alpha + dark | 0.318 | 0.106 | 0.335 | 5.381 | 1.157 | 5.422 |
| Pool | 0.225 | 0.094 | 0.248 | 5.415 | 1.103 | 5.627 |
| Completeness | 0.045 | 0.228 | 0.094 | 5.809 | 1.259 | 5.761 |
| Pool + completeness | 0.275 | 0.123 | 0.270 | 5.003 | 0.719 | 4.731 |

These primary values remain the manuscript results, but split-level comparisons among them are not valid paired contrasts because their repeat partitions differ.

## 5. Shared-split 100-repeat sensitivity diagnostic

This diagnostic uses 100 common 80/20 partitions over the 79-row pre-exclusion AMF set, train-only correlation pruning, and fixed parameters from the current final models. It is sensitivity evidence, not a new primary analysis.

| Predictor set | Mean R2 | SD R2 | Median R2 | Mean RMSE | Median RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Environment only | 0.014 | 0.241 | 0.079 | 5.994 | 5.842 |
| Environment + ITS | 0.106 | 0.248 | 0.171 | 5.692 | 5.566 |
| Alpha | 0.175 | 0.291 | 0.288 | 5.419 | 5.259 |
| Dark | 0.186 | 0.189 | 0.232 | 5.446 | 5.352 |
| Alpha + dark | **0.252** | 0.207 | **0.296** | **5.197** | **5.011** |
| Pool | 0.198 | 0.224 | 0.263 | 5.372 | 5.265 |
| Completeness | 0.112 | 0.205 | 0.151 | 5.693 | 5.652 |
| Pool + completeness | 0.215 | 0.207 | 0.274 | 5.328 | 5.208 |

Alpha + dark won 74/100 shared splits versus alpha, 81/100 versus dark, 74/100 versus pool, and 74/100 versus pool + completeness. Mean paired R2 advantages were 0.078, 0.066, 0.054, and 0.037, respectively. The alpha + dark minus pool + completeness paired R2 difference had median 0.036 and 2.5th to 97.5th percentile -0.067 to 0.158. Thus its advantage is positive on most common splits but not universal.

Do not interpret the p-values in `paired_alpha_dark_comparisons.csv` as confirmatory: repeated holdouts overlap and are not independent.

## 6. Alpha + dark interpretation and diagnostics

The primary alpha + dark final model's mean absolute SHAP ranking is: alpha 1.525, plant-pathogen ITS diversity 0.959, dark 0.868, pH 0.806, then ectomycorrhizal ITS diversity 0.276. Both alpha and dark contribute; alpha is larger but does not dominate. The 100-split shared diagnostic also ranks alpha + dark above alpha alone and dark alone.

The pooled repeated-holdout diagnostic is consistent: alpha + dark pooled R2 0.288 and RMSE 5.294, versus pool + completeness pooled R2 0.254 and RMSE 5.421. Repeatedly large alpha + dark absolute residuals occur at D146N2 (20.21), D106N1 (13.28), D068N2 (11.65), D194N1 (11.42), and D126N1 (9.49), so performance is not uniform across sites.

The biologically reasonable interpretation is conditional and predictive: retaining local realized richness and dark diversity separately can preserve information lost when they are collapsed into pool size. This is supported by the sensitivity diagnostic, but it is not causal evidence and it is not yet a fully paired nested primary comparison. The result could also reflect nonlinear interactions, limited sample size, or particular holdout composition.

## 7. Influence, R2, RMSE, and residuals

The targeted influence diagnostic removed D122 and the five repeatedly high-residual sites from training where present, using four models and the first 10 shared splits with fixed parameters. Removing D122 modestly worsened unchanged-test performance (alpha + dark delta R2 -0.009; pool + completeness -0.025), again indicating it is not a source of the apparent improvement. D146N2 was more influential in this limited check: its removal increased alpha + dark mean R2 by 0.075 and pool + completeness mean R2 by 0.089. This targeted check is not a full leave-one-sample-out analysis and cannot establish that no other sample is influential. The high-residual sites listed above require a fuller case-deletion diagnostic if manuscript claims depend on fine ranking.

The primary R2/RMSE disagreement is real: alpha + dark has highest mean per-split R2 (0.318), while pool + completeness has lower mean RMSE (5.003 vs 5.381). R2 depends on test-set outcome variance; 15-16 sample tests make it particularly variable, and mean R2 averages ratios across differing test variances. RMSE remains in response units and weights errors differently. In the shared 100-split diagnostic and pooled repeated-holdout predictions, alpha + dark is better by both metrics, suggesting the primary disagreement is partly partition-specific rather than a large practical RMSE advantage for pool + completeness.

Existing spatial residual diagnostics should be treated as descriptive. For alpha + dark, Moran's I is -0.010 (permutation p=0.874; 64 sites with coordinates), providing no evidence of residual spatial autocorrelation in this diagnostic. No spatial-block primary analysis was introduced.

## 8. Manuscript change map if corrected results are retained

No manuscript source prose was found in this repository. Revise external manuscript text wherever it states or implies:

- Species pool plus completeness is the best AMF-diversity model.
- Species pool is the strongest AMF plant-diversity predictor.
- Local alpha richness is absent from all best models.
- Species pool consistently outperforms local richness.
- A title or abstract contrasts species-pool superiority with local richness.

Statements that remain supported by the current results:

- PLFA and NLFA results are unchanged because D122 has no lipid responses.
- Regional biodiversity context remains relevant: dark diversity is retained in the leading AMF model.
- The more limited statement that alpha and dark diversity together are the top AMF predictor set in the current unpaired 10-split analysis is accurate.

Repository artifacts requiring review before any manuscript refresh:

- `final_figures/main/Figure2_model_heatmap.*` and its registry description omit alpha + dark from the displayed main predictor-set subset.
- `final_figures/main/Figure3_shap_dependence_panels.*` already uses alpha + dark for AMF.
- `final_figures/supplement/TableS1_model_summary.csv` and Figure S9 contain the refreshed model values.

## Decision checklist

1. **Pipeline integrity:** CONCERN, due primarily to unpaired outer splits and incomplete provenance; no evidence of CLR or outer-test leakage.
2. **D122 exclusion:** PASS. It is methodologically correct for ITS-based analysis and is consistently propagated.
3. **Other analogous samples:** PASS. None among response-bearing current model rows.
4. **Why results changed:** Mostly regenerated/unpaired partitions, not a direct D122 sample effect.
5. **Alpha + dark robustly best:** CONCERN. Supported by fixed-parameter shared-split sensitivity, not established by the unpaired primary comparison.
6. **Advantage over pool + completeness:** Modest, positive on most shared splits, but fragile enough that it should not be overstated.
7. **R2/RMSE disagreement:** Meaningful as a partition-sensitive metric distinction, not a reason to change the prespecified R2 criterion.
8. **Interpretation change:** Major reframing is needed for any species-pool-superiority claim; a cautious alpha-plus-dark predictive interpretation is plausible.
9. **Unsupported claims:** Listed in Section 8.
10. **Do not revise yet:** Do not make strong best-model or title-level claims until a common-outer-split, fully nested comparison is run or the current unpaired design is explicitly justified and results framed as descriptive.
