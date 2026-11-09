# Statistical Methods Provenance

| Statement or procedure | Verified source |
| --- | --- |
| Response columns and seven environmental predictors | `AMF_analysis_ML/configs/config.json:2-16` |
| Eight predictor-set identifiers | `AMF_analysis_ML/configs/config.json:17-39` |
| Environmental-only versus environmental-plus-ITS baseline construction | `AMF_analysis_ML/src/data.py:152-180` (`resolve_column_sets`, `select_predictors`) |
| D122N1 exclusion and response / missing-data preparation | `AMF_analysis_ML/src/data.py:12, 39-47, 183-243` (`load_dataset`, `prepare_experiment_data`) |
| Final cohorts: AMF 78, NLFA 66, PLFA 69 | `results/common_splits/manifest.json:2-18`; independently checked in `manuscript_revision/01_final_analysis_verification.md:36-44` |
| Common eligibility across predictor sets and response-specific deterministic split generation | `AMF_analysis_ML/src/common_splits.py:26-73` (`eligible_sample_ids`, `write_common_splits`) |
| C_100 split validation: disjoint training/test IDs and complete coverage | `AMF_analysis_ML/src/common_splits.py:76-102` (`validate_common_splits`) |
| C_100 task indexing, split use, training/test subsetting, and task seed | `AMF_analysis_ML/scripts/run_common_split_task.py:51-123` |
| Random forest, unscaled preprocessing, randomized search, K-fold CV, and R2 scoring | `AMF_analysis_ML/src/model.py:39-91, 136-162` (`build_preprocessor`, `_param_dist`, `_tune_model`) |
| Outer-training correlation filtering and outer-test metrics | `AMF_analysis_ML/src/model.py:124-133, 233-307` (`_base_metrics`, `run_common_split_task`); `AMF_analysis_ML/src/features.py:7-26` |
| Hyperparameter values, 25 draws, 0.8 correlation threshold, base seed, and 0.2 test fraction | `AMF_analysis_ML/configs/config.json:41-77` |
| Software versions | `environment.yml:1-24` |
| C_100 summary and paired-comparison verification | `results/common_split_reports/summary_C100.csv`; `results/common_split_reports/paired_predictor_set_comparisons_C100.csv`; `manuscript_revision/01_final_analysis_verification.md:79-89` |
| LOSO unique-site fold definition and cohort-hash check | `AMF_analysis_ML/src/loso.py:19-97, 100-132` (`write_loso_design`, `read_fold`, `validate_loso_design`) |
| LOSO fitting, derived deterministic task seed, predictions, and saved SHAP artifacts | `AMF_analysis_ML/scripts/run_loso_task.py:42-118` |
| LOSO complete status and verified pooled metrics | `results/loso_shap/reports/validation_report.json`; `results/loso_shap/reports/oof_metrics_by_experiment.csv`; `manuscript_revision/01_final_analysis_verification.md:91-99` |
| Curated continent assignments | `AMF_analysis_ML/configs/continent_assignments.csv`; `AMF_analysis_ML/src/loco.py:23-33` |
| LOCO outer fold construction, cohort-hash check, and continent convention | `AMF_analysis_ML/src/loco.py:36-73` (`write_loco_design`) |
| LOCO inner leave-one-training-continent-out tuning and equal-continent mean-MSE objective | `AMF_analysis_ML/src/loco.py:86-115` (`run_loco_fold`) |
| LOCO counts and verified pooled metrics | `results/loco_shap/continent_counts_by_response.csv`; `results/loco_shap/reports/oof_metrics_by_experiment.csv`; `manuscript_revision/01_final_analysis_verification.md:46-56, 101-111` |
| Main versus supplementary SHAP provenance | `docs/reports/figure3_shap_provenance.md:3-13`; `manuscript_revision/01_final_analysis_verification.md:113-123` |
| SHAP source-column aggregation and additivity check available to external-fold workflows | `AMF_analysis_ML/src/heldout_shap.py:19-58`; `AMF_analysis_ML/src/model.py:310-375` |
| C_100 SHAP artifact limitation | `AMF_analysis_ML/src/model.py:206-230`; `AMF_analysis_ML/scripts/run_common_split_task.py:104-114`; `manuscript_revision/01_final_analysis_verification.md:123` |
