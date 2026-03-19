# AMF Analysis Pipeline Summary (Code-Derived)

## Scope and Code Sources
- Inspected: `AMF_analysis_ML/scripts`, `AMF_analysis_ML/src`, `AMF_analysis_ML/configs/config.json`, `AMF_analysis_ML/slurm`.
- Primary workflow entry points: `AMF_analysis_ML/scripts/run_model.py`, `AMF_analysis_ML/scripts/aggregate_results.py`, `AMF_analysis_ML/scripts/run_shap_on_demand.py`.

## 1) Machine Learning Algorithms
- Core model: `sklearn.ensemble.RandomForestRegressor` (`AMF_analysis_ML/src/model.py`).
- Hyperparameter optimization: `sklearn.model_selection.RandomizedSearchCV` with `scoring="r2"`.
- Interpretation tools:
  - Repeated-split permutation importance (`sklearn.inspection.permutation_importance`).
  - SHAP (`shap.TreeExplainer`) for trained random-forest models (`AMF_analysis_ML/src/shap_utils.py`).

## 2) Hyperparameters (Configured Search Space)
From `AMF_analysis_ML/configs/config.json` and `AMF_analysis_ML/src/model.py`:

- `n_iter_randomized_search`: 25
- `n_perm_repeats`: 25
- `n_repeats` (repeated train/test splits): 10
- `test_size`: 0.2
- `n_folds` (GroupKFold): 5
- `correlation_prune_threshold`: 0.8
- `clr_pseudocount`: 1e-6
- `min_selected_features`: 10
- `max_selected_features`: 30
- `random_seed`: 42 (`random_seed_base`: 42)

Random forest parameter distributions passed to `RandomizedSearchCV`:
- `regressor__n_estimators`: `randint(250, 1400)`
- `regressor__max_depth`: `randint(3, 20)`
- `regressor__min_samples_split`: `randint(2, 14)`
- `regressor__min_samples_leaf`: `randint(1, 8)`
- `regressor__max_features`: `['sqrt', 0.5, 0.8, 1.0]`

## 3) Cross-Validation and Resampling Design
- Outer repeated train/test design:
  - `GroupShuffleSplit(n_splits=1, test_size=0.2)` repeated `n_repeats=10` per experiment.
  - Grouping variable: `site.id`.
  - Repeat-specific seeds are deterministically generated from experiment ID + repeat index.
- Inner CV during hyperparameter tuning:
  - `GroupKFold(n_splits=5)` on training data, grouped by `site.id`.
  - Safety behavior: folds are reduced if available groups/rows are < 5.
- Final model evaluation on full selected-feature dataset:
  - `GroupKFold` summary written as `cv_scores_groupkfold.csv` and `cv_summary_groupkfold.json`.

## 4) Predictor Variables
### Baseline predictors (10)
- Soil/climate: `N_pct`, `pH_KCl`, `P_Mehlich3_mg_100g`, `K_Mehlich3_mg_100g`, `hfp.300`, `bio1now.100`, `bio12now.100`
- Microbiome functional groups: `ITS_soil_saprotroph`, `ITS_plant_pathogen`, `ITS_ectomycorrhizal`

### Diversity predictor-set additions
- `baseline_only`: none
- `alpha`: `alpha`
- `dark`: `dark`
- `alpha__dark`: `alpha`, `dark`
- `pool`: `pool`
- `completeness`: `compl`
- `pool__completeness`: `pool`, `compl`

## 5) Response Variables
Configured targets (`target_columns`):
- `amf_prop_reads_strong_rhizophilic`
- `amf_prop_reads_strong_edaphophilic`
- `plfa_s16_1w5`
- `nlfa_16_1w5`
- `AMF_AMF`
- `amf_cwm_bai_log_reads`
- `amf_prop_reads_cultured`
- `amf_log_prop_cultured`

Total experiments: 8 responses x 7 predictor sets = 56.

For the current manuscript figure set, `amf_prop_reads_cultured` remains part of the modeled target grid but is omitted from the Figure 3 performance heatmap and the supplementary SHAP-by-response heatmap.

## 6) Preprocessing and Feature Engineering
- Rows retained per experiment require:
  - non-null target value,
  - non-null group (`site.id`).
- Correlation pruning:
  - numeric predictors only,
  - absolute pairwise correlation threshold 0.8,
  - columns dropped based on training set only and mirrored to test set,
  - no missing numeric predictors are filled before correlation estimation.
- CLR transform applied to microbiome functional-group predictors (`ITS_*` selected in the model) using pseudocount `1e-6`.
- Missing predictor handling:
  - rows with any missing predictor value are dropped before correlation pruning, CLR preprocessing, tuning, fitting, and SHAP,
  - missing `ITS_*` values are not converted to zero during CLR preprocessing,
  - no numeric or categorical predictor imputation is used in the modeling pipeline.
- Modeling preprocessor:
  - numeric: passthrough,
  - categorical (if present): one-hot encoding (`handle_unknown='ignore'`) after complete-case filtering.
- Group reweighting in model fitting:
  - sample weights are inverse group frequency, then normalized to mean 1.
- Feature selection within each repeat:
  - rank by test-set permutation importance,
  - select max of positive-importance count and 10 features,
  - cap at 30 features.

## 7) Data Filtering Rules
- Mandatory columns checked at preflight: group column, all target columns, predictor-set resolvability.
- Experiments can have different effective sample sizes because target-specific missing values are dropped first, then rows with any missing predictor are removed on a per-experiment complete-case basis.
- `excluded_predictor_patterns` exists in config (`^PC[1-4]$`, `beta`) but no active code path applies these patterns in current `src` modules.

## 8) Performance Metrics and Outputs
- Split-level metrics: `test_r2`, `test_rmse`, `test_mae`, `test_spearman`.
- Aggregated summaries include mean, SD, median, IQR, 2.5% and 97.5% quantiles.
- GroupKFold CV summaries for `r2`, `rmse`, `mae`, `spearman` are also recorded.

## Requested Structured Extraction

### Sample size
- Merged metadata rows available: 99 (`Output_AMF_Metadata/darkdivnet_amf_merged_metadata.csv`).
- Effective model sample sizes vary by response (from `Output_AMF_analysis_ML/Tables/model_comparison_summary.csv`):
  - 89: most AMF proportion / BAI / cultured responses,
  - 79: `AMF_AMF`,
  - 69: `plfa_s16_1w5`,
  - 66: `nlfa_16_1w5`.

### Geographic coverage
- `lat` and `lon` columns are required by SHAP spatial decomposition and are present for all 99 rows in merged metadata.
- A `region` column exists with 99 unique codes.
- Interpretation of these codes as broader biogeographic regions is not defined in inspected ML code.
- [TBD - requires confirmation]

### Model type
- Random Forest regression (`RandomForestRegressor`).

### Cross-validation design
- Group-aware design using `site.id`:
  - repeated group train/test split (`GroupShuffleSplit`, 10 repeats, 20% test),
  - group K-fold CV (`GroupKFold`, nominally 5 folds) for tuning and full-data evaluation.

### Number of train/test splits
- 10 repeated train/test splits per experiment (`n_repeats=10`).

### Performance metrics
- R2, RMSE, MAE, Spearman correlation on held-out test sets.
- GroupKFold CV summaries for the same metrics family.

### Interpretation tools
- Permutation importance (repeated-split and aggregated).
- SHAP TreeExplainer spatial decomposition plots + SHAP importance tables.
