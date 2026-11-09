# Supplementary Statistical Methods

## Model cohorts and predictor sets

The final modelling cohorts comprised 78 observations for AMF coverage-standardized Hill q = 1 diversity, 66 for NLFA 16:1omega5 biomass, and 69 for PLFA 16:1omega5 biomass. `SampleID_x` was unique within every eligible cohort. D122N1 was excluded before cohort construction because it lacked an ITS assay. For each response, eligibility was calculated as the intersection of observations usable by all eight predictor sets; hence all predictor sets used exactly the same response-specific cohort.

| Predictor set | Environmental predictors | ITS functional-group predictors | Plant-diversity predictors |
| --- | --- | --- | --- |
| Environmental only | Soil C, soil pH, Mehlich-3 P, Mehlich-3 K, human footprint, annual mean temperature, annual precipitation | None | None |
| Environmental + ITS baseline | Same seven variables | Soil saprotroph, plant pathogen, ectomycorrhizal fungal diversity | None |
| Alpha diversity | Baseline | Baseline | Alpha diversity |
| Dark diversity | Baseline | Baseline | Dark diversity |
| Alpha + dark diversity | Baseline | Baseline | Alpha diversity; dark diversity |
| Species pool | Baseline | Baseline | Species-pool size |
| Completeness | Baseline | Baseline | Community completeness |
| Species pool + completeness | Baseline | Baseline | Species-pool size; community completeness |

The ITS predictors were coverage-standardized functional-group Hill q = 1 estimates. Selected ITS functional-group values that were unavailable in the input metadata were coerced to numeric values and replaced with 0.0 before complete-case filtering. This retained a historical data-processing convention; it should not be interpreted as confirmation that every zero corresponds to biological absence. A sequenced sample with no reads assigned to a group and an unavailable diversity estimate are distinct data states upstream of model preparation. A sample entirely lacking ITS sequencing was excluded, not zero-filled. Missing values remaining in any selected predictor after this ITS operation caused row exclusion. Responses were converted to numeric without transformation. Numeric values were passed through the model preprocessor without scaling, and no CLR or pseudocount transform was used.

For each outer model fit, the training predictor matrix was filtered by absolute Pearson correlation. For every pair with correlation greater than 0.8, the later column in the input ordering was removed; the corresponding held-out matrix was restricted to the same retained columns. The procedure used predictors only, never outcome values.

## Random-forest implementation and tuning

Models used `sklearn.ensemble.RandomForestRegressor` in a scikit-learn pipeline. The preprocessing component passed numeric columns through unchanged; it could one-hot encode categorical columns if present, although the final predictor sets were numeric. Hyperparameters were selected by `RandomizedSearchCV` using R2 as the scoring criterion. The search evaluated 25 samples from the following distributions or choices:

| Hyperparameter | Search definition |
| --- | --- |
| `n_estimators` | discrete uniform integers 250-1399 |
| `max_depth` | discrete uniform integers 3-19 |
| `min_samples_split` | discrete uniform integers 2-13 |
| `min_samples_leaf` | discrete uniform integers 1-7 |
| `max_features` | `sqrt`, 0.5, 0.8, or 1.0 |

For the repeated-partition and leave-one-site-out analyses, randomized searches used shuffled five-fold K-fold cross-validation. The number of folds was reduced only if the available training data contained fewer than five rows. The global base seed was 42. Response-specific repeated holdout partitions used a SHA-256-derived seed from the base seed and response identifier. Repeated-partition task fitting used seed `42 + split_id`; leave-one-site-out task fitting used a SHA-256-derived seed from the base seed, experiment identifier, and fold identifier. The environment specification used Python 3.13, numpy 2.3, pandas 2.3, scipy 1.16, scikit-learn 1.7, joblib 1.5, and SHAP 0.49.1.

## Repeated matched 80:20 partitions

For every response, 100 outer partitions were generated with `ShuffleSplit` at test fraction 0.20 from the response-specific common eligible IDs. The saved partition files contain complete, disjoint training and test membership. Each predictor set for a response read the same partition file, providing matched outer training and test observations across all eight models. For each outer fit, correlation filtering was fitted using the full outer-training predictors, then the randomized search was fitted to those filtered training data. The selected estimator predicted the filtered outer-test data. Thus, outer-test observations did not participate in feature filtering, hyperparameter selection, or model fitting.

For each model and split, R2, RMSE, MAE, and Spearman correlation were calculated from held-out predictions. The primary reported performance was the arithmetic mean and population standard deviation (`ddof = 0`) of held-out R2 across 100 splits. Paired model comparisons used differences between split-specific R2 values from the identical outer partitions, together with the counts and proportions of splits in which each model had the larger R2. The overlapping split results were summarized descriptively; they were not used as independent replicates for hypothesis testing.

## Leave-one-site-out validation

LOSO folds used `SampleID_x` as both sample and site identifier after an audit confirmed a one-to-one correspondence in each eligible cohort. Each fold contained one test observation and every other eligible observation in the training set. LOSO eligibility hashes were checked against the corresponding repeated-partition cohort hashes. The same `run_external_fold_task` workflow applied outer-training correlation filtering, five-fold randomized hyperparameter tuning, refitting, prediction, and held-out SHAP calculation. Because each individual fold has one test observation, fold-level R2 was not used. Instead, predictions from all folds for a response and predictor set were pooled before calculating R2, RMSE, and MAE.

## Leave-one-continent-out validation

LOCO used curated assignments to Africa, Asia, Europe, North America, Oceania, and South America. For each response, every represented continent constituted one outer test fold, and all observations in that continent were excluded from outer model fitting. Cohort IDs were checked against the repeated-partition cohorts. Counts were:

| Response | Africa | Asia | Europe | North America | Oceania | South America |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AMF Hill q = 1 | 2 | 15 | 45 | 9 | 3 | 4 |
| NLFA 16:1omega5 | 1 | 10 | 44 | 6 | 3 | 2 |
| PLFA 16:1omega5 | 1 | 10 | 47 | 6 | 3 | 2 |

For a given outer held-out continent, 25 candidate hyperparameter combinations were generated with `ParameterSampler`. Each candidate was evaluated by leaving out each continent represented in the outer-training data in turn. Within each such inner fold, correlation filtering was fit only to the inner-training predictors, a random forest was fitted, and mean squared error was calculated on the inner validation continent. Candidate selection minimized the arithmetic mean of these continent-level MSE values, giving every inner validation continent equal weight regardless of its sample size. The selected parameter set was then fitted to all outer-training observations after correlation filtering fitted on those observations; predictions and SHAP values were generated for the held-out continent. Overall LOCO R2, RMSE, and MAE were calculated from pooled predictions across all outer folds. Continent-specific metrics are descriptive and are unstable for the small folds, especially those containing fewer than five observations.

## Held-out SHAP

TreeSHAP was computed from the fitted random-forest regressor after transformation by the corresponding preprocessing pipeline. Transformed feature names were mapped to source columns by exact-name or source-prefix matching; SHAP values for transformed features mapping to the same source predictor were summed. The main-figure explanations came from held-out observations in the 100 matched outer partitions for the alpha-plus-dark-diversity model of each response. Because those partitions overlap, a site can contribute multiple main-figure explanations. Supplementary explanations used the same predictor set under LOSO and supplied one held-out explanation per eligible observation.

Feature summaries used mean absolute SHAP values over the available held-out explanations. For LOSO and LOCO, the saved workflow calculated the maximum absolute error between model predictions and the SHAP expected value plus summed feature contributions, and stopped if that error exceeded 1e-8. The repeated-partition SHAP implementation aggregated values to input columns but did not persist expected values or feature maps. Its saved artifacts were checked for held-out IDs and row counts, but they do not support an independent retrospective additivity calculation. SHAP summaries were interpreted as predictive attributions, not causal effect estimates; correlated predictors can share or redistribute attribution.

## Qualifications

In repeated-partition and LOSO analyses, correlation filtering was applied to the full outer-training data before inner CV, rather than separately inside every inner fold. This does not expose outer-test data but means that inner-CV search scores do not represent fully nested feature selection. LOCO did refit filtering within every inner continent fold. The three validation designs have different outer splits, training-set sizes, and performance aggregation. Accordingly, mean repeated-partition R2, pooled LOSO R2, and pooled LOCO R2 are distinct estimands and should not be directly compared as increases or decreases in generalization performance. No residual spatial-autocorrelation analysis is reported here because no verified corrected-model Moran's I artifact was available.
