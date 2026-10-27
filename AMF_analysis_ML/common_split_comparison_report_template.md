# Common-Split Comparison Report

Run identifier: `C_100`

Data and split provenance: `results/common_splits/manifest.json`

Completion status: inspect `results/common_split_reports/missing_tasks.csv`.

Primary analysis: use `summary_B_10_and_C_100.csv`, filtering `analysis_set=C_100`.

Sensitivity analysis B: filter the same table to `analysis_set=B_10`. B is exactly C splits 001-010, not a separately sampled design.

Paired comparisons: use `paired_comparison_tasks_C_100.csv`; each row compares models evaluated on the same response-specific held-out samples. Summarize deltas only for completed matched splits.

Report response, predictor set, completed split count, mean and SD test R2, and paired delta versus `baseline_only`. State any incomplete task count before interpretation.
