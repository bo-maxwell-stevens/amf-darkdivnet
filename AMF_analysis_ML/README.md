# Publication ML Workflows

Run commands from `AMF_analysis_ML/`. The active publication workflow writes only under `../results/`.

## C_100 Primary Analysis

`C_100` uses 100 saved response-specific 80:20 partitions. All eight predictor sets for a response use the same held-out membership. It is the primary performance analysis.

```bash
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_common_splits.sh
```

Regenerate the C_100 report from saved tasks:

```bash
python scripts/aggregate_common_splits.py
```

The active reports are:

```text
../results/common_splits/manifest.json
../results/common_split_reports/summary_C100.csv
../results/common_split_reports/task_metrics_C_100.csv
../results/common_split_reports/paired_predictor_set_comparisons_C100.csv
```

To save held-out SHAP contributions for the three C_100 `alpha__dark` models:

```bash
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_common_split_shap.sh
```

## LOSO Validation

LOSO holds out each eligible site once and reports pooled out-of-fold metrics.

```bash
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loso.sh
```

## LOCO Validation

LOCO holds out each geographic continent once and uses nested continent-aware tuning. The fixed geographic assignment is in `configs/continent_assignments.csv`.

```bash
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loco.sh
```

## Publication Figures

Run from the repository root after validated C_100, LOSO, and LOCO reports are present:

```bash
conda run -n amf-darkdivnet python scripts/figures/generate_publication_figures.py
```

Historical A/unpaired-10 and ITS q0/q1 sensitivity runners are retained under `archive/` and are not part of the publication workflow.
