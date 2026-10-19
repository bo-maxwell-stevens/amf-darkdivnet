# AMF ML Common-Split HPC Workflow

The legacy `Output_AMF_analysis_ML` workflow is unchanged. This package writes only under the repository-level `results/` directory.

Archive the current unpaired ten-split output once (the command refuses to overwrite an existing archive):

```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/archive_current_output.py
```

Generate and validate the deterministic response-specific common splits. Each response cohort is the intersection of usable samples across all predictor sets, so every predictor set receives the same saved train/test membership for that response.

```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/generate_common_splits.py
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/generate_common_splits.py --validate-only
```

`C_100` consists of 100 saved splits per response. `B_10` is always C splits 001-010 and is derived at aggregation time; it has no independent split files or task outputs.

For one resumable task:

```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/run_common_split_task.py --experiment-id AMF_AMF__alpha --split-id 1 --smoke-test
```

On Rocket, archive the existing corrected 10-split output locally before syncing. Then sync the code, inputs, archive, and saved split definitions without touching the primary output directory:

```bash
rsync -av \
  --exclude '.git/' \
  --exclude 'Output_AMF_analysis_ML/' \
  "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/" \
  "stevens@rocket.hpc.ut.ee:/gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/"
```

On the Rocket login node, validate split definitions and submit the C array and dependent report job:

```bash
module load miniconda3/22.11.1
cd /gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/AMF_analysis_ML
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_common_splits.sh
```

Submission creates 24 separate 100-task arrays, one per response/predictor-set experiment, each capped at 50 concurrent tasks. This avoids Rocket's job-array size limit. Completed tasks retain `complete.json` and are skipped on resubmission. Aggregation writes `results/common_split_reports/`; use `common_split_comparison_report_template.md` when reporting results.

To recreate C_100 models and save held-out SHAP contributions for the C_100-leading `alpha__dark` model of each response, submit the separate three-array job. It preserves the primary metrics and writes `held_out_features.csv` and `held_out_shap.csv` for each selected split under `results/common_split_runs/C_100/`:

```bash
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_common_split_shap.sh
```

After retrieving `results/`, create the separately labelled held-out Figure 3 locally:

```bash
conda run -n amf-darkdivnet python scripts/figures/generate_c100_held_out_figure3.py
```

## Independent LOSO Workflow

The LOSO analysis is separate from C_100 and writes only to `results/loso_shap/`. It uses `SampleID_x` as the verified unique site identifier, yielding 78 AMF, 66 NLFA, and 69 PLFA folds across every predictor set (1,704 fitted outer models). Each fold saves one held-out prediction and TreeSHAP explanation per eligible observation.

Create and validate the design locally:

```bash
conda run -n amf-darkdivnet python scripts/generate_loso_design.py --design-root ../results/loso_shap
```

Run a lightweight task smoke test, then remove its separate design root before a production run:

```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/generate_loso_design.py --design-root results/loso_smoke
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/run_loso_task.py --design-root results/loso_smoke --task-index 0 --smoke-test
```

On Rocket, submit the production array and dependent aggregation job:

```bash
PYTHON_BIN="/gpfs/helios/home/stevens/.conda/envs/rf_env/bin/python" bash scripts/submit_loso.sh
```

After completion, validate/aggregate again if needed and generate separate preliminary LOSO figures:

```bash
conda run -n amf-darkdivnet python AMF_analysis_ML/scripts/aggregate_loso.py --design-root results/loso_shap
conda run -n amf-darkdivnet python scripts/figures/generate_loso_figures.py --design-root results/loso_shap
```

Monitor the workflow:

```bash
squeue -u "$USER"
sacct -j <array_job_id> --format=JobID,State,ExitCode,Elapsed
```

List incomplete tasks after failed or cancelled jobs. `experiment_index` is the zero-based position in `src.config.EXPERIMENT_IDS`; `split_indices` are zero-based (`split_id - 1`) array indices for that experiment. Then resubmit only the failed split indices:

```bash
python scripts/aggregate_common_splits.py
python - <<'PY'
import pandas as pd
from src.config import EXPERIMENT_IDS
d = pd.read_csv('../results/common_split_reports/missing_tasks.csv')
for experiment_id, group in d.groupby('experiment_id'):
    index = EXPERIMENT_IDS.index(experiment_id)
    splits = ','.join(str(split_id - 1) for split_id in sorted(group.split_id))
    print(f'{experiment_id}: experiment_index={index}; split_indices={splits}')
PY
AMF_EXPERIMENT_INDEX=<experiment_index> \
  sbatch --export=ALL,AMF_EXPERIMENT_INDEX=<experiment_index> \
  --array=<comma_separated_split_indices>%50 slurm/run_common_splits_array.slurm
sbatch slurm/aggregate_common_splits.slurm
```

After aggregation, retrieve only the isolated validation package:

```bash
rsync -av \
  "stevens@rocket.hpc.ut.ee:/gpfs/helios/home/stevens/darkdivnet/Code/AMF_analysis/results/" \
  "/home/stevens/projects/darkdivnet/Code/HPC/AMF_analysis/results/"
```
