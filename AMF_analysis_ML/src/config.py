from __future__ import annotations

import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BASE_DIR.parent
CONFIG_PATH = BASE_DIR / "configs" / "config.json"

with CONFIG_PATH.open("r", encoding="utf-8") as handle:
    _CFG = json.load(handle)

DATA_PATH = (BASE_DIR / _CFG["input_csv"]).resolve()
TARGET_COLUMNS = list(_CFG["target_columns"])
SOIL_FEATURES = list(_CFG["soil_features"])

DIVERSITY_FEATURE_SETS = {
    str(key): [str(value) for value in values]
    for key, values in _CFG["diversity_feature_sets"].items()
}

CORR_THRESHOLD = float(_CFG["correlation_prune_threshold"])
CLR_PSEUDOCOUNT = float(_CFG["clr_pseudocount"])

RANDOM_SEED = int(_CFG["random_seed"])
RANDOM_SEED_BASE = int(_CFG.get("random_seed_base", RANDOM_SEED))
TEST_SIZE = float(_CFG["test_size"])
N_FOLDS = int(_CFG["n_folds"])
N_REPEATS = int(_CFG.get("n_repeats", _CFG.get("n_repeats_eval", 10)))

DEFAULT_N_ITER = int(_CFG["n_iter_randomized_search"])
DEFAULT_N_PERM_REPEATS = int(_CFG["n_perm_repeats"])
SMOKE_N_ITER = int(_CFG["smoke_n_iter"])
SMOKE_N_PERM_REPEATS = int(_CFG["smoke_n_perm_repeats"])
SMOKE_N_REPEATS = int(_CFG.get("smoke_n_repeats", _CFG.get("smoke_n_repeats_eval", 2)))

BEST_MODEL_METRIC = str(_CFG["best_model_metric"])

RF_PARAM_DISTRIBUTIONS = dict(_CFG["rf_param_distributions"])
SLURM_PYTHON = str(_CFG["slurm_python"])

OUTPUT_ROOT = BASE_DIR / _CFG["output_root"]
FIGURES_DIR = OUTPUT_ROOT / "Figures"
TABLES_DIR = OUTPUT_ROOT / "Tables"
MODELS_ROOT = OUTPUT_ROOT / "Models"
LOGS_DIR = BASE_DIR / "logs"

SHAREABLE_FIGURES_ROOT = REPO_ROOT / "figures_for_sharing"
SHAREABLE_MAIN_DIR = SHAREABLE_FIGURES_ROOT / "main"
SHAREABLE_SUPPLEMENT_DIR = SHAREABLE_FIGURES_ROOT / "supplement"
SHAREABLE_RESPONSES_DIR = SHAREABLE_FIGURES_ROOT / "responses"
SHAREABLE_INTERACTIONS_DIR = SHAREABLE_FIGURES_ROOT / "interactions"
SHAREABLE_DESCRIPTIVE_DIR = SHAREABLE_FIGURES_ROOT / "descriptive"
SHAREABLE_METHODS_DIR = SHAREABLE_FIGURES_ROOT / "methods"
SHAREABLE_ARCHIVE_DIR = SHAREABLE_FIGURES_ROOT / "archive"

FINAL_FIGURES_ROOT = REPO_ROOT / "final_figures"
FINAL_MAIN_DIR = FINAL_FIGURES_ROOT / "main"
FINAL_SUPPLEMENT_DIR = FINAL_FIGURES_ROOT / "supplement"

SHAP_DATA_DIR = TABLES_DIR / "SHAP_OnDemand"
SHAREABLE_FIGURE_RESPONSES = ["AMF_AMF", "plfa_s16_1w5", "nlfa_16_1w5"]
SHAREABLE_FIGURE_EXCLUDE_TOKENS = ("bai", "edaphophilic", "rhizophilic", "cultur")


def get_shareable_response_dir(response: str) -> Path:
    return SHAREABLE_RESPONSES_DIR / str(response)


def get_shareable_interaction_dir(response: str) -> Path:
    return SHAREABLE_INTERACTIONS_DIR / str(response)


def is_shareable_figure_column(name: str) -> bool:
    normalized = str(name).strip().lower()
    return not any(token in normalized for token in SHAREABLE_FIGURE_EXCLUDE_TOKENS)


def get_experiments() -> list[dict[str, str]]:
    experiments: list[dict[str, str]] = []
    for response in TARGET_COLUMNS:
        for predictor_set in DIVERSITY_FEATURE_SETS:
            experiment_id = f"{response}__{predictor_set}"
            experiments.append(
                {
                    "experiment_id": experiment_id,
                    "response": response,
                    "predictor_set": predictor_set,
                }
            )
    return experiments


EXPERIMENTS = get_experiments()
EXPERIMENT_IDS = [item["experiment_id"] for item in EXPERIMENTS]


def get_experiment_by_id(experiment_id: str) -> dict[str, str]:
    for item in EXPERIMENTS:
        if item["experiment_id"] == experiment_id:
            return item
    raise ValueError(f"Unknown experiment_id: {experiment_id}")
