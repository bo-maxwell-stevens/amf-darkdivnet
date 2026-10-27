#!/usr/bin/env python3
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"
COMMON_ROOT = RESULTS_ROOT / "common_split_runs" / "C_100"
REPORTS_ROOT = RESULTS_ROOT / "common_split_reports"
OUTPUT_ROOT = REPORTS_ROOT / "final_comparison"
ARCHIVE_ROOT = RESULTS_ROOT / "archive_10_splits_unpaired"
PREDICTOR_ORDER = [
    "env_only",
    "baseline_only",
    "alpha",
    "dark",
    "alpha__dark",
    "pool",
    "completeness",
    "pool__completeness",
]
RESPONSE_ORDER = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
RESPONSE_LABELS = {
    "AMF_AMF": "AMF diversity",
    "nlfa_16_1w5": "NLFA biomass",
    "plfa_s16_1w5": "PLFA biomass",
}
PREDICTOR_LABELS = {
    "env_only": "Environment only",
    "baseline_only": "Environment + ITS",
    "alpha": "Alpha",
    "dark": "Dark",
    "alpha__dark": "Alpha + dark",
    "pool": "Species pool",
    "completeness": "Completeness",
    "pool__completeness": "Pool + completeness",
}


def _summary(scores: pd.DataFrame, design: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (response, predictor_set), group in scores.groupby(["response", "predictor_set"], sort=False):
        r2 = group["test_r2"]
        rmse = group["test_rmse"]
        rows.append(
            {
                "design": design,
                "response": response,
                "predictor_set": predictor_set,
                "n_samples": int(group["n_samples"].iloc[0]),
                "n_completed_splits": int(len(group)),
                "r2_mean": r2.mean(),
                "r2_sd": r2.std(ddof=0),
                "r2_median": r2.median(),
                "r2_q025": r2.quantile(0.025),
                "r2_q975": r2.quantile(0.975),
                "rmse_mean": rmse.mean(),
                "rmse_sd": rmse.std(ddof=0),
                "rmse_median": rmse.median(),
                "rmse_q025": rmse.quantile(0.025),
                "rmse_q975": rmse.quantile(0.975),
            }
        )
    output = pd.DataFrame(rows)
    output["r2_rank"] = output.groupby(["design", "response"])["r2_mean"].rank(
        ascending=False, method="min"
    ).astype(int)
    output["rmse_rank"] = output.groupby(["design", "response"])["rmse_mean"].rank(
        ascending=True, method="min"
    ).astype(int)
    return output.sort_values(["design", "response", "r2_rank", "predictor_set"])


def _archive_scores() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for path in sorted((ARCHIVE_ROOT / "Models").glob("*/repeated_split_scores.csv")):
        experiment_id = path.parent.name
        response, predictor_set = experiment_id.split("__", maxsplit=1)
        frame = pd.read_csv(path)
        frame["response"] = response
        frame["predictor_set"] = predictor_set
        frame["split_id"] = frame["repeat"]
        frame["n_samples"] = frame["train_size"] + frame["test_size"]
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def _common_scores() -> pd.DataFrame:
    frame = pd.read_csv(REPORTS_ROOT / "task_metrics_C_100.csv")
    sample_sizes = frame["train_size"] + frame["test_size"]
    frame["n_samples"] = sample_sizes
    return frame


def _paired(scores: pd.DataFrame, design: str, split_limit: int) -> pd.DataFrame:
    subset = scores.loc[scores["split_id"] <= split_limit].copy()
    rows: list[dict[str, object]] = []
    for response, response_scores in subset.groupby("response", sort=False):
        wide_r2 = response_scores.pivot(index="split_id", columns="predictor_set", values="test_r2")
        wide_rmse = response_scores.pivot(index="split_id", columns="predictor_set", values="test_rmse")
        for model_a, model_b in combinations(PREDICTOR_ORDER, 2):
            r2_delta = wide_r2[model_a] - wide_r2[model_b]
            rmse_delta = wide_rmse[model_a] - wide_rmse[model_b]
            rows.append(
                {
                    "design": design,
                    "response": response,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_paired_splits": len(r2_delta),
                    "r2_delta_mean": r2_delta.mean(),
                    "r2_delta_sd": r2_delta.std(ddof=0),
                    "r2_delta_median": r2_delta.median(),
                    "r2_delta_min": r2_delta.min(),
                    "r2_delta_max": r2_delta.max(),
                    "model_a_r2_wins": int((r2_delta > 0).sum()),
                    "model_b_r2_wins": int((r2_delta < 0).sum()),
                    "r2_ties": int((r2_delta == 0).sum()),
                    "model_a_r2_win_pct": (r2_delta > 0).mean() * 100,
                    "rmse_delta_mean": rmse_delta.mean(),
                    "rmse_delta_sd": rmse_delta.std(ddof=0),
                    "rmse_delta_median": rmse_delta.median(),
                }
            )
    return pd.DataFrame(rows)


def _integrity_audit(common: pd.DataFrame) -> pd.DataFrame:
    manifest = json.loads((RESULTS_ROOT / "common_splits" / "manifest.json").read_text())
    config = json.loads((REPO_ROOT / "AMF_analysis_ML" / "configs" / "config.json").read_text())
    archived_config = json.loads((ARCHIVE_ROOT / "config_snapshot.json").read_text())
    missing_tasks_path = REPORTS_ROOT / "missing_tasks.csv"
    missing_task_count = 0 if not missing_tasks_path.read_text(encoding="utf-8").strip() else len(pd.read_csv(missing_tasks_path))
    expected = {(response, predictor, split_id) for response in RESPONSE_ORDER for predictor in PREDICTOR_ORDER for split_id in range(1, 101)}
    observed = set(zip(common["response"], common["predictor_set"], common["split_id"], strict=True))
    checks: list[tuple[str, bool, str]] = [
        ("expected_task_count", len(common) == 2400, f"observed={len(common)} expected=2400"),
        ("unique_tasks", not common.duplicated(["experiment_id", "split_id"]).any(), "duplicate task rows=0"),
        ("expected_task_keys", observed == expected, f"missing={len(expected - observed)} extra={len(observed - expected)}"),
        ("missing_tasks_report", missing_task_count == 0, f"missing task rows={missing_task_count}"),
        ("manifest_design", manifest["design"] == "C_100" and manifest["n_splits"] == 100, "manifest=C_100, n_splits=100"),
    ]
    settings = [
        "input_csv", "target_columns", "soil_features", "diversity_feature_sets", "correlation_prune_threshold",
        "random_seed", "random_seed_base", "test_size", "n_folds", "n_iter_randomized_search", "n_perm_repeats",
    ]
    checks.append(("archived_current_settings_match", all(config[key] == archived_config[key] for key in settings), "model settings and predictor definitions unchanged"))
    for response in RESPONSE_ORDER:
        response_scores = common.loc[common["response"] == response]
        checks.append((f"{response}_common_sample_size", response_scores["n_samples"].nunique() == 1, f"n={response_scores['n_samples'].iloc[0]}"))
        for split_id in range(1, 101):
            split_file = RESULTS_ROOT / "common_splits" / response / f"split_{split_id:03d}.csv"
            split_ids = pd.read_csv(split_file).query("subset == 'test'")["sample_id"].astype(str).tolist()
            prediction_ids: list[tuple[str, ...]] = []
            for predictor in PREDICTOR_ORDER:
                task_dir = COMMON_ROOT / f"{response}__{predictor}" / f"split_{split_id:03d}"
                complete = json.loads((task_dir / "complete.json").read_text())
                prediction = pd.read_csv(task_dir / "test_predictions.csv")
                valid = (
                    complete["experiment_id"] == f"{response}__{predictor}"
                    and complete["split_id"] == split_id
                    and complete["smoke_test"] is False
                    and (task_dir / "metrics.json").exists()
                    and (task_dir / "permutation_importance.csv").exists()
                )
                if not valid:
                    checks.append((f"artifact_{response}_{predictor}_{split_id:03d}", False, "task metadata or files invalid"))
                prediction_ids.append(tuple(prediction["sample_id"].astype(str)))
            checks.append((f"{response}_split_{split_id:03d}_matched_test_ids", all(ids == tuple(split_ids) for ids in prediction_ids), f"test_n={len(split_ids)}"))
    data_source = (REPO_ROOT / "AMF_analysis_ML" / "src" / "data.py").read_text(encoding="utf-8")
    checks.append(("its_zero_fill_rule", ".fillna(0.0)" in data_source, "ITS functional-group predictors retain zero-fill rule"))
    amf_test_ids = set(pd.read_csv(RESULTS_ROOT / "common_splits" / "AMF_AMF" / "split_001.csv")["sample_id"].astype(str))
    checks.append(("D122N1_excluded", "D122N1" not in amf_test_ids, "D122N1 absent from AMF common cohort"))
    return pd.DataFrame(checks, columns=["check", "passed", "detail"])


def _running_metrics(common: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for response, response_scores in common.groupby("response", sort=False):
        wide = response_scores.pivot(index="split_id", columns="predictor_set", values="test_r2").loc[:, PREDICTOR_ORDER]
        for n_splits in range(1, 101):
            means = wide.iloc[:n_splits].mean()
            for predictor_set, value in means.items():
                rows.append({"record_type": "model", "response": response, "comparison": predictor_set, "n_splits": n_splits, "r2_mean": value, "r2_rank": means.rank(ascending=False, method="min")[predictor_set]})
            for comparator in ["alpha", "dark", "pool", "pool__completeness", "baseline_only"]:
                delta = wide["alpha__dark"].iloc[:n_splits] - wide[comparator].iloc[:n_splits]
                rows.append({"record_type": "paired_delta", "response": response, "comparison": f"alpha__dark_minus_{comparator}", "n_splits": n_splits, "r2_mean": delta.mean(), "r2_rank": np.nan})
    return pd.DataFrame(rows)


def _predictor_correlations() -> pd.DataFrame:
    metadata = pd.read_csv(REPO_ROOT / "Output_AMF_Metadata" / "darkdivnet_amf_merged_metadata.csv")
    id_column = "SampleID_x" if "SampleID_x" in metadata.columns else "SampleID"
    amf_ids = pd.read_csv(RESULTS_ROOT / "common_splits" / "AMF_AMF" / "split_001.csv")["sample_id"].astype(str)
    subset = metadata.loc[metadata[id_column].astype(str).isin(set(amf_ids)), ["alpha", "dark", "pool", "compl"]].apply(pd.to_numeric, errors="coerce")
    correlation = subset.corr(method="pearson")
    correlation.index.name = "predictor"
    return correlation.reset_index()


def _save_figures(all_models: pd.DataFrame, paired: pd.DataFrame, common: pd.DataFrame, running: pd.DataFrame) -> None:
    figures = OUTPUT_ROOT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    colors = ["#718c6c", "#4c78a8", "#e45756", "#f2a541", "#7f7f7f", "#72b7b2", "#b279a2", "#59a14f"]
    c100 = all_models.loc[all_models["design"] == "C_100"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, response in zip(axes, RESPONSE_ORDER, strict=True):
        subset = c100.loc[c100["response"] == response].sort_values("r2_mean", ascending=True)
        ax.barh([PREDICTOR_LABELS[x] for x in subset["predictor_set"]], subset["r2_mean"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(RESPONSE_LABELS[response])
        ax.set_xlabel("Mean held-out R2")
    fig.tight_layout()
    fig.savefig(figures / "c100_mean_r2_by_response.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, response in zip(axes, RESPONSE_ORDER, strict=True):
        subset = all_models.loc[all_models["response"] == response]
        for predictor in PREDICTOR_ORDER:
            values = subset.loc[subset["predictor_set"] == predictor].set_index("design").reindex(["A_unpaired_10", "B_10", "C_100"])
            ax.plot(range(3), values["r2_mean"], marker="o", label=PREDICTOR_LABELS[predictor])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(3), ["A", "B_10", "C_100"])
        ax.set_title(RESPONSE_LABELS[response])
        ax.set_ylabel("Mean held-out R2")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "design_comparison_mean_r2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    amf = common.loc[common["response"] == "AMF_AMF"].pivot(index="split_id", columns="predictor_set", values="test_r2")
    comparators = ["alpha", "dark", "pool", "pool__completeness", "baseline_only"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot([amf["alpha__dark"] - amf[name] for name in comparators], tick_labels=[PREDICTOR_LABELS[name] for name in comparators], showfliers=False)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Paired R2 difference: alpha + dark minus comparator")
    fig.tight_layout()
    fig.savefig(figures / "amf_paired_delta_r2_distributions.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    amf_running = running.loc[(running["record_type"] == "paired_delta") & (running["response"] == "AMF_AMF")]
    for comparison, subset in amf_running.groupby("comparison", sort=False):
        ax.plot(subset["n_splits"], subset["r2_mean"], label=comparison.replace("alpha__dark_minus_", "vs ").replace("pool__completeness", "pool + completeness"))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Cumulative number of common splits")
    ax.set_ylabel("Cumulative mean paired R2 difference")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "amf_cumulative_paired_delta_r2.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, response in zip(axes, RESPONSE_ORDER, strict=True):
        subset = running.loc[(running["record_type"] == "model") & (running["response"] == response)]
        for predictor in PREDICTOR_ORDER:
            values = subset.loc[subset["comparison"] == predictor]
            ax.plot(values["n_splits"], values["r2_rank"], label=PREDICTOR_LABELS[predictor])
        ax.invert_yaxis()
        ax.set_title(RESPONSE_LABELS[response])
        ax.set_xlabel("Cumulative number of splits")
    axes[0].set_ylabel("Rank by cumulative mean R2 (1 = best)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "cumulative_model_rank_stability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _report(
    all_models: pd.DataFrame,
    paired: pd.DataFrame,
    integrity: pd.DataFrame,
    running: pd.DataFrame,
    correlations: pd.DataFrame,
) -> str:
    c100 = all_models.loc[all_models["design"] == "C_100"]
    amf = paired.loc[(paired["design"] == "C_100") & (paired["response"] == "AMF_AMF")]
    target = amf.loc[(amf["model_a"] == "alpha__dark") & (amf["model_b"] == "pool__completeness")].iloc[0]
    correlation_matrix = correlations.set_index("predictor")
    alpha_pool = correlation_matrix.loc["alpha", "pool"]
    dark_pool = correlation_matrix.loc["dark", "pool"]
    lines = [
        "# Common-Split Random Forest Result Audit",
        "",
        "## Executive Summary",
        "",
        "The common-split C_100 analysis completed with all 2,400 expected non-smoke tasks and no missing tasks. Each response used a fixed eligible cohort across its eight predictor sets, and every candidate model used the same held-out sample IDs for a given response and split. This makes within-response C_100 and B_10 comparisons paired; the archived A analysis is not paired and is contextual only. B_10 is the first ten C_100 splits, so it is nested rather than an independent replication.",
        "",
        "Across the 100 common splits, alpha + dark diversity had the highest mean held-out R2 and lowest mean RMSE for all three responses. The absolute results differ materially by response. AMF diversity had modest positive out-of-sample performance (mean R2 0.208). Alpha + dark exceeded pool + completeness by mean paired R2 0.052 and won 76 of 100 matched partitions, a consistent directional advantage but a modest predictive increment. PLFA had modest performance (mean R2 0.225), but the alpha + dark advantage over alternatives was small and variable. NLFA had negative mean held-out R2 for every predictor set; alpha + dark was least negative, but that relative ranking should not be interpreted as evidence of useful absolute prediction.",
        "",
        "The original unpaired A analysis agreed with C_100 for AMF, where alpha + dark led. It did not agree for NLFA or PLFA: A selected species pool for NLFA and pool + completeness for PLFA. B_10 selected alpha + dark for all responses but was more favorable than C_100 for NLFA. Thus, ten splits did not give stable cross-response rankings, particularly where performance differences were small or absolute performance was weak. These are descriptive repeated-holdout summaries, not independent replication experiments or confirmatory hypothesis tests.",
        "",
        "## Data and Computational Integrity",
        "",
        f"All integrity checks passed: {int(integrity['passed'].sum())}/{len(integrity)}. The audit verified task metadata, metrics, prediction artifacts, saved split membership, common held-out IDs across candidate models, and the empty `missing_tasks.csv`. Cohort sizes were 78 for AMF, 66 for NLFA, and 69 for PLFA. D122N1 is absent from the AMF common cohort. The ITS functional-group zero-fill rule remains present in `src/data.py`. The archived and current config snapshots agree on targets, predictor-set definitions, 80:20 test fraction, seeds, tuning iterations, and correlation-pruning threshold.",
        "",
        "## Overall Comparison",
        "",
        "`all_models_A_B_C.csv` provides the requested side-by-side summary. A uses independently sampled outer holdouts by model, so its ranking differences cannot isolate pairing. B_10 uses the first ten C_100 partitions; its split-level SD is a property of those ten held-out partitions and is not expected to decline merely because C_100 has more splits. Quantiles in the tables describe split-to-split variability, not confidence intervals for mean performance.",
        "",
        "## AMF Diversity",
        "",
        f"Alpha + dark was best by both mean R2 (0.208) and mean RMSE (5.644). Against pool + completeness, it had mean paired delta R2 {target['r2_delta_mean']:.3f}, median {target['r2_delta_median']:.3f}, SD {target['r2_delta_sd']:.3f}, range {target['r2_delta_min']:.3f} to {target['r2_delta_max']:.3f}, and won {int(target['model_a_r2_wins'])}/100 splits. It also exceeded alpha alone by 0.050 mean paired R2 (80 wins), dark alone by 0.073 (82 wins), and species pool by 0.053 (72 wins). These results support a directional alpha + dark advantage, but the leading AMF models remain practically competitive because the increment over pool-based alternatives is near 0.05 R2 and varies among partitions.",
        "",
        f"The AMF-cohort predictor correlations document that these representations are not independent ecological signals: alpha and species pool correlated {alpha_pool:.3f}, while dark diversity and species pool correlated {dark_pool:.3f}. The alpha + dark and pool + completeness comparisons should therefore be interpreted as alternative model representations of overlapping biodiversity information, not a clean single-variable causal contrast.",
        "",
        "## NLFA",
        "",
        "Alpha + dark was the relative C_100 leader (mean R2 -0.023; RMSE 10.547), ahead of species pool by paired mean R2 0.049 with 69 wins. However, all candidate models had negative mean held-out R2. The original A species-pool ranking and the favorable B_10 ranking therefore do not validate a reliable NLFA predictor representation. Treat NLFA as a null or non-predictive out-of-sample result under this workflow.",
        "",
        "## PLFA",
        "",
        "Alpha + dark was the C_100 numerical leader (mean R2 0.225; RMSE 3.715), exceeding pool + completeness by paired mean R2 0.049 with 70 wins and baseline_only by 0.039 with 64 wins. The gains are modest relative to split-level variation, and A instead ranked pool + completeness highest by R2. The evidence supports a cautious PLFA association, not a strong claim that one plant-diversity representation is definitively superior.",
        "",
        "## Split-Count Sensitivity",
        "",
        "`running_mean_metrics.csv` and the cumulative figures show descriptive Monte Carlo trajectories for every prefix of C_100. At 10, 20, 30, 50, 75, and 100 splits, alpha + dark ranked first for AMF and PLFA at every checkpoint; it also ranked first for NLFA except at 30 splits, where alpha led. AMF alpha + dark retained rank 1 at every prefix after split 10. Its cumulative paired advantage over pool + completeness was positive but declined from 0.086 at 30 splits to 0.052 at 100. The first ten splits favored alpha + dark for all responses, but the NLFA mean changed from positive in B_10 to negative in C_100. A visually stable running mean is not evidence of convergence or independent validation because holdouts overlap.",
        "",
        "## Implications for Manuscript",
        "",
        "| Claim | Classification | Basis |",
        "|---|---|---|",
        "| Regional species pool is strongest across all three responses | NOT SUPPORTED | C_100 selects alpha + dark by mean R2 and RMSE for all three responses. |",
        "| Local plant richness is not retained in the best models | NOT SUPPORTED | Alpha is part of the leading alpha + dark representation; RF fitting here is not a variable-selection test. |",
        "| Plant-diversity metrics improve beyond environment + ITS | PARTIALLY SUPPORTED | Clear for AMF, modest for PLFA, and only relative rather than useful absolute prediction for NLFA. |",
        "| Alpha + dark is the strongest AMF representation | SUPPORTED | It leads C_100 by R2 and RMSE and wins 76/100 partitions against pool + completeness, with qualified effect-size language. |",
        "| NLFA and PLFA respond differently from AMF diversity | PARTIALLY SUPPORTED | NLFA is non-predictive in absolute held-out performance; PLFA is modest, while AMF is positive but modest. |",
        "",
        "## Remaining Limitations",
        "",
        "Small test sets (AMF 16, NLFA 14, PLFA 14) make split scores variable. Repeated holdouts overlap and should not be treated as independent replicates for p-values. Splits are not spatially blocked, so spatial non-independence remains unresolved. The conclusions also retain the ITS q1 construction and zero-fill assumptions; neither was altered or tested here.",
        "",
        "## Recommended Next Steps",
        "",
        "Prioritize the planned ITS q0/q1 and low-read/zero-fill sensitivity analyses. Do not pursue arbitrary additional tuning. Any manuscript revision should present C_100 as primary, describe B_10 as nested sensitivity, state the limited absolute NLFA predictability, and avoid categorical claims of alpha + dark superiority where practical differences are small.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    archive = _archive_scores()
    common = _common_scores()
    integrity = _integrity_audit(common)
    if not integrity["passed"].all():
        failed = integrity.loc[~integrity["passed"], "check"].tolist()
        raise RuntimeError(f"Integrity audit failed: {failed}")
    all_models = pd.concat(
        [_summary(archive, "A_unpaired_10"), _summary(common.loc[common["split_id"] <= 10], "B_10"), _summary(common, "C_100")],
        ignore_index=True,
    )
    paired = pd.concat([_paired(common, "B_10", 10), _paired(common, "C_100", 100)], ignore_index=True)
    running = _running_metrics(common)
    correlations = _predictor_correlations()
    all_models.to_csv(OUTPUT_ROOT / "all_models_A_B_C.csv", index=False)
    paired.to_csv(OUTPUT_ROOT / "paired_comparisons_all.csv", index=False)
    for response, name in [("AMF_AMF", "amf"), ("nlfa_16_1w5", "nlfa"), ("plfa_s16_1w5", "plfa")]:
        paired.loc[paired["response"] == response].to_csv(OUTPUT_ROOT / f"{name}_detailed_comparisons.csv", index=False)
        for design in ["B_10", "C_100"]:
            subset = paired.loc[(paired["response"] == response) & (paired["design"] == design)]
            matrix = pd.DataFrame(0.0, index=PREDICTOR_ORDER, columns=PREDICTOR_ORDER)
            for row in subset.itertuples(index=False):
                matrix.loc[row.model_a, row.model_b] = row.r2_delta_mean
                matrix.loc[row.model_b, row.model_a] = -row.r2_delta_mean
            matrix.index.name = "model_a"
            matrix.to_csv(OUTPUT_ROOT / f"paired_delta_r2_matrix_{name}_{design}.csv")
    checkpoints = running.loc[running["n_splits"].isin([10, 20, 30, 50, 75, 100])].copy()
    running.to_csv(OUTPUT_ROOT / "running_mean_metrics.csv", index=False)
    checkpoints.to_csv(OUTPUT_ROOT / "ranking_stability.csv", index=False)
    integrity.to_csv(OUTPUT_ROOT / "integrity_audit.csv", index=False)
    correlations.to_csv(OUTPUT_ROOT / "amf_plant_predictor_correlations.csv", index=False)
    conclusion = pd.DataFrame(
        [
            ("regional species pool strongest across all responses", "NOT SUPPORTED"),
            ("local plant richness is not retained in best models", "NOT SUPPORTED"),
            ("plant diversity improves beyond environment plus ITS", "PARTIALLY SUPPORTED"),
            ("alpha plus dark is strongest AMF representation", "SUPPORTED"),
            ("NLFA and PLFA differ from AMF diversity", "PARTIALLY SUPPORTED"),
        ],
        columns=["conclusion", "classification"],
    )
    conclusion.to_csv(OUTPUT_ROOT / "conclusion_audit.csv", index=False)
    _save_figures(all_models, paired, common, running)
    (OUTPUT_ROOT / "model_comparison_report.md").write_text(_report(all_models, paired, integrity, running, correlations), encoding="utf-8")
    print(f"Wrote audit package to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
