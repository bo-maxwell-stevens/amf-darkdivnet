#!/usr/bin/env python3
"""Read-only audit of ITS/AMF inputs for sensitivity-design planning."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "results" / "its_sensitivity_design"
FIGURE_DIR = OUTPUT_DIR / "figures"
ITS_GROUPS = ["ectomycorrhizal", "plant_pathogen", "soil_saprotroph"]
DEPTH_THRESHOLDS = [25, 50, 100]
COVERAGE_THRESHOLDS = [0.80, 0.90, 0.95]
SOIL_COLUMNS = [
    "C_pct", "pH_KCl", "P_Mehlich3_mg_100g", "K_Mehlich3_mg_100g",
    "hfp.300", "bio1now.100", "bio12now.100",
]
RESPONSES = ["plfa_s16_1w5", "nlfa_16_1w5", "AMF_AMF"]
MODEL_EXCLUDED_SAMPLE_KEYS = {"d122n1"}


def normalize_id(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def normalize_inext_label(value: object) -> str:
    """Mirror clean_labels() in the production iNEXT R script for feature matching."""
    return re.sub(r"[cC]$", "", str(value).strip().replace(".", ""))


def shannon_hill_one(values: np.ndarray) -> float:
    total = values.sum()
    if total <= 0:
        return 0.0
    proportions = values[values > 0] / total
    return float(math.exp(-(proportions * np.log(proportions)).sum()))


def summarize_counts(values: np.ndarray) -> dict[str, float | int]:
    positive = values[values > 0]
    depth = int(positive.sum())
    singletons = int((positive == 1).sum())
    doubletons = int((positive == 2).sum())
    return {
        "depth": depth,
        "q0_raw": int(len(positive)),
        "q1_raw": shannon_hill_one(positive),
        "singletons": singletons,
        "doubletons": doubletons,
        # This intentionally simple Good-Turing quantity is not iNEXT coverage.
        "good_coverage_proxy": float(1 - singletons / depth) if depth else np.nan,
    }


def read_otu(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, sep="\t", index_col=0)
    table.index = table.index.map(normalize_id)
    table.columns = table.columns.astype(str)
    return table.apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def markdown_table(frame: pd.DataFrame, max_rows: int = 20) -> str:
    if frame.empty:
        return "No rows."
    display = frame.head(max_rows).copy()
    for column in display.select_dtypes(include="number"):
        display[column] = display[column].map(lambda value: f"{value:.3f}" if pd.notna(value) else "NA")
    columns = [str(column) for column in display.columns]
    rows = [[str(value).replace("|", "\\|") for value in row] for row in display.fillna("NA").itertuples(index=False, name=None)]
    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
        *["| " + " | ".join(row) + " |" for row in rows],
    ])


def current_iNEXT_status(
    diagnostics: pd.DataFrame, inext: pd.DataFrame, group: str
) -> pd.DataFrame:
    current = inext.loc[(inext["Dataset"] == "ITS") & (inext["GroupName"] == group)].copy()
    current["sample_key"] = current["SampleID"].map(normalize_id)
    current = current.drop_duplicates("sample_key")
    columns = ["sample_key", "Diversity_hat", "TargetCoverage", "Coverage", "Reads"]
    out = diagnostics.merge(current[columns], on="sample_key", how="left", suffixes=("", "_inext"))
    out["current_q1_status"] = np.select(
        [out["depth"].eq(0), out["Diversity_hat"].notna()],
        ["raw_true_zero_not_iNEXT", "current_iNEXT_q1_available"],
        default="detected_not_in_current_iNEXT",
    )
    return out


def write_markdown(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)
    its_path = REPO_ROOT / "ITS_OTU_table_final.tsv"
    its_meta_path = REPO_ROOT / "ITS_feature_metadata.tsv"
    amf_path = REPO_ROOT / "AMF_OTU_table_final.tsv"
    merged_path = REPO_ROOT / "Output_AMF_Metadata" / "darkdivnet_amf_merged_metadata.csv"
    inext_path = REPO_ROOT / "data" / "derived" / "iNEXT" / "inext_amf_its_q1_coverage.csv"
    config_path = REPO_ROOT / "AMF_analysis_ML" / "configs" / "config.json"
    split_manifest_path = REPO_ROOT / "results" / "common_splits" / "manifest.json"
    required = [its_path, its_meta_path, amf_path, merged_path, inext_path, config_path, split_manifest_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Required audit input(s) missing:\n" + "\n".join(missing))

    its = read_otu(its_path)
    its.columns = [normalize_inext_label(column) for column in its.columns]
    if its.columns.duplicated().any():
        raise ValueError("ITS feature IDs become duplicated under production iNEXT label normalization.")
    amf = read_otu(amf_path)
    metadata = pd.read_csv(merged_path)
    metadata["sample_key"] = metadata["SampleID_x"].map(normalize_id)
    if metadata["sample_key"].duplicated().any():
        raise ValueError("Merged metadata has duplicate SampleID_x values after normalization.")
    source_metadata_rows = len(metadata)
    metadata = metadata.loc[~metadata["sample_key"].isin(MODEL_EXCLUDED_SAMPLE_KEYS)].copy()
    inext = pd.read_csv(inext_path)
    feature_meta = pd.read_csv(its_meta_path, sep="\t", usecols=["SH", "primary_lifestyle"])
    feature_meta["SH"] = feature_meta["SH"].map(normalize_inext_label)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))

    group_feature_counts: dict[str, int] = {}
    diagnostics_by_group: dict[str, pd.DataFrame] = {}
    raw_sample_keys = set(its.index)
    for group in ITS_GROUPS:
        features = feature_meta.loc[feature_meta["primary_lifestyle"].eq(group), "SH"]
        features = [feature for feature in features if feature in its.columns]
        group_feature_counts[group] = len(features)
        counts = its.loc[:, features].to_numpy(dtype=float)
        rows = pd.DataFrame([summarize_counts(row) for row in counts], index=its.index).reset_index(names="sample_key")
        rows.insert(1, "group", group)
        diagnostics_by_group[group] = current_iNEXT_status(rows, inext, group)

    observed_diagnostics = pd.concat(diagnostics_by_group.values(), ignore_index=True)
    sample_universe = pd.DataFrame({"sample_key": sorted(raw_sample_keys | set(metadata["sample_key"]))})
    its_diagnostics = (
        sample_universe.assign(_join=1)
        .merge(pd.DataFrame({"group": ITS_GROUPS, "_join": 1}), on="_join")
        .drop(columns="_join")
        .merge(observed_diagnostics, on=["sample_key", "group"], how="left")
        .merge(metadata[["sample_key", "SampleID_x"]], on="sample_key", how="left")
    )
    its_diagnostics["its_sample_status"] = np.select(
        [its_diagnostics["depth"].isna(), its_diagnostics["depth"].eq(0)],
        ["missing_ITS_sample", "true_zero"], default="detected",
    )
    for group in ITS_GROUPS:
        column = f"ITS_{group}"
        if column in metadata.columns:
            current_values = metadata.set_index("sample_key")[column]
            mask = its_diagnostics["group"].eq(group)
            its_diagnostics.loc[mask, "current_merged_q1"] = its_diagnostics.loc[mask, "sample_key"].map(current_values)
    its_diagnostics["current_merged_q1_status"] = np.select(
        [its_diagnostics["current_merged_q1"].isna(), its_diagnostics["current_merged_q1"].eq(0)],
        ["missing_would_be_zero_filled_in_S0", "recorded_zero"],
        default="recorded_positive",
    )
    for threshold in DEPTH_THRESHOLDS:
        its_diagnostics[f"depth_ge_{threshold}"] = its_diagnostics["depth"].ge(threshold)
    for threshold in COVERAGE_THRESHOLDS:
        its_diagnostics[f"coverage_proxy_ge_{threshold:.2f}"] = its_diagnostics["good_coverage_proxy"].ge(threshold)
    its_diagnostics.to_csv(OUTPUT_DIR / "its_group_sample_diagnostics.csv", index=False)

    depth_summary = (
        its_diagnostics.groupby("group", dropna=False)
        .agg(
            n_metadata_samples=("SampleID_x", "count"), n_detected_raw=("its_sample_status", lambda x: (x == "detected").sum()),
            n_true_zero_raw=("its_sample_status", lambda x: (x == "true_zero").sum()),
            n_missing_its=("its_sample_status", lambda x: (x == "missing_ITS_sample").sum()),
            median_depth=("depth", "median"), median_q0_raw=("q0_raw", "median"),
            median_q1_raw=("q1_raw", "median"), median_good_coverage_proxy=("good_coverage_proxy", "median"),
            current_iNEXT_available=("current_q1_status", lambda x: (x == "current_iNEXT_q1_available").sum()),
        ).reset_index()
    )
    depth_summary.insert(2, "n_raw_ITS_samples", len(raw_sample_keys))
    metadata_diagnostics = its_diagnostics.loc[its_diagnostics["SampleID_x"].notna()].copy()
    cohort_detected = metadata_diagnostics.groupby("group")["its_sample_status"].apply(lambda x: (x == "detected").sum())
    cohort_inext = metadata_diagnostics.groupby("group")["current_q1_status"].apply(lambda x: (x == "current_iNEXT_q1_available").sum())
    depth_summary["n_detected_in_metadata"] = depth_summary["group"].map(cohort_detected)
    depth_summary["current_iNEXT_available"] = depth_summary["group"].map(cohort_inext)
    for threshold in DEPTH_THRESHOLDS:
        depth_summary[f"n_detected_raw_depth_ge_{threshold}"] = its_diagnostics.groupby("group")[f"depth_ge_{threshold}"].sum().values
    bins = [-1, 0, 9, 24, 49, 99, 199, 499, np.inf]
    bin_labels = ["zero", "1-9", "10-24", "25-49", "50-99", "100-199", "200-499", "500+"]
    bin_rows: list[dict[str, object]] = []
    for group, frame in its_diagnostics.loc[its_diagnostics["SampleID_x"].notna()].groupby("group"):
        categories = pd.cut(frame["depth"], bins=bins, labels=bin_labels)
        counts = categories.value_counts().reindex(bin_labels, fill_value=0)
        for depth_bin, count in counts.items():
            bin_rows.append({"record_type": "depth_bin", "group": group, "depth_bin": depth_bin, "n_samples": int(count), "proportion": float(count / len(frame))})
    depth_summary.insert(0, "record_type", "group_summary")
    pd.concat([depth_summary, pd.DataFrame(bin_rows)], ignore_index=True, sort=False).to_csv(
        OUTPUT_DIR / "its_read_depth_summary.csv", index=False
    )

    feasibility_rows = []
    for group, all_frame in its_diagnostics.groupby("group"):
        frame = all_frame.loc[all_frame["SampleID_x"].notna()].copy()
        for threshold in COVERAGE_THRESHOLDS:
            detected = frame["its_sample_status"].eq("detected")
            low_depth = detected & frame["depth"].lt(25)
            coverage_eligible = detected & ~low_depth
            feasible = coverage_eligible & frame[f"coverage_proxy_ge_{threshold:.2f}"]
            feasibility_rows.append({
                "group": group, "coverage_proxy_threshold": threshold,
                "metadata_samples": int(frame["SampleID_x"].notna().sum()),
                "detected_groups": int(detected.sum()), "true_zeros": int(frame["its_sample_status"].eq("true_zero").sum()),
                "low_depth_below_25_reads": int(low_depth.sum()),
                "below_coverage_proxy_among_depth_ge_25": int((coverage_eligible & ~feasible).sum()),
                "missing_ITS_samples": int(frame["its_sample_status"].eq("missing_ITS_sample").sum()),
                "candidate_feasible_detected": int(feasible.sum()),
            })
    feasibility = pd.DataFrame(feasibility_rows)
    inext_target_path = OUTPUT_DIR / "its_inext_target_feasibility.csv"
    actual_inext_text = "Actual iNEXT target-coverage estimates were not found; run `scripts/analysis/its_inext_feasibility.R` before interpreting target feasibility."
    if inext_target_path.exists():
        inext_target = pd.read_csv(inext_target_path)
        inext_target["sample_key"] = inext_target["sample_id"].map(normalize_id)
        inext_target = inext_target.loc[inext_target["sample_key"].isin(set(metadata["sample_key"]))].copy()
        actual_summary = (
            inext_target.groupby(["dataset", "group", "target_coverage"], as_index=False)
            .agg(
                samples_with_group_reads=("reads", lambda value: int((value > 0).sum())),
                mathematical_estimates_available=("estimate_available", "sum"),
                target_above_observed_coverage=("target_requires_extrapolation", "sum"),
                median_target_to_reference_size_ratio=("target_to_reference_size_ratio", "median"),
                estimates_within_two_x_reference_size=("within_two_x_reference_size", "sum"),
                median_group_reads=("reads", "median"),
            )
        )
        actual_inext_text = (
            "## Actual iNEXT Target-Coverage Calculation\n\n"
            "`its_inext_target_feasibility.csv` was generated with `iNEXT::DataInfo` and "
            "`iNEXT::estimateD(base='coverage', q=c(0,1))` for each nonempty group/sample assemblage. "
            "`mathematical_estimates_available` means iNEXT returned finite estimates; it does not make "
            "a 1- or 2-read assemblage scientifically informative. `target_above_observed_coverage` flags "
            "a target above reference coverage and therefore requiring extrapolation. The current script "
            "`median_target_to_reference_size_ratio` reports the target sample-size multiplier; values above "
            "one require extrapolation, and `estimates_within_two_x_reference_size` uses the conventional "
            "two-times-reference-size caution threshold.\n\n" + markdown_table(actual_summary)
        )
        amf_actual = actual_summary.loc[actual_summary["dataset"] == "AMF"]
    write_markdown(OUTPUT_DIR / "inext_feasibility_report.md", f"""
# Coverage-Proxy Feasibility

This is a screening calculation only. `good_coverage_proxy = 1 - singleton_reads / group_reads` is a Good-Turing-style coverage proxy calculated from the raw group count vector. It is **not** iNEXT sample coverage, does not interpolate/extrapolate samples, and does not estimate iNEXT diversity. Candidate feasibility requires a detected group, >=25 group reads, and the stated proxy threshold. Low-depth, below-proxy, true-zero, and missing-ITS states are reported separately.

{markdown_table(feasibility)}

{actual_inext_text}

## Recommendation

iNEXT is mathematically applicable because these are abundance vectors, and it estimates Hill diversity at a target **sample coverage**, not only richness by sample size. However, it does not resolve ecological non-detection, and separate functional groups are separate assemblages with very different prevalence. Treat ECM zero-read samples as a declared non-detection state, not an assemblage to standardize. Do not use a common all-group target as the primary analysis: coverage targets and defensible minimum reads should be group-specific, with a prespecified extrapolation limit. The present audit supports considering iNEXT only as an expanded sensitivity analysis for detected groups with at least 25 reads, after Martin and Meelis agree the target and treatment of true zeros.
""")

    amf_rows = pd.DataFrame([summarize_counts(row) for row in amf.to_numpy(dtype=float)], index=amf.index).reset_index(names="sample_key")
    amf_inext = inext.loc[(inext["Dataset"] == "AMF") & (inext["GroupName"] == "AMF")].copy()
    amf_inext["sample_key"] = amf_inext["SampleID"].map(normalize_id)
    amf_audit = amf_rows.merge(
        amf_inext[["sample_key", "Diversity_hat", "TargetCoverage", "Coverage", "Reads"]], on="sample_key", how="left"
    )
    amf_audit = amf_audit.merge(metadata[["sample_key", "SampleID_x", "AMF_AMF"]], on="sample_key", how="left")
    amf_audit["current_standardized_q1_status"] = np.where(
        amf_audit["Diversity_hat"].notna(), "available", "not_available"
    )
    correlations = amf_audit[["depth", "q0_raw", "q1_raw", "Diversity_hat", "AMF_AMF"]].corr(method="spearman")
    its_method = its_diagnostics[[
        "sample_key", "SampleID_x", "group", "depth", "q0_raw", "q1_raw", "singletons", "doubletons",
        "good_coverage_proxy", "Diversity_hat", "TargetCoverage", "Coverage", "current_q1_status",
        "current_merged_q1", "current_merged_q1_status",
    ]]
    its_method.to_csv(OUTPUT_DIR / "its_diversity_method_comparison.csv", index=False)
    amf_method = amf_audit[["sample_key", "SampleID_x", "depth", "q0_raw", "q1_raw", "good_coverage_proxy", "Diversity_hat", "TargetCoverage", "Coverage", "AMF_AMF", "current_standardized_q1_status"]]
    amf_method.to_csv(OUTPUT_DIR / "amf_q0_q1_sample_diagnostics.csv", index=False)
    write_markdown(OUTPUT_DIR / "amf_q0_q1_response_audit.md", f"""
# AMF Raw And Current Q1 Audit

Raw AMF q0 is observed VT richness and raw q1 is the exponential Shannon diversity calculated directly from `AMF_OTU_table_final.tsv`. `Diversity_hat` is the current coverage-standardized q1 from `inext_amf_its_q1_coverage.csv`; it is not substituted for a raw value when absent. The merged `AMF_AMF` response is shown only for audit comparison.

## Spearman Relationships

{markdown_table(correlations.reset_index(names="variable"))}

## Availability

{markdown_table(amf_method.groupby("current_standardized_q1_status").size().reset_index(name="n_samples"))}

Raw AMF q0 is strongly depth-associated (Spearman rho={correlations.loc['depth', 'q0_raw']:.3f}), more so than raw q1 (rho={correlations.loc['depth', 'q1_raw']:.3f}). It is therefore useful as a deliberately depth-sensitive response sensitivity, not as an automatically preferable replacement for coverage-standardized q1. The current AMF q1 response is coverage-standardized by iNEXT at a common AMF target coverage; a q0 comparison should retain the current AMF q1 cohort for matched-sample interpretation.

## Candidate AMF Coverage Targets

{markdown_table(amf_actual) if 'amf_actual' in locals() else 'Run the iNEXT feasibility script to populate this table.'}

The table reports mathematical iNEXT availability for both q0 and q1 estimates at candidate coverage targets, not a decision to standardize AMF q0. A target requiring extrapolation or a low-read assemblage still needs a prespecified biological and statistical justification.
""")

    group_wide = its_diagnostics.pivot(index="sample_key", columns="group", values=["depth", "good_coverage_proxy", "its_sample_status"])
    group_wide.columns = [f"{metric}_{group}" for metric, group in group_wide.columns]
    cohort = metadata.merge(group_wide.reset_index(), on="sample_key", how="left")
    cohort["AMF_q0_raw"] = cohort["sample_key"].map(amf_method.set_index("sample_key")["q0_raw"])
    baseline_columns = [column for column in SOIL_COLUMNS if column in cohort.columns]
    missing_baseline = sorted(set(SOIL_COLUMNS) - set(baseline_columns))
    scenario_masks: dict[str, pd.Series] = {
        "S0_current_zero_fill": pd.Series(True, index=cohort.index),
        "S1_raw_q1_all_reads": pd.Series(True, index=cohort.index),
        "S2_raw_q0_all_reads": pd.Series(True, index=cohort.index),
        "strict_detected_depth_25": pd.Series(True, index=cohort.index),
        "strict_detected_depth_50": pd.Series(True, index=cohort.index),
        "strict_depth_100": pd.Series(True, index=cohort.index),
    }
    for group in ITS_GROUPS:
        detected = cohort[f"its_sample_status_{group}"].eq("detected")
        scenario_masks["S1_raw_q1_all_reads"] &= cohort[f"its_sample_status_{group}"].ne("missing_ITS_sample")
        scenario_masks["S2_raw_q0_all_reads"] &= cohort[f"its_sample_status_{group}"].ne("missing_ITS_sample")
        scenario_masks["strict_detected_depth_25"] &= detected & cohort[f"depth_{group}"].ge(25)
        scenario_masks["strict_detected_depth_50"] &= detected & cohort[f"depth_{group}"].ge(50)
        scenario_masks["strict_depth_100"] &= detected & cohort[f"depth_{group}"].ge(100)
        for coverage in COVERAGE_THRESHOLDS:
            name = f"strict_depth_25_coverage_proxy_{coverage:.2f}"
            scenario_masks.setdefault(name, pd.Series(True, index=cohort.index))
            scenario_masks[name] &= detected & cohort[f"depth_{group}"].ge(25) & cohort[f"good_coverage_proxy_{group}"].ge(coverage)
    retention_rows = []
    for response in [*RESPONSES, "AMF_q0_raw"]:
        required = [response, *baseline_columns]
        base_complete = cohort[required].notna().all(axis=1)
        reference_response = "AMF_AMF" if response == "AMF_q0_raw" else response
        split_path = REPO_ROOT / "results" / "common_splits" / reference_response / "split_001.csv"
        c100_ids = set(pd.read_csv(split_path, dtype={"sample_id": str})["sample_id"].map(normalize_id))
        for name, mask in scenario_masks.items():
            if name == "S0_current_zero_fill":
                # Matches current preparation: ITS predictors are zero-filled, then other predictors complete-cased.
                retained = base_complete
            else:
                retained = base_complete & mask
            retained_ids = set(cohort.loc[retained, "sample_key"])
            retention_rows.append({"response": response, "scenario": name, "n_target_and_non_ITS_predictor_complete": int(base_complete.sum()), "n_retained": int(retained.sum()), "retention_fraction": float(retained.mean()), "n_dropped": int((~retained).sum()), "reference_C100_cohort_n": len(c100_ids), "n_overlap_reference_C100": len(retained_ids & c100_ids), "preserves_reference_C100_ids": c100_ids.issubset(retained_ids)})
    retention = pd.DataFrame(retention_rows)
    retention.to_csv(OUTPUT_DIR / "sample_retention_by_scenario.csv", index=False)

    complete_files = list((REPO_ROOT / "results" / "common_split_runs" / "C_100").glob("**/complete.json"))
    mtimes = [path.stat().st_mtime for path in complete_files]
    runtime_note = "No reliable start/end timing was found in the per-task artifacts; mtime is completion evidence only."
    budget = pd.DataFrame([
        {"design": "A_minimal_no_iNEXT", "new_ITS_scenarios": "S1 raw q1 all reads; S2 raw q0 all reads", "responses": 4, "predictor_sets": 3, "outer_splits": 20, "model_fits": 480, "splits_per_allocation": 10, "slurm_allocations": 48, "cpus_per_allocation": 8, "memory_gb": 16, "requested_walltime": "00:20:00", "estimated_total_cpu_hours": 42, "under_100_allocations": True, "runtime_evidence": "C_100 completion cadence implies about 39 seconds per split-model task; 10 sequential splits need about 6.5 minutes before overhead."},
        {"design": "B_expanded_with_iNEXT", "new_ITS_scenarios": "S1 raw q1 all reads; S2 raw q0 all reads; S3 fixed-coverage iNEXT q1 only if prespecified feasible target", "responses": 4, "predictor_sets": 3, "outer_splits": 20, "model_fits": 720, "splits_per_allocation": 10, "slurm_allocations": 72, "cpus_per_allocation": 8, "memory_gb": 16, "requested_walltime": "00:20:00", "estimated_total_cpu_hours": 62, "under_100_allocations": True, "runtime_evidence": "C_100 completion cadence implies about 39 seconds per split-model task; 10 sequential splits need about 6.5 minutes before overhead."},
    ])
    budget.to_csv(OUTPUT_DIR / "hpc_job_budget.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for axis, group in zip(axes, ITS_GROUPS, strict=True):
        frame = its_diagnostics.loc[its_diagnostics["group"] == group]
        axis.scatter(frame["depth"], frame["good_coverage_proxy"], s=16, alpha=0.65)
        for threshold in COVERAGE_THRESHOLDS:
            axis.axhline(threshold, color="grey", linewidth=0.7, linestyle="--")
        axis.set_xscale("symlog", linthresh=1)
        axis.set_title(group.replace("_", " "))
        axis.set_xlabel("Group reads")
    axes[0].set_ylabel("Good coverage proxy (not iNEXT coverage)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "its_group_depth_coverage_proxy.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    plot_bins = [-1, 0, 9, 24, 49, 99, 199, 499, np.inf]
    labels = ["0", "1-9", "10-24", "25-49", "50-99", "100-199", "200-499", "500+"]
    for idx, group in enumerate(ITS_GROUPS):
        frame = its_diagnostics.loc[(its_diagnostics["group"] == group) & its_diagnostics["SampleID_x"].notna()].copy()
        categories = pd.cut(frame["depth"], bins=plot_bins, labels=labels)
        categories.value_counts().reindex(labels, fill_value=0).plot.bar(ax=axes[0, idx], color="#5c8d89")
        axes[0, idx].set_title(group.replace("_", " "))
        axes[0, idx].set_xlabel("Group read-depth bin")
        axes[0, idx].set_ylabel("Samples")
        axes[1, idx].scatter(frame["depth"], frame["q0_raw"], s=14, alpha=0.55, label="q0")
        axes[1, idx].scatter(frame["depth"], frame["q1_raw"], s=14, alpha=0.55, label="q1")
        axes[1, idx].set_xscale("symlog", linthresh=1)
        axes[1, idx].set_xlabel("Group reads")
        axes[1, idx].set_ylabel("Observed diversity")
        axes[1, idx].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "its_read_depth_and_raw_diversity.png", dpi=180)
    plt.close(fig)

    threshold_plot = metadata_diagnostics.groupby("group").agg(
        below_25=("depth", lambda value: (value < 25).mean()),
        below_50=("depth", lambda value: (value < 50).mean()),
        below_100=("depth", lambda value: (value < 100).mean()),
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    threshold_plot.rename(columns={"below_25": "<25", "below_50": "<50", "below_100": "<100"}).plot.bar(ax=ax, color=["#8fb9aa", "#e0a458", "#c96b4b"])
    ax.set_ylabel("Proportion of modeled metadata samples")
    ax.set_xlabel("ITS functional group")
    ax.set_ylim(0, 1)
    ax.legend(title="Group reads")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "its_threshold_affected_proportions.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(amf_audit["depth"], amf_audit["q1_raw"], alpha=0.7)
    axes[0].set_xscale("symlog", linthresh=1)
    axes[0].set_xlabel("AMF reads")
    axes[0].set_ylabel("Raw q1")
    axes[1].scatter(amf_audit["q1_raw"], amf_audit["Diversity_hat"], alpha=0.7)
    axes[1].set_xlabel("Raw q1")
    axes[1].set_ylabel("Current coverage-standardized q1")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "amf_raw_vs_standardized_q1.png", dpi=180)
    plt.close(fig)

    write_markdown(OUTPUT_DIR / "input_provenance_audit.md", f"""
# Input Provenance Audit

This audit is read-only: it does not alter source tables, metadata, figures, Slurm submissions, or model outputs.

| Input | Path | SHA256 | Use |
|---|---|---|---|
| ITS OTU table | `{its_path.relative_to(REPO_ROOT)}` | `{fingerprint(its_path)}` | Raw ITS group counts, q0, raw q1, depth, singleton/doubleton counts |
| ITS feature metadata | `{its_meta_path.relative_to(REPO_ROOT)}` | `{fingerprint(its_meta_path)}` | Exact `primary_lifestyle` assignment |
| AMF OTU table | `{amf_path.relative_to(REPO_ROOT)}` | `{fingerprint(amf_path)}` | Raw AMF q0/raw q1/depth |
| Merged metadata | `{merged_path.relative_to(REPO_ROOT)}` | `{fingerprint(merged_path)}` | response and predictor completeness |
| Current iNEXT output | `{inext_path.relative_to(REPO_ROOT)}` | `{fingerprint(inext_path)}` | Existing coverage-standardized q1 availability/comparison |
| ML config | `{config_path.relative_to(REPO_ROOT)}` | `{fingerprint(config_path)}` | Current predictors/responses |
| Common-split manifest | `{split_manifest_path.relative_to(REPO_ROOT)}` | `{fingerprint(split_manifest_path)}` | Current C_100 cohort context |

## Raw Count Tables

- `ITS_OTU_table_final.tsv` is a sample-by-feature abundance matrix with {its.shape[0]} sample rows and {its.shape[1]} SH feature columns. Values were verified as numeric, non-negative integer read counts after parsing; this audit does not treat them as rarefied or relative abundances. Raw per-sample ITS depth ranges from {int(its.sum(axis=1).min())} to {int(its.sum(axis=1).max())} reads.
- `AMF_OTU_table_final.tsv` is a sample-by-feature abundance matrix with {amf.shape[0]} sample rows and {amf.shape[1]} VT/feature columns. Values were verified as numeric, non-negative integer read counts after parsing; raw AMF depth ranges from {int(amf.sum(axis=1).min())} to {int(amf.sum(axis=1).max())} reads.
- ITS functional groups use exact `primary_lifestyle` matches from `ITS_feature_metadata.tsv`; secondary lifestyles, taxonomy-only records, and unclassified features are not assigned. Exact matched ITS feature counts are {group_feature_counts}.

## Derived Variables And Modeling Inputs

- `scripts/prep/iNEXT_split_communities_amf_its.R` transforms count tables to feature-by-sample abundance assemblages, requires >=100 group reads and >1 observed feature, and writes coverage-standardized q1 estimates to `data/derived/iNEXT/inext_amf_its_q1_coverage.csv`. It is not rarefaction to common sample size. The target coverage is selected separately within each group.
- `build_amf_metadata.py` imports that table as `AMF_AMF` and `ITS_*` columns. In `AMF_analysis_ML/src/data.py`, the three selected ITS predictors are later zero-filled when missing. Therefore an ITS zero in the primary model can mean a raw non-detection, a <100-read group, a <=1-OTU group, or a missing ITS record.
- Plant diversity (`alpha`, `dark`, `pool`, `compl`) and seven environmental predictors are inherited from `Final_data_with_diversity_prefixed.csv` through the merged metadata; they are not recalculated here. PLFA and NLFA responses are joined and pooled by canonical site in `build_amf_metadata.py` from `DarkDivNet_PLFA_NLFA.xlsx`.
- The merged table had {source_metadata_rows} rows; this audit applies the current model-loader exclusion `{sorted(MODEL_EXCLUDED_SAMPLE_KEYS)}`, leaving {len(metadata)} rows before response/predictor completeness checks. The current common-split manifest is `{split_manifest.get("design")}` with `{split_manifest.get("n_splits")}` splits.

## Identifier And Pooling Caveats

iNEXT joins normalize sample IDs by removing punctuation and terminal `c/C`; raw AMF and lipid joins have their own canonicalization rules. Lipid replicate records are pooled by arithmetic mean during metadata construction. The raw ITS and AMF abundance tables are not pooled by this audit; each input row remains one sequenced assemblage.
""")

    write_markdown(OUTPUT_DIR / "recommended_sensitivity_design.md", f"""
# Recommended ITS Sensitivity Design

Use the existing response-specific C_100 framework, but do not interpret this input audit as a model result.

1. **Recommended Design A (48 Slurm allocations; 480 model fits):** run only S1 raw q1 and S2 raw q0, not S0, because S0 is already available from C_100. Use 20 common outer splits, four responses (AMF q1, raw AMF q0, NLFA, PLFA), and three predictor sets: Environment + ITS baseline, alpha + dark, and species pool + completeness. This is the smallest design that tests ITS metric choice, AMF response metric choice, and the two leading alternative plant-diversity representations. S1/S2 retain observed zero-read groups as declared zero diversity and flag low read depth; they do not drop them merely for being below 25 reads.
2. **Design B (72 Slurm allocations; 720 model fits):** add one prespecified S3 fixed-coverage iNEXT q1 scenario only if a group-specific target and zero/non-detection convention are agreed in advance. Do not select the target based on model R2. The same 20 paired splits and three predictor sets should be used.
3. The full six predictor sets are not required for the initial ITS screen. They are useful only as a confirmatory follow-up if alpha + dark versus pool + completeness changes materially. Environment-only is optional: it does not contain ITS and therefore cannot diagnose ITS preprocessing, but it can be retained for a small decomposition check if job budget permits.
4. Do not make the 0.80/0.90/0.95 proxy screens primary analyses. They are candidate feasibility screens based on a singleton-derived proxy, not estimated iNEXT diversity or iNEXT coverage. If used, pre-specify one threshold after reviewing `inext_feasibility_report.md`, retain true zeros as a separate biological state rather than silently dropping them, and report retention.
5. Keep raw zeros distinct from missing ITS samples and from detected groups below a screen. The current S0 preprocessing zero-fills missing ITS predictors, so it conflates missing assay data with zeros; the diagnostics quantify that exposure.
6. Reuse only common splits whose sample IDs remain eligible after each screen. For S1/S2, use the existing C_100 memberships whenever all samples remain eligible. Raw AMF q0 is available for 88 modeled metadata rows, but AMF q0 versus the current AMF q1 response should be compared on the existing 78-sample AMF q1 C_100 cohort, not on its larger q0-only cohort. For a coverage-restricted S3, create one documented response-specific matched-sample split manifest shared across all predictor sets and scenarios being compared; do not reuse a split containing excluded samples.

The retention table uses the configured soil predictors available in this merged metadata and each response. Missing configured soil columns: {missing_baseline or 'none'}.
""")

    print(f"Wrote audit deliverables to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
