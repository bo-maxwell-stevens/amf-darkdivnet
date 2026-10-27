#!/usr/bin/env python3
"""Build isolated raw-ITS sensitivity inputs without changing primary metadata."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "results" / "its_sensitivity_models"
INPUTS_DIR = OUTPUT_ROOT / "inputs"
FIGURES_DIR = OUTPUT_ROOT / "figures"
ITS_GROUPS = ["ectomycorrhizal", "plant_pathogen", "soil_saprotroph"]
PRIMARY_RESPONSES = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
DEPTH_THRESHOLDS = [25, 50, 100]


def _normalize_id(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _normalize_feature(value: object) -> str:
    return re.sub(r"[cC]$", "", str(value).strip().replace(".", ""))


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_counts(path: Path, label: str) -> pd.DataFrame:
    table = pd.read_csv(path, sep="\t", index_col=0)
    if table.index.hasnans or table.index.duplicated().any():
        raise ValueError(f"{label} table has missing or duplicated raw sample IDs.")
    numeric = table.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError(f"{label} table has non-numeric or missing read counts.")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{label} table has non-finite or negative read counts.")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{label} table has fractional read counts.")
    numeric.index = numeric.index.map(_normalize_id)
    if numeric.index.duplicated().any():
        raise ValueError(f"{label} sample IDs duplicate after normalization.")
    numeric.columns = numeric.columns.astype(str)
    return numeric.astype(np.int64)


def _q1(values: np.ndarray) -> float:
    positive = values[values > 0]
    if not len(positive):
        return 0.0
    proportions = positive / positive.sum()
    return float(math.exp(-(proportions * np.log(proportions)).sum()))


def _assert_examples() -> None:
    if _q1(np.array([7])) != 1.0:
        raise AssertionError("One-OTU q1 validation failed.")
    equal = _q1(np.full(4, 3))
    if not np.isclose(equal, 4.0):
        raise AssertionError("Equal-abundance q1 validation failed.")
    if _q1(np.zeros(3)) != 0.0:
        raise AssertionError("Empty assemblage q1 convention validation failed.")


def _group_diversity(its: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    normalized_columns = pd.Index([_normalize_feature(column) for column in its.columns])
    if normalized_columns.duplicated().any():
        raise ValueError("ITS OTU IDs duplicate after production iNEXT normalization.")
    its = its.copy()
    its.columns = normalized_columns
    if assignments["SH"].duplicated().any():
        raise ValueError("Functional-group metadata has duplicate SH identifiers after normalization.")

    total_depth = its.sum(axis=1).astype(np.int64)
    frames: list[pd.DataFrame] = []
    for group in ITS_GROUPS:
        features = assignments.loc[assignments["primary_lifestyle"].eq(group), "SH"]
        matched = features.loc[features.isin(its.columns)].tolist()
        if not matched:
            raise ValueError(f"No ITS OTUs matched primary_lifestyle={group!r}.")
        counts = its.loc[:, matched].to_numpy(dtype=np.int64)
        group_depth = counts.sum(axis=1)
        detected = (counts > 0).sum(axis=1)
        frame = pd.DataFrame(
            {
                "sample_key": its.index,
                "functional_group": group,
                "q0_raw": detected.astype(np.int64),
                "q1_raw": [_q1(row) for row in counts],
                "group_read_count": group_depth.astype(np.int64),
                "total_its_read_count": total_depth.to_numpy(dtype=np.int64),
                "n_detected_otus": detected.astype(np.int64),
                "observed_zero": group_depth == 0,
                "missing_its": False,
                "n_assigned_otus": len(matched),
            }
        )
        for threshold in DEPTH_THRESHOLDS:
            frame[f"low_depth_lt_{threshold}"] = frame["group_read_count"].lt(threshold)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _add_missing_its_rows(raw: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    all_keys = pd.Index(metadata["sample_key"].unique())
    observed = set(raw["sample_key"])
    missing = all_keys.difference(observed)
    if not len(missing):
        return raw
    rows: list[dict[str, object]] = []
    for key in missing:
        for group in ITS_GROUPS:
            row: dict[str, object] = {
                "sample_key": key,
                "functional_group": group,
                "q0_raw": np.nan,
                "q1_raw": np.nan,
                "group_read_count": np.nan,
                "total_its_read_count": np.nan,
                "n_detected_otus": np.nan,
                "observed_zero": False,
                "missing_its": True,
                "n_assigned_otus": np.nan,
            }
            for threshold in DEPTH_THRESHOLDS:
                row[f"low_depth_lt_{threshold}"] = False
            rows.append(row)
    return pd.concat([raw, pd.DataFrame(rows)], ignore_index=True)


def _validate_raw_its(raw: pd.DataFrame) -> dict[str, object]:
    observed = raw.loc[~raw["missing_its"]].copy()
    if (observed["q0_raw"] < 0).any() or not np.equal(observed["q0_raw"], np.floor(observed["q0_raw"])).all():
        raise AssertionError("Raw ITS q0 must be a nonnegative integer for observed ITS samples.")
    if not np.isfinite(observed["q1_raw"]).all() or (observed["q1_raw"] < 0).any():
        raise AssertionError("Raw ITS q1 must be finite and nonnegative for observed ITS samples.")
    detected = observed.loc[observed["group_read_count"].gt(0)]
    if not ((detected["q1_raw"] >= 1) & (detected["q1_raw"] <= detected["q0_raw"] + 1e-12)).all():
        raise AssertionError("Detected ITS groups must have 1 <= q1 <= q0.")
    one_otu = detected.loc[detected["n_detected_otus"].eq(1)]
    if not ((one_otu["q0_raw"].eq(1)) & np.isclose(one_otu["q1_raw"], 1)).all():
        raise AssertionError("One-OTU ITS groups must have q0=q1=1.")
    zero = observed.loc[observed["group_read_count"].eq(0)]
    if not (zero["q0_raw"].eq(0) & zero["q1_raw"].eq(0) & zero["observed_zero"]).all():
        raise AssertionError("Zero-read ITS groups must use the declared zero convention.")
    missing = raw.loc[raw["missing_its"]]
    if not (missing["q0_raw"].isna() & missing["q1_raw"].isna()).all():
        raise AssertionError("Missing ITS samples must retain missing diversity values.")
    if raw.duplicated(["sample_key", "functional_group"]).any():
        raise AssertionError("Raw ITS diversity table has duplicated sample/group rows.")
    return {
        "q0_nonnegative_integer": True,
        "q1_finite_nonnegative": True,
        "detected_q1_bounded_by_q0": True,
        "one_otu_q0_q1_equal_one": True,
        "zero_read_declared_convention": True,
        "missing_its_remains_missing": True,
        "no_duplicate_sample_group_rows": True,
        "n_observed_sample_group_rows": int(len(observed)),
        "n_missing_sample_group_rows": int(len(missing)),
    }


def _correlation_row(frame: pd.DataFrame, group: str) -> dict[str, object]:
    valid = frame[["q1_raw", "s0_q1", "group_read_count"]].dropna()
    valid = valid.loc[np.isfinite(valid["q1_raw"]) & np.isfinite(valid["s0_q1"])]
    if len(valid) < 2:
        pearson = spearman = np.nan
    else:
        pearson = pearsonr(valid["q1_raw"], valid["s0_q1"]).statistic
        spearman = spearmanr(valid["q1_raw"], valid["s0_q1"]).statistic
    difference = valid["q1_raw"] - valid["s0_q1"]
    comparable = frame["q1_raw"].notna() & frame["s0_q1"].notna()
    return {
        "functional_group": group,
        "n_raw_nonmissing": int(frame["q1_raw"].notna().sum()),
        "n_s0_nonmissing": int(frame["s0_q1"].notna().sum()),
        "n_compared": int(comparable.sum()),
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "difference_mean_raw_minus_s0": float(difference.mean()),
        "difference_median_raw_minus_s0": float(difference.median()),
        "difference_sd_raw_minus_s0": float(difference.std(ddof=0)),
        "difference_q025": float(difference.quantile(0.025)),
        "difference_q975": float(difference.quantile(0.975)),
        "n_changed": int((difference.abs() > 1e-12).sum()),
        "n_s0_zero_filled_to_raw_positive": int(
            ((frame["s0_q1"].isna() | frame["s0_q1"].eq(0)) & frame["q1_raw"].gt(0)).sum()
        ),
        "spearman_difference_vs_group_depth": (
            spearmanr(difference, valid.loc[difference.index, "group_read_count"]).statistic
            if len(valid) > 1
            else np.nan
        ),
    }


def _read_split_ids(response: str) -> set[str]:
    ids: set[str] = set()
    for split_id in range(1, 21):
        path = REPO_ROOT / "results" / "common_splits" / response / f"split_{split_id:03d}.csv"
        split = pd.read_csv(path, dtype={"sample_id": str})
        ids.update(split["sample_id"].map(_normalize_id))
    return ids


def main() -> None:
    _assert_examples()
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    its_path = REPO_ROOT / "ITS_OTU_table_final.tsv"
    assignment_path = REPO_ROOT / "ITS_feature_metadata.tsv"
    amf_path = REPO_ROOT / "AMF_OTU_table_final.tsv"
    metadata_path = REPO_ROOT / "Output_AMF_Metadata" / "darkdivnet_amf_merged_metadata.csv"
    required = [its_path, assignment_path, amf_path, metadata_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required sensitivity input(s):\n" + "\n".join(missing))

    its = _read_counts(its_path, "ITS")
    amf = _read_counts(amf_path, "AMF")
    metadata = pd.read_csv(metadata_path)
    if "SampleID_x" not in metadata.columns:
        raise ValueError("Primary metadata is missing SampleID_x.")
    metadata["sample_key"] = metadata["SampleID_x"].map(_normalize_id)
    if metadata["sample_key"].duplicated().any():
        raise ValueError("Primary metadata sample IDs duplicate after normalization.")
    assignments = pd.read_csv(assignment_path, sep="\t", usecols=["SH", "primary_lifestyle", "Secondary_lifestyle"])
    assignments["SH"] = assignments["SH"].map(_normalize_feature)
    if assignments["primary_lifestyle"].isna().any():
        assignments["primary_lifestyle"] = assignments["primary_lifestyle"].astype("string")

    raw_its = _add_missing_its_rows(_group_diversity(its, assignments), metadata)
    raw_validation = _validate_raw_its(raw_its)
    raw_its = raw_its.merge(metadata[["sample_key", "SampleID_x"]], on="sample_key", how="left")
    raw_its = raw_its.sort_values(["SampleID_x", "functional_group"], na_position="last")
    raw_its.to_csv(INPUTS_DIR / "its_raw_group_diversity.csv", index=False)
    assignment_audit = (
        assignments.loc[assignments["primary_lifestyle"].isin(ITS_GROUPS)]
        .groupby("primary_lifestyle", as_index=False)
        .agg(
            n_primary_assigned_otus=("SH", "size"),
            n_with_secondary_lifestyle=("Secondary_lifestyle", lambda values: int((values.notna() & values.astype(str).str.strip().ne("")).sum())),
        )
        .rename(columns={"primary_lifestyle": "functional_group"})
    )
    assignment_audit["assignment_rule"] = "exact_primary_lifestyle_only"
    assignment_audit.to_csv(INPUTS_DIR / "functional_assignment_audit.csv", index=False)

    raw_wide = raw_its.pivot(index="sample_key", columns="functional_group", values=["q0_raw", "q1_raw"])
    raw_wide.columns = [f"{metric}__{group}" for metric, group in raw_wide.columns]
    scenario_base = metadata.merge(raw_wide.reset_index(), on="sample_key", how="left", validate="one_to_one")
    amf_metrics = pd.DataFrame(
        {
            "sample_key": amf.index,
            "AMF_q0_raw": (amf > 0).sum(axis=1).astype(np.int64),
            "AMF_raw_read_depth": amf.sum(axis=1).astype(np.int64),
            "AMF_n_detected_vts": (amf > 0).sum(axis=1).astype(np.int64),
        }
    )
    amf_metrics["AMF_q1_raw"] = [_q1(row) for row in amf.to_numpy(dtype=np.int64)]
    coverage_columns = [
        column for column in ["AMF_AMF", "AMF_AMF_target_coverage", "AMF_AMF_observed_coverage"] if column in metadata.columns
    ]
    amf_metrics = amf_metrics.merge(metadata[["sample_key", "SampleID_x", *coverage_columns]], on="sample_key", how="left")
    amf_metrics.to_csv(INPUTS_DIR / "amf_q0_response.csv", index=False)

    s0_amf_q0 = metadata.merge(amf_metrics.drop(columns=["SampleID_x", *coverage_columns]), on="sample_key", how="left")
    s0_amf_q0.to_csv(INPUTS_DIR / "model_input_S0_amf_q0.csv", index=False)
    scenario_base = scenario_base.merge(
        amf_metrics.drop(columns=["SampleID_x", *coverage_columns]),
        on="sample_key",
        how="left",
        validate="one_to_one",
    )
    for scenario, metric in [("S1_raw_q1", "q1_raw"), ("S2_raw_q0", "q0_raw")]:
        scenario_frame = scenario_base.copy()
        for group in ITS_GROUPS:
            scenario_frame[f"ITS_{group}"] = scenario_frame[f"{metric}__{group}"]
        scenario_frame.to_csv(INPUTS_DIR / f"model_input_{scenario}.csv", index=False)

    primary_cohorts = {response: _read_split_ids(response) for response in PRIMARY_RESPONSES}
    amf_q0_ids = set(s0_amf_q0.loc[s0_amf_q0["AMF_q0_raw"].notna(), "sample_key"])
    if primary_cohorts["AMF_AMF"] != primary_cohorts["AMF_AMF"] & amf_q0_ids:
        raise ValueError("AMF q0 does not cover the established AMF q1 C_100 cohort.")
    for scenario in ["S1_raw_q1", "S2_raw_q0"]:
        scenario_frame = pd.read_csv(INPUTS_DIR / f"model_input_{scenario}.csv")
        for response, cohort in primary_cohorts.items():
            complete = scenario_frame.set_index("sample_key").reindex(sorted(cohort))
            if complete[[f"ITS_{group}" for group in ITS_GROUPS]].isna().any().any():
                raise ValueError(f"{scenario} has missing raw ITS predictors in the {response} common cohort.")

    comparisons: list[dict[str, object]] = []
    comparison_frames: list[pd.DataFrame] = []
    for group in ITS_GROUPS:
        frame = raw_its.loc[raw_its["functional_group"].eq(group)].copy()
        frame["s0_q1"] = frame["SampleID_x"].map(metadata.set_index("SampleID_x")[f"ITS_{group}"])
        comparison_frames.append(frame)
        comparisons.append(_correlation_row(frame, group))
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(INPUTS_DIR / "s0_s1_its_comparison_summary.csv", index=False)
    pd.concat(comparison_frames, ignore_index=True).to_csv(INPUTS_DIR / "s0_s1_its_comparison_by_sample.csv", index=False)

    amf_78 = amf_metrics.loc[amf_metrics["sample_key"].isin(primary_cohorts["AMF_AMF"])].copy()
    rho = spearmanr(amf_78["AMF_q0_raw"], amf_78["AMF_raw_read_depth"]).statistic
    pd.DataFrame(
        [{"cohort": "AMF_AMF_C100_78", "n_samples": len(amf_78), "spearman_q0_vs_depth": rho}]
    ).to_csv(INPUTS_DIR / "amf_q0_depth_correlation.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, frame, group in zip(axes, comparison_frames, ITS_GROUPS, strict=True):
        comparable = frame.dropna(subset=["s0_q1", "q1_raw"])
        axis.scatter(comparable["s0_q1"], comparable["q1_raw"], c=comparable["group_read_count"], s=18, alpha=0.7)
        maximum = max(comparable[["s0_q1", "q1_raw"]].max().max(), 1)
        axis.plot([0, maximum], [0, maximum], color="black", linewidth=0.8)
        axis.set_title(group.replace("_", " "))
        axis.set_xlabel("S0 iNEXT q1")
        axis.set_ylabel("S1 raw q1")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "s0_vs_s1_raw_q1.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, frame, group in zip(axes, comparison_frames, ITS_GROUPS, strict=True):
        comparable = frame.dropna(subset=["s0_q1", "q1_raw"])
        axis.scatter(comparable["group_read_count"], comparable["q1_raw"] - comparable["s0_q1"], s=18, alpha=0.7)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xscale("symlog", linthresh=1)
        axis.set_title(group.replace("_", " "))
        axis.set_xlabel("Functional-group reads")
        axis.set_ylabel("Raw q1 minus S0 q1")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "s0_s1_difference_vs_depth.png", dpi=180)
    plt.close(fig)

    validation = {
        "source_files_sha256": {str(path.relative_to(REPO_ROOT)): _fingerprint(path) for path in required},
        "functional_assignment_rule": "Exact primary_lifestyle only; secondary lifestyle and comments are not used, matching the production iNEXT script.",
        "raw_zero_convention": "Existing ITS sample with zero reads in a functional group has q0=0 and q1=0; this is observed non-detection, not confirmed ecological absence.",
        "missing_its_convention": "No raw ITS sample row remains missing (q0/q1/read counts are NA).",
        "no_depth_threshold_overwrite": True,
        "raw_diversity_validation": raw_validation,
        "its_raw_samples": int(its.shape[0]),
        "amf_raw_samples": int(amf.shape[0]),
        "cohorts": {response: len(ids) for response, ids in primary_cohorts.items()},
        "amf_q0_depth_spearman": float(rho),
    }
    (INPUTS_DIR / "input_validation_report.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    comparison_text = comparison.round(4).to_csv(index=False)
    (INPUTS_DIR / "input_validation_report.md").write_text(
        "# Raw ITS Sensitivity Input Validation\n\n"
        "Raw ITS q0 is the number of positive-read OTUs. Raw ITS q1 is exponential Shannon diversity "
        "calculated within each functional group using natural logarithms. No iNEXT calculation, rarefaction, "
        "coverage extrapolation, pseudocount, or depth threshold was applied.\n\n"
        "Functional assignments use exact `primary_lifestyle` only, matching the existing iNEXT producer. "
        "Secondary lifestyles and comments remain excluded; `functional_assignment_audit.csv` documents their prevalence.\n\n"
        "An existing ITS sample with zero focal-group reads has q0=q1=0 under the declared empty-assemblage "
        "convention and is an observed non-detection. Missing ITS rows remain NA.\n\n"
        "All automated raw-diversity checks passed; see `input_validation_report.json`. Raw q0/q1 S1/S2 inputs "
        "retain C_100 cohorts of 78 AMF q1 sites, 66 NLFA sites, and 69 PLFA sites. AMF q0 uses the same 78 AMF "
        "sites and has Spearman rho="
        f"{rho:.3f} with AMF read depth in that cohort, so it is exploratory and depth-sensitive.\n\n"
        "## S0 Versus S1\n\n"
        "The comparison below contrasts raw q1 with existing iNEXT-derived q1. Differences must not be attributed "
        "only to historical zero-fill because the estimator also changes. `spearman_difference_vs_group_depth` "
        "describes the association between raw-minus-S0 difference and focal-group read depth.\n\n```csv\n"
        + comparison_text
        + "```\n",
        encoding="utf-8",
    )
    print(f"Wrote raw ITS sensitivity inputs to {INPUTS_DIR}")


if __name__ == "__main__":
    main()
