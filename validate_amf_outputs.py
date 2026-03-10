#!/usr/bin/env python3

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


EPS = 1e-6
TOL = 1e-6
VALID_GUILDS = {"Rhizophilic", "Edaphophilic", "Ancestral"}
CRITICAL_FAIL_CHECKS = {"1", "3", "5", "7"}
INEXT_ITS_GROUPS = [
    "animal_parasite",
    "arbuscular_mycorrhizal",
    "dung_saprotroph",
    "ectomycorrhizal",
    "foliar_endophyte",
    "lichen_parasite",
    "lichenized",
    "litter_saprotroph",
    "mycoparasite",
    "nectar_tap_saprotroph",
    "plant_pathogen",
    "pollen_saprotroph",
    "root_endophyte",
    "soil_saprotroph",
    "sooty_mold",
    "wood_saprotroph",
]
INEXT_DERIVED_COLS = [
    "AMF_AMF",
    "AMF_AMF_q",
    "AMF_AMF_target_coverage",
    "AMF_AMF_observed_coverage",
    *[f"ITS_{group}" for group in INEXT_ITS_GROUPS],
]


def normalize_plfa_site_ids(site_series: pd.Series) -> pd.Series:
    normalized = site_series.astype(str).str.strip().str.replace(r"[Cab]$", "", regex=True)
    missing_terminal_num = ~normalized.str.match(r"^.*\d$")
    return normalized.where(~missing_terminal_num, normalized + "1")


def normalize_sample_ids(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip().str.replace(".", "", regex=False)
    normalized = normalized.str.replace(r"[cC]$", "", regex=True)
    return normalized


def load_inext_diversity(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required_cols = {
        "Dataset",
        "GroupType",
        "GroupName",
        "SampleID",
        "q",
        "TargetCoverage",
        "Coverage",
        "Diversity_hat",
    }
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"iNEXT file missing required columns: {missing}")

    df = df.copy()
    df["canonical_norm"] = normalize_sample_ids(df["SampleID"])

    amf = df[
        (df["Dataset"] == "AMF")
        & (df["GroupType"] == "Community")
        & (df["GroupName"] == "AMF")
    ][["canonical_norm", "Diversity_hat", "q", "TargetCoverage", "Coverage"]].copy()
    amf = amf.rename(
        columns={
            "Diversity_hat": "AMF_AMF_expected",
            "q": "AMF_AMF_q_expected",
            "TargetCoverage": "AMF_AMF_target_coverage_expected",
            "Coverage": "AMF_AMF_observed_coverage_expected",
        }
    )

    its = df[(df["Dataset"] == "ITS") & (df["GroupType"] == "FunctionalGroup")].copy()
    its["column_name"] = "ITS_" + its["GroupName"].astype(str)
    its_wide = its.pivot_table(
        index="canonical_norm",
        columns="column_name",
        values="Diversity_hat",
        aggfunc="first",
    ).reset_index()
    its_wide.columns.name = None
    its_wide = its_wide.rename(columns={col: f"{col}_expected" for col in its_wide.columns if col != "canonical_norm"})

    merged = amf.merge(its_wide, on="canonical_norm", how="outer")
    return merged


def parse_traits_file(path: Path) -> tuple[pd.DataFrame, list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 3:
        raise ValueError(f"Expected exactly 3 lines in {path}, found {len(lines)}")

    header_parts = [part.strip() for part in lines[0].split(";")]
    cult_parts = [part.strip() for part in lines[1].split(";")]
    guild_parts = [part.strip() for part in lines[2].split(";")]

    if not (len(header_parts) == len(cult_parts) == len(guild_parts)):
        raise ValueError("Trait file lines are not aligned by semicolon-separated fields")

    rows: list[dict[str, object]] = []
    unexpected_guilds: list[str] = []
    for vt_id, cult_val, guild_raw in zip(
        header_parts[1:],
        cult_parts[1:],
        guild_parts[1:],
        strict=True,
    ):
        if cult_val in {"0", "1"}:
            culturable: float | int = int(cult_val)
        else:
            culturable = np.nan

        if guild_raw in {"", "NA"}:
            guild: object = np.nan
        elif guild_raw in VALID_GUILDS:
            guild = guild_raw
        else:
            guild = np.nan
            unexpected_guilds.append(guild_raw)

        rows.append({"vt_id": vt_id, "culturable": culturable, "guild": guild})

    return pd.DataFrame(rows), sorted(set(unexpected_guilds))


def load_otu_table(path: Path) -> tuple[pd.DataFrame, list[str]]:
    df_otu = pd.read_csv(path, sep="\t")
    if df_otu.columns[0] == "Unnamed: 0":
        df_otu = df_otu.rename(columns={"Unnamed: 0": "canonical"})
    elif df_otu.columns[0] != "canonical":
        df_otu = df_otu.rename(columns={df_otu.columns[0]: "canonical"})

    drop_cols = [col for col in df_otu.columns if col.startswith("Unnamed:") and col != "canonical"]
    if drop_cols:
        df_otu = df_otu.drop(columns=drop_cols)

    df_otu["canonical"] = df_otu["canonical"].astype("string").str.strip()
    otu_cols = [col for col in df_otu.columns if col != "canonical"]
    df_otu[otu_cols] = df_otu[otu_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    if df_otu["canonical"].duplicated().any():
        df_otu = df_otu.groupby("canonical", as_index=False)[otu_cols].sum()

    return df_otu, otu_cols


def compare_numeric(expected: pd.Series, observed: pd.Series, tol: float = TOL) -> pd.Series:
    exp_na = expected.isna()
    obs_na = observed.isna()
    na_mismatch = exp_na != obs_na
    both_non_na = ~exp_na & ~obs_na

    mismatch = pd.Series(False, index=expected.index)
    mismatch.loc[na_mismatch] = True
    if both_non_na.any():
        diff = np.abs(expected.loc[both_non_na].astype(float) - observed.loc[both_non_na].astype(float))
        mismatch.loc[both_non_na] = diff > tol
    return mismatch


def max_abs_diff(expected: pd.Series, observed: pd.Series) -> float:
    both_non_na = expected.notna() & observed.notna()
    if not both_non_na.any():
        return 0.0
    return float(np.abs(expected.loc[both_non_na].astype(float) - observed.loc[both_non_na].astype(float)).max())


def add_check(
    summary_rows: list[dict[str, object]],
    check_id: str,
    check_name: str,
    status: str,
    n_affected: int,
    details: str,
) -> None:
    summary_rows.append(
        {
            "check_id": check_id,
            "check_name": check_name,
            "status": status,
            "n_affected": int(n_affected),
            "details": details,
        }
    )


def main() -> None:
    workdir = Path(".").resolve()
    out_dir = workdir / "Output_AMF_Metadata"
    validation_dir = out_dir / "Validation"
    validation_dir.mkdir(parents=True, exist_ok=True)

    base_path = workdir / "Final_data_with_diversity_prefixed.csv"
    otu_path = workdir / "AMF_OTU_table_final.tsv"
    traits_path = workdir / "culturable_vt.csv"
    plfa_path = workdir / "DarkDivNet_PLFA_NLFA.xlsx"
    merged_path = out_dir / "darkdivnet_amf_merged_metadata.csv"
    map_path = out_dir / "amf_otu_to_trait_mapping_long.csv"
    inext_path = workdir / "data" / "derived" / "iNEXT" / "inext_amf_its_q1_coverage.csv"

    summary_rows: list[dict[str, object]] = []
    diagnostics_rows: list[dict[str, object]] = []

    # 0) Load all files
    df_base = pd.read_csv(base_path)
    df_base["canonical"] = df_base["canonical"].astype("string").str.strip()

    df_otu, otu_cols = load_otu_table(otu_path)

    df_traits, unexpected_guild_strings = parse_traits_file(traits_path)

    df_map = pd.read_csv(map_path)
    if "vt_id" not in df_map.columns:
        df_map["vt_id"] = np.nan
    if "guild" not in df_map.columns:
        df_map["guild"] = np.nan

    df_merged = pd.read_csv(merged_path)
    df_merged["canonical"] = df_merged["canonical"].astype("string").str.strip()
    df_inext = load_inext_diversity(inext_path)

    df_plfa = pd.read_excel(plfa_path, sheet_name="Sheet1")

    add_check(
        summary_rows,
        "0",
        "Load all input/output files",
        "PASS",
        0,
        (
            f"base={len(df_base)}, otu={len(df_otu)}, traits={len(df_traits)}, "
            f"map={len(df_map)}, merged={len(df_merged)}, plfa={len(df_plfa)}, inext={len(df_inext)}"
        ),
    )

    # 1) Base preservation / key integrity
    key_issues = 0
    if df_base["canonical"].isna().any() or not df_base["canonical"].is_unique:
        key_issues += 1
    if df_merged["canonical"].isna().any() or not df_merged["canonical"].is_unique:
        key_issues += 1

    row_count_ok = len(df_merged) == len(df_base)
    if not row_count_ok:
        key_issues += abs(len(df_merged) - len(df_base))

    missing_base_cols = [col for col in df_base.columns if col not in df_merged.columns]
    key_issues += len(missing_base_cols)

    base_match_mismatches_strict = 0
    base_match_mismatches_material = 0
    mismatch_columns: list[str] = []

    if not missing_base_cols:
        base_sorted = df_base.sort_values("canonical").reset_index(drop=True)
        merged_sorted = df_merged.sort_values("canonical").reset_index(drop=True)

        for col in df_base.columns:
            if col in INEXT_DERIVED_COLS:
                continue
            left = base_sorted[col]
            right = merged_sorted[col]
            left_na = left.isna()
            right_na = right.isna()
            mismatch_strict = left_na != right_na
            mismatch_material = left_na != right_na

            both_non_na = ~left_na & ~right_na
            if pd.api.types.is_numeric_dtype(left) or pd.api.types.is_numeric_dtype(right):
                strict_diff = left.loc[both_non_na] != right.loc[both_non_na]
                mismatch_strict.loc[both_non_na] = strict_diff
                numeric_diff = np.abs(
                    pd.to_numeric(left.loc[both_non_na], errors="coerce")
                    - pd.to_numeric(right.loc[both_non_na], errors="coerce")
                )
                mismatch_material.loc[both_non_na] = numeric_diff > 1e-12
            else:
                mismatch_strict.loc[both_non_na] = (
                    left.loc[both_non_na].astype(str) != right.loc[both_non_na].astype(str)
                )
                mismatch_material.loc[both_non_na] = mismatch_strict.loc[both_non_na]

            mismatch_count_strict = int(mismatch_strict.sum())
            mismatch_count_material = int(mismatch_material.sum())
            if mismatch_count_strict > 0:
                mismatch_columns.append(col)
                base_match_mismatches_strict += mismatch_count_strict
                base_match_mismatches_material += mismatch_count_material
                for idx in base_sorted.index[mismatch_strict][:30]:
                    abs_diff = ""
                    if pd.notna(left.loc[idx]) and pd.notna(right.loc[idx]):
                        if pd.api.types.is_numeric_dtype(left) or pd.api.types.is_numeric_dtype(right):
                            abs_diff = abs(float(left.loc[idx]) - float(right.loc[idx]))
                    diagnostics_rows.append(
                        {
                            "check_id": "1",
                            "issue_type": "base_column_mismatch",
                            "canonical": str(base_sorted.loc[idx, "canonical"]),
                            "field": col,
                            "expected": left.loc[idx],
                            "observed": right.loc[idx],
                            "abs_diff": abs_diff,
                            "notes": "Base columns in merged do not exactly match source base file",
                        }
                    )

    check_1_fail_count = key_issues + base_match_mismatches_material
    if check_1_fail_count == 0 and base_match_mismatches_strict > 0:
        check_1_status = "WARN"
    elif check_1_fail_count == 0:
        check_1_status = "PASS"
    else:
        check_1_status = "FAIL"
    add_check(
        summary_rows,
        "1",
        "Base preservation and key integrity",
        check_1_status,
        check_1_fail_count if check_1_fail_count > 0 else base_match_mismatches_strict,
        (
            f"row_count_ok={row_count_ok}; missing_base_cols={missing_base_cols or 'None'}; "
            f"mismatch_columns={mismatch_columns or 'None'}; "
            f"strict_mismatches={base_match_mismatches_strict}; "
            f"material_mismatches={base_match_mismatches_material}"
        ),
    )

    # 2) Presence of required derived columns
    required_cols = [
        "AMF_AMF",
        "AMF_AMF_q",
        "AMF_AMF_target_coverage",
        "AMF_AMF_observed_coverage",
        *[f"ITS_{group}" for group in INEXT_ITS_GROUPS],
        "amf_total_reads",
        "reads_rhizophilic",
        "reads_edaphophilic",
        "amf_prop_rhizophilic_abund",
        "amf_ruderality_logratio_abund",
        "plfa_s16_1w5",
        "nlfa_16_1w5",
        "amf_nlfa_plfa_logratio",
        "amf_mean_bai_log_present",
        "amf_cwm_bai_log_hellinger",
        "amf_cwm_bai_log_reads",
        "amf_prop_reads_strong_rhizophilic",
        "amf_prop_reads_strong_edaphophilic",
        "amf_prop_reads_rhizophilic_total",
        "amf_prop_reads_edaphophilic_total",
        "amf_bai_trait_coverage_reads",
        "amf_bai_trait_coverage_otus",
    ]
    missing_required = [col for col in required_cols if col not in df_merged.columns]
    add_check(
        summary_rows,
        "2",
        "Required derived columns present",
        "PASS" if not missing_required else "FAIL",
        len(missing_required),
        f"missing={missing_required or 'None'}",
    )

    # 2b) iNEXT-derived diversity columns match reproducible source
    merged_inext = df_merged[["canonical", *[col for col in INEXT_DERIVED_COLS if col in df_merged.columns]]].copy()
    merged_inext["canonical_norm"] = normalize_sample_ids(merged_inext["canonical"])
    cmp_inext = merged_inext.merge(df_inext, on="canonical_norm", how="left")

    inext_pairs = [
        ("AMF_AMF", "AMF_AMF_expected"),
        ("AMF_AMF_q", "AMF_AMF_q_expected"),
        ("AMF_AMF_target_coverage", "AMF_AMF_target_coverage_expected"),
        ("AMF_AMF_observed_coverage", "AMF_AMF_observed_coverage_expected"),
        *[(f"ITS_{group}", f"ITS_{group}_expected") for group in INEXT_ITS_GROUPS],
    ]

    inext_mismatches = 0
    inext_details: list[str] = []
    for observed_col, expected_col in inext_pairs:
        if observed_col not in cmp_inext.columns:
            continue
        expected = cmp_inext[expected_col] if expected_col in cmp_inext.columns else pd.Series(np.nan, index=cmp_inext.index)
        mism_mask = compare_numeric(expected, cmp_inext[observed_col], TOL)
        n_mism = int(mism_mask.sum())
        inext_mismatches += n_mism
        max_diff = max_abs_diff(expected, cmp_inext[observed_col])
        inext_details.append(f"{observed_col}:n={n_mism},max_diff={max_diff:.6g}")
        if n_mism > 0:
            for _, row in cmp_inext.loc[mism_mask, ["canonical", observed_col, expected_col]].head(30).iterrows():
                diagnostics_rows.append(
                    {
                        "check_id": "2b",
                        "issue_type": "inext_diversity_mismatch",
                        "canonical": row["canonical"],
                        "field": observed_col,
                        "expected": row.get(expected_col, np.nan),
                        "observed": row[observed_col],
                        "abs_diff": (
                            ""
                            if pd.isna(row[observed_col]) or pd.isna(row.get(expected_col, np.nan))
                            else abs(float(row[observed_col] - row[expected_col]))
                        ),
                        "notes": "Compared against reproducible iNEXT q=1 coverage-standardized output",
                    }
                )

    add_check(
        summary_rows,
        "2b",
        "iNEXT diversity columns match reproducible source",
        "PASS" if inext_mismatches == 0 else "FAIL",
        inext_mismatches,
        "; ".join(inext_details),
    )

    # 3) AMF OTU join coverage and amf_total_reads correctness
    overlap_canonical = set(df_base["canonical"].dropna()) & set(df_otu["canonical"].dropna())
    df_otu_total = df_otu[["canonical"]].copy()
    df_otu_total["amf_total_reads_recomputed"] = df_otu[otu_cols].sum(axis=1)

    df_total_cmp = (
        df_merged[["canonical", "amf_total_reads"]]
        .merge(df_otu_total, on="canonical", how="inner")
        .query("canonical in @overlap_canonical")
    )
    total_mismatch = compare_numeric(
        df_total_cmp["amf_total_reads_recomputed"],
        df_total_cmp["amf_total_reads"],
        TOL,
    )
    n_total_mismatch = int(total_mismatch.sum())
    max_total_diff = max_abs_diff(
        df_total_cmp["amf_total_reads_recomputed"],
        df_total_cmp["amf_total_reads"],
    )

    if n_total_mismatch > 0:
        mism_rows = df_total_cmp.loc[total_mismatch].copy().head(30)
        for _, row in mism_rows.iterrows():
            diagnostics_rows.append(
                {
                    "check_id": "3",
                    "issue_type": "amf_total_reads_mismatch",
                    "canonical": row["canonical"],
                    "field": "amf_total_reads",
                    "expected": row["amf_total_reads_recomputed"],
                    "observed": row["amf_total_reads"],
                    "abs_diff": abs(float(row["amf_total_reads_recomputed"] - row["amf_total_reads"])),
                    "notes": "Recomputed from OTU raw table",
                }
            )

    add_check(
        summary_rows,
        "3",
        "AMF OTU overlap and amf_total_reads",
        "PASS" if n_total_mismatch == 0 else "FAIL",
        n_total_mismatch,
        (
            f"overlap={len(overlap_canonical)}; compared={len(df_total_cmp)}; "
            f"max_abs_diff={max_total_diff:.6g}"
        ),
    )

    # 4) OTU->trait mapping integrity
    map_issues = 0

    otu_col_set = set(otu_cols)
    map_col_set = set(df_map["otu_col"].astype(str))
    missing_map_rows = sorted(otu_col_set - map_col_set)
    extra_map_rows = sorted(map_col_set - otu_col_set)
    map_issues += len(missing_map_rows) + len(extra_map_rows)

    if missing_map_rows:
        for otu_col in missing_map_rows[:30]:
            diagnostics_rows.append(
                {
                    "check_id": "4",
                    "issue_type": "mapping_missing_otu",
                    "canonical": "",
                    "field": "otu_col",
                    "expected": otu_col,
                    "observed": "missing in map",
                    "abs_diff": "",
                    "notes": "OTU column exists in raw table but not in mapping output",
                }
            )
    if extra_map_rows:
        for otu_col in extra_map_rows[:30]:
            diagnostics_rows.append(
                {
                    "check_id": "4",
                    "issue_type": "mapping_extra_otu",
                    "canonical": "",
                    "field": "otu_col",
                    "expected": "not present in raw otu",
                    "observed": otu_col,
                    "abs_diff": "",
                    "notes": "Mapping output contains OTU column absent from raw table",
                }
            )

    vtx_pattern = re.compile(r"^VTX(\d+)$")
    vt_pattern = re.compile(r"^VT\d+$")
    rule_issues = 0
    for idx, row in df_map.iterrows():
        otu_col = str(row.get("otu_col", ""))
        vt_id = row.get("vt_id", np.nan)
        vt_id_str = "" if pd.isna(vt_id) else str(vt_id)

        match_vtx = vtx_pattern.match(otu_col)
        match_vt = vt_pattern.match(otu_col)

        expected_vt = None
        if match_vtx:
            expected_vt = f"VT{int(match_vtx.group(1)):05d}"
            if vt_id_str != expected_vt:
                rule_issues += 1
        elif match_vt:
            expected_vt = otu_col
            if vt_id_str != expected_vt:
                rule_issues += 1

        if expected_vt is not None and vt_id_str != expected_vt:
            if rule_issues <= 30:
                diagnostics_rows.append(
                    {
                        "check_id": "4",
                        "issue_type": "mapping_rule_violation",
                        "canonical": "",
                        "field": otu_col,
                        "expected": expected_vt,
                        "observed": vt_id_str,
                        "abs_diff": "",
                        "notes": "vt_id inconsistent with OTU naming rule",
                    }
                )

    map_issues += rule_issues

    fraction_mapped_vt = float(df_map["vt_id"].notna().mean()) if len(df_map) else 0.0
    fraction_with_guild = float(df_map["guild"].isin(VALID_GUILDS).mean()) if len(df_map) else 0.0

    unmapped_or_no_guild = df_map[
        df_map["map_rule"].astype(str).str.startswith("unmapped") | (~df_map["guild"].isin(VALID_GUILDS))
    ]
    first_30_unmapped = unmapped_or_no_guild["otu_col"].astype(str).head(30).tolist()

    map_guild_unexpected = sorted(
        set(df_map.loc[df_map["guild"].notna() & ~df_map["guild"].isin(VALID_GUILDS), "guild"].astype(str))
    )
    if map_guild_unexpected:
        map_issues += len(map_guild_unexpected)

    add_check(
        summary_rows,
        "4",
        "OTU to trait mapping integrity",
        "PASS" if map_issues == 0 else "FAIL",
        map_issues,
        (
            f"mapped_vt_frac={fraction_mapped_vt:.3f}; guild_frac={fraction_with_guild:.3f}; "
            f"first_30_unmapped_or_no_guild={first_30_unmapped or 'None'}; "
            f"unexpected_guild_strings_in_traits={unexpected_guild_strings or 'None'}; "
            f"unexpected_nonNA_guilds_in_map={map_guild_unexpected or 'None'}"
        ),
    )

    # 5) Recompute guild sums and derived AMF ratios
    guild_cols = {
        "Rhizophilic": "reads_rhizophilic",
        "Edaphophilic": "reads_edaphophilic",
        "Ancestral": "reads_ancestral",
    }

    df_recomp = df_otu[["canonical"]].copy()
    for guild, out_col in guild_cols.items():
        guild_otus = df_map.loc[df_map["guild"] == guild, "otu_col"].astype(str).tolist()
        guild_otus_existing = [col for col in guild_otus if col in df_otu.columns]
        if guild_otus_existing:
            df_recomp[out_col + "_recomputed"] = df_otu[guild_otus_existing].sum(axis=1)
        else:
            df_recomp[out_col + "_recomputed"] = 0.0

    df_recomp["amf_total_reads_recomputed"] = df_otu[otu_cols].sum(axis=1)
    df_recomp["amf_prop_rhizophilic_abund_recomputed"] = np.where(
        df_recomp["amf_total_reads_recomputed"] > 0,
        df_recomp["reads_rhizophilic_recomputed"] / df_recomp["amf_total_reads_recomputed"],
        np.nan,
    )
    df_recomp["amf_ruderality_logratio_abund_recomputed"] = np.log(
        (df_recomp["reads_rhizophilic_recomputed"] + 1.0)
        / (df_recomp["reads_edaphophilic_recomputed"] + 1.0)
    )

    cmp_cols = [
        ("reads_rhizophilic", "reads_rhizophilic_recomputed"),
        ("reads_edaphophilic", "reads_edaphophilic_recomputed"),
        ("reads_ancestral", "reads_ancestral_recomputed"),
        ("amf_prop_rhizophilic_abund", "amf_prop_rhizophilic_abund_recomputed"),
        ("amf_ruderality_logratio_abund", "amf_ruderality_logratio_abund_recomputed"),
    ]

    df_cmp = df_merged.merge(df_recomp, on="canonical", how="inner")

    total_mismatches_check5 = 0
    check5_details_parts: list[str] = []
    for observed_col, expected_col in cmp_cols:
        mism_mask = compare_numeric(df_cmp[expected_col], df_cmp[observed_col], TOL)
        n_mism = int(mism_mask.sum())
        total_mismatches_check5 += n_mism
        max_diff = max_abs_diff(df_cmp[expected_col], df_cmp[observed_col])
        check5_details_parts.append(f"{observed_col}:n={n_mism},max_diff={max_diff:.6g}")

        if n_mism > 0:
            mism_rows = df_cmp.loc[mism_mask, ["canonical", expected_col, observed_col]].head(30)
            for _, row in mism_rows.iterrows():
                diagnostics_rows.append(
                    {
                        "check_id": "5",
                        "issue_type": "amf_recompute_mismatch",
                        "canonical": row["canonical"],
                        "field": observed_col,
                        "expected": row[expected_col],
                        "observed": row[observed_col],
                        "abs_diff": (
                            ""
                            if pd.isna(row[expected_col]) or pd.isna(row[observed_col])
                            else abs(float(row[expected_col] - row[observed_col]))
                        ),
                        "notes": "Recomputed from OTU + mapping",
                    }
                )

    add_check(
        summary_rows,
        "5",
        "Recomputed guild sums and AMF functional traits",
        "PASS" if total_mismatches_check5 == 0 else "FAIL",
        total_mismatches_check5,
        "; ".join(check5_details_parts),
    )

    # 6) Sanity/range checks
    sanity_issues = 0

    for col in ["reads_rhizophilic", "reads_edaphophilic", "reads_ancestral", "amf_total_reads"]:
        if col in df_merged.columns:
            neg_mask = df_merged[col].notna() & (df_merged[col] < 0)
            n_neg = int(neg_mask.sum())
            sanity_issues += n_neg
            for _, row in df_merged.loc[neg_mask, ["canonical", col]].head(30).iterrows():
                diagnostics_rows.append(
                    {
                        "check_id": "6",
                        "issue_type": "negative_value",
                        "canonical": row["canonical"],
                        "field": col,
                        "expected": ">=0",
                        "observed": row[col],
                        "abs_diff": "",
                        "notes": "Negative value in AMF metric",
                    }
                )

    if "amf_prop_rhizophilic_abund" in df_merged.columns and "amf_total_reads" in df_merged.columns:
        prop_mask = (
            (df_merged["amf_total_reads"] > 0)
            & df_merged["amf_prop_rhizophilic_abund"].notna()
            & (
                (df_merged["amf_prop_rhizophilic_abund"] < -1e-9)
                | (df_merged["amf_prop_rhizophilic_abund"] > 1 + 1e-9)
            )
        )
        n_prop_bad = int(prop_mask.sum())
        sanity_issues += n_prop_bad
        for _, row in df_merged.loc[prop_mask, ["canonical", "amf_prop_rhizophilic_abund"]].head(30).iterrows():
            diagnostics_rows.append(
                {
                    "check_id": "6",
                    "issue_type": "prop_out_of_range",
                    "canonical": row["canonical"],
                    "field": "amf_prop_rhizophilic_abund",
                    "expected": "0..1",
                    "observed": row["amf_prop_rhizophilic_abund"],
                    "abs_diff": "",
                    "notes": "Prop out of [0,1] for positive total reads",
                }
            )

    if {"reads_rhizophilic", "reads_edaphophilic", "amf_ruderality_logratio_abund"}.issubset(df_merged.columns):
        finite_reads_mask = np.isfinite(df_merged["reads_rhizophilic"].fillna(np.nan)) & np.isfinite(
            df_merged["reads_edaphophilic"].fillna(np.nan)
        )
        ruder_bad_mask = finite_reads_mask & ~np.isfinite(
            df_merged["amf_ruderality_logratio_abund"].fillna(np.nan)
        )
        n_ruder_bad = int(ruder_bad_mask.sum())
        sanity_issues += n_ruder_bad
        for _, row in df_merged.loc[
            ruder_bad_mask,
            ["canonical", "reads_rhizophilic", "reads_edaphophilic", "amf_ruderality_logratio_abund"],
        ].head(30).iterrows():
            diagnostics_rows.append(
                {
                    "check_id": "6",
                    "issue_type": "ruderality_non_finite",
                    "canonical": row["canonical"],
                    "field": "amf_ruderality_logratio_abund",
                    "expected": "finite",
                    "observed": row["amf_ruderality_logratio_abund"],
                    "abs_diff": "",
                    "notes": "Non-finite ruderality despite finite reads",
                }
            )

    inf_cols = [
        col
        for col in [
            "amf_total_reads",
            "reads_rhizophilic",
            "reads_edaphophilic",
            "reads_ancestral",
            "amf_prop_rhizophilic_abund",
            "amf_ruderality_logratio_abund",
            "plfa_s16_1w5",
            "nlfa_16_1w5",
            "amf_nlfa_plfa_logratio",
            "amf_mean_bai_log_present",
            "amf_cwm_bai_log_hellinger",
            "amf_cwm_bai_log_reads",
            "amf_prop_reads_strong_rhizophilic",
            "amf_prop_reads_strong_edaphophilic",
            "amf_prop_reads_rhizophilic_total",
            "amf_prop_reads_edaphophilic_total",
            "amf_bai_trait_coverage_reads",
            "amf_bai_trait_coverage_otus",
        ]
        if col in df_merged.columns
    ]
    for col in inf_cols:
        inf_mask = np.isinf(df_merged[col].fillna(np.nan))
        n_inf = int(inf_mask.sum())
        sanity_issues += n_inf
        for _, row in df_merged.loc[inf_mask, ["canonical", col]].head(30).iterrows():
            diagnostics_rows.append(
                {
                    "check_id": "6",
                    "issue_type": "infinite_value",
                    "canonical": row["canonical"],
                    "field": col,
                    "expected": "finite or NaN",
                    "observed": row[col],
                    "abs_diff": "",
                    "notes": "Infinite value detected",
                }
            )

    add_check(
        summary_rows,
        "6",
        "Sanity and range checks",
        "PASS" if sanity_issues == 0 else "WARN",
        sanity_issues,
        "Negative/inf/range checks over AMF and lipid columns",
    )

    # 7) PLFA/NLFA and lipid log-ratio correctness
    required_plfa_cols = ["Site ID", "s16:1w5", "16:1w5 NLFA"]
    missing_plfa_cols = [col for col in required_plfa_cols if col not in df_plfa.columns]
    if missing_plfa_cols:
        add_check(
            summary_rows,
            "7",
            "PLFA merge and lipid log-ratio correctness",
            "FAIL",
            len(missing_plfa_cols),
            f"Missing PLFA columns: {missing_plfa_cols}",
        )
        diagnostics_rows.append(
            {
                "check_id": "7",
                "issue_type": "missing_plfa_columns",
                "canonical": "",
                "field": "PLFA columns",
                "expected": ",".join(required_plfa_cols),
                "observed": ",".join(df_plfa.columns.astype(str)),
                "abs_diff": "",
                "notes": "Cannot recompute PLFA joins without required columns",
            }
        )
        check7_mismatch_total = len(missing_plfa_cols)
        unparseable_site_ids: list[str] = []
    else:
        site = df_plfa["Site ID"].astype(str).str.strip()
        site_normalized = normalize_plfa_site_ids(site)
        extracted = site_normalized.str.extract(r"^(D\d{3})([AN])(\d+)$")
        canonical_from_plfa = np.where(
            extracted[0].notna(),
            extracted[0] + "." + extracted[1] + extracted[2],
            np.nan,
        )
        df_plfa_re = pd.DataFrame(
            {
                "canonical": canonical_from_plfa,
                "plfa_s16_1w5_expected": pd.to_numeric(df_plfa["s16:1w5"], errors="coerce"),
                "nlfa_16_1w5_expected": pd.to_numeric(df_plfa["16:1w5 NLFA"], errors="coerce"),
                "site_id": site,
                "site_id_normalized": site_normalized,
            }
        )

        df_plfa_re_agg = (
            df_plfa_re.dropna(subset=["canonical"])
            .groupby("canonical", as_index=False)
            .agg(
                plfa_s16_1w5_expected=("plfa_s16_1w5_expected", "mean"),
                nlfa_16_1w5_expected=("nlfa_16_1w5_expected", "mean"),
            )
        )
        both = (
            df_plfa_re_agg["plfa_s16_1w5_expected"].notna()
            & df_plfa_re_agg["nlfa_16_1w5_expected"].notna()
        )
        df_plfa_re_agg["amf_nlfa_plfa_logratio_expected"] = np.nan
        df_plfa_re_agg.loc[both, "amf_nlfa_plfa_logratio_expected"] = np.log(
            (df_plfa_re_agg.loc[both, "nlfa_16_1w5_expected"] + EPS)
            / (df_plfa_re_agg.loc[both, "plfa_s16_1w5_expected"] + EPS)
        )

        unparseable_site_ids = (
            df_plfa_re.loc[df_plfa_re["canonical"].isna(), "site_id"].astype(str).tolist()
        )

        df_plfa_expected_on_base = df_base[["canonical"]].merge(
            df_plfa_re_agg[
                [
                    "canonical",
                    "plfa_s16_1w5_expected",
                    "nlfa_16_1w5_expected",
                    "amf_nlfa_plfa_logratio_expected",
                ]
            ],
            on="canonical",
            how="left",
        )
        df_plfa_cmp = df_merged.merge(df_plfa_expected_on_base, on="canonical", how="left")

        plfa_cmp_cols = [
            ("plfa_s16_1w5", "plfa_s16_1w5_expected"),
            ("nlfa_16_1w5", "nlfa_16_1w5_expected"),
            ("amf_nlfa_plfa_logratio", "amf_nlfa_plfa_logratio_expected"),
        ]

        check7_mismatch_total = 0
        details_parts = []
        for observed_col, expected_col in plfa_cmp_cols:
            mism_mask = compare_numeric(df_plfa_cmp[expected_col], df_plfa_cmp[observed_col], TOL)
            n_mism = int(mism_mask.sum())
            check7_mismatch_total += n_mism
            max_diff = max_abs_diff(df_plfa_cmp[expected_col], df_plfa_cmp[observed_col])
            details_parts.append(f"{observed_col}:n={n_mism},max_diff={max_diff:.6g}")

            if n_mism > 0:
                for _, row in df_plfa_cmp.loc[mism_mask, ["canonical", expected_col, observed_col]].head(30).iterrows():
                    diagnostics_rows.append(
                        {
                            "check_id": "7",
                            "issue_type": "plfa_mismatch",
                            "canonical": row["canonical"],
                            "field": observed_col,
                            "expected": row[expected_col],
                            "observed": row[observed_col],
                            "abs_diff": (
                                ""
                                if pd.isna(row[expected_col]) or pd.isna(row[observed_col])
                                else abs(float(row[expected_col] - row[observed_col]))
                            ),
                            "notes": "Recomputed from PLFA source",
                        }
                    )

        add_check(
            summary_rows,
            "7",
            "PLFA merge and lipid log-ratio correctness",
            "PASS" if check7_mismatch_total == 0 else "FAIL",
            check7_mismatch_total,
            "; ".join(details_parts) + f"; unparseable_site_ids={len(unparseable_site_ids)}",
        )

    # 8) Missingness audit
    miss_cols = [
        "amf_total_reads",
        "amf_prop_rhizophilic_abund",
        "amf_ruderality_logratio_abund",
        "plfa_s16_1w5",
        "nlfa_16_1w5",
        "amf_nlfa_plfa_logratio",
    ]
    missingness_stats: list[tuple[str, int, float]] = []
    for col in miss_cols:
        if col in df_merged.columns:
            n_nan = int(df_merged[col].isna().sum())
            pct_nan = 100.0 * n_nan / len(df_merged) if len(df_merged) else 0.0
            missingness_stats.append((col, n_nan, pct_nan))

    otu_present = set(df_otu["canonical"].dropna())
    site = df_plfa["Site ID"].astype(str).str.strip()
    site_normalized = normalize_plfa_site_ids(site)
    extracted = site_normalized.str.extract(r"^(D\d{3})([AN])(\d+)$")
    canonical_from_plfa = np.where(extracted[0].notna(), extracted[0] + "." + extracted[1] + extracted[2], np.nan)
    lipid_present = set(pd.Series(canonical_from_plfa).dropna().astype(str))

    base_canonicals = df_base["canonical"].dropna().astype(str)
    otu_yes = base_canonicals.isin(otu_present)
    lipid_yes = base_canonicals.isin(lipid_present)
    n_otu_yes_lipid_no = int((otu_yes & ~lipid_yes).sum())
    n_lipid_yes_otu_no = int((lipid_yes & ~otu_yes).sum())
    n_both_yes = int((otu_yes & lipid_yes).sum())
    n_both_no = int((~otu_yes & ~lipid_yes).sum())

    add_check(
        summary_rows,
        "8",
        "Missingness and overlap audit",
        "PASS",
        0,
        (
            f"otu_only={n_otu_yes_lipid_no}; lipid_only={n_lipid_yes_otu_no}; "
            f"both_present={n_both_yes}; both_missing={n_both_no}"
        ),
    )

    # 9) Optional diagnostics (lightweight summaries)
    response_cols = [
        "amf_ruderality_logratio_abund",
        "amf_nlfa_plfa_logratio",
        "amf_prop_rhizophilic_abund",
    ]
    dist_lines: list[str] = []
    for col in response_cols:
        if col in df_merged.columns:
            vals = pd.to_numeric(df_merged[col], errors="coerce")
            dist_lines.append(
                f"{col}: min={vals.min(skipna=True):.6g}, median={vals.median(skipna=True):.6g}, max={vals.max(skipna=True):.6g}"
            )

    top_rud = df_merged[["canonical", "amf_ruderality_logratio_abund"]].copy()
    top_rud["abs_rud"] = top_rud["amf_ruderality_logratio_abund"].abs()
    top_rud = top_rud.sort_values("abs_rud", ascending=False).head(10)

    top_lipid = df_merged[["canonical", "amf_nlfa_plfa_logratio"]].copy()
    top_lipid["abs_lipid"] = top_lipid["amf_nlfa_plfa_logratio"].abs()
    top_lipid = top_lipid.sort_values("abs_lipid", ascending=False).head(10)

    add_check(
        summary_rows,
        "9",
        "Optional diagnostics summaries",
        "PASS",
        0,
        "Computed distribution stats and top-10 extremes for key response variables",
    )

    # Write outputs
    summary_path = validation_dir / "validation_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    diagnostics_path = validation_dir / "diagnostics_samples_flagged.csv"
    if diagnostics_rows:
        pd.DataFrame(diagnostics_rows).to_csv(diagnostics_path, index=False)
    else:
        pd.DataFrame(
            columns=[
                "check_id",
                "issue_type",
                "canonical",
                "field",
                "expected",
                "observed",
                "abs_diff",
                "notes",
            ]
        ).to_csv(diagnostics_path, index=False)

    report_lines = [
        "# Validation Report - AMF Metadata Outputs",
        "",
        "## Scope",
        "Validated previously generated AMF merged metadata and OTU-to-trait mapping outputs against raw source files.",
        "",
        "## Files",
        f"- Merged: `{merged_path}`",
        f"- Mapping: `{map_path}`",
        f"- Summary table: `{summary_path}`",
        f"- Diagnostics: `{diagnostics_path}`",
        "",
        "## Check Results",
    ]

    for row in summary_rows:
        report_lines.append(
            f"- Check {row['check_id']} [{row['status']}]: {row['check_name']} | affected={row['n_affected']} | {row['details']}"
        )

    report_lines.extend(
        [
            "",
            "## Missingness",
        ]
    )
    for col, n_nan, pct_nan in missingness_stats:
        report_lines.append(f"- {col}: NaN={n_nan} ({pct_nan:.2f}%)")

    report_lines.extend(
        [
            "",
            "## OTU/Lipid Availability",
            f"- OTU present & lipid missing: {n_otu_yes_lipid_no}",
            f"- Lipid present & OTU missing: {n_lipid_yes_otu_no}",
            f"- Both present: {n_both_yes}",
            f"- Both missing: {n_both_no}",
            "",
            "## Lightweight Diagnostics",
        ]
    )
    report_lines.extend([f"- {line}" for line in dist_lines])

    report_lines.append("- Top 10 by |amf_ruderality_logratio_abund|:")
    for _, row in top_rud.iterrows():
        report_lines.append(
            f"  - {row['canonical']}: {row['amf_ruderality_logratio_abund']}"
        )

    report_lines.append("- Top 10 by |amf_nlfa_plfa_logratio|:")
    for _, row in top_lipid.iterrows():
        report_lines.append(f"  - {row['canonical']}: {row['amf_nlfa_plfa_logratio']}")

    if unexpected_guild_strings:
        report_lines.extend(
            [
                "",
                "## Unexpected Guild Strings",
                "- Found in `culturable_vt.csv` and expected to be coerced to NaN:",
                f"- {', '.join(unexpected_guild_strings)}",
            ]
        )

    if "unparseable_site_ids" in locals() and unparseable_site_ids:
        report_lines.extend(
            [
                "",
                "## Unparseable PLFA Site IDs",
                f"- Count: {len(unparseable_site_ids)}",
                "- First 30:",
                f"- {', '.join(unparseable_site_ids[:30])}",
            ]
        )

    report_path = validation_dir / "validation_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    critical_fail = False
    for row in summary_rows:
        if row["check_id"] in CRITICAL_FAIL_CHECKS and row["status"] == "FAIL":
            critical_fail = True
            break

    pass_count = sum(1 for row in summary_rows if row["status"] == "PASS")
    fail_count = sum(1 for row in summary_rows if row["status"] == "FAIL")
    warn_count = sum(1 for row in summary_rows if row["status"] == "WARN")

    print(f"Validation summary: PASS={pass_count}, FAIL={fail_count}, WARN={warn_count}")
    print(f"Validation report: {report_path}")
    print(f"Validation summary CSV: {summary_path}")
    print(f"Diagnostics CSV: {diagnostics_path}")

    if critical_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
