#!/usr/bin/env python3

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


EPS = 1e-6
VALID_GUILDS = {"Rhizophilic", "Edaphophilic", "Ancestral"}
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
KOHOUT_REQUIRED_COLS = [
    "sp",
    "ratio_median",
    "ratio_upr90",
    "ratio_lwr90",
    "ratio_upr70",
    "ratio_lwr70",
]


def compute_shannon(matrix: pd.DataFrame) -> pd.Series:
    totals = matrix.sum(axis=1)
    proportions = matrix.div(totals.replace(0, np.nan), axis=0)
    proportions_pos = proportions.where(proportions > 0, np.nan)
    shannon = -(proportions_pos * np.log(proportions_pos)).sum(axis=1, skipna=True)
    shannon = shannon.fillna(0.0)
    return shannon


def normalize_sample_ids(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip().str.replace(".", "", regex=False)
    normalized = normalized.str.replace(r"[cC]$", "", regex=True)
    return normalized


def load_inext_diversity(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            "Missing iNEXT diversity file: "
            f"{path}. Run scripts/prep/iNEXT_split_communities_amf_its.R first."
        )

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
            "Diversity_hat": "AMF_AMF",
            "q": "AMF_AMF_q",
            "TargetCoverage": "AMF_AMF_target_coverage",
            "Coverage": "AMF_AMF_observed_coverage",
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

    expected_its_cols = [f"ITS_{group}" for group in INEXT_ITS_GROUPS]
    for col in expected_its_cols:
        if col not in its_wide.columns:
            its_wide[col] = np.nan

    merged = amf.merge(its_wide[["canonical_norm", *expected_its_cols]], on="canonical_norm", how="outer")
    if merged["canonical_norm"].duplicated().any():
        dupes = merged.loc[merged["canonical_norm"].duplicated(), "canonical_norm"].astype(str).tolist()[:10]
        raise ValueError(f"Duplicate canonical_norm values in iNEXT output: {dupes}")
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

    vt_ids = header_parts[1:]
    cult_values = cult_parts[1:]
    guild_values_raw = guild_parts[1:]

    unexpected_guilds: list[str] = []
    rows: list[dict[str, object]] = []

    for vt_id, cult_val, guild_raw in zip(vt_ids, cult_values, guild_values_raw, strict=True):
        culturable: float | int
        if cult_val in {"0", "1"}:
            culturable = int(cult_val)
        else:
            culturable = np.nan

        guild_clean: object
        if guild_raw in {"", "NA"}:
            guild_clean = np.nan
        elif guild_raw in VALID_GUILDS:
            guild_clean = guild_raw
        else:
            guild_clean = np.nan
            unexpected_guilds.append(guild_raw)

        rows.append(
            {
                "vt_id": vt_id,
                "culturable": culturable,
                "guild": guild_clean,
            }
        )

    df_traits_long = pd.DataFrame(rows)
    unexpected_unique = sorted(set(unexpected_guilds))
    return df_traits_long, unexpected_unique


def build_otu_map(otu_cols: list[str], df_traits_long: pd.DataFrame) -> pd.DataFrame:
    mapped_rows: list[dict[str, object]] = []
    direct_pattern = re.compile(r"^VT\d+$")
    vtx_pattern = re.compile(r"^VTX(\d+)$")

    for otu_col in otu_cols:
        vt_id: object = np.nan
        map_rule = "unmapped_nonVTX"

        if direct_pattern.match(otu_col):
            vt_id = otu_col
            map_rule = "direct_VT"
        else:
            match = vtx_pattern.match(otu_col)
            if match:
                vt_num = int(match.group(1))
                vt_id = f"VT{vt_num:05d}"
                map_rule = "VTX_to_VT"

        mapped_rows.append(
            {
                "otu_col": otu_col,
                "vt_id": vt_id,
                "map_rule": map_rule,
            }
        )

    df_otu_map = pd.DataFrame(mapped_rows)
    df_otu_map = df_otu_map.merge(df_traits_long, on="vt_id", how="left", indicator=True)

    missing_trait_mask = (df_otu_map["vt_id"].notna()) & (df_otu_map["_merge"] == "left_only")
    df_otu_map.loc[missing_trait_mask, "map_rule"] = "unmapped_missing_trait"
    df_otu_map = df_otu_map.drop(columns=["_merge"])
    return df_otu_map


def build_kohout_table(path: Path) -> pd.DataFrame:
    df_kohout = pd.read_excel(path)
    missing_cols = [col for col in KOHOUT_REQUIRED_COLS if col not in df_kohout.columns]
    if missing_cols:
        raise ValueError(f"Kohout table missing required columns: {missing_cols}")

    df_kohout = df_kohout[KOHOUT_REQUIRED_COLS].copy()
    df_kohout["sp"] = df_kohout["sp"].astype(str).str.strip()
    if df_kohout["sp"].duplicated().any():
        duplicates = df_kohout.loc[df_kohout["sp"].duplicated(), "sp"].head(10).tolist()
        raise ValueError(f"Duplicate Kohout `sp` IDs found, first examples: {duplicates}")

    numeric_cols = [col for col in KOHOUT_REQUIRED_COLS if col != "sp"]
    for col in numeric_cols:
        df_kohout[col] = pd.to_numeric(df_kohout[col], errors="coerce")

    if (df_kohout["ratio_median"] <= 0).any() or df_kohout["ratio_median"].isna().any():
        raise ValueError("Kohout ratio_median must be positive and non-null")

    df_kohout["amf_bai_log_median"] = np.log(df_kohout["ratio_median"])

    strong_rhiz = df_kohout["ratio_lwr90"] > 1.0
    moderate_rhiz = (df_kohout["ratio_lwr70"] > 1.0) & ~strong_rhiz
    strong_edaph = df_kohout["ratio_upr90"] < 1.0
    moderate_edaph = (df_kohout["ratio_upr70"] < 1.0) & ~strong_edaph
    df_kohout["amf_bai_class"] = np.select(
        [strong_rhiz, moderate_rhiz, strong_edaph, moderate_edaph],
        [
            "strong_rhizophilic",
            "moderate_rhizophilic",
            "strong_edaphophilic",
            "moderate_edaphophilic",
        ],
        default="neutral",
    )
    return df_kohout


def otu_to_kohout_sp(otu_col: str, vt_id: object) -> object:
    otu_clean = str(otu_col).strip()
    if re.match(r"^VTX\d+$", otu_clean):
        return otu_clean

    if pd.notna(vt_id):
        vt_clean = str(vt_id).strip()
        match = re.match(r"^VT(\d+)$", vt_clean)
        if match:
            return f"VTX{int(match.group(1)):05d}"

    return np.nan


def compute_kohout_sample_metrics(
    df_otu_numeric: pd.DataFrame,
    otu_cols: list[str],
    df_otu_map: pd.DataFrame,
) -> pd.DataFrame:
    df_metrics = pd.DataFrame({"canonical": df_otu_numeric["canonical"]})
    if not otu_cols:
        return df_metrics

    otu_matrix = df_otu_numeric[otu_cols].to_numpy(dtype=float)
    total_reads = otu_matrix.sum(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.divide(
            otu_matrix,
            total_reads[:, None],
            out=np.zeros_like(otu_matrix, dtype=float),
            where=total_reads[:, None] > 0,
        )
    hell = np.sqrt(rel)

    map_indexed = df_otu_map.set_index("otu_col")
    trait_series = map_indexed.reindex(otu_cols)["ratio_median"]
    has_trait = trait_series.notna().fillna(False).to_numpy(dtype=bool)
    class_labels = map_indexed.reindex(otu_cols)["amf_bai_class"].fillna("missing").astype(str).to_numpy()

    trait_reads = otu_matrix[:, has_trait].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        df_metrics["amf_bai_trait_coverage_reads"] = np.where(
            total_reads > 0,
            trait_reads / total_reads,
            np.nan,
        )

    present_otu = otu_matrix > 0
    present_count = present_otu.sum(axis=1)
    present_trait_count = present_otu[:, has_trait].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        df_metrics["amf_bai_trait_coverage_otus"] = np.where(
            present_count > 0,
            present_trait_count / present_count,
            np.nan,
        )

    log_vals = map_indexed.reindex(otu_cols)["amf_bai_log_median"].to_numpy(dtype=float)
    log_vals_trait = log_vals[has_trait]
    if log_vals_trait.size > 0:
        present_trait = present_otu[:, has_trait]
        present_trait_den = present_trait.sum(axis=1)
        mean_log_num = present_trait @ log_vals_trait
        with np.errstate(invalid="ignore", divide="ignore"):
            df_metrics["amf_mean_bai_log_present"] = np.where(
                present_trait_den > 0,
                mean_log_num / present_trait_den,
                np.nan,
            )

        cwm_reads_num = otu_matrix[:, has_trait] @ log_vals_trait
        with np.errstate(invalid="ignore", divide="ignore"):
            df_metrics["amf_cwm_bai_log_reads"] = np.where(
                trait_reads > 0,
                cwm_reads_num / trait_reads,
                np.nan,
            )

        log_read_weights = np.log1p(otu_matrix[:, has_trait])
        log_read_den = log_read_weights.sum(axis=1)
        cwm_logreads_num = log_read_weights @ log_vals_trait
        with np.errstate(invalid="ignore", divide="ignore"):
            df_metrics["amf_cwm_bai_log_logreads"] = np.where(
                log_read_den > 0,
                cwm_logreads_num / log_read_den,
                np.nan,
            )

        hell_trait = hell[:, has_trait]
        hell_den = hell_trait.sum(axis=1)
        cwm_hell_num = hell_trait @ log_vals_trait
        with np.errstate(invalid="ignore", divide="ignore"):
            df_metrics["amf_cwm_bai_log_hellinger"] = np.where(
                hell_den > 0,
                cwm_hell_num / hell_den,
                np.nan,
            )
    else:
        df_metrics["amf_mean_bai_log_present"] = np.nan
        df_metrics["amf_cwm_bai_log_reads"] = np.nan
        df_metrics["amf_cwm_bai_log_hellinger"] = np.nan

    strong_rhiz = class_labels == "strong_rhizophilic"
    strong_edaph = class_labels == "strong_edaphophilic"
    rhiz_total = np.isin(class_labels, ["strong_rhizophilic", "moderate_rhizophilic"])
    edaph_total = np.isin(class_labels, ["strong_edaphophilic", "moderate_edaphophilic"])

    with np.errstate(invalid="ignore", divide="ignore"):
        df_metrics["amf_prop_reads_strong_rhizophilic"] = np.where(
            total_reads > 0,
            otu_matrix[:, strong_rhiz].sum(axis=1) / total_reads,
            np.nan,
        )
        df_metrics["amf_prop_reads_strong_edaphophilic"] = np.where(
            total_reads > 0,
            otu_matrix[:, strong_edaph].sum(axis=1) / total_reads,
            np.nan,
        )
        df_metrics["amf_prop_reads_rhizophilic_total"] = np.where(
            total_reads > 0,
            otu_matrix[:, rhiz_total].sum(axis=1) / total_reads,
            np.nan,
        )
        df_metrics["amf_prop_reads_edaphophilic_total"] = np.where(
            total_reads > 0,
            otu_matrix[:, edaph_total].sum(axis=1) / total_reads,
            np.nan,
        )

    return df_metrics


def build_plfa_table(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_plfa = pd.read_excel(path, sheet_name="Sheet1")

    required_cols = ["Site ID", "s16:1w5", "16:1w5 NLFA"]
    missing_cols = [col for col in required_cols if col not in df_plfa.columns]
    if missing_cols:
        raise ValueError(f"PLFA file is missing required columns: {missing_cols}")

    df_plfa = df_plfa.copy()
    site_id_series = df_plfa["Site ID"].astype(str).str.strip()
    site_id_normalized = site_id_series.str.replace(r"[Cab]$", "", regex=True)
    missing_terminal_num = ~site_id_normalized.str.match(r"^.*\d$")
    site_id_normalized = site_id_normalized.where(~missing_terminal_num, site_id_normalized + "1")
    extracted = site_id_normalized.str.extract(r"^(D\d{3})([AN])(\d+)$")

    canonical = np.where(
        extracted[0].notna(),
        extracted[0] + "." + extracted[1] + extracted[2],
        np.nan,
    )
    df_plfa["canonical"] = canonical
    df_plfa["Site ID normalized"] = site_id_normalized

    df_invalid_site_id = df_plfa[df_plfa["canonical"].isna()][["Site ID", "Site ID normalized"]].copy()

    df_plfa_keep = df_plfa[["canonical", "s16:1w5", "16:1w5 NLFA"]].rename(
        columns={
            "s16:1w5": "plfa_s16_1w5",
            "16:1w5 NLFA": "nlfa_16_1w5",
        }
    )
    df_plfa_keep["plfa_s16_1w5"] = pd.to_numeric(df_plfa_keep["plfa_s16_1w5"], errors="coerce")
    df_plfa_keep["nlfa_16_1w5"] = pd.to_numeric(df_plfa_keep["nlfa_16_1w5"], errors="coerce")

    df_plfa_keep = (
        df_plfa_keep.dropna(subset=["canonical"])
        .groupby("canonical", as_index=False)
        .agg(
            plfa_s16_1w5=("plfa_s16_1w5", "mean"),
            nlfa_16_1w5=("nlfa_16_1w5", "mean"),
        )
    )

    both_present = df_plfa_keep["plfa_s16_1w5"].notna() & df_plfa_keep["nlfa_16_1w5"].notna()
    df_plfa_keep["amf_nlfa_plfa_logratio"] = np.nan
    df_plfa_keep.loc[both_present, "amf_nlfa_plfa_logratio"] = np.log(
        (df_plfa_keep.loc[both_present, "nlfa_16_1w5"] + EPS)
        / (df_plfa_keep.loc[both_present, "plfa_s16_1w5"] + EPS)
    )

    return df_plfa_keep, df_invalid_site_id


def main() -> None:
    workdir = Path(".").resolve()
    output_dir = workdir / "Output_AMF_Metadata"
    output_dir.mkdir(parents=True, exist_ok=True)

    base_path = workdir / "Final_data_with_diversity_prefixed.csv"
    otu_path = workdir / "AMF_OTU_table_final.tsv"
    traits_path = workdir / "culturable_vt.csv"
    kohout_path = workdir / "Kohout_table.xlsx"
    plfa_path = workdir / "DarkDivNet_PLFA_NLFA.xlsx"
    inext_path = workdir / "data" / "derived" / "iNEXT" / "inext_amf_its_q1_coverage.csv"

    df_base = pd.read_csv(base_path, dtype={"canonical": "string"})
    if "canonical" not in df_base.columns:
        raise ValueError("Base file missing required column: canonical")
    if df_base["canonical"].isna().any():
        raise AssertionError("Base canonical has null values")
    if not df_base["canonical"].is_unique:
        raise AssertionError("Base canonical must be unique")
    df_base["canonical_norm"] = normalize_sample_ids(df_base["canonical"])

    df_inext = load_inext_diversity(inext_path)

    overlap_inext = df_base[["canonical", "canonical_norm"]].merge(
        df_inext,
        on="canonical_norm",
        how="left",
    )
    for col in ["AMF_AMF", *[f"ITS_{group}" for group in INEXT_ITS_GROUPS]]:
        if col in overlap_inext.columns:
            df_base[col] = overlap_inext[col].values
    for col in ["AMF_AMF_q", "AMF_AMF_target_coverage", "AMF_AMF_observed_coverage"]:
        if col in overlap_inext.columns:
            df_base[col] = overlap_inext[col].values
    df_base = df_base.drop(columns=["canonical_norm"])

    df_otu_raw = pd.read_csv(otu_path, sep="\t")
    if df_otu_raw.columns[0] == "Unnamed: 0":
        df_otu_raw = df_otu_raw.rename(columns={"Unnamed: 0": "canonical"})
    elif df_otu_raw.columns[0] != "canonical":
        df_otu_raw = df_otu_raw.rename(columns={df_otu_raw.columns[0]: "canonical"})

    unnamed_drop_cols = [
        col for col in df_otu_raw.columns if col.startswith("Unnamed:") and col != "canonical"
    ]
    if unnamed_drop_cols:
        df_otu_raw = df_otu_raw.drop(columns=unnamed_drop_cols)

    df_otu_raw["canonical"] = df_otu_raw["canonical"].astype("string").str.strip()
    otu_cols = [col for col in df_otu_raw.columns if col != "canonical"]

    df_otu_numeric = df_otu_raw.copy()
    df_otu_numeric[otu_cols] = df_otu_numeric[otu_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    df_otu_metrics = pd.DataFrame({"canonical": df_otu_numeric["canonical"]})
    df_otu_metrics["amf_total_reads"] = df_otu_numeric[otu_cols].sum(axis=1)
    df_otu_metrics["amf_richness_vt"] = (df_otu_numeric[otu_cols] > 0).sum(axis=1)
    df_otu_metrics["amf_shannon"] = compute_shannon(df_otu_numeric[otu_cols])

    df_traits_long, unexpected_guilds = parse_traits_file(traits_path)
    df_kohout = build_kohout_table(kohout_path)

    df_otu_map = build_otu_map(otu_cols, df_traits_long)
    df_otu_map["kohout_sp"] = [
        otu_to_kohout_sp(otu_col, vt_id)
        for otu_col, vt_id in zip(df_otu_map["otu_col"], df_otu_map["vt_id"], strict=True)
    ]
    df_otu_map = df_otu_map.merge(df_kohout, left_on="kohout_sp", right_on="sp", how="left")

    mapping_out_path = output_dir / "amf_otu_to_trait_mapping_long.csv"
    df_otu_map.to_csv(mapping_out_path, index=False)

    kohout_mapping_out_path = output_dir / "amf_otu_to_kohout_bai_mapping.csv"
    kohout_mapping_cols = [
        "otu_col",
        "vt_id",
        "kohout_sp",
        "ratio_median",
        "ratio_upr90",
        "ratio_lwr90",
        "ratio_upr70",
        "ratio_lwr70",
        "amf_bai_log_median",
        "amf_bai_class",
    ]
    df_otu_map[kohout_mapping_cols].to_csv(kohout_mapping_out_path, index=False)

    guild_cols = {
        "Rhizophilic": "reads_rhizophilic",
        "Edaphophilic": "reads_edaphophilic",
        "Ancestral": "reads_ancestral",
    }

    df_otu_summaries = df_otu_metrics.copy()
    for guild_name, output_col in guild_cols.items():
        guild_otus = df_otu_map.loc[df_otu_map["guild"] == guild_name, "otu_col"].tolist()
        if guild_otus:
            df_otu_summaries[output_col] = df_otu_numeric[guild_otus].sum(axis=1)
        else:
            df_otu_summaries[output_col] = 0.0

    culturable_otus = df_otu_map.loc[df_otu_map["culturable"] == 1, "otu_col"].tolist()
    if culturable_otus:
        df_otu_summaries["reads_cultured"] = df_otu_numeric[culturable_otus].sum(axis=1)
    else:
        df_otu_summaries["reads_cultured"] = 0.0

    df_otu_summaries["amf_prop_rhizophilic_abund"] = np.where(
        df_otu_summaries["amf_total_reads"] > 0,
        df_otu_summaries["reads_rhizophilic"] / df_otu_summaries["amf_total_reads"],
        np.nan,
    )
    df_otu_summaries["amf_ruderality_logratio_abund"] = np.log(
        (df_otu_summaries["reads_rhizophilic"] + 1.0)
        / (df_otu_summaries["reads_edaphophilic"] + 1.0)
    )

    positive_total = df_otu_summaries["amf_total_reads"] > 0
    df_otu_summaries["amf_log_prop_cultured"] = np.where(
        positive_total,
        np.log(
            (df_otu_summaries["reads_cultured"] + EPS)
            / (df_otu_summaries["amf_total_reads"] + EPS)
        ),
        np.nan,
    )
    df_otu_summaries["amf_prop_reads_cultured"] = np.where(
        positive_total,
        df_otu_summaries["reads_cultured"] / df_otu_summaries["amf_total_reads"],
        np.nan,
    )
    df_otu_summaries["amf_log_prop_ancestral"] = np.where(
        positive_total,
        np.log(
            (df_otu_summaries["reads_ancestral"] + EPS)
            / (df_otu_summaries["amf_total_reads"] + EPS)
        ),
        np.nan,
    )
    df_otu_summaries["amf_log_prop_edaphophilic"] = np.where(
        positive_total,
        np.log(
            (df_otu_summaries["reads_edaphophilic"] + EPS)
            / (df_otu_summaries["amf_total_reads"] + EPS)
        ),
        np.nan,
    )
    df_otu_summaries["amf_log_prop_rhizophilic"] = np.where(
        positive_total,
        np.log(
            (df_otu_summaries["reads_rhizophilic"] + EPS)
            / (df_otu_summaries["amf_total_reads"] + EPS)
        ),
        np.nan,
    )

    df_kohout_metrics = compute_kohout_sample_metrics(
        df_otu_numeric=df_otu_numeric,
        otu_cols=otu_cols,
        df_otu_map=df_otu_map,
    )
    df_otu_summaries = df_otu_summaries.merge(df_kohout_metrics, on="canonical", how="left")

    df_plfa_keep, df_invalid_site_id = build_plfa_table(plfa_path)

    otu_match_lookup = df_otu_summaries[["canonical"]].drop_duplicates().assign(_otu_match=True)
    lipid_match_lookup = df_plfa_keep[["canonical"]].dropna().drop_duplicates().assign(_lipid_match=True)

    df_merged = df_base.merge(df_otu_summaries, on="canonical", how="left")
    df_merged = df_merged.merge(df_plfa_keep, on="canonical", how="left")

    df_coverage = df_base[["canonical"]].merge(otu_match_lookup, on="canonical", how="left")
    df_coverage = df_coverage.merge(lipid_match_lookup, on="canonical", how="left")
    df_coverage["_otu_match"] = df_coverage["_otu_match"].notna()
    df_coverage["_lipid_match"] = df_coverage["_lipid_match"].notna()

    if len(df_merged) != len(df_base):
        raise AssertionError("Row count changed after merging")
    if df_merged["canonical"].isna().any():
        raise AssertionError("Merged canonical has null values")
    if not df_merged["canonical"].is_unique:
        raise AssertionError("Merged canonical must be unique")

    read_cols = ["reads_rhizophilic", "reads_edaphophilic", "reads_ancestral"]
    for col in read_cols:
        if (df_merged[col].dropna() < 0).any():
            raise AssertionError(f"Negative values found in {col}")
    if (df_merged["amf_total_reads"].dropna() < 0).any():
        raise AssertionError("Negative values found in amf_total_reads")

    mapped_sum = (
        df_merged["reads_rhizophilic"].fillna(0.0)
        + df_merged["reads_edaphophilic"].fillna(0.0)
        + df_merged["reads_ancestral"].fillna(0.0)
    )
    if (df_merged["amf_total_reads"].fillna(0.0) + 1e-9 < mapped_sum).any():
        raise AssertionError("amf_total_reads is less than mapped guild sums for at least one sample")

    positive_total_merged = df_merged["amf_total_reads"] > 0
    prop_vals = df_merged.loc[positive_total_merged, "amf_prop_rhizophilic_abund"].dropna()
    if ((prop_vals < -1e-9) | (prop_vals > 1 + 1e-9)).any():
        raise AssertionError("amf_prop_rhizophilic_abund outside [0,1] for positive-total samples")

    log_prop_cols = [
        "amf_log_prop_cultured",
        "amf_log_prop_ancestral",
        "amf_log_prop_edaphophilic",
        "amf_log_prop_rhizophilic",
    ]
    for col in log_prop_cols:
        if not np.isfinite(df_merged.loc[positive_total_merged, col].dropna()).all():
            raise AssertionError(f"Non-finite values found in {col} for positive-total samples")

    kohout_cols_required = [
        "amf_mean_bai_log_present",
        "amf_cwm_bai_log_hellinger",
        "amf_cwm_bai_log_reads",
        "amf_cwm_bai_log_logreads",
        "amf_prop_reads_strong_rhizophilic",
        "amf_prop_reads_strong_edaphophilic",
        "amf_prop_reads_rhizophilic_total",
        "amf_prop_reads_edaphophilic_total",
        "amf_bai_trait_coverage_reads",
        "amf_bai_trait_coverage_otus",
    ]
    for col in kohout_cols_required:
        if col not in df_merged.columns:
            raise AssertionError(f"Missing Kohout-derived column: {col}")

    for col in [
        "amf_bai_trait_coverage_reads",
        "amf_bai_trait_coverage_otus",
        "amf_prop_reads_strong_rhizophilic",
        "amf_prop_reads_strong_edaphophilic",
        "amf_prop_reads_rhizophilic_total",
        "amf_prop_reads_edaphophilic_total",
        "amf_prop_reads_cultured",
    ]:
        vals = df_merged[col].dropna()
        if ((vals < -1e-9) | (vals > 1 + 1e-9)).any():
            raise AssertionError(f"{col} outside [0,1]")

    coverage_positive = df_merged["amf_bai_trait_coverage_reads"] > 0
    for col in [
        "amf_mean_bai_log_present",
        "amf_cwm_bai_log_hellinger",
        "amf_cwm_bai_log_reads",
        "amf_cwm_bai_log_logreads",
    ]:
        if not np.isfinite(df_merged.loc[coverage_positive, col].dropna()).all():
            raise AssertionError(f"Non-finite values found in {col} where trait coverage > 0")

    out_merged_path = output_dir / "darkdivnet_amf_merged_metadata.csv"
    df_merged.to_csv(out_merged_path, index=False)

    total_otu_cols = len(df_otu_map)
    mapped_to_vt = int(df_otu_map["vt_id"].notna().sum())
    with_valid_guild = int(df_otu_map["guild"].isin(VALID_GUILDS).sum())
    with_kohout_bai = int(df_otu_map["ratio_median"].notna().sum())
    unmapped_otu_names = (
        df_otu_map.loc[df_otu_map["vt_id"].isna(), "otu_col"].astype(str).tolist()
    )
    unmapped_first_30 = unmapped_otu_names[:30]

    otu_match_count = int(df_coverage["_otu_match"].sum())
    lipid_match_count = int(df_coverage["_lipid_match"].sum())
    both_match_count = int((df_coverage["_otu_match"] & df_coverage["_lipid_match"]).sum())

    qa_lines = [
        "# QA Report - AMF Metadata Integration",
        "",
        "## Inputs",
        f"- Base metadata: `{base_path.name}`",
        f"- OTU table: `{otu_path.name}`",
        f"- Trait table: `{traits_path.name}`",
        f"- Kohout BAI table: `{kohout_path.name}`",
        f"- PLFA/NLFA table: `{plfa_path.name}`",
        f"- iNEXT diversity table: `{inext_path}`",
        "",
        "## Required Assertions",
        f"- Row count preserved: {len(df_merged)} == {len(df_base)}",
        f"- Canonical uniqueness preserved: {df_merged['canonical'].is_unique}",
        "",
        "## Join Coverage",
        f"- Base samples with OTU match: {otu_match_count}",
        f"- Base samples with lipid match: {lipid_match_count}",
        f"- Base samples with both matches: {both_match_count}",
        "",
        "## OTU-to-Trait Mapping Coverage",
        f"- Total OTU columns: {total_otu_cols}",
        (
            "- Mapped to vt_id: "
            f"{mapped_to_vt} ({mapped_to_vt / total_otu_cols:.3f})"
            if total_otu_cols > 0
            else "- Mapped to vt_id: 0 (NA)"
        ),
        (
            "- With valid guild assignment: "
            f"{with_valid_guild} ({with_valid_guild / total_otu_cols:.3f})"
            if total_otu_cols > 0
            else "- With valid guild assignment: 0 (NA)"
        ),
        (
            "- With Kohout BAI assignment: "
            f"{with_kohout_bai} ({with_kohout_bai / total_otu_cols:.3f})"
            if total_otu_cols > 0
            else "- With Kohout BAI assignment: 0 (NA)"
        ),
        (
            "- First 30 unmapped OTU columns: "
            + (", ".join(unmapped_first_30) if unmapped_first_30 else "None")
        ),
        "",
        "## Trait Parsing Notes",
    ]

    if unexpected_guilds:
        qa_lines.append(
            "- Unexpected guild strings found and set to NaN: " + ", ".join(unexpected_guilds)
        )
    else:
        qa_lines.append("- No unexpected guild strings found")

    invalid_site_ids = df_invalid_site_id["Site ID"].astype(str).tolist()
    qa_lines.extend(
        [
            "",
            "## PLFA Site ID Parsing",
            f"- Rows with unparseable Site ID -> canonical: {len(invalid_site_ids)}",
            (
                "- First unparseable Site IDs: "
                + (", ".join(invalid_site_ids[:30]) if invalid_site_ids else "None")
            ),
            "",
            "## Sanity Checks",
            "- `reads_rhizophilic`, `reads_edaphophilic`, `reads_ancestral` are non-negative",
            "- `amf_total_reads` is non-negative",
            "- `amf_total_reads >= reads_rhizophilic + reads_edaphophilic + reads_ancestral`",
            "- For samples with `amf_total_reads > 0`, `amf_prop_rhizophilic_abund` is in [0, 1]",
            "- Added culturability responses: `amf_prop_reads_cultured` and `amf_log_prop_cultured`",
            "- Added log-proportion responses: `amf_log_prop_ancestral`, `amf_log_prop_edaphophilic`, `amf_log_prop_rhizophilic`",
            "- Added Kohout BAI metrics: unweighted mean(log BAI) across present trait-bearing OTUs, CWM (Hellinger, read-weighted, and log(read+1)-weighted), class-based proportions, and trait coverage",
            "- Refreshed `AMF_AMF` and `ITS_*` diversity columns from the reproducible iNEXT q=1 coverage-standardized output",
            "",
            "## Outputs",
            f"- Merged table: `{out_merged_path}`",
            f"- OTU map table: `{mapping_out_path}`",
            f"- OTU Kohout BAI map table: `{kohout_mapping_out_path}`",
        ]
    )

    qa_path = output_dir / "QA_report.md"
    qa_path.write_text("\n".join(qa_lines) + "\n", encoding="utf-8")

    print(f"Wrote merged metadata: {out_merged_path}")
    print(f"Wrote OTU mapping table: {mapping_out_path}")
    print(f"Wrote OTU Kohout mapping table: {kohout_mapping_out_path}")
    print(f"Wrote QA report: {qa_path}")


if __name__ == "__main__":
    main()
