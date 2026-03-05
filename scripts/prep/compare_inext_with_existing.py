#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    inext_path = base_dir / "data" / "derived" / "iNEXT" / "inext_amf_its_q1_coverage.csv"
    existing_path = base_dir / "Final_data_with_diversity_prefixed.csv"
    report_path = base_dir / "docs" / "reports" / "inext_comparison_report.md"

    report_path.parent.mkdir(parents=True, exist_ok=True)

    if not inext_path.exists():
        report_path.write_text(
            "# iNEXT Comparison Report\n\n"
            f"Missing regenerated iNEXT file: `{inext_path}`.\n\n"
            "Run `scripts/prep/iNEXT_split_communities_amf_its.R` first.\n",
            encoding="utf-8",
        )
        print(f"Wrote report: {report_path}")
        return

    new_df = pd.read_csv(inext_path)
    old_df = pd.read_csv(existing_path)

    new_its = new_df[(new_df["Dataset"] == "ITS") & (new_df["GroupType"] == "FunctionalGroup")].copy()
    new_its["column_name"] = "ITS_" + new_its["GroupName"].astype(str)

    wide_new = (
        new_its[["SampleID", "column_name", "Diversity_hat"]]
        .pivot_table(index="SampleID", columns="column_name", values="Diversity_hat", aggfunc="first")
        .reset_index()
        .rename(columns={"SampleID": "canonical_norm"})
    )

    its_cols_old = [c for c in old_df.columns if c.startswith("ITS_")]
    old_work = old_df[["canonical", *its_cols_old]].copy()
    old_work["canonical_norm"] = (
        old_work["canonical"].astype(str).str.strip().str.replace(".", "", regex=False).str.replace(r"[cC]$", "", regex=True)
    )

    merged = old_work.merge(wide_new, on="canonical_norm", how="left", suffixes=("_old", "_new"))

    lines: list[str] = [
        "# iNEXT Comparison Report",
        "",
        f"- Existing source: `{existing_path}`",
        f"- Regenerated source: `{inext_path}`",
        f"- Samples in existing table: {len(old_df)}",
        f"- Samples with regenerated ITS values: {int(merged.filter(like='_new').notna().any(axis=1).sum())}",
        "",
        "## Column-level comparison",
        "",
        "| ITS column | n overlap | pearson r | MAE |",
        "|---|---:|---:|---:|",
    ]

    for col in its_cols_old:
        old_col = merged[f"{col}_old"] if f"{col}_old" in merged.columns else merged[col]
        new_col_name = f"{col}_new"
        if new_col_name not in merged.columns:
            lines.append(f"| {col} | 0 | NA | NA |")
            continue

        pair = pd.DataFrame({"old": old_col, "new": merged[new_col_name]}).dropna()
        if pair.empty:
            lines.append(f"| {col} | 0 | NA | NA |")
            continue

        corr = float(pair["old"].corr(pair["new"])) if len(pair) > 1 else np.nan
        mae = float(np.mean(np.abs(pair["old"] - pair["new"])))
        corr_txt = "NA" if np.isnan(corr) else f"{corr:.4f}"
        lines.append(f"| {col} | {len(pair)} | {corr_txt} | {mae:.4f} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote report: {report_path}")


if __name__ == "__main__":
    main()
