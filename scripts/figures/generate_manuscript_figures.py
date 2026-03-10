#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import struct
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.data import apply_clr  # noqa: E402
from src.data import build_target_and_groups  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.data import select_predictors  # noqa: E402


MAIN_DIR = ROOT / "manuscript" / "figures" / "main"
SUPP_DIR = ROOT / "manuscript" / "figures" / "supplement"
FIGURE_EXCLUDED_RESPONSES = {"amf_prop_reads_cultured"}


def _clean_ids(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".", "", regex=False)
        .str.replace(r"[cC]$", "", regex=True)
    )


def _assign_continent(lat: float, lon: float) -> str:
    if np.isnan(lat) or np.isnan(lon):
        return "Unknown"
    if -170 <= lon <= -30 and 5 <= lat <= 85:
        return "North America"
    if -95 <= lon <= -30 and -60 <= lat <= 15:
        return "South America"
    if -20 <= lon <= 55 and -35 <= lat <= 37:
        return "Africa"
    if -25 <= lon <= 45 and 35 <= lat <= 85:
        return "Europe"
    if 25 <= lon <= 180 and -10 <= lat <= 80:
        return "Asia"
    if 110 <= lon <= 180 and -50 <= lat <= 0:
        return "Oceania"
    return "Unknown"


def _read_shapefile_segments(shp_path: Path) -> list[np.ndarray]:
    segments: list[np.ndarray] = []
    with shp_path.open("rb") as fh:
        header = fh.read(100)
        if len(header) < 100:
            return segments

        while True:
            record_header = fh.read(8)
            if not record_header:
                break
            if len(record_header) < 8:
                break

            _, content_words = struct.unpack(">2i", record_header)
            content = fh.read(content_words * 2)
            if len(content) < 44:
                continue

            shape_type = struct.unpack("<i", content[:4])[0]
            if shape_type not in (3, 5):
                continue

            num_parts, num_points = struct.unpack("<2i", content[36:44])
            parts_start = 44
            parts_end = parts_start + num_parts * 4
            points_start = parts_end
            points_end = points_start + num_points * 16
            if len(content) < points_end:
                continue

            parts = struct.unpack(f"<{num_parts}i", content[parts_start:parts_end])
            points = np.frombuffer(content[points_start:points_end], dtype="<f8").reshape(-1, 2)

            for idx, start in enumerate(parts):
                end = parts[idx + 1] if idx + 1 < num_parts else num_points
                if end - start >= 2:
                    segments.append(points[start:end].copy())
    return segments


def _get_country_boundary_segments() -> list[np.ndarray]:
    map_dir = ROOT / "data" / "Maps"
    candidates = [
        map_dir / "110m_cultural" / "ne_110m_admin_0_countries_lakes.shp",
        map_dir / "110m_cultural" / "ne_110m_admin_0_countries.shp",
        map_dir / "110m_cultural" / "ne_110m_admin_0_boundary_lines_land.shp",
    ]
    for shp_path in candidates:
        if shp_path.exists():
            segments = _read_shapefile_segments(shp_path)
            if segments:
                return segments
    return []


def _pcoa_from_bray_curtis(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dist = squareform(pdist(matrix, metric="braycurtis"))
    n = dist.shape[0]
    h = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * h @ (dist ** 2) @ h
    eigvals, eigvecs = np.linalg.eigh(b)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    positive = eigvals > 1e-12
    eigvals = eigvals[positive]
    eigvecs = eigvecs[:, positive]
    coords = eigvecs * np.sqrt(eigvals)
    var = eigvals / eigvals.sum()
    return coords[:, :2], var[:2]


def _compute_shap_for_experiment(df_raw: pd.DataFrame, experiment_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    bundle_path = config.MODELS_ROOT / experiment_id / "model_bundle.joblib"
    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    target_col = str(bundle["target_col"])
    predictor_set = str(bundle["predictor_set"])

    _, _, valid_index = build_target_and_groups(df_raw, target_col=target_col)
    df = df_raw.loc[valid_index].copy()
    x_all, _, _, _ = select_predictors(df, predictor_set=predictor_set)
    x_pruned = x_all.drop(columns=bundle["corr_dropped"], errors="ignore")
    micro_cols = [col for col in bundle["micro_cols_after_corr"] if col in x_pruned.columns]
    x_clr = apply_clr(x_pruned, micro_cols, bundle["clr_pseudocount"])
    x_sel = x_clr[bundle["selected_features"]].copy()

    pre = model.named_steps["preprocess"]
    reg = model.named_steps["regressor"]
    x_trans = pre.transform(x_sel)
    if hasattr(x_trans, "toarray"):
        x_trans = x_trans.toarray()
    x_trans = np.asarray(x_trans)

    out_names = pre.get_feature_names_out()
    feat_names = [str(v).split("__", 1)[-1] for v in out_names]

    import shap

    explainer = shap.TreeExplainer(reg)
    shap_values = explainer.shap_values(x_trans)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    shap_values = np.asarray(shap_values)

    shap_df = pd.DataFrame(shap_values, columns=feat_names)
    x_df = pd.DataFrame(x_trans, columns=feat_names)
    return x_df, shap_df


def generate_figure1_map(meta: pd.DataFrame) -> Path:
    df = meta[["lat", "lon"]].copy()
    df = df.dropna()
    df["continent"] = [
        _assign_continent(float(lat), float(lon)) for lat, lon in zip(df["lat"], df["lon"])
    ]
    df = df[df["continent"] != "Unknown"].copy()

    order = [
        "Africa",
        "Asia",
        "Europe",
        "North America",
        "South America",
        "Oceania",
    ]
    colors = {
        "Africa": "#d73027",
        "Asia": "#4575b4",
        "Europe": "#fdae61",
        "North America": "#542788",
        "South America": "#1a9850",
        "Oceania": "#e7298a",
    }
    boundary_segments = _get_country_boundary_segments()

    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=230)
    for segment in boundary_segments:
        ax.plot(segment[:, 0], segment[:, 1], color="#b8b8b8", linewidth=0.45, alpha=0.9, zorder=0)

    for continent in order:
        sub = df[df["continent"] == continent]
        if sub.empty:
            continue
        ax.scatter(
            sub["lon"],
            sub["lat"],
            s=26,
            alpha=0.9,
            label=f"{continent} (n = {len(sub)})",
            edgecolors="white",
            linewidths=0.35,
            color=colors[continent],
            zorder=2,
        )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Figure 1. Global sampling footprint of AMF study sites")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.set_facecolor("#f7f7f7")
    ax.legend(loc="upper right", fontsize=8, ncol=2, title=f"Samples (n = {len(df)})")
    out = MAIN_DIR / "Figure1_global_sampling_footprint.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_figure2_ordination(meta: pd.DataFrame, otu_path: Path) -> Path:
    otu = pd.read_csv(otu_path, sep="\t")
    sample_col = otu.columns[0]
    ids = _clean_ids(otu[sample_col])
    counts = otu.drop(columns=[sample_col]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    counts.index = ids

    work = meta[["canonical", "pH_KCl", "AMF_AMF", "lat", "lon"]].copy()
    work["canonical_norm"] = _clean_ids(work["canonical"])
    work["continent"] = [
        _assign_continent(float(lat), float(lon)) for lat, lon in zip(work["lat"], work["lon"])
    ]
    work = work.dropna(subset=["canonical_norm"]).set_index("canonical_norm")

    common = counts.index.intersection(work.index)
    counts = counts.loc[common]
    work = work.loc[common]

    rel = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    coords, var = _pcoa_from_bray_curtis(rel.to_numpy(dtype=float))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=230)

    ph = work["pH_KCl"].to_numpy(dtype=float)
    ph_valid = np.isfinite(ph)
    if ph_valid.sum() >= 3:
        bc_dist = pdist(rel.loc[ph_valid].to_numpy(dtype=float), metric="braycurtis")
        ph_dist = pdist(ph[ph_valid, None], metric="euclidean")
        rho, _ = spearmanr(bc_dist, ph_dist, nan_policy="omit")
    else:
        rho = np.nan

    sc = axes[0].scatter(
        coords[:, 0],
        coords[:, 1],
        c=ph,
        cmap="viridis",
        norm=Normalize(vmin=np.nanmin(ph), vmax=np.nanmax(ph)),
        s=24,
        alpha=0.8,
        edgecolors="none",
    )
    axes[0].set_title("A) Bray-Curtis PCoA colored by soil pH")
    axes[0].set_xlabel(f"Axis 1 ({var[0] * 100:.1f}% var)")
    axes[0].set_ylabel(f"Axis 2 ({var[1] * 100:.1f}% var)")
    cbar = fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.02)
    cbar.set_label("pH_KCl")
    axes[0].text(
        0.03,
        0.97,
        f"Spearman rho (Bray-Curtis vs |pH difference|) = {rho:.2f}",
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )

    order = [
        "Africa",
        "Asia",
        "Europe",
        "North America",
        "South America",
        "Oceania",
        "Unknown",
    ]
    groups = [work.loc[work["continent"] == c, "AMF_AMF"].dropna() for c in order if (work["continent"] == c).any()]
    labels = [c for c in order if (work["continent"] == c).any()]
    axes[1].boxplot(groups, labels=labels, patch_artist=True)
    for i, vals in enumerate(groups, start=1):
        xj = np.random.default_rng(42 + i).normal(i, 0.06, size=len(vals))
        axes[1].scatter(xj, vals, s=10, alpha=0.5, color="#4f7f75", edgecolors="none")
    axes[1].set_title("B) AMF richness by continent")
    axes[1].set_ylabel("AMF Hill number (q = 1)")
    axes[1].tick_params(axis="x", rotation=25)

    fig.suptitle("Figure 2. AMF community structure and richness context", y=0.99)
    fig.tight_layout()
    out = MAIN_DIR / "Figure2_ordination_and_richness.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_figure3_shap_heatmap() -> Path:
    src = ROOT / "Output_AMF_analysis_ML" / "Figures" / "r2_heatmap_selected_responses_purple_grey_white.png"
    dst = MAIN_DIR / "Figure3_model_performance_heatmap_purple_white_grey.png"
    dst.write_bytes(src.read_bytes())
    return dst


def generate_figure4_shap_by_response() -> Path:
    shap_dir = ROOT / "Output_AMF_analysis_ML" / "Figures" / "SHAP_OnDemand"
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    summary = summary[summary["test_r2_mean"] > 0.1].copy()
    summary = summary[~summary["target_col"].isin(FIGURE_EXCLUDED_RESPONSES)].copy()

    records: list[pd.DataFrame] = []
    for row in summary.itertuples(index=False):
        p = shap_dir / f"shap_importance_{row.experiment_id}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if d.empty:
            continue
        total = float(d["mean_abs_shap"].sum())
        d["norm_shap"] = 0.0 if total <= 0 else d["mean_abs_shap"] / total
        d["target_col"] = row.target_col
        records.append(d[["feature", "target_col", "norm_shap"]])

    if not records:
        raise RuntimeError("No SHAP importance files available to build Figure 4")

    all_df = pd.concat(records, ignore_index=True)
    heat = all_df.pivot_table(
        index="feature",
        columns="target_col",
        values="norm_shap",
        aggfunc="mean",
        fill_value=0.0,
    )
    heat = heat.loc[heat.mean(axis=1).sort_values(ascending=False).index]

    fig_w = max(9, 0.9 * heat.shape[1] + 5)
    fig_h = max(6, 0.5 * heat.shape[0] + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    vmax = np.nanmax(heat.values) if heat.values.size else 1.0
    im = ax.imshow(heat.values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Mean normalized |SHAP|")
    ax.set_xticks(np.arange(heat.shape[1]))
    ax.set_xticklabels(heat.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(heat.shape[0]))
    ax.set_yticklabels(heat.index, fontsize=9)
    ax.set_title("Figure 4. SHAP importance averaged by response variable")
    ax.set_xlabel("Response variable")
    ax.set_ylabel("Feature")
    fig.tight_layout()

    out = MAIN_DIR / "Figure4_shap_importance_by_response_r2_gt_0p1.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_figure5_dependence_panels(meta: pd.DataFrame) -> Path:
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    target_priority = [
        "plfa_s16_1w5",
        "amf_prop_reads_strong_rhizophilic",
        "AMF_AMF",
    ]

    selected = []
    for target in target_priority:
        sub = summary[summary["target_col"] == target]
        if sub.empty:
            continue
        selected.append(sub.sort_values("test_r2_mean", ascending=False).iloc[0])

    fig, axes = plt.subplots(3, 4, figsize=(15.5, 11.2), dpi=220)

    for row_idx, row in enumerate(selected):
        exp_id = str(row["experiment_id"])
        x_df, shap_df = _compute_shap_for_experiment(meta, exp_id)
        top_features = shap_df.abs().mean(axis=0).sort_values(ascending=False).head(4).index.tolist()

        for col_idx in range(4):
            ax = axes[row_idx, col_idx]
            feature = top_features[col_idx]
            xvals = x_df[feature]
            svals = shap_df[feature]
            ax.scatter(xvals, svals, s=10, alpha=0.45, color="#2f6f62", edgecolors="none")
            ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
            ax.set_xlabel(feature, fontsize=8)
            if col_idx == 0:
                ax.set_ylabel(f"SHAP value\n{row['target_col']}")
            ax.tick_params(labelsize=7)
            if col_idx == 1:
                ax.set_title(f"{row['target_col']} | {row['predictor_set']} | R2={row['test_r2_mean']:.2f}")

    fig.suptitle("Figure 5. SHAP dependence panels for top three response models", y=0.995)
    fig.tight_layout()
    out = MAIN_DIR / "Figure5_shap_dependence_top3x4.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    MAIN_DIR.mkdir(parents=True, exist_ok=True)
    SUPP_DIR.mkdir(parents=True, exist_ok=True)

    meta = load_dataset()
    fig1 = generate_figure1_map(meta)
    fig2 = generate_figure2_ordination(meta, ROOT / "AMF_OTU_table_final.tsv")
    fig3 = generate_figure3_shap_heatmap()
    fig4 = generate_figure4_shap_by_response()
    fig5 = generate_figure5_dependence_panels(meta)

    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")
    print(f"Wrote {fig3}")
    print(f"Wrote {fig4}")
    print(f"Wrote {fig5}")


if __name__ == "__main__":
    main()
