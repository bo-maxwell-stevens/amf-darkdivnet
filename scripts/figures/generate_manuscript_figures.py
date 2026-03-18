#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import struct
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import pearsonr


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.data import apply_clr  # noqa: E402
from src.data import build_target_and_groups  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.data import select_predictors  # noqa: E402


MAIN_DIR = config.SHAREABLE_MAIN_DIR
SUPP_DIR = config.SHAREABLE_SUPPLEMENT_DIR
DESCRIPTIVE_CORR_DIR = config.SHAREABLE_DESCRIPTIVE_DIR / "correlations"
DESCRIPTIVE_MAPS_DIR = config.SHAREABLE_DESCRIPTIVE_DIR / "maps"
FIGURE_EXCLUDED_RESPONSES = {"amf_prop_reads_cultured"}
TOP_DIVERSITY_FEATURES = ["alpha", "dark", "pool", "compl"]
TOP_PREDICTOR_EXCLUSIONS = {"pool", "compl"}
RESPONSE_LABELS = {
    "AMF_AMF": "AMF diversity (Hill q=1)",
    "amf_cwm_bai_log_reads": "BAI CWM",
    "amf_log_prop_cultured": "Log cultured reads",
    "amf_prop_reads_strong_edaphophilic": "Strong edaphophilic",
    "amf_prop_reads_strong_rhizophilic": "Strong rhizophilic",
    "nlfa_16_1w5": "NLFA 16:1w5",
    "plfa_s16_1w5": "PLFA 16:1w5",
}
FEATURE_LABELS = {
    "alpha": "Alpha diversity",
    "dark": "Dark diversity",
    "pool": "Species pool",
    "compl": "Completeness",
}


def _clean_ids(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".", "", regex=False)
        .str.replace(r"[cC]$", "", regex=True)
    )


def _display_label(name: str) -> str:
    return RESPONSE_LABELS.get(name, FEATURE_LABELS.get(name, name))


def _format_p_value(pval: float) -> str:
    if np.isnan(pval):
        return "p=NA"
    if pval < 1e-3:
        return f"p={pval:.1e}"
    return f"p={pval:.3f}"


def _figure2_rows(summary: pd.DataFrame, n_models: int = 4) -> pd.DataFrame:
    ranked = summary.sort_values("test_r2_mean", ascending=False).copy()
    selected_frames: list[pd.DataFrame] = []

    amf_rows = ranked[ranked["target_col"] == "AMF_AMF"].head(1)
    if not amf_rows.empty:
        selected_frames.append(amf_rows)
        ranked = ranked[ranked["experiment_id"] != amf_rows.iloc[0]["experiment_id"]].copy()

    if n_models - sum(len(frame) for frame in selected_frames) > 0:
        selected_frames.append(ranked.head(n_models - sum(len(frame) for frame in selected_frames)))

    return pd.concat(selected_frames, ignore_index=True).head(n_models)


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
    if lat >= 66 and -25 <= lon <= 45:
        return "Europe"
    return "Unknown"


def _read_shapefile_segments(shp_path: Path) -> list[np.ndarray]:
    segments: list[np.ndarray] = []
    with shp_path.open("rb") as fh:
        header = fh.read(100)
        if len(header) < 100:
            return segments

        while True:
            record_header = fh.read(8)
            if not record_header or len(record_header) < 8:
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
    feat_names = [str(value).split("__", 1)[-1] for value in out_names]

    import shap

    explainer = shap.TreeExplainer(reg)
    shap_values = explainer.shap_values(x_trans)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    shap_values = np.asarray(shap_values)

    shap_df = pd.DataFrame(shap_values, columns=feat_names)
    x_df = pd.DataFrame(x_trans, columns=feat_names)
    return x_df, shap_df


def _draw_basemap(ax: plt.Axes, boundary_segments: list[np.ndarray]) -> None:
    for segment in boundary_segments:
        ax.plot(segment[:, 0], segment[:, 1], color="#8f948f", linewidth=0.45, alpha=0.9, zorder=0)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#fcfcfa")
    for spine in ax.spines.values():
        spine.set_visible(False)


def _map_panel(ax: plt.Axes, df: pd.DataFrame, feature: str, title: str, boundary_segments: list[np.ndarray], cmap: str = "YlGnBu") -> None:
    _draw_basemap(ax, boundary_segments)
    vals = pd.to_numeric(df[feature], errors="coerce")
    valid = vals.notna() & df["lat"].notna() & df["lon"].notna()
    sub = df.loc[valid, ["lon", "lat"]].copy()
    sub[feature] = vals.loc[valid].to_numpy(dtype=float)
    if sub.empty:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        ax.set_title(title)
        return
    sc = ax.scatter(
        sub["lon"],
        sub["lat"],
        c=sub[feature],
        cmap=cmap,
        s=28,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.3,
        zorder=2,
    )
    ax.set_title(title, fontsize=10)
    cax = inset_axes(ax, width="46%", height="6%", loc="lower left", borderpad=0.8)
    cbar = plt.colorbar(sc, cax=cax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=6, length=2)


def _best_models_overall(summary: pd.DataFrame, n_models: int = 4) -> pd.DataFrame:
    return summary.sort_values("test_r2_mean", ascending=False).head(n_models).copy().reset_index(drop=True)


def _best_models_with_pool_compl(meta: pd.DataFrame, summary: pd.DataFrame, n_models: int = 4) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    ranked = summary.sort_values("test_r2_mean", ascending=False).copy()
    for row in ranked.itertuples(index=False):
        x_df, shap_df = _compute_shap_for_experiment(meta, str(row.experiment_id))
        if not ({"pool", "compl"} <= set(x_df.columns) and {"pool", "compl"} <= set(shap_df.columns)):
            continue
        selected.append(
            {
                "experiment_id": str(row.experiment_id),
                "target_col": str(row.target_col),
                "predictor_set": str(row.predictor_set),
                "test_r2_mean": float(row.test_r2_mean),
                "x_df": x_df,
                "shap_df": shap_df,
            }
        )
        if len(selected) >= n_models:
            break
    if len(selected) < n_models:
        raise RuntimeError(f"Found only {len(selected)} models with both pool and compl available")
    return selected


def _best_non_diversity_predictors(summary: pd.DataFrame, n_features: int = 4) -> list[str]:
    scores: dict[str, float] = {}
    top_models = _best_models_overall(summary, n_models=4)
    for row in top_models.itertuples(index=False):
        shap_path = config.SHAP_DATA_DIR / f"shap_importance_{row.experiment_id}.csv"
        if not shap_path.exists():
            continue
        shap_df = pd.read_csv(shap_path)
        if shap_df.empty:
            continue
        total = float(shap_df["mean_abs_shap"].sum())
        shap_df["norm_shap"] = 0.0 if total <= 0 else shap_df["mean_abs_shap"] / total
        for item in shap_df.itertuples(index=False):
            feature = str(item.feature)
            if feature in TOP_DIVERSITY_FEATURES:
                continue
            scores[feature] = max(scores.get(feature, float("-inf")), float(item.norm_shap))
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [name for name, _ in ranked[:n_features]]


def _top_model_feature_panels(meta: pd.DataFrame, summary: pd.DataFrame, n_models: int = 4) -> list[dict[str, object]]:
    panels: list[dict[str, object]] = []
    for item in _best_models_with_pool_compl(meta=meta, summary=summary, n_models=n_models):
        x_df = item["x_df"]
        shap_df = item["shap_df"]
        mean_abs = shap_df.abs().mean(axis=0).sort_values(ascending=False)
        top_features = [feature for feature in mean_abs.index if feature not in TOP_PREDICTOR_EXCLUSIONS]
        top_features = top_features[:2]
        while len(top_features) < 2:
            top_features.append(f"placeholder_{len(top_features) + 1}")
        features = ["pool", "compl"] + top_features
        feature_meta = []
        for feature in features:
            in_model = feature in x_df.columns and feature in shap_df.columns
            mean_shap = float(shap_df[feature].abs().mean()) if in_model else float("nan")
            rank = int(mean_abs.index.get_loc(feature) + 1) if in_model and feature in mean_abs.index else None
            feature_meta.append(
                {
                    "feature": feature,
                    "rank": rank,
                    "mean_abs_shap": mean_shap,
                    "in_model": in_model,
                }
            )
        panels.append(
            {
                "experiment_id": str(item["experiment_id"]),
                "target_col": str(item["target_col"]),
                "predictor_set": str(item["predictor_set"]),
                "test_r2_mean": float(item["test_r2_mean"]),
                "x_df": x_df,
                "shap_df": shap_df,
                "features": feature_meta,
            }
        )
    return panels


def _plot_dependence(ax: plt.Axes, x_df: pd.DataFrame, shap_df: pd.DataFrame, feature_info: dict[str, object], row_label: str) -> None:
    feature = str(feature_info["feature"])
    mean_abs_shap = feature_info["mean_abs_shap"]
    in_model = bool(feature_info["in_model"])
    rank = feature_info["rank"]

    if not in_model:
        ax.text(0.5, 0.55, f"{feature}\nnot in model", ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
        return

    xvals = pd.to_numeric(x_df[feature], errors="coerce")
    svals = pd.to_numeric(shap_df[feature], errors="coerce")
    valid = xvals.notna() & svals.notna()
    xvals = xvals.loc[valid]
    svals = svals.loc[valid]

    ax.scatter(xvals, svals, s=13, alpha=0.45, color="#2f6f62", edgecolors="none")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.55)
    if len(xvals) >= 6 and xvals.nunique() >= 5:
        trend_df = pd.DataFrame({"x": xvals.to_numpy(), "y": svals.to_numpy()}).sort_values("x")
        n_bins = int(min(12, max(5, len(trend_df) // 8)))
        trend_df["bin"] = pd.qcut(trend_df["x"], q=n_bins, duplicates="drop")
        binned = (
            trend_df.groupby("bin", observed=False)
            .agg(x_mid=("x", "median"), y_mid=("y", "median"), n=("y", "size"))
            .reset_index(drop=True)
        )
        binned = binned[binned["n"] >= 3].copy()
        if len(binned) >= 4:
            ax.plot(
                binned["x_mid"],
                binned["y_mid"],
                color="#b4543a",
                linewidth=1.5,
                alpha=0.92,
                marker="o",
                markersize=2.8,
            )

    prefix = f"#{rank} " if rank is not None else ""
    ax.set_title(f"{prefix}{feature}  |SHAP|={mean_abs_shap:.3f}", fontsize=9)
    ax.set_xlabel(feature, fontsize=8)
    if row_label:
        ax.set_ylabel(f"SHAP value\n{row_label}", fontsize=8)
    else:
        ax.set_ylabel("SHAP value", fontsize=8)
    ax.tick_params(labelsize=7)


def generate_figure1_map_atlas(meta: pd.DataFrame) -> Path:
    boundary_segments = _get_country_boundary_segments()
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    bottom_features = _best_non_diversity_predictors(summary=summary, n_features=4)
    features = TOP_DIVERSITY_FEATURES + bottom_features
    titles = [
        "A) Alpha diversity",
        "B) Dark diversity",
        "C) Species pool",
        "D) Completeness",
    ] + [f"{chr(69 + idx)}) {feature}" for idx, feature in enumerate(bottom_features)]

    fig, axes = plt.subplots(2, 4, figsize=(18.5, 6.0), dpi=220)
    for ax, feature, title in zip(axes.flatten(), features, titles):
        cmap = "viridis" if feature in TOP_DIVERSITY_FEATURES else "cividis"
        _map_panel(ax=ax, df=meta, feature=feature, title=title, boundary_segments=boundary_segments, cmap=cmap)
    fig.suptitle("Figure 1. Spatial distribution of biodiversity metrics and key environmental predictors", y=0.99)
    fig.tight_layout(pad=0.8, w_pad=0.7, h_pad=0.7)

    out = MAIN_DIR / "Figure1_global_sampling_footprint.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_figure2_correlation_panels(meta: pd.DataFrame) -> Path:
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    top_models = _figure2_rows(summary, n_models=4)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.1), dpi=220)

    for idx, row in enumerate(top_models.itertuples(index=False)):
        ax = axes.flat[idx]
        x_df, shap_df = _compute_shap_for_experiment(meta, str(row.experiment_id))
        mean_abs = shap_df.abs().mean(axis=0).sort_values(ascending=False)
        feature = next((item for item in mean_abs.index if item not in TOP_PREDICTOR_EXCLUSIONS), mean_abs.index[0])

        target_col = str(row.target_col)
        work = meta[[target_col, feature, "lat", "lon"]].copy()
        work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
        work[feature] = pd.to_numeric(work[feature], errors="coerce")
        work = work.dropna(subset=[target_col, feature])

        ax.scatter(work[feature], work[target_col], s=20, alpha=0.58, color="#2f6f62", edgecolors="none")
        if len(work) >= 3 and work[feature].nunique() > 1 and work[target_col].nunique() > 1:
            rho, pval = pearsonr(work[feature], work[target_col])
            coeffs = np.polyfit(work[feature], work[target_col], deg=1)
        else:
            rho, pval = float("nan"), float("nan")
            coeffs = np.array([0.0, float(work[target_col].mean()) if len(work) else 0.0])
        xx = np.linspace(work[feature].min(), work[feature].max(), 100)
        ax.plot(xx, np.poly1d(coeffs)(xx), color="#c76b50", linewidth=1.4)
        ax.set_title(
            f"{chr(65 + idx)}) {_display_label(target_col)} vs {_display_label(feature)}",
            fontsize=10,
        )
        ax.set_xlabel(_display_label(feature))
        ax.set_ylabel(_display_label(target_col))
        ax.text(
            0.03,
            0.97,
            f"Pearson r={rho:.2f}, R²={rho * rho:.2f}\n{_format_p_value(pval)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
        ax.grid(alpha=0.16, linewidth=0.55)

    fig.suptitle("Figure 2. Selected predictor-response relationships from the top-performing models", y=0.99)
    fig.tight_layout()
    out = MAIN_DIR / "Figure2_predictor_response_relationships.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_figure3_shap_heatmap() -> Path:
    out = MAIN_DIR / "Figure3_model_performance_heatmap_purple_white_grey.png"
    if not out.exists():
        raise FileNotFoundError(
            f"Missing Figure 3 heatmap: {out}. Run AMF_analysis_ML/scripts/aggregate_results.py first."
        )
    return out


def generate_supplementary_shap_by_response() -> Path:
    shap_dir = config.SHAP_DATA_DIR
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    summary = summary[summary["test_r2_mean"] > 0.1].copy()
    summary = summary[~summary["target_col"].isin(FIGURE_EXCLUDED_RESPONSES)].copy()

    records: list[pd.DataFrame] = []
    for row in summary.itertuples(index=False):
        path = shap_dir / f"shap_importance_{row.experiment_id}.csv"
        if not path.exists():
            continue
        data = pd.read_csv(path)
        if data.empty:
            continue
        total = float(data["mean_abs_shap"].sum())
        data["norm_shap"] = 0.0 if total <= 0 else data["mean_abs_shap"] / total
        data["target_col"] = row.target_col
        records.append(data[["feature", "target_col", "norm_shap"]])

    if not records:
        raise RuntimeError("No SHAP importance files available to build supplementary response heatmap")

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
    vmax = float(np.nanquantile(heat.values, 0.95)) if heat.values.size else 1.0
    vmax = max(vmax, float(np.nanmax(heat.values)) * 0.55 if heat.values.size else 1.0)
    im = ax.imshow(heat.values, aspect="auto", cmap="YlGn", vmin=0, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Mean normalized |SHAP|")
    ax.set_xticks(np.arange(heat.shape[1]))
    ax.set_xticklabels(heat.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(heat.shape[0]))
    ax.set_yticklabels(heat.index, fontsize=9)
    ax.set_title("Supplementary SHAP importance averaged by response variable")
    ax.set_xlabel("Response variable")
    ax.set_ylabel("Feature")
    fig.tight_layout()

    out = SUPP_DIR / "FigureS6_shap_importance_by_response_r2_gt_0p1.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_figure4_dependence_panels(meta: pd.DataFrame) -> Path:
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    panels = _top_model_feature_panels(meta=meta, summary=summary, n_models=3)
    fig, axes = plt.subplots(len(panels), 4, figsize=(16.5, 13.0), dpi=220)

    for row_idx, panel in enumerate(panels):
        row_label = f"{panel['target_col']}\n{panel['predictor_set']}\nR²={panel['test_r2_mean']:.2f}"
        for col_idx, feature_info in enumerate(panel["features"]):
            _plot_dependence(
                ax=axes[row_idx, col_idx],
                x_df=panel["x_df"],
                shap_df=panel["shap_df"],
                feature_info=feature_info,
                row_label=row_label if col_idx == 0 else "",
            )

    fig.suptitle(
        "Figure 4. SHAP dependence panels for the top three models: top two non-pool predictors plus pool and completeness",
        y=0.995,
    )
    fig.tight_layout()
    out = MAIN_DIR / "Figure4_shap_dependence_top3x4.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    MAIN_DIR.mkdir(parents=True, exist_ok=True)
    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    DESCRIPTIVE_CORR_DIR.mkdir(parents=True, exist_ok=True)
    DESCRIPTIVE_MAPS_DIR.mkdir(parents=True, exist_ok=True)

    meta = load_dataset()
    fig1 = generate_figure1_map_atlas(meta)
    fig2 = generate_figure2_correlation_panels(meta)
    fig3 = generate_figure3_shap_heatmap()
    supp_fig4 = generate_supplementary_shap_by_response()
    fig4 = generate_figure4_dependence_panels(meta)

    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")
    print(f"Wrote {fig3}")
    print(f"Wrote {supp_fig4}")
    print(f"Wrote {fig4}")


if __name__ == "__main__":
    main()
