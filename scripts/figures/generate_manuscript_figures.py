#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys

import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import pearsonr
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "AMF_analysis_ML"
sys.path.insert(0, str(ML_DIR))

from src import config  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.labels import display_feature  # noqa: E402
from src.labels import display_predictor_set  # noqa: E402
from src.labels import display_response  # noqa: E402
from src.plotting import plot_r2_heatmap  # noqa: E402
from src.data import prepare_experiment_data  # noqa: E402


MAIN_DIR = config.FINAL_MAIN_DIR
SUPP_DIR = config.FINAL_SUPPLEMENT_DIR
DESCRIPTIVE_CORR_DIR = config.SHAREABLE_DESCRIPTIVE_DIR / "correlations"
DESCRIPTIVE_MAPS_DIR = config.SHAREABLE_DESCRIPTIVE_DIR / "maps"
FIGURE_RESPONSES = config.SHAREABLE_FIGURE_RESPONSES
PLANT_DIVERSITY_FEATURES = ["alpha", "dark", "pool", "compl"]
TOP_PREDICTOR_EXCLUSIONS = {"pool", "compl"}
FIGURE4_TOTAL_COLUMNS = 4
FIGURE2_MAIN_PREDICTOR_SETS = [
    "env_only",
    "baseline_only",
    "alpha",
    "dark",
    "alpha__dark",
    "pool",
    "completeness",
    "pool__completeness",
]
FIGURE3_SUPPLEMENT_PREDICTOR_SETS = ["dark", "alpha__dark"]
FIGURE2_RESPONSE_ORDER = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
FIGURE3_SUPPLEMENT_RESPONSE_ORDER = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
FIGURE3_RESPONSE_ORDER = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
FONT_SCALE = 1.3


def _save_figure(fig: plt.Figure, out_path: Path, dpi: int = 300) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")


def _set_ml_output_root(output_root: Path) -> None:
    output_root = output_root.resolve()
    if not output_root.is_dir():
        raise FileNotFoundError(f"ML output root does not exist: {output_root}")
    config.OUTPUT_ROOT = output_root
    config.FIGURES_DIR = output_root / "Figures"
    config.TABLES_DIR = output_root / "Tables"
    config.MODELS_ROOT = output_root / "Models"
    config.SHAP_DATA_DIR = config.TABLES_DIR / "SHAP_OnDemand"


def _scaled_font(size: float, scale: float = FONT_SCALE) -> float:
    return float(size) * scale


def _clean_ids(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".", "", regex=False)
        .str.replace(r"[cC]$", "", regex=True)
    )


def _display_label(name: str) -> str:
    return display_feature(name)


def _filter_summary_to_publication_scope(summary: pd.DataFrame) -> pd.DataFrame:
    return summary[summary["target_col"].isin(FIGURE_RESPONSES)].copy()


def _load_c100_summary() -> pd.DataFrame:
    path = ROOT / "results" / "common_split_reports" / "summary_B_10_and_C_100.csv"
    if not path.exists():
        raise FileNotFoundError(f"C_100 summary not found: {path}")
    summary = pd.read_csv(path)
    summary = summary.loc[summary["analysis_set"] == "C_100"].copy()
    summary = summary.rename(
        columns={
            "response": "target_col",
            "r2_mean": "test_r2_mean",
            "r2_sd": "test_r2_sd",
        }
    )
    summary["experiment_id"] = summary["target_col"] + "__" + summary["predictor_set"]
    summary = _filter_summary_to_publication_scope(summary)
    expected_rows = len(FIGURE_RESPONSES) * len(FIGURE2_MAIN_PREDICTOR_SETS)
    if len(summary) != expected_rows:
        raise ValueError(f"Expected {expected_rows} C_100 Figure 2 rows, found {len(summary)}")
    if summary.duplicated(["target_col", "predictor_set"]).any():
        raise ValueError("C_100 Figure 2 summary contains duplicate response/predictor-set rows")
    return summary


def _format_p_value(pval: float) -> str:
    if np.isnan(pval):
        return "p=NA"
    if pval < 1e-3:
        return "p < 0.001"
    return f"p={pval:.3f}"


def _format_colorbar_value(val: float) -> str:
    return f"{val:.1f}"


def _rank_association(x: pd.Series, y: pd.Series) -> tuple[int, float, float]:
    work = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(work) >= 3 and work["x"].nunique() > 1 and work["y"].nunique() > 1:
        rho, pval = spearmanr(work["x"], work["y"])
        return int(len(work)), float(rho), float(pval)
    return int(len(work)), float("nan"), float("nan")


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

    prepared = prepare_experiment_data(
        df_raw=df_raw,
        target_col=target_col,
        predictor_set=predictor_set,
    )
    x_all = prepared.x
    x_pruned = x_all.drop(columns=bundle["corr_dropped"], errors="ignore")
    x_sel = x_pruned[bundle["selected_features"]].copy()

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


def _bundle_matches_metadata(experiment_id: str, df_raw: pd.DataFrame) -> bool:
    bundle_path = config.MODELS_ROOT / experiment_id / "model_bundle.joblib"
    if not bundle_path.exists():
        return False
    bundle = joblib.load(bundle_path)
    prepared = prepare_experiment_data(
        df_raw=df_raw,
        target_col=str(bundle["target_col"]),
        predictor_set=str(bundle["predictor_set"]),
    )
    x_pruned = prepared.x.drop(columns=bundle["corr_dropped"], errors="ignore")
    selected = {str(feature) for feature in bundle.get("selected_features", [])}
    return selected.issubset(set(x_pruned.columns))


def _draw_basemap(ax: plt.Axes, boundary_segments: list[np.ndarray]) -> None:
    for segment in boundary_segments:
        ax.plot(segment[:, 0], segment[:, 1], color="#8f948f", linewidth=0.45, alpha=0.9, zorder=0)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#fcfcfa")
    for spine in ax.spines.values():
        spine.set_visible(False)


def _map_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    feature: str,
    title: str,
    boundary_segments: list[np.ndarray],
    cmap_colors: list[str],
    font_scale: float = 1.0,
) -> None:
    _draw_basemap(ax, boundary_segments)
    vals = pd.to_numeric(df[feature], errors="coerce")
    valid = vals.notna() & df["lat"].notna() & df["lon"].notna()
    sub = df.loc[valid, ["lon", "lat"]].copy()
    sub[feature] = vals.loc[valid].to_numpy(dtype=float)
    if sub.empty:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        ax.set_title(title)
        return
    quartile_rank = sub[feature].rank(method="first")
    quartile_bin = pd.qcut(quartile_rank, q=4, labels=False)
    sub["quartile"] = quartile_bin.astype(float) + 1.0
    qvals = sub[feature].quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_numpy(dtype=float)
    qlabels = [_format_colorbar_value(value) for value in qvals]

    cmap = ListedColormap(cmap_colors)
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
    sc = ax.scatter(
        sub["lon"],
        sub["lat"],
        c=sub["quartile"],
        cmap=cmap,
        norm=norm,
        s=34,
        alpha=0.94,
        edgecolors="#1f1f1f",
        linewidths=0.35,
        zorder=2,
    )
    ax.set_title(title, fontsize=_scaled_font(11, font_scale), weight="semibold")
    cax = inset_axes(ax, width="46%", height="6%", loc="lower left", borderpad=0.8)
    cbar = plt.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0.5, 1.5, 2.5, 3.5, 4.5])
    cbar.ax.set_xticklabels(qlabels)
    cbar.ax.tick_params(labelsize=_scaled_font(8, font_scale), length=2)


def _best_models_overall(summary: pd.DataFrame, n_models: int = 4) -> pd.DataFrame:
    return summary.sort_values("test_r2_mean", ascending=False).head(n_models).copy().reset_index(drop=True)


def _best_models_by_response(meta: pd.DataFrame, summary: pd.DataFrame) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    for response in FIGURE_RESPONSES:
        response_summary = summary[summary["target_col"] == response].copy()
        if response_summary.empty:
            continue
        best_row = response_summary.sort_values("test_r2_mean", ascending=False).iloc[0]
        x_df, shap_df = _compute_shap_for_experiment(meta, str(best_row["experiment_id"]))
        selected.append(
            {
                "experiment_id": str(best_row["experiment_id"]),
                "target_col": str(best_row["target_col"]),
                "predictor_set": str(best_row["predictor_set"]),
                "test_r2_mean": float(best_row["test_r2_mean"]),
                "x_df": x_df,
                "shap_df": shap_df,
            }
        )
    if len(selected) != len(FIGURE_RESPONSES):
        raise RuntimeError(
            f"Found only {len(selected)} best-by-response models for Figure 3; expected {len(FIGURE_RESPONSES)}"
        )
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
            if feature in PLANT_DIVERSITY_FEATURES or not config.is_shareable_figure_column(feature):
                continue
            scores[feature] = max(scores.get(feature, float("-inf")), float(item.norm_shap))
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [name for name, _ in ranked[:n_features]]


def _top_model_feature_panels(meta: pd.DataFrame, summary: pd.DataFrame, n_models: int = 4) -> list[dict[str, object]]:
    panels: list[dict[str, object]] = []
    selected_models = _best_models_by_response(meta=meta, summary=summary)
    if n_models < len(selected_models):
        selected_models = selected_models[:n_models]
    for item in selected_models:
        x_df = item["x_df"]
        shap_df = item["shap_df"]
        mean_abs = shap_df.abs().mean(axis=0).sort_values(ascending=False)
        diversity_features = [
            feature
            for feature in config.DIVERSITY_FEATURE_SETS[str(item["predictor_set"])]
            if feature in x_df.columns and feature in shap_df.columns
        ]
        n_non_diversity_features = max(0, FIGURE4_TOTAL_COLUMNS - len(diversity_features))
        top_non_diversity_features = [
            feature
            for feature in mean_abs.index
            if feature not in PLANT_DIVERSITY_FEATURES
            and feature not in diversity_features
            and config.is_shareable_figure_column(feature)
        ]
        top_non_diversity_features = top_non_diversity_features[:n_non_diversity_features]
        features = diversity_features + top_non_diversity_features
        while len(features) < FIGURE4_TOTAL_COLUMNS:
            features.append(f"placeholder_{len(features) + 1}")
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


def _plot_dependence(
    ax: plt.Axes,
    x_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    feature_info: dict[str, object],
    row_label: str,
    font_scale: float = 1.0,
) -> None:
    feature = str(feature_info["feature"])
    mean_abs_shap = feature_info["mean_abs_shap"]
    in_model = bool(feature_info["in_model"])
    rank = feature_info["rank"]

    if not in_model:
        ax.text(
            0.5,
            0.55,
            f"{_display_label(feature)}\nnot in model",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=_scaled_font(10, font_scale),
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
        return

    xvals = pd.to_numeric(x_df[feature], errors="coerce")
    svals = pd.to_numeric(shap_df[feature], errors="coerce")
    valid = xvals.notna() & svals.notna()
    xvals = xvals.loc[valid]
    svals = svals.loc[valid]

    ax.scatter(xvals, svals, s=16, alpha=0.5, color="#2f6f62", edgecolors="none")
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
    ax.set_title(f"{prefix}{_display_label(feature)}  |SHAP|={mean_abs_shap:.3f}", fontsize=_scaled_font(11, font_scale))
    ax.set_ylabel("SHAP contribution", fontsize=_scaled_font(10, font_scale))
    ax.tick_params(labelsize=_scaled_font(8, font_scale))


def generate_figure1_map_atlas(meta: pd.DataFrame) -> Path:
    boundary_segments = _get_country_boundary_segments()
    plant_features = ["alpha", "pool", "compl"]
    response_features = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
    response_pairs = [
        ("nlfa_16_1w5", "plfa_s16_1w5"),
        ("AMF_AMF", "nlfa_16_1w5"),
        ("AMF_AMF", "plfa_s16_1w5"),
    ]
    plant_display_labels = {
        "alpha": "Local plant richness",
        "pool": "Plant species pool size",
        "compl": "Plant community completeness",
    }
    plant_cmap = ["#f7fcf0", "#ccebc5", "#7bccc4", "#2b8cbe"]
    response_cmap = ["#fef0d9", "#fdcc8a", "#fc8d59", "#d7301f"]

    fig, axes = plt.subplots(3, 3, figsize=(14.2, 10.2), dpi=220, gridspec_kw={"height_ratios": [0.78, 0.78, 0.92]})

    for idx, feature in enumerate(plant_features):
        _map_panel(
            ax=axes[0, idx],
            df=meta,
            feature=feature,
            title=f"{chr(65 + idx)}) {plant_display_labels[feature]}",
            boundary_segments=boundary_segments,
            cmap_colors=plant_cmap,
            font_scale=FONT_SCALE,
        )

    for idx, feature in enumerate(response_features):
        _map_panel(
            ax=axes[1, idx],
            df=meta,
            feature=feature,
            title=f"{chr(68 + idx)}) {_display_label(feature)}",
            boundary_segments=boundary_segments,
            cmap_colors=response_cmap,
            font_scale=FONT_SCALE,
        )

    for idx, (x_feature, y_feature) in enumerate(response_pairs):
        ax = axes[2, idx]
        work = meta[[x_feature, y_feature]].copy()
        work[x_feature] = pd.to_numeric(work[x_feature], errors="coerce")
        work[y_feature] = pd.to_numeric(work[y_feature], errors="coerce")
        work = work.dropna(subset=[x_feature, y_feature])
        ax.scatter(work[x_feature], work[y_feature], s=18, alpha=0.58, color="#2f6f62", edgecolors="none")
        n_obs, rho, pval = _rank_association(work[x_feature], work[y_feature])
        ax.set_title(f"{chr(71 + idx)}) {_display_label(y_feature)} vs {_display_label(x_feature)}", fontsize=_scaled_font(10))
        ax.set_xlabel(_display_label(x_feature), fontsize=_scaled_font(9))
        ax.set_ylabel(_display_label(y_feature), fontsize=_scaled_font(9))
        ax.text(
            0.03,
            0.97,
            f"n={n_obs}\nSpearman ρ={rho:.2f}\n{_format_p_value(pval)}" if not np.isnan(rho) else f"n={n_obs}\nSpearman ρ=NA\np=NA",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=_scaled_font(8),
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
        ax.grid(alpha=0.16, linewidth=0.55)

    fig.subplots_adjust(left=0.04, right=0.985, top=0.975, bottom=0.04, wspace=0.22, hspace=0.045)

    out = MAIN_DIR / "Figure1_sampling_and_predictors.png"
    _save_figure(fig, out)
    plt.close(fig)
    return out


def generate_figure2_shap_heatmap() -> Path:
    out = MAIN_DIR / "Figure2_model_heatmap.png"
    summary = _load_c100_summary()
    plot_r2_heatmap(
        summary_df=summary,
        out_path=out,
        responses=FIGURE2_RESPONSE_ORDER,
        predictor_sets=FIGURE2_MAIN_PREDICTOR_SETS,
        value_col="test_r2_mean",
        positive_legend_max=0.3,
        font_scale=FONT_SCALE,
        bottom_span_label="Plant-diversity models (all include Environment + ITS)",
        bottom_span_columns=["alpha", "dark", "alpha__dark", "pool", "completeness", "pool__completeness"],
        show_colorbar=False,
        xlabel_text="",
        bottom_span_y=-0.43,
        variability_col="test_r2_sd",
        highlight_best_by_response=True,
    )
    return out


def generate_supplementary_dark_heatmap() -> Path:
    out = SUPP_DIR / "FigureS3_dark_model_heatmap.png"
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    summary = _filter_summary_to_publication_scope(summary)
    if summary.empty:
        raise RuntimeError("No model comparison rows available for the supplementary dark-diversity heatmap")
    plot_r2_heatmap(
        summary_df=summary,
        out_path=out,
        responses=FIGURE3_SUPPLEMENT_RESPONSE_ORDER,
        predictor_sets=FIGURE3_SUPPLEMENT_PREDICTOR_SETS,
        value_col="test_r2_mean",
        response_label_overrides={
            "nlfa_16_1w5": "Biomass (NLFA)",
            "plfa_s16_1w5": "Biomass (PLFA)",
        },
        font_scale=1.0,
    )
    return out


def generate_supplementary_shap_by_response() -> Path:
    shap_dir = config.SHAP_DATA_DIR
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    summary = _filter_summary_to_publication_scope(summary)
    summary = summary[summary["test_r2_mean"] > 0.1].copy()
    df_raw = load_dataset()
    summary = summary[summary["experiment_id"].map(lambda exp_id: _bundle_matches_metadata(str(exp_id), df_raw))].copy()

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
        data["target_col"] = display_response(str(row.target_col))
        records.append(data[["feature", "target_col", "norm_shap"]])

    if not records:
        raise RuntimeError("No SHAP importance files available to build supplementary response heatmap")

    all_df = pd.concat(records, ignore_index=True)
    all_df = all_df[all_df["feature"].map(config.is_shareable_figure_column)].copy()
    heat = all_df.pivot_table(
        index="feature",
        columns="target_col",
        values="norm_shap",
        aggfunc="mean",
        fill_value=0.0,
    )
    heat = heat.loc[heat.mean(axis=1).sort_values(ascending=False).index]
    heat.index = [_display_label(feature) for feature in heat.index]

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
    ax.set_title("Supplementary SHAP importance by response")
    ax.set_xlabel("Response variable")
    ax.set_ylabel("Feature")
    fig.tight_layout()

    out = SUPP_DIR / "FigureS4_shap_importance_by_response.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def generate_supplementary_top6_average_shap() -> Path:
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    summary = _filter_summary_to_publication_scope(summary)
    best_idx = summary.groupby("target_col")["test_r2_mean"].idxmax()
    best_models = summary.loc[best_idx].copy()
    best_models = best_models.sort_values("test_r2_mean", ascending=False).head(3)

    records: list[pd.DataFrame] = []
    for row in best_models.itertuples(index=False):
        path = config.SHAP_DATA_DIR / f"shap_importance_{row.experiment_id}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing SHAP importance table for Figure S8: {path}")
        data = pd.read_csv(path)
        if data.empty:
            continue
        data = data[data["feature"].map(config.is_shareable_figure_column)].copy()
        if data.empty:
            continue
        data["target_col"] = str(row.target_col)
        records.append(data[["feature", "target_col", "mean_abs_shap"]])

    if not records:
        raise RuntimeError("No SHAP importance files available to build Figure S8")

    all_df = pd.concat(records, ignore_index=True)
    averaged = all_df.pivot_table(
        index="feature",
        columns="target_col",
        values="mean_abs_shap",
        aggfunc="mean",
        fill_value=0.0,
    )
    averaged["average"] = averaged.mean(axis=1)
    top6 = averaged.sort_values("average", ascending=False).head(6).copy()
    top6 = top6.iloc[::-1]

    fig, ax = plt.subplots(figsize=(8.8, 5.9), dpi=220)
    ax.barh([_display_label(feature) for feature in top6.index], top6["average"], color="#2ca25f")
    ax.set_xlabel("Average mean |SHAP| across three best models")
    ax.set_ylabel("Predictor")
    ax.set_title("Top 6 predictors by average SHAP importance")
    ax.grid(axis="x", alpha=0.18, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    out = SUPP_DIR / "FigureS8_top6_average_shap.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def generate_supplementary_model_summary_table() -> Path:
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    summary = _filter_summary_to_publication_scope(summary)

    target_order = ["AMF_AMF", "nlfa_16_1w5", "plfa_s16_1w5"]
    predictor_order = [
        "env_only",
        "baseline_only",
        "alpha",
        "dark",
        "alpha__dark",
        "pool",
        "completeness",
        "pool__completeness",
    ]

    rows: list[dict[str, object]] = []
    for target_col in target_order:
        target_rows = summary[summary["target_col"] == target_col].copy()
        if target_rows.empty:
            continue
        for predictor_set in predictor_order:
            row = target_rows[target_rows["predictor_set"] == predictor_set]
            if row.empty:
                continue
            row = row.iloc[0]
            rows.append(
                {
                    "Model": display_response(target_col),
                    "Predictor set": display_predictor_set(predictor_set),
                    "Figure 2 R²": round(float(row.test_r2_mean), 2),
                    "10-split SD": round(float(row.test_r2_sd), 2),
                }
            )

    table_df = pd.DataFrame(rows)
    if table_df.empty:
        raise RuntimeError("No model summary rows available for the supplemental table")

    csv_out = SUPP_DIR / "TableS1_model_summary.csv"
    table_df.to_csv(csv_out, index=False)

    fig_h = max(6.0, 0.42 * len(table_df) + 1.6)
    fig, ax = plt.subplots(figsize=(11.6, fig_h), dpi=220)
    ax.axis("off")
    cell_text = [
        [
            row["Model"],
            row["Predictor set"],
            f'{row["Figure 2 R²"]:.2f}',
            f'{row["10-split SD"]:.2f}',
        ]
        for row in rows
    ]
    table = ax.table(
        cellText=cell_text,
        colLabels=["Model", "Predictor set", "Figure 2 R²", "10-split SD"],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.7)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#4a4a4a")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#d9ead3")
            cell.set_text_props(weight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#f7fbf7")

    fig.tight_layout()
    out = SUPP_DIR / "FigureS9_model_summary_table.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return out


def generate_figure3_dependence_panels(meta: pd.DataFrame) -> Path:
    summary = pd.read_csv(config.TABLES_DIR / "model_comparison_summary.csv")
    summary = _filter_summary_to_publication_scope(summary)
    panels = _top_model_feature_panels(meta=meta, summary=summary, n_models=3)
    response_order = {response: idx for idx, response in enumerate(FIGURE3_RESPONSE_ORDER)}
    panels = sorted(panels, key=lambda panel: response_order.get(str(panel["target_col"]), len(response_order)))
    n_cols = len(panels[0]["features"])
    fig, axes = plt.subplots(len(panels), n_cols, figsize=(4.1 * n_cols, 13.0), dpi=220)
    axes = np.atleast_2d(axes)

    for row_idx, panel in enumerate(panels):
        row_label = display_response(str(panel["target_col"]))
        for col_idx, feature_info in enumerate(panel["features"]):
            _plot_dependence(
                ax=axes[row_idx, col_idx],
                x_df=panel["x_df"],
                shap_df=panel["shap_df"],
                feature_info=feature_info,
                row_label=row_label if col_idx == 0 else "",
                font_scale=FONT_SCALE,
            )
        axes[row_idx, 0].text(
            0.03,
            0.97,
            f"{row_label}\n{display_predictor_set(str(panel['predictor_set']))}\nMean test R²={panel['test_r2_mean']:.2f}",
            transform=axes[row_idx, 0].transAxes,
            ha="left",
            va="top",
            fontsize=_scaled_font(9),
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    for row_idx in range(2):
        for col_idx in range(n_cols):
            axes[row_idx, col_idx].tick_params(labelbottom=True)
    for row_idx in range(len(panels)):
        for col_idx in range(1, n_cols):
            axes[row_idx, col_idx].set_ylabel("")
            axes[row_idx, col_idx].tick_params(labelleft=False)

    fig.tight_layout(rect=(0.03, 0.03, 1.0, 0.985))
    out = MAIN_DIR / "Figure3_shap_dependence_panels.png"
    _save_figure(fig, out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate collaborator-facing manuscript figures.")
    parser.add_argument(
        "--ml-output-root",
        type=Path,
        help="Alternative ML output directory containing Figures, Tables, and Models.",
    )
    parser.add_argument(
        "--figures",
        type=int,
        nargs="+",
        choices=range(1, 10),
        help="Generate only the specified main figure numbers.",
    )
    args = parser.parse_args()
    if args.ml_output_root is not None:
        _set_ml_output_root(args.ml_output_root)

    MAIN_DIR.mkdir(parents=True, exist_ok=True)
    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    DESCRIPTIVE_CORR_DIR.mkdir(parents=True, exist_ok=True)
    DESCRIPTIVE_MAPS_DIR.mkdir(parents=True, exist_ok=True)

    meta = load_dataset()
    selected_figures = set(args.figures) if args.figures else set(range(1, 10))
    if 1 in selected_figures:
        print(f"Wrote {generate_figure1_map_atlas(meta)}")
    if 2 in selected_figures:
        print(f"Wrote {generate_figure2_shap_heatmap()}")
    if 3 in selected_figures:
        print(f"Wrote {generate_figure3_dependence_panels(meta)}")
    if 4 in selected_figures:
        print(f"Wrote {generate_supplementary_dark_heatmap()}")
    if 5 in selected_figures:
        print(f"Wrote {generate_supplementary_shap_by_response()}")
    if 8 in selected_figures:
        print(f"Wrote {generate_supplementary_top6_average_shap()}")
    if 9 in selected_figures:
        print(f"Wrote {generate_supplementary_model_summary_table()}")


if __name__ == "__main__":
    main()
