from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import spearmanr

from src import config
from src.data import apply_clr
from src.data import prepare_experiment_data
from src.labels import display_feature
from src.labels import display_predictor_set
from src.labels import display_response


def _beeswarm_offsets(x: np.ndarray, nbins: int = 60, max_swarm: float = 0.33) -> np.ndarray:
    bins = np.linspace(np.nanmin(x), np.nanmax(x), nbins + 1)
    bin_ids = np.clip(np.digitize(x, bins) - 1, 0, nbins - 1)
    offsets = np.zeros_like(x, dtype=float)
    for idx in range(nbins):
        in_bin = np.where(bin_ids == idx)[0]
        if len(in_bin) <= 1:
            continue
        ranks = np.arange(len(in_bin)) - (len(in_bin) - 1) / 2.0
        scale = np.max(np.abs(ranks)) + 1e-12
        offsets[in_bin] = (ranks / scale) * max_swarm
    return offsets


def _spearman_shap_corr(shap_values: np.ndarray, feat_names: list[str], use_features: list[str]) -> np.ndarray:
    idx = [feat_names.index(feature) for feature in use_features]
    shap_use = shap_values[:, idx]
    k = shap_use.shape[1]
    corr = np.full((k, k), np.nan, dtype=float)
    for i in range(k):
        corr[i, i] = 1.0
        for j in range(i + 1, k):
            rho, _ = spearmanr(shap_use[:, i], shap_use[:, j], nan_policy="omit")
            corr[i, j] = rho
            corr[j, i] = rho
    return corr


def generate_spatial_decomposition(
    df_raw: pd.DataFrame,
    experiment_id: str,
    out_path: Path,
    n_samples_background: int | None = None,
) -> pd.DataFrame:
    model_bundle_path = config.MODELS_ROOT / experiment_id / "model_bundle.joblib"
    if not model_bundle_path.exists():
        raise FileNotFoundError(f"Missing model bundle for SHAP decomposition: {model_bundle_path}")

    bundle = joblib.load(model_bundle_path)
    model = bundle["model"]
    target_col = str(bundle["target_col"])
    predictor_set = str(bundle["predictor_set"])

    prepared = prepare_experiment_data(
        df_raw=df_raw,
        target_col=target_col,
        predictor_set=predictor_set,
    )
    df = prepared.df
    x_all = prepared.x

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

    try:
        out_names = pre.get_feature_names_out()
        feat_names = [str(value).split("__", 1)[-1] for value in out_names]
    except Exception:
        feat_names = list(x_sel.columns)

    if n_samples_background is not None and n_samples_background > 0 and len(x_trans) > n_samples_background:
        rng = np.random.default_rng(config.RANDOM_SEED)
        bg_idx = rng.choice(len(x_trans), size=int(n_samples_background), replace=False)
        explainer = shap.TreeExplainer(reg, data=x_trans[bg_idx])
    else:
        explainer = shap.TreeExplainer(reg)
    shap_values = explainer.shap_values(x_trans)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    shap_values = np.asarray(shap_values)

    if "lat" not in df.columns or "lon" not in df.columns:
        raise ValueError("Columns lat and lon are required for spatial decomposition figure")

    df_geo = df[["lat", "lon"]].copy()
    valid_geo = (~df_geo["lat"].isna()) & (~df_geo["lon"].isna())
    df_geo = df_geo.loc[valid_geo].copy()
    x_trans = x_trans[valid_geo.to_numpy(), :]
    shap_values = shap_values[valid_geo.to_numpy(), :]
    yhat = model.predict(x_sel.loc[valid_geo].copy())

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    shap_imp = (
        pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_imp = shap_imp[shap_imp["feature"].map(config.is_shareable_figure_column)].reset_index(drop=True)
    if shap_imp.empty:
        raise RuntimeError(f"No eligible SHAP features remain for shareable figure output: {experiment_id}")
    top_k = min(8, len(shap_imp))
    top_features = shap_imp["feature"].head(top_k).tolist()
    corr_mat = _spearman_shap_corr(shap_values, feat_names, top_features)

    x_min, x_max = np.nanmin(df_geo["lon"]), np.nanmax(df_geo["lon"])
    y_min, y_max = np.nanmin(df_geo["lat"]), np.nanmax(df_geo["lat"])
    pad_x = 0.05 * (x_max - x_min + 1e-12)
    pad_y = 0.05 * (y_max - y_min + 1e-12)
    xlim = (x_min - pad_x, x_max + pad_x)
    ylim = (y_min - pad_y, y_max + pad_y)

    fig = plt.figure(figsize=(14.8, 9.2))
    gs = gridspec.GridSpec(3, 4, figure=fig, height_ratios=[1.2, 2.0, 2.0], wspace=0.45, hspace=0.32)

    ax_a = fig.add_subplot(gs[0, 0])
    sc_a = ax_a.scatter(df_geo["lon"], df_geo["lat"], c=yhat, s=16, cmap="viridis", linewidths=0)
    ax_a.set_xlim(*xlim)
    ax_a.set_ylim(*ylim)
    ax_a.set_title("(a) Predicted response")
    ax_a.set_xlabel("Longitude")
    ax_a.set_ylabel("Latitude")
    cb_a = fig.colorbar(sc_a, ax=ax_a, fraction=0.046, pad=0.02)
    cb_a.set_label("prediction")

    ax_b = fig.add_subplot(gs[0, 1])
    imp_b = shap_imp.head(top_k).iloc[::-1]
    ax_b.barh([display_feature(feature) for feature in imp_b["feature"]], imp_b["mean_abs_shap"], color="#377eb8")
    ax_b.set_title("(b) Mean |SHAP|")
    ax_b.set_xlabel("mean |SHAP|")

    ax_c = fig.add_subplot(gs[0, 2])
    for i, feature in enumerate(top_features[::-1]):
        j = feat_names.index(feature)
        vals = shap_values[:, j]
        intensity = np.clip(np.abs(vals) / (np.nanpercentile(np.abs(vals), 98) + 1e-12), 0, 1)
        y_offsets = i + _beeswarm_offsets(vals)
        ax_c.scatter(vals, y_offsets, c=intensity, cmap="Reds", s=8, alpha=0.85, linewidths=0)
    ax_c.axvline(0, color="black", linewidth=0.8, alpha=0.6)
    ax_c.set_yticks(np.arange(len(top_features)))
    ax_c.set_yticklabels([display_feature(feature) for feature in top_features[::-1]])
    ax_c.set_title("(c) SHAP distributions")
    ax_c.set_xlabel("SHAP contribution")

    ax_d = fig.add_subplot(gs[0, 3])
    im = ax_d.imshow(corr_mat, vmin=-1, vmax=1, cmap="RdBu")
    ax_d.set_title("(d) SHAP-SHAP Spearman")
    ax_d.set_xticks(range(len(top_features)))
    ax_d.set_yticks(range(len(top_features)))
    ax_d.set_xticklabels([display_feature(feature) for feature in top_features], rotation=90)
    ax_d.set_yticklabels([display_feature(feature) for feature in top_features])
    cb_d = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.02)
    cb_d.set_label("Spearman rho")

    slots = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3)]
    labels = list("efghijkl")
    for panel_idx, feature in enumerate(top_features[:8]):
        row, col = slots[panel_idx]
        ax = fig.add_subplot(gs[row, col])
        j = feat_names.index(feature)
        sv = shap_values[:, j]
        limit = float(max(np.nanmax(np.abs(sv)), 1e-12))
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

        ax.scatter(df_geo["lon"], df_geo["lat"], c=sv, s=13, cmap="RdBu", norm=norm, linewidths=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Lon")
        ax.set_ylabel("Lat")
        ax.set_title(f"({labels[panel_idx]}) {display_feature(feature)}")

        inset = inset_axes(ax, width="48%", height="42%", loc="lower left", borderpad=1.0)
        inset.scatter(x_trans[:, j], sv, c=sv, cmap="RdBu", norm=norm, s=7, linewidths=0)
        inset.axhline(0.0, color="black", linewidth=0.6, alpha=0.7)
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title("Feature response", fontsize=7)

    fig.suptitle(
        f"{display_response(target_col)} - SHAP spatial decomposition ({display_predictor_set(predictor_set)}, n={len(yhat)})",
        y=0.995,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=210, bbox_inches="tight")
    plt.close(fig)
    return shap_imp
