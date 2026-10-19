from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass
class HeldOutShapResult:
    feature_values: pd.DataFrame
    shap_values: pd.DataFrame
    feature_map: pd.DataFrame
    expected_value: float
    reconstruction_max_abs_error: float


def explain_tree_pipeline_inputs(estimator: Pipeline, x: pd.DataFrame) -> HeldOutShapResult:
    """Explain a fitted tree pipeline and aggregate transformed SHAP values to raw columns."""
    import shap

    preprocessor = estimator.named_steps["preprocess"]
    regressor = estimator.named_steps["regressor"]
    transformed = preprocessor.transform(x)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    output_names = [str(name).split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    raw_columns = sorted(x.columns.astype(str).tolist(), key=len, reverse=True)
    sources = [
        next(
            (column for column in raw_columns if name == column or name.startswith(f"{column}_")),
            name,
        )
        for name in output_names
    ]
    explainer = shap.TreeExplainer(regressor)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values, dtype=float)
    expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    expected_value = float(expected[0])
    grouped: dict[str, np.ndarray] = {}
    for index, source in enumerate(sources):
        grouped[source] = grouped.get(source, np.zeros(len(x), dtype=float)) + shap_values[:, index]
    grouped_values = pd.DataFrame(grouped, index=x.index)
    predictions = np.asarray(estimator.predict(x), dtype=float)
    reconstruction = expected_value + grouped_values.sum(axis=1).to_numpy()
    max_error = float(np.max(np.abs(reconstruction - predictions))) if len(x) else 0.0
    return HeldOutShapResult(
        feature_values=x.loc[:, grouped_values.columns].copy(),
        shap_values=grouped_values,
        feature_map=pd.DataFrame({"transformed_feature": output_names, "raw_feature": sources}),
        expected_value=expected_value,
        reconstruction_max_abs_error=max_error,
    )
