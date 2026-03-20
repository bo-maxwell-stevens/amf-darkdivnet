from __future__ import annotations

import numpy as np
import pandas as pd


def correlation_prune_train_only(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    numeric_cols = x_train.select_dtypes(include=["number"]).columns.tolist()
    if len(numeric_cols) < 2:
        return x_train.copy(), x_test.copy(), []

    numeric_train = x_train[numeric_cols].apply(pd.to_numeric, errors="coerce")
    corr = numeric_train.corr().abs()

    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if (upper[column] > threshold).any()]

    return (
        x_train.drop(columns=to_drop, errors="ignore").copy(),
        x_test.drop(columns=to_drop, errors="ignore").copy(),
        to_drop,
    )


def repeated_kfold_splits(
    n_rows: int,
    n_splits: int,
    n_repeats: int,
    seed: int,
):
    rng = np.random.default_rng(seed)

    for rep in range(n_repeats):
        indices = np.arange(n_rows)
        rng.shuffle(indices)

        from sklearn.model_selection import KFold

        kf = KFold(n_splits=n_splits)
        for fold, (tr_pos, va_pos) in enumerate(kf.split(indices), start=1):
            tr_idx = indices[tr_pos]
            va_idx = indices[va_pos]
            yield rep + 1, fold, tr_idx, va_idx
