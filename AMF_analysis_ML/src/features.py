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
    numeric_train = numeric_train.fillna(numeric_train.median(numeric_only=True))
    corr = numeric_train.corr().abs()

    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if (upper[column] > threshold).any()]

    return (
        x_train.drop(columns=to_drop, errors="ignore").copy(),
        x_test.drop(columns=to_drop, errors="ignore").copy(),
        to_drop,
    )


def repeated_groupkfold_splits(
    groups: pd.Series,
    n_splits: int,
    n_repeats: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    unique_groups = pd.Index(groups.unique())

    for rep in range(n_repeats):
        shuffled = unique_groups.to_numpy(copy=True)
        rng.shuffle(shuffled)
        mapping = {group: idx for idx, group in enumerate(shuffled)}
        pseudo_groups = groups.map(mapping)

        from sklearn.model_selection import GroupKFold

        gkf = GroupKFold(n_splits=n_splits)
        for fold, (tr_idx, va_idx) in enumerate(
            gkf.split(np.zeros(len(groups)), groups=pseudo_groups),
            start=1,
        ):
            yield rep + 1, fold, tr_idx, va_idx
