"""Групове за доменом стратифіковане розбиття train / val / calib / test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_splits(
    groups: pd.Series,
    y: pd.Series,
    *,
    n_folds: int,
    fold_counts: dict[str, int],
    seed: int,
) -> pd.Series:
    """Призначає кожному рядку частину розбиття; усі рядки однієї групи — в одній частині.

    Використовує StratifiedGroupKFold(n_folds) (стратифікація за міткою, група не ділиться),
    потім об'єднує фолди в частини за `fold_counts` (порядок: train, val, calib, test).

    Raises:
        ValueError: якщо груп менше, ніж фолдів, або перекриття груп (самоперевірка).
    """
    if sum(fold_counts.values()) != n_folds:
        raise ValueError("sum(fold_counts) must equal n_folds")
    if groups.nunique() < n_folds:
        raise ValueError(f"need at least {n_folds} distinct groups, got {groups.nunique()}")

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = np.full(len(groups), -1, dtype=int)
    dummy = np.zeros(len(groups))
    for fold, (_, test_idx) in enumerate(sgkf.split(dummy, y.to_numpy(), groups.to_numpy())):
        fold_of[test_idx] = fold
    if (fold_of < 0).any():
        raise RuntimeError("some rows were not assigned to a fold")

    fold_to_split: dict[int, str] = {}
    cursor = 0
    for name in ("train", "val", "calib", "test"):
        for _ in range(fold_counts[name]):
            fold_to_split[cursor] = name
            cursor += 1
    split = pd.Series([fold_to_split[f] for f in fold_of], index=groups.index, name="split")

    overlap = groups.groupby(split).agg(set)
    names = list(overlap.index)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if overlap[a] & overlap[b]:
                raise RuntimeError(f"group leakage between splits {a} and {b}")
    return split
