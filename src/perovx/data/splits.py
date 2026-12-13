"""Composition-grouped folds. Both A/B orders of a composition always share a fold."""
from __future__ import annotations

import numpy as np
import pandas as pd


def assign_folds(composition_keys: pd.Series, n_folds: int = 5, seed: int = 0) -> pd.Series:
    """Seeded permutation of the sorted unique keys, assigned round-robin (key i -> fold i % n)."""
    unique = np.array(sorted(set(composition_keys)))
    perm = np.random.RandomState(seed).permutation(unique)
    fold_of = {key: i % n_folds for i, key in enumerate(perm)}
    return composition_keys.map(fold_of).astype(int)


def fold_indices(fold: pd.Series | np.ndarray, n_folds: int = 5):
    """Yield (k, train_idx, test_idx) positional indices from a stored fold column."""
    fold = np.asarray(fold)
    for k in range(n_folds):
        yield k, np.where(fold != k)[0], np.where(fold == k)[0]
