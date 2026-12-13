"""K-member LightGBM ensemble. Prediction = mean, uncertainty = std over members."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from perovx.config import models_config
from perovx.models.train import fit


class LGBEnsemble:
    def __init__(self, models: list, feature_names: list[str], seeds: list[int], params: dict | None = None,
                 mode: str = "seeds"):
        self.mode = mode  # "seeds" or "bootstrap" (composition-bootstrap members)
        self.models = models
        self.feature_names = list(feature_names)
        self.seeds = list(seeds)
        self.params = dict(params or {})

    @classmethod
    def fit(cls, X: pd.DataFrame, y, seeds: list[int] | None = None, params: dict | None = None,
            quick: bool = False, groups: pd.Series | None = None) -> "LGBEnsemble":
        """Members differ only in seed, unless ``groups`` (composition keys) is given: then member s is trained on a
        bootstrap resample of the composition keys (all rows of a sampled key, with multiplicity)."""
        seeds = list(models_config().ensemble.seeds if seeds is None else seeds)
        y = np.asarray(y, dtype=float)
        if groups is None:
            models = [fit("lightgbm", X, y, seed=s, params=params, quick=quick) for s in seeds]
            return cls(models, list(X.columns), seeds, params, mode="seeds")
        g = np.asarray(groups)
        keys = np.unique(g)
        rows_of = {k: np.where(g == k)[0] for k in keys}
        models = []
        for s in seeds:
            rng = np.random.RandomState(1000 + s)
            sampled = rng.choice(keys, size=len(keys), replace=True)
            idx = np.concatenate([rows_of[k] for k in sampled])
            models.append(fit("lightgbm", X.iloc[idx], y[idx], seed=s, params=params, quick=quick))
        return cls(models, list(X.columns), seeds, params, mode="bootstrap")

    def member_predictions(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.feature_names]
        return np.stack([m.predict(X) for m in self.models])  # (K, n)

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(mean, std) over members. std is the population std (ddof=0) of the K member predictions."""
        preds = self.member_predictions(X)
        return preds.mean(axis=0), preds.std(axis=0)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "ensemble.joblib")

    @staticmethod
    def load(directory: Path) -> "LGBEnsemble":
        return joblib.load(directory / "ensemble.joblib")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n", encoding="utf-8")
