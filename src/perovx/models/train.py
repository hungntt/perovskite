"""Model factories: Random Forest, LightGBM, XGBoost (CPU hist)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from perovx.config import models_config

MODEL_KINDS = ("rf", "lightgbm", "xgboost")
MODEL_LABELS = {"rf": "RF", "lightgbm": "LightGBM", "xgboost": "XGBoost"}


def make_model(kind: str, seed: int = 0, params: dict[str, Any] | None = None, quick: bool = False):
    """Build an unfitted regressor.

    LightGBM and XGBoost take NaN natively. RF gets median imputation fitted on the training data
    only, plus missing-indicator columns for every feature that has NaN there (tau, oxA, oxB).
    """
    cfg = models_config()
    params = dict(params or {})
    if kind == "lightgbm":
        p = {**cfg.lightgbm, "n_jobs": cfg.lightgbm_n_jobs, "random_state": seed, **params}
        if quick:
            p["n_estimators"] = min(p["n_estimators"], 300)
            p["learning_rate"] = max(p["learning_rate"], 0.1)
        return LGBMRegressor(**p)
    if kind == "xgboost":
        p = {**cfg.xgboost, "device": "cpu", "n_jobs": cfg.n_jobs, "random_state": seed, **params}
        if quick:
            p["n_estimators"] = min(p["n_estimators"], 300)
            p["learning_rate"] = max(p["learning_rate"], 0.1)
        return XGBRegressor(**p)
    if kind == "rf":
        p = {**cfg.random_forest, "n_jobs": cfg.n_jobs, "random_state": seed, **params}
        if quick:
            p["n_estimators"] = min(p["n_estimators"], 100)
        return Pipeline(
            [("impute", SimpleImputer(strategy="median", add_indicator=True)), ("rf", RandomForestRegressor(**p))]
        )
    raise ValueError(f"unknown model kind {kind!r}")


def fit(kind: str, X: pd.DataFrame, y, seed: int = 0, params=None, quick: bool = False):
    model = make_model(kind, seed=seed, params=params, quick=quick)
    model.fit(X, np.asarray(y, dtype=float))
    return model


def rf_tree_std(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Std of the individual RF trees' predictions (the RF-native uncertainty, for comparison)."""
    Xt = model.named_steps["impute"].transform(X)
    rf = model.named_steps["rf"]
    return np.stack([t.predict(Xt) for t in rf.estimators_]).std(axis=0)
