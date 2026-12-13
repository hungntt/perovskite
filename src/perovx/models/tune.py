"""Nested tuning: Optuna TPE inside each outer training fold, scored P2-style.

Outer loop: the stored 5 composition folds. Inner objective: mean MAE over a 3-fold GroupKFold (by
composition_key) of the *outer training rows*; each inner fold trains on all non-outlier rows, predicts every
available order of the held-out compositions, takes the min, and is scored against the primary-row dhf.
The outer test fold is never seen by the search.
"""
from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from perovx.config import data_config, models_config
from perovx.models.evaluate import _fold_row, metrics, min_of_two
from perovx.models.train import fit


def suggest(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 500, 3000, step=250),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, 30),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    }


def _score_inner_fold(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str], params: dict) -> float:
    model = fit("lightgbm", tr[cols], tr["dhf"], params=params)
    res = min_of_two(va, model.predict(va[cols]))
    return metrics(res["y"], res["pred"])["mae"]


def inner_objective(train: pd.DataFrame, cols: list[str], params: dict, n_inner: int) -> float:
    clean = train[~train["is_outlier"]].reset_index(drop=True)
    splits = list(GroupKFold(n_splits=n_inner).split(clean, groups=clean["composition_key"]))
    maes = Parallel(n_jobs=n_inner, backend="loky")(
        delayed(_score_inner_fold)(clean.iloc[itr], clean.iloc[iva], cols, params) for itr, iva in splits)
    return float(np.mean(maes))


def nested_tune(df: pd.DataFrame, set_name: str, cols: list[str], n_trials: int | None = None,
                log=print) -> tuple[list[dict], list[dict]]:
    """Returns (outer-fold metric rows for model 'lightgbm_tuned', per-fold tuning log)."""
    mcfg = models_config()
    n_trials = n_trials or mcfg.tuning.n_trials
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows, logs = [], []
    for k in range(data_config().n_folds):
        outer_train = df[df["fold"] != k]
        outer_test = df[(df["fold"] == k) & ~df["is_outlier"]]
        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=mcfg.tuning.seed + k))
        study.optimize(lambda t: inner_objective(outer_train, cols, suggest(t), mcfg.tuning.inner_folds),
                       n_trials=n_trials)
        best = study.best_params
        model = fit("lightgbm", outer_train.loc[~outer_train["is_outlier"], cols],
                    outer_train.loc[~outer_train["is_outlier"], "dhf"], params=best)
        res = min_of_two(outer_test, model.predict(outer_test[cols]))
        m = metrics(res["y"], res["pred"])
        rows.append(_fold_row("P2", set_name, "lightgbm_tuned", k, m))
        logs.append({"outer_fold": k, "n_trials": n_trials, "best_inner_mae": study.best_value,
                     "outer_test_mae": m["mae"], "best_params": best})
        log(f"[tune] fold {k}: inner MAE {study.best_value:.4f} -> outer test MAE {m['mae']:.4f}  {best}")
    return rows, logs
