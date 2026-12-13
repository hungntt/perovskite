"""TreeSHAP for the K-member ensemble.

LightGBM's native ``pred_contrib=True`` is its TreeSHAP implementation (exact, same algorithm as ``shap.TreeExplainer``;
a test checks they agree). SHAP is additive, so the mean of the members' contributions is the SHAP decomposition of the
ensemble-mean prediction: base + sum(SHAP) == prediction, checked to ``additivity_tolerance`` (1e-3 eV/atom).

Wording: SHAP says which features contribute most to *the model's prediction*. It does not say what causes the energy.
``direction = "raises"`` if the feature pushes the predicted dHf up (less negative), ``"lowers"`` otherwise.
"""
from __future__ import annotations

from typing import Literal

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from pydantic import BaseModel

from perovx.config import xai_config
from perovx.models.ensemble import LGBEnsemble


class ShapAdditivityError(AssertionError):
    pass


class ShapItem(BaseModel):
    feature_id: str
    value: float | None  # feature value of this instance (None if NaN, e.g. tau undefined)
    shap: float          # contribution to the predicted dHf, eV/atom
    direction: Literal["raises", "lowers"]
    rank: int            # 1 = largest |SHAP|


class InstanceExplanation(BaseModel):
    base_value: float
    prediction: float
    additivity_error: float
    items: list[ShapItem]  # all features, sorted by |SHAP| descending

    def top(self, k: int | None = None) -> list[ShapItem]:
        return self.items[: (k or xai_config().top_k)]


def shap_matrix(ens: LGBEnsemble, X: pd.DataFrame, workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """(contributions [n, p], base [n]) averaged over the members.

    Each member runs single-threaded; for many rows the members run in parallel threads (LightGBM's C call releases the GIL),
    which avoids multi-threaded OpenMP LightGBM that stalls on this shared machine.
    """
    X = X[ens.feature_names]
    if len(X) > 200 and len(ens.models) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(ens.models))) as ex:
            stack = np.stack(list(ex.map(lambda m: m.predict(X, pred_contrib=True), ens.models)))
    else:
        stack = np.stack([m.predict(X, pred_contrib=True) for m in ens.models])  # (K, n, p+1)
    mean = stack.mean(axis=0)
    return mean[:, :-1], mean[:, -1]


def check_additivity(contribs: np.ndarray, base: np.ndarray, prediction: np.ndarray, tol: float | None = None) -> float:
    tol = xai_config().additivity_tolerance if tol is None else tol
    err = float(np.max(np.abs(base + contribs.sum(axis=1) - prediction)))
    if err > tol:
        raise ShapAdditivityError(f"base + sum(SHAP) differs from the prediction by {err:.2e} > {tol:.0e}")
    return err


def explain_instance(ens: LGBEnsemble, x: pd.Series | pd.DataFrame) -> InstanceExplanation:
    """SHAP decomposition of the ensemble-mean prediction for one row. ``x`` has the ensemble's feature columns."""
    X = x.to_frame().T if isinstance(x, pd.Series) else x
    if len(X) != 1:
        raise ValueError("explain_instance takes exactly one row")
    X = X[ens.feature_names].astype(float)
    contribs, base = shap_matrix(ens, X)
    pred, _ = ens.predict(X)
    err = check_additivity(contribs, base, pred)
    order = np.argsort(-np.abs(contribs[0]), kind="stable")
    vals = X.iloc[0].to_numpy(float)
    items = [
        ShapItem(feature_id=ens.feature_names[j], value=None if np.isnan(vals[j]) else float(vals[j]),
                 shap=float(contribs[0, j]), direction="raises" if contribs[0, j] > 0 else "lowers", rank=r + 1)
        for r, j in enumerate(order)
    ]
    return InstanceExplanation(base_value=float(base[0]), prediction=float(pred[0]), additivity_error=err, items=items)


def top_share(contribs: np.ndarray, k: int = 3) -> np.ndarray:
    """Per-row share of total |SHAP| carried by the k largest features."""
    a = np.abs(contribs)
    return np.sort(a, axis=1)[:, -k:].sum(axis=1) / a.sum(axis=1)
