"""Applicability domain: kNN distance in standardised feature space + categorical flags."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from perovx.config import models_config

FLAGS = ("element_not_in_training", "knn_far", "uncertainty_very_high", "no_charge_balanced_assignment")


class ApplicabilityDomain:
    """Mean distance to the k nearest training rows after median-imputation and standardisation.

    Imputer and scaler are fitted on the training rows only. A query that is itself in the training
    set has a distance of 0 to itself, so in-domain compounds read as close, as they should.
    """

    def __init__(self, columns: list[str], k: int | None = None):
        self.columns = list(columns)
        self.k = k or models_config().applicability.knn_k
        self.prep = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        self.nn: NearestNeighbors | None = None

    def fit(self, X: pd.DataFrame) -> "ApplicabilityDomain":
        Z = self.prep.fit_transform(X[self.columns])
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(Z)
        return self

    def knn_distance(self, X: pd.DataFrame) -> np.ndarray:
        assert self.nn is not None, "fit() first"
        dist, _ = self.nn.kneighbors(self.prep.transform(X[self.columns]))
        return dist.mean(axis=1)


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(np.asarray(values, float), q))


def ad_flags(
    elements: list[str],
    known_elements: set[str],
    knn_dist: float,
    knn_threshold: float,
    std: float,
    std_very_high: float,
    ox_source: str,
) -> list[str]:
    flags = []
    if any(e not in known_elements for e in elements):
        flags.append("element_not_in_training")
    if knn_dist > knn_threshold:
        flags.append("knn_far")
    if std > std_very_high:
        flags.append("uncertainty_very_high")
    if ox_source == "none":
        flags.append("no_charge_balanced_assignment")
    return flags


def uncertainty_level(std: float, tertiles: tuple[float, float]) -> str:
    lo, hi = tertiles
    return "low" if std <= lo else ("medium" if std <= hi else "high")
