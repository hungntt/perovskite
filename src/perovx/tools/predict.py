"""Prediction through the ModelRouter. Every number here is produced by the model bundle and passed through exactly;
no LLM ever sees a chance to change it."""
from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel

from perovx.data.geometry_rules import features_from_symbols, radius_cn_fallback
from perovx.models.applicability import ad_flags, uncertainty_level
from perovx.models.router import ModelRouter
from perovx.tools.formula import ParsedComposition

_ROUTER: ModelRouter | None = None


def get_router() -> ModelRouter:
    """One router per process: bundles are loaded lazily and cached."""
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = ModelRouter()
    return _ROUTER


class OrderPrediction(BaseModel):
    A: str
    B: str
    mean: float                 # ensemble-mean predicted dHf, eV/atom
    std: float                  # ensemble std: a RELATIVE measure, not a confidence interval
    uncertainty_level: Literal["low", "medium", "high"]
    knn_distance: float
    ad_flags: list[str]
    ox_rule_source: str
    rA_cn: int | None = None            # coordination number of the Shannon radius used for A (nominal XII = 12)
    rB_cn: int | None = None            # ... for B (nominal VI = 6)
    radius_cn_fallback: bool = False    # a radius was taken at a CN other than the nominal one


class Prediction(BaseModel):
    composition_key: str
    formula: str
    prediction_kind: str                    # out_of_fold | deployed | leaveout_<group>
    trained_on_this_composition: bool
    bundle: str
    feature_set: str
    dataset_sha256: str
    git_commit: str | None
    orders: list[OrderPrediction]           # every order evaluated (both, or the single A2O3 order)
    chosen: tuple[str, str]                 # (A, B) of the reported order
    chosen_by: Literal["min", "user", "single"]
    dhf_pred: float                         # eV/atom, the chosen order's mean
    dhf_std: float
    uncertainty_level: Literal["low", "medium", "high"]
    ad_flags: list[str]                     # flags of the chosen order
    knn_threshold: float
    std_tertiles: tuple[float, float]
    std_very_high: float

    @property
    def chosen_order(self) -> OrderPrediction:
        return next(o for o in self.orders if (o.A, o.B) == self.chosen)

    @property
    def other_orders(self) -> list[OrderPrediction]:
        return [o for o in self.orders if (o.A, o.B) != self.chosen]


def feature_row(a: str, b: str, features: list[str]) -> pd.DataFrame:
    s = features_from_symbols(a, b)
    return s[features].astype(float).to_frame().T


def predict(parsed: ParsedComposition, router: ModelRouter | None = None, variant: str | None = None) -> Prediction:
    if not parsed.ok:
        raise ValueError("predict() needs a successfully parsed composition")
    router = router or get_router()
    route = router.route(parsed.composition_key, variant)
    bundle = router.bundle(route.bundle_name)
    meta = bundle.metadata
    feats = meta["features"]
    X = pd.concat([feature_row(a, b, feats) for a, b in parsed.orders], ignore_index=True)
    mean, std = bundle.ensemble.predict(X)
    knn = bundle.ad.knn_distance(X)
    unc, adm = meta["uncertainty"], meta["applicability_domain"]
    known = set(meta["training"]["elements"])
    orders = []
    for i, (a, b) in enumerate(parsed.orders):
        s = features_from_symbols(a, b)
        src = str(s["ox_rule_source"])
        ra_cn, rb_cn = float(s["rA_cn"]), float(s["rB_cn"])
        orders.append(OrderPrediction(
            A=a, B=b, mean=float(mean[i]), std=float(std[i]), uncertainty_level=uncertainty_level(float(std[i]), tuple(unc["tertiles"])),
            knn_distance=float(knn[i]), ox_rule_source=src, rA_cn=None if ra_cn != ra_cn else int(ra_cn),
            rB_cn=None if rb_cn != rb_cn else int(rb_cn), radius_cn_fallback=radius_cn_fallback(ra_cn, rb_cn),
            ad_flags=ad_flags([a, b], known, float(knn[i]), adm["knn_threshold"], float(std[i]), unc["p95"], src)))
    if parsed.ordering_source == "user":
        chosen, by = (parsed.user_A, parsed.user_B), "user"
    elif len(orders) == 1:
        chosen, by = (orders[0].A, orders[0].B), "single"
    else:
        best = min(orders, key=lambda o: o.mean)
        chosen, by = (best.A, best.B), "min"
    co = next(o for o in orders if (o.A, o.B) == chosen)
    return Prediction(
        composition_key=parsed.composition_key, formula=parsed.formula, prediction_kind=route.prediction_kind,
        trained_on_this_composition=route.trained_on_this_composition, bundle=route.bundle_name, feature_set=meta["feature_set"],
        dataset_sha256=meta["dataset_sha256"], git_commit=meta.get("git_commit"), orders=orders, chosen=chosen, chosen_by=by,
        dhf_pred=co.mean, dhf_std=co.std, uncertainty_level=co.uncertainty_level, ad_flags=co.ad_flags,
        knn_threshold=adm["knn_threshold"], std_tertiles=tuple(unc["tertiles"]), std_very_high=unc["p95"])
