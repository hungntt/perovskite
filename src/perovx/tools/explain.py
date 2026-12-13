"""SHAP evidence for the reported order, from the SAME bundle that produced the prediction."""
from __future__ import annotations

import math

from pydantic import BaseModel

from perovx.data.geometry_rules import features_from_symbols
from perovx.models.router import ModelRouter
from perovx.tools.predict import Prediction, feature_row, get_router
from perovx.xai.glossary import load_glossary
from perovx.xai.shap_tools import ShapItem, explain_instance, top_share

DESCRIPTORS = ("t_sf", "mu_sf", "tau_sf", "rA_sf", "rB_sf", "oxA_sf", "oxB_sf")


class LabelledShapItem(ShapItem):
    label_en: str


class ExplanationEvidence(BaseModel):
    composition_key: str
    order: tuple[str, str]
    bundle: str
    prediction_kind: str
    base_value: float
    prediction: float                      # equals Prediction.dhf_pred (checked)
    additivity_error: float
    shap_top: list[LabelledShapItem]
    top3_share_of_abs_shap: float
    descriptors: dict[str, float | None]   # structure-free descriptors of this order (None = undefined)
    note: str = ("SHAP says which features contribute most to the model's prediction; it is not an explanation of the physical "
                 "origin of the formation energy.")


def shap_top(prediction: Prediction, k: int = 5, router: ModelRouter | None = None) -> ExplanationEvidence:
    router = router or get_router()
    bundle = router.bundle(prediction.bundle)  # the same bundle as the prediction
    a, b = prediction.chosen
    ex = explain_instance(bundle.ensemble, feature_row(a, b, bundle.metadata["features"]).iloc[0])
    if abs(ex.prediction - prediction.dhf_pred) > 1e-9:
        raise AssertionError("SHAP prediction differs from the reported prediction: different bundle or order")
    gl = load_glossary()
    items = [LabelledShapItem(**it.model_dump(), label_en=gl.label(it.feature_id))
             for it in ex.top(k)]
    s = features_from_symbols(a, b)
    desc = {d: (None if math.isnan(float(s[d])) else float(s[d])) for d in DESCRIPTORS}
    all_shap = [it.shap for it in ex.items]
    share3 = float(sum(sorted((abs(x) for x in all_shap), reverse=True)[:3]) / sum(abs(x) for x in all_shap))
    return ExplanationEvidence(
        composition_key=prediction.composition_key, order=(a, b), bundle=prediction.bundle, prediction_kind=prediction.prediction_kind,
        base_value=ex.base_value, prediction=ex.prediction, additivity_error=ex.additivity_error, shap_top=items,
        top3_share_of_abs_shap=share3, descriptors=desc)
