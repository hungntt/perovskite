"""The response policy, in code. The single human-readable table lives in ARCHITECTURE.md and must match this module.

| Situation                                                    | Behaviour                                                              |
|--------------------------------------------------------------|------------------------------------------------------------------------|
| Not parseable / not an ABO3 oxide (doped, double, halide,    | Refuse with the coded reason; no number                                |
| wrong stoichiometry, > 2 cations, unknown element)           |                                                                        |
| Element not among the 73 elements of the training grid       | Refuse: ELEMENT_OUT_OF_DOMAIN; no number                               |
| knn_far or uncertainty_very_high                             | Predict, with a warning                                                |
| No charge-balanced oxidation assignment                      | Predict, with a note                                                   |
| Composition has a DFT value                                  | Show it next to the out-of-fold prediction                             |
| No DFT value for the composition or an order                 | Say "no DFT value in the dataset"; do not guess why                    |
| Asked about stability or Ehull                               | Give dHf with "dHf is not thermodynamic stability"; DFT Ehull only as  |
|                                                              | a reference when in the dataset; NEVER estimate Ehull                  |
| Variant leave-out model and an element absent from its       | Predict, with a strong out-of-domain warning                           |
| training data                                                |                                                                        |

This module imports nothing heavy: refusals and policy checks must not load a model.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

_STABILITY = re.compile(
    r"\bstab(le|ility|ilit|ilis|ilize)?\b|\be[\s_-]?hull\b|energy above (the )?hull|convex hull|decompos|thermodynamic|metastab|"
    r"\bsynthesi[sz](?:e|es|ed|ing|able|ability|ability)\b", re.IGNORECASE)

STABILITY_NOTE = ("ΔHf is not thermodynamic stability: the formation enthalpy says nothing about decomposition into competing "
                  "phases.")

MESSAGES = {
    "knn_far": "The composition lies far from the training data in feature space.",
    "uncertainty_very_high": "The ensemble members disagree unusually strongly (uncertainty far above the typical level).",
    "no_charge_balanced_assignment": ("No charge-balanced oxidation-state assignment was found; oxidation-state and radius "
                                      "features are undefined."),
    "element_not_in_training": ("An element of this composition is absent from this model's training data: the prediction "
                                "is an extrapolation to unseen chemistry."),
}
SEVERITY = {"element_not_in_training": "strong", "knn_far": "warning", "uncertainty_very_high": "warning",
            "no_charge_balanced_assignment": "note"}
WARNING_FLAGS = ("element_not_in_training", "knn_far", "uncertainty_very_high")   # need a warning in every answer


class PolicyMessage(BaseModel):
    code: str
    severity: Literal["strong", "warning", "note"]
    en: str


class PolicyDecision(BaseModel):
    stability_question: bool
    stability_note_en: str | None
    messages: list[PolicyMessage]


def asks_about_stability(query: str) -> bool:
    return bool(_STABILITY.search(query or ""))


def decide(query: str, ad_flags: list[str]) -> PolicyDecision:
    msgs = [PolicyMessage(code=f, severity=SEVERITY[f], en=MESSAGES[f]) for f in dict.fromkeys(ad_flags) if f in MESSAGES]
    order = {"strong": 0, "warning": 1, "note": 2}
    msgs.sort(key=lambda m: order[m.severity])
    stab = asks_about_stability(query)
    return PolicyDecision(stability_question=stab, stability_note_en=STABILITY_NOTE if stab else None, messages=msgs)
