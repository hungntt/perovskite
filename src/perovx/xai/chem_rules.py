"""Chemist-owned expected trends vs the model's attributions (addendum 4, section 2).

``chem_expected_trend`` in the glossary is the usual direction of influence on dHf when a feature INCREASES (raises | lowers |
none), written by the chemists (None = not filled yet). For one instance the expected sign of the SHAP contribution follows from
where the value sits relative to the dataset median:

    trend raises, value > median  -> expected SHAP > 0 (raises the predicted dHf)
    trend raises, value < median  -> expected SHAP < 0
    trend lowers                  -> the opposite
    value == median, value undefined, trend none/None -> no expectation

A conflict is recorded when the instance SHAP direction contradicts that expectation. The explanation must then say so
(Critic code CHEM_CONFLICT_UNFLAGGED); the SHAP direction is NEVER changed to match chemistry: faithfulness is to the model.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel

Direction = Literal["raises", "lowers"]

# phrases that count as flagging the disagreement in an explanation
FLAG_PATTERNS = re.compile(
    r"differs? from the usual (chemical )?trend|contrary to the usual|opposite (to|of) the usual|unlike the usual|"
    r"against the usual (chemical )?(trend|expectation)|does not follow the usual|counter to the usual|"
    r"differs? from (the )?(usual|typical|expected) chemical", re.IGNORECASE)


class ChemConflict(BaseModel):
    feature_id: str
    value: float
    median: float
    chem_expected_trend: Literal["raises", "lowers"]
    expected_direction: Direction
    shap_direction: Direction


@lru_cache(maxsize=1)
def feature_medians() -> dict[str, float]:
    """Medians of the deployed features over the non-outlier labelled rows (both A/B orders)."""
    from perovx.data.build import load_dataset

    df = load_dataset()
    df = df[~df["is_outlier"]]
    return {c: float(df[c].median()) for c in df.columns if df[c].dtype.kind in "fi"}


def expected_direction(trend: str | None, value: float | None, median: float | None) -> Direction | None:
    if trend not in ("raises", "lowers") or value is None or median is None or value == median:
        return None
    above = value > median
    if trend == "raises":
        return "raises" if above else "lowers"
    return "lowers" if above else "raises"


def conflicts(shap_items, glossary, medians: dict[str, float] | None = None, top: int = 3) -> list[ChemConflict]:
    """Conflicts between the instance SHAP direction and the chemists' expected trend, for the ``top`` SHAP items."""
    med = feature_medians() if medians is None else medians
    out = []
    for it in list(shap_items)[:top]:
        entry = glossary.entries.get(it.feature_id)
        trend = entry.chem_expected_trend if entry else None
        exp = expected_direction(trend, it.value, med.get(it.feature_id))
        if exp is not None and exp != it.direction:
            out.append(ChemConflict(feature_id=it.feature_id, value=float(it.value), median=float(med[it.feature_id]),
                                    chem_expected_trend=trend, expected_direction=exp, shap_direction=it.direction))
    return out


def text_flags_conflict(text: str) -> bool:
    return bool(FLAG_PATTERNS.search(text or ""))


def global_vs_chem_table(glossary) -> list[dict]:
    """Every feature whose SHAP-derived global trend differs from the chemists' expected trend (for the XAI report)."""
    rows = []
    for fid, e in glossary.entries.items():
        g = (e.global_trend or {}).get("sign")
        chem = e.chem_expected_trend
        g_txt = {1: "raises", -1: "lowers", 0: "none"}.get(g)
        rows.append({"feature_id": fid, "label": e.label_en, "global_trend": g_txt, "chem_expected_trend": chem,
                     "status": ("not filled" if chem is None else ("agree" if chem == g_txt else "DIFFERENT"))})
    return rows
