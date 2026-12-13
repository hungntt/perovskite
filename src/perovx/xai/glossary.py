"""Feature glossary: labels, definitions and signed aliases that the faithfulness scorer and the Critic match in prose.

Alias sign
    ``sign = +1``  the alias quantity q moves with the stored feature f   (q = a*f + c, a > 0)
    ``sign = -1``  q moves against it                                      (q = -a*f + c, a > 0)
    e.g. "octahedral factor mu" = rB/1.40 -> rB_sf (+1);  "B-O electronegativity difference" = 3.44 - chi_B -> B_Electronegativity (-1).

Direction semantics (``to_feature_direction``)
    kind="trend"         "a larger <alias> raises/lowers dHf": a statement about increasing the alias quantity. Mapped to
                         the stored feature it FLIPS when sign = -1.
    kind="contribution"  "<alias> pushes this prediction up/down": a statement about the SHAP value of this instance.
                         SHAP values do not change when a feature is re-parametrised by a monotone map (a tree model on
                         3.44 - chi gives the same SHAP values as on chi; tested), so this is NOT flipped.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, field_validator

GLOSSARY_PATH = Path(__file__).with_name("feature_glossary.yaml")
TRENDS_PATH = Path(__file__).with_name("global_trends.json")

Direction = Literal["raises", "lowers"]


class Alias(BaseModel):
    text: str
    sign: Literal[1, -1] = 1


ChemTrend = Literal["raises", "lowers", "none"]


class GlossaryEntry(BaseModel):
    id: str
    label_en: str
    site: Literal["A", "B", "both"]
    unit: str
    definition: str
    source: str
    aliases_en: list[Alias]
    global_trend: dict | None = None
    # usual direction of influence on dHf when the feature INCREASES, written by the chemists; None = not filled yet.
    # Separate from global_trend (SHAP-derived). Never used to change a SHAP direction.
    chem_expected_trend: ChemTrend | None = None

    @field_validator("aliases_en", mode="before")
    @classmethod
    def _plain_strings_are_positive(cls, v):
        return [{"text": a, "sign": 1} if isinstance(a, str) else a for a in v]

    def label(self) -> str:
        return self.label_en


@dataclass(frozen=True)
class Hit:
    feature_id: str
    sign: int
    alias: str
    start: int
    end: int


def normalise(text: str) -> str:
    """Lower-case NFKC text with dash variants unified and whitespace collapsed (for alias matching)."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"[‐-―−]", "-", t)
    return re.sub(r"\s+", " ", t).strip()


def flip(direction: Direction) -> Direction:
    return "lowers" if direction == "raises" else "raises"


def to_feature_direction(stated: Direction, sign: int, kind: Literal["trend", "contribution"]) -> Direction:
    """Translate a direction stated in prose about an alias into the direction for the stored feature."""
    if kind not in ("trend", "contribution"):
        raise ValueError(kind)
    return flip(stated) if (kind == "trend" and sign == -1) else stated


class Glossary:
    def __init__(self, entries: list[GlossaryEntry], status: str, trends: dict | None = None):
        self.status = status
        self.entries = {e.id: e for e in entries}
        for fid, tr in (trends or {}).items():
            if fid in self.entries:
                self.entries[fid].global_trend = tr
        self._patterns: list[tuple[re.Pattern, str, int, str]] = []
        for e in entries:
            for a in e.aliases_en:
                pat = re.compile(r"(?<!\w)" + re.escape(normalise(a.text)) + r"(?!\w)")
                self._patterns.append((pat, e.id, a.sign, a.text))
        # longest alias first so "bartel tolerance factor" wins over the bare "tolerance factor"
        self._patterns.sort(key=lambda p: -len(p[3]))

    # ------------------------------------------------------------------ lookup
    def get(self, feature_id: str) -> GlossaryEntry:
        return self.entries[feature_id]

    def label(self, feature_id: str) -> str:
        return self.entries[feature_id].label_en

    def missing(self, features: list[str]) -> list[str]:
        return [f for f in features if f not in self.entries]

    # ------------------------------------------------------------------ matching
    def find(self, text: str) -> list[Hit]:
        """Non-overlapping alias hits in ``text``, longest alias first, ordered by position."""
        norm = normalise(text)
        taken: list[tuple[int, int]] = []
        hits: list[Hit] = []
        for pat, fid, sign, alias in self._patterns:
            for m in pat.finditer(norm):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                taken.append((m.start(), m.end()))
                hits.append(Hit(fid, sign, alias, m.start(), m.end()))
        return sorted(hits, key=lambda h: h.start)

    def mentions(self, text: str) -> set[str]:
        return {h.feature_id for h in self.find(text)}


@lru_cache(maxsize=1)
def load_glossary() -> Glossary:
    doc = yaml.safe_load(GLOSSARY_PATH.read_text(encoding="utf-8"))
    trends = json.loads(TRENDS_PATH.read_text(encoding="utf-8")) if TRENDS_PATH.exists() else None
    return Glossary([GlossaryEntry(**e) for e in doc["features"]], doc["status"], trends)
