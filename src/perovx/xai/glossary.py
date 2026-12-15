"""Feature glossary: labels, definitions and signed aliases that the faithfulness scorer and the Critic match in prose.

Alias sign
    ``sign = +1``  the alias quantity q moves with the stored feature f   (q = a*f + c, a > 0)
    ``sign = -1``  q moves against it                                      (q = -a*f + c, a > 0)
    e.g. "octahedral factor mu" = rB/1.40 -> rB_sf (+1);  "B-O electronegativity difference" = 3.44 - chi_B -> B_Electronegativity (-1).

Property phrases (``property_en``)
    Site-free phrases ("electronegativity", "d valence electrons", "melting point") that name a site-specific feature only when
    the sentence binds them to that site's element or to a site word: "the electronegativity of Au", "Ni's 8 d-valence
    electrons", "Bi has a high electronegativity", "the number of unfilled valence states on the B-site (Pa)". The element
    decides the site, so a sentence that names the other site's element is read as the other site's feature
    (``Glossary.find_bound``). Without the composition's elements only the aliases are matched.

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
    # site-free phrases that name this feature when bound to the site's element or site word (see the module docstring)
    property_en: list[Alias] = []
    global_trend: dict | None = None
    # usual direction of influence on dHf when the feature INCREASES, written by the chemists; None = not filled yet.
    # Separate from global_trend (SHAP-derived). Never used to change a SHAP direction.
    chem_expected_trend: ChemTrend | None = None

    @field_validator("aliases_en", "property_en", mode="before")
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


def _normalise_keep_case(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"[‐-―−]", "-", t).replace("’", "'")
    return re.sub(r"\s+", " ", t).strip()


def normalise(text: str) -> str:
    """Lower-case NFKC text with dash variants unified, curly apostrophes straightened and whitespace collapsed (for alias
    matching). Same length as ``_normalise_keep_case``, so positions agree."""
    return _normalise_keep_case(text).lower()


def _phrase_pattern(phrase: str) -> str:
    """A space or a hyphen in a phrase matches either ("d valence electrons" = "d-valence electrons")."""
    return r"(?<!\w)" + r"[ -]".join(re.escape(w) for w in re.split(r"[ -]", normalise(phrase))) + r"(?!\w)"


_WORDS_BETWEEN = r"(?:[^\s;:]+ ){0,%d}"
_AFTER = r"(?: ?\([^()]{0,25}\))?,? (?:of|for|on|at|in) (?:the )?(?:[a-z][\w-]* )?"   # "<phrase> of the trivalent <El>"


def _site_token(site: str, element: str | None, name: str | None) -> str:
    """Regex for how a sentence points at a site: its element symbol (case-sensitive, optional charge), the element's name, or a
    site word ("B-site", "B-site cation", "A cation")."""
    alts = [rf"{site}[ -]site(?:[ -](?:cation|element|ion|atom)s?)?", rf"{site} (?:cation|element)s?"]
    if element:
        alts.append(rf"(?<![A-Za-z]){re.escape(element)}(?![a-z])(?![ -]site)(?:\d?\+)?(?: (?:cation|ion|atom|element)s?)?")
    if name:
        alts.append(rf"(?i:(?<![a-z]){re.escape(name)}(?![a-z]))(?: (?:cation|ion|atom|element)s?)?")
    return "(?:" + "|".join(alts) + ")"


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
                pat = re.compile(_phrase_pattern(a.text))
                self._patterns.append((pat, e.id, a.sign, a.text))
        # longest alias first so "bartel tolerance factor" wins over the bare "tolerance factor"
        self._patterns.sort(key=lambda p: -len(p[3]))
        # property phrase -> {site: (feature_id, sign)}
        props: dict[str, dict[str, tuple[str, int]]] = {}
        for e in entries:
            for a in e.property_en:
                props.setdefault(normalise(a.text), {})[e.site] = (e.id, a.sign)
        self._props = sorted(((re.compile(_phrase_pattern(ph)), by_site, ph) for ph, by_site in props.items()), key=lambda p: -len(p[2]))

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

    def find_bound(self, text: str, sites: dict[str, str]) -> list[Hit]:
        """Property phrases bound to one site by its element or a site word (module docstring), as hits of that site's feature.

        ``sites`` = {"A": "Au", "B": "Ni"}. A phrase bound to both sites ("the electronegativity of Au and of Ni") is skipped,
        unless both sites hold the same element. Positions are in ``normalise(text)``, as for ``find``."""
        cs = _normalise_keep_case(text)
        low = cs.lower()
        tok = {s: _site_token(s, el, element_name(el)) for s, el in sites.items() if s in ("A", "B")}
        after = {s: re.compile(_AFTER + t) for s, t in tok.items()}
        paren = {s: re.compile(r" ?\( ?" + t) for s, t in tok.items()}
        before = {s: re.compile("(?:" + "|".join((
            t + r"'s? " + _WORDS_BETWEEN % 4,                                          # "Ni's 8 d-valence electrons"
            t + " ",                                                                   # "Au electronegativity"
            t + r"\)? (?:also |only |still )?(?:has|have|had|with|shows|possesses|carries) " + _WORDS_BETWEEN % 3,
                                                                                       # "Bi has a high electronegativity"
            t + r" (?:also )?(?:is in|lies in|sits in|resides in|belongs to|occupies) (?:the )?",  # "Cd is in group 12"
        )) + ")$") for s, t in tok.items()}
        taken: list[tuple[int, int]] = []
        hits: list[Hit] = []
        for pat, by_site, phrase in self._props:
            for m in pat.finditer(low):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                head = cs[max(0, m.start() - 80):m.start()]
                bound = {s for s in tok if after[s].match(cs, m.end()) or paren[s].match(cs, m.end()) or before[s].search(head)}
                if len(bound) > 1 and len({sites[s] for s in bound}) > 1:
                    continue
                found = [by_site[s] for s in sorted(bound) if s in by_site]
                if not found:
                    continue
                taken.append((m.start(), m.end()))
                hits += [Hit(fid, sign, phrase, m.start(), m.end()) for fid, sign in found]
        return sorted(hits, key=lambda h: h.start)


@lru_cache(maxsize=None)
def element_name(symbol: str | None) -> str | None:
    """English name of an element symbol ("Au" -> "gold"), or None."""
    if not symbol:
        return None
    try:
        from pymatgen.core import Element

        return Element(symbol).long_name.lower()
    except (ValueError, KeyError, ImportError):
        return None


@lru_cache(maxsize=1)
def load_glossary() -> Glossary:
    doc = yaml.safe_load(GLOSSARY_PATH.read_text(encoding="utf-8"))
    trends = json.loads(TRENDS_PATH.read_text(encoding="utf-8")) if TRENDS_PATH.exists() else None
    return Glossary([GlossaryEntry(**e) for e in doc["features"]], doc["status"], trends)
