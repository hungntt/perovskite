"""Deterministic reading of explanation prose: feature mentions (glossary aliases), stated directions, numbers, lexicon hits.

Shared by the Critic and the faithfulness / hallucination scorers, so the system and the evaluation read prose the same way.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from perovx.config import agents_config

_RAISE = r"\b(?:raises|raised|raising|increases|increased|increasing)\b|\bpush(?:es|ed|ing)?\b[^.;]{0,40}?\bup(?:ward)?\b|\bless negative\b"
_LOWER = (r"\b(?:lowers|lowered|lowering|decreases|decreased|decreasing|reduces|reduced|reducing)\b|"
          r"\bpush(?:es|ed|ing)?\b[^.;]{0,40}?\bdown(?:ward)?\b|\bmore negative\b")


@dataclass(frozen=True)
class DirectionMention:
    start: int
    direction: str


@lru_cache(maxsize=1)
def _direction_patterns() -> list[tuple[re.Pattern, str]]:
    cfg = agents_config()
    pats = [(re.compile(re.escape(p.lower())), d) for d, ps in cfg.direction_phrases.items() for p in ps]
    pats += [(re.compile(_RAISE, re.IGNORECASE), "raises"), (re.compile(_LOWER, re.IGNORECASE), "lowers")]
    return pats


def directions_in(text: str) -> list[DirectionMention]:
    """Direction phrases in ``text`` (lower-cased positions), de-duplicated by start position."""
    t = text.lower()
    seen: dict[int, str] = {}
    for pat, d in _direction_patterns():
        for m in pat.finditer(t):
            seen.setdefault(m.start(), d)
    return [DirectionMention(s, d) for s, d in sorted(seen.items())]


def direction_for_mention(text: str, alias_start: int, alias_end: int) -> str | None:
    """The direction stated for a feature mentioned at [alias_start, alias_end): the first direction phrase after the
    mention, else the last one before it, else None."""
    ms = directions_in(text)
    after = [m for m in ms if m.start >= alias_end]
    if after:
        return after[0].direction
    before = [m for m in ms if m.start < alias_start]
    return before[-1].direction if before else None


# ---------------------------------------------------------------------------------------------- numbers
_SKIP = [re.compile(p) for p in (
    r"\btop[- ]?\d\b",                       # "top-3"
    r"\b\d+(?:st|nd|rd|th)\b",               # ordinals
    r"\b[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)+\b",  # formulas: SrTiO3, ABO3, TiO6
    r"\b[A-Z][a-z]?\d+[+-]",                 # ions: Sr2+, O2-
    r"\b[A-Z][a-z]?[23]O3\b",                # A2O3
)]
_NUMBER = re.compile(r"(?<![\w.])[-+−]?\d+(?:\.\d+)?(?![\w])")


def numbers_in_prose(text: str) -> list[tuple[str, float, int]]:
    """(token, value, decimals) for every stand-alone number in prose (formulas, ions, ordinals and 'top-3' excluded)."""
    t = text.replace("−", "-").replace("–", "-")
    for p in _SKIP:
        t = p.sub(lambda m: " " * len(m.group(0)), t)
    out = []
    for m in _NUMBER.finditer(t):
        tok = m.group(0)
        dec = len(tok.split(".")[1]) if "." in tok else 0
        out.append((tok, float(tok), dec))
    return out


def number_supported(value: float, decimals: int, evidence: list[tuple[float, int]], tol: float) -> bool:
    for v, _ in evidence:
        if abs(round(v, decimals) - value) < 1e-9 or abs(v - value) <= tol + 1e-12:
            return True
    return False


# ---------------------------------------------------------------------------------------------- lexicons
def lexicon_hits(text: str, words: list[str]) -> list[str]:
    t = text.lower()
    return [w for w in words if re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", t)]


def contains_any(text: str, needles: list[str]) -> bool:
    t = text.lower()
    return any(n.lower() in t for n in needles)
