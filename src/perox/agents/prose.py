"""Deterministic reading of explanation prose: feature mentions (glossary aliases), stated directions, numbers, lexicon hits.

Shared by the Critic and the faithfulness / hallucination scorers, so the system and the evaluation read prose the same way.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from perox.config import agents_config

_RAISE = (r"\b(?:raises|raised|raising|increases|increased|increasing)\b|\bpush(?:es|ed|ing)?\b[^.;]{0,40}?\bup(?:ward)?\b|\bless negative\b"
          r"|\ban?\s+(?:\w+ly\s+)?higher\s+(?:predicted\s+)?(?:Δ?hf|formation enthalpy|prediction)\b")
_LOWER = (r"\b(?:lowers|lowered|lowering|decreases|decreased|decreasing|reduces|reduced|reducing)\b|"
          r"\bpush(?:es|ed|ing)?\b[^.;]{0,40}?\bdown(?:ward)?\b|\bmore negative\b"
          # "contributes to the model's prediction of a lower ΔHf"
          r"|\ban?\s+(?:\w+ly\s+)?lower\s+(?:predicted\s+)?(?:Δ?hf|formation enthalpy|prediction)\b")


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
    """The direction stated for THIS compound's contribution of a feature mentioned at [alias_start, alias_end): the first
    direction phrase after the mention, else the last one before it, else None. Statements of a global trend ("across the
    dataset, larger values tend to push ΔHf up") are not about this compound: a mention inside one has no direction here, and
    their direction phrases are skipped. ``trend_claims`` reads them."""
    spans = trend_spans(text)
    if any(a <= alias_start < b for a, b in spans):
        return None
    ms = [m for m in directions_in(text) if not any(a <= m.start < b for a, b in spans)]
    after = [m for m in ms if m.start >= alias_end]
    if after:
        return after[0].direction
    before = [m for m in ms if m.start < alias_start]
    return before[-1].direction if before else None


# ---------------------------------------------------------------------------------------------- global-trend statements
_TREND_MARK = re.compile(r"\bglobal(?:ly)?\b|\b(?:across|in|over) the (?:whole |entire )?(?:dataset|training set|data)\b|\btrends?\b|"
                         r"\btends?\b|\bgenerally\b|\bin general\b", re.IGNORECASE)
_UP = r"(?:larger|higher|greater|bigger|more|increasing)"
_DOWN = r"(?:smaller|lower|fewer|less|decreasing)"
_COMPARATOR = re.compile(rf"\b(?:(?P<up>{_UP})|(?P<down>{_DOWN}))\b(?!\s+(?:negative|positive|favou?rable|exothermic|stable))", re.IGNORECASE)
_SEGMENT = re.compile(r";\s*|\.\s+|\s[—–]\s|,\s+")
# bare verbs, as used after a plural subject ("larger values raise ΔHf"); directions_in reads the inflected forms
_BARE_RAISE = re.compile(r"\b(?:raise|increase)\b", re.IGNORECASE)
_BARE_LOWER = re.compile(r"\b(?:lower|decrease|reduce)\s+(?:the\b|ΔHf|predicted|formation)", re.IGNORECASE)


@dataclass(frozen=True)
class TrendClaim:
    start: int
    end: int
    direction: str | None      # effect of an INCREASE of the feature; None when the wording is not understood


def trend_claims(text: str) -> list[TrendClaim]:
    """Clauses that state how a feature acts across the dataset: a trend marker together with a comparative ("larger", "fewer").
    The clause runs from the marker or comparative, whichever is first, to the next comma, semicolon, dash or full stop. An
    introductory "Globally, ..." carries over to the clause after its comma."""
    out, a, intro = [], 0, None
    for b, nxt in [(m.start(), m.end()) for m in _SEGMENT.finditer(text)] + [(len(text), len(text))]:
        seg = text[a:b]
        mark, comp = _TREND_MARK.search(seg), _COMPARATOR.search(seg)
        if comp and (mark or intro is not None):
            start = intro if intro is not None else a + min(mark.start(), comp.start())
            ds = {m.direction for m in directions_in(seg) if m.start > comp.start()}
            ds |= {d for p, d in ((_BARE_RAISE, "raises"), (_BARE_LOWER, "lowers")) if p.search(seg, comp.end())}
            d = ds.pop() if len(ds) == 1 else None
            if d and comp.group("down"):
                d = "lowers" if d == "raises" else "raises"
            out.append(TrendClaim(start, b, d))
            intro = None
        else:
            intro = a + mark.start() if mark and not directions_in(seg) and text[b:nxt].startswith(",") else None
        a = nxt
    return out


def trend_spans(text: str) -> list[tuple[int, int]]:
    return [(c.start, c.end) for c in trend_claims(text)]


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


# A caveat denies what the lexicon looks for: "not physical causes", "does not by itself guarantee thermodynamic stability".
_NEG = re.compile(r"\b(?:not|no|nor|never|neither|without|cannot|nothing|rather than|instead of)\b(?!\s+(?:only|just|merely|surpris\w*|doubt))"
                  r"|n['’]t\b", re.IGNORECASE)
_BREAK = re.compile(r"[;:]|[.!?]\s|\s[—–]\s|\b(?:but|however|although|though|because|since|whereas|while|yet|therefore|thus|hence|so)\b|"
                    r",\s*(?:and|which|it|this|the|\w+ing)\b|\band\s+(?:is|are|it|this|the|that|its)\b", re.IGNORECASE)
# "is not stable" and "does not decompose" are claims about the compound; "does not guarantee that it is stable" is a caveat
_PREDICATES = {"stable", "unstable", "synthesizable", "synthesisable", "decompose"}
_EPISTEMIC = re.compile(r"\b(?:nothing|guarantee|imply|mean|confirm|establish|indicate|show|prove|say|tell|suggest|demonstrate|"
                        r"represent|ensure|predict|assess|address|determine)\w*\b", re.IGNORECASE)


def _negated(text: str, start: int, word: str) -> bool:
    for n in _NEG.finditer(text, 0, start):
        between = text[n.end():start]
        if _BREAK.search(between):
            continue
        if word in _PREDICATES and not _EPISTEMIC.search(text[n.start():start]):
            continue
        return True
    return False


def asserted_hits(text: str, words: list[str]) -> list[str]:
    """The lexicon words that ``text`` asserts at least once, that is, outside the scope of a negation in the same clause."""
    return [w for w in words
            if any(not _negated(text, m.start(), w.lower())
                   for m in re.finditer(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", text.lower()))]


def contains_any(text: str, needles: list[str]) -> bool:
    t = text.lower()
    return any(n.lower() in t for n in needles)
