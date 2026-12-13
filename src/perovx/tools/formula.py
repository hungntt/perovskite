"""Deterministic formula parsing. No LLM ever parses a formula or assigns a site (Llama and Qwen both got SrTiO3 wrong).

Accepted: ``SrTiO3``, ``Sr Ti O3``, ``TiSrO3``, ``LaCoO3``, ``Ac2O3`` (A == B), explicit sites ``A=Sr, B=Ti`` /
``A: La; B: Mn`` / ``A=Sr B=Ti`` (optionally with the formula, e.g. ``LaMnO3 with A=La, B=Mn``), and unordered element
pairs ``Sr, Ti`` / ``Sr Ti`` / ``Sr-Ti`` (read as the ABO3 composition of the two cations; both orders are predicted).

The order a formula is written in never decides the sites: ``SrTiO3`` and ``TiSrO3`` are the same composition and both
orders are predicted. Only explicit sites set ``ordering_source = "user"``.

Valid = exactly two cations (or one cation as A2O3) plus O3, ratio 1:1:3, oxygen the only anion, and both cations among the
73 elements of the training grid. Everything else is refused with a code and no number is produced.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel

REFUSAL_CODES = {
    "EMPTY_INPUT": "No formula was given.",
    "UNPARSEABLE": "The text could not be read as a chemical formula.",
    "UNKNOWN_ELEMENT": "The formula contains a symbol that is not a chemical element.",
    "FRACTIONAL_OR_DOPED": "Fractional or doped compositions are out of scope (only integer ABO3).",
    "HALIDE_OR_NON_OXIDE": "Only oxides are supported; the formula has no oxygen or contains another anion (halide, chalcogenide, ...).",
    "DOUBLE_PEROVSKITE": "Double perovskites (two B cations, A2BB'O6) are out of scope.",
    "TOO_MANY_CATIONS": "More than two different cations: only simple ABO3 compositions are supported.",
    "WRONG_STOICHIOMETRY": "The composition is not 1:1:3 (A:B:O); only ABO3 (and A2O3) is supported.",
    "ELEMENT_OUT_OF_DOMAIN": "An element is outside the 73 elements of the training grid.",
    "SITE_SPEC_INVALID": "The explicit A/B site specification could not be read.",
    "SITE_SPEC_MISMATCH": "The explicit A/B sites do not match the cations of the formula.",
}
OTHER_ANIONS = {"F", "Cl", "Br", "I", "At", "S", "Se", "N", "H", "C", "P"}
# The 118 element symbols (static, so that parsing and refusals import nothing heavy).
ELEMENTS = frozenset("""
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh
Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr
Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og""".split())

_TOKEN = re.compile(r"([A-Z][a-z]?)\s*(\d*\.?\d*)")
_PAIR = re.compile(r"^([A-Z][a-z]?)\s*(?:\s|[-\u2013/])\s*([A-Z][a-z]?)$")
_SITE = re.compile(r"\b([ab])\s*(?:-?\s*site)?\s*[:=]\s*([A-Za-z]{1,2})\b", re.IGNORECASE)


class ParsedComposition(BaseModel):
    ok: bool
    input: str
    refusal_code: str | None = None
    refusal_message: str | None = None
    elements: list[str] = []                  # the cations, in the order they were written (display only)
    composition_key: str | None = None        # "X|Y" with X < Y alphabetically; the same for AB and BA
    formula: str | None = None                # as written order, canonical spacing, e.g. "SrTiO3"
    same_cation: bool = False                 # A2O3
    ordering_source: Literal["user", "both"] | None = None
    input_form: Literal["formula", "pair", "sites"] | None = None
    user_A: str | None = None
    user_B: str | None = None
    orders: list[tuple[str, str]] = []        # (A, B) orders to evaluate: both, or the single order of A2O3

    @property
    def refused(self) -> bool:
        return not self.ok


def _refuse(text: str, code: str, detail: str = "") -> ParsedComposition:
    msg = REFUSAL_CODES[code] + (f" ({detail})" if detail else "")
    return ParsedComposition(ok=False, input=text, refusal_code=code, refusal_message=msg)


@lru_cache(maxsize=1)
def domain_elements() -> frozenset[str]:
    """The 73 elements of the training grid (the only domain of the models). Reads one column of the frozen pair grid
    with pyarrow only: no matminer, no model."""
    import pyarrow.parquet as pq

    from perovx.config import data_config

    col = pq.read_table(data_config().path("grid"), columns=["A"]).column("A").to_pylist()
    return frozenset(col)


def _is_element(sym: str) -> bool:
    return sym in ELEMENTS


def _tokenise(formula: str) -> tuple[dict[str, float], bool] | None:
    """element -> total count, and whether any count was written fractionally. None if not fully consumed."""
    s = formula.strip()
    pos, counts, fractional = 0, {}, False
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _TOKEN.match(s, pos)
        if not m or m.end() == pos:
            return None
        sym, num = m.group(1), m.group(2)
        if num == ".":
            return None
        if "." in num:
            fractional = True
        counts[sym] = counts.get(sym, 0.0) + (float(num) if num else 1.0)
        pos = m.end()
    return (counts, fractional) if counts else None


def parse(text: str) -> ParsedComposition:
    raw = (text or "").strip()
    if not raw:
        return _refuse(text or "", "EMPTY_INPUT")

    # ---- explicit sites ("A=Sr, B=Ti") and the formula part, if any
    sites = {m.group(1).upper(): m.group(2) for m in _SITE.finditer(raw)}
    formula_part = _SITE.sub(" ", raw)
    if sites:  # "LaMnO3 (A=La, B=Mn)": brackets that only held the site specification
        formula_part = re.sub(r"\(\s*[,;]?\s*\)?|\)", " ", formula_part) if not re.search(r"\(\s*[A-Z]", formula_part) else formula_part
    formula_part = re.sub(r"\b(with|where|sites?|and)\b|[,;]", " ", formula_part, flags=re.IGNORECASE).strip()
    user_A = user_B = None
    if sites:
        if set(sites) != {"A", "B"}:
            return _refuse(raw, "SITE_SPEC_INVALID", "give both A=... and B=...")
        user_A, user_B = (s[0].upper() + s[1:].lower() for s in (sites["A"], sites["B"]))
        for e in (user_A, user_B):
            if not _is_element(e):
                return _refuse(raw, "UNKNOWN_ELEMENT", e)

    pair = None
    if sites and not formula_part:
        counts, fractional = ({user_A: 1.0, user_B: 1.0, "O": 3.0} if user_A != user_B else {user_A: 2.0, "O": 3.0}), False
        written = [user_A, user_B] if user_A != user_B else [user_A]
    else:
        if "(" in formula_part or ")" in formula_part:
            return _refuse(raw, "FRACTIONAL_OR_DOPED" if "." in formula_part else "UNPARSEABLE", "parentheses are not supported")
        pair = _PAIR.match(formula_part)
        if pair and "O" not in pair.groups() and not sites:
            x, y = pair.groups()
            for e in (x, y):
                if not _is_element(e):
                    return _refuse(raw, "UNKNOWN_ELEMENT", e)
            counts, fractional = ({x: 1.0, y: 1.0, "O": 3.0} if x != y else {x: 2.0, "O": 3.0}), False
            written = list(dict.fromkeys([x, y]))
        else:
            pair = None
            tok = _tokenise(formula_part)
            if tok is None:
                return _refuse(raw, "UNPARSEABLE")
            counts, fractional = tok
            written = [e for e in re.findall(r"[A-Z][a-z]?", formula_part) if e != "O"]
            written = list(dict.fromkeys(written))

    bad = [e for e in counts if not _is_element(e)]
    if bad:
        return _refuse(raw, "UNKNOWN_ELEMENT", ", ".join(bad))
    if fractional or any(abs(v - round(v)) > 1e-9 for v in counts.values()):
        return _refuse(raw, "FRACTIONAL_OR_DOPED")

    anions = sorted(e for e in counts if e in OTHER_ANIONS)
    if "O" not in counts or anions:
        return _refuse(raw, "HALIDE_OR_NON_OXIDE", ", ".join(anions) if anions else "no oxygen")

    cations = {e: int(round(v)) for e, v in counts.items() if e != "O"}
    n_o = int(round(counts["O"]))
    if len(cations) >= 3:
        return _refuse(raw, "DOUBLE_PEROVSKITE" if n_o == 6 else "TOO_MANY_CATIONS", ", ".join(cations))
    if len(cations) == 2:
        if sorted(cations.values()) != [1, 1] or n_o != 3:
            return _refuse(raw, "WRONG_STOICHIOMETRY", "found " + "".join(f"{e}{n if n != 1 else ''}" for e, n in counts.items()))
    elif len(cations) == 1:
        (e, n), = cations.items()
        if n != 2 or n_o != 3:
            return _refuse(raw, "WRONG_STOICHIOMETRY", "a single cation is only valid as A2O3")
    else:
        return _refuse(raw, "WRONG_STOICHIOMETRY")

    outside = sorted(e for e in cations if e not in domain_elements())
    if outside:
        return _refuse(raw, "ELEMENT_OUT_OF_DOMAIN", ", ".join(outside))

    same = len(cations) == 1
    elems = list(cations)
    if sites:
        if sorted([user_A, user_B]) != sorted(elems * 2 if same else elems):
            return _refuse(raw, "SITE_SPEC_MISMATCH", f"formula cations {elems}, sites A={user_A}, B={user_B}")
    ordered = elems if len(elems) == 2 else [elems[0], elems[0]]
    if sites:
        orders = [(user_A, user_B)] if same else [(user_A, user_B), (user_B, user_A)]
    else:
        orders = [(ordered[0], ordered[0])] if same else [(ordered[0], ordered[1]), (ordered[1], ordered[0])]
    orders = sorted(orders)  # canonical: the output must not depend on how the formula was written
    # written order only fixes how the formula is DISPLAYED; it never decides the sites
    shown = (written if len(written) == len(elems) else elems)
    formula = (f"{shown[0]}2O3" if same else f"{shown[0]}{shown[1]}O3")
    return ParsedComposition(
        ok=True, input=raw, elements=shown, composition_key="|".join(sorted(ordered)), formula=formula, same_cation=same,
        ordering_source="user" if sites else "both", user_A=user_A, user_B=user_B, orders=orders,
        input_form="sites" if sites and not formula_part else ("pair" if pair else "formula"))
