"""Orchestrator: deterministic candidate extraction, LLM intent + tool plan (JSON), code validation of both.

1. A regex pulls formula candidates out of the query (formulas, explicit A=/B= site specifications, element pairs).
2. The LLM returns ``Intent`` (task, formulas copied from the candidates, a tool plan chosen from the allowed tool names,
   whether stability is asked about). This is model-chosen tool use without native API tool calls.
3. Code checks every formula against the candidates (else falls back to the candidates), completes and orders the tool plan
   for the task, and runs it. The LLM never parses a formula or assigns a site.
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from perovx.agents.llm import LLMClient, LLMError, as_messages, to_json
from perovx.agents.prompts import load_prompt
from perovx.agents.schemas import TOOL_ORDER, Intent
from perovx.config import agents_config
from perovx.tools.formula import ELEMENTS
from perovx.tools.policy import asks_about_stability

REQUIRED_TOOLS = {
    "predict": ("parse_formula", "validate", "predict", "lookup_dft"),
    "lookup": ("parse_formula", "validate", "predict", "lookup_dft"),
    "explain": ("parse_formula", "validate", "predict", "lookup_dft", "shap_explain"),
    "compare": ("parse_formula", "validate", "predict", "lookup_dft", "shap_explain"),
    "out_of_scope": (),
}
# Words that put a query with a formula in scope (ΔHf, its explanation or comparison, the DFT value, stability).
# Without them an LLM "out_of_scope" stands, so "What is the band gap of SrTiO3?" is not answered with a ΔHf.
_IN_SCOPE = re.compile(r"enthalp|formation|energ|δh|Δh|dhf|\bstab|predict|explain|\bwhy\b|compar|\bdft\b|factor|feature|"
                       r"contribut|negative|positive|lower|higher|\bvs\.?\b|versus|what about|how about|look ?up|\bvalue|data|emery|wolverton",
                       re.IGNORECASE)


def in_scope_wording(query: str, cands: list[str]) -> bool:
    """True if the query talks about ΔHf-related things, or is little more than the formula(s) themselves."""
    if _IN_SCOPE.search(query) or asks_about_stability(query):
        return True
    rest = query
    for c in cands:
        rest = rest.replace(c, " ")
    return len(re.findall(r"[A-Za-z]{3,}", rest)) <= 1


_SITES = re.compile(r"\bA\s*(?:-?\s*site)?\s*[:=]\s*[A-Z][a-z]?\s*[,;]?\s*(?:and\s+)?B\s*(?:-?\s*site)?\s*[:=]\s*[A-Z][a-z]?\b")
_FORMULA = re.compile(r"(?<![A-Za-z])(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?){2,6}(?![A-Za-z])")
_PAIR = re.compile(r"(?<![A-Za-z])([A-Z][a-z]?)\s*(?:,|/|–|-|\band\b)\s*([A-Z][a-z]?)(?![A-Za-z])")
_STOP = {"ABO3", "DFT", "SHAP", "ML", "AB", "BA", "ABX3", "GGA", "OQMD", "XAI", "LLM", "CN", "XII", "VI"}
_PAIR_STOP = {"I", "In", "As", "At", "Be", "No", "He", "Am", "Is", "It", "So", "Hi", "Ho", "Pa", "B", "C", "N", "O", "S", "H", "F", "P",
              "K", "V", "W", "U", "Y"}


def candidates(text: str) -> list[str]:
    """Formula candidates in the query, in order of appearance (exact substrings)."""
    found: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []
    for m in _SITES.finditer(text):
        found.append((m.start(), m.group(0)))
        taken.append(m.span())
    for m in _FORMULA.finditer(text):
        tok = m.group(0)
        if tok in _STOP or any(s <= m.start() < e for s, e in taken):
            continue
        elems = re.findall(r"[A-Z][a-z]?", tok)
        if not (any(ch.isdigit() for ch in tok) or "O" in elems):
            continue
        if not all(e in ELEMENTS or e in ("A", "B", "X") for e in elems) and not any(ch.isdigit() for ch in tok):
            continue
        found.append((m.start(), tok))
        taken.append(m.span())
    for m in _PAIR.finditer(text):
        a, b = m.groups()
        if any(s <= m.start() < e for s, e in taken) or a in _PAIR_STOP or b in _PAIR_STOP:
            continue
        if a in ELEMENTS and b in ELEMENTS:
            found.append((m.start(), m.group(0)))
            taken.append(m.span())
    found.sort()
    # "LaMnO3 with A=La, B=Mn": a formula followed by its site specification is ONE candidate (the parser reads both)
    merged: list[tuple[int, str]] = []
    for start, tok in found:
        if merged and _SITES.fullmatch(tok):
            pstart, ptok = merged[-1]
            gap = text[pstart + len(ptok): start]
            if not _SITES.fullmatch(ptok) and re.fullmatch(r"\s*(?:with|where|,|;|:|\()?\s*(?:sites?\s*)?", gap, re.IGNORECASE):
                merged[-1] = (pstart, text[pstart: start + len(tok)])
                continue
        merged.append((start, tok))
    return [t for _, t in merged]


class IntentResult(BaseModel):
    raw: Intent | None                 # what the LLM returned (for intent accuracy)
    final: Intent                      # after code validation (what the system ran)
    candidates: list[str]
    corrections: list[str]             # what code changed and why
    llm_error: str | None = None


def validate_intent(intent: Intent, cands: list[str], query: str) -> tuple[Intent, list[str]]:
    corr = []
    cfg = agents_config()
    forms = [f for f in intent.formulas if f in cands or (f and f in query)]
    if len(forms) != len(intent.formulas):
        corr.append(f"dropped formulas not in the query: {[f for f in intent.formulas if f not in forms]}")
    task = intent.task
    if task != "out_of_scope" and not forms and cands:
        forms = cands[: (cfg.compare_max if task == "compare" else 1)]
        corr.append("no valid formula from the LLM: used the regex candidates")
    if task == "out_of_scope" and cands and in_scope_wording(query, cands):
        task = "predict" if len(cands) == 1 else "compare"
        forms = cands[: cfg.compare_max]
        corr.append("out_of_scope overridden: the query asks about ΔHf of formula candidates, which the parser must judge")
    if task != "out_of_scope" and not forms:
        task = "out_of_scope"
        corr.append("no formula in the query: out_of_scope")
    if task == "compare" and len(forms) < 2:
        task = "explain"
        corr.append("compare with one formula: explain")
    if task in ("predict", "explain", "lookup") and len(forms) > 1:
        task = "compare"
        corr.append("several formulas: compare")
    forms = list(dict.fromkeys(forms))[: cfg.compare_max]
    need = REQUIRED_TOOLS[task]
    plan = [t for t in TOOL_ORDER if t in set(intent.tool_plan) | set(need)]
    if task != "out_of_scope" and set(plan) != set(intent.tool_plan):
        added = sorted(set(need) - set(intent.tool_plan))
        if added:
            corr.append(f"tool plan completed with {added}")
    if task == "out_of_scope":
        plan, forms = [], []
    stab = intent.asks_about_stability or asks_about_stability(query)
    return Intent(task=task, formulas=forms, tool_plan=plan, asks_about_stability=stab), corr


def heuristic_intent(query: str, cands: list[str]) -> Intent:
    """Deterministic intent (used by the single-agent mode and when the LLM fails)."""
    q = query.lower()
    if not cands:
        task = "out_of_scope"
    elif len(cands) > 1:
        task = "compare"
    elif re.search(r"\bwhy\b|explain|factor|feature|contribut|what makes|reason", q):
        task = "explain"
    elif re.search(r"\bdft\b|dataset|database|look ?up", q):
        task = "lookup"
    else:
        task = "predict"
    return Intent(task=task, formulas=cands[: agents_config().compare_max] if cands else [], tool_plan=list(REQUIRED_TOOLS[task]),
                  asks_about_stability=asks_about_stability(query))


def orchestrate(query: str, llm: LLMClient, **call) -> tuple[IntentResult, list]:
    cands = candidates(query)
    user = to_json({"query": query, "formula_candidates": cands, "allowed_tools": list(TOOL_ORDER)})
    try:
        raw, rec = llm.complete_json(as_messages(load_prompt("orchestrator"), user), Intent, purpose="orchestrator", **call)
    except LLMError as e:
        final, corr = validate_intent(heuristic_intent(query, cands), cands, query)
        return IntentResult(raw=None, final=final, candidates=cands, corrections=["LLM failed: heuristic intent"] + corr,
                            llm_error=str(e)[:300]), []
    final, corr = validate_intent(raw, cands, query)
    return IntentResult(raw=raw, final=final, candidates=cands, corrections=corr), [rec]
