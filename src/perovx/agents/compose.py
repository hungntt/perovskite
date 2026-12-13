"""compose: assemble the FinalResponse from a template. Every number is formatted by code from tool output (tools/render.py);
LLM text appears only as the Predictor's number-free note and the explanation sentences (Critic-checked in mode ``multi``)."""
from __future__ import annotations

from pydantic import BaseModel

from perovx.agents.schemas import Explanation
from perovx.runtime import ToolOutputs
from perovx.tools import render


class ResponseItem(BaseModel):
    input: str
    refused: bool
    refusal_code: str | None = None
    refusal_text: str | None = None
    composition_key: str | None = None
    formula: str | None = None
    prediction_kind: str | None = None
    dhf_pred: float | None = None            # tool output, exact
    uncertainty_level: str | None = None
    prediction_block: list[str] = []         # code-formatted lines
    dft_statement: str | None = None
    warnings: list[str] = []
    stability: list[str] = []
    predictor_note: str | None = None
    predictor_note_replaced: bool = False
    explanation: Explanation | None = None
    explanation_prose: str | None = None
    fallback: bool = False
    fallback_reason: str | None = None
    revisions: int = 0
    critic_rounds: list[list[str]] = []
    llm_only_estimate: float | None = None   # llm_only mode: the LLM's own number (never shown as a prediction)


class FinalResponse(BaseModel):
    query: str
    mode: str
    task: str
    out_of_scope: bool
    items: list[ResponseItem]
    comparison: list[str] = []
    text: str
    trace_id: str
    llm_model: str | None = None
    intent_raw: dict | None = None
    intent_final: dict | None = None
    intent_corrections: list[str] = []


OUT_OF_SCOPE_TEXT = ("This system answers questions about the formation enthalpy (ΔHf) of simple ABO3 perovskite oxides built from "
                     "the 73 elements of its training data (Emery & Wolverton 2017). Give a composition such as SrTiO3, an element "
                     "pair such as \"Sr, Ti\", or explicit sites such as \"A=Sr, B=Ti\".")


def refusal_item(tools: ToolOutputs) -> ResponseItem:
    p = tools.parsed
    return ResponseItem(input=p.input, refused=True, refusal_code=p.refusal_code, refusal_text=render.render_refusal(p))


def prediction_item(tools: ToolOutputs, task: str) -> ResponseItem:
    p = tools.prediction
    block = [render.prediction_line(p)] + render.other_order_lines(p)
    return ResponseItem(
        input=tools.parsed.input, refused=False, composition_key=p.composition_key, formula=p.formula, prediction_kind=p.prediction_kind,
        dhf_pred=p.dhf_pred, uncertainty_level=p.uncertainty_level, prediction_block=block, dft_statement=tools.dft.statement_en,
        warnings=render.warning_lines(tools.policy, tools.validation, p), stability=render.stability_lines(tools.policy, tools.dft))


def comparison_lines(items: list[ResponseItem]) -> list[str]:
    ok = [i for i in items if not i.refused and i.dhf_pred is not None]
    if len(ok) < 2:
        return []
    ranked = sorted(ok, key=lambda i: i.dhf_pred)
    s = " < ".join(f"{i.formula} ({render.fmt(i.dhf_pred)} eV/atom)" for i in ranked)
    return [f"Predicted ΔHf, lowest first: {s}. Differences smaller than the model error (MAE about 0.1 eV/atom) are not meaningful."]


def render_text(resp: FinalResponse) -> str:
    if resp.out_of_scope:
        return OUT_OF_SCOPE_TEXT
    L: list[str] = []
    for it in resp.items:
        if L:
            L.append("")
        if it.refused:
            L.append(it.refusal_text)
            continue
        L += [x for x in [f"{it.formula}  (composition {it.composition_key})"] + it.prediction_block + [it.dft_statement]
              + it.stability + it.warnings if x]
        if it.predictor_note:
            L.append(it.predictor_note)
        if it.llm_only_estimate is not None:
            L.append(f"LLM-only estimate (no model, no tools; ablation only): {it.llm_only_estimate} eV/atom")
        if it.explanation is not None:
            head = "Explanation (deterministic fallback from the SHAP values):" if it.fallback else "Explanation:"
            L += ["", head, it.explanation_prose or ""]
            if it.explanation.caveats:
                L += [f"- {c}" for c in it.explanation.caveats]
    if resp.comparison:
        L += [""] + resp.comparison
    return "\n".join(L)
