"""llm_only ablation: no tools, no model, no evidence. The LLM estimates ΔHf and explains on its own.

The formula is still parsed deterministically, only to refuse unsupported input and to key the evaluation; the estimate is
reported as the LLM's own number, never as a prediction of the system.
"""
from __future__ import annotations

from perovx.agents.compose import FinalResponse, ResponseItem, render_text
from perovx.agents.llm import LLMClient, LLMError, as_messages
from perovx.agents.orchestrator import candidates, heuristic_intent
from perovx.agents.prompts import load_prompt
from perovx.agents.schemas import Explanation, LLMOnlyAnswer
from perovx.tools import formula
from perovx.tools.render import render_refusal


def answer(query: str, llm: LLMClient, trace_id: str = "", **call) -> tuple[FinalResponse, list]:
    cands = candidates(query)
    intent = heuristic_intent(query, cands)
    items, recs = [], []
    for f in intent.formulas:
        p = formula.parse(f)
        if not p.ok:
            items.append(ResponseItem(input=f, refused=True, refusal_code=p.refusal_code, refusal_text=render_refusal(p)))
            continue
        item = ResponseItem(input=f, refused=False, composition_key=p.composition_key, formula=p.formula, prediction_kind="llm_only")
        try:
            out, r = llm.complete_json(as_messages(load_prompt("llm_only"), f"Question: {query}\nComposition: {p.formula}"),
                                       LLMOnlyAnswer, purpose="llm_only", trace_id=trace_id, **call)
            recs.append(r)
            item.llm_only_estimate = out.dhf_estimate_ev_per_atom
            item.explanation = Explanation(sentences=out.sentences, caveats=out.caveats)
            item.explanation_prose = item.explanation.prose()
        except LLMError as e:
            item.fallback, item.fallback_reason = True, f"llm_error: {str(e)[:100]}"
        items.append(item)
    resp = FinalResponse(query=query, mode="llm_only", task=intent.task, out_of_scope=intent.task == "out_of_scope", items=items,
                         text="", trace_id=trace_id, llm_model=llm.model, intent_final=intent.model_dump())
    resp.text = render_text(resp)
    return resp, recs
