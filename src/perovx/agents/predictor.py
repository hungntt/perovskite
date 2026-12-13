"""Predictor agent: the tools produce the prediction; the LLM writes one or two framing sentences without any number.

If the note contains a number, causal wording or a stability claim, it is replaced by a deterministic note (and the event is
recorded), so code states every number.
"""
from __future__ import annotations

from perovx.agents.llm import LLMClient, LLMError, as_messages, to_json
from perovx.agents.prompts import load_prompt
from perovx.agents.prose import lexicon_hits, numbers_in_prose
from perovx.agents.schemas import PredictorNote
from perovx.config import agents_config
from perovx.runtime import ToolOutputs
from perovx.tools.render import prediction_kind_text


def deterministic_note(tools: ToolOutputs) -> str:
    p = tools.prediction
    ref = "A DFT reference value is shown next to it." if tools.dft.in_dataset else "The dataset has no DFT value for this composition."
    return f"This prediction was {prediction_kind_text(p)}. {ref} The uncertainty level is {p.uncertainty_level} (relative)."


def note(tools: ToolOutputs, llm: LLMClient, **call) -> tuple[str, bool, list]:
    """(note, replaced_by_code, call records)."""
    p = tools.prediction
    facts = {"composition": p.formula, "prediction_kind": prediction_kind_text(p), "uncertainty_level": p.uncertainty_level,
             "dft_reference_available": bool(tools.dft.in_dataset), "warnings": [m.en for m in tools.policy.messages],
             "order_chosen_by": p.chosen_by}
    try:
        out, rec = llm.complete_json(as_messages(load_prompt("predictor"), to_json(facts)), PredictorNote, purpose="predictor", **call)
    except LLMError:
        return deterministic_note(tools), True, []
    cfg = agents_config()
    bad = numbers_in_prose(out.note) or lexicon_hits(out.note, cfg.causal_lexicon) or lexicon_hits(out.note, cfg.stability_lexicon)
    if bad or not out.note.strip():
        return deterministic_note(tools), True, [rec]
    return out.note.strip(), False, [rec]
