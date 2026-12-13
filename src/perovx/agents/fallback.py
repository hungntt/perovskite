"""Deterministic fallback explanation: the top-3 SHAP items as sentences (the same text as `perovx predict` uses, from
`tools/render.py`), plus the warnings and the stability caveat. Used when the Critic still finds problems after the allowed
revisions, or when the LLM fails. Marked ``fallback=True`` in the response."""
from __future__ import annotations

from perovx.agents.evidence import EvidencePack
from perovx.agents.schemas import DirectionTag, Explanation, ExplanationSentence
from perovx.runtime import ToolOutputs
from perovx.tools.policy import STABILITY_NOTE
from perovx.tools.render import shap_sentences


def fallback_explanation(tools: ToolOutputs, pack: EvidencePack, k: int = 3) -> Explanation:
    texts = shap_sentences(tools.evidence, k=k)
    sents = [ExplanationSentence(text=t, kind="shap", feature_ids=[it.feature_id],
                                 directions=[DirectionTag(feature_id=it.feature_id, direction=it.direction)],
                                 evidence_ids=[f"shap:{it.feature_id}"])
             for t, it in zip(texts, tools.evidence.shap_top[:k])]
    caveats = [w.text for w in pack.warnings]
    if pack.user_asked_about_stability:
        caveats.append(STABILITY_NOTE)
    return Explanation(sentences=sents, caveats=caveats)
