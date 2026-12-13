"""Explainer -> Critic -> (revise, at most max_revisions) -> pass | deterministic fallback. Shared by the graph and Phase 6a."""
from __future__ import annotations

from pydantic import BaseModel

from perovx.agents import critic as critic_mod
from perovx.agents.evidence import EvidencePack
from perovx.agents.explainer import explain
from perovx.agents.fallback import fallback_explanation
from perovx.agents.llm import LLMClient, LLMError
from perovx.agents.schemas import CriticIssue, Explanation
from perovx.config import agents_config
from perovx.runtime import ToolOutputs


class Round(BaseModel):
    round: int
    codes: list[str]
    issues: list[CriticIssue]


class ExplainOutcome(BaseModel):
    explanation: Explanation
    first_draft: Explanation | None
    fallback: bool
    fallback_reason: str | None
    revisions: int
    rounds: list[Round]
    llm_error: str | None = None


def run(tools: ToolOutputs, pack: EvidencePack, question: str, llm: LLMClient, use_critic: bool = True,
        critic_llm: bool = True, max_revisions: int | None = None, **call) -> tuple[ExplainOutcome, list]:
    """``use_critic=False`` is the multi_nocritic ablation: the first draft goes straight out (no revision, no fallback),
    unless the LLM fails to return valid JSON, in which case the fallback is used and recorded."""
    max_rev = agents_config().max_revisions if max_revisions is None else max_revisions
    recs, rounds = [], []
    try:
        expl, rec = explain(pack, question, llm, **call)
        recs.append(rec)
    except LLMError as e:
        fb = fallback_explanation(tools, pack)
        return ExplainOutcome(explanation=fb, first_draft=None, fallback=True, fallback_reason="llm_error", revisions=0, rounds=[],
                              llm_error=str(e)[:300]), recs
    first = expl
    if not use_critic:
        return ExplainOutcome(explanation=expl, first_draft=first, fallback=False, fallback_reason=None, revisions=0, rounds=[]), recs
    for r in range(max_rev + 1):
        report, crecs = critic_mod.review(expl, pack, llm, use_llm=critic_llm, **call)
        recs += crecs
        rounds.append(Round(round=r, codes=[i.code for i in report.issues], issues=report.issues))
        if report.verdict == "pass":
            return ExplainOutcome(explanation=expl, first_draft=first, fallback=False, fallback_reason=None, revisions=r,
                                  rounds=rounds), recs
        if r == max_rev:
            break
        try:
            expl, rec = explain(pack, question, llm, previous=expl, issues=report.issues, **call)
            recs.append(rec)
        except LLMError as e:
            fb = fallback_explanation(tools, pack)
            return ExplainOutcome(explanation=fb, first_draft=first, fallback=True, fallback_reason="llm_error", revisions=r + 1,
                                  rounds=rounds, llm_error=str(e)[:300]), recs
    fb = fallback_explanation(tools, pack)
    return ExplainOutcome(explanation=fb, first_draft=first, fallback=True, fallback_reason="critic_failed", revisions=max_rev,
                          rounds=rounds), recs
