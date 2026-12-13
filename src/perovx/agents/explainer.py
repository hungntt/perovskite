"""Explainer: the LLM writes sentence-tagged prose from the evidence pack only (no retrieval; SHAP + glossary)."""
from __future__ import annotations

from perovx.agents.evidence import EvidencePack
from perovx.agents.llm import LLMClient, as_messages, to_json
from perovx.agents.prompts import load_prompt
from perovx.agents.schemas import CriticIssue, Explanation


def user_message(pack: EvidencePack, question: str) -> str:
    q = question.strip() or f"Explain the predicted formation enthalpy of {pack.composition}."
    return f"User question: {q}\n\nEvidence pack (JSON):\n{pack.to_prompt_json()}"


def revision_message(previous: Explanation, issues: list[CriticIssue]) -> str:
    lines = [f"- sentence {i.sentence_idx if i.sentence_idx >= 0 else '(whole explanation)'}: {i.code}: {i.message}" for i in issues]
    return ("The Critic found these problems in your explanation:\n" + "\n".join(lines) +
            "\n\nYour previous explanation (JSON):\n" + to_json(previous) +
            "\n\nReturn the full corrected explanation as JSON. Fix every problem and follow all the rules.")


def explain(pack: EvidencePack, question: str, llm: LLMClient, previous: Explanation | None = None,
            issues: list[CriticIssue] | None = None, **call) -> tuple[Explanation, object]:
    msgs = as_messages(load_prompt("explainer"), user_message(pack, question))
    if previous is not None and issues:
        msgs += [{"role": "assistant", "content": to_json(previous)}, {"role": "user", "content": revision_message(previous, issues)}]
    return llm.complete_json(msgs, Explanation, purpose="explainer" if previous is None else "explainer_revision", **call)
