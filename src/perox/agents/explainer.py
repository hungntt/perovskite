"""Explainer: the LLM writes sentence-tagged prose from the evidence pack only (no retrieval; SHAP + glossary).
A revision returns edits (schema ``Revision``) that code applies to the flagged parts only."""
from __future__ import annotations

from perox.agents.evidence import EvidencePack
from perox.agents.llm import LLMClient, as_messages, to_json
from perox.agents.prompts import load_prompt
from perox.agents.schemas import CriticIssue, Explanation, Revision


def user_message(pack: EvidencePack, question: str) -> str:
    q = question.strip() or f"Explain the predicted formation enthalpy of {pack.composition}."
    return f"User question: {q}\n\nEvidence pack (JSON):\n{pack.to_prompt_json()}"


WHOLE_TEXT_NEEDS_SENTENCE = ("TOP3_COVERAGE", "CHEM_CONFLICT_UNFLAGGED")
EDIT_FORMAT = """Return only the changes, as a JSON object:
- "sentence_edits": one {"sentence_idx", "replacement"} per sentence to change. "replacement" is a list of sentence objects in the format of the explanation; an empty list deletes the sentence. Keep the correct parts of the sentence, its numbers and its direction wording ("raises the predicted ΔHf" or "lowers the predicted ΔHf"), and remove or correct only the problem.
- "caveat_edits": one {"caveat_idx", "replacement"} per caveat to change, with a list of strings.
- "new_sentences" and "new_caveats": only for something that is missing.
Use empty lists where nothing changes. Indices start at 0. Everything you do not list stays as it is."""


def _where(i: CriticIssue) -> str:
    return f"sentence {i.sentence_idx}" if i.sentence_idx >= 0 else (f"caveat {i.caveat_idx}" if i.caveat_idx >= 0 else "whole explanation")


def revision_message(previous: Explanation, issues: list[CriticIssue]) -> str:
    lines = []
    for i in issues:
        text = previous.sentences[i.sentence_idx].text if i.sentence_idx >= 0 else (previous.caveats[i.caveat_idx] if i.caveat_idx >= 0 else "")
        lines.append(f"- {_where(i)}: {i.code}: {i.message}" + (f'\n  text: "{text}"' if text else ""))
    return "The Critic found these problems in your explanation:\n" + "\n".join(lines) + "\n\nFix only these. " + EDIT_FORMAT


def apply_revision(previous: Explanation, rev: Revision, issues: list[CriticIssue] | None) -> Explanation:
    """Apply the edits. With ``issues``, only flagged sentences and caveats can change, a sentence can be added only when one is
    missing, and a caveat only when a warning is missing; everything else stays word for word. ``None`` = no restriction."""
    free = issues is None
    s_ok = {i.sentence_idx for i in issues or []}
    c_ok = {i.caveat_idx for i in issues or [] if i.sentence_idx < 0}
    codes = {i.code for i in issues or [] if i.sentence_idx < 0 and i.caveat_idx < 0}
    # adding a missing SHAP sentence may instead mean rewording one that names the feature unclearly
    reword = "TOP3_COVERAGE" in codes
    se = {e.sentence_idx: e.replacement for e in rev.sentence_edits
          if free or e.sentence_idx in s_ok or (reword and 0 <= e.sentence_idx < len(previous.sentences)
                                                and previous.sentences[e.sentence_idx].kind == "shap" and e.replacement)}
    ce = {e.caveat_idx: e.replacement for e in rev.caveat_edits if free or e.caveat_idx in c_ok}
    sents = [n for i, s in enumerate(previous.sentences) for n in se.get(i, [s])]
    cavs = [n for i, c in enumerate(previous.caveats) for n in ce.get(i, [c])]
    if free or codes & set(WHOLE_TEXT_NEEDS_SENTENCE):
        sents += rev.new_sentences
    if free or "MISSING_OOD_WARNING" in codes:
        cavs += rev.new_caveats
    return Explanation(sentences=sents, caveats=cavs)


def revise(messages: list[dict], previous: Explanation, issues: list[CriticIssue], llm: LLMClient, purpose: str = "explainer_revision",
           **call) -> tuple[Explanation, object]:
    """``messages`` = the system and user messages that produced ``previous``."""
    msgs = messages + [{"role": "assistant", "content": to_json(previous)}, {"role": "user", "content": revision_message(previous, issues)}]
    rev, rec = llm.complete_json(msgs, Revision, purpose=purpose, **call)
    return apply_revision(previous, rev, issues), rec


def explain(pack: EvidencePack, question: str, llm: LLMClient, previous: Explanation | None = None,
            issues: list[CriticIssue] | None = None, **call) -> tuple[Explanation, object]:
    msgs = as_messages(load_prompt("explainer"), user_message(pack, question))
    if previous is not None and issues:
        return revise(msgs, previous, issues, llm, **call)
    return llm.complete_json(msgs, Explanation, purpose="explainer", **call)
