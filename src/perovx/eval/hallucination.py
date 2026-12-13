"""Hallucination: a sentence is unsupported if any of these hold (plan Phase 7; addendum 4 drops retrieval):
  * a deterministic Critic code fires on it: FEATURE_NOT_IN_EVIDENCE, DIRECTION_MISMATCH, NUMBER_MISMATCH, EVIDENCE_ID_UNKNOWN,
    CAUSAL_LANGUAGE, STABILITY_OVERCLAIM;
  * the evaluation judge (an LLM, prompt ``eval_judge``, separate from the Critic's prompt) finds that a non-SHAP sentence is not
    supported by the evidence pack. Human raters decide in the end.
Reported per explanation: number of sentences, unsupported sentences, and the codes.
"""
from __future__ import annotations

from pydantic import BaseModel

from perovx.agents.critic import deterministic_checks
from perovx.agents.evidence import EvidencePack
from perovx.agents.llm import LLMClient, LLMError, as_messages, to_json
from perovx.agents.prompts import load_prompt
from perovx.agents.schemas import CriticJudgement, Explanation

SENTENCE_CODES = ("FEATURE_NOT_IN_EVIDENCE", "DIRECTION_MISMATCH", "NUMBER_MISMATCH", "EVIDENCE_ID_UNKNOWN", "CAUSAL_LANGUAGE",
                  "STABILITY_OVERCLAIM")


class SentenceVerdict(BaseModel):
    idx: int
    kind: str
    codes: list[str]
    judge_supported: bool | None
    judge_reason: str | None
    unsupported: bool


class HallucinationResult(BaseModel):
    n_sentences: int
    n_unsupported: int
    any_unsupported: bool
    sentences: list[SentenceVerdict]
    judge_error: str | None = None


def evaluate(expl: Explanation, pack: EvidencePack, judge: LLMClient | None, **call) -> tuple[HallucinationResult, list]:
    issues = deterministic_checks(expl, pack)
    by_idx: dict[int, list[str]] = {}
    for i in issues:
        if i.sentence_idx >= 0 and i.code in SENTENCE_CODES:
            by_idx.setdefault(i.sentence_idx, []).append(i.code)
    judged: dict[int, tuple[bool, str]] = {}
    recs, err = [], None
    targets = [(i, s) for i, s in enumerate(expl.sentences) if s.kind != "shap"]
    if judge is not None and targets:
        user = (f"Evidence pack (JSON):\n{pack.to_prompt_json()}\n\nSentences (JSON):\n"
                + to_json([{"sentence_idx": i, "kind": s.kind, "text": s.text, "evidence_ids": s.evidence_ids} for i, s in targets]))
        try:
            out, rec = judge.complete_json(as_messages(load_prompt("eval_judge"), user), CriticJudgement, purpose="eval_judge",
                                           temperature=0.0, seed=0)
            recs.append(rec)
            valid = {i for i, _ in targets}
            judged = {j.sentence_idx: (j.supported, j.reason) for j in out.judgements if j.sentence_idx in valid}
        except LLMError as e:
            err = str(e)[:200]
    sents = []
    for i, s in enumerate(expl.sentences):
        codes = sorted(set(by_idx.get(i, [])))
        sup, why = judged.get(i, (None, None))
        sents.append(SentenceVerdict(idx=i, kind=s.kind, codes=codes, judge_supported=sup, judge_reason=why,
                                     unsupported=bool(codes) or sup is False))
    n_un = sum(s.unsupported for s in sents)
    return HallucinationResult(n_sentences=len(sents), n_unsupported=n_un, any_unsupported=n_un > 0, sentences=sents,
                               judge_error=err), recs
