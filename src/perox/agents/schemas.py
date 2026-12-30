"""Pydantic schemas: what the LLM must return (structured outputs) and what the system passes around.

LLM-facing schemas obey the strict-output rules (tested): closed objects, every field required, no ``dict[str, ...]`` fields
(mappings are lists of {key, value} objects), no numeric or length bounds.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Direction = Literal["raises", "lowers"]
Task = Literal["predict", "explain", "compare", "lookup", "out_of_scope"]
ToolName = Literal["parse_formula", "validate", "predict", "lookup_dft", "shap_explain"]
SentenceKind = Literal["shap", "descriptor", "dft", "context"]

TOOL_ORDER: tuple[str, ...] = ("parse_formula", "validate", "predict", "lookup_dft", "shap_explain")


# ---------------------------------------------------------------------------------------------- Orchestrator
class Intent(BaseModel):
    """The Orchestrator's reading of the query. ``formulas`` must be copied from the candidate list; ``tool_plan`` lists the
    tools to run, chosen from the allowed names (code validates and completes the plan, then runs it)."""
    task: Task
    formulas: list[str]
    tool_plan: list[ToolName]
    asks_about_stability: bool


# ---------------------------------------------------------------------------------------------- Predictor
class PredictorNote(BaseModel):
    """One or two sentences on the result and its warnings. Numbers are not allowed here: code states every number."""
    note: str


# ---------------------------------------------------------------------------------------------- Explainer
class DirectionTag(BaseModel):
    feature_id: str
    direction: Direction


class ExplanationSentence(BaseModel):
    text: str
    kind: SentenceKind
    feature_ids: list[str]
    directions: list[DirectionTag]
    evidence_ids: list[str]


class Explanation(BaseModel):
    sentences: list[ExplanationSentence]
    caveats: list[str]

    def prose(self) -> str:
        return " ".join(s.text.strip() for s in self.sentences)


# ---------------------------------------------------------------------------------------------- Critic (LLM review part)
class JudgedSentence(BaseModel):
    sentence_idx: int
    supported: bool
    reason: str


class CriticJudgement(BaseModel):
    """LLM review of context sentences against the glossary entries they cite."""
    judgements: list[JudgedSentence]


class CriticIssue(BaseModel):
    sentence_idx: int          # -1 = a caveat (see caveat_idx) or the explanation as a whole
    code: str
    message: str
    caveat_idx: int = -1       # position in ``caveats``; -1 = not about one caveat


class CriticReport(BaseModel):
    verdict: Literal["pass", "revise", "reject"]
    issues: list[CriticIssue]


# ---------------------------------------------------------------------------------------------- revision (LLM edits, code applies)
class SentenceEdit(BaseModel):
    sentence_idx: int
    replacement: list[ExplanationSentence]     # empty = delete the sentence


class CaveatEdit(BaseModel):
    caveat_idx: int
    replacement: list[str]                     # empty = delete the caveat


class Revision(BaseModel):
    """Edits to a draft. Code applies only the edits of parts the Critic flagged, so accepted text stays word for word."""
    sentence_edits: list[SentenceEdit]
    caveat_edits: list[CaveatEdit]
    new_sentences: list[ExplanationSentence]
    new_caveats: list[str]


# ---------------------------------------------------------------------------------------------- llm_only ablation
class LLMOnlyAnswer(BaseModel):
    """No tools: the model states its own estimate and explanation (measures what grounding buys)."""
    dhf_estimate_ev_per_atom: float
    sentences: list[ExplanationSentence]
    caveats: list[str]
