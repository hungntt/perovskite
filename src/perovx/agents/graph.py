"""LangGraph wiring of the four agents (Orchestrator, Predictor, Explainer, Critic) around the deterministic tools.

    START -> orchestrator_intent -> parse_validate --(out of scope / all refused)--> compose_refusal -> END
                                          '--ok--> predictor --(predict | lookup)--> compose -> END
                                                       '--(explain | compare)--> explainer -> critic --pass--> compose -> END
                                                                                     ^          '--revise (n < 2)--'
                                                                                     '-- still failing --> fallback -> compose

Modes (same tools, evidence and LLM):
    multi            the full graph
    multi_nocritic   explainer -> compose (no revision, no fallback except when the LLM returns no valid JSON)
    single           deterministic intent and tools, then ONE LLM call per composition with a generic prompt (no roles, no Critic)
    llm_only         no tools at all: the LLM estimates and explains on its own (ablation; see llm_only.py)
"""
from __future__ import annotations

import uuid
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from perovx.agents import critic as critic_mod
from perovx.agents import predictor as predictor_mod
from perovx.agents.compose import FinalResponse, ResponseItem, comparison_lines, prediction_item, refusal_item, render_text
from perovx.agents.evidence import build_pack
from perovx.agents.explainer import explain
from perovx.agents.fallback import fallback_explanation
from perovx.agents.llm import LLMClient, LLMError, as_messages
from perovx.agents.orchestrator import IntentResult, candidates, heuristic_intent, orchestrate, validate_intent
from perovx.agents.prompts import load_prompt
from perovx.agents.schemas import Explanation
from perovx.config import agents_config
from perovx.runtime import SystemContext, default_context

MODES = ("multi", "multi_nocritic", "single", "llm_only")


class State(TypedDict, total=False):
    query: str
    mode: str
    variant: str | None
    call: dict
    trace_id: str
    intent: IntentResult
    tools: list
    items: list
    packs: dict
    drafts: dict
    issues: dict
    rounds: dict
    revisions: dict
    pending: list
    failed: list
    records: list
    response: FinalResponse


class Agents:
    """Holds the shared context and LLM client; builds one compiled graph per mode."""

    def __init__(self, ctx: SystemContext | None = None, llm: LLMClient | None = None):
        self.ctx = ctx or default_context()
        self.llm = llm or LLMClient()
        self._graphs: dict[str, Any] = {}

    # ------------------------------------------------------------------ nodes
    def orchestrator_intent(self, s: State) -> dict:
        if s["mode"] == "single":
            cands = candidates(s["query"])
            final, corr = validate_intent(heuristic_intent(s["query"], cands), cands, s["query"])
            return {"intent": IntentResult(raw=None, final=final, candidates=cands, corrections=["single mode: deterministic intent"] + corr),
                    "records": []}
        res, recs = orchestrate(s["query"], self.llm, trace_id=s["trace_id"], **s["call"])
        return {"intent": res, "records": recs}

    def parse_validate(self, s: State) -> dict:
        it = s["intent"].final
        explain_needed = "shap_explain" in it.tool_plan
        q = s["query"] if it.asks_about_stability else ""
        if it.asks_about_stability and "stab" not in q.lower():
            q += " stability"
        tools = [self.ctx.run_tools(f, question=q, variant=s.get("variant"), explain=explain_needed) for f in it.formulas]
        return {"tools": tools}

    def route_after_parse(self, s: State) -> str:
        if s["intent"].final.task == "out_of_scope" or all(t.refused for t in s["tools"]):
            return "compose_refusal"
        return "predictor"

    def predictor(self, s: State) -> dict:
        items, recs = [], list(s.get("records", []))
        for t in s["tools"]:
            if t.refused:
                items.append(refusal_item(t))
                continue
            item = prediction_item(t, s["intent"].final.task)
            if s["mode"] in ("multi", "multi_nocritic"):
                item.predictor_note, item.predictor_note_replaced, r = predictor_mod.note(t, self.llm, trace_id=s["trace_id"], **s["call"])
                recs += r
            items.append(item)
        packs = {i: build_pack(t, s["query"]) for i, t in enumerate(s["tools"]) if not t.refused and t.evidence is not None}
        return {"items": items, "packs": packs, "records": recs, "pending": sorted(packs), "drafts": {}, "issues": {},
                "rounds": {i: [] for i in packs}, "revisions": {i: 0 for i in packs}, "failed": []}

    def route_after_predictor(self, s: State) -> str:
        if s["intent"].final.task in ("predict", "lookup") or not s["packs"]:
            return "compose"
        return "single_agent" if s["mode"] == "single" else "explainer"

    def explainer(self, s: State) -> dict:
        drafts, recs, failed = dict(s["drafts"]), list(s["records"]), list(s["failed"])
        pending = []
        for i in s["pending"]:
            prev = drafts.get(i)
            try:
                e, r = explain(s["packs"][i], s["query"], self.llm, previous=prev, issues=s["issues"].get(i) if prev else None,
                               trace_id=s["trace_id"], **s["call"])
                recs.append(r)
                drafts[i] = e
                pending.append(i)
            except LLMError:
                failed.append(i)
        return {"drafts": drafts, "records": recs, "pending": pending, "failed": failed}

    def route_after_explainer(self, s: State) -> str:
        if s["mode"] == "multi_nocritic":
            return "fallback" if s["failed"] else "compose"
        return "critic" if s["pending"] else ("fallback" if s["failed"] else "compose")

    def critic(self, s: State) -> dict:
        issues, rounds, revisions = dict(s["issues"]), {k: list(v) for k, v in s["rounds"].items()}, dict(s["revisions"])
        recs, failed, pending = list(s["records"]), list(s["failed"]), []
        max_rev = agents_config().max_revisions
        for i in s["pending"]:
            rep, r = critic_mod.review(s["drafts"][i], s["packs"][i], self.llm, trace_id=s["trace_id"], **s["call"])
            recs += r
            rounds[i].append([x.code for x in rep.issues])
            if rep.verdict == "pass":
                issues[i] = []
            elif revisions[i] < max_rev:
                issues[i] = rep.issues
                revisions[i] += 1
                pending.append(i)
            else:
                issues[i] = rep.issues
                failed.append(i)
        return {"issues": issues, "rounds": rounds, "revisions": revisions, "records": recs, "failed": failed, "pending": pending}

    def route_after_critic(self, s: State) -> str:
        if s["pending"]:
            return "explainer"
        return "fallback" if s["failed"] else "compose"

    def fallback(self, s: State) -> dict:
        drafts = dict(s["drafts"])
        for i in s["failed"]:
            drafts[i] = fallback_explanation(s["tools"][i], s["packs"][i])
        return {"drafts": drafts}

    def single_agent(self, s: State) -> dict:
        drafts, recs, failed = {}, list(s["records"]), []
        for i, pack in s["packs"].items():
            user = f"User question: {s['query']}\n\nEvidence pack (JSON):\n{pack.to_prompt_json()}"
            try:
                e, r = self.llm.complete_json(as_messages(load_prompt("single_agent"), user), Explanation, purpose="single_agent",
                                              trace_id=s["trace_id"], **s["call"])
                recs.append(r)
                drafts[i] = e
            except LLMError:
                failed.append(i)
                drafts[i] = fallback_explanation(s["tools"][i], pack)
        return {"drafts": drafts, "records": recs, "failed": failed}

    def compose(self, s: State) -> dict:
        items: list[ResponseItem] = [i.model_copy() for i in s["items"]]
        for i, e in s.get("drafts", {}).items():
            items[i].explanation = e
            items[i].explanation_prose = e.prose()
            items[i].fallback = i in s.get("failed", [])
            items[i].fallback_reason = ("critic_failed" if s.get("rounds", {}).get(i) and s["mode"] == "multi" else "llm_error") \
                if items[i].fallback else None
            items[i].revisions = s.get("revisions", {}).get(i, 0)
            items[i].critic_rounds = s.get("rounds", {}).get(i, [])
        return {"response": self._response(s, items, out_of_scope=False)}

    def compose_refusal(self, s: State) -> dict:
        oos = s["intent"].final.task == "out_of_scope"
        items = [] if oos else [refusal_item(t) for t in s["tools"]]
        return {"response": self._response(s, items, out_of_scope=oos)}

    def _response(self, s: State, items: list[ResponseItem], out_of_scope: bool) -> FinalResponse:
        it = s["intent"]
        resp = FinalResponse(query=s["query"], mode=s["mode"], task=it.final.task, out_of_scope=out_of_scope, items=items,
                             comparison=comparison_lines(items) if it.final.task == "compare" else [], text="",
                             trace_id=s["trace_id"], llm_model=self.llm.model,
                             intent_raw=it.raw.model_dump() if it.raw else None, intent_final=it.final.model_dump(),
                             intent_corrections=it.corrections)
        resp.text = render_text(resp)
        return resp

    # ------------------------------------------------------------------ graph
    def graph(self, mode: str):
        if mode not in self._graphs:
            g = StateGraph(State)
            for name in ("orchestrator_intent", "parse_validate", "predictor", "explainer", "critic", "fallback", "single_agent",
                         "compose", "compose_refusal"):
                g.add_node(name, getattr(self, name))
            g.add_edge(START, "orchestrator_intent")
            g.add_edge("orchestrator_intent", "parse_validate")
            g.add_conditional_edges("parse_validate", self.route_after_parse, ["compose_refusal", "predictor"])
            g.add_conditional_edges("predictor", self.route_after_predictor, ["compose", "explainer", "single_agent"])
            g.add_conditional_edges("explainer", self.route_after_explainer, ["critic", "compose", "fallback"])
            g.add_conditional_edges("critic", self.route_after_critic, ["explainer", "fallback", "compose"])
            g.add_edge("fallback", "compose")
            g.add_edge("single_agent", "compose")
            g.add_edge("compose", END)
            g.add_edge("compose_refusal", END)
            self._graphs[mode] = g.compile()
        return self._graphs[mode]

    def ask(self, query: str, mode: str = "multi", variant: str | None = None, **call) -> tuple[FinalResponse, list]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        trace_id = uuid.uuid4().hex[:12]
        if mode == "llm_only":
            from perovx.agents.llm_only import answer

            return answer(query, self.llm, trace_id=trace_id, **call)
        state = self.graph(mode).invoke({"query": query, "mode": mode, "variant": variant, "call": call, "trace_id": trace_id,
                                         "records": []}, {"recursion_limit": 50})
        return state["response"], state.get("records", [])


def ask(query: str, mode: str = "multi", **kw) -> FinalResponse:
    return Agents().ask(query, mode=mode, **kw)[0]
