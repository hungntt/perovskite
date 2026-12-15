"""Phase 6a: Explainer spike on dev20 (prompts may only be tuned here; explain50 stays unseen).

Grid: dev20 x {explainer alone, explainer + critic} x reasoning effort {none, low}, temperature 0, one LLM (configs/llm.yaml).
Report (reports/system/spike_6a.md + .json): JSON validity after retries, auto-faithfulness (fallbacks counted as NOT
faithful), Critic code rates on first drafts and final outputs, fallback rate, NUMBER_MISMATCH in final outputs, revisions,
median / p90 latency per explanation, tokens.
"""
from __future__ import annotations

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from perovx.agents import critic as critic_mod
from perovx.agents import explain_loop
from perovx.agents.evidence import build_pack
from perovx.agents.llm import LLMClient, summarise
from perovx.config import llm_config, project_root
from perovx.eval.faithfulness import score, sites_from_pack, top_from_pack
from perovx.eval.sets import load_set
from perovx.runtime import SystemContext

EXIT = {"json_valid": 0.98, "faithfulness": 0.90, "number_mismatch_final": 0}


def _one(ctx, llm, row, use_critic, effort):
    tools = ctx.run_tools(row.formula)
    assert tools.prediction.prediction_kind == "out_of_fold" and tools.prediction.bundle == "fold0"
    pack = build_pack(tools)
    t = time.perf_counter()
    out, recs = explain_loop.run(tools, pack, "", llm, use_critic=use_critic, reasoning_effort=effort)
    wall = time.perf_counter() - t
    top = top_from_pack(pack)
    final = out.explanation
    first_issues = [] if out.first_draft is None else critic_mod.deterministic_checks(out.first_draft, pack)
    final_issues = critic_mod.deterministic_checks(final, pack)
    sites = sites_from_pack(pack)
    faithful = score(final, top, sites=sites).faithful and not out.fallback
    return {
        "composition_key": row.composition_key, "formula": row.formula, "use_critic": use_critic, "effort": effort,
        "json_valid": out.llm_error is None, "fallback": out.fallback, "fallback_reason": out.fallback_reason,
        "revisions": out.revisions, "faithful": faithful,
        "first_draft_faithful": out.first_draft is not None and score(out.first_draft, top, sites=sites).faithful,
        "first_codes": sorted({i.code for i in first_issues}), "final_codes": sorted({i.code for i in final_issues}),
        "round_codes": [r.codes for r in out.rounds],
        "latency_s": sum(r.latency_s for r in recs), "wall_s": wall, "llm_calls": len(recs),
        "prompt_tokens": sum(r.prompt_tokens for r in recs), "completion_tokens": sum(r.completion_tokens for r in recs),
        "reasoning_tokens": sum(r.reasoning_tokens for r in recs),
        "explanation": final.model_dump(), "first_draft": None if out.first_draft is None else out.first_draft.model_dump(),
    }


def _agg(rows):
    n = len(rows)
    lat = sorted(r["latency_s"] for r in rows)
    codes = sorted({c for r in rows for c in r["first_codes"]} | {c for r in rows for c in r["final_codes"]})
    return {
        "n": n, "json_valid": sum(r["json_valid"] for r in rows) / n, "faithfulness": sum(r["faithful"] for r in rows) / n,
        "first_draft_faithfulness": sum(r["first_draft_faithful"] for r in rows) / n,
        "fallback_rate": sum(r["fallback"] for r in rows) / n, "mean_revisions": statistics.mean(r["revisions"] for r in rows),
        "number_mismatch_final": sum("NUMBER_MISMATCH" in r["final_codes"] for r in rows),
        "first_draft_code_rate": {c: sum(c in r["first_codes"] for r in rows) / n for c in codes},
        "final_code_rate": {c: sum(c in r["final_codes"] for r in rows) / n for c in codes},
        "latency_median_s": statistics.median(lat), "latency_p90_s": lat[int(0.9 * (n - 1))],
        "tokens_per_explanation": statistics.mean(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
        "reasoning_tokens_per_explanation": statistics.mean(r["reasoning_tokens"] for r in rows),
    }


def run_spike(efforts=("none", "low"), workers: int | None = None, tag: str = "") -> dict:
    ctx = SystemContext()
    ctx.warm(bundles=["fold0"])
    llm = LLMClient()
    dev = load_set("dev20")
    jobs = [(row, uc, eff) for eff in efforts for uc in (False, True) for row in dev.itertuples()]
    with ThreadPoolExecutor(max_workers=workers or llm_config().concurrency) as ex:
        rows = list(ex.map(lambda j: _one(ctx, llm, *j), jobs))
    cells = {}
    for eff in efforts:
        for uc in (False, True):
            name = f"{'explainer+critic' if uc else 'explainer'}|effort={eff}"
            cells[name] = _agg([r for r in rows if r["effort"] == eff and r["use_critic"] == uc])
            c = cells[name]
            c["passes_exit"] = (c["json_valid"] >= EXIT["json_valid"] and c["faithfulness"] >= EXIT["faithfulness"]
                                and c["number_mismatch_final"] == EXIT["number_mismatch_final"])
    out = {"date": date.today().isoformat(), "model": llm.model, "base_url": llm_config().base_url,
           "system_fingerprint": next((r.system_fingerprint for r in llm.records if r.system_fingerprint), None),
           "gpu": next((r.gpu for r in llm.records if r.gpu), None), "temperature": llm_config().temperature,
           "exit_criteria": EXIT, "cells": cells, "llm_calls": summarise(llm.records), "rows": rows}
    d = project_root() / "reports" / "system"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"spike_6a{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (d / f"spike_6a{tag}.md").write_text(render(out), encoding="utf-8")
    return out


def render(out: dict) -> str:
    L = [f"# Phase 6a: Explainer spike on dev20 ({out['date']})\n",
         f"Model `{out['model']}` at `{out['base_url']}` (vLLM `{out['system_fingerprint']}`, {out['gpu']}), temperature "
         f"{out['temperature']}. 20 fold-0 compositions, each explained with the out-of-fold model `fold0`. Faithfulness counts a "
         "fallback as NOT faithful. Exit criteria: JSON valid >= 98%, faithfulness >= 90% (explainer + critic), 0 NUMBER_MISMATCH "
         "in final outputs.\n",
         "| setting | JSON valid | faithful (final) | faithful (first draft) | fallback | mean revisions | NUMBER_MISMATCH final | "
         "latency median / p90 (s) | tokens / expl. | reasoning tokens | exit |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, c in out["cells"].items():
        L.append(f"| {name} | {c['json_valid']:.0%} | {c['faithfulness']:.0%} | {c['first_draft_faithfulness']:.0%} | "
                 f"{c['fallback_rate']:.0%} | {c['mean_revisions']:.2f} | {c['number_mismatch_final']} | "
                 f"{c['latency_median_s']:.1f} / {c['latency_p90_s']:.1f} | {c['tokens_per_explanation']:.0f} | "
                 f"{c['reasoning_tokens_per_explanation']:.0f} | {'PASS' if c['passes_exit'] else 'miss'} |")
    L += ["", "## Critic codes (share of explanations with the code)", ""]
    for name, c in out["cells"].items():
        fd = ", ".join(f"{k} {v:.0%}" for k, v in c["first_draft_code_rate"].items() if v) or "none"
        fi = ", ".join(f"{k} {v:.0%}" for k, v in c["final_code_rate"].items() if v) or "none"
        L.append(f"- **{name}**: first drafts: {fd}; final outputs: {fi}")
    s = out["llm_calls"]
    L += ["", f"LLM calls: {s['calls']} ({s['cache_hits']} from cache), prompt tokens {s['prompt_tokens']}, completion tokens "
          f"{s['completion_tokens']}, format retries {s['format_retries']}, errors {s['errors']}.", ""]
    return "\n".join(L)
