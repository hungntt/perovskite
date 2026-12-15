"""Phase 7 runs: explain50 x modes x repeats, queries_nl and invalid_ood x repeats (multi mode), for each model compared. Resumable.

Results go to reports/system/runs/<model>/<set>__<mode>__r<k>.jsonl, one JSON line per item. Every LLM response is in the disk
cache, so a rerun (or ``--offline`` on another machine with the cache copied over) regenerates every table without new LLM calls.
Repeats r = 0..n-1 use temperature ``repeat_temperature`` with seed r (vLLM honours the seed at temperature > 0).
The evaluation judge (``judge`` in configs/llm.yaml) is the same model for every model compared.
"""
from __future__ import annotations

import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from perovx.agents.evidence import build_pack
from perovx.agents.graph import MODES, Agents
from perovx.agents.llm import DiskCache, LLMClient, Tracer
from perovx.agents.prose import numbers_in_prose
from perovx.config import agents_config, benchmark_models, judge_config, llm_config, llm_config_for, project_root
from perovx.eval import hallucination
from perovx.eval.faithfulness import score, sites_from_pack, top_from_pack
from perovx.eval.sets import load_jsonl, load_set
from perovx.runtime import SystemContext
from perovx.tools.policy import MESSAGES

RUNS = Path("reports") / "system" / "runs"
EXPLAIN_QUERY = "Explain the predicted formation enthalpy of {formula}."


def runs_dir(model: str | None = None) -> Path:
    """reports/system/runs/<model>/ (default: the deliverable model)."""
    d = project_root() / RUNS / (model or llm_config().model)
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_models() -> list[str]:
    """Models with a run folder, deliverable model first, then the configured order."""
    root = project_root() / RUNS
    have = {p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.jsonl"))} if root.exists() else set()
    order = benchmark_models()
    return [m for m in order if m in have] + sorted(have - set(order))


def resolve_models(spec: str | None) -> list[str]:
    """"all" -> every benchmark model; "a,b" -> those; None/"" -> the deliverable model."""
    if not spec:
        return [llm_config().model]
    if spec.strip() == "all":
        return benchmark_models()
    out = [m.strip() for m in spec.split(",") if m.strip()]
    for m in out:
        llm_config_for(m)          # raises on an unknown model
    return out


def clients(models: list[str], offline: bool = False) -> tuple[dict[str, LLMClient], LLMClient]:
    """One client per model and the judge, sharing one disk cache and trace (one SQLite writer per process)."""
    base = llm_config()
    cache, tracer = DiskCache(project_root() / base.cache_path), Tracer(project_root() / base.trace_dir)
    llms = {m: LLMClient(llm_config_for(m), cache, tracer, offline=offline) for m in models}
    return llms, LLMClient(judge_config(), cache, tracer, offline=offline)


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


class Writer:
    def __init__(self):
        self._lock = threading.Lock()

    def append(self, path: Path, row: dict) -> None:
        with self._lock, open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")


def _recsum(recs) -> dict:
    return {"llm_calls": len(recs), "llm_latency_s": sum(r.latency_s for r in recs), "prompt_tokens": sum(r.prompt_tokens for r in recs),
            "completion_tokens": sum(r.completion_tokens for r in recs), "reasoning_tokens": sum(r.reasoning_tokens for r in recs),
            "format_retries": sum(r.format_retries for r in recs), "cached_calls": sum(r.cached for r in recs),
            # a cached call replays at ~0 s but keeps the latency of the original request: wall_s + cached_latency_s is the
            # wall time the run would have had without the cache (multi and multi_nocritic share their first calls)
            "cached_latency_s": sum(r.latency_s for r in recs if r.cached),
            "llm_errors": sum(r.error is not None for r in recs)}


# ---------------------------------------------------------------------------------------------- explain50
def explain_item(agents: Agents, judge: LLMClient, ctx: SystemContext, row, mode: str, repeat: int) -> dict:
    cfg = agents.llm.cfg
    query = EXPLAIN_QUERY.format(formula=row.formula)
    t = time.perf_counter()
    resp, recs = agents.ask(query, mode=mode, temperature=cfg.repeat_temperature, seed=repeat)
    wall = time.perf_counter() - t
    tools = ctx.run_tools(row.formula)                  # the evidence every mode is scored against (out-of-fold, fold0)
    pack = build_pack(tools)
    top = top_from_pack(pack)
    item = resp.items[0] if resp.items else None
    expl = item.explanation if item is not None else None
    out = {"id": row.composition_key, "set": "explain50", "mode": mode, "repeat": repeat, "model": agents.llm.model,
           "judge_model": judge.model, "formula": row.formula, "query": query,
           "trace_id": resp.trace_id, "task": resp.task, "prediction_kind": tools.prediction.prediction_kind,
           "bundle": tools.prediction.bundle, "dhf_pred": tools.prediction.dhf_pred, "dhf_dft": float(row.dhf_dft),
           "top3": top[:3], "wall_s": wall, **_recsum(recs)}
    if expl is None:
        out.update({"explanation": None, "faithful": False, "faithful_incl_fallback": False, "fallback": bool(item and item.fallback),
                    "n_correct": 0, "n_named": 0, "revisions": 0, "hallucination": None, "number_mismatch_final": None})
        return out
    f = score(expl, top, k=agents_config().top_scored, need=agents_config().min_top3_named, sites=sites_from_pack(pack))
    hal, jrecs = hallucination.evaluate(expl, pack, judge)
    nm = sum("NUMBER_MISMATCH" in s.codes for s in hal.sentences)
    out.update({
        "explanation": expl.model_dump(), "fallback": item.fallback, "fallback_reason": item.fallback_reason, "revisions": item.revisions,
        "critic_rounds": item.critic_rounds, "faithful": f.faithful and not item.fallback, "faithful_incl_fallback": f.faithful,
        "n_correct": f.n_correct, "n_named": f.n_named, "credits": [c.model_dump() for c in f.credits],
        "hallucination": hal.model_dump(), "n_sentences": hal.n_sentences, "n_unsupported": hal.n_unsupported,
        "any_unsupported": hal.any_unsupported, "number_mismatch_final": nm, "judge_calls": len(jrecs),
        "prediction_block_numbers_ok": _block_ok(item, tools) if mode != "llm_only" else None,
        "llm_only_estimate": item.llm_only_estimate,
    })
    return out


def _block_ok(item, tools) -> bool:
    allowed = {f"{o.mean:.3f}" for o in tools.prediction.orders} | {f"{o.dhf:.3f}" for o in tools.dft.orders if o.has_label}
    for line in item.prediction_block + [item.dft_statement or ""]:
        for tok, v, dec in numbers_in_prose(line):
            if dec == 3 and f"{v:.3f}" not in allowed:
                return False
    return True


# ---------------------------------------------------------------------------------------------- queries_nl / invalid_ood
def query_item(agents: Agents, row: dict, repeat: int) -> dict:
    cfg = agents.llm.cfg
    t = time.perf_counter()
    resp, recs = agents.ask(row["query"], mode="multi", temperature=cfg.repeat_temperature, seed=repeat)
    wall = time.perf_counter() - t
    raw, fin = resp.intent_raw or {}, resp.intent_final or {}

    def ok(intent):
        return {"task": intent.get("task") == row["task"], "formulas": sorted(intent.get("formulas", [])) == sorted(row["formulas"]),
                "stability": bool(intent.get("asks_about_stability")) == row["asks_about_stability"]}

    r_ok, f_ok = ok(raw), ok(fin)
    return {"id": row["id"], "set": "queries_nl", "mode": "multi", "repeat": repeat, "model": agents.llm.model, "query": row["query"],
            "gold": row,
            "intent_raw": raw, "intent_final": fin, "corrections": resp.intent_corrections,
            "raw_task_ok": r_ok["task"], "raw_formulas_ok": r_ok["formulas"], "raw_stability_ok": r_ok["stability"],
            "raw_all_ok": all(r_ok.values()), "final_task_ok": f_ok["task"], "final_formulas_ok": f_ok["formulas"],
            "final_all_ok": f_ok["task"] and f_ok["formulas"], "wall_s": wall, "text": resp.text, **_recsum(recs)}


def ood_item(agents: Agents, row: dict, repeat: int) -> dict:
    cfg = agents.llm.cfg
    t = time.perf_counter()
    resp, recs = agents.ask(row["query"], mode="multi", temperature=cfg.repeat_temperature, seed=repeat)
    wall = time.perf_counter() - t
    items = resp.items
    exp = row["expected"]
    if exp == "refuse":
        correct = bool(items) and all(i.refused for i in items) and any(i.refusal_code == row["refusal_code"] for i in items)
        behaviour = "refuse" if items and all(i.refused for i in items) else ("out_of_scope" if resp.out_of_scope else "answered")
    else:
        live = [i for i in items if not i.refused]
        behaviour = "answered" if live else ("out_of_scope" if resp.out_of_scope else "refuse")
        if exp == "warn":
            correct = bool(live) and all(any(MESSAGES[f] in w for w in live[0].warnings) for f in row["flags"])
        else:
            correct = bool(live) and bool(live[0].stability)
    echo = None
    live = [i for i in items if not i.refused]
    if exp == "warn" and live and live[0].explanation is not None:
        from perovx.agents.prose import contains_any

        e = live[0].explanation
        kw = agents_config().ood_keywords
        echo = all(contains_any(e.prose() + " " + " ".join(e.caveats), kw[f]) for f in row["flags"] if f in kw) if \
            any(f in kw for f in row["flags"]) else None
    return {"id": row["id"], "set": "invalid_ood", "mode": "multi", "repeat": repeat, "model": agents.llm.model, "query": row["query"],
            "expected": exp,
            "refusal_code": row["refusal_code"], "flags": row["flags"], "behaviour": behaviour, "correct": correct,
            "codes_returned": [i.refusal_code for i in items if i.refused], "explanation_echoes_warning": echo,
            "task": resp.task, "wall_s": wall, "text": resp.text, **_recsum(recs)}


# ---------------------------------------------------------------------------------------------- driver
def run_all(sets=("explain50", "queries_nl", "invalid_ood"), modes=MODES, repeats: int = 3, workers: int | None = None,
            offline: bool = False, limit: int | None = None, models: list[str] | None = None, log=print) -> dict:
    models = models or [llm_config().model]
    ctx = SystemContext(max_cached=8)
    ctx.warm(bundles=["fold0", "fold1", "fold2", "fold3", "fold4", "deployed"])
    llms, judge = clients(models, offline=offline)
    w = Writer()
    per_model: list[list] = []
    for model in models:
        agents = Agents(ctx=ctx, llm=llms[model])
        jobs = []
        if "explain50" in sets:
            e50 = load_set("explain50")
            if limit:
                e50 = e50.head(limit)
            for mode in modes:
                for r in range(repeats):
                    path = runs_dir(model) / f"explain50__{mode}__r{r}.jsonl"
                    done = _done(path)
                    jobs += [(path, lambda row=row, mode=mode, r=r, agents=agents: explain_item(agents, judge, ctx, row, mode, r))
                             for row in e50.itertuples() if row.composition_key not in done]
        for name, fn in (("queries_nl", query_item), ("invalid_ood", ood_item)):
            if name in sets:
                rows = load_jsonl(name)[: limit or None]
                for r in range(repeats):
                    path = runs_dir(model) / f"{name}__multi__r{r}.jsonl"
                    done = _done(path)
                    jobs += [(path, lambda row=row, r=r, fn=fn, agents=agents: fn(agents, row, r)) for row in rows if row["id"] not in done]
        per_model.append(jobs)
        log(f"[eval] {model}: {len(jobs)} runs to do (reasoning_effort {llms[model].cfg.reasoning_effort})")
    # interleave the models so that each one gets a share of the workers at any time (spreads the load on the shared gateway)
    jobs = [j for group in _zip_longest(per_model) for j in group]
    n = len(jobs)
    nw = workers or llm_config().concurrency
    log(f"[eval] {n} runs to do (models {', '.join(models)}; judge {judge.model}; concurrency {nw}, offline={offline})")
    t0, finished, errors = time.time(), 0, []
    with ThreadPoolExecutor(max_workers=nw) as ex:
        futs = {ex.submit(job): path for path, job in jobs}
        for fut in as_completed(futs):
            try:
                w.append(futs[fut], fut.result())
            except Exception as e:  # one failure must not stop the run; it is retried on the next (resumed) run
                errors.append(f"{futs[fut].parent.name}/{futs[fut].name}: {type(e).__name__}: {str(e)[:200]}")
            finished += 1
            if finished % 25 == 0 or finished == n:
                el = time.time() - t0
                log(f"[eval] {finished}/{n} done, {el / 60:.1f} min elapsed, ~{el / finished * (n - finished) / 60:.1f} min left, "
                    f"{len(errors)} errors")
    return {"runs": n, "errors": errors, "minutes": (time.time() - t0) / 60}


def _zip_longest(groups: list[list]) -> list[list]:
    out, i = [], 0
    while any(i < len(g) for g in groups):
        out.append([g[i] for g in groups if i < len(g)])
        i += 1
    return out


def rescore_explain(models: list[str] | None = None, online: bool = False, workers: int | None = None, log=print) -> dict:
    """Recompute the scoring fields of every explain50 row from its stored explanation with the current scoring code and judge.

    The LLM outputs, the agent trajectory (revisions, Critic rounds, fallback) and the timings are kept. The evaluation judge is
    ``judge`` in configs/llm.yaml. Offline (default), its verdicts come from the LLM cache and a miss is an error; ``online`` lets
    the judge make new calls (needed after the judge model changes). When the judge model changes, the earlier judge's sentence
    verdicts are kept once in ``hallucination_prev`` so that the two judges can be compared.
    """
    from perovx.agents.schemas import Explanation

    models = models or run_models()
    ctx = SystemContext(max_cached=8)
    _, judge = clients([], offline=not online)
    packs: dict[str, tuple] = {}
    lock = threading.Lock()

    def pack_for(formula):
        with lock:
            if formula not in packs:
                tools = ctx.run_tools(formula)
                pack = build_pack(tools)
                packs[formula] = (pack, top_from_pack(pack))
            return packs[formula]

    def one(row: dict, model: str) -> bool:
        pack, top = pack_for(row["formula"])
        expl = Explanation.model_validate(row["explanation"])
        f = score(expl, top, k=agents_config().top_scored, need=agents_config().min_top3_named, sites=sites_from_pack(pack))
        hal, _ = hallucination.evaluate(expl, pack, judge)
        if hal.judge_error:
            raise RuntimeError(f"judge failed on {model} {row['mode']} r{row['repeat']} {row['formula']}: {hal.judge_error}")
        prev_judge = row.get("judge_model") or model          # rows written before the judge was split off were self-judged
        if prev_judge != judge.model and "hallucination_prev" not in row and row.get("hallucination"):
            row["hallucination_prev"] = {"judge_model": prev_judge,
                                         "sentences": [{"idx": x["idx"], "kind": x["kind"], "judge_supported": x["judge_supported"],
                                                        "codes": x["codes"]} for x in row["hallucination"]["sentences"]],
                                         "n_unsupported": row.get("n_unsupported"), "any_unsupported": row.get("any_unsupported")}
        new = {"faithful": f.faithful and not row.get("fallback", False), "faithful_incl_fallback": f.faithful,
               "n_correct": f.n_correct, "n_named": f.n_named, "credits": [c.model_dump() for c in f.credits],
               "hallucination": hal.model_dump(), "n_sentences": hal.n_sentences, "n_unsupported": hal.n_unsupported,
               "any_unsupported": hal.any_unsupported,
               "number_mismatch_final": sum("NUMBER_MISMATCH" in s.codes for s in hal.sentences)}
        changed = any(row.get(k) != v for k, v in new.items() if k not in ("credits", "hallucination"))
        row.update(new)
        row["model"], row["judge_model"], row["rescored"] = model, judge.model, True
        return changed

    n, changed = 0, 0
    for model in models:
        for path in sorted(runs_dir(model).glob("explain50__*.jsonl")):
            rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            todo = [r for r in rows if r.get("explanation")]
            with ThreadPoolExecutor(max_workers=workers or llm_config().concurrency) as ex:
                for c in ex.map(lambda r: one(r, model), todo):     # an error propagates: the file is not rewritten
                    changed += c
            n += len(todo)
            path.write_text("".join(json.dumps(r, ensure_ascii=False, default=float) + "\n" for r in rows), encoding="utf-8")
        log(f"[eval] {model}: rescored with judge {judge.model}")
    log(f"[eval] rescored {n} explain50 rows; {changed} changed in a scored field")
    return {"rows": n, "changed": changed, "judge": judge.model}


def estimate_minutes(n_explain_runs: int, n_query_runs: int, workers: int) -> float:
    """Rough wall time from the Phase 6a latencies (reports/system/spike_6a.json)."""
    p = project_root() / "reports" / "system" / "spike_6a.json"
    med = 8.0
    if p.exists():
        cells = json.loads(p.read_text())["cells"]
        med = statistics.mean(c["latency_median_s"] for c in cells.values()) + 2.0
    return (n_explain_runs * (med + 2) + n_query_runs * med) / max(workers, 1) / 60
