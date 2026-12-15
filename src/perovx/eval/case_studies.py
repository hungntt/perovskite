"""Phase 8 case studies and the held-out-element demo -> reports/case_studies/*.md.

case studies   SrTiO3, BaTiO3, LaMnO3, LaCoO3 through the full multi-agent system. The prediction shown to the user is the
               out-of-fold one (the fold model that never saw the compound); the DFT value sits beside it, and the deployed
               model (trained on every labelled compound, these four included) is listed for contrast only.
held-out demo  The P5 ensemble trained with every lanthanide left out (``variant="leaveout_lanthanides"``) on 10 labelled
               lanthanide compounds, in_literature first. Checks that the out-of-domain warnings fire and compares with DFT and
               with the out-of-fold model, which did see other lanthanide compounds.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from perovx.config import agents_config, data_config, llm_config, project_root
from perovx.runtime import SystemContext, ToolOutputs

CASES = ("SrTiO3", "BaTiO3", "LaMnO3", "LaCoO3")
QUERY = "Explain the predicted formation enthalpy of {formula}."
HELDOUT_GROUP = "lanthanides"
OOD_CODES = ("element_not_in_training", "knn_far", "uncertainty_very_high")


def out_dir() -> Path:
    d = project_root() / "reports" / "case_studies"
    d.mkdir(parents=True, exist_ok=True)
    return d


def dft_min(tools: ToolOutputs) -> float | None:
    """The DFT reference of the composition under the min-of-two protocol (lower labelled order)."""
    vals = [o.dhf for o in tools.dft.orders if o.has_label]
    return min(vals) if vals else None


def warning_codes(tools: ToolOutputs) -> list[str]:
    return [m.code for m in tools.policy.messages if m.code in OOD_CODES]


def _faithful(item, tools) -> tuple[bool, int] | tuple[None, None]:
    from perovx.agents.evidence import build_pack
    from perovx.eval.faithfulness import score, sites_from_pack, top_from_pack

    if item.explanation is None:
        return None, None
    pack = build_pack(tools)
    f = score(item.explanation, top_from_pack(pack), k=agents_config().top_scored, need=agents_config().min_top3_named,
              sites=sites_from_pack(pack))
    return (f.faithful and not item.fallback), f.n_correct


def _calls(recs) -> str:
    n = len(recs)
    lat = sum(r.latency_s for r in recs)
    tok = sum(r.prompt_tokens + r.completion_tokens for r in recs)
    fp = next((r.system_fingerprint for r in recs if r.system_fingerprint), None)
    gpu = next((r.gpu for r in recs if r.gpu), None)
    return f"{n} LLM calls, {lat:.1f} s LLM time, {tok} tokens" + (f"; `{fp}` on {gpu}" if fp else "")


def _cell(text: str) -> str:
    """Markdown table cell: evidence ids such as `dft:La|Mn` contain the column separator."""
    return text.replace("|", "\\|")


def _transcript(resp, recs, tools: ToolOutputs, deployed: ToolOutputs | None) -> list[str]:
    item = resp.items[0]
    dft = dft_min(tools)
    L = [f"**Query.** {resp.query}\n", "**System answer** (mode `multi`, exactly as returned to the user):\n", "```text",
         resp.text.strip(), "```\n", "**Prediction against DFT.**\n", "| model | trained on this compound | predicted ΔHf (eV/atom) | "
         "DFT ΔHf (eV/atom) | abs. error |", "|---|---|---|---|---|"]
    rows = [(f"{tools.prediction.bundle} ({tools.prediction.prediction_kind}, shown to the user)", tools)]
    if deployed is not None:
        rows.append(("deployed (all labelled data, contrast only)", deployed))
    for name, t in rows:
        err = abs(t.prediction.dhf_pred - dft) if dft is not None else None
        L.append(f"| {name} | {'yes' if t.prediction.trained_on_this_composition else 'no'} | {t.prediction.dhf_pred:.3f} | "
                 f"{'n/a' if dft is None else f'{dft:.3f}'} | {'n/a' if err is None else f'{err:.3f}'} |")
    L.append("")
    if item.explanation is not None:
        faithful, n_correct = _faithful(item, tools)
        L += ["**Explanation, sentence by sentence** (kind, evidence cited, direction tags):\n", "| # | kind | sentence | evidence | tags |",
              "|---|---|---|---|---|"]
        for k, s in enumerate(item.explanation.sentences, 1):
            tags = ", ".join(f"{d.feature_id} {d.direction}" for d in s.directions)
            L.append(f"| {k} | {s.kind} | {_cell(s.text)} | {_cell(', '.join(s.evidence_ids))} | {tags} |")
        L += ["", f"Faithful (automatic score): **{'yes' if faithful else 'no'}** ({n_correct} of the top-3 SHAP features named with "
              f"the correct direction). Critic rounds: {item.critic_rounds or [[]]}; revisions {item.revisions}; "
              f"fallback {'yes: ' + str(item.fallback_reason) if item.fallback else 'no'}.\n"]
    L.append(f"Trace `{resp.trace_id}`: {_calls(recs)}.\n")
    return L


def run_case_studies(cases=CASES) -> Path:
    from perovx.agents.graph import Agents

    ctx = SystemContext()
    agents = Agents(ctx=ctx)
    index = [f"# Case studies ({date.today().isoformat()})\n",
             f"Each compound goes through the full multi-agent system (`perovx ask`, mode `multi`) with `{llm_config().model}` "
             f"through `{llm_config().base_url}`, temperature {llm_config().temperature}. The prediction shown is out-of-fold: the "
             "fold model that never saw the compound. The DFT value (Emery & Wolverton 2017, lower of the two A/B orders) is shown "
             "beside it. The deployed model was trained on all four compounds, so its row is a contrast, not a test.\n",
             "| compound | out-of-fold ΔHf | DFT ΔHf | abs. error | uncertainty | faithful | revisions | file |", "|---|---|---|---|---|---|---|---|"]
    for formula in cases:
        resp, recs = agents.ask(QUERY.format(formula=formula), mode="multi")
        tools = ctx.run_tools(formula)
        deployed = ctx.run_tools(formula, variant="deployed")
        item = resp.items[0]
        name = f"{formula}.md"
        body = [f"# Case study: {formula}\n"] + _transcript(resp, recs, tools, deployed)
        (out_dir() / name).write_text("\n".join(body), encoding="utf-8")
        dft = dft_min(tools)
        faithful, _ = _faithful(item, tools)
        index.append(f"| {formula} | {tools.prediction.dhf_pred:.3f} | {dft:.3f} | {abs(tools.prediction.dhf_pred - dft):.3f} | "
                     f"{tools.prediction.uncertainty_level} | {'yes' if faithful else 'no'} | {item.revisions} | [{name}]({name}) |")
    index.append("")
    p = out_dir() / "README.md"
    p.write_text("\n".join(index), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------------------------- held-out lanthanides
def heldout_compounds(n: int = 10, group: str = HELDOUT_GROUP) -> pd.DataFrame:
    """Labelled compounds with a lanthanide on either site, A != B, in_literature first, then by composition key; greedy so no
    element appears twice (otherwise the first ten are all aluminates)."""
    elems = set(data_config().element_groups[group])
    df = pd.read_parquet(project_root() / "data" / "processed" / "perovskites_v1.1.parquet",
                         columns=["formula", "A", "B", "dhf", "in_literature", "composition_key"])
    df = df[(df.A != df.B) & (df.A.isin(elems) | df.B.isin(elems))]
    one = df.sort_values("dhf").drop_duplicates("composition_key")        # lower labelled order = DFT reference
    one = one.assign(lit=one.in_literature.astype(bool)).sort_values(["lit", "composition_key"], ascending=[False, True])
    used, pick = set(), []
    for i, r in one.iterrows():
        if r.A not in used and r.B not in used:
            pick.append(i)
            used |= {r.A, r.B}
        if len(pick) == n:
            break
    return one.loc[pick].reset_index(drop=True)


def run_heldout(n: int = 10, group: str = HELDOUT_GROUP) -> Path:
    from perovx.agents.graph import Agents

    variant = f"leaveout_{group}"
    ctx = SystemContext()
    agents = Agents(ctx=ctx)
    comps = heldout_compounds(n, group)
    rows, first = [], None
    for c in comps.itertuples():
        resp, recs = agents.ask(QUERY.format(formula=c.formula), mode="multi", variant=variant)
        lo = ctx.run_tools(c.formula, variant=variant)
        oof = ctx.run_tools(c.formula)
        item = resp.items[0]
        faithful, _ = _faithful(item, lo)
        prose = item.explanation_prose or ""
        codes = warning_codes(lo)
        rows.append({"formula": c.formula, "in_literature": bool(c.lit), "dft": float(c.dhf), "leaveout": lo.prediction.dhf_pred,
                     "leaveout_level": lo.prediction.uncertainty_level, "leaveout_trained_on_it": lo.prediction.trained_on_this_composition,
                     "oof": oof.prediction.dhf_pred, "warnings": codes, "ad_flags": lo.prediction.ad_flags,
                     "warning_in_answer": bool(codes) and any(w in resp.text for w in item.warnings),
                     "explanation_mentions_warning": bool(codes) and _mentions_warning(prose, item),
                     "faithful": faithful, "fallback": item.fallback, "trace_id": resp.trace_id})
        if first is None:
            first = (resp, recs, lo)
    df = pd.DataFrame(rows)
    df["abs_err_leaveout"] = (df.leaveout - df.dft).abs()
    df["abs_err_oof"] = (df.oof - df.dft).abs()
    d = out_dir()
    df.to_csv(d / f"heldout_{group}.csv", index=False)
    fired = int(df.warnings.map(bool).sum())
    L = [f"# Held-out-element demo: {group} ({date.today().isoformat()})\n",
         f"The P5 ensemble `{variant}` was trained with every compound containing a {group[:-1]} removed. It is run here, through the "
         f"full system (mode `multi`, `{llm_config().model}`), on {len(df)} labelled {group[:-1]} compounds, those reported in the "
         "literature first. The out-of-fold model (which did see other compounds of these elements) is listed for comparison.\n",
         f"- An out-of-domain warning ({', '.join(OOD_CODES)}) fired on **{fired} of {len(df)}** compounds "
         f"(`element_not_in_training` on {int(df.warnings.map(lambda w: 'element_not_in_training' in w).sum())}, `knn_far` on "
         f"{int(df.warnings.map(lambda w: 'knn_far' in w).sum())}).",
         f"- The warning text reached the user's answer in {int(df.warning_in_answer.sum())} of {fired}; the explanation itself "
         f"restates it in {int(df.explanation_mentions_warning.sum())} of {fired}.",
         f"- MAE against DFT: **{df.abs_err_leaveout.mean():.3f} eV/atom** with the {group} held out, against "
         f"**{df.abs_err_oof.mean():.3f} eV/atom** out-of-fold.",
         f"- Explanations faithful to the held-out model's SHAP values: {int(df.faithful.fillna(False).sum())} of {len(df)}; "
         f"fallbacks {int(df.fallback.sum())}.\n",
         "| compound | in literature | DFT ΔHf | held-out ΔHf | abs. error | uncertainty | warnings | out-of-fold ΔHf | abs. error |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        L.append(f"| {r.formula} | {'yes' if r.in_literature else 'no'} | {r.dft:.3f} | {r.leaveout:.3f} | {r.abs_err_leaveout:.3f} | "
                 f"{r.leaveout_level} | {', '.join(r.warnings) or 'none'} | {r.oof:.3f} | {r.abs_err_oof:.3f} |")
    if first is not None:
        resp, recs, lo = first
        L += ["", f"## Transcript: {resp.items[0].formula}\n"] + _transcript(resp, recs, lo, None)
    p = d / f"heldout_{group}.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    (d / f"heldout_{group}.json").write_text(json.dumps(rows, indent=1, default=float) + "\n", encoding="utf-8")
    return p


def _mentions_warning(prose: str, item) -> bool:
    from perovx.agents.prose import contains_any

    kw = agents_config().ood_keywords
    words = [w for code in OOD_CODES for w in kw.get(code, [])]
    text = prose + " " + " ".join(item.explanation.caveats if item.explanation else [])
    return contains_any(text, words)
