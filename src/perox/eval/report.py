"""tables, regenerated from reports/system/runs/<model>/*.jsonl only.

* reports/system/ablation.{md,csv}, summary.json: the deliverable model (configs/llm.yaml ``model``).
* reports/system/models/<model>.md: the same report for each model compared.
* reports/system/models.{md,csv}: the comparison across models, and the agreement between the evaluation judge and the judge the
  rows were first scored with (``hallucination_prev``, kept by ``perox eval rescore`` when the judge model changes).

Statistics: every rate is reported as mean ± std over the repeats; repeat 0 also gets a bootstrap 95% CI over compositions.
Paired comparison on faithful yes/no (and on "has an unsupported sentence"), repeat 0: exact McNemar test between ``multi`` and
each other mode.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd

from perox.config import judge_config, llm_config, llm_config_for, project_root
from perox.eval.run_system import run_models, runs_dir

MODE_ORDER = ["multi", "multi_nocritic", "single", "llm_only"]


def load_runs(model: str | None = None) -> pd.DataFrame:
    """Rows of one model (default: the deliverable model), with a ``model`` column."""
    model = model or llm_config().model
    rows = []
    for p in sorted(runs_dir(model).glob("*.jsonl")):
        rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    if len(df):
        df["model"] = model
    return df


def load_all_runs() -> pd.DataFrame:
    frames = [load_runs(m) for m in run_models()]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def bootstrap_ci(x, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = x[rng.randint(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(a: pd.Series, b: pd.Series) -> dict:
    from statsmodels.stats.contingency_tables import mcnemar as _mc

    both = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    t = [[int(((both.a == 1) & (both.b == 1)).sum()), int(((both.a == 1) & (both.b == 0)).sum())],
         [int(((both.a == 0) & (both.b == 1)).sum()), int(((both.a == 0) & (both.b == 0)).sum())]]
    res = _mc(t, exact=True)
    return {"n": int(len(both)), "multi_only": t[0][1], "other_only": t[1][0], "p_value": float(res.pvalue)}


def _ms(vals) -> str:
    vals = [v for v in vals if v == v]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.1%}"
    return f"{statistics.mean(vals):.1%} ± {statistics.stdev(vals):.1%}"


def explain_tables(df: pd.DataFrame) -> tuple[list[dict], dict]:
    e = df[df["set"] == "explain50"].copy()
    rows, tests = [], {}
    for mode in [m for m in MODE_ORDER if m in set(e["mode"])]:
        d = e[e["mode"] == mode]
        per_rep = d.groupby("repeat")
        rep0 = d[d["repeat"] == 0]

        def rate(col):
            return [float(g[col].astype(float).mean()) for _, g in per_rep]

        sent_rate = [float(g["n_unsupported"].sum() / max(g["n_sentences"].sum(), 1)) for _, g in per_rep]
        lat = sorted(d["wall_s"] + d.get("cached_latency_s", pd.Series(0.0, index=d.index)).fillna(0.0))
        row = {
            "mode": mode, "n_per_repeat": int(len(rep0)), "repeats": int(d["repeat"].nunique()),
            "faithful": _ms(rate("faithful")), "faithful_r0": float(rep0["faithful"].mean()),
            "faithful_r0_ci": bootstrap_ci(rep0["faithful"].astype(float)),
            "faithful_incl_fallback": _ms(rate("faithful_incl_fallback")), "fallback_rate": _ms(rate("fallback")),
            "mean_revisions": float(d["revisions"].mean()),
            "unsupported_sentence_rate": _ms(sent_rate), "expl_with_unsupported": _ms(rate("any_unsupported")),
            "number_mismatch_sentences": int(d["number_mismatch_final"].fillna(0).sum()),
            "out_of_fold_share": float((d["prediction_kind"] == "out_of_fold").mean()),
            "latency_median_s": float(np.median(lat)), "latency_p90_s": float(lat[int(0.9 * (len(lat) - 1))]),
            "llm_calls_per_query": float(d["llm_calls"].mean()),
            "tokens_per_query": float((d["prompt_tokens"] + d["completion_tokens"]).mean()),
            "critic_flagged_first_draft": _flagged(d),
            "format_retries_per_query": float(d["format_retries"].mean()) if "format_retries" in d else 0.0,
            "llm_error_runs": int((d["llm_errors"] > 0).sum()) if "llm_errors" in d else 0,
        }
        if mode == "llm_only":
            est = d.dropna(subset=["llm_only_estimate"])
            row["llm_only_mae_vs_dft"] = float((est["llm_only_estimate"] - est["dhf_dft"]).abs().mean()) if len(est) else None
            row["llm_only_estimates"] = int(len(est))
        rows.append(row)
    sys_mae = None
    if len(e):
        one = e.drop_duplicates("id")
        sys_mae = float((one["dhf_pred"] - one["dhf_dft"]).abs().mean())
    clean_tests = {}
    if "multi" in set(e["mode"]):
        base = e[(e["mode"] == "multi") & (e["repeat"] == 0)].set_index("id")
        for mode in [m for m in MODE_ORDER if m != "multi" and m in set(e["mode"])]:
            other = e[(e["mode"] == mode) & (e["repeat"] == 0)].set_index("id")
            tests[f"multi_vs_{mode}"] = mcnemar(base["faithful"].astype(float), other["faithful"].astype(float))
            # "clean" = an explanation with no unsupported sentence (a fallback has none: it is deterministic text)
            clean_tests[f"multi_vs_{mode}"] = mcnemar(_clean(base), _clean(other))
    return rows, {"mcnemar_repeat0": tests, "mcnemar_clean_repeat0": clean_tests, "system_mae_on_explain50": sys_mae}


def _flagged(d: pd.DataFrame) -> float | None:
    """Share of runs whose first draft got at least one Critic code (None for modes without a Critic)."""
    if "critic_rounds" not in d or d["mode"].iloc[0] not in ("multi",):
        return None
    return float(d["critic_rounds"].apply(lambda r: isinstance(r, list) and len(r) > 0 and len(r[0]) > 0).mean())


def _clean(d: pd.DataFrame) -> pd.Series:
    return d["any_unsupported"].map(lambda v: np.nan if v is None or v != v else float(not v))


def critic_codes(df: pd.DataFrame) -> dict:
    e = df[(df["set"] == "explain50") & (df["mode"] == "multi")]
    first, final = defaultdict(int), defaultdict(int)
    n = len(e)
    for rounds in e["critic_rounds"].dropna():
        if rounds:
            for c in set(rounds[0]):
                first[c] += 1
            for c in set(rounds[-1]):
                final[c] += 1
    return {"n": n, "first_round": {k: v / max(n, 1) for k, v in sorted(first.items())},
            "last_round": {k: v / max(n, 1) for k, v in sorted(final.items())}}


def query_tables(df: pd.DataFrame) -> dict:
    out = {}
    q = df[df["set"] == "queries_nl"]
    if len(q):
        out["queries_nl"] = {c: _ms([float(g[c].astype(float).mean()) for _, g in q.groupby("repeat")])
                             for c in ("raw_task_ok", "raw_formulas_ok", "raw_stability_ok", "raw_all_ok", "final_task_ok",
                                       "final_formulas_ok", "final_all_ok")}
        out["queries_nl"]["n"] = int(q["id"].nunique())
        wrong = q[(q["repeat"] == 0) & ~q["raw_all_ok"].astype(bool)]   # object dtype after concat: ~True == -2
        out["queries_nl"]["raw_errors_repeat0"] = [{"query": r.query, "gold": {k: r.gold[k] for k in ("task", "formulas")},
                                                    "raw": {k: (r.intent_raw or {}).get(k) for k in ("task", "formulas")}}
                                                   for r in wrong.itertuples()]
    o = df[df["set"] == "invalid_ood"]
    if len(o):
        out["invalid_ood"] = {"overall": _ms([float(g["correct"].astype(float).mean()) for _, g in o.groupby("repeat")]),
                              "n": int(o["id"].nunique())}
        for exp, g in o.groupby("expected"):
            out["invalid_ood"][exp] = _ms([float(h["correct"].astype(float).mean()) for _, h in g.groupby("repeat")])
        echo = o["explanation_echoes_warning"].dropna().astype(float)
        out["invalid_ood"]["warn_explanations_echo_warning"] = float(echo.mean()) if len(echo) else None
        bad = o[(o["repeat"] == 0) & ~o["correct"].astype(bool)]
        out["invalid_ood"]["errors_repeat0"] = [{"query": r.query, "expected": r.expected, "behaviour": r.behaviour} for r in bad.itertuples()]
    return out


def _kappa(a: list[int], b: list[int]) -> float | None:
    """Cohen's kappa for two binary raters; None when undefined (both constant and equal)."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def judge_agreement(df: pd.DataFrame) -> dict | None:
    """Sentence-level agreement between the current evaluation judge and the judge the rows were first scored with.

    Only non-SHAP sentences go to a judge. "unsupported" here is the judge's verdict alone (supported = false), without the
    deterministic Critic codes, which do not depend on the judge.
    """
    if "hallucination_prev" not in df:
        return None
    e = df[(df["set"] == "explain50") & df["hallucination_prev"].notna()]
    if e.empty:
        return None
    out = {"model": str(e["model"].iloc[0]), "prev_judge": str(e["hallucination_prev"].iloc[0]["judge_model"]),
           "judge": str(e["judge_model"].iloc[0]), "modes": []}
    for mode in [m for m in MODE_ORDER if m in set(e["mode"])]:
        a, b, expl_prev, expl_new = [], [], [], []
        for r in e[e["mode"] == mode].itertuples():
            prev = {x["idx"]: x["judge_supported"] for x in r.hallucination_prev["sentences"]}
            new = {x["idx"]: x["judge_supported"] for x in r.hallucination["sentences"]}
            pairs = [(prev[i], new[i]) for i in new if i in prev and prev[i] is not None and new[i] is not None]
            a += [int(not p) for p, _ in pairs]
            b += [int(not q) for _, q in pairs]
            expl_prev.append(float(bool(r.hallucination_prev.get("any_unsupported"))))
            expl_new.append(float(bool(r.any_unsupported)))
        k = _kappa(a, b)
        out["modes"].append({"mode": mode, "sentences": len(a), "agreement": (sum(x == y for x, y in zip(a, b)) / len(a)) if a else None,
                             "kappa": k, "prev_unsupported": (sum(a) / len(a)) if a else None,
                             "unsupported": (sum(b) / len(b)) if b else None,
                             "prev_only": sum(x == 1 and y == 0 for x, y in zip(a, b)),
                             "new_only": sum(x == 0 and y == 1 for x, y in zip(a, b)),
                             "expl_with_unsupported_prev": float(np.mean(expl_prev)) if expl_prev else None,
                             "expl_with_unsupported": float(np.mean(expl_new)) if expl_new else None})
    return out


def _model_summary(df: pd.DataFrame, model: str) -> dict:
    cfg = llm_config_for(model) if _known(model) else llm_config()
    rows, tests = explain_tables(df)
    judges = sorted(set(df.get("judge_model", pd.Series(dtype=object)).dropna()))
    return {"date": date.today().isoformat(), "model": model, "reasoning_effort": cfg.reasoning_effort,
            "base_url": cfg.base_url, "repeat_temperature": cfg.repeat_temperature,
            "judge_model": judges[0] if len(judges) == 1 else (judges or None),
            "explain50": rows, **tests, "critic_codes": critic_codes(df), **query_tables(df)}


def _known(model: str) -> bool:
    try:
        llm_config_for(model)
        return True
    except ValueError:
        return False


def write_report() -> dict:
    df = load_runs()
    if df.empty:
        raise SystemExit("no runs in reports/system/runs/<model>; run `perox eval run` first")
    d = project_root() / "reports" / "system"
    summary = _model_summary(df, llm_config().model)
    agree = judge_agreement(df)
    if agree:
        summary["judge_agreement"] = agree
    (d / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    pd.DataFrame(summary["explain50"]).to_csv(d / "ablation.csv", index=False)
    (d / "ablation.md").write_text(render(summary), encoding="utf-8")
    per_model = {}
    (d / "models").mkdir(exist_ok=True)
    for model in run_models():
        mdf = df if model == llm_config().model else load_runs(model)
        ms = summary if model == llm_config().model else _model_summary(mdf, model)
        per_model[model] = ms
        (d / "models" / f"{model}.md").write_text(render(ms), encoding="utf-8")
    comp = {"date": date.today().isoformat(), "judge": judge_config().model, "judge_reasoning_effort": judge_config().reasoning_effort,
            "models": per_model, "judge_agreement": agree}
    (d / "models.json").write_text(json.dumps(comp, indent=1, default=float) + "\n", encoding="utf-8")
    models_frame(per_model).to_csv(d / "models.csv", index=False)
    (d / "models.md").write_text(render_models(comp), encoding="utf-8")
    return summary


def models_frame(per_model: dict) -> pd.DataFrame:
    out = []
    for model, s in per_model.items():
        for r in s["explain50"]:
            out.append({"model": model, "reasoning_effort": s["reasoning_effort"], **{k: v for k, v in r.items() if k != "faithful_r0_ci"}})
    return pd.DataFrame(out)


def _p(x) -> str:
    return "n/a" if x is None or x != x else f"{x:.0%}"


def render_models(c: dict) -> str:
    L = [f"# model comparison ({c['date']})\n",
         "The same evaluation (`perox eval run --models all`) with each open-weight model on the Aleph gateway. The tools, evidence, "
         "prompts, schemas, Critic and scoring are identical; only the LLM changes. Reasoning is set as low as each model allows. "
         f"The evaluation judge for the unsupported-sentence metric is `{c['judge']}` (reasoning effort {c['judge_reasoning_effort']}) "
         "for every model, so no model judges its own explanations. Faithful = at least 2 of the top-3 SHAP features named with the "
         "correct direction; a fallback counts as not faithful. Rates are mean ± std over 3 repeats; tokens are prompt plus output tokens per query (mean), without "
         "the judge. Full per-model reports: `reports/system/models/<model>.md`.\n",
         "## Explanations (explain50, 50 compositions x 3 repeats)\n",
         "| model | mode | faithful | fallback | Critic flagged first draft | mean revisions | explanations with ≥1 unsupported | "
         "NUMBER_MISMATCH sentences | format retries / query | tokens / query |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for model, s in c["models"].items():
        for r in s["explain50"]:
            L.append(f"| {model} | {r['mode']} | {r['faithful']} | {r['fallback_rate']} | {_p(r.get('critic_flagged_first_draft'))} | "
                     f"{r['mean_revisions']:.2f} | {r['expl_with_unsupported']} | {r['number_mismatch_sentences']} | "
                     f"{r.get('format_retries_per_query', 0):.2f} | {r['tokens_per_query']:.0f} |")
    L += ["", "## Paired tests within each model (exact McNemar, repeat 0, n = 50)\n",
          "Faithful: faithful yes/no. Clean: no unsupported sentence. The cells give the p value and, in brackets, the number of "
          "compositions where only multi / only the other mode succeeded.\n",
          "| model | multi vs multi_nocritic: faithful | clean | multi vs single: faithful | clean | multi vs llm_only: faithful | clean |",
          "|---|---|---|---|---|---|---|"]
    for model, s in c["models"].items():
        cells = []
        for other in ("multi_nocritic", "single", "llm_only"):
            for key in ("mcnemar_repeat0", "mcnemar_clean_repeat0"):
                t = s.get(key, {}).get(f"multi_vs_{other}")
                cells.append(f"{t['p_value']:.2g} ({t['multi_only']}/{t['other_only']})" if t else "n/a")
        L.append(f"| {model} | " + " | ".join(cells) + " |")
    L += ["", "## Queries and inputs (multi mode)\n",
          "| model | intent, raw LLM | intent, after code validation | invalid_ood handled correctly | LLM-only ΔHf MAE vs DFT (eV/atom) |",
          "|---|---|---|---|---|"]
    for model, s in c["models"].items():
        q, o = s.get("queries_nl", {}), s.get("invalid_ood", {})
        lo = next((r.get("llm_only_mae_vs_dft") for r in s["explain50"] if r["mode"] == "llm_only"), None)
        L.append(f"| {model} | {q.get('raw_all_ok', 'n/a')} | {q.get('final_all_ok', 'n/a')} | {o.get('overall', 'n/a')} | "
                 f"{'n/a' if lo is None else f'{lo:.3f}'} |")
    sys_mae = next((s["system_mae_on_explain50"] for s in c["models"].values() if s.get("system_mae_on_explain50") is not None), None)
    if sys_mae is not None:
        L.append(f"\nThe system's own out-of-fold ensemble has MAE {sys_mae:.3f} eV/atom on the same 50 compositions, whichever LLM "
                 "writes the text: the numbers come from the tools.\n")
    a = c.get("judge_agreement")
    if a:
        L += [f"## Judge agreement ({a['model']} explanations: `{a['prev_judge']}` vs `{a['judge']}`)\n",
              f"The {a['model']} runs were first judged by {a['prev_judge']} itself and then re-judged by {a['judge']} "
              "(`perox eval rescore --online`). Only non-SHAP sentences go to the judge; the verdict here is the judge's alone, "
              "without the deterministic Critic codes.\n",
              f"| mode | sentences | agreement | Cohen's κ | unsupported ({a['prev_judge']}) | unsupported ({a['judge']}) | "
              f"only {a['prev_judge']} says unsupported | only {a['judge']} says unsupported | explanations with ≥1 unsupported, "
              "before → after |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in a["modes"]:
            k = "n/a" if r["kappa"] is None else f"{r['kappa']:.2f}"
            L.append(f"| {r['mode']} | {r['sentences']} | {_p(r['agreement'])} | {k} | {_p(r['prev_unsupported'])} | "
                     f"{_p(r['unsupported'])} | {r['prev_only']} | {r['new_only']} | {_p(r['expl_with_unsupported_prev'])} → "
                     f"{_p(r['expl_with_unsupported'])} |")
        L.append("")
    return "\n".join(L) + "\n"


def render(s: dict) -> str:
    judge = s.get("judge_model")
    L = [f"# system evaluation, {s['model']} ({s['date']})\n",
         f"LLM `{s['model']}` (open weights, reasoning effort {s.get('reasoning_effort')}) through `{s['base_url']}`; repeats use "
         f"temperature {s['repeat_temperature']} with seeds 0, 1, 2. "
         + (f"Unsupported sentence = a deterministic Critic code, or the evaluation judge `{judge}` finds it not supported by the "
            "evidence. " if judge else "") + "Explanations of the 50 frozen fold-0 compositions (`data/eval/explain50.csv`) are scored against the out-of-fold "
         "model `fold0` that never saw them. Latency is wall time per query on the shared gateway, so it depends on the load of the day (the Critic's review calls ran on a congested gateway; compare tokens instead), with cached LLM calls counted at the latency of the "
         "original request, and excludes the evaluation judge. Faithful = at least 2 of the top-3 SHAP features named (tag + glossary alias) with the "
         "correct direction; a deterministic fallback counts as NOT faithful unless stated. Rates are mean ± std over repeats.\n",
         "## Ablation on explain50\n",
         "| mode | faithful | faithful, repeat 0 [95% CI] | faithful incl. fallback | fallback | mean revisions | unsupported sentences | "
         "explanations with ≥1 unsupported | NUMBER_MISMATCH sentences | latency median / p90 (s) | LLM calls / query | tokens / query |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["explain50"]:
        lo, hi = r["faithful_r0_ci"]
        L.append(f"| {r['mode']} | {r['faithful']} | {r['faithful_r0']:.0%} [{lo:.0%}, {hi:.0%}] | {r['faithful_incl_fallback']} | "
                 f"{r['fallback_rate']} | {r['mean_revisions']:.2f} | {r['unsupported_sentence_rate']} | {r['expl_with_unsupported']} | "
                 f"{r['number_mismatch_sentences']} | {r['latency_median_s']:.1f} / {r['latency_p90_s']:.1f} | "
                 f"{r['llm_calls_per_query']:.1f} | {r['tokens_per_query']:.0f} |")
    L.append("")
    for r in s["explain50"]:
        if r["mode"] == "llm_only" and r.get("llm_only_mae_vs_dft") is not None:
            L.append(f"LLM-only ΔHf estimates (no tools): MAE vs DFT **{r['llm_only_mae_vs_dft']:.3f} eV/atom** on {r['llm_only_estimates']} "
                     f"estimates, against **{s['system_mae_on_explain50']:.3f} eV/atom** for the system's out-of-fold ensemble on the "
                     "same 50 compositions.\n")
    oof = [r["out_of_fold_share"] for r in s["explain50"]]
    L.append(f"Out-of-fold share of the scored predictions: {min(oof):.0%} (must be 100%).\n")
    L += ["## Paired comparison (McNemar, exact, repeat 0, faithful yes/no)\n",
          "| comparison | n | faithful only in multi | faithful only in the other | p |", "|---|---|---|---|---|"]
    for k, t in s["mcnemar_repeat0"].items():
        L.append(f"| {k.replace('_', ' ')} | {t['n']} | {t['multi_only']} | {t['other_only']} | {t['p_value']:.3g} |")
    cc = s["critic_codes"]
    L += ["", f"## Critic codes in mode multi (share of {cc['n']} runs)\n",
          "First round: " + (", ".join(f"{k} {v:.0%}" for k, v in cc["first_round"].items()) or "none") + ".  ",
          "Last round: " + (", ".join(f"{k} {v:.0%}" for k, v in cc["last_round"].items()) or "none") + ".\n"]
    if "queries_nl" in s:
        q = s["queries_nl"]
        L += [f"## Orchestrator intent accuracy (queries_nl, {q['n']} queries)\n",
              "| | task | formulas | stability flag | all |", "|---|---|---|---|---|",
              f"| LLM intent (raw) | {q['raw_task_ok']} | {q['raw_formulas_ok']} | {q['raw_stability_ok']} | {q['raw_all_ok']} |",
              f"| after code validation | {q['final_task_ok']} | {q['final_formulas_ok']} | | {q['final_all_ok']} |", ""]
        if q["raw_errors_repeat0"]:
            L.append("Raw-intent errors at repeat 0: " + "; ".join(f"\"{e['query']}\" (gold {e['gold']}, got {e['raw']})"
                                                               for e in q["raw_errors_repeat0"]) + "\n")
    if "invalid_ood" in s:
        o = s["invalid_ood"]
        L += [f"## Refusal / warning behaviour (invalid_ood, {o['n']} inputs)\n", "| expected | correct |", "|---|---|"]
        for k in ("refuse", "warn", "answer_with_caveat", "overall"):
            if k in o:
                L.append(f"| {k} | {o[k]} |")
        if o.get("warn_explanations_echo_warning") is not None:
            L.append(f"\nExplanations of warned compositions that restate the warning: {o['warn_explanations_echo_warning']:.0%}.")
        if o["errors_repeat0"]:
            L.append("\nErrors at repeat 0: " + "; ".join(f"\"{e['query']}\" expected {e['expected']}, got {e['behaviour']}"
                                                       for e in o["errors_repeat0"]))
    L.append("")
    return "\n".join(L)
