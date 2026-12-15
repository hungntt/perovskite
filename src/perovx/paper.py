"""Phase 9: every table and figure the article needs -> reports/paper/ (Markdown + LaTeX tables, PDF figures).

Everything is rebuilt from saved artifacts only (no training, no LLM call):
    reports/ml/{benchmark.csv, benchmark_summary.csv, paired_stats.json, uncertainty_levels.json, deployed_choice.json}
    reports/xai/{importance_oof.csv, grouped_shap.csv, shap_oof.parquet}
    reports/system/{summary.json, spike_6a.json, ratings.json}, reports/case_studies/heldout_lanthanides.csv
A missing input becomes a "pending" line in the index instead of an error, so the command can run before the ratings exist.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from perovx.config import data_config, project_root

MODEL_NAMES = {"rf": "Random forest", "lightgbm": "LightGBM", "xgboost": "XGBoost"}
PROTOCOLS = {"P1": "P1 random rows", "P2": "P2 min of both orders (headline)", "P3": "P3 group k-fold by composition",
             "P4": "P4 order classification + regression", "P6": "P6 composition-only baseline"}
GROUP_LABELS = {"lanthanides": "lanthanides", "actinides": "actinides", "tm3d": "3d transition metals",
                "alkali_alkaline_earth": "alkali + alkaline earth", "noble_4d5d": "4d/5d noble metals"}
TEX = {"ΔHf": r"$\Delta H_f$", "Δ": r"$\Delta$", "±": r"$\pm$", "≥": r"$\geq$", "≤": r"$\leq$", "κ": r"$\kappa$", "μ": r"$\mu$",
       "τ": r"$\tau$", "×": r"$\times$", "|": r"$|$", "→": r"$\rightarrow$", "%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_"}


def paper_dir() -> Path:
    d = project_root() / "reports" / "paper"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _tex_escape(s) -> str:
    """Escape text for LaTeX; `code` spans become \\texttt{...}."""
    s = str(s)
    if "`" in s and s.count("`") % 2 == 0:
        parts = s.split("`")
        return "".join(_tex_plain(x) if i % 2 == 0 else r"\texttt{" + _tex_plain(x) + "}" for i, x in enumerate(parts))
    return _tex_plain(s)


def _tex_plain(s: str) -> str:
    out = []
    i = 0
    while i < len(s):
        if s.startswith("ΔHf", i):
            out.append(TEX["ΔHf"])
            i += 3
            continue
        out.append(TEX.get(s[i], s[i]))
        i += 1
    return "".join(out)


def tex_table(df: pd.DataFrame, caption: str, label: str, align: str | None = None) -> str:
    align = align or ("l" + "r" * (len(df.columns) - 1))
    L = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{_tex_escape(caption)}}}", rf"\label{{{label}}}",
         rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(_tex_escape(c) for c in df.columns) + r" \\", r"\midrule"]
    for row in df.itertuples(index=False):
        L.append(" & ".join(_tex_escape(v) for v in row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    L = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    L += ["| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(L) + "\n"


def _write(name: str, df: pd.DataFrame, caption: str, notes: str = "", align: str | None = None) -> str:
    d = paper_dir()
    (d / f"{name}.md").write_text(f"**{caption}**\n\n" + md_table(df) + (f"\n{notes}\n" if notes else ""), encoding="utf-8")
    full = caption + ((" " if caption.endswith(".") else ". ") + notes if notes else "")
    (d / f"{name}.tex").write_text(tex_table(df, full, f"tab:{name}", align), encoding="utf-8")
    return name


def _f(x, nd=3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------------------------- tables
def table_benchmark() -> list[str]:
    ml = project_root() / "reports" / "ml"
    s = pd.read_csv(ml / "benchmark_summary.csv")
    dep = json.loads((ml / "deployed_choice.json").read_text())["feature_set"]
    a = s[(s.feature_set == dep) & s.protocol.isin(PROTOCOLS)].copy()
    a["order"] = a.protocol.map(list(PROTOCOLS).index)
    a = a.sort_values(["order", "model"])
    t1 = pd.DataFrame({"protocol": a.protocol.map(PROTOCOLS), "model": a.model.map(MODEL_NAMES),
                       "n": a.n.astype(int), "MAE (eV/atom)": [f"{m:.3f} ± {sd:.3f}" for m, sd in zip(a.mae, a.mae_std)],
                       "RMSE (eV/atom)": [f"{m:.3f} ± {sd:.3f}" for m, sd in zip(a.rmse, a.rmse_std)],
                       "R²": [f"{m:.3f} ± {sd:.3f}" for m, sd in zip(a.r2, a.r2_std)]})
    b = s[(s.protocol == "P2") & (s.model == "lightgbm")].sort_values("mae")
    t2 = pd.DataFrame({"feature set": b.feature_set + np.where(b.feature_set == dep, " (deployed)", ""),
                       "MAE (eV/atom)": [f"{m:.3f} ± {sd:.3f}" for m, sd in zip(b.mae, b.mae_std)], "R²": [f"{m:.3f}" for m in b.r2]})
    unc = json.loads((ml / "uncertainty_levels.json").read_text())
    ens = unc["p2_ensemble_mean"]
    note = (f"Five-fold cross-validation, mean ± std over folds. The deployed K=10 ensemble of LightGBM on `{dep}` reaches "
            f"P2 MAE {ens['mae']:.3f} eV/atom, R² {ens['r2']:.3f}.")
    return [_write("table_benchmark", t1, f"Benchmark on feature set {dep} (out-of-fold)", note),
            _write("table_feature_sets_p2", t2, "P2 (min of both A/B orders), LightGBM, by feature set")]


def table_paired() -> str:
    p = json.loads((project_root() / "reports" / "ml" / "paired_stats.json").read_text())
    t = pd.DataFrame({"comparison": [r["comparison"] for r in p], "MAE a": [_f(r["mae_a"]) for r in p], "MAE b": [_f(r["mae_b"]) for r in p],
                      "Δ MAE [95% CI]": [f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]" for r in p],
                      "a better on": [f"{r['share_a_better']:.0%}" for r in p],
                      "p (Wilcoxon)": [f"{r['p_wilcoxon']:.1e}" for r in p], "n": [r["n_compositions"] for r in p]})
    return _write("table_paired_stats", t, "Paired comparisons (bootstrap CI over compositions, Wilcoxon signed-rank)",
                  align="p{5.6cm}rrrrrr")


def table_uncertainty() -> str:
    u = json.loads((project_root() / "reports" / "ml" / "uncertainty_levels.json").read_text())
    lv = u["mae_by_std_level_p2"]
    t = pd.DataFrame({"uncertainty level": list(lv), "compositions": [v["n"] for v in lv.values()],
                      "MAE (eV/atom)": [f"{v['mae']:.3f}" for v in lv.values()]})
    rho = u["spearman_std_vs_abs_error"]["ensemble_p2_chosen_order"]
    note = (f"Levels are tertiles of the out-of-fold ensemble std ({u['method']}); Spearman(std, |error|) = {rho:.2f} on the P2 "
            "chosen order. The level is relative, not a confidence interval.")
    return _write("table_uncertainty_levels", t, "MAE by uncertainty level (P2, out-of-fold)", note)


def table_p5() -> str:
    b = pd.read_csv(project_root() / "reports" / "ml" / "benchmark.csv")
    dep = json.loads((project_root() / "reports" / "ml" / "deployed_choice.json").read_text())["feature_set"]
    g = b[(b.feature_set == dep) & (b.model == "lightgbm")]
    rows = []
    for k in data_config().element_groups:
        r = g[(g.protocol == "P5-row") & (g.fold == k)].iloc[0]
        m = g[(g.protocol == "P5-min") & (g.fold == k)].iloc[0]
        rows.append({"held-out group": GROUP_LABELS.get(k, k), "rows": int(r.n), "MAE per row": f"{r.mae:.3f}",
                     "MAE min of both orders": f"{m.mae:.3f}", "R² (min)": f"{m.r2:.3f}"})
    return _write("table_p5_group_leaveout", pd.DataFrame(rows), "Element-group leave-out (P5), LightGBM")


def table_ablation() -> str | None:
    p = project_root() / "reports" / "system" / "summary.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    rows = []
    for r in s["explain50"]:
        lo, hi = r["faithful_r0_ci"]
        rows.append({"mode": r["mode"], "faithful": r["faithful"], "faithful r0 [95% CI]": f"{r['faithful_r0']:.0%} [{lo:.0%}, {hi:.0%}]",
                     "fallback": r["fallback_rate"], "unsupported sentences": r["unsupported_sentence_rate"],
                     "NUMBER_MISMATCH": r["number_mismatch_sentences"], "latency median (s)": f"{r['latency_median_s']:.1f}",
                     "LLM calls": f"{r['llm_calls_per_query']:.1f}"})
    tests = "; ".join(f"{k.replace('multi_vs_', 'multi vs ')}: p = {t['p_value']:.2g}" for k, t in s["mcnemar_repeat0"].items())
    note = (f"`{s['model']}`, 50 out-of-fold compositions × 3 repeats (temperature {s['repeat_temperature']}). Exact McNemar on "
            f"repeat 0: {tests}.")
    if s.get("judge_model"):
        note += f" Unsupported sentence: a deterministic Critic code, or the judge `{s['judge_model']}` finds no support in the evidence."
    llm = next((r for r in s["explain50"] if r["mode"] == "llm_only" and r.get("llm_only_mae_vs_dft") is not None), None)
    if llm:
        note += (f" LLM-only ΔHf estimates: MAE {llm['llm_only_mae_vs_dft']:.3f} eV/atom vs DFT, against "
                 f"{s['system_mae_on_explain50']:.3f} for the system.")
    return _write("table_ablation", pd.DataFrame(rows), "Explanation ablation on explain50", note, align="lrrrrrrr")


def table_queries() -> str | None:
    p = project_root() / "reports" / "system" / "summary.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    rows = []
    if "queries_nl" in s:
        q = s["queries_nl"]
        rows += [{"set": f"queries_nl ({q['n']})", "measure": "intent correct, LLM raw", "rate": q["raw_all_ok"]},
                 {"set": f"queries_nl ({q['n']})", "measure": "intent correct, after code validation", "rate": q["final_all_ok"]}]
    if "invalid_ood" in s:
        o = s["invalid_ood"]
        rows += [{"set": f"invalid_ood ({o['n']})", "measure": f"correct behaviour: {k}", "rate": o[k]}
                 for k in ("refuse", "warn", "answer_with_caveat", "overall") if k in o]
    return _write("table_queries", pd.DataFrame(rows), "Intent accuracy and refusal behaviour (3 repeats)") if rows else None


def table_models() -> str | None:
    p = project_root() / "reports" / "system" / "models.json"
    if not p.exists():
        return None
    c = json.loads(p.read_text())
    if len(c["models"]) < 2:
        return None
    rows, mae, single, critic_same = [], [], [], True
    for model, m in c["models"].items():
        for r in m["explain50"]:
            fl = r.get("critic_flagged_first_draft")
            rows.append({"model": model, "mode": r["mode"], "faithful": r["faithful"], "fallback": r["fallback_rate"],
                         "Critic flagged": "" if fl is None else f"{fl:.0%}", "with unsupported": r["expl_with_unsupported"],
                         "NUMBER_MISMATCH": r["number_mismatch_sentences"], "latency (s)": f"{r['latency_median_s']:.1f}"})
            if r["mode"] == "multi" and fl:
                critic_same = False
        lo = next((r.get("llm_only_mae_vs_dft") for r in m["explain50"] if r["mode"] == "llm_only"), None)
        if lo is not None:
            mae.append(f"{model} {lo:.3f}")
        t, tc = (m.get(k, {}).get("multi_vs_single") for k in ("mcnemar_repeat0", "mcnemar_clean_repeat0"))
        if t and tc:
            single.append(f"{model} p = {t['p_value']:.2g} / {tc['p_value']:.2g}")
        nc = [m.get(k, {}).get("multi_vs_multi_nocritic") for k in ("mcnemar_repeat0", "mcnemar_clean_repeat0")]
        if any(x and (x["multi_only"] or x["other_only"]) for x in nc):
            critic_same = False
    sys_mae = next((m["system_mae_on_explain50"] for m in c["models"].values() if m.get("system_mae_on_explain50") is not None), None)
    note = (f"Same tools, prompts, Critic and scoring; only the LLM changes. Judge `{c['judge']}` for every model. 50 out-of-fold "
            "compositions × 3 repeats; latency is the median per query. Exact McNemar on repeat 0, multi vs single "
            f"(faithful / no unsupported sentence): {'; '.join(single)}.")
    if critic_same:
        note += " The Critic flagged no first draft, so multi and multi_nocritic give the same explanations for every model."
    if mae:
        note += f" LLM-only ΔHf MAE vs DFT (eV/atom): {'; '.join(mae)}"
        note += f"; the system's is {sys_mae:.3f} whichever LLM writes the text." if sys_mae is not None else "."
    return _write("table_models", pd.DataFrame(rows), "Explanation quality with three open-weight LLMs (explain50)", note,
                  align="llrrrrrr")


def table_judge_agreement() -> str | None:
    p = project_root() / "reports" / "system" / "models.json"
    if not p.exists():
        return None
    a = json.loads(p.read_text()).get("judge_agreement")
    if not a:
        return None
    rows = [{"mode": r["mode"], "sentences judged": r["sentences"], "agreement": "n/a" if r["agreement"] is None else f"{r['agreement']:.0%}",
             "Cohen's κ": _f(r["kappa"], 2),
             f"unsupported ({a['prev_judge']})": "n/a" if r["prev_unsupported"] is None else f"{r['prev_unsupported']:.0%}",
             f"unsupported ({a['judge']})": "n/a" if r["unsupported"] is None else f"{r['unsupported']:.0%}"} for r in a["modes"]]
    return _write("table_judge_agreement", pd.DataFrame(rows),
                  f"Evaluation judge: {a['prev_judge']} (self-judging) vs {a['judge']} on the {a['model']} explanations",
                  "Non-SHAP sentences only; the judge's verdict alone, without the deterministic Critic codes. κ is n/a when both "
                  "judges give a single class.")


def table_ratings() -> str | None:
    p = project_root() / "reports" / "system" / "ratings.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    rows = [{"measure": "Cohen's κ, faithful (y/n)", "value": f"{r['kappa_faithful']:.2f}"},
            {"measure": "raw agreement, faithful", "value": f"{r['percent_agreement_faithful']:.0%}"}]
    rows += [{"measure": f"weighted κ, {k.replace('weighted_kappa_', '').replace('_', ' ')}", "value": _f(r[k], 2)}
             for k in r if k.startswith("weighted_kappa_")]
    rows += [{"measure": f"consensus faithful, {m}", "value": "n/a" if v["faithful"] is None else f"{v['faithful']:.0%}"}
             for m, v in r["consensus_faithful_by_mode"].items()]
    return _write("table_rater_agreement", pd.DataFrame(rows), f"Human rating ({r['rated_by_both']} items rated by both raters)")


def table_critic_stress() -> str | None:
    p = project_root() / "reports" / "system" / "critic_stress.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    t = pd.DataFrame({"corruption": [k.replace("_", " ") for k in s["by_corruption"]],
                      "expected Critic code": [v["expected_code"] for v in s["by_corruption"].values()],
                      "explanations": [v["applicable"] for v in s["by_corruption"].values()],
                      "detected": ["n/a" if v["detected"] is None else f"{v['detected']:.0%}" for v in s["by_corruption"].values()]})
    return _write("table_critic_stress", t, "Critic sensitivity: controlled corruptions of the multi explanations",
                  f"False positives on the {s['n_explanations']} clean explanations: {s['false_positive_rate']:.0%}.")


def _pc(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"


def table_jury() -> str | None:
    p = project_root() / "reports" / "system" / "jury.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    rows = [{"model": r["model"], "panel": ", ".join(r["panel_judges"]), "mode": r["mode"], "n": r["n"], "faithful (panel)": _pc(r["faithful"]),
             "faithful (automatic)": _pc(r["auto_faithful"]), "with unsupported (panel)": _pc(r["any_unsupported"]),
             "with unsupported (automatic)": _pc(r["auto_any_unsupported"]), "with chemistry error (panel)": _pc(r["any_chem_error"])}
            for r in j["panel"]]
    judges = ", ".join(f"{k} ({v})" for k, v in j["judges"].items())
    return _write("table_jury", pd.DataFrame(rows), "LLM judge panel vs the automatic metrics (repeat 0 of explain50)",
                  f"Judges: {judges}. Each generator is scored by the judges from the other model families that passed the "
                  "seeded-error test (majority vote). "
                  "Automatic: rule-based faithfulness; Critic codes plus the fixed evaluation judge for unsupported sentences.")


def table_jury_seeded() -> str | None:
    p = project_root() / "reports" / "system" / "jury.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    s = j.get("seeded")
    if not s:
        return None
    pa = (j.get("persona_ablation") or {}).get("by_corruption", {})
    rows = []
    for kind, r in s["table"].items():
        if kind == "clean":
            continue
        row = {"seeded error": kind.replace("_", " "), "explanations": r["applicable"]}
        row.update({jd: _pc(r[jd]["detected"]) for jd in s["judges"]})
        row["panel"] = _pc(r.get("panel", {}).get("detected"))
        if "panel_qualified" in r:
            row["panel (qualified)"] = _pc(r["panel_qualified"]["detected"])
        if pa:
            row[f"{j['persona_ablation']['judge']} without persona"] = _pc(pa.get(kind, {}).get("no_persona"))
        rows.append(row)
    cl = s["table"]["clean"]
    clean = {"seeded error": "none (clean): with unsupported", "explanations": rows[0]["explanations"] if rows else ""}
    clean.update({jd: _pc(cl[jd]["any_unsupported"]) for jd in s["judges"]})
    clean["panel"] = _pc(cl.get("panel", {}).get("any_unsupported"))
    if "panel_qualified" in cl:
        clean["panel (qualified)"] = _pc(cl["panel_qualified"].get("any_unsupported"))
    if pa:
        clean[f"{j['persona_ablation']['judge']} without persona"] = _pc(pa.get("clean_any_unsupported", {}).get("no_persona"))
    rows.append(clean)
    return _write("table_jury_seeded", pd.DataFrame(rows), f"LLM judges on seeded errors ({s['model']} multi explanations)",
                  "Detection rate of the label each error should change. For true chemistry (a correct statement, the control) the "
                  "rate is how often it is wrongly called a chemistry error.")


def table_heldout() -> str | None:
    p = project_root() / "reports" / "case_studies" / "heldout_lanthanides.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    t = pd.DataFrame({"compound": d.formula, "DFT ΔHf": d.dft.map(_f), "held-out ΔHf": d.leaveout.map(_f),
                      "abs. error": d.abs_err_leaveout.map(_f), "out-of-fold ΔHf": d.oof.map(_f), "abs. error (oof)": d.abs_err_oof.map(_f),
                      "warnings": d.warnings.str.replace(r"[\[\]']", "", regex=True)})
    note = (f"MAE {d.abs_err_leaveout.mean():.3f} eV/atom with every lanthanide held out vs {d.abs_err_oof.mean():.3f} out-of-fold; "
            f"an out-of-domain warning fired on {int((d.warnings != '[]').sum())} of {len(d)}.")
    return _write("table_heldout_lanthanides", t, "Held-out-element demo: lanthanides", note)


# ---------------------------------------------------------------------------------------------- figures
def figures_pdf() -> list[str]:
    from perovx.data.build import load_dataset
    from perovx.models import figures as mfig
    from perovx.xai import figures as xfig
    from perovx.xai.glossary import load_glossary

    d, out = project_root() / "reports", []
    pd_dir = paper_dir()
    dep = json.loads((d / "ml" / "deployed_choice.json").read_text())["feature_set"]
    gl = load_glossary()
    # P5 chart
    b = pd.read_csv(d / "ml" / "benchmark.csv")
    g = b[(b.feature_set == dep) & (b.model == "lightgbm")]
    groups = list(data_config().element_groups)
    bars = pd.DataFrame({"group": groups,
                         "mae_row": [float(g[(g.protocol == "P5-row") & (g.fold == k)].mae.iloc[0]) for k in groups],
                         "mae_min": [float(g[(g.protocol == "P5-min") & (g.fold == k)].mae.iloc[0]) for k in groups],
                         "n_rows": [int(g[(g.protocol == "P5-row") & (g.fold == k)].n.iloc[0]) for k in groups]})
    s = pd.read_csv(d / "ml" / "benchmark_summary.csv")
    p2 = float(s[(s.protocol == "P2") & (s.feature_set == dep) & (s.model == "lightgbm")].mae.iloc[0])
    mfig.group_leaveout_bars(bars, p2, f"Element-group leave-out, LightGBM {dep}", pd_dir / "fig_p5_group_leaveout.pdf")
    out.append("fig_p5_group_leaveout.pdf")
    # parity and error vs std (out-of-fold ensemble)
    oof = pd.read_parquet(d / "ml" / "oof_ensemble.parquet")
    mfig.error_vs_std((oof["mean"] - oof["dhf"]).abs().to_numpy(), oof["std"].to_numpy(),
                      f"|error| vs ensemble std, {dep} (out-of-fold, all rows)", pd_dir / "fig_error_vs_std.pdf")
    out.append("fig_error_vs_std.pdf")
    # SHAP bar, beeswarm, grouped
    imp = pd.read_csv(d / "xai" / "importance_oof.csv")
    n_show = min(15, len(imp))
    top = list(imp.feature_id[:n_show])
    xfig.bar_h([gl.label(f) for f in top], imp.mean_abs_shap[:n_show].to_numpy(), f"Mean |SHAP|, out-of-fold, {dep}",
               "mean |SHAP| (eV/atom): contribution to the model's prediction", pd_dir / "fig_shap_bar.pdf")
    out.append("fig_shap_bar.pdf")
    sh_all = pd.read_parquet(d / "xai" / "shap_oof.parquet")
    feats = [c for c in sh_all.columns if c not in ("entry_id", "fold", "base_value", "prediction")]
    ds = load_dataset().set_index("entry_id")
    X = ds.loc[sh_all.entry_id, feats].reset_index(drop=True)
    xfig.beeswarm(sh_all[feats], X, top[:12], {f: gl.label(f) for f in feats}, f"SHAP values, out-of-fold, {dep}",
                  pd_dir / "fig_shap_beeswarm.pdf")
    out.append("fig_shap_beeswarm.pdf")
    gs = pd.read_csv(d / "xai" / "grouped_shap.csv")
    g_labels = {"a_site_electronic": "A-site electronic", "b_site_electronic": "B-site electronic", "size_geometry": "size / geometry",
                "electronegativity": "electronegativity"}
    xfig.bar_h([g_labels.get(x, x) for x in gs.group], gs.share.to_numpy(), "Grouped SHAP: share of total mean |SHAP|, out-of-fold",
               "share of summed mean |SHAP|", pd_dir / "fig_grouped_shap.pdf", fmt="{:.1%}", figsize=(7.2, 2.8))
    out.append("fig_grouped_shap.pdf")
    return out


def write_paper() -> Path:
    made, pending = [], []
    made += table_benchmark()
    made += [table_paired(), table_uncertainty(), table_p5()]
    for fn, what in ((table_ablation, "ablation (run `perovx eval run` and `perovx eval report`)"),
                     (table_queries, "intent and refusal table (Phase 7 runs)"),
                     (table_models, "model comparison (`perovx eval run --models all`, then `perovx eval report`)"),
                     (table_judge_agreement, "judge agreement (`perovx eval rescore --online` after a judge change)"),
                     (table_critic_stress, "Critic sensitivity test (`perovx eval critic-stress`)"),
                     (table_jury, "LLM judge panel (`perovx eval jury`)"),
                     (table_jury_seeded, "LLM judges on seeded errors (`perovx eval jury`)"),
                     (table_ratings, "rater agreement (collect the two rating sheets, then `perovx eval ratings-import`)"),
                     (table_heldout, "held-out demo (`perovx case-study`)")):
        name = fn()
        (made.append(name) if name else pending.append(what))
    figs = figures_pdf()
    L = [f"# Paper artifacts ({date.today().isoformat()})\n",
         "Regenerated by `perovx paper` from saved artifacts only (no training, no LLM call). Each table exists as Markdown (`.md`) "
         "and as a booktabs LaTeX table (`.tex`, needs `\\usepackage{booktabs}`); figures are PDF.\n", "## Tables\n"]
    L += [f"- [{n}]({n}.md) / [{n}.tex]({n}.tex)" for n in made]
    L += ["", "## Figures\n"] + [f"- [{f}]({f})" for f in figs]
    if pending:
        L += ["", "## Pending\n"] + [f"- {p}" for p in pending]
    p = paper_dir() / "README.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p
