"""perovx command line. Heavy imports are deferred into the commands."""
from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="Explainable multi-agent system for dHf of ABO3 perovskites.")
data_app = typer.Typer(no_args_is_help=True, help="Dataset download and curation.")
ml_app = typer.Typer(no_args_is_help=True, help="ML benchmark and model export.")
app.add_typer(data_app, name="data")
xai_app = typer.Typer(no_args_is_help=True, help="SHAP analysis and the feature glossary.")
app.add_typer(ml_app, name="ml")
app.add_typer(xai_app, name="xai")
llm_app = typer.Typer(no_args_is_help=True, help="LLM backend (configs/llm.yaml).")
eval_app = typer.Typer(no_args_is_help=True, help="Phase 6a spike and Phase 7 system evaluation.")
app.add_typer(llm_app, name="llm")
app.add_typer(eval_app, name="eval")


@data_app.command("download")
def data_download(force: bool = typer.Option(False, help="Re-fetch even if the file verifies.")) -> None:
    """Fetch data/raw/emery.csv, verify md5 and sha256, write data/raw/SOURCE.md. Idempotent."""
    from perovx.data.download import download

    download(force=force)


@data_app.command("build")
def data_build() -> None:
    """Curate, add rule-based oxidation states, radii and features, assign folds, freeze the dataset (v1.1)."""
    from perovx.data.build import build

    build()


@ml_app.command("benchmark")
def ml_benchmark(
    quick: bool = typer.Option(False, help="Smoke run: fewer trees, LightGBM only."),
    tune: bool = typer.Option(False, help="Run the nested Optuna tuning stage as well."),
    models: str = typer.Option("rf,lightgbm,xgboost", help="Comma-separated model kinds. LightGBM must be included."),
) -> None:
    """Run protocols P1-P6, write reports/ml/*."""
    from perovx.models.benchmark import run_benchmark

    run_benchmark(quick=quick, tune=tune, models=tuple(m.strip() for m in models.split(",") if m.strip()))


@ml_app.command("train")
def ml_train() -> None:
    """Export every bundle: fold0..fold4 (each without its fold), deployed, leaveout_<group>; eval_fold0 = fold0."""
    from perovx.models.export import export_models

    export_models()


@app.command("predict")
def predict_cmd(
    text: str = typer.Argument(..., help='Composition, e.g. "SrTiO3", "TiSrO3", "Sr, Ti" or "A=Sr, B=Ti"'),
    question: str = typer.Option("", help='Optional question, e.g. "Is it stable?": triggers the stability policy note'),
    variant: str = typer.Option(None, help='Model variant, e.g. "leaveout_lanthanides" (Phase 8 demo) or "deployed"'),
    explain: bool = typer.Option(True, help="Show the top SHAP features"),
    as_json: bool = typer.Option(False, "--json", help="Print the raw tool outputs as JSON"),
) -> None:
    """Deterministic prediction (no LLM): formation enthalpy of both A/B orders, uncertainty level, DFT reference, warnings."""
    import json as _json

    from perovx.tools import formula

    parsed = formula.parse(text)
    if not parsed.ok:  # refusals import and load nothing heavy
        from perovx.tools.render import render_refusal

        typer.echo(_json.dumps({"refused": parsed.model_dump()}, indent=2, ensure_ascii=False) if as_json else render_refusal(parsed))
        raise typer.Exit(code=2)
    from perovx.runtime import default_context
    from perovx.tools import render

    out = default_context().run_tools(parsed, question=question, variant=variant, explain=explain)
    if as_json:
        typer.echo(_json.dumps(out.dump(), indent=2, ensure_ascii=False, default=float))
    else:
        typer.echo(render.render_prediction(parsed, out.prediction, out.dft, out.policy, out.validation, out.evidence))


@xai_app.command("report")
def xai_report() -> None:
    """Out-of-fold SHAP, grouped SHAP, permutation importance, partial dependence, trend table -> reports/xai/."""
    from perovx.xai.global_analysis import run_xai_report

    run_xai_report()


@xai_app.command("chem-trends")
def xai_chem_trends() -> None:
    """The draft expected chemical trends (for the chemists): report -> reports/xai/chem_trends_draft.md, review sheet ->
    ratings/chem_trends_review.xlsx. Nothing is used by the system until `perovx xai chem-adopt`."""
    from perovx.xai.chem_trends import draft_report, export_review_sheet

    out = draft_report()
    typer.echo(f"[chem] {out['n_features']} features: {out['n_with_trend']} with a proposed trend; agree with the model's global "
               f"trend: {out['agree_with_model']}; would-be conflicts in explain50 top-3: {out['would_be_conflicts']['items_with_conflict']}")
    typer.echo(f"wrote {export_review_sheet()}")


@xai_app.command("chem-adopt")
def xai_chem_adopt(
    sheet: str = typer.Option("ratings/chem_trends_review.xlsx", help="The review sheet filled by the chemists"),
    dry_run: bool = typer.Option(False, help="Show what would change without writing the glossary"),
) -> None:
    """Copy the trends the chemists confirmed (agree = y, or a corrected trend) into feature_glossary.yaml chem_expected_trend."""
    from perovx.config import project_root
    from perovx.xai.chem_trends import adopt

    changes = adopt(project_root() / sheet, dry_run=dry_run)
    for c in changes:
        typer.echo(f"  {c['feature_id']}: {c['old']} -> {c['new']} ({c['reviewer']})")
    typer.echo(f"[chem] {len(changes)} trends {'would be' if dry_run else ''} adopted. The evidence packs change: rerun the evaluation "
               "(`perovx eval run`) before comparing with earlier results.")


@llm_app.command("check")
def llm_check(
    models: str = typer.Option(None, help='Models to check: "all" (every benchmark model and the judge), "a,b", '
                                          "or omitted for the deliverable model"),
) -> None:
    """One tiny request per model: prints where the key came from, the answering model, tokens and latency. Never the key."""
    from perovx.agents.llm import LLMClient, LLMError
    from perovx.config import judge_config, llm_config_for
    from perovx.eval.run_system import resolve_models

    cfgs = [llm_config_for(m) for m in resolve_models(models)]
    if models == "all":
        cfgs.append(judge_config())
    failed = False
    for cfg in cfgs:
        try:
            info = LLMClient(cfg).check()
        except LLMError as e:
            typer.echo(f"LLM check failed for {cfg.model}: {e}")
            failed = True
            continue
        for k, v in info.items():
            typer.echo(f"{k}: {v}")
        failed |= not info["content_ok"]
    if failed:
        raise typer.Exit(code=1)


@app.command("ask")
def ask_cmd(
    query: str = typer.Argument(..., help='e.g. "Why is the formation enthalpy of LaCoO3 so negative?"'),
    mode: str = typer.Option("multi", help="multi | multi_nocritic | single | llm_only"),
    variant: str = typer.Option(None, help='Model variant, e.g. "leaveout_lanthanides"'),
    as_json: bool = typer.Option(False, "--json", help="Print the full FinalResponse as JSON"),
) -> None:
    """The multi-agent system: Orchestrator -> tools -> Predictor -> Explainer <-> Critic -> compose."""
    from perovx.agents.graph import Agents

    resp, recs = Agents().ask(query, mode=mode, variant=variant)
    if as_json:
        typer.echo(resp.model_dump_json(indent=2))
    else:
        typer.echo(resp.text)
        typer.echo(f"\n[trace {resp.trace_id}; {len(recs)} LLM calls; model {resp.llm_model}; mode {mode}]")


@app.command("case-study")
def case_study(
    heldout: bool = typer.Option(True, help="Also run the held-out-lanthanides demo (leaveout_lanthanides, 10 compounds)"),
    cases: str = typer.Option("SrTiO3,BaTiO3,LaMnO3,LaCoO3"),
) -> None:
    """Phase 8: case studies and the held-out-element demo -> reports/case_studies/."""
    from perovx.eval.case_studies import run_case_studies, run_heldout

    p = run_case_studies(tuple(c.strip() for c in cases.split(",") if c.strip()))
    typer.echo(p.read_text(encoding="utf-8"))
    if heldout:
        h = run_heldout()
        typer.echo("\n".join(h.read_text(encoding="utf-8").splitlines()[:20]))


@app.command("release")
def release_cmd(reproduction: bool = typer.Option(True, help="Include the LLM cache and the Phase 7 run rows")) -> None:
    """Phase 8.5: release/perovx-<version>/ (dataset CSV, data card, licences, sdist, USAGE.md, SHA256SUMS)."""
    from perovx.release import build_release

    out = build_release(include_reproduction=reproduction)
    for p in sorted(out.rglob("*")):
        if p.is_file() and "runs" not in p.parts:
            typer.echo(f"{p.relative_to(out.parent)}  ({p.stat().st_size / 1e6:.2f} MB)")


@app.command("paper")
def paper_cmd() -> None:
    """Phase 9: every table (Markdown + LaTeX) and figure (PDF) of the article -> reports/paper/."""
    from perovx.paper import write_paper

    typer.echo(write_paper().read_text(encoding="utf-8"))


@eval_app.command("make-sets")
def eval_make_sets(overwrite: bool = typer.Option(False, help="Replace frozen sets (only if you mean it)")) -> None:
    """Freeze explain50, dev20, queries_nl, invalid_ood into data/eval/ with a sha256 manifest."""
    from perovx.eval.nl_sets import write_nl_sets
    from perovx.eval.sets import make_explain_sets

    make_explain_sets(overwrite=overwrite)
    write_nl_sets()


@eval_app.command("spike")
def eval_spike(efforts: str = typer.Option("none,low", help="Reasoning efforts to compare")) -> None:
    """Phase 6a: Explainer spike on dev20 -> reports/system/spike_6a.{md,json}."""
    from perovx.eval.spike import run_spike

    run_spike(efforts=tuple(e.strip() for e in efforts.split(",")))
    from perovx.config import project_root

    typer.echo((project_root() / "reports" / "system" / "spike_6a.md").read_text(encoding="utf-8"))


@eval_app.command("run")
def eval_run(
    sets: str = typer.Option("explain50,queries_nl,invalid_ood"),
    modes: str = typer.Option("multi,multi_nocritic,single,llm_only"),
    repeats: int = typer.Option(3),
    workers: int = typer.Option(None, help="Concurrent LLM requests (default: configs/llm.yaml concurrency)"),
    offline: bool = typer.Option(False, help="Cache only: no new LLM calls"),
    limit: int = typer.Option(None, help="Only the first N items per set (smoke test)"),
    models: str = typer.Option(None, help='"all" (configs/llm.yaml benchmark_models), "a,b", or omitted for the deliverable model'),
) -> None:
    """Phase 7 runs (resumable): reports/system/runs/<model>/*.jsonl."""
    from perovx.config import llm_config
    from perovx.eval.run_system import estimate_minutes, resolve_models, run_all

    s = tuple(x.strip() for x in sets.split(","))
    m = tuple(x.strip() for x in modes.split(","))
    ms = resolve_models(models)
    n_e = (limit or 50) * len(m) * repeats * len(ms) if "explain50" in s else 0
    n_q = (((limit or 40) if "queries_nl" in s else 0) + ((limit or 30) if "invalid_ood" in s else 0)) * repeats * len(ms)
    typer.echo(f"[eval] up to {n_e} explanation runs + {n_q} query runs; estimated wall time "
               f"{estimate_minutes(n_e, n_q, workers or llm_config().concurrency):.0f} min before caching")
    res = run_all(sets=s, modes=m, repeats=repeats, workers=workers, offline=offline, limit=limit, models=ms)
    typer.echo(f"[eval] finished {res['runs']} runs in {res['minutes']:.1f} min, {len(res['errors'])} errors")
    for e in res["errors"][:10]:
        typer.echo(f"  {e}")


@eval_app.command("rescore")
def eval_rescore(
    models: str = typer.Option(None, help='"all", "a,b", or omitted for every model with runs'),
    online: bool = typer.Option(False, help="Let the judge make new calls (needed after the judge model changes)"),
    workers: int = typer.Option(None, help="Concurrent judge requests"),
) -> None:
    """Recompute explain50 scores from the stored explanations with the current scoring code and judge (cache only by default)."""
    from perovx.eval.run_system import rescore_explain, resolve_models

    rescore_explain(models=resolve_models(models) if models else None, online=online, workers=workers)


@eval_app.command("critic-stress")
def eval_critic_stress() -> None:
    """Corrupt the multi explanations in 8 controlled ways; detection rate per Critic code -> reports/system/critic_stress.md."""
    from perovx.config import project_root
    from perovx.eval.critic_stress import run_stress

    run_stress()
    typer.echo((project_root() / "reports" / "system" / "critic_stress.md").read_text(encoding="utf-8"))


@eval_app.command("report")
def eval_report() -> None:
    """Phase 7 tables from reports/system/runs -> ablation.{md,csv}, summary.json (deliverable model), models.{md,csv} (comparison)."""
    from perovx.config import project_root
    from perovx.eval.report import write_report

    write_report()
    typer.echo((project_root() / "reports" / "system" / "ablation.md").read_text(encoding="utf-8"))


@eval_app.command("ratings-export")
def eval_ratings_export() -> None:
    """Blinded, shuffled rating sheets for 2 raters -> ratings/rater_{1,2}.xlsx (+ key.csv, not for raters)."""
    from perovx.eval.ratings import export_sheets

    for p in export_sheets():
        typer.echo(f"wrote {p}")


@eval_app.command("ratings-import")
def eval_ratings_import() -> None:
    """Kappa, disagreements, consensus faithfulness -> reports/system/ratings.{md,json}."""
    from perovx.config import project_root
    from perovx.eval.ratings import import_ratings

    import_ratings()
    typer.echo((project_root() / "reports" / "system" / "ratings.md").read_text(encoding="utf-8"))


@eval_app.command("jury")
def eval_jury(
    models: str = typer.Option("all", help='Generators whose explanations are rated: "all", "a,b", or "" for the deliverable model'),
    judges: str = typer.Option("", help="Comma-separated judges (default: every configs/llm.yaml jury.judges entry)"),
    runs: str = typer.Option("main,repeat,seeded,seeded_nopersona", help="Rating runs to make"),
    workers: int = typer.Option(12, help="Concurrent judge requests"),
    offline: bool = typer.Option(False, help="Cache only: no new LLM calls"),
) -> None:
    """LLM judge panel on the human-sheet items, plus self-consistency, seeded errors and a persona ablation (resumable)
    -> reports/system/jury/<judge>/*.jsonl, then reports/system/jury.md."""
    from perovx.eval.jury import report, run_jury
    from perovx.eval.run_system import resolve_models

    js = [j.strip() for j in judges.split(",") if j.strip()] or None
    res = run_jury(resolve_models(models), js, tuple(r.strip() for r in runs.split(",") if r.strip()), workers=workers, offline=offline)
    typer.echo(f"[jury] {res['done']} ratings made in {res['minutes']:.1f} min, {len(res['errors'])} errors")
    report()


@eval_app.command("jury-report")
def eval_jury_report() -> None:
    """Judge-panel tables from reports/system/jury/ -> reports/system/jury.{md,json}, ratings/jury_panel.csv."""
    from perovx.config import project_root
    from perovx.eval.jury import report

    report()
    typer.echo((project_root() / "reports" / "system" / "jury.md").read_text(encoding="utf-8"))


@eval_app.command("all")
def eval_all(offline: bool = typer.Option(True, help="Regenerate from the cache only (default)")) -> None:
    """Regenerate every Phase 7 table from cache: runs of every model (offline) -> rescore -> report -> Critic stress test -> rating sheets."""
    from perovx.eval.critic_stress import run_stress
    from perovx.eval.ratings import export_sheets
    from perovx.eval.report import write_report
    from perovx.eval.run_system import rescore_explain, run_all, run_models

    res = run_all(offline=offline, models=run_models() or None)
    if res["errors"]:
        typer.echo(f"[eval] {len(res['errors'])} runs could not be regenerated (not in cache): {res['errors'][:3]}")
    rescore_explain()
    write_report()
    run_stress()
    export_sheets()
    from perovx.eval.jury import jury_dir, report as jury_report

    if any(jury_dir().glob("*/*.jsonl")):
        jury_report()
    typer.echo("[eval] reports/system/ablation.md, summary.json, critic_stress.md, jury.md, ratings/rater_*.xlsx regenerated")


if __name__ == "__main__":
    app()
