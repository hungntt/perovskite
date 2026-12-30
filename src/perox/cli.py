"""PeroX command line. Heavy imports are deferred into the commands."""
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
eval_app = typer.Typer(no_args_is_help=True, help="System evaluation.")
app.add_typer(llm_app, name="llm")
app.add_typer(eval_app, name="eval")


@data_app.command("download")
def data_download(force: bool = typer.Option(False, help="Re-fetch even if the file verifies.")) -> None:
    """Fetch data/raw/emery.csv, verify md5 and sha256, write data/raw/SOURCE.md. Idempotent."""
    from perox.data.download import download

    download(force=force)


@data_app.command("build")
def data_build() -> None:
    """Curate, add rule-based oxidation states, radii and features, assign folds, freeze the dataset (v1.1)."""
    from perox.data.build import build

    build()


@ml_app.command("benchmark")
def ml_benchmark(
    quick: bool = typer.Option(False, help="Smoke run: fewer trees, LightGBM only."),
    tune: bool = typer.Option(False, help="Run the nested Optuna tuning stage as well."),
    models: str = typer.Option("rf,lightgbm,xgboost", help="Comma-separated model kinds. LightGBM must be included."),
) -> None:
    """Run protocols P1-P6, write reports/ml/*."""
    from perox.models.benchmark import run_benchmark

    run_benchmark(quick=quick, tune=tune, models=tuple(m.strip() for m in models.split(",") if m.strip()))


@ml_app.command("train")
def ml_train() -> None:
    """Export every bundle: fold0..fold4 (each without its fold), deployed, leaveout_<group>; eval_fold0 = fold0."""
    from perox.models.export import export_models

    export_models()


@app.command("predict")
def predict_cmd(
    text: str = typer.Argument(..., help='Composition, e.g. "SrTiO3", "TiSrO3", "Sr, Ti" or "A=Sr, B=Ti"'),
    question: str = typer.Option("", help='Optional question, e.g. "Is it stable?": triggers the stability policy note'),
    variant: str = typer.Option(None, help='Model variant, e.g. "leaveout_lanthanides" or "deployed"'),
    explain: bool = typer.Option(True, help="Show the top SHAP features"),
    as_json: bool = typer.Option(False, "--json", help="Print the raw tool outputs as JSON"),
) -> None:
    """Deterministic prediction (no LLM): formation enthalpy of both A/B orders, uncertainty level, DFT reference, warnings."""
    import json as _json

    from perox.tools import formula

    parsed = formula.parse(text)
    if not parsed.ok:  # refusals import and load nothing heavy
        from perox.tools.render import render_refusal

        typer.echo(_json.dumps({"refused": parsed.model_dump()}, indent=2, ensure_ascii=False) if as_json else render_refusal(parsed))
        raise typer.Exit(code=2)
    from perox.runtime import default_context
    from perox.tools import render

    out = default_context().run_tools(parsed, question=question, variant=variant, explain=explain)
    if as_json:
        typer.echo(_json.dumps(out.dump(), indent=2, ensure_ascii=False, default=float))
    else:
        typer.echo(render.render_prediction(parsed, out.prediction, out.dft, out.policy, out.validation, out.evidence))


@xai_app.command("report")
def xai_report() -> None:
    """Out-of-fold SHAP, grouped SHAP, permutation importance, partial dependence, trend table -> reports/xai/."""
    from perox.xai.global_analysis import run_xai_report

    run_xai_report()


@llm_app.command("check")
def llm_check(
    models: str = typer.Option(None, help='Models to check: "all" (every benchmark model and the judge), "a,b", '
                                          "or omitted for the deliverable model"),
) -> None:
    """One tiny request per model: prints where the key came from, the answering model, tokens and latency. Never the key."""
    from perox.agents.llm import LLMClient, LLMError
    from perox.config import judge_config, llm_config_for
    from perox.eval.run_system import resolve_models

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
    from perox.agents.graph import Agents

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
    """case studies and the held-out-element demo -> reports/case_studies/."""
    from perox.eval.case_studies import run_case_studies, run_heldout

    p = run_case_studies(tuple(c.strip() for c in cases.split(",") if c.strip()))
    typer.echo(p.read_text(encoding="utf-8"))
    if heldout:
        h = run_heldout()
        typer.echo("\n".join(h.read_text(encoding="utf-8").splitlines()[:20]))


@eval_app.command("make-sets")
def eval_make_sets(overwrite: bool = typer.Option(False, help="Replace frozen sets (only if you mean it)")) -> None:
    """Freeze explain50, dev20, queries_nl, invalid_ood into data/eval/ with a sha256 manifest."""
    from perox.eval.nl_sets import write_nl_sets
    from perox.eval.sets import make_explain_sets

    make_explain_sets(overwrite=overwrite)
    write_nl_sets()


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
    """runs (resumable): reports/system/runs/<model>/*.jsonl."""
    from perox.config import llm_config
    from perox.eval.run_system import estimate_minutes, resolve_models, run_all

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
    from perox.eval.run_system import rescore_explain, resolve_models

    rescore_explain(models=resolve_models(models) if models else None, online=online, workers=workers)


@eval_app.command("critic-stress")
def eval_critic_stress() -> None:
    """Corrupt the multi explanations in 8 controlled ways; detection rate per Critic code -> reports/system/critic_stress.md."""
    from perox.config import project_root
    from perox.eval.critic_stress import run_stress

    run_stress()
    typer.echo((project_root() / "reports" / "system" / "critic_stress.md").read_text(encoding="utf-8"))


@eval_app.command("report")
def eval_report() -> None:
    """tables from reports/system/runs -> ablation.{md,csv}, summary.json (deliverable model), models.{md,csv} (comparison)."""
    from perox.config import project_root
    from perox.eval.report import write_report

    write_report()
    typer.echo((project_root() / "reports" / "system" / "ablation.md").read_text(encoding="utf-8"))


@eval_app.command("ratings-export")
def eval_ratings_export() -> None:
    """Blinded, shuffled rating sheets for 2 raters -> ratings/rater_{1,2}.xlsx (+ key.csv, not for raters)."""
    from perox.eval.ratings import export_sheets

    for p in export_sheets():
        typer.echo(f"wrote {p}")


@eval_app.command("ratings-import")
def eval_ratings_import() -> None:
    """Kappa, disagreements, consensus faithfulness -> reports/system/ratings.{md,json}."""
    from perox.config import project_root
    from perox.eval.ratings import import_ratings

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
    from perox.eval.jury import report, run_jury
    from perox.eval.run_system import resolve_models

    js = [j.strip() for j in judges.split(",") if j.strip()] or None
    res = run_jury(resolve_models(models), js, tuple(r.strip() for r in runs.split(",") if r.strip()), workers=workers, offline=offline)
    typer.echo(f"[jury] {res['done']} ratings made in {res['minutes']:.1f} min, {len(res['errors'])} errors")
    report()


@eval_app.command("jury-report")
def eval_jury_report() -> None:
    """Judge-panel tables from reports/system/jury/ -> reports/system/jury.{md,json}, ratings/jury_panel.csv."""
    from perox.config import project_root
    from perox.eval.jury import report

    report()
    typer.echo((project_root() / "reports" / "system" / "jury.md").read_text(encoding="utf-8"))


@eval_app.command("all")
def eval_all(offline: bool = typer.Option(True, help="Regenerate from the cache only (default)")) -> None:
    """Regenerate every table from cache: runs of every model (offline) -> rescore -> report -> Critic stress test -> rating sheets."""
    from perox.eval.critic_stress import run_stress
    from perox.eval.ratings import export_sheets
    from perox.eval.report import write_report
    from perox.eval.run_system import rescore_explain, run_all, run_models

    res = run_all(offline=offline, models=run_models() or None)
    if res["errors"]:
        typer.echo(f"[eval] {len(res['errors'])} runs could not be regenerated (not in cache): {res['errors'][:3]}")
    rescore_explain()
    write_report()
    run_stress()
    export_sheets()
    from perox.eval.jury import jury_dir, report as jury_report

    if any(jury_dir().glob("*/*.jsonl")):
        jury_report()
    typer.echo("[eval] reports/system/ablation.md, summary.json, critic_stress.md, jury.md, ratings/rater_*.xlsx regenerated")


if __name__ == "__main__":
    app()
