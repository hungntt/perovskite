"""Phase 7 harness: frozen eval sets, report tables from synthetic runs, the rating round trip, CN fallback flag."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from perovx.config import project_root

has_sets = pytest.mark.skipif(not (project_root() / "data" / "eval" / "MANIFEST.json").exists(), reason="run `perovx eval make-sets`")
has_data = pytest.mark.skipif(not (project_root() / "data" / "processed" / "pair_grid_v1.1.parquet").exists(),
                              reason="run `perovx data build`")

TOP3 = [["A_Electronegativity", "lowers"], ["B_NUnfilled", "lowers"], ["B_NdValence", "raises"]]


# ------------------------------------------------------------------ frozen sets
@has_sets
def test_eval_sets_are_frozen_and_out_of_fold():
    from perovx.eval.sets import load_jsonl, load_set
    from perovx.models.router import ModelRouter

    router = ModelRouter()
    e50, dev = load_set("explain50"), load_set("dev20")
    assert len(e50) == 50 and len(dev) == 20 and not set(e50.composition_key) & set(dev.composition_key)
    for key in list(e50.composition_key) + list(dev.composition_key):
        r = router.route(key)
        assert (r.bundle_name, r.prediction_kind, r.trained_on_this_composition) == ("fold0", "out_of_fold", False)
    assert len(load_jsonl("queries_nl")) == 40
    ood = load_jsonl("invalid_ood")
    assert len(ood) == 30 and {o["expected"] for o in ood} == {"refuse", "warn", "answer_with_caveat"}


# ------------------------------------------------------------------ report from synthetic runs
def _runs(seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = []
    for mode, p_faithful in (("multi", 0.95), ("multi_nocritic", 0.8), ("single", 0.7), ("llm_only", 0.1)):
        for rep in range(3):
            for i in range(50):
                f = bool(rng.rand() < p_faithful)
                expl = {"sentences": [{"text": f"Sentence {k} about LaMnO3.", "kind": "shap", "feature_ids": [], "directions": [],
                                       "evidence_ids": []} for k in range(3)], "caveats": ["Not a stability claim."]}
                rows.append({"id": f"El{i}|Mn", "set": "explain50", "mode": mode, "repeat": rep, "formula": f"El{i}MnO3",
                             "prediction_kind": "out_of_fold", "dhf_pred": -2.0 + 0.01 * i, "dhf_dft": -2.05 + 0.01 * i,
                             "top3": TOP3, "wall_s": 5.0 + rng.rand(), "llm_calls": 2, "prompt_tokens": 4000, "completion_tokens": 500,
                             "explanation": expl, "faithful": f, "faithful_incl_fallback": f, "fallback": False, "revisions": int(not f),
                             "n_correct": 3 if f else 1, "n_named": 3, "n_sentences": 4, "n_unsupported": int(not f),
                             "any_unsupported": not f, "number_mismatch_final": 0,
                             "critic_rounds": [["TOP3_COVERAGE"], []] if mode == "multi" and not f else [[]],
                             "llm_only_estimate": (-2.5 + 0.01 * i) if mode == "llm_only" else None})
    for rep in range(3):
        for i in range(4):
            ok = i != 3
            rows.append({"id": f"q{i}", "set": "queries_nl", "mode": "multi", "repeat": rep, "query": f"query {i}",
                         "gold": {"task": "predict", "formulas": ["SrTiO3"]}, "intent_raw": {"task": "predict", "formulas": ["SrTiO3"]},
                         "raw_task_ok": True, "raw_formulas_ok": ok, "raw_stability_ok": True, "raw_all_ok": ok,
                         "final_task_ok": True, "final_formulas_ok": True, "final_all_ok": True})
        for i, exp in enumerate(("refuse", "warn", "answer_with_caveat")):
            rows.append({"id": f"o{i}", "set": "invalid_ood", "mode": "multi", "repeat": rep, "query": f"ood {i}", "expected": exp,
                         "behaviour": exp, "correct": True, "explanation_echoes_warning": True if exp == "warn" else None})
    return pd.DataFrame(rows)


def test_report_tables_from_synthetic_runs():
    from perovx.eval.report import critic_codes, explain_tables, query_tables, render

    df = _runs()
    rows, tests = explain_tables(df)
    by = {r["mode"]: r for r in rows}
    assert list(by) == ["multi", "multi_nocritic", "single", "llm_only"]
    assert by["multi"]["n_per_repeat"] == 50 and by["multi"]["repeats"] == 3 and by["multi"]["out_of_fold_share"] == 1.0
    lo, hi = by["multi"]["faithful_r0_ci"]
    assert lo <= by["multi"]["faithful_r0"] <= hi
    assert by["llm_only"]["llm_only_mae_vs_dft"] == pytest.approx(0.45) and by["llm_only"]["llm_only_estimates"] == 150
    assert tests["system_mae_on_explain50"] == pytest.approx(0.05)
    t = tests["mcnemar_repeat0"]["multi_vs_llm_only"]
    assert t["n"] == 50 and t["multi_only"] > t["other_only"] and t["p_value"] < 0.001
    cc = critic_codes(df)
    assert cc["n"] == 150 and set(cc["first_round"]) <= {"TOP3_COVERAGE"} and cc["last_round"] == {}
    q = query_tables(df)
    assert q["queries_nl"]["n"] == 4 and q["queries_nl"]["final_all_ok"] == "100.0% ± 0.0%"
    assert len(q["queries_nl"]["raw_errors_repeat0"]) == 1
    assert q["invalid_ood"]["overall"] == "100.0% ± 0.0%" and q["invalid_ood"]["warn_explanations_echo_warning"] == 1.0
    md = render({"date": "2026-01-01", "model": "m", "base_url": "u", "repeat_temperature": 0.2, "explain50": rows, **tests,
                 "critic_codes": cc, **q})
    assert "| multi |" in md and "Out-of-fold share of the scored predictions: 100%" in md and "McNemar" in md


def test_model_comparison_and_judge_agreement():
    from perovx.config import benchmark_models, judge_config, llm_config, llm_config_for
    from perovx.eval.report import _kappa, explain_tables, judge_agreement, query_tables, render_models

    # the judge is fixed and is not one of the models it judges; every benchmark model resolves, the deliverable model first
    models = benchmark_models()
    assert models[0] == llm_config().model and len(models) == len(set(models)) >= 2
    assert judge_config().model not in models
    assert {llm_config_for(m).model for m in models} == set(models)
    assert llm_config_for(None).model == llm_config().model
    with pytest.raises(ValueError):
        llm_config_for("no-such-model")

    assert _kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0 and _kappa([1, 1], [1, 1]) is None
    assert _kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0

    df = _runs()
    df["model"], df["judge_model"] = "m1", "judge"
    e = df["set"] == "explain50"
    sent = [{"idx": 0, "kind": "shap", "judge_supported": None, "codes": []},
            {"idx": 1, "kind": "context", "judge_supported": True, "codes": []},
            {"idx": 2, "kind": "context", "judge_supported": False, "codes": []}]
    df["hallucination"] = [{"sentences": sent} if x else None for x in e]
    flipped = [dict(x, judge_supported=True) if x["idx"] == 2 else x for x in sent]     # the earlier judge saw nothing wrong
    df["hallucination_prev"] = [{"judge_model": "m1", "sentences": flipped, "any_unsupported": False} if x else None for x in e]
    a = judge_agreement(df)
    assert (a["model"], a["prev_judge"], a["judge"]) == ("m1", "m1", "judge")
    multi = next(r for r in a["modes"] if r["mode"] == "multi")
    assert multi["sentences"] == 300 and multi["agreement"] == 0.5 and multi["new_only"] == 150 and multi["prev_only"] == 0
    assert multi["unsupported"] == 0.5 and multi["prev_unsupported"] == 0.0

    rows, tests = explain_tables(df)
    assert "multi_vs_multi_nocritic" in tests["mcnemar_clean_repeat0"]
    s = {"reasoning_effort": "none", "explain50": rows, **tests, **query_tables(df)}
    md = render_models({"date": "2026-01-01", "judge": "judge", "judge_reasoning_effort": "medium",
                        "models": {"m1": s, "m2": s}, "judge_agreement": a})
    assert "| m1 | multi |" in md and "| m2 | llm_only |" in md and "Judge agreement" in md and "Cohen" in md


def test_mcnemar_and_bootstrap():
    from perovx.eval.report import bootstrap_ci, mcnemar

    a = pd.Series([1] * 10 + [0] * 0, index=range(10))
    b = pd.Series([0] * 10, index=range(10))
    t = mcnemar(a, b)
    assert (t["n"], t["multi_only"], t["other_only"]) == (10, 10, 0) and t["p_value"] == pytest.approx(2 * 0.5 ** 10)
    assert mcnemar(a, a)["p_value"] == 1.0
    lo, hi = bootstrap_ci([1.0] * 20)
    assert lo == hi == 1.0 and all(math.isnan(x) for x in bootstrap_ci([]))


# ------------------------------------------------------------------ rating round trip
def test_ratings_round_trip(tmp_path, monkeypatch):
    from perovx.eval import ratings

    monkeypatch.setattr(ratings, "ratings_dir", lambda: tmp_path)
    monkeypatch.setattr(ratings, "project_root", lambda: tmp_path)
    df = _runs()
    paths = ratings.export_sheets(df, evidence={f: f"Evidence for {f}" for f in df["formula"].dropna()})
    assert [p.name for p in paths] == ["rater_1.xlsx", "rater_2.xlsx"]
    key = pd.read_csv(tmp_path / "key.csv")
    assert len(key) == 150 and sorted(key["mode"].unique()) == ["multi", "multi_nocritic", "single"]
    s1 = pd.read_excel(paths[0], sheet_name="items")
    s2 = pd.read_excel(paths[1], sheet_name="items")
    assert "mode" not in s1.columns and set(s1.item_code) == set(key.item_code)
    assert list(s1.item_code) != list(s2.item_code)                   # shuffled per rater
    assert s1.loc[0, "top1_direction"].endswith("the predicted ΔHf")
    assert s1.loc[0, "evidence"].startswith("Evidence for ") and s1.loc[0, "explanation"].startswith("[1] Sentence 0")
    assert "[4] Caveat: Not a stability claim." in s1.loc[0, "explanation"] and "n_chem_errors" in s1.columns

    auto = key.set_index("item_code")["auto_faithful"]
    flip = set(key.item_code[:6])                                     # rater 2 disagrees on 6 items

    def fill(path, sheet, disagree):
        f = sheet.item_code.map(lambda c: ("n" if auto[c] else "y") if c in disagree else ("y" if auto[c] else "n"))
        sheet = sheet.assign(faithful=f, n_top3_named=3, n_direction_correct=sheet.item_code.map(lambda c: 3 if auto[c] else 1),
                             n_unsupported_sentences=0)
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            sheet.to_excel(xw, sheet_name="items", index=False)

    fill(paths[0], s1, set())
    fill(paths[1], s2, flip)
    # the judge panel's verdicts on the same items (written by `perovx eval jury-report`)
    pd.DataFrame({"item_code": key.item_code, "faithful": key.auto_faithful.astype(int), "n_top3_named": 3,
                  "n_direction_correct": key.auto_faithful.map(lambda f: 3 if f else 1), "n_unsupported_sentences": 0,
                  "n_chem_errors": 0}).to_csv(tmp_path / "jury_panel.csv", index=False)
    out = ratings.import_ratings()
    assert out["jury_vs_human"]["kappa_jury_vs_rater_1"] == 1.0 and out["jury_vs_human"]["agreement_jury_vs_consensus"] == 1.0
    assert out["rated_by_both"] == 150 and out["disagreements"] == 6 and out["adjudicated"] == 0
    assert 0.5 < out["kappa_faithful"] < 1.0 and out["percent_agreement_faithful"] == pytest.approx(144 / 150)
    assert out["auto_vs_human"]["kappa_auto_vs_rater_1"] == 1.0
    assert out["auto_vs_human"]["agreement_auto_vs_consensus"] == 1.0
    assert sum(v["n_with_consensus"] for v in out["consensus_faithful_by_mode"].values()) == 144

    dis = pd.read_csv(tmp_path / "disagreements.csv")
    dis["adjudicated_faithful"] = "y"
    dis.to_csv(tmp_path / "disagreements.csv", index=False)
    out2 = ratings.import_ratings()
    assert out2["adjudicated"] == 6
    assert sum(v["n_with_consensus"] for v in out2["consensus_faithful_by_mode"].values()) == 150
    assert (tmp_path / "reports" / "system" / "ratings.md").read_text(encoding="utf-8").startswith("# Human rating")


# ------------------------------------------------------------------ CN fallback flag (V9 wording)
def test_radius_cn_fallback_flag():
    from perovx.data.geometry_rules import CN_CHAIN, CN_CHAIN_FALLBACK, NOMINAL_CN, radius_cn_fallback
    from perovx.config import data_config

    assert NOMINAL_CN == {"A": 12, "B": 6}
    assert not radius_cn_fallback(12, 6) and radius_cn_fallback(9, 6) and radius_cn_fallback(12, 4)
    assert not radius_cn_fallback(float("nan"), 6)                     # undefined radius is not a fallback
    if data_config().strict_cn:
        assert CN_CHAIN == {"A": ("XII",), "B": ("VI",)}
    else:
        assert CN_CHAIN == CN_CHAIN_FALLBACK and CN_CHAIN["A"][0] == "XII" and CN_CHAIN["B"][0] == "VI"


@has_data
def test_cn_fallback_share_matches_data_card():
    from perovx.data.geometry_rules import radius_cn_fallback

    df = pd.read_parquet(project_root() / "data" / "processed" / "pair_grid_v1.1.parquet", columns=["rA_cn", "rB_cn"])
    a = df.rA_cn.notna() & (df.rA_cn != 12)
    card = (project_root() / "data" / "DATA_CARD.md").read_text(encoding="utf-8")
    assert f"A site **{int(a.sum())} of {int(df.rA_cn.notna().sum())} " in card
    assert df.apply(lambda r: radius_cn_fallback(r.rA_cn, r.rB_cn), axis=1).sum() >= a.sum()


# ------------------------------------------------------------------ release and paper helpers
def test_tex_escape_and_tables():
    from perovx.paper import md_table, tex_table

    df = pd.DataFrame({"name": ["a_b | c"], "value": ["0.1 ± 0.2 (95%)"], "ΔHf": ["-3.4"]})
    tex = tex_table(df, "MAE of ΔHf", "tab:x")
    assert r"a\_b $|$ c" in tex and r"0.1 $\pm$ 0.2 (95\%)" in tex and r"$\Delta H_f$" in tex and r"\toprule" in tex
    assert "a_b \\| c" in md_table(df)


@has_data
def test_release_csv_has_cn_fallback_flag(tmp_path):
    from perovx.release import dataset_csv

    n = dataset_csv(tmp_path / "d.csv")
    d = pd.read_csv(tmp_path / "d.csv")
    cols = list(d.columns)
    assert len(d) == n and cols[cols.index("rB_cn") + 1] == "radius_cn_fallback"
    a_fb = d.rA_cn.notna() & (d.rA_cn != 12)
    assert d.radius_cn_fallback[a_fb].all() and not d.radius_cn_fallback[(d.rA_cn == 12) & (d.rB_cn == 6)].any()


def test_release_cache_key_check(tmp_path, monkeypatch):
    import sqlite3

    from perovx import release
    from perovx.agents import llm

    db = tmp_path / "c.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE calls (key TEXT PRIMARY KEY, response TEXT NOT NULL, created TEXT NOT NULL)")
    con.execute("INSERT INTO calls VALUES ('k1', '{\"content\": \"fine\"}', 'now')")
    con.commit()
    monkeypatch.setattr(llm, "load_api_key", lambda env: ("sk-test-123", "env"))
    assert release._key_free(db)
    con.execute("INSERT INTO calls VALUES ('k2', '{\"echo\": \"sk-test-123\"}', 'now')")
    con.commit()
    con.close()
    assert not release._key_free(db)
