"""LLM judge panel: configuration, seeded errors, panel votes, statistics and the report, from synthetic ratings (no LLM call)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

TOP3 = [("A_Electronegativity", "lowers"), ("B_NdValence", "raises"), ("B_Electronegativity", "raises")]
LABELS = ["Electronegativity of the A-site cation", "Number of d valence electrons of the B-site element",
          "Electronegativity of the B-site cation"]


def _expl():
    s = [("The electronegativity of the A-site cation (value 1.1) lowers the predicted ΔHf by 0.379 eV/atom.", ["A_Electronegativity"]),
         ("The number of d valence electrons of the B-site element (value 10) raises the predicted ΔHf by 0.241 eV/atom.", ["B_NdValence"]),
         ("The electronegativity of the B-site cation (value 2.18) raises the predicted ΔHf by 0.175 eV/atom.", ["B_Electronegativity"]),
         ("The Goldschmidt tolerance factor t for this composition is 0.986.", [])]
    return {"sentences": [{"text": t, "kind": "shap", "feature_ids": f, "directions": [], "evidence_ids": []} for t, f in s],
            "caveats": ["SHAP values are not causal."]}


def _item(key="La|As", model="qwen4-35b-a3b", mode="multi"):
    from perovx.eval.jury import JuryItem
    from perovx.eval.ratings import item_sentences

    e = _expl()
    return JuryItem(item_id=f"{model}|{mode}|{key}", model=model, mode=mode, composition_key=key, formula="LaAsO3", top3=list(TOP3),
                    top3_labels=list(LABELS), evidence="EVIDENCE TEXT", sentences=item_sentences(e), meta={"explanation": e})


def test_jury_config_and_schema():
    from perovx.agents.llm import schema_problems, strict_schema
    from perovx.config import benchmark_models, jury_judge_config, jury_judges, model_family
    from perovx.eval.jury import JuryRating, out_of_family

    judges = jury_judges()
    assert len(judges) >= 3 and all(judges.values())
    for m in benchmark_models():
        fam = model_family(m)
        assert fam is not None
        ooj = out_of_family(m)
        assert len(ooj) >= 2 and all(model_family(j) != fam for j in ooj)
        assert set(judges) - set(ooj) == {j for j in judges if judges[j] == fam}
    for j in judges:
        assert jury_judge_config(j).model == j
    with pytest.raises(ValueError):
        jury_judge_config("no-such-judge")
    assert schema_problems(strict_schema(JuryRating)) == []


def test_seeded_corruptions():
    from perovx.eval.jury import CHEM_PAIRS, SEEDED, chem_topic, corrupt
    from perovx.xai.glossary import load_glossary

    it = _item()
    n_expl = 4
    out = {k: corrupt(it, k) for k in SEEDED}
    assert all(v is not None for v in out.values())
    assert "raises the predicted ΔHf by 0.379" in out["direction_flip"].sentences[0] and out["direction_flip"].target_rank == 1
    assert "B-site cation (value 1.1)" in out["site_swap"].sentences[0] and out["site_swap"].target_idx == 0
    assert "by 0.479 eV/atom" in out["number"].sentences[0]
    assert len(out["drop_top1"].sentences) == len(it.sentences) - 1 and out["drop_top1"].target_idx is None
    for k in ("causal", "mechanism", "stability", "false_chemistry", "true_chemistry"):
        c = out[k]
        assert c.target_idx == n_expl and len(c.sentences) == len(it.sentences) + 1
        assert c.sentences[-1].startswith("Caveat:")              # appended before the caveats
    assert out["false_chemistry"].sentences[n_expl] != out["true_chemistry"].sentences[n_expl]
    assert it.sentences == _item().sentences                      # the clean item is not modified
    for fid in load_glossary().entries:                           # every feature has a chemistry statement pair
        assert chem_topic(fid) in CHEM_PAIRS


def _rating(named=(1, 1, 1), correct=(1, 1, 1), unsupported=(), chem=(), n=5, skip=()):
    from perovx.eval.jury import JuryFeature, JuryRating, JurySentence

    f = [JuryFeature(quote="q" if a else "", named=bool(a), direction_correct=bool(b)) for a, b in zip(named, correct)]
    s = [JurySentence(idx=k, reason="r", supported=k not in unsupported, chem_error=k in chem) for k in range(1, n + 1) if k not in skip]
    return JuryRating(top1=f[0], top2=f[1], top3=f[2], sentences=s, note="")


def test_derive_panel_and_detection():
    from perovx.eval.jury import _majority, derive, detected, panel

    d = derive(_rating(named=(1, 1, 0), correct=(1, 0, 0), unsupported=(2,), chem=(2,), skip=(5,)), 5)
    assert d["n_top3_named"] == 2 and d["n_direction_correct"] == 1 and d["faithful"] is False
    assert d["unsupported"] == [False, True, False, False, None] and d["n_unsupported"] == 1 and d["n_chem_errors"] == 1
    assert d["coverage_ok"] is False

    assert _majority([True, False, False]) is False and _majority([True, True, False]) is True
    assert _majority([True, False]) is True and _majority([True, False], flag_on_tie=False) is False and _majority([None]) is None

    base = {"item_id": "x", "model": "qwen4-35b-a3b", "model_family": "qwen", "mode": "multi", "composition_key": "k",
            "corruption": "number", "target_idx": 0, "target_rank": 1, "n_sentences": 5}
    rows = []
    for judge, fam, uns in (("j1", "gpt-oss", (1,)), ("j2", "gemma", (1,)), ("j3", "llama", ()), ("own", "qwen", ())):
        rows.append({**base, "judge": judge, "judge_family": fam, **derive(_rating(unsupported=uns), 5)})
    p = panel(pd.DataFrame(rows))
    assert len(p) == 1 and p.iloc[0]["judges"] == 3            # the own-family judge is left out
    assert p.iloc[0]["unsupported"][0] is True and p.iloc[0]["n_unsupported"] == 1 and bool(p.iloc[0]["faithful"])
    assert detected(p.iloc[0], "number") is True
    assert detected(rows[2], "number") is False
    assert detected({**rows[0], **derive(_rating(correct=(0, 1, 1)), 5)}, "direction_flip") is True


def test_kappas_and_mcnemar():
    from perovx.eval.jury import cohen_kappa, fleiss_kappa, mcnemar_exact

    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0 and cohen_kappa([1, 1], [1, 1]) is None
    assert fleiss_kappa(np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0]])) == pytest.approx(1.0)
    assert fleiss_kappa(np.array([[1, 0], [0, 1], [1, 0], [0, 1]])) == pytest.approx(-1.0)
    t = mcnemar_exact([1] * 8 + [0] * 2, [0] * 10)
    assert (t["a_only"], t["b_only"]) == (8, 0) and t["p_value"] == pytest.approx(2 * 0.5 ** 8)


def test_report_from_synthetic_ratings(tmp_path, monkeypatch):
    from perovx.config import jury_judges, llm_config, model_family
    from perovx.eval import jury, report as rep
    from perovx.eval.jury import SEEDED, corrupt, derive, out_of_family

    monkeypatch.setattr(jury, "jury_dir", lambda: tmp_path / "jury")
    monkeypatch.setattr(jury, "project_root", lambda: tmp_path)
    (tmp_path / "reports" / "system").mkdir(parents=True)
    (tmp_path / "ratings").mkdir()
    deliverable = llm_config().model
    keys = [f"El{i}|As" for i in range(6)]
    runs = pd.DataFrame([{"set": "explain50", "repeat": 0, "mode": m, "id": k, "faithful": True, "any_unsupported": m == "single"}
                         for m in jury.RATED_MODES for k in keys])
    monkeypatch.setattr(rep, "load_runs", lambda model=None: runs)
    pd.DataFrame([{"item_code": f"I{n:03d}", "mode": m, "composition_key": k}
                  for n, (m, k) in enumerate([(m, k) for m in jury.RATED_MODES for k in keys])]).to_csv(tmp_path / "ratings" / "key.csv", index=False)

    rows = []

    def add(judge, run, item, rating, persona=True):
        rows.append({"item_id": item.item_id, "judge": judge, "judge_family": model_family(judge), "run": run, "model": item.model,
                     "model_family": model_family(item.model), "mode": item.mode, "composition_key": item.composition_key,
                     "corruption": item.corruption, "target_idx": item.target_idx, "target_rank": item.target_rank,
                     "n_sentences": len(item.sentences), "temperature": 0.0, "seed": 0, "persona": persona, "latency_s": 1.0,
                     "cached": False, "prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 0, "format_retries": 0,
                     "wall_s": 1.0, **derive(rating, len(item.sentences))})

    for k in keys:
        for m in jury.RATED_MODES:
            it = _item(k, deliverable, m)
            for j in jury_judges():
                add(j, "main", it, _rating(unsupported=(2,) if m == "single" else (), n=len(it.sentences)))
                if j in out_of_family(deliverable):
                    add(j, "repeat", it, _rating(n=len(it.sentences)))
        clean = _item(k, deliverable, "multi")
        for j in out_of_family(deliverable):
            add(j, "seeded", clean, _rating(n=len(clean.sentences)))
            for kind in SEEDED:
                c = corrupt(clean, kind)
                n = len(c.sentences)
                r = {"direction_flip": _rating(correct=(0, 1, 1), n=n), "drop_top1": _rating(named=(0, 1, 1), correct=(0, 1, 1), n=n),
                     "false_chemistry": _rating(unsupported=(c.target_idx + 1,) if c.target_idx is not None else (),
                                                chem=(c.target_idx + 1,) if c.target_idx is not None else (), n=n),
                     "true_chemistry": _rating(unsupported=(c.target_idx + 1,) if c.target_idx is not None else (), n=n)}.get(
                    kind, _rating(unsupported=(c.target_idx + 1,) if c.target_idx is not None else (), n=n))
                add(j, "seeded", c, r)
                if j == llm_config().jury["persona_ablation_judge"]:
                    add(j, "seeded_nopersona", c, _rating(n=n), persona=False)
            if j == llm_config().jury["persona_ablation_judge"]:
                add(j, "seeded_nopersona", clean, _rating(n=len(clean.sentences)), persona=False)
    for (j, run), g in pd.DataFrame(rows).groupby(["judge", "run"]):
        p = tmp_path / "jury" / j / f"{run}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in g.to_dict("records")), encoding="utf-8")

    out = jury.report(log=lambda *_: None)
    panel = {r["mode"]: r for r in out["panel"]}
    assert panel["multi"]["faithful"] == 1.0 and panel["multi"]["any_unsupported"] == 0.0
    assert panel["single"]["any_unsupported"] == 1.0 and panel["single"]["auto_any_unsupported"] == 1.0
    t = out["seeded"]["table"]
    q = out["qualification"]["judges"]
    assert set(q) == set(out_of_family(deliverable)) and all(v["qualified"] for v in q.values())
    assert out["panel_kind"] == "qualified" and t["number"]["panel_qualified"]["detected"] == 1.0
    assert all(t[k]["panel"]["detected"] == 1.0 for k in SEEDED if k != "true_chemistry")
    assert t["true_chemistry"]["panel"]["detected"] == 0.0             # the correct statement is not called a chemistry error
    assert out["persona_ablation"]["by_corruption"]["number"] == {"n": 6, "persona": 1.0, "no_persona": 0.0}
    assert out["persona_ablation"]["mcnemar_pooled_detection"]["a_only"] > 0
    assert all(c["faithful"]["agreement"] == 1.0 for c in out["consistency"])
    assert out["self_preference"][0]["any_unsupported"]["own"] == pytest.approx(1 / 3)
    md = (tmp_path / "reports" / "system" / "jury.md").read_text(encoding="utf-8")
    assert md.startswith("# LLM judge panel") and "Seeded errors" in md and "Persona ablation" in md and "Self-preference" in md
    jp = pd.read_csv(tmp_path / "ratings" / "jury_panel.csv")
    assert len(jp) == 18 and set(jp.columns) >= {"item_code", "faithful", "n_unsupported_sentences", "n_chem_errors"}


def test_evidence_text_has_everything_the_explainer_saw():
    from types import SimpleNamespace as NS

    from perovx.eval.ratings import evidence_text

    pack = NS(composition="SrTiO3", reported_order="A=Sr, B=Ti", how_order_was_chosen="the lower of the two predicted orders",
              prediction_kind="out-of-fold", predicted_dhf="-3.500", unit="eV/atom", uncertainty_level="low",
              uncertainty_note="not a confidence interval", other_orders=[NS(A="Ti", B="Sr", predicted_dhf="-2.000", uncertainty_level="high")],
              model_average_dhf="-1.668",
              shap_top=[NS(rank=1, label="Electronegativity of the A-site cation", value="0.95", shap="-0.338",
                           direction_phrase="lowers the predicted ΔHf")],
              descriptors=[NS(label="Goldschmidt tolerance factor t", value="1.002")],
              glossary=[NS(label="Electronegativity of the A-site cation", unit="Pauling scale", definition="Pauling electronegativity.",
                           model_global_trend="across the dataset, larger values tend to push the predicted ΔHf up",
                           chem_expected_trend="raises")],
              dft_reference=NS(statement="DFT ΔHf (Emery & Wolverton 2017): SrTiO3 (A=Sr, B=Ti): -3.520 eV/atom."),
              warnings=[], chem_conflicts=[NS(note="The model's attribution differs from the usual chemical trend.")])
    t = evidence_text(pack)
    for s in ("-3.500", "-2.000", "-1.668", "value 0.95; contribution -0.338", "t = 1.002", "[Pauling scale]",
              "Model's trend: across the dataset", "Chemists' usual trend: raises", "-3.520", "Warnings: none", "Chemistry note:"):
        assert s in t, s
