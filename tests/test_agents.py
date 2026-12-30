"""schemas, Critic checks, faithfulness scorer, orchestrator validation, and the graph with a fake LLM."""
from __future__ import annotations

import re

import pytest

from perox.agents.critic import deterministic_checks
from perox.agents.evidence import (DescriptorEvidence, DFTEvidence, EvidencePack, GlossaryEvidence, ShapEvidence, WarningEvidence,
                                    ChemConflictEvidence)
from perox.agents.llm import CallRecord, DiskCache, LLMClient, LLMError, schema_problems, strict_schema
from perox.agents.orchestrator import candidates, validate_intent
from perox.agents.prose import numbers_in_prose
from perox.agents.schemas import (CriticJudgement, DirectionTag, Explanation, ExplanationSentence, Intent, LLMOnlyAnswer,
                                   PredictorNote, Revision, SentenceEdit)
from perox.config import project_root
from perox.eval.faithfulness import score, sites_from_pack, top_from_pack
from perox.xai.glossary import load_glossary

needs_bundles = pytest.mark.skipif(not (project_root() / "models" / "fold4" / "metadata.json").exists(), reason="run `perox ml train`")


# ------------------------------------------------------------------ fixtures
def _pack(warnings=(), conflicts=(), stability=False) -> EvidencePack:
    shap = [("A_Electronegativity", "Electronegativity of the A-site cation", "0.95", "-0.363", "lowers"),
            ("B_NUnfilled", "Number of unfilled valence states of the B-site element", "8", "-0.227", "lowers"),
            ("B_NdValence", "Number of d valence electrons of the B-site element", "2", "+0.190", "raises"),
            ("A_Column", "Periodic-table column of the A-site element", "2", "-0.121", "lowers"),
            ("tau_sf", "Bartel tolerance factor τ", "3.80", "-0.108", "lowers")]
    items = [ShapEvidence(evidence_id=f"shap:{f}", feature_id=f, label=l, rank=i + 1, value=v, shap=s, abs_shap=s.lstrip("+-"),
                          direction=d, direction_phrase=f"{d} the predicted ΔHf") for i, (f, l, v, s, d) in enumerate(shap)]
    desc = [DescriptorEvidence(evidence_id="descriptor:t_sf", name="t_sf", glossary_feature_id="t_sf", label="Goldschmidt tolerance factor t",
                               value="1.002")]
    gl = [GlossaryEvidence(evidence_id=f"glossary:{f}", feature_id=f, label=l, definition="d", unit="u", source="Magpie",
                           model_global_trend=None, chem_expected_trend=None) for f, l, *_ in shap]
    dft = DFTEvidence(evidence_id="dft:Sr|Ti", statement="DFT ΔHf (Emery & Wolverton 2017): SrTiO3 (A=Sr, B=Ti): -3.354 eV/atom.",
                      values=["SrTiO3 (A=Sr, B=Ti): -3.354 eV/atom"])
    ids = [x.evidence_id for x in items] + [g.evidence_id for g in gl] + ["descriptor:t_sf", "dft:Sr|Ti"]
    return EvidencePack(composition="SrTiO3", composition_key="Sr|Ti", reported_order="A=Sr, B=Ti", how_order_was_chosen="min",
                        prediction_kind="oof", predicted_dhf="-3.390", unit="eV/atom", uncertainty_level="low", uncertainty_note="rel",
                        other_orders=[], model_average_dhf="-1.668", shap_top=items, descriptors=desc, glossary=gl, dft_reference=dft,
                        warnings=[WarningEvidence(code=w, severity="warning", text="far") for w in warnings],
                        chem_conflicts=[ChemConflictEvidence(feature_id=c, label="Electronegativity of the A-site cation", note="n")
                                        for c in conflicts],
                        user_asked_about_stability=stability, allowed_evidence_ids=ids)


def _s(text, fid=None, d=None, kind="shap", ev=None):
    return ExplanationSentence(text=text, kind=kind, feature_ids=[fid] if fid else [],
                               directions=[DirectionTag(feature_id=fid, direction=d)] if fid and d else [],
                               evidence_ids=ev if ev is not None else ([f"shap:{fid}"] if fid else []))


GOOD = [
    _s("The electronegativity of the A-site cation (value 0.95) lowers the predicted ΔHf by 0.363 eV/atom.", "A_Electronegativity", "lowers"),
    _s("The number of unfilled valence states of the B-site element (value 8) lowers the predicted ΔHf by 0.227 eV/atom.", "B_NUnfilled", "lowers"),
    _s("The number of d valence electrons of the B-site element (value 2) raises the predicted ΔHf by 0.190 eV/atom.", "B_NdValence", "raises"),
]


def _codes(expl, pack=None):
    return sorted({i.code for i in deterministic_checks(expl, pack or _pack())})


# ------------------------------------------------------------------ schemas
@pytest.mark.parametrize("schema", [Explanation, Intent, CriticJudgement, PredictorNote, LLMOnlyAnswer, Revision])
def test_every_llm_schema_is_strict(schema):
    assert schema_problems(strict_schema(schema)) == []


def test_schema_checker_catches_dicts_and_bounds():
    from pydantic import BaseModel, Field

    class Bad(BaseModel):
        m: dict[str, str]
        n: int = Field(ge=0)

    probs = schema_problems(strict_schema(Bad))
    assert any("mapping" in p or "open object" in p for p in probs) and any("minimum" in p for p in probs)


# ------------------------------------------------------------------ Critic: hand-written good and bad explanations
def test_good_explanation_has_no_issues_and_is_faithful():
    e = Explanation(sentences=GOOD + [_s("The DFT reference for SrTiO3 (A=Sr, B=Ti) is -3.354 eV/atom.", kind="dft", ev=["dft:Sr|Ti"]),
                                      _s("The Goldschmidt tolerance factor t is 1.002.", "t_sf", kind="descriptor", ev=["descriptor:t_sf"])],
                    caveats=[])
    assert _codes(e) == []
    r = score(e, top_from_pack(_pack()))
    assert r.faithful and r.n_correct == 3


@pytest.mark.parametrize("bad,code", [
    (_s("The electronegativity of the A-site cation (value 0.95) lowers the predicted ΔHf by 0.363 eV/atom.", "A_Electronegativity", "raises"),
     "DIRECTION_MISMATCH"),                                           # wrong tag
    (_s("The electronegativity of the A-site cation (value 0.95) raises the predicted ΔHf by 0.363 eV/atom.", "A_Electronegativity", "lowers"),
     "DIRECTION_MISMATCH"),                                           # wrong text
    (_s("The electronegativity of the A-site cation (value 0.95) lowers the predicted ΔHf by 0.5 eV/atom.", "A_Electronegativity", "lowers"),
     "NUMBER_MISMATCH"),
    (_s("The predicted ΔHf is 3.390 eV/atom.", kind="context", ev=["glossary:A_Electronegativity"]), "NUMBER_MISMATCH"),  # sign dropped
    (_s("The electronegativity of the A-site cation determines the formation enthalpy.", "A_Electronegativity", "lowers"), "CAUSAL_LANGUAGE"),
    (_s("SrTiO3 is a stable perovskite.", kind="context", ev=["glossary:A_Electronegativity"]), "STABILITY_OVERCLAIM"),
    (_s("The melting temperature of the A-site element lowers the predicted ΔHf.", "A_MeltingT", "lowers"), "FEATURE_NOT_IN_EVIDENCE"),
    (_s("See the literature.", kind="context", ev=["doc:Bartel2019"]), "EVIDENCE_ID_UNKNOWN"),
])
def test_each_bad_sentence_is_caught(bad, code):
    e = Explanation(sentences=GOOD + [bad], caveats=[])
    assert code in _codes(e)


def test_numbers_are_bound_to_the_features_of_their_sentence():
    pack = _pack()
    a, b = pack.shap_top[:2]
    say = lambda f, n: _s(f"The {f.label[0].lower() + f.label[1:]} {f.direction_phrase} by {n} eV/atom.", f.feature_id, f.direction)
    right = Explanation(sentences=[say(a, a.abs_shap), say(b, b.abs_shap)], caveats=[])
    swapped = Explanation(sentences=[say(a, b.abs_shap), say(b, a.abs_shap)], caveats=[])
    assert "NUMBER_MISBOUND" not in _codes(right)
    found = [(i.sentence_idx, i.code) for i in deterministic_checks(swapped, pack) if i.code.startswith("NUMBER")]
    assert found == [(0, "NUMBER_MISBOUND"), (1, "NUMBER_MISBOUND")]
    # numbers of the whole prediction need no feature, and a descriptor may be named by its symbol
    t = next(d for d in pack.descriptors if d.name == "t_sf")
    ok = [_s(f"The predicted ΔHf is {pack.predicted_dhf} eV/atom.", kind="context", ev=["glossary:A_Electronegativity"]),
          _s(f"The structural descriptor (t = {t.value}) is given for reference.", kind="context", ev=["glossary:A_Electronegativity"])]
    assert "NUMBER_MISBOUND" not in _codes(Explanation(sentences=GOOD + ok, caveats=[]))


def test_descriptor_tagged_by_its_own_name_is_in_evidence():
    """A descriptor explained by another glossary feature (oxB_sf -> oxA_sf, mu_sf -> rB_sf) may be tagged by its own name.

    Found in the model comparison: Gemma and gpt-oss tag "The oxidation state of the B-site cation is 5." with oxB_sf,
    which is in the pack as descriptor:oxB_sf; the Critic used to flag it as FEATURE_NOT_IN_EVIDENCE (a false positive).
    """
    pack = _pack()
    pack.descriptors.append(DescriptorEvidence(evidence_id="descriptor:oxB_sf", name="oxB_sf", glossary_feature_id="oxA_sf",
                                               label="Oxidation state of the B-site cation", value="4"))
    pack.allowed_evidence_ids.append("descriptor:oxB_sf")
    ok = _s("The oxidation state of the B-site cation is 4.", "oxB_sf", kind="descriptor", ev=["descriptor:oxB_sf"])
    assert "FEATURE_NOT_IN_EVIDENCE" not in _codes(Explanation(sentences=GOOD + [ok], caveats=[]), pack)
    foreign = _s("The melting temperature of the A-site element is high.", "A_MeltingT", kind="descriptor", ev=["descriptor:oxB_sf"])
    assert "FEATURE_NOT_IN_EVIDENCE" in _codes(Explanation(sentences=GOOD + [foreign], caveats=[]), pack)


@pytest.mark.parametrize("caveat", [
    "ΔHf is not thermodynamic stability, so this value says nothing about whether it is stable.",
    "SHAP values describe the model's prediction, not physical causes.",
    "They do not represent physical or chemical causes of stability.",
    "A negative ΔHf does not by itself guarantee thermodynamic stability against all possible decomposition products.",
    "A negative ΔHf indicates exothermic formation, but it doesn't guarantee that the compound is synthesizable or stable.",
])
def test_caveats_are_not_claims(caveat):
    assert _codes(Explanation(sentences=GOOD, caveats=[caveat])) == []


@pytest.mark.parametrize("claim,code", [
    ("SrTiO3 is not unstable.", "STABILITY_OVERCLAIM"),
    ("SrTiO3 is not thermodynamically stable.", "STABILITY_OVERCLAIM"),
    ("SrTiO3 does not decompose.", "STABILITY_OVERCLAIM"),
    ("The value is not high, so the compound is stable.", "STABILITY_OVERCLAIM"),
    ("ΔHf is not only low but shows that the phase is stable.", "STABILITY_OVERCLAIM"),
    ("The A site is not dominant, but the B site determines ΔHf.", "CAUSAL_LANGUAGE"),
    ("SHAP values are not physical causes; the A-site cation drives the prediction.", "CAUSAL_LANGUAGE"),
])
def test_a_claim_is_flagged_despite_a_negation_or_a_caveat_elsewhere(claim, code):
    e = Explanation(sentences=GOOD + [_s(claim, kind="context")], caveats=["ΔHf is not thermodynamic stability."])
    assert _codes(e) == [code]


def test_global_trend_clause_is_not_read_as_this_compound_and_is_checked_against_the_glossary():
    pack = _pack()
    for g in pack.glossary:
        g.model_global_trend = "across the dataset, larger values tend to push the predicted ΔHf up"
    base = GOOD[0].text[:-1]

    def codes(tail):
        return _codes(Explanation(sentences=[_s(base + tail, "A_Electronegativity", "lowers"), *GOOD[1:]], caveats=[]), pack)

    assert codes("; across the dataset, larger A-site electronegativity tends to push ΔHf up.") == []
    assert codes(", in line with the global trend that smaller A-site electronegativity pushes ΔHf down.") == []
    assert codes("; globally, larger values raise ΔHf, so the low value here contributes to a lower ΔHf.") == []
    assert codes("; across the dataset, larger A-site electronegativity tends to push ΔHf down.") == ["DIRECTION_MISMATCH"]
    # a wrong direction for this compound is still caught next to a correct trend clause
    wrong = GOOD[0].text[:-1].replace("lowers", "raises") + "; across the dataset, larger A-site electronegativity tends to push ΔHf up."
    assert "DIRECTION_MISMATCH" in _codes(Explanation(sentences=[_s(wrong, "A_Electronegativity", "lowers"), *GOOD[1:]], caveats=[]), pack)


def test_contribution_to_a_lower_enthalpy_is_a_direction():
    s = _s("The electronegativity of the A-site cation contributes to the model's prediction of a lower ΔHf.", "A_Electronegativity", "lowers")
    assert score(Explanation(sentences=[s], caveats=[]), top_from_pack(_pack())).credits[0].credited
    s = _s(s.text.replace("lower ΔHf", "higher ΔHf"), "A_Electronegativity", "lowers")
    assert not score(Explanation(sentences=[s], caveats=[]), top_from_pack(_pack())).credits[0].credited


def test_top3_coverage_ood_warning_and_chem_conflict():
    only_one = Explanation(sentences=GOOD[:1], caveats=[])
    assert "TOP3_COVERAGE" in _codes(only_one)
    pack = _pack(warnings=["knn_far"])
    assert "MISSING_OOD_WARNING" in _codes(Explanation(sentences=GOOD, caveats=[]), pack)
    assert "MISSING_OOD_WARNING" not in _codes(Explanation(sentences=GOOD, caveats=["The composition lies far from the training data."]), pack)
    pack = _pack(conflicts=["A_Electronegativity"])
    assert "CHEM_CONFLICT_UNFLAGGED" in _codes(Explanation(sentences=GOOD, caveats=[]), pack)
    flagged = Explanation(sentences=GOOD + [_s("For the electronegativity of the A-site cation the model's attribution differs from the usual "
                                               "chemical trend.", "A_Electronegativity", kind="context", ev=["glossary:A_Electronegativity"])],
                          caveats=[])
    assert "CHEM_CONFLICT_UNFLAGGED" not in _codes(flagged, pack)


# ------------------------------------------------------------------ faithfulness scorer
def test_faithfulness_needs_tag_alias_and_both_directions():
    top = top_from_pack(_pack())
    untagged = Explanation(sentences=[_s(g.text, kind="shap") for g in GOOD], caveats=[])           # aliases but no tags
    assert not score(untagged, top).faithful
    no_alias = Explanation(sentences=[_s("This feature lowers the predicted ΔHf by 0.363 eV/atom.", "A_Electronegativity", "lowers"),
                                      _s("That one lowers the predicted ΔHf by 0.227 eV/atom.", "B_NUnfilled", "lowers")], caveats=[])
    assert not score(no_alias, top).faithful
    two_right = Explanation(sentences=GOOD[:2] + [_s(GOOD[2].text.replace("raises", "lowers"), "B_NdValence", "lowers")], caveats=[])
    r = score(two_right, top)
    assert r.faithful and r.n_correct == 2 and r.n_named == 3


def test_faithfulness_reads_element_wording_for_the_right_site_only():
    """'the electronegativity of Sr' names A_Electronegativity when Sr is on the A site; naming the B element does not."""
    pack = _pack()
    top, sites = top_from_pack(pack), sites_from_pack(pack)
    assert sites == {"A": "Sr", "B": "Ti"}
    by_element = Explanation(sentences=[
        _s("The low electronegativity of Sr (0.95) lowers the predicted ΔHf by 0.363 eV/atom.", "A_Electronegativity", "lowers"),
        _s("Ti’s unfilled valence states (8) push the predicted ΔHf down by 0.227 eV/atom.", "B_NUnfilled", "lowers"),
        _s("Ti has 2 d‑valence electrons; this raises the predicted ΔHf by 0.190 eV/atom.", "B_NdValence", "raises")], caveats=[])
    r = score(by_element, top, sites=sites)
    assert r.faithful and r.n_correct == 3
    assert not score(by_element, top).faithful                      # without the elements only the aliases count
    assert "TOP3_COVERAGE" not in _codes(by_element, pack)          # the Critic reads the same way
    wrong_site = Explanation(sentences=[
        _s("The low electronegativity of Ti lowers the predicted ΔHf by 0.363 eV/atom.", "A_Electronegativity", "lowers"),
        _s("Sr’s unfilled valence states (8) push the predicted ΔHf down by 0.227 eV/atom.", "B_NUnfilled", "lowers"),
        GOOD[2]], caveats=[])
    r = score(wrong_site, top, sites=sites)
    assert not r.faithful and r.n_correct == 1
    gl = load_glossary()
    assert [h.feature_id for h in gl.find_bound("The electronegativity of Sr and Ti lowers ΔHf.", sites)] == ["A_Electronegativity"]
    assert gl.find_bound("In this compound the electronegativity of oxygen is high.", {"A": "In", "B": "Ti"}) == []
    assert [h.feature_id for h in gl.find_bound("The melting point of strontium lowers it.", sites)] == ["A_MeltingT"]


def test_alias_matching_treats_hyphen_and_space_alike():
    gl = load_glossary()
    assert gl.mentions("The number of d‑valence electrons of the B‑site element lowers ΔHf.") == {"B_NdValence"}
    assert gl.mentions("The Goldschmidt tolerance-factor t is 1.002.") == {"t_sf"}


def test_signed_alias_is_not_flipped_for_a_contribution_claim():
    """'O–A electronegativity difference' is A_Electronegativity with sign -1; a contribution claim keeps the SHAP sign."""
    s = _s("The O–A electronegativity difference lowers the predicted ΔHf by 0.363 eV/atom.", "A_Electronegativity", "lowers")
    r = score(Explanation(sentences=[s] + GOOD[1:], caveats=[]), top_from_pack(_pack()))
    assert r.credits[0].named and r.credits[0].credited


def test_numbers_in_prose_skips_formulas_ions_and_ranks():
    toks = [t for t, _, _ in numbers_in_prose("In SrTiO3 (Sr2+, Ti4+, A2O3) the top-3 features; the 1st lowers ΔHf by −0.363 eV/atom.")]
    assert toks == ["-0.363"]


# ------------------------------------------------------------------ orchestrator
def test_orchestrator_validation_keeps_only_query_formulas_and_completes_the_plan():
    q = "Why is the formation enthalpy of LaCoO3 so negative?"
    c = candidates(q)
    bad = Intent(task="explain", formulas=["LaCoO3", "CoLaO3"], tool_plan=["predict"], asks_about_stability=False)
    final, corr = validate_intent(bad, c, q)
    assert final.formulas == ["LaCoO3"] and final.tool_plan == ["parse_formula", "validate", "predict", "lookup_dft", "shap_explain"]
    assert corr
    oos = Intent(task="out_of_scope", formulas=[], tool_plan=[], asks_about_stability=False)
    final, _ = validate_intent(oos, candidates("Formation enthalpy of CsPbI3?"), "Formation enthalpy of CsPbI3?")
    assert final.task == "predict" and final.formulas == ["CsPbI3"]   # the parser, not the LLM, refuses it (coded)
    for q in ("CsPbI3", "Will LaCoO3 decompose?", "Look up the DFT value for LaNiO3"):
        assert validate_intent(oos, candidates(q), q)[0].task != "out_of_scope", q
    for q in ("What is the band gap of SrTiO3?", "How conductive is LaNiO3?"):
        final, _ = validate_intent(oos, candidates(q), q)                 # another property: never answered with a ΔHf
        assert final.task == "out_of_scope" and final.formulas == [] and final.tool_plan == [], q
    final, _ = validate_intent(oos, [], "Tell me a joke")
    assert final.task == "out_of_scope" and final.tool_plan == []


def test_candidates_cover_formulas_pairs_and_sites():
    assert candidates("Compare SrTiO3, BaTiO3 and CaTiO3") == ["SrTiO3", "BaTiO3", "CaTiO3"]
    assert candidates("Predict LaMnO3 with A=La, B=Mn") == ["LaMnO3 with A=La, B=Mn"]
    assert candidates("the Sr, Ti pair") == ["Sr, Ti"]
    assert candidates("Tell me about ABO3 perovskites and DFT") == []


# ------------------------------------------------------------------ LLM client plumbing (no network)
def test_disk_cache_and_offline_mode(tmp_path):
    from perox.config import llm_config

    llm = LLMClient(cache=DiskCache(tmp_path / "c.sqlite"), offline=True)
    llm.tracer.path = tmp_path / "t.jsonl"
    with pytest.raises(LLMError):
        llm.complete_json([{"role": "user", "content": "x"}], PredictorNote, purpose="t")
    body = llm._body([{"role": "user", "content": "x"}], "PredictorNote", strict_schema(PredictorNote), 0.0, 0, None, "none")
    llm.cache.put(llm.cache_key(body), {"choices": [{"message": {"content": '{"note": "ok"}'}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    out, rec = llm.complete_json([{"role": "user", "content": "x"}], PredictorNote, purpose="t", reasoning_effort="none")
    assert out.note == "ok" and rec.cached and rec.prompt_tokens == 3
    assert llm_config().api_key_env not in llm.tracer.path.read_text()   # nothing secret in the trace


# ------------------------------------------------------------------ graph with a fake LLM
class FakeLLM:
    """Returns canned JSON per purpose. ``explainer`` drafts come from a list (one per call), the last one repeats."""

    model = "fake"

    def __init__(self, drafts=None, intent=None, judge_ok=True):
        self.drafts, self.intent, self.judge_ok = list(drafts or []), intent, judge_ok
        self.calls: list[str] = []
        self.records: list = []

    def complete_json(self, messages, schema, purpose="", **kw):
        self.calls.append(purpose)
        rec = CallRecord(purpose=purpose, model="fake", key="k", cached=False, latency_s=0.0)
        if purpose == "orchestrator":
            return self.intent, rec
        if purpose == "predictor":
            return PredictorNote(note="This is an out-of-fold prediction; the uncertainty level is relative."), rec
        if purpose.startswith("explainer") or purpose == "single_agent":
            n = sum(p.startswith("explainer") or p == "single_agent" for p in self.calls) - 1
            e = self.drafts[min(n, len(self.drafts) - 1)](messages)
            if schema is Revision:
                return Revision(sentence_edits=[SentenceEdit(sentence_idx=i, replacement=[x]) for i, x in enumerate(e.sentences)],
                                caveat_edits=[], new_sentences=[], new_caveats=[]), rec
            return e, rec
        if purpose == "critic_review_all":
            return CriticJudgement(judgements=[]), rec
        raise AssertionError(purpose)


def _faithful_draft(messages):
    """Build a correct explanation from the evidence pack inside the prompt (what a good Explainer does)."""
    import json

    user = messages[1]["content"]
    pack = json.loads(user.split("Evidence pack (JSON):\n", 1)[1])
    sents = [ExplanationSentence(text=f"The {s['label'][0].lower() + s['label'][1:]} (value {s['value']}) {s['direction_phrase']} by "
                                      f"{s['abs_shap']} eV/atom.", kind="shap", feature_ids=[s["feature_id"]],
                                 directions=[DirectionTag(feature_id=s["feature_id"], direction=s["direction"])],
                                 evidence_ids=[s["evidence_id"]]) for s in pack["shap_top"][:3]]
    return Explanation(sentences=sents, caveats=[w["text"] for w in pack["warnings"]])


def _wrong_draft(messages):
    e = _faithful_draft(messages)
    for s in e.sentences:   # every direction reversed in tag and text, and a causal verb
        s.directions = [DirectionTag(feature_id=t.feature_id, direction="raises" if t.direction == "lowers" else "lowers") for t in s.directions]
        s.text = s.text.replace("lowers", "XX").replace("raises", "lowers").replace("XX", "raises") + " It determines ΔHf."
    return e


def _intent(task, formulas):
    return Intent(task=task, formulas=formulas, tool_plan=[], asks_about_stability=False)


@needs_bundles
@pytest.mark.parametrize("drafts,expect_fallback,expect_revisions", [
    ([_faithful_draft], False, 0),                       # pass
    ([_wrong_draft, _faithful_draft], False, 1),         # revise -> pass
    ([_wrong_draft], True, 2),                           # revise -> revise -> fallback
])
def test_graph_explain_paths(drafts, expect_fallback, expect_revisions):
    from perox.agents.graph import Agents

    llm = FakeLLM(drafts=drafts, intent=_intent("explain", ["SrTiO3"]))
    resp, _ = Agents(llm=llm).ask("Explain SrTiO3", mode="multi")
    item = resp.items[0]
    assert item.fallback is expect_fallback and item.revisions == expect_revisions
    assert item.explanation is not None and score(item.explanation, [(i.feature_id, i.direction) for i in []] or
                                                  [(s.feature_ids[0], s.directions[0].direction) for s in item.explanation.sentences[:3]]).faithful
    if expect_fallback:
        assert "deterministic fallback" in resp.text and "determines" not in resp.text
    assert llm.calls.count("explainer") == 1 and llm.calls.count("explainer_revision") == expect_revisions


@needs_bundles
def test_graph_refusal_out_of_scope_and_nocritic():
    from perox.agents.graph import Agents

    llm = FakeLLM(drafts=[_faithful_draft], intent=_intent("explain", ["La0.5Sr0.5CoO3"]))
    resp, _ = Agents(llm=llm).ask("Explain La0.5Sr0.5CoO3", mode="multi")
    assert resp.items[0].refused and "FRACTIONAL_OR_DOPED" in resp.text and not re.search(r"-?\d+\.\d{3} eV/atom", resp.text)
    assert "explainer" not in llm.calls and "predictor" not in llm.calls
    llm = FakeLLM(intent=_intent("out_of_scope", []))
    resp, _ = Agents(llm=llm).ask("Tell me a joke", mode="multi")
    assert resp.out_of_scope and resp.items == [] and "ABO3" in resp.text
    llm = FakeLLM(drafts=[_wrong_draft], intent=_intent("explain", ["SrTiO3"]))
    resp, _ = Agents(llm=llm).ask("Explain SrTiO3", mode="multi_nocritic")
    assert not resp.items[0].fallback and "determines" in resp.text and "critic_review_all" not in llm.calls   # no Critic in this mode


@needs_bundles
def test_no_number_in_the_prediction_block_differs_from_the_tool_output():
    """Property test: every number printed in the prediction block is a tool output formatted by code."""
    from perox.agents.graph import Agents
    from perox.runtime import default_context

    for formula in ["SrTiO3", "CsMnO3", "LaCoO3", "Sr, Ti", "Ac2O3"]:
        llm = FakeLLM(drafts=[_faithful_draft], intent=_intent("explain", [formula]))
        resp, _ = Agents(llm=llm).ask(f"Explain {formula}", mode="multi")
        tools = default_context().run_tools(formula)
        allowed = {f"{o.mean:.3f}" for o in tools.prediction.orders} | {f"{o.dhf:.3f}" for o in tools.dft.orders if o.has_label}
        item = resp.items[0]
        for line in item.prediction_block + [item.dft_statement]:
            for tok in re.findall(r"-?\d+\.\d{3}", line):
                assert tok in allowed, (formula, tok, line)
        assert f"{tools.prediction.dhf_pred:.3f}" in resp.text


@needs_bundles
def test_compare_ranks_by_tool_values():
    from perox.agents.graph import Agents

    llm = FakeLLM(drafts=[_faithful_draft], intent=_intent("compare", ["SrTiO3", "BaTiO3"]))
    resp, _ = Agents(llm=llm).ask("Compare SrTiO3 and BaTiO3", mode="multi")
    assert resp.task == "compare" and len(resp.items) == 2 and resp.comparison and "lowest first" in resp.comparison[0]
