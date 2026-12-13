"""Phase 4 deterministic tools. Lookup/validate/policy need no models; predict/explain/CLI skip until bundles exist."""
import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from perovx.config import project_root
from perovx.tools import formula, lookup, policy, render, validate

MODELS = project_root() / "models"
REP = project_root() / "reports" / "ml"
needs_bundles = pytest.mark.skipif(not (MODELS / "fold4" / "metadata.json").exists(), reason="run `perovx ml train`")


# ------------------------------------------------------------------ lookup
def test_lookup_returns_both_orders_exactly_as_stored(dataset):
    r = lookup.lookup_dft("Ti|Sr")  # either order of the key works
    assert r.composition_key == "Sr|Ti" and r.in_dataset and r.in_literature is True
    by = {(o.A, o.B): o for o in r.orders}
    assert by[("Sr", "Ti")].dhf == -3.354 and by[("Sr", "Ti")].assignment == "lower"
    assert by[("Ti", "Sr")].dhf == -3.182 and by[("Ti", "Sr")].assignment == "higher"
    assert r.ehull_is_reference_only is True
    assert "DFT ΔHf (Emery & Wolverton 2017)" in r.statement_en and "-3.354" in r.statement_en


def test_lookup_unlabelled_composition_says_so_without_guessing_why(dataset):
    r = lookup.lookup_dft("Ca|Ca")
    assert not r.in_dataset and r.in_literature is None and all(not o.has_label and o.dhf is None for o in r.orders)
    assert r.statement_en == "No DFT value in the dataset for this composition."
    assert "because" not in r.statement_en.lower() and "fail" not in r.statement_en.lower()


def test_lookup_one_order_missing(dataset):
    from perovx.data.build import load_grid

    g = load_grid()
    half = g[~g.labelled].composition_key.value_counts()
    key = next(k for k in half.index if lookup.lookup_dft(k).in_dataset)  # a composition with exactly one labelled order
    r = lookup.lookup_dft(key)
    assert any(o.has_label for o in r.orders) and any(not o.has_label for o in r.orders)
    assert "No DFT value in the dataset for" in r.statement_en


# ------------------------------------------------------------------ validate
def test_validate_flags_missing_charge_balance_and_accepts_normal_cases():
    assert validate.validate(formula.parse("SrTiO3")).flags == []
    v = validate.validate(formula.parse("LiNaO3"))
    assert "no_charge_balanced_assignment" in v.flags and v.oxidation_map is None and v.elements_in_domain
    assert validate.validate(formula.parse("LaMnO3")).oxidation_map == {"La": 3, "Mn": 3}
    with pytest.raises(ValueError):
        validate.validate(formula.parse("CsPbI3"))


# ------------------------------------------------------------------ policy
@pytest.mark.parametrize("q,expected", [
    ("Is SrTiO3 stable?", True), ("what is the energy above hull of LaMnO3", True), ("Ehull of BaTiO3", True),
    ("is it thermodynamically stable", True), ("Could BaTiO3 be synthesizable?", True),
    ("What is the formation energy of SrTiO3?", False), ("Why is the formation energy of LaCoO3 so negative?", False),
    ("formation enthalpy of SrTiO3", False), ("", False),
])
def test_stability_questions_are_detected(q, expected):
    assert policy.asks_about_stability(q) is expected


def test_policy_orders_messages_and_adds_the_stability_note():
    d = policy.decide("Is LaMnO3 stable?", ["no_charge_balanced_assignment", "knn_far", "element_not_in_training"])
    assert [m.code for m in d.messages] == ["element_not_in_training", "knn_far", "no_charge_balanced_assignment"]
    assert [m.severity for m in d.messages] == ["strong", "warning", "note"]
    assert d.stability_question and "not thermodynamic stability" in d.stability_note_en
    d2 = policy.decide("formation energy of LaMnO3", [])
    assert not d2.stability_question and d2.stability_note_en is None and d2.messages == []


def test_refusal_text_has_a_code_and_no_energy():
    p = formula.parse("La0.5Sr0.5CoO3")
    text = render.render_refusal(p)
    assert "FRACTIONAL_OR_DOPED" in text and "eV/atom" not in text and "No number is produced" in text


# ------------------------------------------------------------------ predict / explain (need bundles)
@pytest.fixture(scope="module")
def router():
    from perovx.models.router import ModelRouter

    return ModelRouter(max_cached=3)


@needs_bundles
def test_predict_labelled_composition_is_out_of_fold_and_matches_the_benchmark_row(dataset, router):
    from perovx.tools.predict import predict

    p = predict(formula.parse("SrTiO3"), router=router)
    assert p.prediction_kind == "out_of_fold" and p.trained_on_this_composition is False and p.bundle.startswith("fold")
    assert len(p.orders) == 2 and p.chosen_by == "min"
    assert p.dhf_pred == min(o.mean for o in p.orders) == p.chosen_order.mean
    assert p.uncertainty_level in ("low", "medium", "high") and p.chosen_order.std == p.dhf_std
    # identical to the out-of-fold benchmark prediction of that row (same ensemble, same training folds)
    oof = pd.read_parquet(REP / "oof_ensemble.parquet").set_index("entry_id")
    for o in p.orders:
        assert o.mean == pytest.approx(oof.loc[f"{o.A}-{o.B}", "mean"], abs=1e-9)
        assert o.std == pytest.approx(oof.loc[f"{o.A}-{o.B}", "std"], abs=1e-9)


@needs_bundles
def test_ab_and_ba_written_either_way_give_identical_numbers(router):
    from perovx.tools.predict import predict

    a, b = predict(formula.parse("SrTiO3"), router=router), predict(formula.parse("TiSrO3"), router=router)
    assert a.dhf_pred == b.dhf_pred and a.chosen == b.chosen and a.composition_key == b.composition_key
    assert [(o.A, o.B, o.mean) for o in a.orders] == [(o.A, o.B, o.mean) for o in b.orders]


@needs_bundles
def test_explicit_sites_report_the_users_order_and_still_show_the_other(router):
    from perovx.tools.predict import predict

    p = predict(formula.parse("LaMnO3 with A=Mn, B=La"), router=router)
    assert p.chosen == ("Mn", "La") and p.chosen_by == "user" and len(p.orders) == 2
    assert (p.other_orders[0].A, p.other_orders[0].B) == ("La", "Mn")
    q = predict(formula.parse("A=La, B=Mn"), router=router)
    assert q.chosen == ("La", "Mn") and q.chosen_by == "user"


@needs_bundles
def test_unlabelled_composition_uses_the_deployed_model_and_a2o3_has_one_order(router):
    from perovx.tools.predict import predict

    p = predict(formula.parse("Ca2O3"), router=router)
    assert (p.prediction_kind, p.bundle, p.chosen_by, len(p.orders)) == ("deployed", "deployed", "single", 1)
    assert p.trained_on_this_composition is False
    q = predict(formula.parse("Cs Mn O3"), router=router)
    assert q.prediction_kind == "deployed" and len(q.orders) == 2


@needs_bundles
def test_leaveout_variant_flags_the_held_out_element(router):
    from perovx.tools.predict import predict

    p = predict(formula.parse("LaMnO3"), router=router, variant="leaveout_lanthanides")
    assert p.prediction_kind == "leaveout_lanthanides" and p.trained_on_this_composition is False
    assert all("element_not_in_training" in o.ad_flags for o in p.orders)
    q = predict(formula.parse("SrTiO3"), router=router, variant="leaveout_lanthanides")
    assert all("element_not_in_training" not in o.ad_flags for o in q.orders)


@needs_bundles
def test_shap_evidence_comes_from_the_same_bundle_and_is_additive(router):
    from perovx.tools.explain import shap_top
    from perovx.tools.predict import predict

    p = predict(formula.parse("LaCoO3"), router=router)
    ev = shap_top(p, k=5, router=router)
    assert ev.bundle == p.bundle and ev.order == p.chosen and ev.prediction == pytest.approx(p.dhf_pred, abs=1e-9)
    assert len(ev.shap_top) == 5 and [i.rank for i in ev.shap_top] == [1, 2, 3, 4, 5]
    assert ev.additivity_error < 1e-3 and 0 < ev.top3_share_of_abs_shap <= 1
    assert all(i.label_en for i in ev.shap_top)
    assert set(ev.descriptors) == {"t_sf", "mu_sf", "tau_sf", "rA_sf", "rB_sf", "oxA_sf", "oxB_sf"}
    assert "causes" not in ev.note.lower()


@needs_bundles
def test_rendered_text_follows_the_dataset_template_and_passes_numbers_through_exactly(router):
    from perovx.tools import explain
    from perovx.tools.predict import predict

    parsed = formula.parse("SrTiO3")
    p = predict(parsed, router=router)
    look = lookup.lookup_dft(parsed.composition_key)
    text = render.render_prediction(parsed, p, look, policy.decide("formation energy of SrTiO3", p.ad_flags), validate.validate(parsed),
                                    explain.shap_top(p, router=router))
    assert "DFT ΔHf (Emery & Wolverton 2017)" in text and "-3.354" in text
    assert (f"Predicted formation enthalpy (ΔHf): {p.dhf_pred:.3f} eV/atom" in text
            and "model prediction made without this compound in training" in text and f"Uncertainty: {p.uncertainty_level}" in text)
    assert text.count(f"{p.dhf_pred:.3f}") == 1                   # the value is printed once (addendum 2, Phase 4.1)
    assert "not thermodynamic stability" not in text
    # unlabelled composition: the template says there is no DFT value
    p2 = predict(formula.parse("Ca2O3"), router=router)
    t2 = render.render_prediction(formula.parse("Ca2O3"), p2, lookup.lookup_dft("Ca|Ca"), policy.decide("", p2.ad_flags))
    assert "No DFT value in the dataset" in t2 and "not in the training data" in t2


@needs_bundles
def test_stability_question_gives_the_note_and_only_a_reference_ehull(router):
    from perovx.tools.predict import predict

    parsed = formula.parse("SrTiO3")
    p = predict(parsed, router=router)
    text = render.render_prediction(parsed, p, lookup.lookup_dft("Sr|Ti"), policy.decide("Is SrTiO3 stable?", p.ad_flags))
    assert "not thermodynamic stability" in text and "Reference only (not predicted): DFT energy above hull" in text


# ------------------------------------------------------------------ CLI
@needs_bundles
def test_cli_predict_and_refusal():
    from perovx.cli import app

    r = CliRunner().invoke(app, ["predict", "SrTiO3"])
    assert r.exit_code == 0 and "Predicted formation enthalpy (ΔHf)" in r.output and "eV/atom" in r.output and "Emery & Wolverton 2017" in r.output
    j = CliRunner().invoke(app, ["predict", "TiSrO3", "--json", "--no-explain"])
    doc = json.loads(j.output)
    assert doc["prediction"]["composition_key"] == "Sr|Ti" and doc["parsed"]["ordering_source"] == "both" and doc["evidence"] is None
    bad = CliRunner().invoke(app, ["predict", "La0.5Sr0.5CoO3"])
    assert bad.exit_code == 2 and "FRACTIONAL_OR_DOPED" in bad.output and "Predicted" not in bad.output
    out_of_domain = CliRunner().invoke(app, ["predict", "RaTiO3"])
    assert out_of_domain.exit_code == 2 and "ELEMENT_OUT_OF_DOMAIN" in out_of_domain.output


# ------------------------------------------------------------------ documentation stays in sync with the code
def test_architecture_policy_table_lists_every_refusal_code_and_the_policy_rows():
    text = (project_root() / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for code in formula.REFUSAL_CODES:
        assert f"`{code}`" in text, code
    for needle in ("## Response policy", "Never estimate Ehull", "ELEMENT_OUT_OF_DOMAIN", "no DFT value in the dataset",
                   "made without this compound in training", "element_not_in_training"):
        assert needle in text, needle
    doc = (project_root() / "src" / "perovx" / "tools" / "policy.py").read_text(encoding="utf-8")
    assert "NEVER estimate Ehull" in doc and "ELEMENT_OUT_OF_DOMAIN" in doc


def test_validate_note_uses_observed_states_not_the_short_common_list():
    """LaMnO3 (La3+, Mn3+) is ordinary chemistry: no note, even though pymatgen's common states for Mn omit 3+."""
    ok = validate.validate(formula.parse("LaMnO3"))
    assert ok.states_observed_in_icsd and ok.notes == []
    odd = validate.validate(formula.parse("Ca2O3"))  # Ca3+ does not exist
    assert not odd.states_observed_in_icsd and odd.notes and "chemically unusual" in odd.notes[0]


@needs_bundles
def test_cli_stability_question_option():
    from perovx.cli import app

    r = CliRunner().invoke(app, ["predict", "LaMnO3", "--question", "Is LaMnO3 stable?", "--no-explain"])
    assert r.exit_code == 0 and "not thermodynamic stability" in r.output and "Reference only (not predicted)" in r.output
    plain = CliRunner().invoke(app, ["predict", "LaMnO3", "--no-explain"])
    assert "not thermodynamic stability" not in plain.output


@needs_bundles
def test_rendered_wording_details(router):
    from perovx.tools.predict import predict

    parsed = formula.parse("LaMnO3")
    p = predict(parsed, router=router, variant="leaveout_lanthanides")
    pol = policy.decide("", p.ad_flags)
    en = render.render_prediction(parsed, p, lookup.lookup_dft("La|Mn"), pol)
    assert "STRONG WARNING: An element" in en and "STRONG OUT-OF-DOMAIN" not in en  # no duplicated prefix
    assert "model trained without lanthanides" in en and "leaveout-" not in en
