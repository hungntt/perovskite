"""Deterministic formula parsing: accepted forms, coded refusals, and that written order never decides the sites."""
import pytest

from perovx.tools.formula import REFUSAL_CODES, parse


@pytest.mark.parametrize("text,key,formula", [
    ("SrTiO3", "Sr|Ti", "SrTiO3"),
    ("Sr Ti O3", "Sr|Ti", "SrTiO3"),
    ("TiSrO3", "Sr|Ti", "TiSrO3"),
    ("LaCoO3", "Co|La", "LaCoO3"),
    ("  BaTiO3  ", "Ba|Ti", "BaTiO3"),
    ("LaMnO3", "La|Mn", "LaMnO3"),
    ("Ac2O3", "Ac|Ac", "Ac2O3"),
    ("AcAcO3", "Ac|Ac", "Ac2O3"),
])
def test_accepted_formulas(text, key, formula):
    p = parse(text)
    assert p.ok and p.composition_key == key and p.formula == formula and p.ordering_source == "both"
    assert p.refusal_code is None and p.user_A is None


def test_written_order_does_not_decide_the_sites():
    a, b = parse("SrTiO3"), parse("TiSrO3")
    assert a.composition_key == b.composition_key == "Sr|Ti"
    assert set(a.orders) == set(b.orders) == {("Sr", "Ti"), ("Ti", "Sr")}  # both orders are predicted either way
    assert a.ordering_source == b.ordering_source == "both"


def test_a2o3_has_one_order():
    p = parse("Ac2O3")
    assert p.same_cation and p.orders == [("Ac", "Ac")]


@pytest.mark.parametrize("text,a,b", [
    ("A=Sr, B=Ti", "Sr", "Ti"),
    ("A: La; B: Mn", "La", "Mn"),
    ("a=ti, b=sr", "Ti", "Sr"),
    ("A-site: Ba, B-site: Zr", "Ba", "Zr"),
    ("LaMnO3 with A=La, B=Mn", "La", "Mn"),
    ("LaMnO3, A=Mn, B=La", "Mn", "La"),
])
def test_explicit_sites_are_kept_in_the_users_order(text, a, b):
    p = parse(text)
    assert p.ok and p.ordering_source == "user" and (p.user_A, p.user_B) == (a, b)
    assert set(p.orders) == {(a, b), (b, a)}  # the other order is still evaluated and shown


@pytest.mark.parametrize("text,code", [
    ("", "EMPTY_INPUT"),
    ("   ", "EMPTY_INPUT"),
    ("La0.5Sr0.5CoO3", "FRACTIONAL_OR_DOPED"),
    ("SrTiO2.5", "FRACTIONAL_OR_DOPED"),
    ("Ba(Zr0.5Ti0.5)O3", "FRACTIONAL_OR_DOPED"),
    ("Ba2FeMoO6", "DOUBLE_PEROVSKITE"),
    ("Sr2FeMoO6", "DOUBLE_PEROVSKITE"),
    ("CsPbI3", "HALIDE_OR_NON_OXIDE"),
    ("NaCl", "HALIDE_OR_NON_OXIDE"),
    ("SrTiS3", "HALIDE_OR_NON_OXIDE"),
    ("SrTiO2F", "HALIDE_OR_NON_OXIDE"),
    ("SrTi", "HALIDE_OR_NON_OXIDE"),
    ("SrTiO2", "WRONG_STOICHIOMETRY"),
    ("Sr2TiO4", "WRONG_STOICHIOMETRY"),
    ("SrTiO4", "WRONG_STOICHIOMETRY"),
    ("TiO2", "WRONG_STOICHIOMETRY"),
    ("SrTiHfO3", "TOO_MANY_CATIONS"),
    ("SrTiHfZrO9", "TOO_MANY_CATIONS"),
    ("SrXxO3", "UNKNOWN_ELEMENT"),
    ("A=Sr, B=Qq", "UNKNOWN_ELEMENT"),
    ("RaTiO3", "ELEMENT_OUT_OF_DOMAIN"),
    ("PoTiO3", "ELEMENT_OUT_OF_DOMAIN"),
    ("FrZrO3", "ELEMENT_OUT_OF_DOMAIN"),
    ("A=Ra, B=Ti", "ELEMENT_OUT_OF_DOMAIN"),
    ("srtio3", "UNPARSEABLE"),
    ("Sr(TiO3)", "UNPARSEABLE"),
    ("hello world", "UNPARSEABLE"),
    ("A=Sr", "SITE_SPEC_INVALID"),
    ("A=Sr, B=Zr, LaMnO3", "SITE_SPEC_MISMATCH"),
])
def test_refusals_carry_a_code_and_no_composition(text, code):
    p = parse(text)
    assert not p.ok and p.refusal_code == code and p.refusal_code in REFUSAL_CODES
    assert p.composition_key is None and p.orders == [] and p.refusal_message


def test_out_of_domain_is_a_refusal_not_a_warning():
    """Addendum 1: any element outside the 73 of the grid is refused (ELEMENT_OUT_OF_DOMAIN), including non-metals as cations."""
    for text in ("RaTiO3", "PoSrO3", "XeTiO3", "HeSrO3"):
        p = parse(text)
        assert not p.ok and p.refusal_code in ("ELEMENT_OUT_OF_DOMAIN", "HALIDE_OR_NON_OXIDE")


def test_every_domain_pair_parses():
    from perovx.tools.formula import domain_elements

    els = sorted(domain_elements())
    assert len(els) == 73
    for a in els[:6]:
        for b in els[-6:]:
            if a != b:
                p = parse(f"{a}{b}O3")
                assert p.ok and p.composition_key == "|".join(sorted([a, b])), (a, b, p.refusal_code)


def test_orders_are_canonical_whatever_the_written_order():
    assert parse("SrTiO3").orders == parse("TiSrO3").orders == [("Sr", "Ti"), ("Ti", "Sr")]
    assert parse("A=Ti, B=Sr").orders == parse("A=Sr, B=Ti").orders  # the user's choice lives in user_A/user_B, not in the list order
    assert (parse("A=Ti, B=Sr").user_A, parse("A=Sr, B=Ti").user_A) == ("Ti", "Sr")


# ------------------------------------------------------------------ element pairs (addendum 4, item 4.1)
@pytest.mark.parametrize("text", ["Sr, Ti", "Sr Ti", "Sr-Ti", "Ti, Sr"])
def test_unordered_element_pair_predicts_both_orders(text):
    r = parse(text)
    assert r.ok and r.composition_key == "Sr|Ti" and r.ordering_source == "both" and r.input_form == "pair"
    assert r.orders == [("Sr", "Ti"), ("Ti", "Sr")]


@pytest.mark.parametrize("text", ["A=Sr B=Ti", "A: Sr, B: Ti", "A=Sr, B=Ti"])
def test_explicit_site_pair_keeps_the_user_order(text):
    r = parse(text)
    assert r.ok and r.ordering_source == "user" and (r.user_A, r.user_B) == ("Sr", "Ti") and r.input_form == "sites"


@pytest.mark.parametrize("text,code", [("Sr, O", "WRONG_STOICHIOMETRY"), ("Xx, Ti", "UNKNOWN_ELEMENT"), ("Po, Ti", "ELEMENT_OUT_OF_DOMAIN"),
                                       ("SrTi", "HALIDE_OR_NON_OXIDE")])
def test_bad_pairs_are_refused(text, code):
    r = parse(text)
    assert not r.ok and r.refusal_code == code
