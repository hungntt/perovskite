"""Phase 3: SHAP additivity/agreement, glossary coverage, signed aliases, factor groups."""
import numpy as np
import pandas as pd
import pytest

from perovx.config import xai_config
from perovx.data.features import DEPLOYABLE_SETS
from perovx.models.ensemble import LGBEnsemble
from perovx.xai.glossary import Glossary, GlossaryEntry, flip, load_glossary, normalise, to_feature_direction
from perovx.xai.shap_tools import ShapAdditivityError, check_additivity, explain_instance, shap_matrix, top_share


def _toy(n=300, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"chi": rng.uniform(0.8, 2.0, n), "r": rng.uniform(0.5, 1.6, n), "z": rng.randint(1, 5, n).astype(float)})
    X.loc[::9, "z"] = np.nan
    y = -1.5 * X["chi"] + 0.8 * X["r"] + 0.3 * X["z"].fillna(2) + rng.normal(0, 0.02, n)
    return X, y


@pytest.fixture(scope="module")
def toy_ens():
    X, y = _toy()
    return X, y, LGBEnsemble.fit(X, y, seeds=[0, 1, 2], quick=True)


def test_shap_is_additive_and_matches_the_shap_library(toy_ens):
    import shap

    X, y, ens = toy_ens
    contribs, base = shap_matrix(ens, X)
    pred, _ = ens.predict(X)
    assert check_additivity(contribs, base, pred) < 1e-8
    # LightGBM's pred_contrib is TreeSHAP: it must agree with shap.TreeExplainer member by member
    ref = np.mean([shap.TreeExplainer(m).shap_values(X) for m in ens.models], axis=0)
    np.testing.assert_allclose(contribs, ref, atol=1e-6)


def test_additivity_check_raises_when_violated(toy_ens):
    X, _, ens = toy_ens
    contribs, base = shap_matrix(ens, X)
    pred, _ = ens.predict(X)
    with pytest.raises(ShapAdditivityError):
        check_additivity(contribs, base, pred + 0.01)


def test_explain_instance_directions_and_ranking(toy_ens):
    X, _, ens = toy_ens
    ex = explain_instance(ens, X.iloc[3])
    assert [i.rank for i in ex.items] == list(range(1, 4))
    assert [abs(i.shap) for i in ex.items] == sorted((abs(i.shap) for i in ex.items), reverse=True)
    for it in ex.items:
        assert it.direction == ("raises" if it.shap > 0 else "lowers")
    assert abs(ex.base_value + sum(i.shap for i in ex.items) - ex.prediction) < 1e-3
    assert len(ex.top(2)) == 2
    with pytest.raises(ValueError):
        explain_instance(ens, X.iloc[:2])
    nan_row = X[X.z.isna()].iloc[0]
    assert next(i for i in explain_instance(ens, nan_row).items if i.feature_id == "z").value is None


def test_top_share_is_a_fraction():
    c = np.array([[3.0, -1.0, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0]])
    np.testing.assert_allclose(top_share(c, 2), [4 / 5, 0.5])


# ------------------------------------------------------------------ alias signs
def test_shap_contribution_is_invariant_to_decreasing_reparametrisation_but_the_trend_flips():
    """Why the alias sign flips TREND claims only. One fixed model; the feature is re-parametrised as chi' = -chi (a decreasing affine map, like
    'O-B electronegativity difference') and exact Shapley values are computed both ways. Contributions are identical, so a
    claim about this instance's contribution is never flipped; the sign of Spearman(value, SHAP) is what changes.
    (Two separately trained models are NOT used: LightGBM tie-breaking makes them differ slightly, which is not about SHAP.)"""
    import shap
    from scipy.stats import spearmanr

    X, y = _toy(n=400, seed=1)
    X = X.fillna(2.0)
    model = LGBEnsemble.fit(X, y, seeds=[0], quick=True).models[0]
    f = lambda A: model.predict(pd.DataFrame(A, columns=X.columns))            # noqa: E731  original parametrisation
    g = lambda A: f(np.column_stack([-A[:, 0], A[:, 1:]]))                   # noqa: E731  same function, chi' = -chi
    bg, test = X.iloc[:40].to_numpy(), X.iloc[100:220].to_numpy()
    reparam = lambda A: np.column_stack([-A[:, 0], A[:, 1:]])                # noqa: E731
    s1 = shap.Explainer(f, shap.maskers.Independent(bg), algorithm="exact")(test).values[:, 0]
    s2 = shap.Explainer(g, shap.maskers.Independent(reparam(bg)), algorithm="exact")(reparam(test)).values[:, 0]
    np.testing.assert_allclose(s1, s2, atol=1e-9)                              # contribution: identical, never flipped
    assert np.all(np.sign(s1[np.abs(s1) > 1e-9]) == np.sign(s2[np.abs(s2) > 1e-9]))
    rho_chi, rho_gap = spearmanr(test[:, 0], s1).correlation, spearmanr(-test[:, 0], s2).correlation
    assert rho_chi < -0.5 and rho_gap > 0.5                                    # trend: flips with the alias sign


def test_direction_mapping_for_both_alias_signs():
    # sign +1 (octahedral factor mu -> rB_sf): nothing flips
    assert to_feature_direction("raises", +1, "trend") == "raises"
    assert to_feature_direction("lowers", +1, "trend") == "lowers"
    assert to_feature_direction("raises", +1, "contribution") == "raises"
    # sign -1 (B-O electronegativity difference -> B_Electronegativity): a TREND claim flips, a CONTRIBUTION claim does not
    assert to_feature_direction("raises", -1, "trend") == "lowers"
    assert to_feature_direction("lowers", -1, "trend") == "raises"
    assert to_feature_direction("raises", -1, "contribution") == "raises"
    assert flip("raises") == "lowers" and flip("lowers") == "raises"
    with pytest.raises(ValueError):
        to_feature_direction("raises", -1, "other")


def test_glossary_matches_signed_aliases():
    gl = load_glossary()
    hit = {h.feature_id: h for h in gl.find("A larger B–O electronegativity difference tends to lower ΔHf.")}
    assert hit["B_Electronegativity"].sign == -1                       # the addendum's example
    hit = {h.feature_id: h for h in gl.find("The octahedral factor μ is large.")}
    assert hit["rB_sf"].sign == +1                                     # the addendum's other example
    assert gl.find("O–A electronegativity difference")[0].feature_id == "A_Electronegativity"
    assert gl.find("O–A electronegativity difference")[0].sign == -1
    assert gl.find("B-site oxidation state")[0].feature_id == "oxA_sf" and gl.find("B-site oxidation state")[0].sign == -1
    assert gl.find("A-site oxidation state")[0].sign == +1


def test_longest_alias_wins_and_unrelated_text_has_no_hits():
    gl = load_glossary()
    ids = [h.feature_id for h in gl.find("The Bartel tolerance factor and the Goldschmidt tolerance factor both matter.")]
    assert ids == ["tau_sf", "t_sf"]
    assert gl.find("The weather is nice and nothing about chemistry is said here.") == []
    assert normalise("O–A  Electronegativity") == "o-a electronegativity"


def test_plain_string_aliases_default_to_positive_sign():
    e = GlossaryEntry(id="x", label_en="X", site="A", unit="u", definition="d", source="s", aliases_en=["the x"])
    assert e.aliases_en[0].sign == 1
    assert Glossary([e], "draft").find("The X is high")[0].feature_id == "x"


# ------------------------------------------------------------------ coverage and configuration
def test_glossary_covers_every_deployable_feature(feature_sets):
    gl = load_glossary()
    assert gl.status == "draft"
    for name in DEPLOYABLE_SETS:
        assert gl.missing(feature_sets[name]) == [], name
    for e in gl.entries.values():
        assert e.label_en and e.definition and e.source and e.aliases_en
        assert e.label_en.lower() in {a.text.lower() for a in e.aliases_en}, e.id   # the verbatim label is itself an alias
        assert e.chem_expected_trend in (None, "raises", "lowers", "none")


def test_factor_groups_cover_features_exactly_once(feature_sets):
    groups = xai_config().factor_groups
    flat = [f for fs_ in groups.values() for f in fs_]
    assert len(flat) == len(set(flat)), "a feature is in two factor groups"
    assert set(groups) == {"a_site_electronic", "b_site_electronic", "size_geometry", "electronegativity"}
    for name in DEPLOYABLE_SETS + ("site_full_sf",):
        assert set(feature_sets[name]) <= set(flat), (name, set(feature_sets[name]) - set(flat))
