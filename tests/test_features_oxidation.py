import numpy as np
import pandas as pd
import pytest

from perovx.config import data_config, features_config
from perovx.data.features import (
    _comp_labels,
    compact_candidates,
    compute_composition_features,
    compute_site_features,
    forbidden_columns,
    magpie_properties,
    prune_correlated,
    site_full_columns,
)
from perovx.data.oxidation import assign_oxidation_one, pmg_oxidation_guess


def _one(a, b, ra, rb, oxa, oxb):
    return compute_site_features(pd.DataFrame({"A": [a], "B": [b], "rA": [ra], "rB": [rb], "oxA": [oxa], "oxB": [oxb]}))


def test_t_and_tau_srtio3():
    f = _one("Sr", "Ti", 1.44, 0.61, 2.0, 4.0).iloc[0]
    assert f["t"] == pytest.approx(0.999, abs=0.002)
    assert f["tau"] == pytest.approx(3.79, abs=0.03)
    assert f["tau_defined"] == 1
    assert f["mu"] == pytest.approx(0.61 / 1.40)
    assert f["dchi_OA"] == pytest.approx(3.44 - f["A_Electronegativity"])
    assert f["rA_over_rB"] == pytest.approx(1.44 / 0.61)


@pytest.mark.parametrize("ra,rb", [(0.61, 1.44), (0.9, 0.9)])  # rA < rB and rA == rB
def test_tau_nan_when_ra_not_larger(ra, rb):
    f = _one("Ti", "Sr", ra, rb, 4.0, 2.0).iloc[0]
    assert np.isnan(f["tau"]) and f["tau_defined"] == 0


def test_tau_nan_when_oxidation_unknown():
    f = _one("Sr", "Ti", 1.44, 0.61, np.nan, np.nan).iloc[0]
    assert np.isnan(f["tau"]) and f["tau_defined"] == 0 and np.isnan(f["oxA"])


def test_magpie_properties_match_config_and_count():
    assert magpie_properties() == features_config().magpie_properties and len(magpie_properties()) == 22
    assert len(site_full_columns()) == 22 * 2 + 12
    assert len(_comp_labels()) == 132


def test_composition_features_identical_for_ab_and_ba():
    X = compute_composition_features(pd.Series(["SrTiO3", "TiSrO3"]))
    assert X.shape == (2, 132) and np.allclose(X.iloc[0], X.iloc[1])


def test_oxidation_rule():
    assert assign_oxidation_one("Sr", "Ti", 2, 4) == (2.0, 4.0, "emery")
    na, nb, src = assign_oxidation_one("Ti", "Sr", np.nan, np.nan)
    assert (na, nb, src) == (4.0, 2.0, "pmg_guess")
    assert assign_oxidation_one("Ac", "Ac", np.nan, np.nan) == (3.0, 3.0, "pmg_guess")
    # numeric Emery valences that do not sum to 6 are not used
    assert assign_oxidation_one("Sr", "Ti", 2, 3)[2] != "emery"
    assert pmg_oxidation_guess("Sr", "Ti") == (2.0, 4.0)


def test_prune_correlated_drops_exact_duplicates_later_one():
    rng = np.random.RandomState(0)
    x = rng.rand(200)
    X = pd.DataFrame({"a": x, "b": rng.rand(200), "c": 3 * x + 1})
    kept, log = prune_correlated(X, ["a", "b", "c"], 0.95)
    assert kept == ["a", "b"] and log[0]["dropped"] == "c" and log[0]["kept"] == "a"


def test_feature_definitions_never_contain_forbidden_columns():
    banned = forbidden_columns()
    assert {"Stability [eV/atom]", "Magnetic moment [mu_B]", "Volume per atom [A^3/atom]", "Band gap [eV]",
            "a [ang]", "b [ang]", "c [ang]", "alpha [deg]", "beta [deg]", "gamma [deg]",
            "Lowest distortion", "Vacancy energy [eV/O atom]", "In literature"} <= banned
    for cols in (site_full_columns(), compact_candidates(), _comp_labels()):
        assert not banned & set(cols)
