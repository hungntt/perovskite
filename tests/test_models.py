"""Protocol logic with a stub model (fast), plus ensemble / applicability / factory behaviour."""
import numpy as np
import pandas as pd
import pytest

from perovx.models import evaluate as ev
from perovx.models.applicability import ApplicabilityDomain, ad_flags, uncertainty_level
from perovx.models.ensemble import LGBEnsemble
from perovx.models.train import make_model


# ------------------------------------------------------------------ pure helpers
def _pair_frame():
    # two compositions, two orders each; row order within the key is deliberately "higher" first for Ba-Zr
    return pd.DataFrame({
        "entry_id": ["Sr-Ti", "Ti-Sr", "Zr-Ba", "Ba-Zr"],
        "composition_key": ["Sr|Ti", "Sr|Ti", "Ba|Zr", "Ba|Zr"],
        "dhf": [-3.35, -3.18, -2.0, -3.0],
        "in_primary": [True, False, False, True],
        "rA": [1.44, 0.74, 0.6, 1.61],
        "fold": [0, 0, 0, 0],
    })


def test_min_of_two_takes_lowest_prediction_and_scores_against_primary_label():
    df = _pair_frame()
    res = ev.min_of_two(df, np.array([-3.30, -3.00, -2.80, -2.50])).set_index("composition_key")
    assert res.loc["Sr|Ti", "pred"] == -3.30 and res.loc["Sr|Ti", "chosen_entry"] == "Sr-Ti"
    assert res.loc["Sr|Ti", "y"] == -3.35  # primary label
    # model prefers the wrong order for Ba|Zr: min prediction is for Zr-Ba, but the label is Ba-Zr's
    assert res.loc["Ba|Zr", "chosen_entry"] == "Zr-Ba" and res.loc["Ba|Zr", "primary_entry"] == "Ba-Zr"
    assert res.loc["Ba|Zr", "y"] == -3.0 and res.loc["Ba|Zr", "pred"] == -2.8
    assert ev.order_accuracy(res.reset_index()) == 0.5


def test_size_rule_picks_larger_ra_and_uses_the_only_row_when_single():
    df = _pair_frame()
    sz = ev.size_rule_rows(df).set_index("composition_key")
    assert sz.loc["Sr|Ti", "entry_id"] == "Sr-Ti" and sz.loc["Ba|Zr", "entry_id"] == "Ba-Zr"
    one = ev.size_rule_rows(df.iloc[[1]])
    assert one["entry_id"].tolist() == ["Ti-Sr"]


def test_metrics_values():
    m = ev.metrics([0.0, 1.0, 2.0], [0.0, 1.0, 3.0])
    assert m["n"] == 3 and m["mae"] == pytest.approx(1 / 3) and m["rmse"] == pytest.approx(np.sqrt(1 / 3))


# ------------------------------------------------------------------ protocol plumbing with a stub model
class _Stub:
    def __init__(self, log, X, y):
        self.mean = float(np.mean(y))
        log.append(set(X.index))

    def predict(self, X):
        return np.full(len(X), self.mean)


@pytest.fixture()
def stub_fit(monkeypatch):
    log = []
    monkeypatch.setattr(ev, "fit", lambda kind, X, y, **kw: _Stub(log, X, y))
    return log


def test_p1_trains_on_primary_only_and_never_on_the_test_fold(dataset, feature_sets, stub_fit):
    ev.run_primary(dataset, "lightgbm", "site_full", feature_sets["site_full"], with_p3=True)
    prim = dataset[dataset.in_primary]
    assert len(stub_fit) == 5
    for k, train_idx in enumerate(stub_fit):
        rows = dataset.loc[sorted(train_idx)]
        assert rows.in_primary.all() and (rows.fold != k).all()
        assert not set(rows.composition_key) & set(prim[prim.fold == k].composition_key)


def test_p2_trains_on_both_orders_and_scores_one_row_per_primary_composition(dataset, feature_sets, stub_fit):
    out = ev.run_full(dataset, "lightgbm", "site_full", feature_sets["site_full"])
    assert len(stub_fit) == 5  # no outliers: P2 and P4 share the fit
    for k, train_idx in enumerate(stub_fit):
        rows = dataset.loc[sorted(train_idx)]
        assert (rows.fold != k).all() and (~rows.assignment.eq("higher")).sum() < len(rows)  # 'higher' rows are in training
        assert rows.assignment.eq("higher").any()
    p2 = out.oof["P2"]
    assert p2.composition_key.is_unique and len(p2) == int(dataset.in_primary.sum())
    s = ev.summarise(pd.DataFrame(out.rows))
    assert set(s.protocol) == {"P2", "P4"} and s[s.protocol == "P2"].n.iloc[0] == 2694 and s[s.protocol == "P4"].n.iloc[0] == 5276


def test_p5_never_trains_on_group_elements_and_tests_only_on_them(dataset, feature_sets, stub_fit):
    ev.run_group_leaveout(dataset, "lightgbm", "site_full", feature_sets["site_full"])
    from perovx.config import data_config

    for g, train_idx in zip(data_config().element_groups, stub_fit):
        rows = dataset.loc[sorted(train_idx)]
        assert not rows[f"grp_{g}"].any()
        assert len(rows) + int(dataset[f"grp_{g}"].sum()) == len(dataset)


# ------------------------------------------------------------------ models, ensemble, AD
def test_lightgbm_is_single_threaded():
    # 8 OpenMP threads stall on the oversubscribed shared machine (a 3 s fit did not finish in 290 s)
    assert make_model("lightgbm").get_params()["n_jobs"] == 1


def test_xgboost_is_cpu_hist_and_rf_handles_nan():
    params = make_model("xgboost").get_params()
    assert params["tree_method"] == "hist" and params["device"] == "cpu"
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(120, 4), columns=list("abcd"))
    y = X["a"] * 2 + rng.rand(120) * 0.1
    X.loc[::7, "b"] = np.nan
    rf = make_model("rf", quick=True).fit(X, y)
    assert np.isfinite(rf.predict(X)).all()


def test_ensemble_mean_std_shapes_and_roundtrip(tmp_path):
    rng = np.random.RandomState(1)
    X = pd.DataFrame(rng.rand(200, 5), columns=list("abcde"))
    y = X["a"] + 0.3 * X["b"] + rng.rand(200) * 0.05
    ens = LGBEnsemble.fit(X, y, seeds=[0, 1, 2, 3], quick=True)
    mean, std = ens.predict(X)
    assert mean.shape == std.shape == (200,) and (std >= 0).all() and std.max() > 0
    assert np.allclose(mean, ens.member_predictions(X).mean(axis=0))
    ens.save(tmp_path)
    mean2, std2 = LGBEnsemble.load(tmp_path).predict(X)
    assert np.allclose(mean, mean2) and np.allclose(std, std2)


def test_applicability_distance_and_flags():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(300, 3), columns=list("abc"))
    X.loc[::10, "c"] = np.nan  # NaN tolerated through median imputation
    ad = ApplicabilityDomain(list("abc"), k=5).fit(X)
    near = ad.knn_distance(X.iloc[:20])
    far = ad.knn_distance(pd.DataFrame({"a": [25.0], "b": [25.0], "c": [25.0]}))
    assert far[0] > near.max() * 3
    flags = ad_flags(["Sr", "Xx"], {"Sr", "Ti"}, knn_dist=5.0, knn_threshold=2.0, std=0.2, std_very_high=0.1, ox_source="none")
    assert flags == ["element_not_in_training", "knn_far", "uncertainty_very_high", "no_charge_balanced_assignment"]
    assert ad_flags(["Sr", "Ti"], {"Sr", "Ti"}, 1.0, 2.0, 0.01, 0.1, "emery") == []
    assert [uncertainty_level(s, (0.04, 0.07)) for s in (0.01, 0.05, 0.2)] == ["low", "medium", "high"]
