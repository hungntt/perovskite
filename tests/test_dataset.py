"""Properties of the frozen dataset (built on first use)."""
import json

import pytest

from perovx.config import data_config
from perovx.data.build import _sha256
from perovx.data.features import forbidden_columns


def test_counts(dataset):
    assert len(dataset) == 5276
    assert int(dataset.same_cation.sum()) == 70
    assert dataset.composition_key.nunique() == 2694
    assert dataset.dhf.notna().all() and dataset.dhf.between(-3.9, 1.9).all()
    assert int(dataset.in_literature.sum()) == 222


def test_in_primary_is_one_row_per_key(dataset):
    prim = dataset[dataset.in_primary]
    assert prim.composition_key.is_unique
    assert len(prim) == 2694 - int(dataset.is_outlier.sum())
    assert not prim.is_outlier.any()
    assert set(prim.assignment) <= {"lower", "single"}


def test_lower_is_lower_and_both_orders_present(dataset):
    two = dataset[dataset.assignment.isin(["lower", "higher"])]
    g = two.groupby("composition_key")
    assert (g.size() == 2).all()
    low = two[two.assignment == "lower"].set_index("composition_key").dhf
    high = two[two.assignment == "higher"].set_index("composition_key").dhf
    assert (low <= high.reindex(low.index)).all()


def test_folds_group_by_composition(dataset):
    assert (dataset.groupby("composition_key").fold.nunique() == 1).all()  # no key spans two folds
    assert set(dataset.fold) == set(range(5))
    sizes = dataset.groupby("fold").composition_key.nunique()
    assert sizes.max() - sizes.min() <= 1


def test_feature_sets_disjoint_from_forbidden_and_present(dataset, feature_sets):
    banned = forbidden_columns()
    from perovx.data.features import ALL_SETS

    for name in ALL_SETS:
        cols = feature_sets[name]
        assert cols and not banned & set(cols), name
        assert set(cols) <= set(dataset.columns), name
    assert len(feature_sets["site_full"]) == 56 and len(feature_sets["composition"]) == 132
    assert set(feature_sets["site_compact"]) <= set(feature_sets["site_full"])


def test_features_finite_where_expected(dataset, feature_sets):
    import numpy as np

    magpie = [c for c in feature_sets["site_full"] if c[:2] in ("A_", "B_")]
    assert np.isfinite(dataset[magpie].to_numpy()).all()
    assert np.isfinite(dataset[feature_sets["composition"]].to_numpy()).all()
    nan_ok = {"tau", "oxA", "oxB"}
    for c in set(feature_sets["site_full"]) - nan_ok:
        assert dataset[c].notna().all(), c


def test_manifest_matches_files(dataset):
    cfg = data_config()
    manifest = json.loads(cfg.path("manifest").read_text(encoding="utf-8"))
    for name, meta in manifest["files"].items():
        assert _sha256(cfg.path("processed_dir") / name) == meta["sha256"], name
    assert manifest["counts"]["all"] == len(dataset) and manifest["counts"]["primary"] == int(dataset.in_primary.sum())
    assert manifest["raw_sha256"] == cfg.source.sha256 and manifest["version"] == cfg.version
    card = cfg.path("data_card").read_text(encoding="utf-8")
    for needle in ("CC BY 4.0", "primary", "Forbidden as features", "Folds", "Oxidation states", "Outlier rule"):
        assert needle in card


def test_srtio3_row(dataset):
    r = dataset[dataset.entry_id == "Sr-Ti"].iloc[0]
    assert r.dhf == pytest.approx(-3.354) and r.assignment == "lower" and r.in_primary
    assert (r.oxA, r.oxB, r.ox_source) == (2.0, 4.0, "emery")
    assert r.t == pytest.approx(0.999, abs=0.002) and r.tau == pytest.approx(3.79, abs=0.03)
