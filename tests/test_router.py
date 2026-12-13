"""Phase 2c: out-of-fold model routing. Tests that need exported bundles skip until `perovx ml train` has run."""
import json

import numpy as np
import pandas as pd
import pytest

from perovx.config import data_config, project_root
from perovx.data.features import DEPLOYABLE_SETS, emery_derived_columns
from perovx.models.router import ModelRouter, normalise_key

MODELS = project_root() / "models"
REP = project_root() / "reports" / "ml"
needs_bundles = pytest.mark.skipif(not (MODELS / "fold4" / "metadata.json").exists(), reason="run `perovx ml train`")
needs_all = pytest.mark.skipif(
    not ((MODELS / "fold4" / "metadata.json").exists() and (REP / "uncertainty_levels.json").exists()),
    reason="run `perovx ml benchmark` and `perovx ml train`")


def test_normalise_key():
    assert normalise_key("Ti|Sr") == normalise_key("Sr|Ti") == normalise_key("Sr-Ti") == "Sr|Ti"
    assert normalise_key("Ac") == "Ac|Ac"
    with pytest.raises(ValueError):
        normalise_key("A|B|C")


def test_leaveout_and_forced_deployed_routing_need_no_models(dataset):
    r = ModelRouter()
    la = r.route("La|Mn", "leaveout_lanthanides")
    assert (la.bundle_name, la.prediction_kind, la.trained_on_this_composition) == ("leaveout_lanthanides", "leaveout_lanthanides", False)
    sr = r.route("Sr|Ti", "leaveout_lanthanides")  # labelled and free of lanthanides: it WAS in that model's training data
    assert sr.trained_on_this_composition is True
    assert r.route("Sr|Ti", "deployed").trained_on_this_composition is True
    assert r.route("Sr|Ti") .prediction_kind == "out_of_fold" and r.route("Sr|Ti").trained_on_this_composition is False
    with pytest.raises(ValueError):
        r.route("Sr|Ti", "leaveout_nonsense")
    with pytest.raises(ValueError):
        r.route("Sr|Ti", "mystery")


def test_every_labelled_composition_routes_to_its_own_fold_and_unlabelled_to_deployed(dataset):
    from perovx.data.build import load_grid

    r = ModelRouter()
    for key, fold in dataset.drop_duplicates("composition_key").set_index("composition_key").fold.items():
        route = r.route(key)
        assert route.bundle_name == f"fold{fold}" and route.prediction_kind == "out_of_fold" and not route.trained_on_this_composition
    grid = load_grid()
    unlabelled = sorted(set(grid.composition_key) - set(dataset.composition_key))
    assert unlabelled == ["Ca|Ca", "Co|Cs", "Cr|Cs", "Cs|Mn", "Cs|Ni", "Ni|Ni", "Np|Np"]  # the 7 compositions with no DFT value
    for key in unlabelled:
        route = r.route(key)
        assert (route.bundle_name, route.prediction_kind) == ("deployed", "deployed") and not route.trained_on_this_composition


@needs_bundles
def test_routed_model_never_saw_the_composition(dataset):
    """For every labelled composition, its key is not among the routed bundle's training keys (from metadata)."""
    r = ModelRouter()
    keys = {}
    for k in range(5):
        meta = r.metadata(f"fold{k}")
        keys[f"fold{k}"] = set(meta["training"]["composition_keys"])
        assert meta["held_out"] == {"kind": "fold", "held_out_fold": k}
        assert meta["training"]["folds_used"] == [f for f in range(5) if f != k]
    for key in dataset.composition_key.unique():
        name = r.route(key).bundle_name
        assert key not in keys[name], (key, name)
    # the fold models together hold out every composition exactly once
    all_keys = set(dataset.composition_key)
    for k in range(5):
        held = all_keys - keys[f"fold{k}"]
        assert held == set(dataset[dataset.fold == k].composition_key)


@needs_bundles
def test_unlabelled_composition_is_not_in_the_deployed_training_keys():
    r = ModelRouter()
    dep = set(r.metadata("deployed")["training"]["composition_keys"])
    for key in ("Ca|Ca", "Co|Cs", "Np|Np"):
        assert key not in dep


@needs_bundles
def test_leaveout_bundles_exclude_their_group():
    r = ModelRouter()
    for g, els in data_config().element_groups.items():
        meta = r.metadata(f"leaveout_{g}")
        assert meta["held_out"]["leaveout_group"] == g
        for key in meta["training"]["composition_keys"]:
            assert not set(key.split("|")) & set(els), (g, key)
        assert meta["training"]["rows"] > 0


@needs_bundles
def test_bundle_metadata_contract():
    r = ModelRouter()
    for name in ["deployed"] + [f"fold{k}" for k in range(5)] + [f"leaveout_{g}" for g in data_config().element_groups]:
        m = r.metadata(name)
        assert m["feature_set"] in DEPLOYABLE_SETS
        assert m["features"] and not emery_derived_columns() & set(m["features"])
        assert m["parameters"]["n_jobs"] == 1 and m["parameters"]["n_estimators"] == 3000
        assert m["dataset_version"] == data_config().version
        assert "git_commit" in m and "git_dirty" in m and m["git_commit"]  # the commit exists since Step 0
        assert m["uncertainty"]["tertiles"][0] < m["uncertainty"]["tertiles"][1] < m["uncertainty"]["p95"]
        assert m["applicability_domain"]["knn_threshold"] > 0
        assert "relative only" in m["uncertainty"]["levels"].lower()
    # a fold bundle's thresholds are calibrated without its own fold
    assert "other than 2" in r.metadata("fold2")["uncertainty"]["calibration"]
    assert (MODELS / "eval_fold0").resolve() == (MODELS / "fold0").resolve()


@needs_all
def test_router_p2_mae_equals_the_oof_benchmark_number(dataset):
    """P2 recomputed through the router (each fold predicted by its own bundle) == the benchmark's OOF P2 MAE."""
    from perovx.models.evaluate import metrics, min_of_two

    r = ModelRouter(max_cached=1)
    clean = dataset[~dataset.is_outlier]
    maes, r2s = [], []
    for k in range(5):
        rows = clean[clean.fold == k]
        bundle, kind = r.for_composition(rows.composition_key.iloc[0])
        assert kind == "out_of_fold" and bundle.name == f"fold{k}"
        assert all(m.get_params()["n_jobs"] == 1 for m in bundle.ensemble.models)
        mean, _ = bundle.ensemble.predict(rows[bundle.metadata["features"]])
        res = min_of_two(rows, mean)
        m = metrics(res["y"], res["pred"])
        maes.append(m["mae"])
        r2s.append(m["r2"])
    bench = json.loads((REP / "uncertainty_levels.json").read_text())["p2_ensemble_mean"]
    assert abs(np.mean(maes) - bench["mae"]) < 1e-6, (np.mean(maes), bench["mae"])
    assert abs(np.mean(r2s) - bench["r2"]) < 1e-6


@needs_bundles
def test_router_caches_bundles_per_process():
    r = ModelRouter(max_cached=2)
    b1 = r.bundle("fold0")
    assert r.bundle("fold0") is b1
    r.bundle("fold1"), r.bundle("fold2")
    assert len(r._bundles) == 2 and "fold0" not in r._bundles
