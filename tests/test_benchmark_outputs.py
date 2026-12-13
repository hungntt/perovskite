"""Acceptance checks on the generated benchmark and exported models. Skipped until those exist."""
import json

import pandas as pd
import pytest

from perovx.config import project_root
from perovx.data.features import forbidden_columns

REP = project_root() / "reports" / "ml"
needs_report = pytest.mark.skipif(not (REP / "benchmark_summary.csv").exists(), reason="run `perovx ml benchmark`")
needs_models = pytest.mark.skipif(not (project_root() / "models" / "deployed" / "metadata.json").exists(), reason="run `perovx ml train`")


def _row(s, proto, fs, model="lightgbm"):
    return s[(s.protocol == proto) & (s.feature_set == fs) & (s.model == model)].iloc[0]


@needs_report
def test_headline_targets_and_plan_reproduction():
    s = pd.read_csv(REP / "benchmark_summary.csv")
    for proto, plan in (("P1", 0.102), ("P2", 0.096), ("P4", 0.175)):
        r = _row(s, proto, "site_full")
        assert abs(r.mae - plan) <= 0.02, (proto, r.mae)
    p2 = _row(s, "P2", "site_full")
    assert p2.mae <= 0.15 and p2.r2 >= 0.90  # proposal target on the headline protocol
    assert _row(s, "P1", "site_full").mae <= 0.15


@needs_report
def test_all_reports_written_and_thresholds_sane():
    for name in ("benchmark.md", "benchmark.csv", "uncertainty_levels.json", "ad_thresholds.json", "deployed_choice.json"):
        assert (REP / name).exists(), name
    unc = json.loads((REP / "uncertainty_levels.json").read_text())
    assert 0 < unc["tertiles"][0] < unc["tertiles"][1] < unc["p95"]
    assert unc["k_members"] == 10
    ad = json.loads((REP / "ad_thresholds.json").read_text())
    assert ad["knn_threshold"] > 0 and ad["n_known_elements"] == 73


@needs_models
def test_exported_models_metadata_and_holdout():
    from perovx.data.build import dataset_sha256, load_dataset
    from perovx.models.export import load_bundle

    df = load_dataset()
    for name in ("deployed", "eval_fold0"):
        b = load_bundle(name)
        m = b.metadata
        assert m["dataset_sha256"] == dataset_sha256() and m["features"] == b.ensemble.feature_names
        assert not forbidden_columns() & set(m["features"])
        assert len(b.ensemble.models) == 10 and m["parameters"]["n_estimators"] == 3000
        assert {"tertiles", "p95"} <= set(m["uncertainty"]) and m["applicability_domain"]["knn_threshold"] > 0
        assert m["cv_metrics"]["P2"]["mae"] <= 0.15
    deployed, hold = load_bundle("deployed").metadata["training"], load_bundle("eval_fold0").metadata["training"]
    assert hold["folds_used"] == [1, 2, 3, 4] and deployed["folds_used"] == [0, 1, 2, 3, 4]
    assert hold["rows"] == int(((df.fold != 0) & ~df.is_outlier).sum())


@needs_report
def test_deployed_choice_meets_the_phase_2b_acceptance_rules():
    """Addendum 1: a deployable (structure-free) set, never an Emery-geometry set, deployed P2 MAE <= 0.11."""
    from perovx.data.features import DEPLOYABLE_SETS, emery_derived_columns, load_feature_sets

    d = json.loads((REP / "deployed_choice.json").read_text())
    assert d["feature_set"] in DEPLOYABLE_SETS and d["emery_geometry_deployed"] is False
    assert d["p2_single_model_mae"] <= 0.11 and d["p2_ensemble_mean"]["mae"] <= 0.11
    assert not emery_derived_columns() & set(load_feature_sets()[d["feature_set"]])
    # the rule: site_compact_sf unless it is worse than site_compact_magpie by more than 0.01
    expected = "site_compact_sf" if d["p2_mae_site_compact_sf"] <= d["p2_mae_site_compact_magpie"] + 0.01 else "site_compact_magpie"
    assert d["feature_set"] == expected
    assert d["ensemble_mode"] in ("seeds", "bootstrap") and d["uncertainty_method"]


@needs_report
def test_paired_statistics_are_reported_for_the_three_required_comparisons():
    pairs = json.loads((REP / "paired_stats.json").read_text())
    names = " | ".join(p["comparison"] for p in pairs)
    for needle in ("site_compact_sf vs composition-only", "site_compact_sf vs site_compact (", "site_compact_sf vs site_compact_magpie"):
        assert needle in names, needle
    for p in pairs:
        assert p["ci_low"] <= p["diff"] <= p["ci_high"] and 0 <= p["p_wilcoxon"] <= 1 and p["n_compositions"] == 2694
    md = (REP / "benchmark.md").read_text(encoding="utf-8")
    assert "Paired differences in MAE" in md and "2,000 resamples, seed 0" in md


@needs_models
def test_deployed_bundle_has_no_emery_dependency_and_records_git():
    from perovx.data.features import emery_derived_columns

    m = json.loads((project_root() / "models" / "deployed" / "metadata.json").read_text())
    assert not emery_derived_columns() & set(m["features"])
    assert all(f.endswith("_sf") or f[:2] in ("A_", "B_") for f in m["features"])
    assert m["git_commit"] and isinstance(m["git_dirty"], bool) and m["parameters"]["n_jobs"] == 1
