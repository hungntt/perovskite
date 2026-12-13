"""Structure-free geometry (dataset v1.1): rules, round trip over all 5,329 pairs, no Emery dependency."""
import inspect

import numpy as np
import pandas as pd
import pytest

from perovx.config import data_config
from perovx.data import geometry_rules as gr
from perovx.data.features import ALL_SETS, DEPLOYABLE_SETS, SF_SETS, emery_derived_columns


# ------------------------------------------------------------------ rules
def test_oxidation_map_is_symmetric_and_sums_to_six_for_the_whole_grid(dataset):
    els = sorted(set(dataset.A) | set(dataset.B))
    assert len(els) == 73
    n_none = 0
    for i, a in enumerate(els):
        assert gr.oxidation_map(a, a) == {a: 3}
        for b in els[i + 1:]:
            m1, m2 = gr.oxidation_map(a, b), gr.oxidation_map(b, a)
            assert m1 == m2, (a, b)
            if m1 is None:
                n_none += 1
            else:
                assert m1[a] + m1[b] == 6 and m1[a] > 0 and m1[b] > 0
    assert n_none > 0  # e.g. alkali + alkali can never reach 6


def test_known_compounds():
    assert gr.oxidation_map("Sr", "Ti") == gr.oxidation_map("Ti", "Sr") == {"Sr": 2, "Ti": 4}
    assert gr.oxidation_map("La", "Mn") == {"La": 3, "Mn": 3}
    assert gr.oxidation_map("Li", "Na") is None and gr.oxidation_map("Cs", "Ni") is None
    sr_ti, ti_sr = gr.features_from_symbols("Sr", "Ti"), gr.features_from_symbols("Ti", "Sr")
    assert (sr_ti.oxA_sf, sr_ti.oxB_sf) == (2.0, 4.0) and (ti_sr.oxA_sf, ti_sr.oxB_sf) == (4.0, 2.0)
    assert sr_ti.rA_sf == pytest.approx(1.44) and sr_ti.rA_cn == 12 and sr_ti.rB_sf == pytest.approx(0.605) and sr_ti.rB_cn == 6
    assert sr_ti.t_sf == pytest.approx(1.002, abs=0.002) and sr_ti.tau_sf == pytest.approx(3.80, abs=0.03)
    # Emery's TiSrO3 rA of 0.74 is Ti4+ at CN VIII: the A-site chain falls back XII..IX -> VIII
    assert ti_sr.rA_sf == pytest.approx(0.74) and ti_sr.rA_cn == 8 and np.isnan(ti_sr.tau_sf) and ti_sr.tau_sf_defined == 0
    # high spin is used when Shannon lists both spins (Mn3+ HS 0.645, Co3+ HS 0.61)
    assert gr.features_from_symbols("La", "Mn").rB_sf == pytest.approx(0.645)
    assert gr.features_from_symbols("La", "Co").rB_sf == pytest.approx(0.61)
    none = gr.features_from_symbols("Li", "Na")
    assert none.ox_rule_source == "none" and np.isnan(none.oxA_sf) and np.isnan(none.t_sf) and none.tau_sf_defined == 0
    assert np.isfinite(none.dchi_AB_sf)  # electronegativity differences need no oxidation state


def test_ox_rule_source_labels():
    assert gr.features_from_symbols("Sr", "Ti").ox_rule_source == "rule"
    assert gr.features_from_symbols("Ac", "Ac").ox_rule_source == "same_cation"
    assert gr.features_from_symbols("Li", "K").ox_rule_source == "none"


# ------------------------------------------------------------------ no labels, no Emery
def test_rules_take_only_element_symbols():
    """AST check on real code references only (docstrings and comments cannot trigger or hide anything)."""
    import ast

    gr.assert_no_label_inputs()
    tree = ast.parse(inspect.getsource(gr))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            names.update(a.name for a in node.names)
            names.add(node.module or "")
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    banned = {"read_raw", "read_csv", "read_parquet", "load_dataset", "load_grid", "curate", "dhf", "RAW_LABEL",
              "assign_oxidation", "compute_site_features"}
    assert not names & banned, names & banned
    assert not any(n.startswith("valence_") for n in names)
    # the only perovx modules it may import are config (physical constants) and features (Magpie element data)
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("perovx")}
    assert modules <= {"perovx.config", "perovx.data.features"}, modules


def test_features_from_symbols_works_with_all_file_access_disabled(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("features_from_symbols must not read any file")

    monkeypatch.setattr(pd, "read_csv", boom)
    monkeypatch.setattr(pd, "read_parquet", boom)
    s = gr.features_from_symbols("Ba", "Zr")
    assert s.ox_rule_source == "rule" and np.isfinite(s.t_sf)


# ------------------------------------------------------------------ round trip over every ordered pair
def test_features_from_symbols_reproduces_every_stored_row(dataset):
    from perovx.data.build import load_grid

    grid = load_grid()
    assert len(grid) == 5329 and int((~grid.labelled).sum()) == 53 and grid.entry_id.is_unique
    cols = [c for c in grid.columns if c not in ("entry_id", "A", "B", "composition_key", "labelled")]
    assert set(gr.sf_numeric_columns()) | {"ox_rule_source"} == set(cols)

    for row in grid.itertuples(index=False):
        s = gr.features_from_symbols(row.A, row.B)
        for c in cols:
            a, b = s[c], getattr(row, c)
            if isinstance(b, str):
                assert a == b, (row.entry_id, c)
            else:
                assert (np.isnan(a) and np.isnan(b)) or a == b, (row.entry_id, c, a, b)

    # the labelled rows of the frozen dataset carry exactly the grid's values
    stored = dataset.set_index("entry_id")
    g = grid.set_index("entry_id").loc[stored.index]
    for c in cols:
        if c == "ox_rule_source":
            assert (stored[c] == g[c]).all()
        else:
            np.testing.assert_array_equal(stored[c].to_numpy(float), g[c].to_numpy(float))
    assert set(stored.index) <= set(grid.entry_id)
    assert int(grid.labelled.sum()) == len(stored)


def test_coverage_numbers_are_stable(dataset):
    from perovx.data.build import load_grid

    grid = load_grid()
    counts = grid.ox_rule_source.value_counts().to_dict()
    assert counts == {"rule": 3478, "none": 1778, "same_cation": 73}
    cov = gr.coverage_breakdown(grid.A, grid.B)
    assert cov["assigned"] == 3551 and cov["no_charge_balanced_combination"] + cov["no_shannon_radius"] == 1778


# ------------------------------------------------------------------ deployment guards
def test_structure_free_sets_contain_no_emery_derived_column(feature_sets):
    banned = emery_derived_columns()
    for name in SF_SETS + ("site_compact_magpie",):
        assert not banned & set(feature_sets[name]), name
    assert set(DEPLOYABLE_SETS) == {"site_compact_sf", "site_compact_magpie"}
    for name in DEPLOYABLE_SETS:
        assert feature_sets["_meta"][name]["deployable"] is True
    for name in ("site_full", "site_compact", "composition", "site_magpie_only", "site_full_sf"):
        assert feature_sets["_meta"][name]["deployable"] is False


def test_literal_addendum_rule_for_deployable_sets(feature_sets):
    """deployed list ∩ {rA, rB, oxA, oxB, t, mu, tau, tau_defined, rA_over_rB, dchi_*, Emery-derived} = ∅ except `_sf`."""
    legacy = {"rA", "rB", "oxA", "oxB", "t", "mu", "tau", "tau_defined", "rA_over_rB"}
    for name in DEPLOYABLE_SETS:
        for c in feature_sets[name]:
            assert c not in legacy and not (c.startswith("dchi_") and not c.endswith("_sf")), (name, c)
            assert c not in emery_derived_columns()


def test_sf_sets_listed_and_sized(feature_sets):
    for name in ALL_SETS:
        assert name in feature_sets
    assert len(feature_sets["site_full_sf"]) == 56 and len(feature_sets["site_compact_magpie"]) == 18
    assert set(feature_sets["site_compact_magpie"]) < set(feature_sets["site_compact_sf"])
    assert {"rA_sf", "rB_sf", "t_sf", "tau_sf", "oxA_sf"} <= set(feature_sets["site_compact_sf"])


def test_data_card_documents_structure_free_geometry():
    card = data_config().path("data_card").read_text(encoding="utf-8")
    for needle in ("11b. Structure-free geometry", "ox_rule_source", "Charge-balanced assignment", "Agreement with Emery",
                   "emery_derived_columns", "phase2-v1.0"):
        assert needle in card, needle
