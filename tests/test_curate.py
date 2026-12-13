"""Curation rules on a tiny hand-made raw frame (independent of the frozen dataset)."""
import numpy as np
import pandas as pd
import pytest

from perovx.data.curate import curate, robust_z, valence_status
from perovx.data.splits import assign_folds


def _raw(rows):
    cols = ["Chemical formula", "A", "B", "In literature", "Valence A", "Valence B", "Radius A [ang]",
            "Radius B [ang]", "Lowest distortion", "Formation energy [eV/atom]", "Stability [eV/atom]"]
    return pd.DataFrame(rows, columns=cols)


def _row(a, b, dhf, ra=1.0, rb=0.6, va="not balanced", vb="not balanced"):
    return [f"{a}{b}O3", a, b, False, va, vb, ra, rb, "cubic", dhf, 0.0]


def test_assignment_lower_higher_single_and_delta_swap():
    raw = _raw([
        _row("Sr", "Ti", -3.354, 1.44, 0.61, 2, 4),
        _row("Ti", "Sr", -3.182, 0.74, 1.18),
        _row("Ba", "Zr", -3.0), _row("Zr", "Ba", "-"),          # swapped partner unlabelled -> single
        _row("Ac", "Ac", -2.7),                                   # same cation -> single
        _row("Mg", "Si", -1.0, 1.0, 0.5), _row("Si", "Mg", -1.0, 0.8, 0.9),  # tie -> larger rA is lower
    ])
    df = curate(raw).set_index("entry_id")
    assert df.loc["Sr-Ti", "assignment"] == "lower" and df.loc["Ti-Sr", "assignment"] == "higher"
    assert df.loc["Sr-Ti", "delta_swap"] == pytest.approx(-0.172)
    assert df.loc["Ti-Sr", "delta_swap"] == pytest.approx(0.172)
    assert df.loc["Ba-Zr", "assignment"] == "single" and df.loc["Ba-Zr", "swap_missing"]
    assert np.isnan(df.loc["Ba-Zr", "delta_swap"])
    assert "Zr-Ba" not in df.index  # unlabelled rows are dropped
    assert df.loc["Ac-Ac", "assignment"] == "single" and not df.loc["Ac-Ac", "swap_missing"]
    assert df.loc["Mg-Si", "assignment"] == "lower" and df.loc["Si-Mg", "assignment"] == "higher"
    # primary subset: exactly one row per composition
    prim = df[df.in_primary]
    assert prim.composition_key.is_unique and set(prim.composition_key) == set(df.composition_key)
    assert df.loc["Sr-Ti", "composition_key"] == df.loc["Ti-Sr", "composition_key"] == "Sr|Ti"
    assert df.loc["Sr-Ti", "reduced_formula"] == df.loc["Ti-Sr", "reduced_formula"]


def test_outlier_flagged_not_deleted_and_excluded_from_primary():
    rows = [_row(a, b, -2.0 + 0.01 * i) for i, (a, b) in enumerate(
        [("La", "Mn"), ("La", "Co"), ("La", "Fe"), ("La", "Ni"), ("La", "Cr"), ("La", "V"), ("La", "Ti"), ("La", "Sc")])]
    rows.append(_row("Cs", "Pt", 9.0))
    df = curate(_raw(rows))
    assert len(df) == 9 and df.is_outlier.sum() == 1
    out = df[df.is_outlier].iloc[0]
    assert out.entry_id == "Cs-Pt" and not out.in_primary


def test_robust_z_matches_definition():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    z = robust_z(x)
    assert z.iloc[-1] == pytest.approx(97.0 / (1.4826 * 1.0))


def test_valence_status_labels():
    a = pd.Series([2, "not balanced", "element not in BV"], dtype=object)
    b = pd.Series([4, "not balanced", "element not in BV"], dtype=object)
    assert valence_status(a, b).tolist() == ["numeric", "not balanced", "element not in BV"]


def test_assign_folds_groups_keys_and_is_deterministic():
    keys = pd.Series(["a|b", "a|b", "c|d", "e|f", "e|f", "g|h", "i|j", "k|l"] * 5)
    f1, f2 = assign_folds(keys, 5, 0), assign_folds(keys, 5, 0)
    assert f1.equals(f2) and not f1.equals(assign_folds(keys, 5, 1))
    assert (pd.DataFrame({"k": keys, "f": f1}).groupby("k").f.nunique() == 1).all()
