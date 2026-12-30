"""Oxidation-state assignment for the A and B cations (needed for tau and the oxA/oxB features).

Rule (structure-free oxidation states):
  1. both Emery valences numeric and nA + nB == 6      -> use them        (ox_source = "emery")
  2. else A == B (A2O3)                                -> nA = nB = 3     (ox_source = "pmg_guess")
     else first pymatgen guess with O = -2, nA+nB = 6                    (ox_source = "pmg_guess")
  3. else NaN                                                            (ox_source = "none")
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from pymatgen.core import Composition

OX_SOURCES = ("emery", "pmg_guess", "none")


@lru_cache(maxsize=None)
def pmg_oxidation_guess(elem_a: str, elem_b: str) -> tuple[float, float] | None:
    """First charge-balanced (nA, nB) from pymatgen for {elem_a, elem_b}O3, or None.

    Symmetric in the arguments up to the returned order, so results are cached per ordered pair.
    """
    if elem_a == elem_b:
        return 3.0, 3.0
    comp = Composition({elem_a: 1, elem_b: 1, "O": 3})
    try:
        guesses = comp.oxi_state_guesses(oxi_states_override={"O": [-2]})
    except Exception:  # pymatgen raises for some exotic elements; treat as "no guess"
        return None
    for guess in guesses:
        na, nb = guess.get(elem_a), guess.get(elem_b)
        if na is None or nb is None:
            continue
        if math.isclose(na, round(na)) and math.isclose(nb, round(nb)) and round(na) + round(nb) == 6:
            return float(round(na)), float(round(nb))
    return None


def assign_oxidation_one(
    elem_a: str, elem_b: str, valence_a_emery: float | None, valence_b_emery: float | None
) -> tuple[float, float, str]:
    va = np.nan if valence_a_emery is None else float(valence_a_emery)
    vb = np.nan if valence_b_emery is None else float(valence_b_emery)
    if not (math.isnan(va) or math.isnan(vb)) and math.isclose(va + vb, 6.0):
        return va, vb, "emery"
    guess = pmg_oxidation_guess(elem_a, elem_b)
    if guess is not None:
        return guess[0], guess[1], "pmg_guess"
    return np.nan, np.nan, "none"


def assign_oxidation(df: pd.DataFrame) -> pd.DataFrame:
    """Return oxA, oxB, ox_source for a frame with A, B, valence_A_emery, valence_B_emery."""
    rows = [
        assign_oxidation_one(a, b, va, vb)
        for a, b, va, vb in zip(df["A"], df["B"], df["valence_A_emery"], df["valence_B_emery"])
    ]
    out = pd.DataFrame(rows, columns=["oxA", "oxB", "ox_source"], index=df.index)
    return out
