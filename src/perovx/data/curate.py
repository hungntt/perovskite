"""Curation: one row per labelled entry, with A/B assignment flags, primary subset, outliers, folds."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pymatgen.core import Composition

from perovx.config import data_config
from perovx.data.splits import assign_folds

RAW_LABEL = "Formation energy [eV/atom]"
VALENCE_STATUSES = ("numeric", "not balanced", "element not in BV")


def read_raw(path=None) -> pd.DataFrame:
    path = path or data_config().path("raw")
    return pd.read_csv(path)


def valence_status(a: pd.Series, b: pd.Series) -> pd.Series:
    """numeric if both valences are numbers; otherwise the (shared) text label."""
    an, bn = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    text = a.astype(str).where(an.isna(), b.astype(str))  # the text label of whichever side is text
    out = text.where(~(an.notna() & bn.notna()), "numeric")
    bad = set(out) - set(VALENCE_STATUSES)
    if bad:
        raise ValueError(f"unexpected valence labels: {bad}")
    return out


def robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median()
    return (x - med).abs() / (1.4826 * mad)


def group_flags(df: pd.DataFrame) -> pd.DataFrame:
    flags = {}
    for name, elements in data_config().element_groups.items():
        flags[f"grp_{name}"] = df["A"].isin(elements) | df["B"].isin(elements)
    return pd.DataFrame(flags, index=df.index)


def curate(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    cfg = data_config()
    raw = read_raw() if raw is None else raw
    df = pd.DataFrame(
        {
            "entry_id": raw["A"] + "-" + raw["B"],
            "formula": raw["Chemical formula"],
            "A": raw["A"],
            "B": raw["B"],
            "dhf": pd.to_numeric(raw[RAW_LABEL], errors="coerce"),
            "ehull_ref": pd.to_numeric(raw["Stability [eV/atom]"], errors="coerce"),
            "in_literature": raw["In literature"].astype(bool),
            "valence_A_emery": pd.to_numeric(raw["Valence A"], errors="coerce"),
            "valence_B_emery": pd.to_numeric(raw["Valence B"], errors="coerce"),
            "valence_status": valence_status(raw["Valence A"], raw["Valence B"]),
            "rA": pd.to_numeric(raw["Radius A [ang]"]),
            "rB": pd.to_numeric(raw["Radius B [ang]"]),
        }
    )
    n_raw = len(df)
    df = df[df["dhf"].notna()].reset_index(drop=True)
    assert len(df) <= n_raw

    df["composition_key"] = ["|".join(sorted([a, b])) for a, b in zip(df["A"], df["B"])]
    df["reduced_formula"] = [Composition(f).reduced_formula for f in df["formula"]]
    df["same_cation"] = df["A"] == df["B"]

    # --- A/B assignment flags ------------------------------------------------------------------
    # Ties (identical dhf): the order with the larger rA is 'lower'.
    n_in_key = df.groupby("composition_key")["entry_id"].transform("size")
    swap_missing = (n_in_key == 1) & ~df["same_cation"]
    df["swap_missing"] = swap_missing

    # rank within key: lowest dhf first, ties broken by larger rA first
    order = df.assign(_neg_rA=-df["rA"]).sort_values(["composition_key", "dhf", "_neg_rA"], kind="mergesort")
    rank = order.groupby("composition_key").cumcount()
    rank = rank.reindex(df.index)
    assignment = np.where(rank == 0, "lower", "higher")
    assignment = np.where(df["same_cation"] | swap_missing, "single", assignment)
    df["assignment"] = assignment

    # delta_swap = dhf - dhf(swapped order)
    partner = df.set_index("entry_id")["dhf"]
    swapped_id = df["B"] + "-" + df["A"]
    partner_dhf = swapped_id.map(partner)
    partner_dhf = partner_dhf.where(~df["same_cation"])
    df["delta_swap"] = df["dhf"] - partner_dhf

    # --- outliers (flagged, not deleted) --------------------------------------------------------
    df["robust_z"] = robust_z(df["dhf"])
    df["is_outlier"] = df["robust_z"] > cfg.outlier.robust_z_threshold
    df["in_primary"] = df["assignment"].isin(["lower", "single"]) & ~df["is_outlier"]

    # --- folds and element groups ---------------------------------------------------------------
    df["fold"] = assign_folds(df["composition_key"], cfg.n_folds, cfg.seeds.folds)
    df = pd.concat([df, group_flags(df)], axis=1)
    return df
