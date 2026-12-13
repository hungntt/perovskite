"""Site-resolved features, the compact set for explanations, and composition-only Magpie features.

``compute_site_features`` is a pure function of (A, B, rA, rB, oxA, oxB), so the same code serves
dataset construction and inference on a user-supplied composition (Phase 4).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementProperty
from matminer.utils.data import MagpieData
from pymatgen.core import Composition, Element

from perovx.config import data_config, features_config

DIAGNOSTIC_SET = "site_magpie_only"  # extra, not in the proposal: element-identity features only


# ---------------------------------------------------------------------------------------- Magpie
@lru_cache(maxsize=1)
def _magpie() -> MagpieData:
    return MagpieData()


@lru_cache(maxsize=1)
def _magpie_property_tuple() -> tuple[str, ...]:
    props = list(ElementProperty.from_preset(features_config().magpie_preset).features)
    if props != features_config().magpie_properties:
        raise RuntimeError("configs/features.yaml magpie_properties differs from matminer's preset")
    return tuple(props)


def magpie_properties() -> list[str]:
    """The 22 Magpie properties, taken from matminer and checked against configs/features.yaml (cached)."""
    return list(_magpie_property_tuple())


@lru_cache(maxsize=None)
def element_properties(symbol: str) -> tuple[float, ...]:
    """Magpie values for one element, in ``magpie_properties()`` order (NaN if missing)."""
    el = Element(symbol)
    out = []
    for p in magpie_properties():
        v = _magpie().get_elemental_property(el, p)
        out.append(np.nan if v is None else float(v))
    return tuple(out)


def site_magpie_columns() -> list[str]:
    props = magpie_properties()
    return [f"A_{p}" for p in props] + [f"B_{p}" for p in props]


# ---------------------------------------------------------------------------------------- geometry
def tolerance_factor_tau(ra, rb, na, r_o: float):
    """Bartel et al. 2019: tau = rO/rB - nA (nA - (rA/rB) / ln(rA/rB)); defined only for rA > rB."""
    ra, rb, na = np.asarray(ra, float), np.asarray(rb, float), np.asarray(na, float)
    defined = (ra > rb) & np.isfinite(na)
    ratio = np.where(defined, ra / rb, 2.0)  # dummy value outside the domain, masked below
    tau = r_o / rb - na * (na - ratio / np.log(ratio))
    return np.where(defined, tau, np.nan), defined


def compute_site_features(df: pd.DataFrame) -> pd.DataFrame:
    """Site-resolved feature frame for rows with columns A, B, rA, rB, oxA, oxB."""
    phys = data_config().physics
    props = magpie_properties()
    a_vals = np.array([element_properties(s) for s in df["A"]])
    b_vals = np.array([element_properties(s) for s in df["B"]])
    cols = {f"A_{p}": a_vals[:, i] for i, p in enumerate(props)}
    cols.update({f"B_{p}": b_vals[:, i] for i, p in enumerate(props)})
    out = pd.DataFrame(cols, index=df.index)

    ra, rb = df["rA"].to_numpy(float), df["rB"].to_numpy(float)
    out["rA"], out["rB"] = ra, rb
    out["t"] = (ra + phys.r_oxygen) / (np.sqrt(2.0) * (rb + phys.r_oxygen))
    out["mu"] = rb / phys.r_oxygen
    tau, defined = tolerance_factor_tau(ra, rb, df["oxA"].to_numpy(float), phys.r_oxygen)
    out["tau"], out["tau_defined"] = tau, defined.astype(int)
    out["oxA"], out["oxB"] = df["oxA"].to_numpy(float), df["oxB"].to_numpy(float)
    chi_a, chi_b = out["A_Electronegativity"], out["B_Electronegativity"]
    out["dchi_AB"] = chi_a - chi_b
    out["dchi_OA"] = phys.chi_oxygen - chi_a
    out["dchi_OB"] = phys.chi_oxygen - chi_b
    out["rA_over_rB"] = ra / rb
    return out[site_full_columns()]


def site_full_columns() -> list[str]:
    return site_magpie_columns() + list(features_config().geometry_features)


# ---------------------------------------------------------------------------------------- composition
def _comp_labels() -> list[str]:
    labels = ElementProperty.from_preset(features_config().magpie_preset).feature_labels()
    return ["comp_" + l.replace("MagpieData ", "").replace(" ", "_") for l in labels]


def compute_composition_features(formulas: pd.Series) -> pd.DataFrame:
    """Composition-only Magpie (132 features). Identical for AB and BA by construction."""
    ep = ElementProperty.from_preset(features_config().magpie_preset)
    cache: dict[str, list[float]] = {}
    rows = []
    for f in formulas:
        if f not in cache:
            cache[f] = ep.featurize(Composition(f))
        rows.append(cache[f])
    return pd.DataFrame(rows, columns=_comp_labels(), index=formulas.index)


# ---------------------------------------------------------------------------------------- feature sets
def compact_candidates() -> list[str]:
    cfg = features_config().site_compact
    cols = [f"{s}_{p}" for p in cfg.site_properties for s in ("A", "B")]
    # keep A_/B_ interleaved per property, then the geometry features
    return cols + list(cfg.geometry_features)


def prune_correlated(X: pd.DataFrame, columns: list[str], threshold: float) -> tuple[list[str], list[dict]]:
    """Greedy Spearman pruning. For the most correlated pair above ``threshold`` drop the feature
    with the larger mean |rho| to the others (ties: the one listed later). Returns kept, log."""
    kept = list(columns)
    log: list[dict] = []
    while True:
        corr = X[kept].corr(method="spearman").abs()
        arr = corr.to_numpy(copy=True)
        np.fill_diagonal(arr, 0.0)
        i, j = np.unravel_index(np.nanargmax(arr), arr.shape)
        if not arr[i, j] > threshold:
            break
        mean_abs = np.round(np.nanmean(arr, axis=1), 9)  # rounding: exact duplicates must tie
        drop_i = i if (mean_abs[i], i) > (mean_abs[j], j) else j
        keep_i = j if drop_i == i else i
        log.append(
            {"dropped": kept[drop_i], "kept": kept[keep_i], "abs_spearman": round(float(arr[i, j]), 4)}
        )
        kept.pop(drop_i)
    return kept, log


SF_SETS = ("site_full_sf", "site_compact_sf", "site_compact_magpie")
DEPLOYABLE_SETS = ("site_compact_sf", "site_compact_magpie")  # the only sets a deployed model may use
ALL_SETS = ("site_full", "site_compact", "composition", DIAGNOSTIC_SET) + SF_SETS


def build_feature_sets(df: pd.DataFrame) -> dict:
    """Definitions of all feature sets from a frame that already holds every feature column (dataset v1.1).

    Emery-geometry sets (site_full, site_compact) are kept as diagnostics; the structure-free ``*_sf`` sets and
    ``site_compact_magpie`` are computable from the two element symbols alone and are the only deployable ones.
    """
    from perovx.data.geometry_rules import SF_COMPACT_GEOMETRY, SF_FULL_GEOMETRY  # local: avoids an import cycle

    thr = features_config().site_compact.spearman_drop_threshold
    full = site_full_columns()
    compact, dropped = prune_correlated(df, compact_candidates(), thr)
    magpie_only = site_magpie_columns()

    compact_magpie_cols = [c for c in compact if c[:2] in ("A_", "B_")]  # the Magpie part of site_compact
    compact_sf, dropped_sf = prune_correlated(df, compact_magpie_cols + SF_COMPACT_GEOMETRY, thr)
    meta = {
        "site_full": {"status": "diagnostic", "geometry": "emery", "deployable": False},
        "site_compact": {"status": "diagnostic", "geometry": "emery", "deployable": False},
        "composition": {"status": "baseline", "geometry": "none (formula only)", "deployable": False},
        DIAGNOSTIC_SET: {"status": "diagnostic", "geometry": "none", "deployable": False},
        "site_full_sf": {"status": "benchmark", "geometry": "rule-based (symbols only)", "deployable": False},
        "site_compact_sf": {"status": "deployable, draft pending chemist approval", "geometry": "rule-based (symbols only)",
                            "deployable": True},
        "site_compact_magpie": {"status": "deployable, draft pending chemist approval", "geometry": "none",
                                "deployable": True},
    }
    return {
        "site_full": full,
        "site_compact": compact,
        "composition": _comp_labels(),
        DIAGNOSTIC_SET: magpie_only,
        "site_full_sf": site_magpie_columns() + SF_FULL_GEOMETRY,
        "site_compact_sf": compact_sf,
        "site_compact_magpie": compact_magpie_cols,
        "site_compact_dropped": dropped,
        "site_compact_sf_dropped": dropped_sf,
        "site_compact_status": "draft - final list pending chemist approval",
        "_meta": meta,
    }


def feature_sets_path() -> Path:
    return data_config().path("processed_dir") / "feature_sets.json"


def load_feature_sets() -> dict:
    with open(feature_sets_path(), encoding="utf-8") as fh:
        return json.load(fh)


def feature_columns(name: str) -> list[str]:
    return load_feature_sets()[name]


def forbidden_columns() -> set[str]:
    return set(data_config().forbidden_columns)


def emery_derived_columns() -> set[str]:
    return set(data_config().emery_derived_columns)
