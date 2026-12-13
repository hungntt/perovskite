"""Structure-free geometry (dataset v1.1): every quantity here is a function of the two element symbols
and the site they sit on. Nothing reads a label, an Emery valence or an Emery radius.

``oxidation_map(X, Y)``      symmetric element -> oxidation-state map with n + m = 6 (A==B: 3/3)
``shannon_radius(el, n, s)`` Shannon ionic radius with a coordination-number fallback chain per site
``features_from_symbols``    the single code path that produces every structure-free model input
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from pymatgen.core import Element

from perovx.config import data_config
from perovx.data.features import element_properties, magpie_properties, site_magpie_columns

# Fallback chains (IMPLEMENTATION addendum 1, Phase 2b item 2). `strict_cn: true` in configs/data.yaml keeps only the first CN.
CN_CHAIN_FALLBACK = {
    "A": ("XII", "XI", "X", "IX", "VIII", "VII", "VI"),
    "B": ("VI", "V", "VII", "IV", "VIII"),
}
NOMINAL_CN = {"A": 12, "B": 6}
CN_CHAIN = ({s: c[:1] for s, c in CN_CHAIN_FALLBACK.items()} if data_config().strict_cn else CN_CHAIN_FALLBACK)


def radius_cn_fallback(rA_cn: float, rB_cn: float) -> bool:
    """True if either radius was taken at a coordination number other than the nominal XII (A) / VI (B)."""
    return bool((rA_cn == rA_cn and rA_cn != NOMINAL_CN["A"]) or (rB_cn == rB_cn and rB_cn != NOMINAL_CN["B"]))


ROMAN_TO_INT = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12}

OX_SOURCES = ("rule", "same_cation", "none")

# columns added by this module, in the order they are stored
GEOMETRY_COLUMNS = [
    "oxA_sf", "oxB_sf", "rA_sf", "rB_sf", "rA_cn", "rB_cn", "ox_rule_source",
    "t_sf", "mu_sf", "tau_sf", "tau_sf_defined",
    "dchi_AB_sf", "dchi_OA_sf", "dchi_OB_sf", "rA_over_rB_sf",
]
# the numeric subset used as model inputs by the *_sf feature sets
SF_FULL_GEOMETRY = [
    "rA_sf", "rB_sf", "t_sf", "mu_sf", "tau_sf", "tau_sf_defined", "oxA_sf", "oxB_sf",
    "dchi_AB_sf", "dchi_OA_sf", "dchi_OB_sf", "rA_over_rB_sf",
]
SF_COMPACT_GEOMETRY = ["rA_sf", "rB_sf", "t_sf", "tau_sf", "oxA_sf"]


_CHI_IDX = magpie_properties().index("Electronegativity")
_PROPS = magpie_properties()


# ------------------------------------------------------------------------------------------ radii
@lru_cache(maxsize=None)
def shannon_radius(symbol: str, oxidation_state: int, site: str) -> tuple[float, int] | None:
    """(radius in Angstrom, coordination number) for the first CN of the site's chain that has data.

    High spin is used when Shannon lists both spins. Returns None if no CN in the chain has a value.
    """
    table = Element(symbol).data.get("Shannon radii")
    if not table:
        return None
    by_cn = table.get(str(int(oxidation_state)))
    if not by_cn:
        return None
    for cn in CN_CHAIN[site]:
        spins = by_cn.get(cn)
        if not spins:
            continue
        key = "" if "" in spins else ("High Spin" if "High Spin" in spins else next(iter(spins)))
        return float(spins[key]["ionic_radius"]), ROMAN_TO_INT[cn]
    return None


# ------------------------------------------------------------------------------------------ oxidation
@lru_cache(maxsize=None)
def _positive_states(symbol: str) -> tuple[int, ...]:
    return tuple(sorted(int(s) for s in Element(symbol).oxidation_states if s > 0))


@lru_cache(maxsize=None)
def _oxidation_map_sorted(x: str, y: str) -> tuple[int, int] | None:
    """States (n_x, n_y) for the alphabetically sorted pair x < y, or None."""
    common_x, common_y = set(Element(x).common_oxidation_states), set(Element(y).common_oxidation_states)
    icsd_x, icsd_y = set(Element(x).icsd_oxidation_states), set(Element(y).icsd_oxidation_states)
    candidates = []
    for n in _positive_states(x):
        m = 6 - n
        if m not in _positive_states(y):
            continue
        # a Shannon radius must exist for the pair in at least one of the two site arrangements
        x_on_a = shannon_radius(x, n, "A") is not None and shannon_radius(y, m, "B") is not None
        y_on_a = shannon_radius(y, m, "A") is not None and shannon_radius(x, n, "B") is not None
        if not (x_on_a or y_on_a):
            continue
        score = (n in common_x) + (m in common_y)
        icsd = (n in icsd_x) + (m in icsd_y)
        # best first: higher score, more ICSD states, smaller |n - m|, then lexicographic for determinism
        candidates.append((-score, -icsd, abs(n - m), n, m))
    if not candidates:
        return None
    best = min(candidates)
    return best[3], best[4]


def oxidation_map(a: str, b: str) -> dict[str, int] | None:
    """Symmetric element -> oxidation-state map for the pair, n + m = 6. A == B gives {A: 3}.

    ``oxidation_map("Sr", "Ti") == oxidation_map("Ti", "Sr") == {"Sr": 2, "Ti": 4}``.
    None when no candidate exists.
    """
    if a == b:
        return {a: 3}
    x, y = sorted((a, b))
    res = _oxidation_map_sorted(x, y)
    return None if res is None else {x: res[0], y: res[1]}


# ------------------------------------------------------------------------------------------ features
def _geometry(a: str, b: str) -> dict:
    """Geometry columns for the ordered pair (A on the A site, B on the B site)."""
    phys = data_config().physics
    nan = float("nan")
    out = dict.fromkeys(GEOMETRY_COLUMNS, nan)
    out["ox_rule_source"] = "none"
    out["tau_sf_defined"] = 0

    omap = oxidation_map(a, b)
    chi_a, chi_b = element_properties(a)[_CHI_IDX], element_properties(b)[_CHI_IDX]
    out["dchi_AB_sf"] = chi_a - chi_b
    out["dchi_OA_sf"] = phys.chi_oxygen - chi_a
    out["dchi_OB_sf"] = phys.chi_oxygen - chi_b
    if omap is None:
        return out
    na, nb = omap[a], omap[b]
    out["ox_rule_source"] = "same_cation" if a == b else "rule"
    out["oxA_sf"], out["oxB_sf"] = float(na), float(nb)
    ra = shannon_radius(a, na, "A")
    rb = shannon_radius(b, nb, "B")
    if ra is not None:
        out["rA_sf"], out["rA_cn"] = ra[0], float(ra[1])
    if rb is not None:
        out["rB_sf"], out["rB_cn"] = rb[0], float(rb[1])
    if ra is not None and rb is not None:
        r_a, r_b, r_o = ra[0], rb[0], phys.r_oxygen
        out["t_sf"] = (r_a + r_o) / (math.sqrt(2.0) * (r_b + r_o))
        out["rA_over_rB_sf"] = r_a / r_b
        if r_a > r_b:
            out["tau_sf"] = r_o / r_b - na * (na - (r_a / r_b) / math.log(r_a / r_b))
            out["tau_sf_defined"] = 1
    if rb is not None:
        out["mu_sf"] = rb[0] / phys.r_oxygen
    return out


def features_from_symbols(a: str, b: str) -> pd.Series:
    """Every structure-free model input for the ordered pair (A, B): Magpie A_/B_ properties plus the
    geometry columns. This is the single code path used to build the dataset and at inference time.
    """
    pa, pb = element_properties(a), element_properties(b)
    row = {f"A_{p}": pa[i] for i, p in enumerate(_PROPS)}
    row.update({f"B_{p}": pb[i] for i, p in enumerate(_PROPS)})
    row.update(_geometry(a, b))
    return pd.Series(row, name=f"{a}-{b}", dtype=object).infer_objects()


def features_frame_from_symbols(a_list, b_list) -> pd.DataFrame:
    """Vectorised wrapper: one ``features_from_symbols`` call per distinct ordered pair."""
    cols = site_magpie_columns() + GEOMETRY_COLUMNS
    cache: dict[tuple[str, str], list] = {}
    rows = []
    for a, b in zip(a_list, b_list):
        if (a, b) not in cache:
            s = features_from_symbols(a, b)
            cache[(a, b)] = [s[c] for c in cols]
        rows.append(cache[(a, b)])
    df = pd.DataFrame(rows, columns=cols)
    for c in cols:
        if c != "ox_rule_source":
            df[c] = df[c].astype(float)
    return df


def sf_numeric_columns() -> list[str]:
    return site_magpie_columns() + [c for c in GEOMETRY_COLUMNS if c != "ox_rule_source"]


def coverage_breakdown(a_list, b_list) -> dict:
    """Why ordered pairs get no oxidation map: no n + m = 6 among known positive states (hard ceiling of the
    oxidation-state table), or states exist but no Shannon radius in either site arrangement."""
    n = no_sum = no_radius = assigned = 0
    for a, b in zip(a_list, b_list):
        n += 1
        if a == b or oxidation_map(a, b) is not None:
            assigned += 1
        elif not any((6 - m) in _positive_states(b) for m in _positive_states(a)):
            no_sum += 1
        else:
            no_radius += 1
    return {"pairs": n, "assigned": assigned, "no_charge_balanced_combination": no_sum, "no_shannon_radius": no_radius}


def assert_no_label_inputs() -> None:
    """Documentation-by-test hook: the rule functions take only element symbols (checked by signature)."""
    import inspect

    for fn in (oxidation_map, shannon_radius, features_from_symbols, _geometry):
        params = list(inspect.signature(fn).parameters)
        assert params in (["a", "b"], ["symbol", "oxidation_state", "site"]), (fn.__name__, params)
    _ = np  # keep numpy import for downstream users of this module
