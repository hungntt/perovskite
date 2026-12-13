"""Paired comparison of two feature sets on the same compositions.

Unit of resampling = composition (both A/B orders of a composition always travel together). For P2/P6 each
composition contributes one absolute error; for P4 it contributes the sum and count of its per-row errors.
Reports the MAE difference A - B (negative = A better) with a bootstrap 95% CI (2,000 resamples, seed 0) and a
Wilcoxon signed-rank p-value on the per-composition mean absolute errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

N_BOOT = 2000
SEED = 0


def unit_errors(oof: pd.DataFrame, key_of_entry: pd.Series | None = None) -> pd.DataFrame:
    """Per-composition error sums/counts from an out-of-fold frame (columns y, pred and composition_key or entry_id)."""
    d = oof.copy()
    if "composition_key" not in d.columns:
        d["composition_key"] = d["entry_id"].map(key_of_entry)
    d["abs_err"] = (d["y"] - d["pred"]).abs()
    g = d.groupby("composition_key")["abs_err"].agg(["sum", "count"])
    return g.rename(columns={"sum": "err_sum", "count": "n"})


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """a, b: outputs of ``unit_errors`` for the two sets. Units are intersected and aligned."""
    keys = a.index.intersection(b.index)
    a, b = a.loc[keys], b.loc[keys]
    n = a["n"].to_numpy(float)
    sa, sb = a["err_sum"].to_numpy(float), b["err_sum"].to_numpy(float)
    mean_a, mean_b = sa.sum() / n.sum(), sb.sum() / n.sum()
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(keys), size=(n_boot, len(keys)))
    boot = (sa[idx].sum(axis=1) - sb[idx].sum(axis=1)) / n[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ua, ub = sa / n, sb / n  # per-composition mean abs error
    diff = ua - ub
    p = float(wilcoxon(ua, ub).pvalue) if np.any(diff != 0) else float("nan")
    return {
        "n_compositions": int(len(keys)), "n_rows": int(n.sum()),
        "mae_a": float(mean_a), "mae_b": float(mean_b), "diff": float(mean_a - mean_b),
        "ci_low": float(lo), "ci_high": float(hi), "rel_diff": float((mean_a - mean_b) / mean_b),
        "share_a_better": float((diff < 0).mean()), "p_wilcoxon": p,
    }
