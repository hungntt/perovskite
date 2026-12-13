"""Uncertainty candidates and the P2-chosen-order evaluation used to pick one (relative measure only).

(a) seed ensemble        K LightGBM members that differ only in seed (bagging / column subsampling)
(b) composition bootstrap K members, each trained on a bootstrap resample of composition keys
(c) RF tree std          std over the trees of an RF on the same features, attached to the seed-ensemble mean

Selection: highest Spearman(std, |error|) on the P2 chosen order. A candidate must beat (a) by at least
``MARGIN`` to replace it, since the standard error of a Spearman rho on ~2.7k compositions is about 0.015.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from perovx.config import data_config
from perovx.models.evaluate import min_of_two

MARGIN = 0.02
CANDIDATES = {
    "a_seed_ensemble": "seed ensemble (current)",
    "b_composition_bootstrap": "composition-bootstrap ensemble",
    "c_rf_tree_std": "RF tree std on the seed-ensemble mean",
}


def p2_chosen(df: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    """P2 per composition from per-row out-of-fold (mean, std): the order with the lowest mean is chosen, its std is
    the reported uncertainty, the error is against the primary label. ``oof`` needs entry_id, fold, mean, std."""
    clean = df[~df["is_outlier"]].set_index("entry_id")
    parts = []
    for k in range(data_config().n_folds):
        part = oof[oof["fold"] == k]
        te = clean.loc[part["entry_id"]].reset_index()
        res = min_of_two(te, part["mean"].to_numpy())
        res["std"] = part.set_index("entry_id")["std"].loc[res["chosen_entry"]].to_numpy()
        parts.append(res)
    out = pd.concat(parts, ignore_index=True)
    out["abs_err"] = (out["y"] - out["pred"]).abs()
    return out


def evaluate_candidate(df: pd.DataFrame, oof: pd.DataFrame) -> dict:
    row_err = (oof["mean"] - oof["dhf"]).abs()
    p2 = p2_chosen(df, oof)
    per_fold = [float(g["abs_err"].mean()) for _, g in p2.groupby("fold")]
    t1, t2 = np.percentile(oof["std"], [100 / 3, 200 / 3])  # tertiles of out-of-fold std over all rows
    lvl = np.where(p2["std"] <= t1, "low", np.where(p2["std"] <= t2, "medium", "high"))
    return {
        "spearman_per_row": float(spearmanr(oof["std"], row_err).correlation),
        "spearman_p2_chosen": float(spearmanr(p2["std"], p2["abs_err"]).correlation),
        "p2_mae": float(np.mean(per_fold)),
        "tertiles": [float(t1), float(t2)],
        "p95": float(np.percentile(oof["std"], 95)),
        "mae_by_level": {lv: {"n": int((lvl == lv).sum()), "mae": float(p2.loc[lvl == lv, "abs_err"].mean())}
                         for lv in ("low", "medium", "high")},
    }


def choose(results: dict[str, dict]) -> tuple[str, str]:
    base = results["a_seed_ensemble"]["spearman_p2_chosen"]
    best = max(results, key=lambda k: results[k]["spearman_p2_chosen"])
    gain = results[best]["spearman_p2_chosen"] - base
    if best != "a_seed_ensemble" and gain >= MARGIN:
        return best, (f"{CANDIDATES[best]} beats the seed ensemble by {gain:+.3f} Spearman on the P2 chosen order "
                      f"(margin {MARGIN})")
    return "a_seed_ensemble", (f"no candidate beats the seed ensemble by >= {MARGIN} Spearman on the P2 chosen order "
                               f"(best other: {max((k for k in results if k != 'a_seed_ensemble'), key=lambda k: results[k]['spearman_p2_chosen'])} "
                               f"{max(v['spearman_p2_chosen'] for k, v in results.items() if k != 'a_seed_ensemble') - base:+.3f})")
