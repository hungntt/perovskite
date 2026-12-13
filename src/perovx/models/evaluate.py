"""Benchmark protocols P1-P6. All of them use the stored ``fold`` column (grouped by composition).

P1  primary / label order      train+test on in_primary rows (the A/B order is the one the label picked)
P2  primary / min-of-two       train on all non-outlier rows of the training folds; for each test composition
                               predict every available order, take the min; target = the primary row's dhf.
                               HEADLINE: no label is used to choose the order.
P3  primary / size rule        P1 model; the test order is the one with the larger rA
P4  full set                   train+test on all rows, scored per row (also split by lower/higher/single)
P5  element-group leave-out    train on rows without the group, test on rows containing it
P6  composition-only baseline  composition features, P1 setup
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from perovx.config import data_config
from perovx.models.train import fit, rf_tree_std


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
    }


@dataclass
class ProtocolOutput:
    rows: list[dict] = field(default_factory=list)  # one dict per fold (or per group for P5)
    oof: dict[str, pd.DataFrame] = field(default_factory=dict)  # protocol -> out-of-fold predictions


# ---------------------------------------------------------------------------------------- helpers
def min_of_two(test_all: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """One row per primary composition: the order with the lowest predicted dhf, scored against the
    primary row's dhf. ``test_all`` holds every available order of the test compositions."""
    t = test_all.assign(pred=np.asarray(pred, float))
    chosen = t.loc[t.groupby("composition_key")["pred"].idxmin()].set_index("composition_key")
    prim = t[t["in_primary"]].set_index("composition_key")
    chosen = chosen.loc[prim.index]
    return pd.DataFrame(
        {
            "composition_key": prim.index,
            "y": prim["dhf"].to_numpy(),
            "pred": chosen["pred"].to_numpy(),
            "chosen_entry": chosen["entry_id"].to_numpy(),
            "primary_entry": prim["entry_id"].to_numpy(),
            "n_orders": t.groupby("composition_key").size().loc[prim.index].to_numpy(),
            "fold": prim["fold"].to_numpy(),
        }
    )


def order_accuracy(res: pd.DataFrame) -> float:
    """Share of compositions with two available orders where the min-predicted order is the primary one."""
    two = res[res["n_orders"] > 1]
    return float((two["chosen_entry"] == two["primary_entry"]).mean()) if len(two) else float("nan")


def size_rule_rows(test_all: pd.DataFrame) -> pd.DataFrame:
    """One row per composition: the available order with the larger rA (ties: dataset order)."""
    s = test_all.sort_values(["composition_key", "rA"], ascending=[True, False], kind="mergesort")
    return s.groupby("composition_key", sort=False).head(1)


def _fold_row(protocol, feature_set, model, fold, m: dict, **extra) -> dict:
    return {"protocol": protocol, "feature_set": feature_set, "model": model, "fold": fold, **m, **extra}


# ---------------------------------------------------------------------------------------- P1 / P3 / P6
def run_primary(df, kind, set_name, cols, protocol_p1="P1", with_p3=True, params=None, quick=False) -> ProtocolOutput:
    out = ProtocolOutput()
    prim = df[df["in_primary"]]
    clean = df[~df["is_outlier"]]
    oof1, oof3 = [], []
    for k in range(data_config().n_folds):
        tr, te = prim[prim["fold"] != k], prim[prim["fold"] == k]
        model = fit(kind, tr[cols], tr["dhf"], params=params, quick=quick)
        p = model.predict(te[cols])
        out.rows.append(_fold_row(protocol_p1, set_name, kind, k, metrics(te["dhf"], p)))
        oof1.append(pd.DataFrame({"entry_id": te["entry_id"], "fold": k, "y": te["dhf"], "pred": p}))
        if with_p3:
            te_all = clean[(clean["fold"] == k) & clean["composition_key"].isin(te["composition_key"])]
            sz = size_rule_rows(te_all)
            ps = model.predict(sz[cols])
            y = te.set_index("composition_key").loc[sz["composition_key"], "dhf"].to_numpy()
            out.rows.append(_fold_row("P3", set_name, kind, k, metrics(y, ps)))
            oof3.append(pd.DataFrame({"entry_id": sz["entry_id"].to_numpy(), "fold": k, "y": y, "pred": ps}))
    out.oof[protocol_p1] = pd.concat(oof1, ignore_index=True)
    if with_p3:
        out.oof["P3"] = pd.concat(oof3, ignore_index=True)
    return out


# ---------------------------------------------------------------------------------------- P2 / P4
def run_full(df, kind, set_name, cols, params=None, quick=False, with_p2=True) -> ProtocolOutput:
    """P2 (min of two orders) and P4 (per row). When there are no outliers both train on the same rows."""
    out = ProtocolOutput()
    clean = df[~df["is_outlier"]]
    same = not df["is_outlier"].any()
    oof2, oof4 = [], []
    for k in range(data_config().n_folds):
        tr_clean = clean[clean["fold"] != k]
        te_clean = clean[clean["fold"] == k]
        m_clean = fit(kind, tr_clean[cols], tr_clean["dhf"], params=params, quick=quick)
        p_clean = m_clean.predict(te_clean[cols])
        if with_p2:
            res = min_of_two(te_clean, p_clean)
            out.rows.append(_fold_row("P2", set_name, kind, k, metrics(res["y"], res["pred"]),
                                      order_acc=order_accuracy(res)))
            oof2.append(res)
        # P4: all rows (including any outliers) in train and test
        if same:
            te4, p4 = te_clean, p_clean
        else:
            tr_all, te4 = df[df["fold"] != k], df[df["fold"] == k]
            p4 = fit(kind, tr_all[cols], tr_all["dhf"], params=params, quick=quick).predict(te4[cols])
        by_assign = {
            f"mae_{a}": float(np.abs(te4.loc[te4["assignment"] == a, "dhf"] - p4[(te4["assignment"] == a).to_numpy()]).mean())
            for a in ("lower", "higher", "single")
        }
        out.rows.append(_fold_row("P4", set_name, kind, k, metrics(te4["dhf"], p4), **by_assign))
        extra = {"tree_std": rf_tree_std(m_clean, te4[cols])} if kind == "rf" and same else {}
        oof4.append(pd.DataFrame({"entry_id": te4["entry_id"].to_numpy(), "fold": k, "y": te4["dhf"].to_numpy(),
                                  "pred": p4, "assignment": te4["assignment"].to_numpy(), **extra}))
    if with_p2:
        out.oof["P2"] = pd.concat(oof2, ignore_index=True)
    out.oof["P4"] = pd.concat(oof4, ignore_index=True)
    return out


# ---------------------------------------------------------------------------------------- P5
def run_group_leaveout(df, kind, set_name, cols, params=None, quick=False) -> ProtocolOutput:
    """Per group: train on rows without any group element, test on rows containing one."""
    out = ProtocolOutput()
    clean = df[~df["is_outlier"]]
    oof = []
    for g in data_config().element_groups:
        inc = clean[f"grp_{g}"]
        tr, te = clean[~inc], clean[inc]
        model = fit(kind, tr[cols], tr["dhf"], params=params, quick=quick)
        p = model.predict(te[cols])
        out.rows.append(_fold_row("P5-row", set_name, kind, g, metrics(te["dhf"], p)))
        res = min_of_two(te, p)
        out.rows.append(_fold_row("P5-min", set_name, kind, g, metrics(res["y"], res["pred"]),
                                  order_acc=order_accuracy(res)))
        oof.append(pd.DataFrame({"group": g, "entry_id": te["entry_id"].to_numpy(), "y": te["dhf"].to_numpy(), "pred": p}))
    out.oof["P5-row"] = pd.concat(oof, ignore_index=True)
    return out


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over folds per (protocol, feature_set, model). P5 rows (no folds) pass through."""
    keys = ["protocol", "feature_set", "model"]
    agg = rows.groupby(keys, sort=False).agg(
        n_folds=("fold", "size"), n=("n", "sum"),
        mae=("mae", "mean"), mae_std=("mae", "std"),
        rmse=("rmse", "mean"), rmse_std=("rmse", "std"),
        r2=("r2", "mean"), r2_std=("r2", "std"),
    )
    return agg.reset_index()
