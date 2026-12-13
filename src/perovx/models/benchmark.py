"""`perovx ml benchmark`: run P1-P6, decide the deployed feature set, calibrate uncertainty levels and the
applicability domain, and write reports/ml/*."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from perovx.config import data_config, models_config, project_root
from perovx.data.build import dataset_sha256, load_dataset
from perovx.data.features import ALL_SETS, DEPLOYABLE_SETS, DIAGNOSTIC_SET, load_feature_sets
from perovx.models import figures, paired
from perovx.models import uncertainty as unc_mod
from perovx.models.applicability import ApplicabilityDomain, percentile
from perovx.models.ensemble import LGBEnsemble, write_json
from perovx.models.evaluate import (
    metrics,
    min_of_two,
    order_accuracy,
    run_full,
    run_group_leaveout,
    run_primary,
    summarise,
)
from perovx.models.train import MODEL_KINDS, MODEL_LABELS

# Section 1 numbers from the build plan (LightGBM, site-resolved, composition-grouped 5-fold CV)
PLAN_REFERENCE = {
    "P1": (0.102, 0.969), "P2": (0.096, 0.971), "P3": (0.133, 0.937), "P4": (0.175, 0.911),
    "P4-composition": (0.47, 0.57),
}
PLAN_P5_ROW_MAE = {"lanthanides": 0.33, "actinides": 0.40, "tm3d": 0.33, "alkali_alkaline_earth": 0.79,
                   "noble_4d5d": 0.39}
TOLERANCE = 0.02  # the plan's acceptance band on MAE, eV/atom

SITE_GRID = [("site_compact_sf", MODEL_KINDS), ("site_compact_magpie", MODEL_KINDS), ("site_full_sf", MODEL_KINDS),
             ("site_full", MODEL_KINDS), ("site_compact", MODEL_KINDS), (DIAGNOSTIC_SET, ("lightgbm",))]
COMP_GRID = [("composition", MODEL_KINDS)]


def reports_dir(quick: bool) -> Path:
    d = project_root() / "reports" / ("ml_quick" if quick else "ml")
    d.mkdir(parents=True, exist_ok=True)
    return d


_BASE_COLS = ["entry_id", "composition_key", "dhf", "fold", "in_primary", "is_outlier", "assignment", "rA"]


def _content_key(df: pd.DataFrame, cols: list[str]) -> str:
    """Hash of everything a protocol run reads: labels, folds, flags, the size-rule radius and the feature columns.
    Identical content gives an identical key, so unchanged feature sets are reused across dataset versions."""
    need = _BASE_COLS + [c for c in df.columns if c.startswith("grp_")] + list(cols)
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df[need], index=False).to_numpy().tobytes())
    h.update("|".join(need).encode())
    return h.hexdigest()[:12]


def _cached(outdir: Path, key: str, sha: str, quick: bool, fn):
    path = outdir / "_cache" / f"{sha[:12]}_{key}.joblib"
    if path.exists():
        return joblib.load(path)
    t0 = time.time()
    out = fn()
    path.parent.mkdir(exist_ok=True)
    joblib.dump(out, path)
    print(f"[benchmark]   {key}: {time.time() - t0:.0f}s")
    return out


# --------------------------------------------------------------------------------------------- stages
def run_protocols(df, fs, kinds_allowed, outdir, sha, quick):
    rows, oof = [], {}
    for set_name, kinds in SITE_GRID:
        for kind in [k for k in kinds if k in kinds_allowed]:
            cols = fs[set_name]
            tag = f"{set_name}_{kind}"
            sha = _content_key(df, cols) + ("q" if quick else "")
            print(f"[benchmark] {tag}")
            prim = _cached(outdir, f"{tag}_primary", sha, quick, lambda: run_primary(df, kind, set_name, cols, quick=quick))
            full = _cached(outdir, f"{tag}_full", sha, quick, lambda: run_full(df, kind, set_name, cols, quick=quick))
            gl = _cached(outdir, f"{tag}_p5", sha, quick, lambda: run_group_leaveout(df, kind, set_name, cols, quick=quick))
            for o in (prim, full, gl):
                rows += o.rows
                for proto, frame in o.oof.items():
                    oof[(proto, set_name, kind)] = frame
    for set_name, kinds in COMP_GRID:
        for kind in [k for k in kinds if k in kinds_allowed]:
            cols = fs[set_name]
            tag = f"{set_name}_{kind}"
            sha = _content_key(df, cols) + ("q" if quick else "")
            print(f"[benchmark] {tag}")
            p6 = _cached(outdir, f"{tag}_p6", sha, quick,
                         lambda: run_primary(df, kind, set_name, cols, protocol_p1="P6", with_p3=False, quick=quick))
            p4 = _cached(outdir, f"{tag}_full", sha, quick,
                         lambda: run_full(df, kind, set_name, cols, quick=quick, with_p2=False))
            for o in (p6, p4):
                rows += o.rows
                for proto, frame in o.oof.items():
                    oof[(proto, set_name, kind)] = frame
    return pd.DataFrame(rows), oof


def choose_deployed(summary: pd.DataFrame) -> dict:
    """Addendum 1 rule: among site_compact_sf and site_compact_magpie deploy site_compact_sf if its LightGBM P2 MAE is
    within 0.01 eV/atom of site_compact_magpie, else site_compact_magpie. Emery-geometry sets are never deployable."""
    tol = models_config().deployed_feature_rule.compact_tolerance_mae

    def get(s_):
        return float(summary[(summary.protocol == "P2") & (summary.feature_set == s_) & (summary.model == "lightgbm")].mae.iloc[0])

    sf, mag = get("site_compact_sf"), get("site_compact_magpie")
    choice = "site_compact_sf" if sf <= mag + tol else "site_compact_magpie"
    assert choice in DEPLOYABLE_SETS
    diag = {s_: get(s_) for s_ in ("site_compact", "site_full", "site_full_sf", DIAGNOSTIC_SET)
            if ((summary.protocol == "P2") & (summary.feature_set == s_) & (summary.model == "lightgbm")).any()}
    reason = (f"LightGBM P2 MAE: site_compact_sf {sf:.4f} vs site_compact_magpie {mag:.4f} "
              f"(difference {sf - mag:+.4f}; rule: deploy site_compact_sf if within {tol} eV/atom of site_compact_magpie, "
              f"otherwise site_compact_magpie) -> {choice}. Emery-geometry sets are never deployed.")
    return {"feature_set": choice, "reason": reason, "p2_mae_site_compact_sf": sf, "p2_mae_site_compact_magpie": mag,
            "tolerance": tol, "diagnostic_p2_mae": diag, "emery_geometry_deployed": False}


def ensemble_oof(df, cols, quick, mode: str = "seeds") -> pd.DataFrame:
    """Out-of-fold K-member LightGBM ensemble (P2-style training: all non-outlier rows of the training folds),
    plus the kNN applicability distance for every test row."""
    clean = df[~df["is_outlier"]]
    parts = []
    for k in range(data_config().n_folds):
        tr, te = clean[clean["fold"] != k], clean[clean["fold"] == k]
        ens = LGBEnsemble.fit(tr[cols], tr["dhf"], quick=quick, groups=tr["composition_key"] if mode == "bootstrap" else None)
        mean, std = ens.predict(te[cols])
        knn = ApplicabilityDomain(cols).fit(tr).knn_distance(te)
        parts.append(te[["entry_id", "composition_key", "fold", "dhf", "assignment", "in_primary", "ox_source"]]
                     .assign(mean=mean, std=std, knn=knn))
    return pd.concat(parts, ignore_index=True)


def uncertainty_analysis(df, oof_ens, cols, set_name, rf_tree=None) -> dict:
    """Spearman(std, |err|), tertile levels, p95, P2 with the ensemble mean."""
    err = (oof_ens["mean"] - oof_ens["dhf"]).abs()
    rho_row = float(spearmanr(oof_ens["std"], err).correlation)
    clean = df[~df["is_outlier"]].set_index("entry_id")
    # P2 using the ensemble mean; the reported std is that of the chosen (lowest-mean) order
    p2_rows, chosen_std = [], []
    for k in range(data_config().n_folds):
        part = oof_ens[oof_ens["fold"] == k]
        te = clean.loc[part["entry_id"]].reset_index()
        res = min_of_two(te, part["mean"].to_numpy())
        std_map = part.set_index("entry_id")["std"]
        res["std"] = std_map.loc[res["chosen_entry"]].to_numpy()
        res["fold"] = k
        p2_rows.append(res)
    p2 = pd.concat(p2_rows, ignore_index=True)
    p2["abs_err"] = (p2["y"] - p2["pred"]).abs()
    rho_p2 = float(spearmanr(p2["std"], p2["abs_err"]).correlation)
    per_fold = [metrics(r["y"], r["pred"]) for r in p2_rows]
    pop = oof_ens["std"].to_numpy()
    out = {
        "feature_set": set_name, "k_members": models_config().ensemble.k,
        "std_definition": "population std (ddof=0) of the K member predictions; relative uncertainty only, not a confidence interval",
        "population": "out-of-fold ensemble std over all non-outlier rows (both A/B orders)",
        "tertiles": [float(np.percentile(pop, 100 / 3)), float(np.percentile(pop, 200 / 3))],
        "p95": percentile(pop, models_config().applicability.std_percentile),
        "chosen_order_population": {
            "tertiles": [float(np.percentile(p2["std"], 100 / 3)), float(np.percentile(p2["std"], 200 / 3))],
            "p95": percentile(p2["std"], 95),
        },
        "spearman_std_vs_abs_error": {"ensemble_per_row": rho_row, "ensemble_p2_chosen_order": rho_p2,
                                      "rf_tree_std_per_row": rf_tree},
        "p2_ensemble_mean": {k: float(np.mean([m[k] for m in per_fold])) for k in ("mae", "rmse", "r2")}
                            | {"mae_std": float(np.std([m["mae"] for m in per_fold], ddof=1))},
        "mae_by_std_level_p2": {},
    }
    t1, t2 = out["tertiles"]
    level = np.where(p2["std"] <= t1, "low", np.where(p2["std"] <= t2, "medium", "high"))
    out["mae_by_std_level_p2"] = {lv: {"n": int((level == lv).sum()), "mae": float(p2.loc[level == lv, "abs_err"].mean())}
                                  for lv in ("low", "medium", "high")}
    return out, p2


def ad_analysis(df, oof_ens, ens_info, cols, quick, mode: str = "seeds") -> tuple[dict, pd.DataFrame]:
    """AD kNN threshold from out-of-fold distances, and how often the flags fire on group leave-out rows."""
    thr = percentile(oof_ens["knn"].to_numpy(), models_config().applicability.knn_percentile)
    std_hi = ens_info["p95"]
    clean = df[~df["is_outlier"]]
    rows = []
    for g in data_config().element_groups:
        inc = clean[f"grp_{g}"]
        tr, te = clean[~inc], clean[inc]
        ad = ApplicabilityDomain(cols).fit(tr)
        knn = ad.knn_distance(te)
        ens = LGBEnsemble.fit(tr[cols], tr["dhf"], quick=quick, groups=tr["composition_key"] if mode == "bootstrap" else None)
        mean, std = ens.predict(te[cols])
        err = np.abs(mean - te["dhf"].to_numpy())
        flag_knn, flag_std = knn > thr, std > std_hi
        any_flag = flag_knn | flag_std
        rows.append({
            "group": g, "n_rows": len(te), "mae": float(err.mean()),
            "share_knn_far": float(flag_knn.mean()), "share_uncertainty_very_high": float(flag_std.mean()),
            "share_any_flag": float(any_flag.mean()),
            "mae_flagged": float(err[any_flag].mean()) if any_flag.any() else float("nan"),
            "mae_unflagged": float(err[~any_flag].mean()) if (~any_flag).any() else float("nan"),
        })
    table = pd.DataFrame(rows)
    in_domain = {
        "share_knn_far": float((oof_ens["knn"] > thr).mean()),
        "share_uncertainty_very_high": float((oof_ens["std"] > std_hi).mean()),
    }
    known = sorted(set(df["A"]) | set(df["B"]))
    info = {
        "feature_set": ens_info["feature_set"], "knn_k": models_config().applicability.knn_k,
        "knn_percentile": models_config().applicability.knn_percentile, "knn_threshold": thr,
        "knn_definition": "mean distance to the k nearest training rows after median imputation and standardisation (fitted on training rows)",
        "in_domain_flag_rates": in_domain, "known_elements": known, "n_known_elements": len(known),
        "flags": ["element_not_in_training", "knn_far", "uncertainty_very_high", "no_charge_balanced_assignment"],
    }
    return info, table



def composition_random_split_check(df, cols) -> dict:
    """The plan's Section 1 composition-only figure (MAE 0.47, R2 0.57) came from a random 80/20 split with
    LightGBM(800, lr 0.05, 31 leaves). Replicate it, and report how often a test row's feature-identical swapped
    partner is in the training set. This is NOT the grouped protocol P4."""
    from lightgbm import LGBMRegressor
    from sklearn.model_selection import train_test_split

    y = df["dhf"].to_numpy()
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)
    model = LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.5, verbose=-1, n_jobs=models_config().lightgbm_n_jobs, random_state=0)
    p = model.fit(df.iloc[tr][cols], y[tr]).predict(df.iloc[te][cols])
    keys_tr = set(df["composition_key"].to_numpy()[tr])
    m = metrics(y[te], p)
    m["share_partner_in_train"] = float(np.mean([k in keys_tr for k in df["composition_key"].to_numpy()[te]]))
    return m


# --------------------------------------------------------------------------------------------- reporting
def _na(x, nd=3):
    return f"{x:.{nd}f}" if pd.notna(x) else "n/a (no such rows)"


def _pm(m, s, nd=3):
    return f"{m:.{nd}f} ± {s:.{nd}f}" if pd.notna(s) else f"{m:.{nd}f}"


def _md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


PROTO_DESC = {
    "P1": "primary subset, A/B order as given (order chosen by the label)",
    "P2": "**primary subset, min over both orders (headline, leak-free)**",
    "P3": "primary subset, P1 model, order by size rule (larger rA on A)",
    "P4": "full set, scored per row",
    "P6": "composition-only Magpie, primary subset (P1 setup)",
}


def write_markdown(path, sha, quick, summary, rows, p5, targets, deployed, unc, ad, ad_tbl, tuning, plan_check, p4_assign,
                   phase2b_lines=None):
    cfg = models_config()
    L = []
    L.append(f"# ML benchmark: ΔHf of ABO3 perovskites{' (QUICK smoke run, not for reporting)' if quick else ''}\n")
    L.append(f"Dataset v{data_config().version}, parquet sha256 `{sha}`. 5-fold CV, folds grouped by composition and stored "
             f"in the dataset. Mean ± std over the 5 folds, eV/atom. Per-fold numbers: `benchmark.csv`.\n")
    L.extend(phase2b_lines or [])
    L.append("## Target check (proposal §12.2(2))\n")
    L.append(f"Target: MAE ≤ {cfg.targets.mae_max} eV/atom and R² ≥ {cfg.targets.r2_min} on 5-fold, composition-grouped CV of the "
             "primary subset. P2 is the leak-free headline; P1 is the literal reading of the proposal "
             "(the A/B order is chosen by the label).\n")
    L.append(_md_table(["protocol", "feature set", "model", "MAE", "R²", "target"], targets) + "\n")
    L.append("## Benchmark: protocol × feature set × model\n")
    for proto in ("P2", "P1", "P3", "P4", "P6"):
        sub = summary[summary.protocol == proto]
        if sub.empty:
            continue
        L.append(f"### {proto}: {PROTO_DESC[proto]}\n")
        L.append(_md_table(["feature set", "model", "n", "MAE", "RMSE", "R²"],
                           [(r.feature_set, MODEL_LABELS.get(r.model, r.model), int(r.n),
                             _pm(r.mae, r.mae_std), _pm(r.rmse, r.rmse_std), _pm(r.r2, r.r2_std)) for r in sub.itertuples()]) + "\n")
    L.append("n = test rows (P4) or test compositions (others), summed over the 5 folds.\n")
    L.append("### P4 by A/B assignment (MAE, mean over folds)\n")
    L.append(_md_table(["feature set", "model", "lower", "higher", "single"],
                       [(r.feature_set, MODEL_LABELS.get(r.model, r.model), f"{r.mae_lower:.3f}", f"{r.mae_higher:.3f}",
                         f"{r.mae_single:.3f}") for r in p4_assign.itertuples()]) + "\n")
    p2 = rows[rows.protocol == "P2"].dropna(subset=["order_acc"]).groupby(["feature_set", "model"]).order_acc.mean()
    L.append("### P2 order choice\n")
    L.append("Share of compositions with two labelled orders where the lowest-predicted order is the DFT lower-energy one:\n")
    L.append(_md_table(["feature set", "model", "order accuracy"], [(fs_, MODEL_LABELS.get(m, m), f"{v:.3f}") for (fs_, m), v in p2.items()]) + "\n")
    L.append("## P5: element-group leave-out (no threshold; reported separately)\n")
    L.append("Train on rows with no element of the group, test on rows containing at least one. "
             "`row` = per row, both orders; `min` = lower of both predicted orders vs the primary label.\n")
    for (fs_, m), g in p5.groupby(["feature_set", "model"], sort=False):
        L.append(f"**{fs_} / {MODEL_LABELS.get(m, m)}**\n")
        pivot = g.pivot(index="fold", columns="protocol", values=["n", "mae", "r2"]).reindex(list(data_config().element_groups))
        L.append(_md_table(["group", "n rows", "MAE row", "R² row", "MAE min", "R² min"],
                           [(gname, int(pivot.loc[gname, ("n", "P5-row")]), f"{pivot.loc[gname, ('mae', 'P5-row')]:.3f}",
                             f"{pivot.loc[gname, ('r2', 'P5-row')]:.2f}", f"{pivot.loc[gname, ('mae', 'P5-min')]:.3f}",
                             f"{pivot.loc[gname, ('r2', 'P5-min')]:.2f}") for gname in pivot.index]) + "\n")
    L.append("## Reproduction check against the plan's Section 1 (LightGBM, site-resolved)\n")
    L.append(f"Acceptance: |difference in MAE| ≤ {TOLERANCE} eV/atom. The folds differ from the baseline's (composition keys use "
             "`|` as separator, so the seeded permutation orders them differently) and `site_full` has 22 Magpie properties "
             "per site instead of 18 plus tau, oxidation states and dchi.\n")
    L.append(_md_table(["quantity", "plan MAE", "measured MAE", "diff", "plan R²", "measured R²", "within ±0.02"], plan_check) + "\n")
    if unc:
        L.append("## Uncertainty (ensemble std)\n")
        L.append(f"K = {unc['k_members']} LightGBM members (seeds 0-9), feature set `{unc['feature_set']}`. Uncertainty is the "
                 "ensemble standard deviation, reported only as a relative level (low / medium / high from tertiles of out-of-fold "
                 "std). It is not a calibrated confidence interval.\n")
        sp = unc["spearman_std_vs_abs_error"]
        L.append(_md_table(["quantity", "value"], [
            ("Spearman ρ, ensemble std vs |error|, per row", f"{sp['ensemble_per_row']:.2f}"),
            ("Spearman ρ, ensemble std vs |error|, P2 chosen order", f"{sp['ensemble_p2_chosen_order']:.2f}"),
            ("Spearman ρ, RF tree std vs |error|, per row (same feature set)", f"{sp['rf_tree_std_per_row']:.2f}" if sp["rf_tree_std_per_row"] is not None else "n/a"),
            ("std tertiles (low / medium / high boundaries)", f"{unc['tertiles'][0]:.4f}, {unc['tertiles'][1]:.4f}"),
            ("95th percentile of out-of-fold std (`uncertainty_very_high`)", f"{unc['p95']:.4f}"),
            ("P2 with the ensemble mean: MAE / R²", f"{unc['p2_ensemble_mean']['mae']:.3f} ± {unc['p2_ensemble_mean']['mae_std']:.3f} / {unc['p2_ensemble_mean']['r2']:.3f}"),
        ]) + "\n")
        L.append("P2 MAE by the std level of the chosen order:\n")
        L.append(_md_table(["level", "n compositions", "MAE"], [(lv, v["n"], f"{v['mae']:.3f}") for lv, v in unc["mae_by_std_level_p2"].items()]) + "\n")
    if ad:
        L.append("## Applicability domain\n")
        L.append(f"kNN (k={ad['knn_k']}) mean distance in standardised `{ad['feature_set']}` space; threshold = {ad['knn_percentile']:.0f}th percentile "
                 f"of out-of-fold distances = **{ad['knn_threshold']:.3f}**. In-domain flag rates (out-of-fold): "
                 f"`knn_far` {ad['in_domain_flag_rates']['share_knn_far']:.1%}, `uncertainty_very_high` {ad['in_domain_flag_rates']['share_uncertainty_very_high']:.1%}.\n")
        L.append("Do the flags fire on held-out element groups? (train without the group, test on rows containing it)\n")
        L.append(_md_table(["group", "n rows", "MAE", "knn_far", "uncertainty_very_high", "either flag", "MAE flagged", "MAE unflagged"],
                           [(r.group, r.n_rows, f"{r.mae:.3f}", f"{r.share_knn_far:.0%}", f"{r.share_uncertainty_very_high:.0%}",
                             f"{r.share_any_flag:.0%}", _na(r.mae_flagged), _na(r.mae_unflagged)) for r in ad_tbl.itertuples()]) + "\n")
    if deployed:
        L.append("## Deployed feature set\n")
        L.append(f"**{deployed['feature_set']}**. {deployed['reason']}.\n")
        L.append("`site_compact` is a draft pending chemist approval; `site_full` needs no approval.\n")
    if tuning:
        L.append("## Nested Optuna tuning (LightGBM, P2-style inner objective)\n")
        L.append(f"TPE, {tuning[0]['n_trials']} trials per outer fold, inner 3-fold GroupKFold by composition_key on the outer training rows. "
                 "The deployed ensemble keeps the default parameters; the tuned numbers are reported for comparison.\n")
        L.append(_md_table(["outer fold", "best inner MAE", "outer test MAE", "best parameters"],
                           [(t["outer_fold"], f"{t['best_inner_mae']:.4f}", f"{t['outer_test_mae']:.4f}",
                             ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in t["best_params"].items())) for t in tuning]) + "\n")
    L.append("## Figures\n")
    L.append("`parity_p2.png`, `error_vs_std.png`, `p5_group_leaveout.png` (PNG files are git-ignored; regenerate with `perovx ml benchmark`).\n")
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------------------------- driver

def paired_comparisons(df, oof) -> list[dict]:
    """Paired MAE differences (LightGBM) with a composition bootstrap and a Wilcoxon test."""
    key_map = dict(zip(df["entry_id"], df["composition_key"]))

    def ue(proto, set_):
        return paired.unit_errors(oof[(proto, set_, "lightgbm")], key_map)

    specs = [
        ("P2 vs P6, primary subset: site_compact_sf vs composition-only (contribution (i))", ("P2", "site_compact_sf"), ("P6", "composition")),
        ("P2 vs P6, primary subset: site_compact_magpie vs composition-only", ("P2", "site_compact_magpie"), ("P6", "composition")),
        ("P4, full set per row: site_compact_sf vs composition-only", ("P4", "site_compact_sf"), ("P4", "composition")),
        ("P2: site_compact_sf vs site_compact (Emery geometry; does dropping it cost anything?)", ("P2", "site_compact_sf"), ("P2", "site_compact")),
        ("P2: site_compact_sf vs site_compact_magpie (does rule-based geometry add anything?)", ("P2", "site_compact_sf"), ("P2", "site_compact_magpie")),
    ]
    out = []
    for name, (pa, sa), (pb, sb) in specs:
        if (pa, sa, "lightgbm") in oof and (pb, sb, "lightgbm") in oof:
            out.append({"comparison": name, "a": f"{pa} {sa}", "b": f"{pb} {sb}", **paired.paired_bootstrap(ue(pa, sa), ue(pb, sb))})
    return out


def phase2b_markdown(summary, deployed, pairs, cmp_results, chosen, why) -> list[str]:
    def row(proto, set_):
        r = summary[(summary.protocol == proto) & (summary.feature_set == set_) & (summary.model == "lightgbm")]
        return r.iloc[0] if len(r) else None

    L = ["## Phase 2b: structure-free geometry (dataset v1.1)\n",
         "Every input of `site_compact_sf` and `site_compact_magpie` is computed from the two element symbols and their site "
         "(`features_from_symbols`). `site_compact` carries Emery's radii and valences, which most likely derive from relaxed "
         "structures, so it is a diagnostic and is never deployed. LightGBM, composition-grouped 5-fold CV.\n"]
    rows = []
    for set_, label, proto in (("site_compact_sf", "site_compact_sf (rule-based geometry)", "P2"),
                               ("site_compact_magpie", "site_compact_magpie (Magpie only)", "P2"),
                               ("site_compact", "site_compact (Emery geometry, diagnostic)", "P2"),
                               ("composition", "composition-only Magpie (baseline)", "P6")):
        r2, r4 = row(proto, set_), row("P4", set_)
        if r2 is None:
            continue
        rows.append((label, proto, _pm(r2.mae, r2.mae_std), f"{r2.r2:.3f}", _pm(r4.mae, r4.mae_std) if r4 is not None else "-",
                     f"{r4.r2:.3f}" if r4 is not None else "-"))
    L.append(_md_table(["feature set", "protocol", "MAE (primary subset)", "R²", "P4 MAE (full set)", "P4 R²"], rows) + "\n")
    L.append("Paired differences in MAE (A - B; negative = A better), per-composition absolute errors, bootstrap over compositions "
             "(2,000 resamples, seed 0) for the 95% CI, Wilcoxon signed-rank p-value:\n")
    L.append(_md_table(["comparison", "MAE A", "MAE B", "A - B [95% CI]", "relative", "A better on", "p (Wilcoxon)", "n comp."],
                       [(r["comparison"], f"{r['mae_a']:.4f}", f"{r['mae_b']:.4f}", f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
                         f"{r['rel_diff']:+.1%}", f"{r['share_a_better']:.0%}", f"{r['p_wilcoxon']:.2g}", r["n_compositions"]) for r in pairs]) + "\n")
    L.append("### Deployment decision\n")
    L.append(f"**Deployed feature set: `{deployed['feature_set']}`.** {deployed['reason']}\n")
    L.append("`rA_sf` etc. are the Shannon radii of the rule-assigned oxidation states; where no charge-balanced assignment exists "
             "(33% of grid pairs, see `data/DATA_CARD.md` §11b) they are NaN and the trees handle it.\n")
    L.append("### Uncertainty method\n")
    L.append("Candidates compared on the P2 chosen order (the order the system reports). Tertile levels use each method's own "
             "out-of-fold std over all rows. Uncertainty is a relative measure, not a confidence interval, whichever method wins.\n")
    crow = []
    for k, v in cmp_results.items():
        m = v["mae_by_level"]
        crow.append((unc_mod.CANDIDATES[k] + (" **(chosen)**" if k == chosen else ""), f"{v['spearman_p2_chosen']:.3f}",
                     f"{v['spearman_per_row']:.3f}", f"{v['p2_mae']:.4f}",
                     f"{m['low']['mae']:.3f} / {m['medium']['mae']:.3f} / {m['high']['mae']:.3f}",
                     f"{v['tertiles'][0]:.4f}, {v['tertiles'][1]:.4f}", f"{v['p95']:.4f}"))
    L.append(_md_table(["method", "Spearman ρ (P2 chosen order)", "Spearman ρ (per row)", "P2 MAE of the mean",
                        "MAE low / medium / high", "tertiles", "p95"], crow) + "\n")
    L.append(f"Decision: {why}.\n")
    return L

def run_benchmark(quick: bool = False, tune: bool = False, models: tuple[str, ...] | None = None) -> None:
    t_start = time.time()
    df, fs, sha = load_dataset(), load_feature_sets(), dataset_sha256()
    outdir = reports_dir(quick)
    kinds_allowed = ("lightgbm",) if quick else tuple(models or MODEL_KINDS)
    if "lightgbm" not in kinds_allowed:
        raise SystemExit("LightGBM is the headline model and decides the deployment: it must be in --models")
    print(f"[benchmark] dataset sha256 {sha[:16]}…  rows={len(df)}  quick={quick}  models={kinds_allowed}  out={outdir}")

    rows, oof = run_protocols(df, fs, kinds_allowed, outdir, sha, quick)
    rows.to_csv(outdir / "benchmark.csv", index=False)

    tuning_logs = None
    if tune:
        from perovx.models.tune import nested_tune

        trows, tuning_logs = _cached(outdir, "tuning_site_full", _content_key(df, fs["site_full"]) + ("q" if quick else ""), quick,
                                     lambda: nested_tune(df, "site_full", fs["site_full"], n_trials=5 if quick else None))
        rows = pd.concat([rows, pd.DataFrame(trows)], ignore_index=True)
        rows.to_csv(outdir / "benchmark.csv", index=False)
        write_json(outdir / "tuning.json", tuning_logs)

    non_p5 = rows[~rows.protocol.str.startswith("P5")]
    summary = summarise(non_p5)
    summary.to_csv(outdir / "benchmark_summary.csv", index=False)
    p5 = rows[rows.protocol.str.startswith("P5")]
    p4_assign = (rows[rows.protocol == "P4"].dropna(subset=["mae_lower"])
                 .groupby(["feature_set", "model"], sort=False)[["mae_lower", "mae_higher", "mae_single"]].mean().reset_index())

    # --- target check: P1 and P2 on every site-resolved set
    targets = []
    for proto in ("P2", "P1"):
        for r in summary[(summary.protocol == proto) & (summary.feature_set != "composition")].itertuples():
            if r.model == "lightgbm_tuned":
                continue
            ok = r.mae <= models_config().targets.mae_max and r.r2 >= models_config().targets.r2_min
            targets.append((proto, r.feature_set, MODEL_LABELS.get(r.model, r.model), f"{r.mae:.3f}", f"{r.r2:.3f}", "PASS" if ok else "FAIL"))

    # --- plan reproduction check (LightGBM site_full = the v1.0 Emery-geometry diagnostic set)
    def lg(proto, fs_="site_full"):
        s = summary[(summary.protocol == proto) & (summary.feature_set == fs_) & (summary.model == "lightgbm")]
        return s.iloc[0]
    plan_check = []
    for proto in ("P1", "P2", "P3", "P4"):
        r, (pm, pr2) = lg(proto), PLAN_REFERENCE[proto]
        plan_check.append((f"{proto} {PROTO_DESC[proto].replace('**', '')}", pm, f"{r.mae:.3f}", f"{r.mae - pm:+.3f}", pr2,
                           f"{r.r2:.3f}", "yes" if abs(r.mae - pm) <= TOLERANCE else "NO"))
    cs = summary[(summary.protocol == "P4") & (summary.feature_set == "composition") & (summary.model == "lightgbm")]
    if len(cs):
        pm, pr2 = PLAN_REFERENCE["P4-composition"]
        rs = composition_random_split_check(df, fs["composition"])
        plan_check.append(("composition-only Magpie, full set, **random 80/20 split** (the plan's protocol; "
                           f"{rs['share_partner_in_train']:.0%} of test rows have their swapped partner in training)",
                           pm, f"{rs['mae']:.3f}", f"{rs['mae'] - pm:+.3f}", pr2, f"{rs['r2']:.3f}",
                           "yes" if abs(rs["mae"] - pm) <= TOLERANCE else "NO"))
        plan_check.append(("composition-only Magpie, full set, composition-grouped CV (P4)", "-", f"{cs.iloc[0].mae:.3f}", "-", "-",
                           f"{cs.iloc[0].r2:.3f}", "n/a: different protocol (the plan's figure used a random split, "
                           "which lets the label-different swapped partner leak into training)"))
    for g, ref in PLAN_P5_ROW_MAE.items():
        s = p5[(p5.protocol == "P5-row") & (p5.feature_set == "site_full") & (p5.model == "lightgbm") & (p5.fold == g)]
        if len(s):
            plan_check.append((f"P5 per row, leave out {g}", ref, f"{s.iloc[0].mae:.3f}", f"{s.iloc[0].mae - ref:+.3f}", "", f"{s.iloc[0].r2:.2f}",
                               "yes" if abs(s.iloc[0].mae - ref) <= TOLERANCE else "outside ±0.02 (informational: P5 has no acceptance band)"))

    # --- deployment rule (never an Emery-geometry set), paired statistics
    deployed = choose_deployed(summary)
    set_ = deployed["feature_set"]
    cols = fs[set_]
    print(f"[benchmark] deployed feature set: {set_}  ({deployed['reason']})")
    pairs = paired_comparisons(df, oof)
    write_json(outdir / "paired_stats.json", pairs)

    # --- uncertainty: seed ensemble vs composition bootstrap vs RF tree std (chosen on the P2 chosen order)
    ck = _content_key(df, cols) + ("q" if quick else "")
    print("[benchmark] K=10 seed ensemble out-of-fold …")
    oof_a = _cached(outdir, f"ensemble_oof_{set_}", ck, quick, lambda: ensemble_oof(df, cols, quick, "seeds"))
    print("[benchmark] K=10 composition-bootstrap ensemble out-of-fold …")
    oof_b = _cached(outdir, f"ensemble_oof_boot_{set_}", ck, quick, lambda: ensemble_oof(df, cols, quick, "bootstrap"))
    cands = {"a_seed_ensemble": oof_a, "b_composition_bootstrap": oof_b}
    rf_tree, rf_key = None, ("P4", set_, "rf")
    if rf_key in oof and "tree_std" in oof[rf_key]:
        d = oof[rf_key]
        rf_tree = float(spearmanr(d["tree_std"], (d["pred"] - d["y"]).abs()).correlation)
        c = oof_a.copy()
        c["std"] = d.set_index("entry_id").loc[c["entry_id"], "tree_std"].to_numpy()
        cands["c_rf_tree_std"] = c
    cmp_results = {k: unc_mod.evaluate_candidate(df, v) for k, v in cands.items()}
    chosen, why = unc_mod.choose(cmp_results)
    if chosen == "c_rf_tree_std":
        raise NotImplementedError("RF tree std won the uncertainty comparison; a hybrid bundle (LightGBM mean + RF std) is not implemented yet")
    mode = "bootstrap" if chosen == "b_composition_bootstrap" else "seeds"
    oof_ens = cands[chosen]
    print(f"[benchmark] uncertainty method: {chosen} ({why})")
    write_json(outdir / "uncertainty_comparison.json", {"chosen": chosen, "reason": why, "candidates": cmp_results})

    unc, _ = uncertainty_analysis(df, oof_ens, cols, set_, rf_tree)
    unc["method"], unc["ensemble_mode"], unc["method_reason"] = chosen, mode, why
    print("[benchmark] applicability domain (incl. group leave-out flags) …")
    ad_info, ad_tbl = _cached(outdir, f"ad_{set_}_{mode}", ck, quick, lambda: ad_analysis(df, oof_ens, unc, cols, quick, mode))
    oof_ens.to_parquet(outdir / "oof_ensemble.parquet", index=False)
    ad_tbl.to_csv(outdir / "ad_group_leaveout.csv", index=False)
    write_json(outdir / "uncertainty_levels.json", unc)
    write_json(outdir / "ad_thresholds.json", ad_info)
    p2_row = summary[(summary.protocol == "P2") & (summary.feature_set == set_) & (summary.model == "lightgbm")].iloc[0]
    write_json(outdir / "deployed_choice.json", {
        **deployed, "dataset_version": data_config().version, "dataset_sha256": sha,
        "uncertainty_method": chosen, "ensemble_mode": mode,
        "cv_metrics": {
            proto: {"mae": float(r.mae), "mae_std": float(r.mae_std), "rmse": float(r.rmse), "r2": float(r.r2)}
            for proto in ("P1", "P2", "P3", "P4")
            for r in summary[(summary.protocol == proto) & (summary.feature_set == set_) & (summary.model == "lightgbm")].itertuples()},
        "p2_ensemble_mean": unc["p2_ensemble_mean"], "p2_single_model_mae": float(p2_row.mae)})

    # --- figures (the deployed set for P2 parity; Emery diagnostics are not shown)
    fig_set = set_
    figures.parity_p2(oof[("P2", fig_set, "lightgbm")], f"P2 parity, LightGBM {fig_set} (out-of-fold)", outdir / "parity_p2.png")
    d = oof_ens
    figures.error_vs_std((d["mean"] - d["dhf"]).abs().to_numpy(), d["std"].to_numpy(),
                         f"|error| vs ensemble std, {set_} (out-of-fold, all rows)", outdir / "error_vs_std.png")
    g = p5[(p5.feature_set == fig_set) & (p5.model == "lightgbm")]
    bars = pd.DataFrame({
        "group": list(data_config().element_groups),
        "mae_row": [float(g[(g.protocol == "P5-row") & (g.fold == k)].mae.iloc[0]) for k in data_config().element_groups],
        "mae_min": [float(g[(g.protocol == "P5-min") & (g.fold == k)].mae.iloc[0]) for k in data_config().element_groups],
        "n_rows": [int(g[(g.protocol == "P5-row") & (g.fold == k)].n.iloc[0]) for k in data_config().element_groups]})
    figures.group_leaveout_bars(bars, float(lg("P2", fig_set).mae), f"Element-group leave-out, LightGBM {fig_set}", outdir / "p5_group_leaveout.png")

    write_markdown(outdir / "benchmark.md", sha, quick, summary, rows, p5, targets, deployed, unc, ad_info, ad_tbl, tuning_logs,
                   plan_check, p4_assign, phase2b_lines=phase2b_markdown(summary, deployed, pairs, cmp_results, chosen, why))
    print(f"[benchmark] done in {time.time() - t_start:.0f}s -> {outdir}/benchmark.md")
