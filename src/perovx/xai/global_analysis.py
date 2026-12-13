"""`perovx xai report`: global SHAP analysis for the deployed feature set, written to reports/xai/.

Global SHAP is OUT-OF-FOLD: every fold model explains only the compositions it held out, and the five blocks are
concatenated into one 5,276-row matrix. The all-data (deployed) model's SHAP is computed as a check; the two top-10
rankings should broadly agree and the report says so if they do not.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from perovx.config import data_config, project_root, xai_config
from perovx.data.build import dataset_sha256, load_dataset
from perovx.models.router import ModelRouter
from perovx.xai import figures
from perovx.xai.glossary import TRENDS_PATH, load_glossary
from perovx.xai.shap_tools import check_additivity, shap_matrix, top_share

N_FOLDS = 5


def reports_dir() -> Path:
    d = project_root() / "reports" / "xai"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------- SHAP
def oof_shap(router: ModelRouter, clean: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(SHAP frame indexed like ``clean``, base values, ensemble-mean predictions), each fold by its own model."""
    parts = []
    for k in range(N_FOLDS):
        rows = clean[clean["fold"] == k]
        bundle = router.bundle(f"fold{k}")
        contribs, base = shap_matrix(bundle.ensemble, rows[cols])
        pred, _ = bundle.ensemble.predict(rows[cols])
        check_additivity(contribs, base, pred)
        parts.append(pd.DataFrame(contribs, index=rows.index, columns=cols).assign(_base=base, _pred=pred))
    out = pd.concat(parts).loc[clean.index]
    return out[cols], out["_base"].to_numpy(), out["_pred"].to_numpy()


def deployed_shap(router: ModelRouter, clean: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    bundle = router.bundle("deployed")
    contribs, base = shap_matrix(bundle.ensemble, clean[cols])
    pred, _ = bundle.ensemble.predict(clean[cols])
    check_additivity(contribs, base, pred)
    return pd.DataFrame(contribs, index=clean.index, columns=cols)


# ---------------------------------------------------------------------------------------------- analyses
def importance_table(shap: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    mean_abs = shap.abs().mean()
    rows = []
    for f in shap.columns:
        v, s = X[f].to_numpy(float), shap[f].to_numpy()
        ok = ~np.isnan(v)
        rho = float(spearmanr(v[ok], s[ok]).correlation) if ok.sum() > 10 and np.ptp(v[ok]) > 0 and np.ptp(s[ok]) > 0 else float("nan")
        rows.append({"feature_id": f, "mean_abs_shap": float(mean_abs[f]), "share": float(mean_abs[f] / mean_abs.sum()),
                     "spearman_value_vs_shap": rho, "n_defined": int(ok.sum()), "share_defined": float(ok.mean())})
    t = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    t["rank"] = np.arange(1, len(t) + 1)
    return t


def trend_sign(rho: float, weak: float = 0.1) -> int:
    """+1 / -1 for a monotone-ish trend of SHAP with the feature value, 0 if weak or undefined."""
    return 0 if (np.isnan(rho) or abs(rho) < weak) else (1 if rho > 0 else -1)


def grouped_shap(shap: pd.DataFrame) -> pd.DataFrame:
    groups = xai_config().factor_groups
    mean_abs = shap.abs().mean()
    rows = []
    for g, feats in groups.items():
        present = [f for f in feats if f in shap.columns]
        if not present:
            continue
        rows.append({"group": g, "n_features": len(present), "sum_mean_abs_shap": float(mean_abs[present].sum()),
                     "mean_abs_net_group_shap": float(shap[present].sum(axis=1).abs().mean()), "features": ", ".join(present)})
    t = pd.DataFrame(rows)
    t["share"] = t["sum_mean_abs_shap"] / t["sum_mean_abs_shap"].sum()
    return t.sort_values("sum_mean_abs_shap", ascending=False).reset_index(drop=True)


def permutation_importance(router: ModelRouter, clean: pd.DataFrame, cols: list[str], repeats: int, workers: int = 8) -> pd.DataFrame:
    """Increase in per-row MAE of the fold model on its own held-out rows when one feature is shuffled.
    Tasks (fold, feature, repeat) run in threads, each with its own seeded RNG, so the result does not depend on scheduling."""
    deltas = {f: [] for f in cols}
    for k in range(N_FOLDS):
        rows = clean[clean["fold"] == k]
        ens = router.bundle(f"fold{k}").ensemble
        X = rows[cols]
        y = rows["dhf"].to_numpy()
        base = np.abs(ens.predict(X)[0] - y).mean()

        def one(task):
            j, rep = task
            rng = np.random.RandomState(1_000_003 * k + 1_009 * j + rep)
            Xp = X.copy()
            Xp[cols[j]] = rng.permutation(Xp[cols[j]].to_numpy())
            return cols[j], np.abs(ens.predict(Xp)[0] - y).mean() - base

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for f, d in ex.map(one, [(j, r) for j in range(len(cols)) for r in range(repeats)]):
                deltas[f].append(d)
    return (pd.DataFrame({"feature_id": cols, "delta_mae": [np.mean(deltas[f]) for f in cols],
                          "delta_mae_std": [np.std(deltas[f], ddof=1) for f in cols]})
            .sort_values("delta_mae", ascending=False).reset_index(drop=True))


def partial_dependence(ens, X: pd.DataFrame, feature: str, n_grid: int, n_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean ensemble prediction as one feature is set to grid values (5th-95th percentile of its defined values)."""
    vals = X[feature].dropna().to_numpy(float)
    grid = np.unique(np.quantile(vals, np.linspace(0.05, 0.95, n_grid)))
    sample = X.sample(n=min(n_rows, len(X)), random_state=0).copy()
    out = []
    for g in grid:
        s = sample.copy()
        s[feature] = g
        out.append(float(ens.predict(s)[0].mean()))
    return grid, np.array(out), vals


def dependence_figure(sh: pd.DataFrame, X: pd.DataFrame, labels: dict[str, str], set_name: str, path: Path) -> list[str]:
    """SHAP dependence panels. Heavy-tailed features (tau diverges as rA/rB -> 1) are clipped at the 99th percentile and the
    axis label says so; rows where the feature is undefined are drawn as a grey strip. Returns the clipped feature ids."""
    dep_feats = [f for f in ("t_sf", "tau_sf", "rA_sf", "rB_sf", "A_Electronegativity", "B_Electronegativity", "oxA_sf") if f in sh.columns][:6]
    panels, clipped = [], []
    for f in dep_feats:
        v = X[f].to_numpy(float)
        ok = ~np.isnan(v)
        note = ""
        if ok.sum() and v[ok].max() > 3 * np.percentile(v[ok], 99):
            hi = np.percentile(v[ok], 99)
            drop = int((ok & (v > hi)).sum())
            ok = ok & (v <= hi)
            note, _ = f" (x clipped at the 99th percentile; {drop} points beyond)", clipped.append(f)
        panels.append({"kind": "scatter", "x": v[ok], "y": sh[f].to_numpy()[ok], "undefined_y": sh[f].to_numpy()[np.isnan(v)],
                       "xlabel": labels[f] + (" (\u00c5)" if f.startswith("r") else "") + note, "ylabel": "SHAP (eV/atom)", "title": f})
    figures.small_multiples(panels, f"SHAP dependence, out-of-fold, {set_name}", path)
    return clipped


# ---------------------------------------------------------------------------------------------- driver
def run_xai_report(quick: bool = False) -> None:
    t0 = time.time()
    out = reports_dir()
    cfg = xai_config()
    df, sha = load_dataset(), dataset_sha256()
    choice = json.loads((project_root() / "reports" / "ml" / "deployed_choice.json").read_text(encoding="utf-8"))
    set_name = choice["feature_set"]
    router = ModelRouter(max_cached=3)
    cols = router.metadata("deployed")["features"]
    clean = df[~df["is_outlier"]]
    X = clean[cols]
    gl = load_glossary()
    missing = gl.missing(cols)
    if missing:
        raise SystemExit(f"glossary has no entry for deployed features: {missing}")
    labels = {f: gl.label(f) for f in cols}
    print(f"[xai] feature set {set_name} ({len(cols)} features), {len(clean)} rows")

    print("[xai] out-of-fold SHAP (each fold model explains its own held-out rows) …")
    sh, base, pred = oof_shap(router, clean, cols)
    sh.assign(entry_id=clean["entry_id"].to_numpy(), fold=clean["fold"].to_numpy(), base_value=base, prediction=pred) \
        .to_parquet(out / "shap_oof.parquet", index=False)
    imp = importance_table(sh, X)
    imp.to_csv(out / "importance_oof.csv", index=False)

    print("[xai] deployed-model SHAP (agreement check) …")
    sh_dep = deployed_shap(router, clean, cols)
    imp_dep = importance_table(sh_dep, X)
    rank_rho = float(spearmanr(imp.set_index("feature_id").mean_abs_shap, imp_dep.set_index("feature_id").mean_abs_shap.reindex(imp.feature_id)).correlation)
    top10_oof, top10_dep = set(imp.feature_id[:10]), set(imp_dep.feature_id[:10])
    overlap = len(top10_oof & top10_dep)
    broadly = rank_rho >= 0.9 and overlap >= 7
    agreement = {"spearman_mean_abs_shap": rank_rho, "top10_overlap": overlap, "broadly_agree": bool(broadly),
                 "top10_oof": list(imp.feature_id[:10]), "top10_deployed": list(imp_dep.feature_id[:10])}

    # per-compound concentration (the proposal's faithfulness needs 2 of the top 3 features)
    conc = {f"top{k}": {"median": float(np.median(top_share(sh.to_numpy(), k))), "mean": float(top_share(sh.to_numpy(), k).mean())}
            for k in (1, 3, 5)}
    groups = grouped_shap(sh)
    groups.to_csv(out / "grouped_shap.csv", index=False)

    print("[xai] permutation importance on the CV test folds …")
    perm = permutation_importance(router, clean, cols, cfg.permutation_repeats)
    perm.to_csv(out / "permutation_importance.csv", index=False)

    # ---- global trend table -> glossary / Critic
    trends = {r.feature_id: {"spearman_value_vs_shap": None if np.isnan(r.spearman_value_vs_shap) else round(r.spearman_value_vs_shap, 4),
                              "sign": trend_sign(r.spearman_value_vs_shap), "share_defined": round(r.share_defined, 4),
                              "mean_abs_shap": round(r.mean_abs_shap, 5), "rank": int(r.rank),
                              "meaning": "sign of Spearman(feature value, SHAP): +1 = larger values push the predicted dHf up; -1 = down; 0 = weak"}
              for r in imp.itertuples()}
    TRENDS_PATH.write_text(json.dumps(trends, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    load_glossary.cache_clear()

    # ---- figures
    print("[xai] figures …")
    n_show = min(15, len(cols))
    top = list(imp.feature_id[:n_show])
    figures.bar_h([labels[f] for f in top], imp.mean_abs_shap[:n_show].to_numpy(),
                  f"Mean |SHAP|, out-of-fold, {set_name}", "mean |SHAP| (eV/atom): contribution to the model's prediction",
                  out / "shap_bar_oof.png")
    figures.beeswarm(sh, X, top[:12], labels, f"SHAP values, out-of-fold, {set_name}", out / "shap_beeswarm_oof.png")
    figures.bar_h([labels[f] for f in perm.feature_id[:n_show]], perm.delta_mae[:n_show].to_numpy(),
                  "Permutation importance on the held-out folds", "increase in MAE when the feature is shuffled (eV/atom)",
                  out / "permutation_importance.png", errors=perm.delta_mae_std[:n_show].to_numpy())
    g_labels = {"a_site_electronic": "A-site electronic", "b_site_electronic": "B-site electronic", "size_geometry": "size / geometry",
                "electronegativity": "electronegativity"}
    figures.bar_h([g_labels.get(g, g) for g in groups.group], groups.share.to_numpy(),
                  "Grouped SHAP: share of total mean |SHAP|, out-of-fold", "share of summed mean |SHAP|", out / "grouped_shap.png",
                  fmt="{:.1%}", figsize=(7.2, 2.8))

    dependence_figure(sh, X, labels, set_name, out / "shap_dependence.png")

    dep_ens = router.bundle("deployed").ensemble
    pd_panels = []
    for f in list(imp.feature_id[: cfg.top_features_plotted]):
        grid, curve, vals = partial_dependence(dep_ens, X, f, cfg.pdp_grid_points, cfg.pdp_sample_rows)
        pd_panels.append({"kind": "line", "x": grid, "y": curve, "rug": np.quantile(vals, np.linspace(0, 1, 60)), "zero_line": False,
                          "xlabel": labels[f], "ylabel": "mean predicted ΔHf (eV/atom)", "title": f})
    figures.small_multiples(pd_panels, "Partial dependence, deployed model, top 6 features by mean |SHAP|", out / "partial_dependence.png")

    write_summary(out / "xai_summary.md", sha, set_name, imp, imp_dep, perm, groups, conc, agreement, labels, trends)
    (out / "agreement_oof_vs_deployed.json").write_text(json.dumps(agreement, indent=2) + "\n", encoding="utf-8")
    print(f"[xai] done in {time.time() - t0:.0f}s -> {out}")


def _md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _chem_table() -> str:
    from perovx.xai.chem_rules import global_vs_chem_table
    from perovx.xai.glossary import load_glossary

    load_glossary.cache_clear()  # pick up the freshly written global_trends.json
    rows = global_vs_chem_table(load_glossary())
    filled = sum(r["chem_expected_trend"] is not None for r in rows)
    head = f"{filled} of {len(rows)} features have a chemist-written expected trend.\n\n"
    return head + _md(["feature", "label", "model global trend", "chemists' expected trend", "status"],
                      [(f"`{r['feature_id']}`", r["label"], r["global_trend"], r["chem_expected_trend"] or "-", r["status"]) for r in rows])


def write_summary(path, sha, set_name, imp, imp_dep, perm, groups, conc, agreement, labels, trends):
    trend_txt = {1: "larger value, higher predicted ΔHf", -1: "larger value, lower predicted ΔHf", 0: "no clear monotone trend"}
    L = [f"# XAI summary ({set_name})\n",
         f"Dataset v{data_config().version} (`{sha[:12]}…`). **Out-of-fold SHAP**: each fold model explains only the compositions it did "
         "not train on, over the 5,276 labelled rows. SHAP describes which features contribute most to the model's prediction; it is "
         "not evidence about what causes the formation energy, and ΔHf is not a measure of stability.\n",
         "## Main factors (mean |SHAP|, out-of-fold)\n",
         _md(["rank", "feature", "label", "mean |SHAP| (eV/atom)", "share", "trend (Spearman value vs SHAP)", "permutation ΔMAE"],
             [(r.rank, f"`{r.feature_id}`", labels[r.feature_id], f"{r.mean_abs_shap:.4f}", f"{r.share:.1%}",
               f"{trend_txt[trends[r.feature_id]['sign']]} (ρ = {r.spearman_value_vs_shap:+.2f})" if not np.isnan(r.spearman_value_vs_shap) else "n/a",
               f"{perm.set_index('feature_id').delta_mae[r.feature_id]:.4f}") for r in imp.head(12).itertuples()]) + "\n",
         "Features with an undefined value for part of the data (`tau_sf`, `oxA_sf`, the radii when no charge-balanced assignment exists) "
         "are NaN there; their trend is computed on the defined rows (`share_defined` in `importance_oof.csv`).\n",
         "## Grouped SHAP (factor analysis)\n",
         _md(["factor group", "n features", "sum of mean |SHAP|", "share", "mean |net group SHAP|"],
             [(r.group, r.n_features, f"{r.sum_mean_abs_shap:.4f}", f"{r.share:.1%}", f"{r.mean_abs_net_group_shap:.4f}") for r in groups.itertuples()]) + "\n",
         "Group membership is defined in `configs/xai.yaml` (draft; the assignment of Row, Column, MeltingT and the oxidation state needs "
         "chemist confirmation).\n",
         "## How concentrated is the explanation?\n",
         _md(["features", "median share of per-compound |SHAP|", "mean share"],
             [(k.replace("top", "top "), f"{v['median']:.1%}", f"{v['mean']:.1%}") for k, v in conc.items()]) + "\n",
         "The proposal's faithfulness criterion asks an explanation to name 2 of the top 3 features with the right direction; the top 3 "
         f"carry only {conc['top3']['median']:.0%} of the per-compound |SHAP| (median), so an explanation can be faithful while leaving "
         "most of the attribution unmentioned.\n",
         "## Out-of-fold vs deployed-model SHAP\n",
         f"Spearman correlation of the two mean |SHAP| vectors: {agreement['spearman_mean_abs_shap']:.3f}; top-10 overlap: {agreement['top10_overlap']} of 10. "
         + ("The rankings broadly agree." if agreement["broadly_agree"] else
            "**The rankings do NOT broadly agree** (criterion: Spearman >= 0.9 and top-10 overlap >= 7); differences are listed below.") + "\n",
         _md(["rank", "out-of-fold", "deployed (all data)"], [(i + 1, f"`{a}`", f"`{b}`") for i, (a, b) in enumerate(zip(agreement["top10_oof"], agreement["top10_deployed"]))]) + "\n",
         "## Chemists' comparison with domain knowledge (to be completed by people)\n",
         _md(["factor", "what the model's attribution says", "consistent with known chemistry?", "comment / reference"],
             [(labels[f], trend_txt[trends[f]["sign"]], "[ ] yes  [ ] partly  [ ] no", "[TO BE COMPLETED BY THE CHEMISTS]") for f in list(imp.feature_id[:8])]) + "\n",
         "## Model trend vs the chemists' expected trend (feeds the contradicting-trends analysis)\n",
         _chem_table() + "\n",
         "`chem_expected_trend` is filled by the chemists in `src/perovx/xai/feature_glossary.yaml` (raises / lowers / none when the "
         "feature increases). Rows marked DIFFERENT are the trends that contradict chemistry; they are analysed separately and are "
         "never \"corrected\" in an explanation (faithfulness is to the model).\n",
         "## Files\n",
         "`shap_oof.parquet`, `importance_oof.csv`, `grouped_shap.csv`, `permutation_importance.csv`, `agreement_oof_vs_deployed.json`, "
         "and (git-ignored) `shap_bar_oof.png`, `shap_beeswarm_oof.png`, `shap_dependence.png`, `permutation_importance.png`, "
         "`partial_dependence.png`, `grouped_shap.png`. Trends are stored in `src/perovx/xai/global_trends.json` for the glossary and the Critic.\n"]
    path.write_text("\n".join(L), encoding="utf-8")
