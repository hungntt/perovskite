"""`perovx ml train`: export every model bundle (K=10 LightGBM ensemble + applicability domain + metadata).

fold{k}               k = 0..4, trained on the other four folds: serves compositions of fold k out-of-fold
deployed              trained on all non-outlier rows: serves compositions with no DFT label
leaveout_<group>      P5 ensembles trained without every row containing an element of the group (Phase 8 demo)
eval_fold0            symlink to fold0 (the 50-compound system evaluation is drawn from fold 0)

Needs `perovx ml benchmark` first: it decides the feature set and ensemble type and calibrates the thresholds.
A fold bundle's thresholds are calibrated on the out-of-fold rows of the OTHER four folds only, so nothing about the
held-out fold touches the levels or flags applied to it. Deployed and leave-out bundles use the global thresholds.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from perovx.config import data_config, models_config, project_root
from perovx.data.build import _git_commit, _git_dirty, dataset_sha256, load_dataset
from perovx.data.features import DEPLOYABLE_SETS, emery_derived_columns, load_feature_sets
from perovx.models.applicability import ApplicabilityDomain, percentile
from perovx.models.ensemble import LGBEnsemble, write_json

N_FOLDS = 5


def models_dir():
    return project_root() / "models"


def group_names() -> list[str]:
    return list(data_config().element_groups)


def bundle_names() -> list[str]:
    return ["deployed"] + [f"fold{k}" for k in range(N_FOLDS)] + [f"leaveout_{g}" for g in group_names()]


@dataclass
class ModelBundle:
    name: str
    ensemble: LGBEnsemble
    ad: ApplicabilityDomain
    metadata: dict


def _thresholds_excluding(oof: pd.DataFrame, fold: int | None) -> dict:
    d = oof if fold is None else oof[oof["fold"] != fold]
    mcfg = models_config().applicability
    return {
        "uncertainty_tertiles": [float(np.percentile(d["std"], 100 / 3)), float(np.percentile(d["std"], 200 / 3))],
        "uncertainty_p95": percentile(d["std"].to_numpy(), mcfg.std_percentile),
        "knn_threshold": percentile(d["knn"].to_numpy(), mcfg.knn_percentile),
        "calibration_rows": int(len(d)),
        "calibration_note": ("out-of-fold rows of all five folds" if fold is None else
                             f"out-of-fold rows of folds other than {fold}; fold {fold} rows play no part"),
    }


def _plan(name: str, clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(training rows, what is held out) for a bundle name."""
    if name == "deployed":
        return clean, {"kind": "none", "note": "trained on every non-outlier row"}
    if name.startswith("fold"):
        k = int(name[4:])
        return clean[clean["fold"] != k], {"kind": "fold", "held_out_fold": k}
    g = name[len("leaveout_"):]
    return clean[~clean[f"grp_{g}"]], {"kind": "element_group", "leaveout_group": g,
                                        "elements": data_config().element_groups[g]}


def _export_one(name: str, df: pd.DataFrame, cols: list[str], choice: dict, oof: pd.DataFrame, unc_global: dict,
                ad_global: dict, quick: bool, sha: str, git: dict) -> str:
    mcfg = models_config()
    clean = df[~df["is_outlier"]]
    train, held = _plan(name, clean)
    mode = choice["ensemble_mode"]
    ens = LGBEnsemble.fit(train[cols], train["dhf"], quick=quick,
                          groups=train["composition_key"] if mode == "bootstrap" else None)
    ad = ApplicabilityDomain(cols).fit(train)
    thr = _thresholds_excluding(oof, held.get("held_out_fold")) if name.startswith("fold") else {
        "uncertainty_tertiles": unc_global["tertiles"], "uncertainty_p95": unc_global["p95"],
        "knn_threshold": ad_global["knn_threshold"], "calibration_rows": int(len(oof)),
        "calibration_note": "out-of-fold rows of all five folds"}
    out = models_dir() / name
    out.mkdir(parents=True, exist_ok=True)
    ens.save(out)
    joblib.dump(ad, out / "ad.joblib")
    meta = {
        "name": name, "created": date.today().isoformat(), **git,
        "dataset_version": data_config().version, "dataset_sha256": sha,
        "feature_set": choice["feature_set"],
        "feature_set_status": "draft, pending chemist approval",
        "features": cols,
        "deployed_feature_set_decision": choice["reason"],
        "model": f"LightGBM {mode} ensemble, K={mcfg.ensemble.k}, seeds {mcfg.ensemble.seeds}",
        "ensemble_mode": mode,
        "parameters": {**mcfg.lightgbm, "n_jobs": mcfg.lightgbm_n_jobs},
        "held_out": held,
        "training": {
            "rows": int(len(train)), "compositions": int(train["composition_key"].nunique()),
            "folds_used": sorted(int(f) for f in train["fold"].unique()),
            "excluded": "outliers" + ("" if name == "deployed" else f" and everything in the held-out set ({held['kind']})"),
            "assignments": "both A/B orders",
            "composition_keys": sorted(train["composition_key"].unique().tolist()),
            "elements": sorted({e for k in train["composition_key"].unique() for e in k.split("|")}),
        },
        "cv_metrics": {
            "note": "composition-grouped 5-fold CV of the single-model LightGBM on this feature set (reports/ml); p2_ensemble_mean is "
                    "the K-member ensemble under P2 of the chosen ensemble type. Both come from the global CV, not from this fit.",
            **choice["cv_metrics"], "p2_ensemble_mean": choice["p2_ensemble_mean"],
        },
        "uncertainty": {
            "method": choice["uncertainty_method"],
            "std_definition": unc_global["std_definition"],
            "tertiles": thr["uncertainty_tertiles"], "p95": thr["uncertainty_p95"],
            "levels": "low if std <= tertiles[0]; medium if <= tertiles[1]; else high. Relative only, not a confidence interval.",
            "spearman_std_vs_abs_error": unc_global["spearman_std_vs_abs_error"],
            "calibration": thr["calibration_note"], "calibration_rows": thr["calibration_rows"],
        },
        "applicability_domain": {
            "knn_k": ad_global["knn_k"], "knn_percentile": ad_global["knn_percentile"], "knn_threshold": thr["knn_threshold"],
            "knn_definition": ad_global["knn_definition"], "known_elements": ad_global["known_elements"], "flags": ad_global["flags"],
        },
        "policy": "LLMs never produce or alter these numbers; see ARCHITECTURE.md.",
    }
    write_json(out / "metadata.json", meta)
    return name


def export_models(quick: bool = False, only: list[str] | None = None, n_jobs: int = 4) -> None:
    rep = project_root() / "reports" / "ml"
    needed = [rep / f for f in ("deployed_choice.json", "uncertainty_levels.json", "ad_thresholds.json", "oof_ensemble.parquet")]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        raise SystemExit(f"missing {missing} in {rep}; run `perovx ml benchmark` first")
    choice = json.loads(needed[0].read_text(encoding="utf-8"))
    unc_global = json.loads(needed[1].read_text(encoding="utf-8"))
    ad_global = json.loads(needed[2].read_text(encoding="utf-8"))
    oof = pd.read_parquet(needed[3])
    df, fs, sha = load_dataset(), load_feature_sets(), dataset_sha256()
    if choice["dataset_sha256"] != sha:
        raise SystemExit("the benchmark in reports/ml was run on a different dataset version; rerun `perovx ml benchmark`")
    set_name = choice["feature_set"]
    if set_name not in DEPLOYABLE_SETS:
        raise SystemExit(f"{set_name} is not a deployable feature set (deployable: {DEPLOYABLE_SETS})")
    cols = fs[set_name]
    clash = emery_derived_columns() & set(cols)
    if clash:
        raise SystemExit(f"refusing to export: Emery-derived columns in the deployed features: {sorted(clash)}")
    git = {"git_commit": _git_commit(), "git_dirty": _git_dirty()}
    names = only or bundle_names()
    print(f"[train] feature set {set_name} ({len(cols)} features), {choice['ensemble_mode']} ensemble, bundles: {names}")
    print(f"[train] git {git['git_commit']} dirty={git['git_dirty']}")
    done = Parallel(n_jobs=min(n_jobs, len(names)), backend="loky")(
        delayed(_export_one)(n, df, cols, choice, oof, unc_global, ad_global, quick, sha, git) for n in names)
    for n in done:
        print(f"[train] wrote models/{n}/")
    # eval_fold0 is an alias for fold0
    alias = models_dir() / "eval_fold0"
    if (models_dir() / "fold0").exists():
        if alias.is_symlink() or alias.exists():
            if alias.is_symlink():
                alias.unlink()
            else:
                import shutil

                shutil.rmtree(alias)
        os.symlink("fold0", alias)
        print("[train] models/eval_fold0 -> fold0")


def load_bundle(name: str = "deployed") -> ModelBundle:
    """Load one bundle. Members are forced to n_jobs=1 (multi-threaded LightGBM stalls on this shared machine)."""
    d = models_dir() / name
    if not (d / "metadata.json").exists():
        raise FileNotFoundError(f"{d} not found; run `perovx ml benchmark` then `perovx ml train`")
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    if meta["dataset_sha256"] != dataset_sha256():
        raise RuntimeError(f"model {name} was trained on a different dataset version than data/processed")
    ens = LGBEnsemble.load(d.resolve())
    for m in ens.models:
        m.set_params(n_jobs=1)
    return ModelBundle(name, ens, joblib.load(d.resolve() / "ad.joblib"), meta)
