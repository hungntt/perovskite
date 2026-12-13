"""Frozen evaluation sets (Phases 6a/7). Generated once by ``perovx eval make-sets``, then hashed in data/eval/MANIFEST.json.

explain50.csv  50 fold-0 compositions (models/eval_fold0 = fold0 never saw them), charge-balanced (the structure-free rule
               assigns oxidation states), A != B; seed 0, stratified 10 per ΔHf quintile; every element group appears >= 3
               times (the seed is incremented until it does; the seed used is recorded).
dev20.csv      20 OTHER fold-0 compositions with the same filters, 4 per quintile. Prompts may only be tuned on dev20.
queries_nl.jsonl   natural-language queries with gold intent and formulas (Orchestrator accuracy), English.
invalid_ood.jsonl  inputs labelled with the expected behaviour: refuse | warn | answer_with_caveat.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from perovx.config import data_config, project_root

EVAL_DIR = "data/eval"
GROUPS = ("lanthanides", "actinides", "tm3d", "alkali_alkaline_earth", "noble_4d5d")


def eval_dir() -> Path:
    return project_root() / EVAL_DIR


def _eligible() -> pd.DataFrame:
    from perovx.data.build import load_dataset
    from perovx.data.geometry_rules import oxidation_map

    df = load_dataset()
    prim = df[df["in_primary"] & (df["fold"] == 0) & (df["A"] != df["B"])].copy()
    prim = prim[[oxidation_map(a, b) is not None for a, b in zip(prim["A"], prim["B"])]]
    prim["quintile"] = pd.qcut(prim["dhf"], 5, labels=False)
    return prim.sort_values("composition_key").reset_index(drop=True)


def _sample(pool: pd.DataFrame, per_q: int, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    parts = []
    for q in range(5):
        sub = pool[pool["quintile"] == q]
        parts.append(sub.iloc[np.sort(rng.choice(len(sub), size=per_q, replace=False))])
    return pd.concat(parts, ignore_index=True)


def _columns(s: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "composition_key": s["composition_key"], "formula": s["A"] + s["B"] + "O3", "A_lower": s["A"], "B_lower": s["B"],
        "dhf_dft": s["dhf"].round(6), "quintile": s["quintile"].astype(int), "in_literature": s["in_literature"].astype(bool),
    })
    for g in GROUPS:
        out[f"grp_{g}"] = s[f"grp_{g}"].astype(bool).to_numpy()
    return out


def make_explain_sets(seed: int = 0, overwrite: bool = False) -> dict:
    d = eval_dir()
    d.mkdir(parents=True, exist_ok=True)
    if (d / "explain50.csv").exists() and not overwrite:
        raise SystemExit("data/eval/explain50.csv exists and is frozen; pass overwrite=True only if you mean to replace it")
    pool = _eligible()
    used = seed
    while True:
        e50 = _sample(pool, 10, used)
        counts = {g: int(e50[f"grp_{g}"].sum()) for g in GROUPS}
        if all(c >= 3 for c in counts.values()):
            break
        used += 1
    rest = pool[~pool["composition_key"].isin(e50["composition_key"])]
    dev = _sample(rest, 4, seed)
    _columns(e50).to_csv(d / "explain50.csv", index=False)
    _columns(dev).to_csv(d / "dev20.csv", index=False)
    info = {"explain50": {"n": 50, "seed_requested": seed, "seed_used": used, "group_counts": counts},
            "dev20": {"n": 20, "seed": seed, "group_counts": {g: int(dev[f"grp_{g}"].sum()) for g in GROUPS}},
            "pool": {"fold": 0, "filters": "in_primary, A != B, charge-balanced structure-free oxidation map", "n": int(len(pool))},
            "quintile_edges_dhf": [float(x) for x in pd.qcut(pool["dhf"], 5, retbins=True)[1]]}
    write_manifest(info)
    return info


def write_manifest(info: dict | None = None) -> dict:
    d = eval_dir()
    man_path = d / "MANIFEST.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    if info:
        man["sampling"] = info
    from perovx.data.build import dataset_sha256

    man["dataset_version"] = data_config().version
    man["dataset_sha256"] = dataset_sha256()
    man["files"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(d.iterdir()) if p.suffix in (".csv", ".jsonl")}
    man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def verify_frozen() -> None:
    d = eval_dir()
    man = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, sha in man["files"].items():
        if hashlib.sha256((d / name).read_bytes()).hexdigest() != sha:
            raise RuntimeError(f"data/eval/{name} changed after it was frozen")


def load_set(name: str) -> pd.DataFrame:
    verify_frozen()
    return pd.read_csv(eval_dir() / f"{name}.csv")


def load_jsonl(name: str) -> list[dict]:
    verify_frozen()
    return [json.loads(l) for l in (eval_dir() / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
