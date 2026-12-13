"""Build and freeze the dataset: curation + oxidation + features + folds -> parquet/csv + manifest + card."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from perovx.config import data_config, project_root
from perovx.data.curate import RAW_LABEL, curate, read_raw
from perovx.data.datacard import make_data_card
from perovx.data.download import download, file_hashes
from perovx.data.features import (
    ALL_SETS,
    DEPLOYABLE_SETS,
    SF_SETS,
    build_feature_sets,
    compute_composition_features,
    compute_site_features,
    emery_derived_columns,
    forbidden_columns,
    site_full_columns,
    site_magpie_columns,
)
from perovx.data.geometry_rules import GEOMETRY_COLUMNS, features_frame_from_symbols
from perovx.data.oxidation import assign_oxidation


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_root(), capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _git_dirty() -> bool | None:
    """True if the working tree differs from HEAD (tracked or untracked files); None if git is unavailable."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=project_root(), capture_output=True, text=True, check=True)
        return bool(out.stdout.strip())
    except Exception:
        return None


def assemble() -> tuple[pd.DataFrame, dict]:
    """The full frame (curated + Emery-derived features + structure-free `_sf` features + composition features)
    and the feature-set definitions."""
    df = curate()
    df = pd.concat([df, assign_oxidation(df)], axis=1)
    sf = compute_site_features(df)
    sf = sf.drop(columns=[c for c in sf.columns if c in df.columns])  # rA, rB, oxA, oxB already present
    comp = compute_composition_features(df["reduced_formula"])
    # structure-free geometry: one call of features_from_symbols per ordered pair, no Emery column involved
    sfx = features_frame_from_symbols(df["A"], df["B"])
    magpie = site_magpie_columns()
    if not np.array_equal(sfx[magpie].to_numpy(), sf[magpie].to_numpy(), equal_nan=True):
        raise RuntimeError("Magpie columns from features_from_symbols differ from compute_site_features")
    full = pd.concat([df, sf, sfx[GEOMETRY_COLUMNS], comp], axis=1)
    assert not full.columns.duplicated().any(), "duplicate columns after assembly"
    sets = build_feature_sets(full)
    # leakage guards: hard stops, also covered by tests
    banned = forbidden_columns()
    for name in ALL_SETS:
        clash = banned & set(sets[name])
        if clash:
            raise RuntimeError(f"forbidden columns in feature set {name}: {sorted(clash)}")
        missing = set(sets[name]) - set(full.columns)
        if missing:
            raise RuntimeError(f"feature set {name} lists columns absent from the frame: {sorted(missing)[:5]}")
    for name in SF_SETS:  # structure-free sets must not touch any Emery-derived column
        clash = emery_derived_columns() & set(sets[name])
        if clash:
            raise RuntimeError(f"Emery-derived columns in structure-free set {name}: {sorted(clash)}")
    assert set(DEPLOYABLE_SETS) <= set(SF_SETS) | {"site_compact_magpie"}
    assert set(site_full_columns()) <= set(full.columns)
    return full, sets


def build_grid() -> pd.DataFrame:
    """Structure-free features for all 5,329 ordered pairs of the raw grid, including the unlabelled ones."""
    raw = read_raw()
    feats = features_frame_from_symbols(raw["A"], raw["B"])
    head = pd.DataFrame({
        "entry_id": raw["A"] + "-" + raw["B"],
        "A": raw["A"], "B": raw["B"],
        "composition_key": ["|".join(sorted([a, b])) for a, b in zip(raw["A"], raw["B"])],
        "labelled": pd.to_numeric(raw[RAW_LABEL], errors="coerce").notna(),
    })
    return pd.concat([head, feats], axis=1)


def _counts(df: pd.DataFrame, raw_rows: int) -> dict:
    prim = df[df["in_primary"]]
    return {
        "raw_rows": raw_rows,
        "all": len(df),
        "primary": len(prim),
        "compositions": int(df["composition_key"].nunique()),
        "outliers": int(df["is_outlier"].sum()),
        "same_cation": int(df["same_cation"].sum()),
        "swap_missing": int(df["swap_missing"].sum()),
        "per_assignment": {k: int(v) for k, v in df["assignment"].value_counts().items()},
        "per_fold_rows": {str(k): int(v) for k, v in df.groupby("fold").size().items()},
        "per_fold_keys": {str(k): int(v) for k, v in df.groupby("fold")["composition_key"].nunique().items()},
        "per_fold_primary": {str(k): int(v) for k, v in prim.groupby("fold").size().items()},
        "ox_source": {k: int(v) for k, v in df["ox_source"].value_counts().items()},
        "tau_defined": int(df["tau_defined"].sum()),
        "ox_rule_source": {k: int(v) for k, v in df["ox_rule_source"].value_counts().items()},
        "tau_sf_defined": int(df["tau_sf_defined"].sum()),
    }


def build(quiet: bool = False) -> dict:
    cfg = data_config()
    log = (lambda *a: None) if quiet else print
    raw = download(quiet=True)
    raw_md5, raw_sha = file_hashes(raw)
    raw_rows = sum(1 for _ in open(raw, encoding="utf-8")) - 1

    full, sets = assemble()
    grid = build_grid()
    out_dir = cfg.path("processed_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet, csv, grid_path = cfg.path("parquet"), cfg.path("csv"), cfg.path("grid")
    full.to_parquet(parquet, index=False)
    grid.to_parquet(grid_path, index=False)
    full.to_csv(csv, index=False)
    fs_path = out_dir / "feature_sets.json"
    fs_path.write_text(json.dumps(sets, indent=2) + "\n", encoding="utf-8")

    files = {p.name: {"sha256": _sha256(p), "bytes": p.stat().st_size} for p in (parquet, csv, grid_path, fs_path)}
    manifest_path = cfg.path("manifest")
    created = date.today().isoformat()
    if manifest_path.exists():  # a rebuild that reproduces the same bytes keeps its date
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("files") == files:
            created = old.get("created", created)
    manifest = {
        "version": cfg.version,
        "created": created,
        "git_commit": _git_commit(),
        "raw_sha256": raw_sha,
        "raw_md5": raw_md5,
        "files": files,
        "counts": {**_counts(full, raw_rows), "grid_pairs": len(grid), "grid_labelled": int(grid["labelled"].sum())},
        "feature_set_sizes": {k: len(sets[k]) for k in ALL_SETS},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    cfg.path("data_card").write_text(make_data_card(full, sets, manifest, grid), encoding="utf-8")

    log(f"[build] {len(full)} labelled rows, {manifest['counts']['primary']} in the primary subset, "
        f"{manifest['counts']['outliers']} outliers")
    log(f"[build] wrote {parquet.name}, {csv.name}, {grid_path.name}, feature_sets.json, MANIFEST.json, DATA_CARD.md")
    log(f"[build] parquet sha256 {files[parquet.name]['sha256']}")
    return manifest


def load_dataset() -> pd.DataFrame:
    """Load the frozen parquet and verify it against MANIFEST.json (refuses a modified file)."""
    cfg = data_config()
    manifest = json.loads(cfg.path("manifest").read_text(encoding="utf-8"))
    path = cfg.path("parquet")
    if _sha256(path) != manifest["files"][path.name]["sha256"]:
        raise RuntimeError(f"{path} does not match MANIFEST.json; rebuild with `perovx data build`")
    return pd.read_parquet(path)


def dataset_sha256() -> str:
    cfg = data_config()
    manifest = json.loads(cfg.path("manifest").read_text(encoding="utf-8"))
    return manifest["files"][cfg.path("parquet").name]["sha256"]


def load_grid() -> pd.DataFrame:
    """The all-pairs structure-free feature table, verified against MANIFEST.json."""
    cfg = data_config()
    manifest = json.loads(cfg.path("manifest").read_text(encoding="utf-8"))
    path = cfg.path("grid")
    if _sha256(path) != manifest["files"][path.name]["sha256"]:
        raise RuntimeError(f"{path} does not match MANIFEST.json; rebuild with `perovx data build`")
    return pd.read_parquet(path)


def load_fold_map() -> dict[str, int]:
    """composition_key -> fold for every labelled composition (reads two columns after verifying the manifest hash)."""
    cfg = data_config()
    manifest = json.loads(cfg.path("manifest").read_text(encoding="utf-8"))
    path = cfg.path("parquet")
    if _sha256(path) != manifest["files"][path.name]["sha256"]:
        raise RuntimeError(f"{path} does not match MANIFEST.json; rebuild with `perovx data build`")
    d = pd.read_parquet(path, columns=["composition_key", "fold"]).drop_duplicates("composition_key")
    return dict(zip(d["composition_key"], d["fold"].astype(int)))
