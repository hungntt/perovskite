"""One-off: reuse the v1.0 benchmark cache for feature sets whose inputs did not change in v1.1.

The cache is now keyed by a hash of everything a protocol run reads (labels, folds, flags, the feature columns).
Before renaming any file this script PROVES the v1.0 inputs equal the v1.1 inputs, using the data frozen at the git tag
`phase2-v1.0`. Run: .venv/bin/python scripts/migrate_benchmark_cache.py   (safe to re-run; optional, saves ~30 min)
"""
import io
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from perovx.data.build import load_dataset  # noqa: E402
from perovx.data.features import load_feature_sets  # noqa: E402
from perovx.models.benchmark import _BASE_COLS, _content_key  # noqa: E402

OLD_SHA = "99d75db99f"
OLD_SETS = ("site_full", "site_compact", "composition", "site_magpie_only")


def git_show(path: str) -> bytes:
    return subprocess.run(["git", "show", f"phase2-v1.0:{path}"], cwd=ROOT, capture_output=True, check=True).stdout


old = pd.read_parquet(io.BytesIO(git_show("data/processed/perovskites_v1.0.parquet")))
old_fs = json.loads(git_show("data/processed/feature_sets.json"))
new, new_fs = load_dataset(), load_feature_sets()

for name in OLD_SETS:
    assert old_fs[name] == new_fs[name], f"feature list of {name} changed"
need = _BASE_COLS + [c for c in old.columns if c.startswith("grp_")] + sorted({c for n in OLD_SETS for c in old_fs[n]})
pd.testing.assert_frame_equal(old[need].reset_index(drop=True), new[need].reset_index(drop=True), check_exact=True)
print(f"verified: v1.0 and v1.1 are identical on all {len(need)} columns the cached runs depend on")

cache = ROOT / "reports" / "ml" / "_cache"
moved = 0
for f in sorted(cache.glob(f"{OLD_SHA}_*.joblib")):
    stem = f.stem[len(OLD_SHA) + 1:]
    set_ = next((s for s in sorted(OLD_SETS, key=len, reverse=True) if stem.startswith(s + "_") or stem == f"tuning_{s}" or stem.endswith("_" + s)), None)
    if stem.startswith("ensemble_oof") or stem.startswith("ad_") or set_ is None:
        continue  # deployed-set uncertainty / AD caches are recomputed for the new deployed set
    key = _content_key(new, new_fs[set_])
    target = cache / f"{key}_{stem}.joblib"
    if not target.exists():
        f.rename(target)
        moved += 1
print(f"renamed {moved} cache files to content keys")
