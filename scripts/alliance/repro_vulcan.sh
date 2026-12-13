#!/bin/bash
# Clean-room reproduction on an Alliance Vulcan CPU node (x86_64), in a scratch copy of the repo (PEROVX_ROOT), so the
# models used elsewhere are untouched:
#   1. verify the raw Emery & Wolverton 2017 file (md5 + sha256; Vulcan compute nodes cannot reach figshare, so the live file is
#      checked from the login node: curl -sL https://ndownloader.figshare.com/files/9158587 | md5sum) and rebuild the dataset
#      from it -> compare sha256 with the frozen MANIFEST.json
#   2. `perovx ml train` -> every bundle retrained from scratch
#   3. predictions of 300 compositions with every bundle -> reports/system/repro/preds_<host>.csv in the source repo, to be
#      compared with the same predictions from the models built elsewhere (scripts/compare_repro.py)
#   sbatch scripts/alliance/repro_vulcan.sh            (from the repo root on Vulcan)
#SBATCH --account=aip-hcao3
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --job-name=perovx-repro
#SBATCH --output=%x-%j.out
set -euo pipefail
SRC=$(pwd)
WORK=${WORK:-$HOME/scratch/perovx-repro}
type module >/dev/null 2>&1 || { set +u; source /etc/profile; set -u; }   # sbatch from a non-login shell lacks the module function
module load StdEnv/2023 python/3.12
source "${VENV:-$HOME/scratch/perovx-venv}/bin/activate"
export PYTHONUNBUFFERED=1
rm -rf "$WORK" && mkdir -p "$WORK"
rsync -a --exclude models --exclude 'reports/system' --exclude 'reports/case_studies' --exclude 'reports/paper' --exclude .cache \
      --exclude traces --exclude '*.out' "$SRC/" "$WORK/"
cd "$WORK"
export PEROVX_ROOT="$WORK"
cp data/processed/MANIFEST.json "$WORK/MANIFEST.frozen.json"
rm -f data/processed/*.parquet data/processed/*.csv data/processed/MANIFEST.json data/processed/feature_sets.json
echo "== $(hostname) $(date -Is) $(python -c 'import platform; print(platform.machine())')"
time perovx data download
time perovx data build
python - <<'PY'
import json
a = json.load(open("MANIFEST.frozen.json"))["files"]
b = json.load(open("data/processed/MANIFEST.json"))["files"]
for k in sorted(set(a) | set(b)):
    sa, sb = a.get(k, {}).get("sha256"), b.get(k, {}).get("sha256")
    print(f"dataset file {k}: {'IDENTICAL' if sa == sb else 'DIFFERENT'}")
PY
python - "$SRC" <<'PY'
# value-level comparison of the rebuilt labelled dataset with the frozen one
import sys
import numpy as np, pandas as pd
a = pd.read_parquet(f"{sys.argv[1]}/data/processed/perovskites_v1.1.parquet")
b = pd.read_parquet("data/processed/perovskites_v1.1.parquet")
assert list(a.columns) == list(b.columns) and len(a) == len(b)
for c in a.columns:
    x, y = a[c], b[c]
    if x.dtype.kind in "fc":
        d = np.abs(x.to_numpy(float) - y.to_numpy(float))
        n = int(np.nansum(d > 0) + (x.isna() != y.isna()).sum())
        if n:
            print(f"column {c}: {n} rows differ, max abs diff {np.nanmax(d):.2e}")
    elif not x.equals(y):
        print(f"column {c}: non-float values differ")
PY
# Train from the frozen dataset bytes (the models record its sha256), so the model comparison isolates training
cp "$SRC"/data/processed/*.parquet "$SRC"/data/processed/*.csv "$SRC"/data/processed/*.json data/processed/
time perovx ml train
mkdir -p "$SRC/reports/system/repro"
python "$SRC/scripts/compare_repro.py" predict "$SRC/reports/system/repro/preds_vulcan.csv"
echo "== done $(date -Is)"
