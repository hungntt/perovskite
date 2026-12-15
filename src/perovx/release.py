"""Phase 8.5: `perovx release` -> release/perovx-<version>/ (gitignored, versioned).

Contents (addendum 4 §5, V9 products 2.1 and 2.2):
    perovskites_v1.1.csv   every labelled entry: A/B assignment flag, oxidation states (_sf), Shannon radii with their coordination
                           numbers and the `radius_cn_fallback` flag, t, μ, τ, and the site-resolved features
    DATA_CARD.md           the data card
    LICENSE-data.txt       CC BY 4.0, with the citation of Emery & Wolverton (2017)
    LICENSE                Apache-2.0, for the code
    perovx-<v>.tar.gz      pip-installable source distribution (no trained models: `perovx ml train` rebuilds them)
    USAGE.md               installation, the LLM server, `perovx predict` / `perovx ask` examples, the hardware
    reproduction/          LLM cache, Phase 7 run rows and judge-panel ratings, so `perovx eval all --offline` reproduces the tables without the server
    SHA256SUMS
"""
from __future__ import annotations

import hashlib
import shutil
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path

from perovx.config import data_config, llm_config, project_root

CITATION = ("Emery, A. A. & Wolverton, C. High-throughput DFT calculations of formation energy, stability and oxygen vacancy "
            "formation energy of ABO3 perovskites. Scientific Data 4, 170153 (2017). https://doi.org/10.1038/sdata.2017.153")

LICENSE_DATA = f"""The dataset in this directory (perovskites_v1.1.csv) is derived from

    {CITATION}
    Data: figshare, article 5334142 (file emery.csv).

The original data are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0), and so is
this derived dataset: https://creativecommons.org/licenses/by/4.0/

You may share and adapt it for any purpose, provided you give appropriate credit (cite the article above and this dataset),
provide a link to the licence, and indicate if changes were made. Changes made here: curation flags, A/B assignment flags,
cross-validation folds, rule-based oxidation states and Shannon radii (structure-free, suffix _sf) with the coordination
number used and a fallback flag, tolerance and octahedral factors, and Magpie element-property features. See DATA_CARD.md.
"""


def version() -> str:
    return tomllib.loads((project_root() / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def release_dir() -> Path:
    return project_root() / "release" / f"perovx-{version()}"


def dataset_csv(path: Path) -> int:
    from perovx.data.build import load_dataset
    from perovx.data.geometry_rules import radius_cn_fallback

    df = load_dataset()
    flag = [radius_cn_fallback(a, b) for a, b in zip(df["rA_cn"], df["rB_cn"])]
    pos = list(df.columns).index("rB_cn") + 1
    df.insert(pos, "radius_cn_fallback", flag)
    df.to_csv(path, index=False)
    return len(df)


def _key_free(db: Path) -> bool:
    """True if no API key value occurs in the cache (checked without printing it)."""
    from perovx.agents.llm import load_api_key

    try:
        key, _ = load_api_key(llm_config().api_key_env)
    except Exception:
        return True
    if not key:
        return True
    con = sqlite3.connect(db)
    try:
        hit = con.execute("SELECT COUNT(*) FROM calls WHERE instr(response, ?) > 0 OR instr(key, ?) > 0", (key, key)).fetchone()[0]
    finally:
        con.close()
    return hit == 0


def usage_md(n_rows: int) -> str:
    cfg = llm_config()
    v = version()
    return f"""# perovx {v}: usage

perovx predicts the formation enthalpy (ΔHf) of ABO3 perovskite oxides with a LightGBM ensemble, and explains each prediction
in plain English with four LLM agents (Orchestrator, Predictor, Explainer, Critic). Every number comes from deterministic
tools; the LLM only writes prose and is checked by the Critic. Code: Apache-2.0. Data: CC BY 4.0 (see `LICENSE-data.txt`).

## Install

Python 3.12 is required.

```bash
tar xzf perovx-{v}.tar.gz && cd perovx-{v}
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

The source distribution has the code, the configs, the frozen dataset (`data/processed/`, {n_rows} labelled rows), the
evaluation sets and the benchmark reports. It has no trained models; build them, deterministically, with:

```bash
perovx ml train        # fold0..fold4, deployed, leaveout_<group>; CPU only
pytest                 # the test suite
```

`perovx data download && perovx data build` rebuild the dataset from the original figshare file, byte-identically;
`perovx ml benchmark --tune` reruns the benchmark.

## Predict (no LLM)

```bash
perovx predict "SrTiO3"
perovx predict "Sr, Ti"                       # an unordered element pair: both A/B orders are predicted
perovx predict "A=La B=Mn" --question "Is it stable?"
perovx predict "DyCoO3" --variant leaveout_lanthanides
```

The deterministic chain (parse, validate, predict both orders, DFT lookup, policy, SHAP) runs warm in a median of 292 ms
(p90 317 ms) per A–B combination on an NVIDIA GB10 (20 Arm cores, 128 GB). It needs no GPU.

## Ask (the multi-agent system)

The agents need an OpenAI-compatible chat-completions server that supports `response_format` with a JSON schema. The
results in the reports were produced with `{cfg.model}` (Qwen4-35B-A3B, open weights, a mixture of experts with about 3B
active parameters) on the Alliance Aleph gateway (`{cfg.base_url}`). Point `configs/llm.yaml` at your server:

```yaml
base_url: "http://localhost:8001/v1"   # e.g. a local vLLM server
model: "<the served model name>"
api_key_env: ALEPH_API_KEY              # name of the environment variable that holds the key
```

A local open model with vLLM, for example: `vllm serve <model> --port 8001 --served-model-name <name>`. A mixture-of-experts
model of the Qwen4-35B-A3B size in FP8 needs about two 48 GB GPUs; a 7–8B instruction model fits on one. Put the key in a
git-ignored `.env` (`ALEPH_API_KEY=...`) or the environment; `perovx llm check` tests the connection without printing it.

```bash
perovx llm check
perovx ask "Why is the formation enthalpy of LaCoO3 so negative?"
perovx ask "Compare SrTiO3 and BaTiO3"
perovx ask "What is the formation enthalpy of CsPbI3?"      # refused with a coded reason: not an oxide
perovx ask "Explain DyCoO3" --variant leaveout_lanthanides  # out-of-domain warning
```

## Reproduce the evaluation without the LLM server

`reproduction/llm_cache.sqlite` holds every LLM response of the reported runs, `reproduction/runs/` the run rows and
`reproduction/jury/` the judge panel's ratings:

```bash
mkdir -p .cache reports/system && cp reproduction/llm_cache.sqlite .cache/ && cp -r reproduction/runs reproduction/jury reports/system/
perovx eval report          # the Phase 7 tables from the run rows
perovx eval jury --offline  # the judge-panel report; replays any missing rating from the cache
perovx eval all --offline   # replays any missing run from the cache; fails instead of calling the server
perovx paper                # every paper table and figure -> reports/paper/
```

## Citation

Data: {CITATION}
"""


def build_release(include_reproduction: bool = True) -> Path:
    out = release_dir()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    root = project_root()
    n = dataset_csv(out / f"perovskites_v{data_config().version}.csv")
    shutil.copy(root / "data" / "DATA_CARD.md", out / "DATA_CARD.md")
    (out / "LICENSE-data.txt").write_text(LICENSE_DATA, encoding="utf-8")
    shutil.copy(root / "LICENSE", out / "LICENSE")
    res = subprocess.run([sys.executable, "-m", "build", "--sdist", "--outdir", str(out), str(root)], capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"sdist build failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    (out / "USAGE.md").write_text(usage_md(n), encoding="utf-8")
    if include_reproduction:
        rep = out / "reproduction"
        rep.mkdir()
        cache = root / llm_config().cache_path
        if cache.exists():
            if not _key_free(cache):
                raise SystemExit("the LLM cache contains the API key; not copying it")
            con = sqlite3.connect(cache)
            try:
                con.execute("PRAGMA wal_checkpoint(FULL)")
                con.execute(f"VACUUM INTO '{rep / 'llm_cache.sqlite'}'")
            finally:
                con.close()
        runs = root / "reports" / "system" / "runs"
        if runs.exists():
            shutil.copytree(runs, rep / "runs")
        jury = root / "reports" / "system" / "jury"
        if jury.exists():
            shutil.copytree(jury, rep / "jury")
    sums = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return out
