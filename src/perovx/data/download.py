"""Fetch the Emery & Wolverton 2017 dataset and verify its hashes (idempotent)."""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from datetime import date
from pathlib import Path

from perovx.config import data_config

CITATION = (
    "Emery, A. A. & Wolverton, C. High-throughput DFT calculations of formation energy, "
    "stability and oxygen vacancy formation energy of ABO3 perovskites. "
    "Scientific Data 4, 170153 (2017). https://doi.org/10.1038/sdata.2017.153"
)


class DataIntegrityError(RuntimeError):
    pass


def file_hashes(path: Path) -> tuple[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def hashes_ok(path: Path) -> bool:
    cfg = data_config().source
    if not path.exists():
        return False
    md5, sha = file_hashes(path)
    return md5 == cfg.md5 and sha == cfg.sha256


def _access_date(source_md: Path) -> str:
    """Keep the original access date when SOURCE.md already exists, so re-runs change nothing."""
    if source_md.exists():
        for line in source_md.read_text(encoding="utf-8").splitlines():
            if line.startswith("- Access date:"):
                return line.split(":", 1)[1].strip()
    return date.today().isoformat()


def write_source_md(raw: Path, source_md: Path) -> None:
    cfg = data_config().source
    md5, sha = file_hashes(raw)
    n_rows = sum(1 for _ in open(raw, encoding="utf-8")) - 1
    text = f"""# Raw data source

- Dataset: Emery & Wolverton 2017, ABO3 perovskites (73 x 73 A x B grid, OQMD-style DFT)
- Figshare article: {cfg.figshare_article}
- File URL: {cfg.url}
- File: `emery.csv` ({n_rows} rows)
- md5: `{md5}`
- sha256: `{sha}`
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Citation: {CITATION}
- Access date: {_access_date(source_md)}

The file is committed unchanged. Attribution is required when the data or anything derived from it is
redistributed. Derived files live in `data/processed/` and are described in `data/DATA_CARD.md`.
"""
    source_md.write_text(text, encoding="utf-8")


def download(force: bool = False, quiet: bool = False) -> Path:
    """Ensure ``data/raw/emery.csv`` exists with the expected hashes. Returns its path."""
    cfg = data_config()
    raw = cfg.path("raw")
    raw.parent.mkdir(parents=True, exist_ok=True)
    log = (lambda *a: None) if quiet else print

    if not force and hashes_ok(raw):
        log(f"[download] {raw} already present, hashes verified")
    else:
        tmp = Path(cfg.source.tmp_cache)
        if hashes_ok(tmp):
            log(f"[download] copying verified cache {tmp}")
            shutil.copyfile(tmp, raw)
        else:
            log(f"[download] fetching {cfg.source.url}")
            part = raw.with_suffix(".csv.part")
            req = urllib.request.Request(cfg.source.url, headers={"User-Agent": "perovx/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
                shutil.copyfileobj(resp, out)
            part.replace(raw)
        md5, sha = file_hashes(raw)
        if md5 != cfg.source.md5 or sha != cfg.source.sha256:
            raise DataIntegrityError(
                f"hash mismatch for {raw}: md5={md5} sha256={sha} "
                f"(expected md5={cfg.source.md5} sha256={cfg.source.sha256})"
            )
        log("[download] md5 and sha256 verified")

    write_source_md(raw, cfg.path("source_md"))
    return raw
