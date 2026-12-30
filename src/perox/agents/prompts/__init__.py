"""Prompt templates (English only): ``load_prompt(name)`` reads ``prompts/en/<name>.md``."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

DIR = Path(__file__).parent / "en"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    return (DIR / f"{name}.md").read_text(encoding="utf-8").strip()
