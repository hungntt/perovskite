"""Auto-faithfulness, exactly as in the proposal: an explanation is faithful when it names at least 2 of the top-3 SHAP features
with the correct direction.

A top-3 feature f counts as named with the correct direction when one sentence of kind ``shap`` or ``descriptor``
  (a) tags f in ``feature_ids`` AND mentions f in its text, through a glossary alias ("electronegativity of the A-site
      cation") or, given the composition's elements, a property phrase bound to f's site by its element or a site word ("the
      electronegativity of Au" with Au on the A site; ``Glossary.find_bound``), and
  (b) its direction tag for f equals the instance SHAP direction, AND the direction phrase the text states for that mention
      (the first one after the alias, else the last one before it) equals the SHAP direction.
Directions are judged on this compound's contribution, so a signed alias is NOT flipped (glossary docstring; addendum 2).
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from perovx.agents.prose import direction_for_mention
from perovx.agents.schemas import Explanation
from perovx.xai.glossary import Glossary, Hit, load_glossary

SCORED_KINDS = ("shap", "descriptor")


class FeatureCredit(BaseModel):
    feature_id: str
    shap_direction: str
    named: bool
    direction_tag_ok: bool
    direction_text_ok: bool
    sentence_idx: int | None

    @property
    def credited(self) -> bool:
        return self.named and self.direction_tag_ok and self.direction_text_ok


class FaithfulnessResult(BaseModel):
    faithful: bool
    n_named: int
    n_correct: int
    credits: list[FeatureCredit]


def mentions(text: str, gl: Glossary, sites: dict[str, str] | None = None) -> list[Hit]:
    """Alias hits, plus element-bound property phrases that do not overlap an alias when ``sites`` is given."""
    hits = gl.find(text)
    if sites:
        hits += [b for b in gl.find_bound(text, sites) if not any(b.start < h.end and h.start < b.end for h in hits)]
    return sorted(hits, key=lambda h: h.start)


def sites_from_pack(pack) -> dict[str, str]:
    """{"A": "Sr", "B": "Ti"} from the pack's reported order ("A=Sr, B=Ti")."""
    return dict(re.findall(r"\b([AB])=([A-Z][a-z]?)\b", pack.reported_order))


def score(explanation: Explanation, top: list[tuple[str, str]], glossary: Glossary | None = None, k: int = 3,
          need: int = 2, sites: dict[str, str] | None = None) -> FaithfulnessResult:
    """``top`` = [(feature_id, shap_direction), ...] in rank order (only the first k are scored). ``sites`` = the composition's
    elements by site (``sites_from_pack``); without it, only glossary aliases name a feature."""
    gl = glossary or load_glossary()
    credits = []
    for fid, sdir in top[:k]:
        best = FeatureCredit(feature_id=fid, shap_direction=sdir, named=False, direction_tag_ok=False, direction_text_ok=False,
                             sentence_idx=None)
        for i, s in enumerate(explanation.sentences):
            if s.kind not in SCORED_KINDS or fid not in s.feature_ids:
                continue
            hits = [h for h in mentions(s.text, gl, sites) if h.feature_id == fid]
            if not hits:
                continue
            tags = [t.direction for t in s.directions if t.feature_id == fid]
            tag_ok = bool(tags) and all(t == sdir for t in tags)
            text_dirs = [direction_for_mention(s.text, h.start, h.end) for h in hits]
            text_ok = any(d == sdir for d in text_dirs) and not any(d is not None and d != sdir for d in text_dirs)
            cand = FeatureCredit(feature_id=fid, shap_direction=sdir, named=True, direction_tag_ok=tag_ok, direction_text_ok=text_ok,
                                 sentence_idx=i)
            if cand.credited or not best.named:
                best = cand
            if cand.credited:
                break
        credits.append(best)
    n_named = sum(c.named for c in credits)
    n_ok = sum(c.credited for c in credits)
    return FaithfulnessResult(faithful=n_ok >= need, n_named=n_named, n_correct=n_ok, credits=credits)


def top_from_pack(pack) -> list[tuple[str, str]]:
    return [(s.feature_id, s.direction) for s in sorted(pack.shap_top, key=lambda s: s.rank)]
