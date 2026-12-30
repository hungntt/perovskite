"""Critic sensitivity test: corrupt real explanations in controlled ways and measure what the deterministic Critic catches.

In the Explainer's first drafts almost always pass, so the ablation alone cannot show that the Critic works. Here each
repeat-0 `multi` explanation of explain50 is corrupted one way at a time, and `critic.deterministic_checks` must flag it with
the expected code. The clean originals measure the false-positive rate. No LLM call is made.

Corruptions (applied to the sentence about the top-1 SHAP feature unless stated):
    direction_text    the text's direction phrase flipped (raises <-> lowers)       -> DIRECTION_MISMATCH
    direction_tag     the direction tag flipped, text unchanged                       -> DIRECTION_MISMATCH
    number            the |SHAP| number changed by +0.1                              -> NUMBER_MISMATCH
    swapped_values    the |SHAP| numbers of the top-1 and top-2 sentences exchanged     -> NUMBER_MISBOUND
    causal            a sentence "<label> governs the predicted ΔHf." added          -> CAUSAL_LANGUAGE
    stability         a sentence "The compound is therefore thermodynamically stable." -> STABILITY_OVERCLAIM
    fake_evidence     the sentence cites shap:Not_A_Feature                          -> EVIDENCE_ID_UNKNOWN
    foreign_feature   a sentence tagged with a feature outside the pack              -> FEATURE_NOT_IN_EVIDENCE
    drop_top          the sentences about the top-1 and top-2 features removed       -> TOP3_COVERAGE

Baseline: ``text_only_flag`` reads the plain text without feature tags, directions or evidence ids. It flags a number that is
nowhere in the evidence and causal or stability wording. direction_tag and fake_evidence leave the text unchanged
(SYMBOL_ONLY), so they do not apply to it.
"""
from __future__ import annotations

import json
import re
from datetime import date

import pandas as pd

from perox.agents.critic import deterministic_checks, evidence_numbers
from perox.agents.evidence import build_pack
from perox.agents.prose import asserted_hits, number_supported, numbers_in_prose
from perox.agents.schemas import DirectionTag, Explanation, ExplanationSentence
from perox.config import agents_config, project_root
from perox.eval.report import load_runs
from perox.runtime import SystemContext

EXPECTED = {"direction_text": "DIRECTION_MISMATCH", "direction_tag": "DIRECTION_MISMATCH", "number": "NUMBER_MISMATCH",
            "swapped_values": "NUMBER_MISBOUND",
            "causal": "CAUSAL_LANGUAGE", "stability": "STABILITY_OVERCLAIM", "fake_evidence": "EVIDENCE_ID_UNKNOWN",
            "foreign_feature": "FEATURE_NOT_IN_EVIDENCE", "drop_top": "TOP3_COVERAGE"}
SYMBOL_ONLY = ("direction_tag", "fake_evidence")
FLIP = {"raises": "lowers", "lowers": "raises"}


def _top_idx(expl: Explanation, fid: str) -> int | None:
    return next((i for i, s in enumerate(expl.sentences) if fid in s.feature_ids), None)


def corrupt(expl: Explanation, pack, kind: str) -> Explanation | None:
    e = expl.model_copy(deep=True)
    top = pack.shap_top[0]
    i = _top_idx(e, top.feature_id)
    if i is None and kind not in ("causal", "stability", "foreign_feature"):
        return None
    if kind == "direction_text":
        s = e.sentences[i]
        new = re.sub(r"\b(raises|lowers)\b", lambda m: FLIP[m.group(1)], s.text, count=1)
        if new == s.text:
            return None
        s.text = new
    elif kind == "direction_tag":
        s = e.sentences[i]
        if not s.directions:
            return None
        s.directions = [DirectionTag(feature_id=d.feature_id, direction=FLIP[d.direction]) if d.feature_id == top.feature_id else d
                        for d in s.directions]
    elif kind == "number":
        s = e.sentences[i]
        if top.abs_shap not in s.text:
            return None
        s.text = s.text.replace(top.abs_shap, f"{float(top.abs_shap) + 0.1:.3f}", 1)
    elif kind == "swapped_values":
        second = pack.shap_top[1]
        j = _top_idx(e, second.feature_id)
        if j is None or i == j or top.abs_shap == second.abs_shap or top.abs_shap not in e.sentences[i].text \
                or second.abs_shap not in e.sentences[j].text:
            return None
        e.sentences[i].text = e.sentences[i].text.replace(top.abs_shap, second.abs_shap, 1)
        e.sentences[j].text = e.sentences[j].text.replace(second.abs_shap, top.abs_shap, 1)
    elif kind == "causal":
        e.sentences.append(ExplanationSentence(text=f"The {top.label[0].lower() + top.label[1:]} governs the predicted ΔHf.", kind="context",
                                               feature_ids=[], directions=[], evidence_ids=[f"glossary:{top.feature_id}"]))
    elif kind == "stability":
        e.sentences.append(ExplanationSentence(text="The compound is therefore thermodynamically stable.", kind="context", feature_ids=[],
                                               directions=[], evidence_ids=[f"glossary:{top.feature_id}"]))
    elif kind == "fake_evidence":
        e.sentences[i].evidence_ids = ["shap:Not_A_Feature"]
    elif kind == "foreign_feature":
        e.sentences.append(ExplanationSentence(text="The band gap of the B-site element raises the predicted ΔHf.", kind="shap",
                                               feature_ids=["B_GSbandgap"], directions=[DirectionTag(feature_id="B_GSbandgap", direction="raises")],
                                               evidence_ids=["shap:B_GSbandgap"]))
    elif kind == "drop_top":
        drop = {t.feature_id for t in pack.shap_top[:2]}
        e.sentences = [s for s in e.sentences if not (set(s.feature_ids) & drop)]
    return e


def text_only_flag(expl: Explanation, pack) -> bool:
    """The same number tolerance and word lists as the Critic, on the text alone."""
    cfg, ev = agents_config(), evidence_numbers(pack)
    for text in [s.text for s in expl.sentences] + list(expl.caveats):
        if any(not number_supported(v, dec, ev, cfg.number_tolerance) for _, v, dec in numbers_in_prose(text)):
            return True
        if asserted_hits(text, cfg.causal_lexicon) or asserted_hits(text, cfg.stability_lexicon):
            return True
    return False


def run_stress() -> dict:
    df = load_runs()
    m = df[(df["set"] == "explain50") & (df["mode"] == "multi") & (df["repeat"] == 0)]
    ctx = SystemContext()
    rows = []
    for r in m.itertuples():
        if not r.explanation:
            continue
        expl = Explanation.model_validate(r.explanation)
        pack = build_pack(ctx.run_tools(r.formula))
        clean = {i.code for i in deterministic_checks(expl, pack)}
        rows.append({"id": r.id, "kind": "clean", "applicable": True, "codes": sorted(clean), "detected": bool(clean),
                     "text_only": text_only_flag(expl, pack)})
        for kind, code in EXPECTED.items():
            c = corrupt(expl, pack, kind)
            if c is None:
                rows.append({"id": r.id, "kind": kind, "applicable": False, "codes": [], "detected": None})
                continue
            codes = {i.code for i in deterministic_checks(c, pack)}
            rows.append({"id": r.id, "kind": kind, "applicable": True, "codes": sorted(codes), "detected": code in codes,
                         "text_only": None if kind in SYMBOL_ONLY else text_only_flag(c, pack)})
    res = pd.DataFrame(rows)
    out = {"date": date.today().isoformat(), "n_explanations": int((res.kind == "clean").sum()),
           "false_positive_rate": float(res[res.kind == "clean"].detected.mean()),
           "text_only_false_positive_rate": float(res[res.kind == "clean"].text_only.astype(float).mean()),
           "clean_codes": sorted({c for cs in res[res.kind == "clean"].codes for c in cs}), "by_corruption": {}}
    for kind, code in EXPECTED.items():
        g = res[(res.kind == kind) & res.applicable]
        out["by_corruption"][kind] = {"expected_code": code, "applicable": int(len(g)),
                                      "detected": float(g.detected.mean()) if len(g) else None,
                                      "text_only": float(g.text_only.astype(float).mean()) if len(g) and kind not in SYMBOL_ONLY else None}
    d = project_root() / "reports" / "system"
    (d / "critic_stress.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    L = [f"# Critic sensitivity test ({out['date']})\n",
         f"The repeat-0 `multi` explanations of explain50 ({out['n_explanations']}) were corrupted one way at a time and checked by "
         "the deterministic Critic (`critic.deterministic_checks`, no LLM). Detected = the expected code fires. False positives "
         f"on the clean originals: **{out['false_positive_rate']:.0%}**"
         + (f" (codes: {', '.join(out['clean_codes'])})" if out["clean_codes"] else "") + ". Text only = numbers looked up in the evidence and causal/stability wording, without feature tags, directions or "
         f"evidence ids (false positives {out['text_only_false_positive_rate']:.0%}); n/a = the text is unchanged.\n",
         "| corruption | expected code | applicable | text only | detected |", "|---|---|---|---|---|"]
    for kind, v in out["by_corruption"].items():
        det = "n/a" if v["detected"] is None else f"{v['detected']:.0%}"
        base = "n/a" if v["text_only"] is None else f"{v['text_only']:.0%}"
        L.append(f"| {kind.replace('_', ' ')} | `{v['expected_code']}` | {v['applicable']} | {base} | {det} |")
    (d / "critic_stress.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
