"""Critic: deterministic checks first, then an LLM review of every sentence that is not a SHAP sentence against the evidence
(``llm_review_all``; the earlier review of context sentences against the glossary only is ``wide=False``).

Deterministic codes
    EVIDENCE_ID_UNKNOWN       an evidence id that is not in the pack (shap:/glossary:/descriptor:/dft:)
    FEATURE_NOT_IN_EVIDENCE   a feature tagged or named that is not among the SHAP items or descriptors of the pack
    DIRECTION_MISMATCH        a shap/descriptor sentence states (tag or text) a direction opposite to the instance SHAP sign, or a
                              global-trend clause ("across the dataset, larger values ...") contradicts the glossary's global trend
    TOP3_COVERAGE             fewer than 2 of the top-3 SHAP features named with the correct direction
    NUMBER_MISMATCH           a number that does not match an evidence value (within the tolerance or at its stated rounding)
    NUMBER_MISBOUND           a number that is in the evidence, but only as a value of features the sentence does not cite, tag or name
    CAUSAL_LANGUAGE           causal wording that is asserted (lexicon in configs/agents.yaml); "not physical causes" is a caveat
    STABILITY_OVERCLAIM       a stability claim. A caveat ("ΔHf is not thermodynamic stability") is not a claim, and it does not
                              excuse a claim made elsewhere in the explanation
    MISSING_OOD_WARNING       a warning flag of the prediction (far from training data, unseen element, very high uncertainty)
                              not echoed in the explanation
    CHEM_CONFLICT_UNFLAGGED   a top-3 attribution contradicts the chemists' expected trend and the text does not say so
LLM review code
    UNSUPPORTED_CONTEXT       a context, descriptor or DFT sentence that goes beyond the evidence
"""
from __future__ import annotations

import re

from perox.agents.evidence import EvidencePack, numbers_in
from perox.agents.llm import LLMClient, LLMError, as_messages, to_json
from perox.agents.prompts import load_prompt
from perox.agents.prose import (asserted_hits, contains_any, direction_for_mention, number_supported, numbers_in_prose,
                                trend_claims)
from perox.agents.schemas import CriticIssue, CriticJudgement, CriticReport, Explanation
from perox.config import agents_config
from perox.eval.faithfulness import score, sites_from_pack, top_from_pack
from perox.xai.chem_rules import text_flags_conflict
from perox.xai.glossary import load_glossary, to_feature_direction

DETERMINISTIC_CODES = ("EVIDENCE_ID_UNKNOWN", "FEATURE_NOT_IN_EVIDENCE", "DIRECTION_MISMATCH", "TOP3_COVERAGE", "NUMBER_MISMATCH",
                       "NUMBER_MISBOUND", "CAUSAL_LANGUAGE", "STABILITY_OVERCLAIM", "MISSING_OOD_WARNING", "CHEM_CONFLICT_UNFLAGGED")
LLM_CODES = ("UNSUPPORTED_CONTEXT",)
# descriptors named by a symbol or a plural that the glossary aliases do not cover: "t = 0.734, τ = 23.204", "the +3 oxidation states"
SYMBOLS = {"t_sf": re.compile(r"\bt\b(?=\s?(?:=|≈|is|of|\())"), "tau_sf": re.compile(r"τ|\btau\b"), "mu_sf": re.compile(r"[μµ]|\bmu\b"),
           "oxA_sf": re.compile(r"\boxidation states?\b", re.IGNORECASE)}
OOD_FLAGS = ("knn_far", "element_not_in_training", "uncertainty_very_high")


def evidence_numbers(pack: EvidencePack) -> list[tuple[float, int]]:
    return numbers_in(pack.to_prompt_json())


def number_owners(pack: EvidencePack) -> list[tuple[frozenset | None, list[tuple[float, int]]]]:
    """(features the numbers belong to, numbers) for every evidence entry; None = numbers of the whole prediction (ΔHf, DFT, ...).
    A descriptor belongs to its own name and to the glossary feature it is explained by."""
    out = [(frozenset({s.feature_id}), numbers_in(to_json(s))) for s in pack.shap_top]
    out += [(frozenset({d.name, d.glossary_feature_id}), numbers_in(to_json(d))) for d in pack.descriptors]
    out += [(frozenset({g.feature_id}), numbers_in(to_json(g))) for g in pack.glossary]
    whole = pack.model_dump(exclude={"shap_top", "descriptors", "glossary", "allowed_evidence_ids"})
    return out + [(None, numbers_in(to_json(whole)))]


def deterministic_checks(expl: Explanation, pack: EvidencePack) -> list[CriticIssue]:
    cfg = agents_config()
    gl = load_glossary()
    issues: list[CriticIssue] = []
    allowed = set(pack.allowed_evidence_ids)
    shap_dir = {s.feature_id: s.direction for s in pack.shap_top}
    # a descriptor counts under its own name (oxB_sf, mu_sf) and under the glossary feature it is explained by (oxA_sf, rB_sf)
    in_evidence = set(shap_dir) | {d.glossary_feature_id for d in pack.descriptors} | {d.name for d in pack.descriptors}
    ev_nums, owners, sites = evidence_numbers(pack), number_owners(pack), sites_from_pack(pack)

    trend = {g.feature_id: "raises" if g.model_global_trend.endswith(" up") else "lowers" for g in pack.glossary
             if g.model_global_trend and g.model_global_trend.endswith((" up", " down"))}

    def add(i, code, msg, caveat=-1):
        issues.append(CriticIssue(sentence_idx=i, code=code, message=msg, caveat_idx=caveat))

    texts = [(i, -1, s.text) for i, s in enumerate(expl.sentences)] + [(-1, j, c) for j, c in enumerate(expl.caveats)]
    for i, s in enumerate(expl.sentences):
        bad_ids = [e for e in s.evidence_ids if e not in allowed]
        if bad_ids:
            add(i, "EVIDENCE_ID_UNKNOWN", f"evidence ids not in the pack: {bad_ids}")
        hits = gl.find(s.text)
        named = {h.feature_id for h in hits}
        outside = sorted((set(s.feature_ids) | named) - in_evidence)
        if outside:
            add(i, "FEATURE_NOT_IN_EVIDENCE", f"features not among the SHAP items or descriptors: {outside}")
        if s.kind in ("shap", "descriptor"):
            for t in s.directions:
                if t.feature_id in shap_dir and t.direction != shap_dir[t.feature_id]:
                    add(i, "DIRECTION_MISMATCH", f"{t.feature_id} is tagged '{t.direction}' but its SHAP value {shap_dir[t.feature_id]} "
                                                 "the predicted ΔHf")
            for h in hits:
                if h.feature_id in shap_dir:
                    d = direction_for_mention(s.text, h.start, h.end)
                    if d is not None and d != shap_dir[h.feature_id] and h.feature_id in s.feature_ids:
                        add(i, "DIRECTION_MISMATCH", f"the text says '{h.alias}' {d} the predicted ΔHf; its SHAP value "
                                                     f"{shap_dir[h.feature_id]} it")
        for c in trend_claims(s.text):
            inside = [h for h in hits if c.start <= h.start < c.end]
            fid = inside[0].feature_id if len(inside) == 1 else (s.feature_ids[0] if not inside and len(set(s.feature_ids)) == 1 else None)
            if c.direction is None or fid not in trend:
                continue
            said = to_feature_direction(c.direction, inside[0].sign if inside else 1, "trend")
            if said != trend[fid]:
                add(i, "DIRECTION_MISMATCH", f"the text says that larger values of {fid} {said[:-1]} the predicted ΔHf across the dataset; "
                                             f"the glossary's global trend is that they {trend[fid][:-1]} it")
    for i, j, text in texts:
        for tok, v, dec in numbers_in_prose(text):
            if not number_supported(v, dec, ev_nums, cfg.number_tolerance):
                add(i, "NUMBER_MISMATCH", f"the number {tok} does not match any value in the evidence", j)
            elif i >= 0:
                s = expl.sentences[i]
                own = (set(s.feature_ids) | {t.feature_id for t in s.directions} | {e.split(":", 1)[1] for e in s.evidence_ids if ":" in e}
                       | {h.feature_id for h in gl.find(text)} | {h.feature_id for h in gl.find_bound(text, sites)}
                       | {f for f, sym in SYMBOLS.items() if sym.search(text)})
                if not any((o is None or o & own) and number_supported(v, dec, nums, cfg.number_tolerance) for o, nums in owners):
                    has = sorted({f for o, nums in owners if o and number_supported(v, dec, nums, cfg.number_tolerance) for f in o})
                    add(i, "NUMBER_MISBOUND", f"the number {tok} is a value of {has}, not of the features this sentence is about")
        causal = asserted_hits(text, cfg.causal_lexicon)
        if causal:
            add(i, "CAUSAL_LANGUAGE", f"causal wording {causal}: state only what contributes to the model's prediction", j)
        stab = asserted_hits(text, cfg.stability_lexicon)
        if stab:
            add(i, "STABILITY_OVERCLAIM", f"stability claim {stab}: ΔHf is not thermodynamic stability", j)
    whole = expl.prose() + " " + " ".join(expl.caveats)
    res = score(expl, top_from_pack(pack), gl, k=cfg.top_scored, need=cfg.min_top3_named, sites=sites_from_pack(pack))
    if not res.faithful:
        missing = [c.feature_id for c in res.credits if not c.credited]
        add(-1, "TOP3_COVERAGE", f"name at least {cfg.min_top3_named} of the top-{cfg.top_scored} SHAP features with their label and "
                                 f"correct direction in a 'shap' sentence; not credited: {missing}")
    for w in pack.warnings:
        if w.code in OOD_FLAGS and not contains_any(whole, cfg.ood_keywords.get(w.code, [])):
            add(-1, "MISSING_OOD_WARNING", f"the prediction carries the warning '{w.code}' ({w.text}); state it in the caveats")
    if pack.chem_conflicts and not text_flags_conflict(whole):
        add(-1, "CHEM_CONFLICT_UNFLAGGED", "say that the model's attribution differs from the usual chemical trend for: "
                                           + ", ".join(c.label for c in pack.chem_conflicts))
    return issues


def llm_review(expl: Explanation, pack: EvidencePack, llm: LLMClient, **call) -> tuple[list[CriticIssue], list]:
    """Check each context sentence against the glossary entries it cites. Returns (issues, call records)."""
    ctx = [(i, s) for i, s in enumerate(expl.sentences) if s.kind == "context"]
    if not ctx:
        return [], []
    gl = {g.evidence_id: g for g in pack.glossary}
    items = [{"sentence_idx": i, "sentence": s.text,
              "cited_glossary_entries": [gl[e].model_dump() for e in s.evidence_ids if e in gl]} for i, s in ctx]
    user = "Sentences to check (JSON):\n" + to_json({"composition": pack.composition, "items": items})
    try:
        out, rec = llm.complete_json(as_messages(load_prompt("critic_review"), user), CriticJudgement, purpose="critic_review", **call)
    except LLMError as e:
        return [CriticIssue(sentence_idx=-1, code="CRITIC_LLM_ERROR", message=str(e)[:200])], []
    valid = {i for i, _ in ctx}
    issues = [CriticIssue(sentence_idx=j.sentence_idx, code="UNSUPPORTED_CONTEXT", message=j.reason)
              for j in out.judgements if not j.supported and j.sentence_idx in valid]
    return issues, [rec]


def llm_review_all(expl: Explanation, pack: EvidencePack, llm: LLMClient, **call) -> tuple[list[CriticIssue], list]:
    """Wider review: every sentence that is not a SHAP sentence, against the values and entries it can rest on."""
    items = [(i, s) for i, s in enumerate(expl.sentences) if s.kind != "shap"]
    if not items:
        return [], []
    ev = pack.model_dump(include={"composition", "reported_order", "how_order_was_chosen", "prediction_kind", "predicted_dhf",
                                  "uncertainty_level", "uncertainty_note", "other_orders", "model_average_dhf", "shap_top", "descriptors",
                                  "glossary", "dft_reference", "warnings"})
    user = "Evidence (JSON):\n" + to_json(ev) + "\n\nSentences to check (JSON):\n" + to_json(
        [{"sentence_idx": i, "sentence": s.text} for i, s in items])
    try:
        out, rec = llm.complete_json(as_messages(load_prompt("critic_review_all"), user), CriticJudgement, purpose="critic_review_all",
                                     **call)
    except LLMError as e:
        return [CriticIssue(sentence_idx=-1, code="CRITIC_LLM_ERROR", message=str(e)[:200])], []
    valid = {i for i, _ in items}
    return [CriticIssue(sentence_idx=j.sentence_idx, code="UNSUPPORTED_CONTEXT", message=j.reason)
            for j in out.judgements if not j.supported and j.sentence_idx in valid], [rec]


def review(expl: Explanation, pack: EvidencePack, llm: LLMClient | None, use_llm: bool = True, wide: bool = True,
           **call) -> tuple[CriticReport, list]:
    issues = deterministic_checks(expl, pack)
    recs = []
    if use_llm and llm is not None:
        more, recs = (llm_review_all if wide else llm_review)(expl, pack, llm, **call)
        issues += [m for m in more if m.code != "CRITIC_LLM_ERROR"]
    return CriticReport(verdict="pass" if not issues else "revise", issues=issues), recs
