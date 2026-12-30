"""The Critic on the judges' seeded errors (jury.SEEDED): the same 50 clean explanations of the deliverable model and the same edits.

The edited text goes back into the structured explanation, and its tags and evidence ids stay as they were. An appended sentence is
a context sentence that cites the glossary entry of the top-1 feature. Detected = the Critic returns "revise" (the clean originals
give its false alarms). The symbolic rules run first, and the LLM review (the generator model, as in PeroX) runs on every
explanation that passes them, which is enough for the verdict. The review reads non-SHAP sentences only, so an edit to a SHAP
sentence (site_swap, drop_top1) cannot change its input and those explanations keep the review result of their clean original.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from perox.agents.critic import deterministic_checks, llm_review_all
from perox.agents.evidence import build_pack
from perox.agents.llm import LLMClient
from perox.agents.schemas import Explanation, ExplanationSentence
from perox.config import llm_config, project_root
from perox.eval.jury import SEEDED, JuryItem, build_items, seeded_items
from perox.runtime import SystemContext


def to_explanation(item: JuryItem) -> Explanation:
    e = Explanation.model_validate(item.meta["explanation"])
    n, fid = len(e.sentences), item.top3[0][0]
    if item.corruption == "clean":
        return e
    if item.corruption == "drop_top1":
        i = next(k for k, s in enumerate(e.sentences) if fid in s.feature_ids)
        del e.sentences[i]
    elif item.target_idx == n:
        e.sentences.append(ExplanationSentence(text=item.sentences[n], kind="context", feature_ids=[], directions=[],
                                               evidence_ids=[f"glossary:{fid}"]))
    else:
        e.sentences[item.target_idx].text = item.sentences[item.target_idx]
    assert [s.text for s in e.sentences] == item.sentences[:len(e.sentences)], item.item_id
    return e


KINDS = ("clean", *(k for k in SEEDED if k != "true_chemistry"))


def run(use_llm: bool = True, workers: int | None = None) -> dict:
    model = llm_config().model
    items = [i for i in seeded_items(build_items([model], evidence=_NoEvidence()), model) if i.corruption in KINDS]
    workers = workers or llm_config().concurrency
    ctx = SystemContext()
    packs = {f: build_pack(ctx.run_tools(f)) for f in sorted({it.formula for it in items})}
    llm = LLMClient() if use_llm else None

    def one(it: JuryItem) -> dict:
        e, pack = to_explanation(it), packs[it.formula]
        codes, err = sorted({i.code for i in deterministic_checks(e, pack)}), False
        review = []
        shap_edit = it.corruption in ("site_swap", "drop_top1")
        if shap_edit:
            clean = Explanation.model_validate(it.meta["explanation"])
            assert [s.text for s in clean.sentences if s.kind != "shap"] == [s.text for s in e.sentences if s.kind != "shap"], it.item_id
        if not codes and llm is not None and not shap_edit:
            found, _ = llm_review_all(e, pack, llm, temperature=0.0, seed=0)
            err = any(i.code == "CRITIC_LLM_ERROR" for i in found)
            review = [i.model_dump() for i in found if i.code != "CRITIC_LLM_ERROR"]
        return {"id": it.composition_key, "kind": it.corruption, "rules": bool(codes), "codes": codes, "review": review, "error": err, "shap_edit": shap_edit,
                "target_idx": it.target_idx, "review_hits_target": any(i["sentence_idx"] == it.target_idx for i in review)}

    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, items))
    clean = {r["id"]: r["review"] for r in rows if r["kind"] == "clean"}
    for r in rows:
        if r["shap_edit"] and not r["rules"]:
            r["review"] = clean[r["id"]]
    out = {"model": model, "llm_review": use_llm, "by_error": {}, "rows": rows}
    for k in KINDS:
        g = [r for r in rows if r["kind"] == k]
        out["by_error"][k] = {"n": len(g), "rules": sum(r["rules"] for r in g) / len(g),
                              "critic": sum(r["rules"] or bool(r["review"]) for r in g) / len(g), "llm_errors": sum(r["error"] for r in g)}
    return out


class _NoEvidence(dict):
    """The judges' evidence text is not used here."""
    def __missing__(self, key):
        return ""


def main() -> None:
    out = run()
    p = project_root() / "reports" / "system" / "critic_seeded.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in out["by_error"].items():
        print(f"{k:16s} n={v['n']:3d} rules={v['rules']:.0%} critic={v['critic']:.0%} errors={v['llm_errors']}")


if __name__ == "__main__":
    main()
