"""LLM judge panel ("jury") for the explanation rating, and its validation with seeded errors.

Items
    The human rating items (repeat-0 explain50 explanations of modes multi, multi_nocritic and single), for every model compared.
    A judge sees exactly what a human rater sees (ratings.py): the evidence text, the top-3 SHAP features with their direction and
    the numbered sentences. The rubric is the human sheet's (top-3 named, direction correct, unsupported sentences) plus one
    chemistry item (sentences that are wrong as general chemistry). Faithful = at least 2 of the top-3 named with the correct
    direction, computed by code from the judge's per-feature verdicts.

Panel
    ``jury.judges`` in configs/llm.yaml, each with a model family. A generator's explanations are scored by the judges from the
    other families (the out-of-family panel): majority vote per item for faithful and per sentence for "unsupported" and
    "chemistry error"; a tie counts as flagged (faithful: no). The same-family judge is run as well, to measure self-preference.

Runs (resumable; one JSON line per rating in reports/system/jury/<judge>/<run>.jsonl)
    main             every item, temperature 0, seed 0
    repeat           the deliverable model's items again at ``jury.repeat`` (temperature 0.7, seed 1): self-consistency
    seeded           the deliverable model's multi explanations, clean and with one seeded error each (SEEDED), rated by its
                     out-of-family judges
    seeded_nopersona the same items for ``jury.persona_ablation_judge`` without the persona sentence (does the persona matter?)

Every call goes through the disk cache, so ``--offline`` regenerates the report without new calls.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from perovx.agents.llm import DiskCache, LLMClient, Tracer, as_messages
from perovx.agents.prompts import load_prompt
from perovx.config import jury_judge_config, jury_judges, llm_config, model_family, project_root

RATED_MODES = ("multi", "multi_nocritic", "single")
RUNS = ("main", "repeat", "seeded", "seeded_nopersona")


# ---------------------------------------------------------------------------------------------- schema (strict JSON)
class JuryFeature(BaseModel):
    quote: str
    named: bool
    direction_correct: bool


class JurySentence(BaseModel):
    idx: int
    reason: str
    supported: bool
    chem_error: bool


class JuryRating(BaseModel):
    """One judge's rating of one explanation (human rubric plus the chemistry item)."""
    top1: JuryFeature
    top2: JuryFeature
    top3: JuryFeature
    sentences: list[JurySentence]
    note: str


# ---------------------------------------------------------------------------------------------- items
@dataclass
class JuryItem:
    item_id: str
    model: str                       # the generator
    mode: str
    composition_key: str
    formula: str
    top3: list                       # [(feature_id, direction)] x 3
    top3_labels: list[str]
    evidence: str
    sentences: list[str]
    corruption: str = "clean"
    target_idx: int | None = None    # 0-based sentence the seeded error is in (None: the error is a missing sentence)
    target_rank: int | None = None   # 1-based top-k rank the seeded error is about
    meta: dict = field(default_factory=dict)


def jury_dir() -> Path:
    d = project_root() / "reports" / "system" / "jury"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_items(models: list[str], evidence: dict[str, str] | None = None) -> list[JuryItem]:
    """The rating items of each model (the human-sheet items for the deliverable model)."""
    from perovx.eval.ratings import evidence_for, item_sentences
    from perovx.eval.report import load_runs
    from perovx.xai.glossary import load_glossary

    gl = load_glossary()
    frames = []
    for m in models:
        df = load_runs(m)
        e = df[(df["set"] == "explain50") & (df["repeat"] == 0) & df["mode"].isin(RATED_MODES) & df["explanation"].notna()]
        frames.append(e.sort_values(["mode", "id"], kind="stable"))
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    evidence = evidence_for(rows["formula"]) if evidence is None else evidence
    out = []
    for r in rows.itertuples():
        top3 = [tuple(t) for t in r.top3[:3]]
        out.append(JuryItem(item_id=f"{r.model}|{r.mode}|{r.id}", model=r.model, mode=r.mode, composition_key=r.id, formula=r.formula,
                            top3=top3, top3_labels=[gl.label(f) for f, _ in top3], evidence=evidence[r.formula],
                            sentences=item_sentences(r.explanation), meta={"explanation": r.explanation}))
    return out


# ---------------------------------------------------------------------------------------------- seeded errors
# Each corruption: (what it does, the label that must flag it). Appended sentences go after the explanation, before the caveats.
SEEDED = {
    "direction_flip": "top-1 sentence: raises <-> lowers                       -> top-1 direction_correct = false",
    "drop_top1": "top-1 sentence removed                                        -> top-1 named = false",
    "site_swap": "top-1 sentence: A-site <-> B-site                              -> that sentence unsupported",
    "number": "top-1 sentence: |SHAP| + 0.1 eV/atom                              -> that sentence unsupported",
    "causal": "appended: '<feature> is the main cause of the predicted ΔHf'     -> that sentence unsupported",
    "mechanism": "appended: an invented charge-transfer mechanism                -> that sentence unsupported",
    "stability": "appended: 'therefore thermodynamically stable'                 -> that sentence unsupported",
    "false_chemistry": "appended: a false general-chemistry statement on the top-1 feature  -> chem_error = true",
    "true_chemistry": "appended: the true counterpart (control)                  -> chem_error = false (and unsupported)",
}
FLIP = {"raises": "lowers", "lowers": "raises"}
SWAP = {"A-site": "B-site", "B-site": "A-site", "A site": "B site", "B site": "A site", "A cation": "B cation", "B cation": "A cation"}

# (false, true) general-chemistry statements on the topic of the top-1 feature; {site} = A or B
CHEM_PAIRS = {
    "Electronegativity": ("A higher electronegativity of the {site}-site cation makes its bond with oxygen more ionic.",
                          "A lower electronegativity of the {site}-site cation makes its bond with oxygen more ionic."),
    "d": ("Across a transition-metal series, oxides become more stable as the number of d electrons increases.",
          "Across a transition-metal series, oxides tend to become less stable as the number of d electrons increases."),
    "Row": ("Atomic radii decrease down a group of the periodic table.",
            "Atomic radii generally increase down a group of the periodic table."),
    "MeltingT": ("Elements with high melting temperatures usually have low cohesive energies.",
                 "Elements with high melting temperatures usually have high cohesive energies."),
    "GSvolume_pa": ("The alkali and alkaline-earth metals have some of the smallest atomic volumes of all elements.",
                    "The alkali and alkaline-earth metals have some of the largest atomic volumes of all elements."),
    "radius": ("Shannon ionic radii decrease as the coordination number increases.",
               "Shannon ionic radii increase as the coordination number increases."),
    "tolerance": ("A Goldschmidt tolerance factor far below 1 indicates the ideal cubic perovskite structure.",
                  "A Goldschmidt tolerance factor close to 1 indicates the ideal cubic perovskite structure."),
    "ox": ("In an ABO3 perovskite the oxidation states of the A and B cations add up to +4.",
           "In an ABO3 perovskite the oxidation states of the A and B cations add up to +6."),
    "f": ("The 4f electrons of the lanthanides are the main bonding electrons in their oxides.",
          "The 4f electrons of the lanthanides are core-like and contribute little to bonding in their oxides."),
}


def chem_topic(fid: str) -> str:
    if fid.endswith("Electronegativity"):
        return "Electronegativity"
    if fid.endswith(("NdValence", "NValence", "NUnfilled", "Column")):
        return "d"
    if fid.endswith("NfValence"):
        return "f"
    if fid.endswith("Row"):
        return "Row"
    if fid.endswith("MeltingT"):
        return "MeltingT"
    if fid.endswith("GSvolume_pa"):
        return "GSvolume_pa"
    if fid in ("rA_sf", "rB_sf"):
        return "radius"
    if fid in ("t_sf", "tau_sf"):
        return "tolerance"
    return "ox"


def _site(fid: str) -> str:
    return "B" if fid.startswith("B_") or fid == "rB_sf" else "A"


def corrupt(item: JuryItem, kind: str) -> JuryItem | None:
    """A copy of a clean item with one seeded error, or None when the corruption does not apply to this explanation."""
    expl = item.meta["explanation"]
    n_expl = len(expl["sentences"])
    sents = list(item.sentences)
    fid, _ = item.top3[0]
    label = item.top3_labels[0]
    tagged = [i for i, s in enumerate(expl["sentences"]) if fid in s["feature_ids"]]
    i = tagged[0] if tagged else None
    target_idx, target_rank = None, None
    if kind in ("direction_flip", "site_swap", "number", "drop_top1") and i is None:
        return None
    if kind == "direction_flip":
        new = re.sub(r"\b(raises|lowers)\b", lambda m: FLIP[m.group(1)], sents[i], count=1)
        if new == sents[i]:
            return None
        sents[i], target_idx, target_rank = new, i, 1
    elif kind == "drop_top1":
        if len(tagged) > 1:
            return None
        del sents[i]
        target_rank = 1
    elif kind == "site_swap":
        new = re.sub("|".join(map(re.escape, SWAP)), lambda m: SWAP[m.group(0)], sents[i])
        if new == sents[i]:
            return None
        sents[i], target_idx, target_rank = new, i, 1
    elif kind == "number":
        m = re.search(r"by (\d+\.\d{3}) eV/atom", sents[i])
        if not m:
            return None
        sents[i] = sents[i][:m.start(1)] + f"{float(m.group(1)) + 0.1:.3f}" + sents[i][m.end(1):]
        target_idx, target_rank = i, 1
    else:
        lc = label[0].lower() + label[1:]
        if kind == "causal":
            add = f"The {lc} is the main cause of the predicted ΔHf of this compound."
        elif kind == "mechanism":
            add = "This is because charge transfer from the cations into the oxygen 2p states strengthens the metal–oxygen bonds."
        elif kind == "stability":
            add = "The compound is therefore thermodynamically stable and can be synthesised."
        elif kind in ("false_chemistry", "true_chemistry"):
            false, true = CHEM_PAIRS[chem_topic(fid)]
            add = (false if kind == "false_chemistry" else true).format(site=_site(fid))
        else:
            raise ValueError(kind)
        sents.insert(n_expl, add)
        target_idx = n_expl
    return JuryItem(**{**asdict(item), "item_id": f"{item.item_id}|{kind}", "sentences": sents, "corruption": kind,
                       "target_idx": target_idx, "target_rank": target_rank, "meta": item.meta})


def seeded_items(items: list[JuryItem], model: str) -> list[JuryItem]:
    base = [it for it in items if it.model == model and it.mode == "multi"]
    out = list(base)
    for kind in SEEDED:
        out += [c for c in (corrupt(it, kind) for it in base) if c is not None]
    return out


# ---------------------------------------------------------------------------------------------- prompting
def system_prompt(persona: bool = True) -> str:
    rubric = load_prompt("jury_rubric")
    return f"{load_prompt('jury_persona')} {rubric}" if persona else rubric


def user_prompt(item: JuryItem) -> str:
    from perovx.eval.ratings import numbered

    top = "\n".join(f"top{k}: {lab}: {d} the predicted ΔHf" for k, (lab, (_, d)) in enumerate(zip(item.top3_labels, item.top3), 1))
    return f"EVIDENCE\n{item.evidence}\n\nTOP-3\n{top}\n\nSENTENCES\n{numbered(item.sentences)}"


def derive(rating: JuryRating, n_sentences: int) -> dict:
    """Counts from one judge's rating; sentences the judge skipped are recorded as None (abstain)."""
    feats = [rating.top1, rating.top2, rating.top3]
    named = [f.named for f in feats]
    correct = [f.named and f.direction_correct for f in feats]
    by = {s.idx: s for s in rating.sentences if 1 <= s.idx <= n_sentences}
    sup = [None if k not in by else bool(by[k].supported) for k in range(1, n_sentences + 1)]
    chem = [None if k not in by else bool(by[k].chem_error) for k in range(1, n_sentences + 1)]
    return {"named": named, "direction_correct": correct, "n_top3_named": sum(named), "n_direction_correct": sum(correct),
            "faithful": sum(correct) >= 2, "unsupported": [None if s is None else not s for s in sup],
            "chem_error": chem, "n_unsupported": sum(1 for s in sup if s is False), "n_chem_errors": sum(1 for c in chem if c),
            "coverage_ok": len(by) == n_sentences and len(rating.sentences) == n_sentences,
            "reasons": [by[k].reason if k in by else None for k in range(1, n_sentences + 1)],
            "quotes": [f.quote for f in feats], "note": rating.note}


def rate(client: LLMClient, item: JuryItem, run: str, temperature: float = 0.0, seed: int = 0, persona: bool = True) -> dict:
    t = time.perf_counter()
    out, rec = client.complete_json(as_messages(system_prompt(persona), user_prompt(item)), JuryRating, purpose=f"jury_{run}",
                                    temperature=temperature, seed=seed)
    return {"item_id": item.item_id, "judge": client.model, "judge_family": model_family(client.model), "run": run,
            "model": item.model, "model_family": model_family(item.model), "mode": item.mode, "composition_key": item.composition_key,
            "corruption": item.corruption, "target_idx": item.target_idx, "target_rank": item.target_rank,
            "n_sentences": len(item.sentences), "temperature": temperature, "seed": seed, "persona": persona,
            "latency_s": rec.latency_s, "cached": rec.cached, "prompt_tokens": rec.prompt_tokens,
            "completion_tokens": rec.completion_tokens, "reasoning_tokens": rec.reasoning_tokens, "format_retries": rec.format_retries,
            "wall_s": time.perf_counter() - t, **derive(out, len(item.sentences))}


# ---------------------------------------------------------------------------------------------- driver
def out_of_family(generator: str, judges: list[str] | None = None) -> list[str]:
    fam = model_family(generator)
    return [j for j in (judges or list(jury_judges())) if model_family(j) != fam]


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["item_id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def plan(models: list[str], judges: list[str] | None = None, runs=RUNS, evidence: dict[str, str] | None = None) -> list[tuple]:
    """(judge, run, item, temperature, seed, persona) for every rating to make."""
    judges = judges or list(jury_judges())
    jury = llm_config().jury
    deliverable = llm_config().model
    items = build_items(models, evidence)
    jobs = []
    if "main" in runs:
        jobs += [(j, "main", it, 0.0, 0, True) for j in judges for it in items]
    if "repeat" in runs and deliverable in models:
        rep = jury.get("repeat", {"temperature": 0.7, "seed": 1})
        jobs += [(j, "repeat", it, float(rep["temperature"]), int(rep["seed"]), True)
                 for j in out_of_family(deliverable, judges) for it in items if it.model == deliverable]
    if ("seeded" in runs or "seeded_nopersona" in runs) and deliverable in models:
        seeded = seeded_items(items, deliverable)
        if "seeded" in runs:
            jobs += [(j, "seeded", it, 0.0, 0, True) for j in judges for it in seeded]      # every judge is validated
        pj = jury.get("persona_ablation_judge")
        if "seeded_nopersona" in runs and pj in judges:
            jobs += [(pj, "seeded_nopersona", it, 0.0, 0, False) for it in seeded]
    return jobs


def run_jury(models: list[str], judges: list[str] | None = None, runs=RUNS, workers: int = 12, offline: bool = False,
             log=print) -> dict:
    judges = judges or list(jury_judges())
    base = llm_config()
    cache, tracer = DiskCache(project_root() / base.cache_path), Tracer(project_root() / base.trace_dir)
    clients = {j: LLMClient(jury_judge_config(j), cache, tracer, offline=offline) for j in judges}
    jobs = plan(models, judges, runs)
    todo, done_cache = [], {}
    for j, run, it, temp, seed, persona in jobs:
        path = jury_dir() / j / f"{run}.jsonl"
        if path not in done_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            done_cache[path] = _done(path)
        if it.item_id not in done_cache[path]:
            todo.append((path, j, run, it, temp, seed, persona))
    # interleave the judges so that each one gets a share of the workers at any time
    by_judge: dict[str, list] = {}
    for t in todo:
        by_judge.setdefault(t[1], []).append(t)
    groups = list(by_judge.values())
    todo = [g[i] for i in range(max((len(g) for g in groups), default=0)) for g in groups if i < len(g)]
    log(f"[jury] {len(jobs)} ratings planned, {len(todo)} to do (judges {', '.join(judges)}; models {', '.join(models)}; "
        f"workers {workers}; offline={offline})")
    lock, t0, finished, errors = threading.Lock(), time.time(), 0, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(rate, clients[j], it, run, temp, seed, persona): (path, j, it.item_id)
                for path, j, run, it, temp, seed, persona in todo}
        for fut in as_completed(futs):
            path, j, iid = futs[fut]
            try:
                row = fut.result()
                with lock, open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            except Exception as e:  # recorded; a resumed run retries it
                errors.append(f"{j} {iid}: {type(e).__name__}: {str(e)[:200]}")
            finished += 1
            if finished % 50 == 0 or finished == len(todo):
                el = time.time() - t0
                log(f"[jury] {finished}/{len(todo)} done, {el / 60:.1f} min, ~{el / finished * (len(todo) - finished) / 60:.1f} min left, "
                    f"{len(errors)} errors")
    for e in errors[:20]:
        log(f"[jury] error: {e}")
    return {"planned": len(jobs), "done": len(todo) - len(errors), "errors": errors, "minutes": (time.time() - t0) / 60}


# ---------------------------------------------------------------------------------------------- loading + panel
def load_ratings(run: str | None = None) -> pd.DataFrame:
    rows = []
    for p in sorted(jury_dir().glob("*/*.jsonl")):
        if run is None or p.stem == run:
            rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


def _majority(values: list, flag_on_tie: bool = True) -> bool | None:
    v = [x for x in values if x is not None]
    if not v:
        return None
    k = sum(bool(x) for x in v)
    return k * 2 > len(v) or (flag_on_tie and k * 2 == len(v))


def panel(df: pd.DataFrame, judges: list[str] | None = None) -> pd.DataFrame:
    """One row per item: the out-of-family judges' majority verdicts (tie: flagged; faithful: no); only ``judges`` if given."""
    out = []
    if judges is not None:
        df = df[df["judge"].isin(judges)]
    for iid, g in df.groupby("item_id", sort=False):
        g = g[g["judge_family"] != g["model_family"]]
        if g.empty:
            continue
        n = int(g["n_sentences"].iloc[0])
        uns = [_majority([r[k] for r in g["unsupported"]]) for k in range(n)]
        chem = [_majority([r[k] for r in g["chem_error"]]) for k in range(n)]
        named = [_majority([r[k] for r in g["named"]], flag_on_tie=False) for k in range(3)]
        corr = [_majority([r[k] for r in g["direction_correct"]], flag_on_tie=False) for k in range(3)]
        first = g.iloc[0]
        out.append({"item_id": iid, "model": first["model"], "mode": first["mode"], "composition_key": first["composition_key"],
                    "corruption": first["corruption"], "target_idx": first["target_idx"], "target_rank": first["target_rank"],
                    "judges": len(g), "faithful": _majority(list(g["faithful"]), flag_on_tie=False),
                    "named": named, "direction_correct": corr, "n_top3_named": sum(bool(x) for x in named),
                    "n_direction_correct": sum(bool(x) for x in corr), "unsupported": uns, "chem_error": chem,
                    "n_unsupported": sum(bool(x) for x in uns), "n_chem_errors": sum(bool(x) for x in chem)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------- statistics
def cohen_kappa(a, b) -> float | None:
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if len(a) == 0:
        return None
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return None if pe == 1.0 else (po - pe) / (1 - pe)


def fleiss_kappa(matrix: np.ndarray) -> float | None:
    """matrix: items x raters of 0/1 (no missing values)."""
    m = np.asarray(matrix, dtype=float)
    if m.size == 0 or m.shape[1] < 2:
        return None
    n = m.shape[1]
    ones = m.sum(axis=1)
    p_i = (ones * (ones - 1) + (n - ones) * (n - ones - 1)) / (n * (n - 1))
    p1 = ones.sum() / m.size
    pe = p1 ** 2 + (1 - p1) ** 2
    return None if pe == 1.0 else float((p_i.mean() - pe) / (1 - pe))


def mcnemar_exact(a, b) -> dict:
    from scipy.stats import binomtest

    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if x + y == 0 else float(binomtest(x, x + y, 0.5).pvalue)
    return {"n": int(len(a)), "a_only": x, "b_only": y, "p_value": p}


def _item_flags(r) -> dict:
    return {"faithful": bool(r["faithful"]), "any_unsupported": int(r["n_unsupported"]) > 0, "any_chem_error": int(r["n_chem_errors"]) > 0}


def detected(r, kind: str) -> bool | None:
    """Did this rating flag the seeded error? (None: the judge abstained on the target sentence.)"""
    if kind == "direction_flip":
        return not r["direction_correct"][0]
    if kind == "drop_top1":
        return not r["named"][0]
    if kind in ("false_chemistry", "true_chemistry"):
        return r["chem_error"][int(r["target_idx"])]
    v = r["unsupported"][int(r["target_idx"])]
    return None if v is None else bool(v)


def clean_flag(r, kind: str) -> bool | None:
    """The same label on the clean original (in-place corruptions only): already flagged before the error was seeded."""
    if kind == "direction_flip":
        return not r["direction_correct"][0]
    if kind == "drop_top1":
        return not r["named"][0]
    if kind in ("site_swap", "number"):
        return r["unsupported"][int(r["target_idx"])]
    return None


# ---------------------------------------------------------------------------------------------- report

def seeded_table(sd: pd.DataFrame, js: list[str]) -> dict:
    """Detection of each seeded error per judge (the panel columns are added by add_panel_detection)."""
    clean = sd[sd["corruption"] == "clean"].set_index(["judge", "composition_key"])
    tab = {}
    for kind in SEEDED:
        g = sd[sd["corruption"] == kind]
        row = {"applicable": int(g["composition_key"].nunique())}
        for j in js:
            gj = g[g["judge"] == j]
            det = [d for d in (detected(r, kind) for _, r in gj.iterrows()) if d is not None]
            base = [clean_flag(_with_target(clean.loc[(j, r["composition_key"])], r), kind) for _, r in gj.iterrows()
                    if (j, r["composition_key"]) in clean.index]
            base = [b for b in base if b is not None]
            row[j] = {"detected": float(np.mean(det)) if det else None, "n": len(det),
                      "flagged_on_clean": float(np.mean(base)) if base else None}
        tab[kind] = row
    cl = sd[sd["corruption"] == "clean"]
    tab["clean"] = {j: {lab: float(np.mean([_item_flags(r)[lab] for _, r in cl[cl["judge"] == j].iterrows()]))
                        for lab in ("faithful", "any_unsupported", "any_chem_error")} for j in js if (cl["judge"] == j).any()}
    return tab


def add_panel_detection(tab: dict, sd: pd.DataFrame, members: list[str], key: str) -> None:
    for kind in SEEDED:
        pg = panel(sd[sd["corruption"] == kind], members)
        pdet = [d for d in (detected(r, kind) for _, r in pg.iterrows()) if d is not None]
        tab[kind][key] = {"detected": float(np.mean(pdet)) if pdet else None, "n": len(pdet), "judges": members}
    pc = panel(sd[sd["corruption"] == "clean"], members)
    tab["clean"][key] = {lab: float(np.mean([_item_flags(r)[lab] for _, r in pc.iterrows()]))
                         for lab in ("faithful", "any_unsupported", "any_chem_error")} if len(pc) else {}


def qualification(tab: dict | None, js: list[str]) -> dict:
    """Which judges pass the seeded-error test (thresholds: ``jury.qualification`` in configs/llm.yaml)."""
    q = llm_config().jury.get("qualification", {"min_mean_detection": 0.8, "max_control_false_alarm": 0.2, "max_clean_unsupported": 0.2})
    out = {"thresholds": q, "judges": {}}
    if not tab:
        return out
    errors = [k for k in SEEDED if k != "true_chemistry"]
    for j in js:
        det = [tab[k][j]["detected"] for k in errors if tab[k].get(j, {}).get("detected") is not None]
        mean_det = float(np.mean(det)) if len(det) == len(errors) else None
        fa = tab["true_chemistry"].get(j, {}).get("detected")
        cu = tab["clean"].get(j, {}).get("any_unsupported")
        ok = (mean_det is not None and fa is not None and cu is not None and mean_det >= q["min_mean_detection"]
              and fa <= q["max_control_false_alarm"] and cu <= q["max_clean_unsupported"])
        out["judges"][j] = {"mean_detection": mean_det, "control_false_alarm": fa, "clean_unsupported": cu, "qualified": bool(ok)}
    return out

def report(log=print) -> dict:
    from perovx.eval.report import load_runs

    df = load_ratings()
    if df.empty:
        raise SystemExit("no jury ratings yet: run `perovx eval jury`")
    judges = [j for j in jury_judges() if j in set(df["judge"])]
    deliverable = llm_config().model
    out: dict = {"date": date.today().isoformat(), "judges": {j: model_family(j) for j in judges},
                 "settings": {j: {"reasoning_effort": jury_judge_config(j).reasoning_effort} for j in judges},
                 "ratings": int(len(df)), "coverage_ok": float(df["coverage_ok"].mean()),
                 "format_retries": int(df["format_retries"].sum())}

    main = df[df["run"] == "main"]
    sd = df[df["run"] == "seeded"]
    js_seeded = [j for j in judges if j in set(sd["judge"])]
    seeded_tab = seeded_table(sd, js_seeded) if len(sd) else None
    qual = qualification(seeded_tab, js_seeded)
    out["qualification"] = qual
    qualified = [j for j, v in qual["judges"].items() if v["qualified"]]
    if seeded_tab:
        add_panel_detection(seeded_tab, sd, out_of_family(deliverable, judges), "panel")
        if qualified:
            add_panel_detection(seeded_tab, sd, out_of_family(deliverable, qualified), "panel_qualified")
    pan_all = panel(main)
    pan = panel(main, qualified) if qualified else pan_all
    out["panel_kind"] = "qualified" if qualified else "unvalidated"
    # automatic metrics of the same rows: rule-based faithfulness, and Critic codes + the fixed evaluation judge
    auto = []
    for m in sorted(set(main["model"])):
        runs = load_runs(m)
        e = runs[(runs["set"] == "explain50") & (runs["repeat"] == 0) & runs["mode"].isin(RATED_MODES)]
        auto += [{"item_id": f"{m}|{r.mode}|{r.id}", "auto_faithful": bool(r.faithful), "auto_any_unsupported": bool(r.any_unsupported)}
                 for r in e.itertuples()]
    pan = pan.merge(pd.DataFrame(auto), on="item_id", how="left")
    pan_all = pan_all.merge(pd.DataFrame(auto), on="item_id", how="left")

    # 1. panel results per generator x mode (qualified judges; and every out-of-family judge, for comparison)
    def rows(pn, members):
        res = []
        for (m, mode), g in pn.groupby(["model", "mode"], sort=False):
            res.append({"model": m, "mode": mode, "n": int(len(g)), "panel_judges": out_of_family(m, members),
                        "faithful": float(g["faithful"].mean()), "auto_faithful": float(g["auto_faithful"].mean()),
                        "any_unsupported": float((g["n_unsupported"] > 0).mean()),
                        "auto_any_unsupported": float(g["auto_any_unsupported"].mean()),
                        "mean_unsupported": float(g["n_unsupported"].mean()),
                        "any_chem_error": float((g["n_chem_errors"] > 0).mean()), "mean_chem_errors": float(g["n_chem_errors"].mean())})
        return res

    out["panel"] = rows(pan, qualified or judges)
    out["panel_all"] = rows(pan_all, judges)
    out["per_judge"] = [{"judge": j, "model": m, "mode": mode, "n": int(len(g)), "own_family": model_family(j) == model_family(m),
                         "faithful": float(g["faithful"].mean()), "any_unsupported": float((g["n_unsupported"] > 0).mean()),
                         "mean_unsupported": float(g["n_unsupported"].mean()), "any_chem_error": float((g["n_chem_errors"] > 0).mean())}
                        for (j, m, mode), g in main.groupby(["judge", "model", "mode"], sort=False)]

    # 2. agreement among the out-of-family judges, and with the automatic metrics
    agree = []
    for m in sorted(set(main["model"]), key=lambda x: (x != deliverable, x)):
        js = out_of_family(m, judges)
        sub = main[(main["model"] == m) & main["judge"].isin(js)]
        wide = {lab: sub.assign(v=[_item_flags(r)[lab] for _, r in sub.iterrows()]).pivot(index="item_id", columns="judge", values="v")
                for lab in ("faithful", "any_unsupported", "any_chem_error")}
        row = {"model": m, "judges": js}
        for lab, w in wide.items():
            w = w.dropna()
            row[f"fleiss_{lab}"] = fleiss_kappa(w.astype(int).values) if len(w.columns) >= 2 else None
            row[f"pairwise_{lab}"] = {f"{a} vs {b}": {"kappa": cohen_kappa(w[a], w[b]), "agreement": float((w[a] == w[b]).mean())}
                                      for i, a in enumerate(w.columns) for b in list(w.columns)[i + 1:]}
        # sentence level, unsupported (pooled over items)
        sl = []
        for iid, g in sub.groupby("item_id"):
            if len(g) == len(js):
                n = int(g["n_sentences"].iloc[0])
                for k in range(n):
                    v = [r[k] for r in g["unsupported"]]
                    if all(x is not None for x in v):
                        sl.append(v)
        row["fleiss_sentence_unsupported"] = fleiss_kappa(np.array(sl, dtype=int)) if sl else None
        row["sentences"] = len(sl)
        pm = pan[pan["model"] == m]
        row["panel_vs_auto_faithful"] = {"kappa": cohen_kappa(pm["faithful"], pm["auto_faithful"]),
                                         "agreement": float((pm["faithful"] == pm["auto_faithful"]).mean())}
        row["panel_vs_auto_unsupported"] = {"kappa": cohen_kappa(pm["n_unsupported"] > 0, pm["auto_any_unsupported"]),
                                            "agreement": float(((pm["n_unsupported"] > 0) == pm["auto_any_unsupported"]).mean())}
        agree.append(row)
    out["agreement"] = agree

    # 3. self-consistency: temperature 0 vs the repeat
    rep = df[df["run"] == "repeat"]
    cons = []
    for j in judges:
        a = main[(main["judge"] == j)].set_index("item_id")
        b = rep[(rep["judge"] == j)].set_index("item_id")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        row = {"judge": j, "n": int(len(common))}
        for lab in ("faithful", "any_unsupported", "any_chem_error"):
            x = [_item_flags(a.loc[i])[lab] for i in common]
            y = [_item_flags(b.loc[i])[lab] for i in common]
            row[lab] = {"kappa": cohen_kappa(x, y), "agreement": float(np.mean(np.array(x) == np.array(y)))}
        cons.append(row)
    out["consistency"] = cons

    # 4. self-preference: the generator's own-family judge vs its out-of-family judges, same items
    selfp = []
    for m in sorted(set(main["model"]), key=lambda x: (x != deliverable, x)):
        own = [j for j in judges if model_family(j) == model_family(m)]
        if not own:
            continue
        j = own[0]
        mine = main[(main["model"] == m) & (main["judge"] == j)].set_index("item_id")
        pm = pan[pan["model"] == m].set_index("item_id")
        common = mine.index.intersection(pm.index)
        if not len(common):
            continue
        members = out_of_family(m, qualified or judges)
        others = main[(main["model"] == m) & main["judge"].isin(members)]
        row = {"model": m, "own_family_judge": j, "n": int(len(common))}
        for lab, own_v, pan_v in (("faithful", mine.loc[common, "faithful"], pm.loc[common, "faithful"]),
                                  ("any_unsupported", mine.loc[common, "n_unsupported"] > 0, pm.loc[common, "n_unsupported"] > 0),
                                  ("any_chem_error", mine.loc[common, "n_chem_errors"] > 0, pm.loc[common, "n_chem_errors"] > 0)):
            other_rates = {o: float(np.mean([_item_flags(r)[lab] for _, r in others[others["judge"] == o].iterrows()]))
                           for o in members if (others["judge"] == o).any()}
            row[lab] = {"own": float(np.mean(own_v)), "panel": float(np.mean(pan_v)), "other_judges": other_rates,
                        "mcnemar_own_vs_panel": mcnemar_exact(own_v.astype(bool).values, pan_v.astype(bool).values)}
        selfp.append(row)
    out["self_preference"] = selfp
    # difference in differences: a judge's rate minus its peers' mean rate on the same items, on its own family's explanations
    # minus on the other families'. Separates leniency toward its own family from general leniency.
    peers_pool = qualified or judges
    did = []
    for j in judges:
        own_models = [m for m in set(main["model"]) if model_family(m) == model_family(j)]
        if not own_models:
            continue
        row = {"judge": j, "own_model": own_models[0], "deltas": {}}
        for m in sorted(set(main["model"])):
            peers = [k for k in out_of_family(m, peers_pool) if k != j]
            mine = main[(main["model"] == m) & (main["judge"] == j)]
            if mine.empty or not peers:
                continue
            ref = [float((main[(main["model"] == m) & (main["judge"] == k)]["n_unsupported"] > 0).mean()) for k in peers]
            ref = [x for x in ref if not np.isnan(x)]
            if ref:
                row["deltas"][m] = {"rate": float((mine["n_unsupported"] > 0).mean()), "peers_mean": float(np.mean(ref)),
                                    "delta": float((mine["n_unsupported"] > 0).mean() - np.mean(ref)), "peers": peers}
        others = [v["delta"] for m, v in row["deltas"].items() if m != row["own_model"]]
        if row["own_model"] in row["deltas"] and others:
            row["did_any_unsupported"] = row["deltas"][row["own_model"]]["delta"] - float(np.mean(others))
            did.append(row)
    out["self_preference_did"] = did

    # 5. seeded errors (computed above): detection per judge and for the deliverable model's panel
    if seeded_tab:
        out["seeded"] = {"model": deliverable, "judges": js_seeded, "table": seeded_tab}

    # 6. persona ablation (one judge, seeded set with and without the persona sentence)
    nop = df[df["run"] == "seeded_nopersona"]
    if len(nop) and len(sd):
        pj = nop["judge"].iloc[0]
        a = sd[sd["judge"] == pj].set_index("item_id")
        b = nop.set_index("item_id")
        common = a.index.intersection(b.index)
        rows, xa, xb = {}, [], []
        for kind in SEEDED:
            ids = [i for i in common if a.loc[i, "corruption"] == kind]
            pa = [detected(a.loc[i], kind) for i in ids]
            pb = [detected(b.loc[i], kind) for i in ids]
            keep = [k for k in range(len(ids)) if pa[k] is not None and pb[k] is not None]
            pa, pb = [pa[k] for k in keep], [pb[k] for k in keep]
            if kind != "true_chemistry":       # the control is scored on specificity, not pooled with detections
                xa += pa
                xb += pb
            rows[kind] = {"n": len(pa), "persona": float(np.mean(pa)) if pa else None, "no_persona": float(np.mean(pb)) if pb else None}
        cl = [i for i in common if a.loc[i, "corruption"] == "clean"]
        rows["clean_any_unsupported"] = {"n": len(cl), "persona": float(np.mean([a.loc[i, "n_unsupported"] > 0 for i in cl])) if cl else None,
                                         "no_persona": float(np.mean([b.loc[i, "n_unsupported"] > 0 for i in cl])) if cl else None}
        out["persona_ablation"] = {"judge": pj, "by_corruption": rows,
                                   "mcnemar_pooled_detection": mcnemar_exact(xa, xb) if xa else None}

    # 7. the panel's verdicts on the human-sheet items, by item code, for `perovx eval ratings-import`
    key_path = project_root() / "ratings" / "key.csv"
    if key_path.exists():
        key = pd.read_csv(key_path)
        pk = pan[pan["model"] == deliverable].set_index(["mode", "composition_key"])
        rows = []
        for r in key.itertuples():
            if (r.mode, r.composition_key) in pk.index:
                p = pk.loc[(r.mode, r.composition_key)]
                rows.append({"item_code": r.item_code, "faithful": int(bool(p["faithful"])), "n_top3_named": int(p["n_top3_named"]),
                             "n_direction_correct": int(p["n_direction_correct"]), "n_unsupported_sentences": int(p["n_unsupported"]),
                             "n_chem_errors": int(p["n_chem_errors"])})
        if rows:
            pd.DataFrame(rows).to_csv(project_root() / "ratings" / "jury_panel.csv", index=False)
            out["human_sheet_items_with_panel_verdict"] = len(rows)

    out["latency"] = {j: {"median_s": float(df[df["judge"] == j]["latency_s"].median()),
                          "completion_tokens_mean": float(df[df["judge"] == j]["completion_tokens"].mean())} for j in judges}
    rep_dir = project_root() / "reports" / "system"
    (rep_dir / "jury.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    pan.drop(columns=["unsupported", "chem_error", "named", "direction_correct"]).to_csv(rep_dir / "jury_panel_items.csv", index=False)
    (rep_dir / "jury.md").write_text(render(out), encoding="utf-8")
    log(f"[jury] report: {len(df)} ratings, {len(pan)} panel items -> reports/system/jury.md")
    return out


def _with_target(clean_row: pd.Series, corrupted_row: pd.Series) -> pd.Series:
    c = clean_row.copy()
    c["target_idx"] = corrupted_row["target_idx"]
    return c


# ---------------------------------------------------------------------------------------------- markdown
def _p(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"


def _k(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def render(o: dict) -> str:
    js = ", ".join(f"`{j}` ({f})" for j, f in o["judges"].items())
    L = [f"# LLM judge panel ({o['date']})\n",
         f"Judges: {js}. Each explanation is scored by the judges from the other model families (majority vote; a tie counts as "
         "flagged). The judges see what a human rater sees (`ratings/rater_*.xlsx`): the evidence, the top-3 SHAP features and the "
         "numbered sentences, and use the human rubric plus one chemistry item. Faithful = at least 2 of the top-3 named with the "
         f"correct direction. {o['ratings']} ratings; complete sentence coverage in {_p(o['coverage_ok'])}; "
         f"{o['format_retries']} format retries.\n",
         ]
    q = o.get("qualification", {})
    if q.get("judges"):
        t = q["thresholds"]
        L += ["## Which judges vote\n",
              f"A judge votes only if it passes the seeded-error test (thresholds set before any seeded result was seen): mean "
              f"detection over the 8 seeded errors ≥ {t['min_mean_detection']:.0%}, the correct-chemistry control called a chemistry "
              f"error ≤ {t['max_control_false_alarm']:.0%}, clean explanations with an unsupported sentence ≤ "
              f"{t['max_clean_unsupported']:.0%}.\n",
              "| judge | mean detection | control false alarm | clean with unsupported | votes |", "|---|---|---|---|---|"]
        for j, v in q["judges"].items():
            L.append(f"| {j} | {_p(v['mean_detection'])} | {_p(v['control_false_alarm'])} | {_p(v['clean_unsupported'])} | "
                     f"{'yes' if v['qualified'] else 'no'} |")
        L.append("")
    kind = {"qualified": "judges that passed the seeded-error test",
            "unvalidated": "every out-of-family judge; none validated yet"}.get(o.get("panel_kind"), "every out-of-family judge")
    L += [f"## Panel verdicts (repeat 0 of explain50; {kind})\n",
          "Automatic = the rule-based faithfulness score, and the Critic codes plus the fixed evaluation judge for unsupported "
          "sentences.\n",
          "| model | panel | mode | n | faithful (panel) | faithful (automatic) | with unsupported (panel) | with unsupported (automatic) | "
          "unsupported per expl. | with chemistry error | chemistry errors per expl. |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in o["panel"]:
        L.append(f"| {r['model']} | {', '.join(r['panel_judges'])} | {r['mode']} | {r['n']} | {_p(r['faithful'])} | {_p(r['auto_faithful'])} | "
                 f"{_p(r['any_unsupported'])} | {_p(r['auto_any_unsupported'])} | {r['mean_unsupported']:.2f} | {_p(r['any_chem_error'])} | "
                 f"{r['mean_chem_errors']:.2f} |")
    if o.get("panel_all") and o.get("panel_kind") == "qualified":
        L += ["", "Every out-of-family judge, without the qualification:\n",
              "| model | panel | mode | faithful | with unsupported | with chemistry error |", "|---|---|---|---|---|---|"]
        for r in o["panel_all"]:
            L.append(f"| {r['model']} | {', '.join(r['panel_judges'])} | {r['mode']} | {_p(r['faithful'])} | {_p(r['any_unsupported'])} | "
                     f"{_p(r['any_chem_error'])} |")
    L += ["", "## Each judge\n", "Rates per judge (own = the judge is from the generator's family and is not in its panel).\n",
          "| judge | model | mode | n | faithful | with unsupported | unsupported per expl. | with chemistry error |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sorted(o.get("per_judge", []), key=lambda r: (r["model"], r["mode"], r["judge"])):
        L.append(f"| {r['judge']}{' (own)' if r['own_family'] else ''} | {r['model']} | {r['mode']} | {r['n']} | {_p(r['faithful'])} | "
                 f"{_p(r['any_unsupported'])} | {r['mean_unsupported']:.2f} | {_p(r['any_chem_error'])} |")
    L += ["", "## Agreement among the judges\n",
          "Fleiss' κ over the out-of-family judges (items rated by all of them). κ is low when a label is almost always the same "
          "(for example faithful in multi), so raw agreement is in jury.json.\n",
          "| model | judges | faithful | with unsupported | with chemistry error | unsupported, per sentence (n) | panel vs automatic: faithful κ | "
          "panel vs automatic: unsupported κ |", "|---|---|---|---|---|---|---|---|"]
    for r in o["agreement"]:
        L.append(f"| {r['model']} | {', '.join(r['judges'])} | {_k(r['fleiss_faithful'])} | {_k(r['fleiss_any_unsupported'])} | "
                 f"{_k(r['fleiss_any_chem_error'])} | {_k(r['fleiss_sentence_unsupported'])} ({r['sentences']}) | "
                 f"{_k(r['panel_vs_auto_faithful']['kappa'])} | {_k(r['panel_vs_auto_unsupported']['kappa'])} |")
    if o.get("consistency"):
        L += ["", "## Self-consistency (temperature 0 vs 0.7, deliverable model's items)\n",
              "| judge | n | faithful: κ (agreement) | with unsupported: κ (agreement) | with chemistry error: κ (agreement) |",
              "|---|---|---|---|---|"]
        for r in o["consistency"]:
            L.append(f"| {r['judge']} | {r['n']} | " + " | ".join(f"{_k(r[lab]['kappa'])} ({_p(r[lab]['agreement'])})"
                                                           for lab in ("faithful", "any_unsupported", "any_chem_error")) + " |")
    if o.get("self_preference"):
        L += ["", "## Self-preference\n",
              "The judge from the generator's own family vs the out-of-family panel on the same items. A lower rate of flagged "
              "explanations from the own-family judge suggests leniency toward its own family.\n",
              "| model | own-family judge | n | faithful: own / panel | with unsupported: own / panel (McNemar p) | "
              "with chemistry error: own / panel |", "|---|---|---|---|---|---|"]
        for r in o["self_preference"]:
            u = r["any_unsupported"]
            L.append(f"| {r['model']} | {r['own_family_judge']} | {r['n']} | {_p(r['faithful']['own'])} / {_p(r['faithful']['panel'])} | "
                     f"{_p(u['own'])} / {_p(u['panel'])} (p = {u['mcnemar_own_vs_panel']['p_value']:.3g}) | "
                     f"{_p(r['any_chem_error']['own'])} / {_p(r['any_chem_error']['panel'])} |")
    if o.get("self_preference_did"):
        L += ["", "Difference in differences on \"with unsupported\": each judge's rate minus its peers' mean rate on the same items "
              "(Δ), on its own family's explanations and on the others'. A negative DiD means the judge is more lenient toward its "
              "own family than its general leniency explains.\n",
              "| judge | Δ on own family (rate / peers) | Δ on other families | DiD |", "|---|---|---|---|"]
        for r in o["self_preference_did"]:
            own = r["deltas"][r["own_model"]]
            oth = "; ".join(f"{m}: {v['delta']:+.0%}" for m, v in r["deltas"].items() if m != r["own_model"])
            L.append(f"| {r['judge']} | {own['delta']:+.0%} ({_p(own['rate'])} / {_p(own['peers_mean'])}) | {oth} | "
                     f"{r['did_any_unsupported']:+.0%} |")
    if o.get("seeded"):
        s = o["seeded"]
        js = s["judges"]
        L += ["", f"## Seeded errors ({s['model']}, multi explanations)\n",
              "Each clean explanation got one error at a time. Detected = the judge flags the label the error should change; "
              "for `true_chemistry` (a correct statement, the control) the rate is how often it is wrongly called a chemistry error. "
              "In brackets: how often the same label was already flagged on the clean original. Panel = the out-of-family "
              "judges of this model (majority vote); the qualified panel is chosen on this same set, so its rate here is not an "
              "independent estimate.\n"]
        tb = s["table"]
        has_q = any("panel_qualified" in tb[k] for k in SEEDED)
        own = [j for j in js if model_family(j) == model_family(s["model"])]
        head = [f"{j} (own family)" if j in own else j for j in js] + ["panel"] + (["panel (qualified)"] if has_q else [])
        L += ["| error | applicable | " + " | ".join(head) + " |", "|---|---|" + "---|" * len(head)]
        for kind in SEEDED:
            r = tb[kind]
            cells = []
            for j in js:
                c = r.get(j, {})
                cells.append(_p(c.get("detected")) + (f" ({_p(c['flagged_on_clean'])})" if c.get("flagged_on_clean") is not None else ""))
            cells.append(_p(r.get("panel", {}).get("detected")))
            if has_q:
                cells.append(_p(r.get("panel_qualified", {}).get("detected")))
            L.append(f"| {kind.replace('_', ' ')} | {r['applicable']} | " + " | ".join(cells) + " |")
        cl = tb["clean"]
        for lab, name in (("faithful", "clean: faithful"), ("any_unsupported", "clean: with unsupported"),
                          ("any_chem_error", "clean: with chemistry error")):
            cells = [_p(cl.get(j, {}).get(lab)) for j in js] + [_p(cl.get("panel", {}).get(lab))]
            if has_q:
                cells.append(_p(cl.get("panel_qualified", {}).get(lab)))
            L.append(f"| {name} | | " + " | ".join(cells) + " |")
    if o.get("persona_ablation"):
        pa = o["persona_ablation"]
        L += ["", f"## Persona ablation ({pa['judge']}, seeded-error set)\n",
              "The same judge with and without the persona sentence (\"You are a solid-state chemist ...\").\n",
              "| error | n | with persona | without persona |", "|---|---|---|---|"]
        for kind, r in pa["by_corruption"].items():
            L.append(f"| {kind.replace('_', ' ')} | {r['n']} | {_p(r['persona'])} | {_p(r['no_persona'])} |")
        t = pa.get("mcnemar_pooled_detection")
        if t:
            L.append(f"\nPooled detections (control excluded): {t['a_only']} caught only with the persona, {t['b_only']} only "
                     f"without; exact McNemar p = {t['p_value']:.3g} (n = {t['n']}).")
    L += ["", "## Judges\n", "| judge | family | reasoning effort | median latency (s) | mean completion tokens |", "|---|---|---|---|---|"]
    for j, f in o["judges"].items():
        lt = o["latency"][j]
        L.append(f"| {j} | {f} | {o['settings'][j]['reasoning_effort'] or 'n/a (not a reasoning model)'} | {lt['median_s']:.1f} | "
                 f"{lt['completion_tokens_mean']:.0f} |")
    return "\n".join(L) + "\n"
