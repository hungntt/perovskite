"""Draft expected chemical trends (``chem_trends_draft.yaml``) for the chemists to confirm, and their adoption into the glossary.

draft_report         reports/xai/chem_trends_draft.{md,json}: every feature's proposed trend, confidence, basis and references, next
                     to the model's SHAP-derived global trend, and what adopting the draft would do: how many top-3 SHAP items of
                     the explain50 explanations would get a chemistry-conflict note (xai/chem_rules.py), per feature.
export_review_sheet  ratings/chem_trends_review.xlsx: one row per feature, with columns for the chemist to fill (agree y/n,
                     corrected trend, reviewer, comment).
adopt                reads the filled sheet and writes the confirmed trends into feature_glossary.yaml ``chem_expected_trend``.
                     The evidence packs then change (the Explainer sees the trends and the Critic's CHEM_CONFLICT_UNFLAGGED check
                     becomes active), so the evaluation must be rerun before results are compared.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml
from pydantic import BaseModel

from perovx.config import project_root
from perovx.xai.glossary import GLOSSARY_PATH, load_glossary

DRAFT_PATH = Path(__file__).with_name("chem_trends_draft.yaml")
TRENDS = ("raises", "lowers", "none")


class DraftTrend(BaseModel):
    id: str
    trend: Literal["raises", "lowers", "none"]
    confidence: Literal["high", "medium", "low"]
    basis: str
    refs: list[str]


class Draft(BaseModel):
    status: str
    date: str
    references: dict[str, str]
    features: list[DraftTrend]

    def by_id(self) -> dict[str, DraftTrend]:
        return {f.id: f for f in self.features}


def load_draft(path: Path = DRAFT_PATH) -> Draft:
    d = Draft(**yaml.safe_load(path.read_text(encoding="utf-8")))
    unknown = {r for f in d.features for r in f.refs} - set(d.references)
    if unknown:
        raise ValueError(f"{path.name}: unknown reference keys {sorted(unknown)}")
    return d


def _global(sign) -> str | None:
    return {1: "raises", -1: "lowers", 0: "none"}.get(sign)


def would_be_conflicts(draft: Draft, top: int = 3) -> dict:
    """Conflicts the draft would create on the explain50 compositions (fold-0, out-of-fold SHAP), per feature."""
    from perovx.eval.sets import load_set
    from perovx.runtime import SystemContext
    from perovx.xai.chem_rules import expected_direction, feature_medians

    med = feature_medians()
    trends = {f.id: f.trend for f in draft.features}
    ctx = SystemContext(max_cached=8)
    per_feature: dict[str, dict] = {}
    items_with = 0
    e50 = load_set("explain50")
    for row in e50.itertuples():
        ev = ctx.run_tools(row.formula).evidence
        hit = False
        for it in ev.shap_top[:top]:
            exp = expected_direction(trends.get(it.feature_id), it.value, med.get(it.feature_id))
            if exp is None:
                continue
            c = per_feature.setdefault(it.feature_id, {"checked": 0, "conflicts": 0})
            c["checked"] += 1
            if exp != it.direction:
                c["conflicts"] += 1
                hit = True
        items_with += hit
    return {"compositions": int(len(e50)), "items_with_conflict": int(items_with), "per_feature": per_feature}


def draft_report() -> dict:
    draft = load_draft()
    gl = load_glossary()
    rows, missing = [], [fid for fid in gl.entries if fid not in draft.by_id()]
    if missing:
        raise ValueError(f"{DRAFT_PATH.name}: no row for {missing}")
    for f in draft.features:
        e = gl.get(f.id)
        g = _global((e.global_trend or {}).get("sign"))
        rows.append({"feature_id": f.id, "label": e.label_en, "proposed": f.trend, "confidence": f.confidence,
                     "model_global_trend": g, "agrees_with_model": None if f.trend == "none" or g in (None, "none") else f.trend == g,
                     "basis": f.basis, "refs": f.refs, "current_glossary_value": e.chem_expected_trend})
    conf = would_be_conflicts(draft)
    out = {"date": date.today().isoformat(), "draft_status": draft.status, "draft_date": draft.date, "n_features": len(rows),
           "n_with_trend": sum(r["proposed"] != "none" for r in rows),
           "agree_with_model": f"{sum(r['agrees_with_model'] is True for r in rows)} of "
                               f"{sum(r['agrees_with_model'] is not None for r in rows)}",
           "rows": rows, "references": draft.references, "would_be_conflicts": conf}
    d = project_root() / "reports" / "xai"
    d.mkdir(parents=True, exist_ok=True)
    (d / "chem_trends_draft.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (d / "chem_trends_draft.md").write_text(_render(out), encoding="utf-8")
    return out


def _render(o: dict) -> str:
    c = o["would_be_conflicts"]
    L = [f"# Draft expected chemical trends ({o['date']})\n",
         f"**Status: {o['draft_status']}, written {o['draft_date']} by an AI assistant from the references below and not yet confirmed "
         "by a chemist.** The system does not use these trends until a chemist confirms them in `ratings/chem_trends_review.xlsx` "
         "and `perovx xai chem-adopt` copies them into the glossary. Whoever wrote the draft had seen the model's global trends, "
         "so agreement with them is not independent evidence.\n",
         f"{o['n_with_trend']} of {o['n_features']} features get a direction; {o['agree_with_model']} of those that can be compared "
         "agree with the model's SHAP-derived global trend. Trend = the usual direction of influence on ΔHf (from the elements) when "
         "the feature increases.\n",
         "| feature | proposed | confidence | model's global trend | basis | references |", "|---|---|---|---|---|---|"]
    for r in o["rows"]:
        L.append(f"| {r['label']} (`{r['feature_id']}`) | {r['proposed']} | {r['confidence']} | {r['model_global_trend'] or '-'} | "
                 f"{r['basis']} | {', '.join(r['refs']) or '-'} |")
    L += ["", "## What adopting the draft would change\n",
          f"Of the {c['compositions']} explain50 compositions, **{c['items_with_conflict']}** would have at least one top-3 SHAP "
          "feature whose instance direction contradicts the expected trend (value above or below the dataset median). The evidence "
          "pack would then carry a chemistry-conflict note, and the Critic would require the explanation to say that the model's "
          "attribution differs from the usual chemical trend.\n",
          "| feature | top-3 items checked | conflicts |", "|---|---|---|"]
    for fid, v in sorted(c["per_feature"].items(), key=lambda kv: -kv[1]["conflicts"]):
        L.append(f"| `{fid}` | {v['checked']} | {v['conflicts']} |")
    L += ["", "## References\n"] + [f"- **{k}**: {v}" for k, v in o["references"].items()]
    L.append("\nThe bibliographic details of takayama1988 and ellingham1944 were checked online on 2026-12-15; the others are standard "
             "references given from memory. The findings attributed to each reference were not re-read in the original papers.")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------- review sheet
REVIEW_FILL = ["agree", "corrected_trend", "reviewer", "comment"]
REVIEW_INSTRUCTIONS = [
    "Each row proposes the usual direction of influence of one feature on the formation enthalpy from the elements (ΔHf) when the "
    "feature increases: raises (less negative), lowers (more negative) or none (no single direction).",
    "agree: y if the proposed trend is right; n if not. If n, write the right trend in corrected_trend (raises, lowers or none).",
    "reviewer: your initials. comment: anything to add, for example a better reference or a condition.",
    "A trend that a chemist confirms is copied into the glossary by `perovx xai chem-adopt`. Rows left blank are not used.",
    "The draft was written by an AI assistant that had seen the model's SHAP-derived trends (column model_global_trend). Please "
    "judge each row from chemistry, not from that column.",
]


def export_review_sheet(path: Path | None = None) -> Path:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment
    from openpyxl.worksheet.datavalidation import DataValidation

    draft = load_draft()
    gl = load_glossary()
    rows = []
    for f in draft.features:
        e = gl.get(f.id)
        rows.append({"feature_id": f.id, "label": e.label_en, "definition": e.definition, "proposed_trend": f.trend,
                     "confidence": f.confidence, "basis": f.basis, "references": "\n".join(draft.references[r] for r in f.refs),
                     "model_global_trend": _global((e.global_trend or {}).get("sign")) or "-", **{c: "" for c in REVIEW_FILL}})
    path = path or project_root() / "ratings" / "chem_trends_review.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(rows).to_excel(xw, sheet_name="trends", index=False)
        pd.DataFrame({"instructions": REVIEW_INSTRUCTIONS}).to_excel(xw, sheet_name="instructions", index=False)
    wb = load_workbook(path)
    ws = wb["trends"]
    for col, w in {"A": 20, "B": 34, "C": 40, "D": 12, "E": 11, "F": 60, "G": 60, "H": 12, "I": 8, "J": 14, "K": 10, "L": 40}.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    hdr = {c.value: c.column_letter for c in ws[1]}
    n = ws.max_row
    dv_yn = DataValidation(type="list", formula1='"y,n"', allow_blank=True)
    dv_tr = DataValidation(type="list", formula1='"raises,lowers,none"', allow_blank=True)
    ws.add_data_validation(dv_yn)
    ws.add_data_validation(dv_tr)
    dv_yn.add(f"{hdr['agree']}2:{hdr['agree']}{n}")
    dv_tr.add(f"{hdr['corrected_trend']}2:{hdr['corrected_trend']}{n}")
    ws.freeze_panes = "C2"
    wb.save(path)
    return path


# ---------------------------------------------------------------------------------------------- adoption
def confirmed_trends(sheet: Path) -> list[dict]:
    """Rows a reviewer confirmed: agree = y (the proposed trend) or agree = n with a corrected trend."""
    s = pd.read_excel(sheet, sheet_name="trends", dtype=str).fillna("")
    out = []
    for r in s.itertuples():
        agree = r.agree.strip().lower()
        corrected = r.corrected_trend.strip().lower()
        if agree in ("y", "yes"):
            new = r.proposed_trend.strip().lower()
        elif agree in ("n", "no") and corrected in TRENDS:
            new = corrected
        else:
            continue
        if not r.reviewer.strip():
            raise ValueError(f"{r.feature_id}: a confirmed row needs the reviewer's initials")
        out.append({"feature_id": r.feature_id, "new": new, "reviewer": r.reviewer.strip()})
    return out


def set_glossary_trends(changes: list[dict], path: Path = GLOSSARY_PATH, dry_run: bool = False) -> list[dict]:
    """Rewrite the ``chem_expected_trend`` line of each feature's block, keeping the file's comments and layout."""
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^(?=- id: )", text)
    by_id = {c["feature_id"]: c for c in changes}
    done = []
    for k, b in enumerate(blocks):
        m = re.match(r"- id: (\S+)", b)
        if not m or m.group(1) not in by_id:
            continue
        c = by_id[m.group(1)]
        line = re.search(r"(?m)^  chem_expected_trend: (.*)$", b)
        if not line:
            raise ValueError(f"{m.group(1)}: no chem_expected_trend line in {path.name}")
        old = line.group(1).split("#")[0].strip()
        new_line = f"  chem_expected_trend: {c['new']}  # confirmed by {c['reviewer']} on {date.today().isoformat()}"
        blocks[k] = b[:line.start()] + new_line + b[line.end():]
        done.append({"feature_id": m.group(1), "old": old, "new": c["new"], "reviewer": c["reviewer"]})
    missing = set(by_id) - {d["feature_id"] for d in done}
    if missing:
        raise ValueError(f"not in {path.name}: {sorted(missing)}")
    if not dry_run:
        path.write_text("".join(blocks), encoding="utf-8")
        yaml.safe_load(path.read_text(encoding="utf-8"))          # still valid YAML
        load_glossary.cache_clear()
    return done


def adopt(sheet: Path, dry_run: bool = False, glossary_path: Path = GLOSSARY_PATH) -> list[dict]:
    return set_glossary_trends(confirmed_trends(sheet), glossary_path, dry_run=dry_run)
