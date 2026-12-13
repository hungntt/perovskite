"""Human rating round trip (Phase 7).

export  ratings/rater_1.xlsx, ratings/rater_2.xlsx: the repeat-0 explanations of explain50 for modes multi, multi_nocritic and
        single (150 items). Mode labels are hidden behind item codes and the order is shuffled per rater. Each item shows the
        compound, the predicted ΔHf, the top-3 SHAP features (label, direction) and the prose. ratings/key.csv (not for raters)
        maps item codes to modes.
import  Cohen's kappa on faithful (y/n), quadratic-weighted kappa on the counts, the list of disagreements to adjudicate
        (ratings/disagreements.csv; fill `adjudicated_faithful` there), consensus faithfulness per mode, and agreement between the
        automatic and the human scoring. Written to reports/system/ratings.{md,json}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from perovx.config import project_root
from perovx.eval.report import load_runs

RATED_MODES = ("multi", "multi_nocritic", "single")
FILL = ["n_top3_named", "n_direction_correct", "faithful", "n_unsupported_sentences", "note"]
INSTRUCTIONS = [
    "Rate each explanation against the SHAP table shown in the same row (the model's top-3 features and their direction).",
    "n_top3_named (0-3): how many of the three listed features the explanation names (any clear wording counts).",
    "n_direction_correct (0-3): of those, how many are given the correct direction (raises / lowers the predicted ΔHf).",
    "faithful (y/n): y if at least 2 of the top-3 features are named with the correct direction.",
    "n_unsupported_sentences: sentences that claim something not supported by the shown evidence (wrong numbers, wrong "
    "directions, chemistry not in the table, causal or stability claims).",
    "note: free text. Do not try to guess which system produced an item.",
]


def ratings_dir() -> Path:
    d = project_root() / "ratings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _items(df: pd.DataFrame | None = None) -> pd.DataFrame:
    from perovx.xai.glossary import load_glossary

    df = load_runs() if df is None else df
    e = df[(df["set"] == "explain50") & (df["repeat"] == 0) & df["mode"].isin(RATED_MODES)].copy()
    gl = load_glossary()
    rows = []
    for r in e.itertuples():
        expl = r.explanation or {"sentences": [], "caveats": []}
        prose = " ".join(s["text"] for s in expl["sentences"])
        if expl.get("caveats"):
            prose += "\nCaveats: " + " ".join(expl["caveats"])
        row = {"mode": r.mode, "composition_key": r.id, "compound": r.formula, "predicted_dhf_eV_per_atom": round(float(r.dhf_pred), 3),
               "explanation": prose, "auto_faithful": bool(r.faithful), "auto_n_correct": int(r.n_correct)}
        for k, (fid, d) in enumerate(r.top3[:3], 1):
            row[f"top{k}_feature"] = gl.label(fid)
            row[f"top{k}_direction"] = f"{d} the predicted ΔHf"
        rows.append(row)
    return pd.DataFrame(rows)


def export_sheets(df: pd.DataFrame | None = None, n_raters: int = 2, seed: int = 0) -> list[Path]:
    items = _items(df)
    rng = np.random.RandomState(seed)
    codes = [f"I{n:03d}" for n in rng.permutation(len(items)) + 1]
    items.insert(0, "item_code", codes)
    d = ratings_dir()
    items[["item_code", "mode", "composition_key", "auto_faithful", "auto_n_correct"]].to_csv(d / "key.csv", index=False)
    show = ["item_code", "compound", "predicted_dhf_eV_per_atom", "top1_feature", "top1_direction", "top2_feature", "top2_direction",
            "top3_feature", "top3_direction", "explanation"]
    paths = []
    for k in range(1, n_raters + 1):
        sheet = items[show].sample(frac=1.0, random_state=seed + k).reset_index(drop=True)
        for c in FILL:
            sheet[c] = ""
        p = d / f"rater_{k}.xlsx"
        with pd.ExcelWriter(p, engine="openpyxl") as xw:
            sheet.to_excel(xw, sheet_name="items", index=False)
            pd.DataFrame({"instructions": INSTRUCTIONS}).to_excel(xw, sheet_name="instructions", index=False)
        _format(p)
        paths.append(p)
    return paths


def _format(path: Path) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = load_workbook(path)
    ws = wb["items"]
    widths = {"A": 9, "B": 11, "C": 10, "D": 30, "E": 18, "F": 30, "G": 18, "H": 30, "I": 18, "J": 90}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    n = ws.max_row
    hdr = {c.value: c.column_letter for c in ws[1]}
    dv_yn = DataValidation(type="list", formula1='"y,n"', allow_blank=True)
    dv_03 = DataValidation(type="whole", operator="between", formula1="0", formula2="3", allow_blank=True)
    ws.add_data_validation(dv_yn)
    ws.add_data_validation(dv_03)
    dv_yn.add(f"{hdr['faithful']}2:{hdr['faithful']}{n}")
    for c in ("n_top3_named", "n_direction_correct"):
        dv_03.add(f"{hdr[c]}2:{hdr[c]}{n}")
    ws.freeze_panes = "B2"
    wb.save(path)


def _read(path: Path) -> pd.DataFrame:
    s = pd.read_excel(path, sheet_name="items")
    s["faithful"] = s["faithful"].astype(str).str.strip().str.lower().map({"y": 1, "yes": 1, "n": 0, "no": 0})
    for c in ("n_top3_named", "n_direction_correct", "n_unsupported_sentences"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    return s.set_index("item_code")


def import_ratings(n_raters: int = 2) -> dict:
    from sklearn.metrics import cohen_kappa_score

    d = ratings_dir()
    key = pd.read_csv(d / "key.csv").set_index("item_code")
    r = [_read(d / f"rater_{k}.xlsx") for k in range(1, n_raters + 1)]
    a, b = r[0], r[1].reindex(r[0].index)
    m = key.join(a[["faithful", "n_top3_named", "n_direction_correct", "n_unsupported_sentences"]].add_suffix("_1")) \
           .join(b[["faithful", "n_top3_named", "n_direction_correct", "n_unsupported_sentences"]].add_suffix("_2"))
    rated = m.dropna(subset=["faithful_1", "faithful_2"])
    out = {"items": int(len(m)), "rated_by_both": int(len(rated))}
    if len(rated) == 0:
        raise SystemExit("no item has a faithful (y/n) rating from both raters yet")

    def kappa(x, y, weights=None):
        x, y = x.astype(int), y.astype(int)
        if len(set(x) | set(y)) < 2:
            return 1.0 if (x == y).all() else 0.0
        return float(cohen_kappa_score(x, y, weights=weights))

    out["kappa_faithful"] = kappa(rated.faithful_1, rated.faithful_2)
    out["percent_agreement_faithful"] = float((rated.faithful_1 == rated.faithful_2).mean())
    for c in ("n_top3_named", "n_direction_correct", "n_unsupported_sentences"):
        both = rated.dropna(subset=[f"{c}_1", f"{c}_2"])
        out[f"weighted_kappa_{c}"] = kappa(both[f"{c}_1"], both[f"{c}_2"], "quadratic") if len(both) else None
    dis = rated[rated.faithful_1 != rated.faithful_2]
    adj_path = d / "disagreements.csv"
    old = pd.read_csv(adj_path).set_index("item_code") if adj_path.exists() else pd.DataFrame()
    dis_out = dis[["mode", "composition_key", "faithful_1", "faithful_2"]].copy()
    dis_out["adjudicated_faithful"] = old["adjudicated_faithful"].reindex(dis_out.index) if "adjudicated_faithful" in old else np.nan
    dis_out.to_csv(adj_path)
    cons = rated.faithful_1.where(rated.faithful_1 == rated.faithful_2)
    adj = pd.to_numeric(dis_out["adjudicated_faithful"].astype(str).str.lower().map({"y": 1, "1": 1, "1.0": 1, "n": 0, "0": 0, "0.0": 0}),
                        errors="coerce")
    cons = cons.fillna(adj.reindex(cons.index))
    rated = rated.assign(consensus=cons)
    out["disagreements"] = int(len(dis))
    out["adjudicated"] = int(adj.notna().sum())
    out["consensus_faithful_by_mode"] = {mode: {"faithful": float(g.consensus.mean()) if g.consensus.notna().any() else None,
                                                "n_with_consensus": int(g.consensus.notna().sum()), "n": int(len(g))}
                                         for mode, g in rated.groupby("mode")}
    out["auto_vs_human"] = {f"kappa_auto_vs_rater_{k}": kappa(rated.auto_faithful.astype(int), rated[f"faithful_{k}"]) for k in (1, 2)}
    agreed = rated.dropna(subset=["consensus"])
    out["auto_vs_human"]["kappa_auto_vs_consensus"] = kappa(agreed.auto_faithful.astype(int), agreed.consensus) if len(agreed) else None
    out["auto_vs_human"]["agreement_auto_vs_consensus"] = float((agreed.auto_faithful.astype(int) == agreed.consensus).mean()) if len(agreed) else None
    rep = project_root() / "reports" / "system"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "ratings.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    (rep / "ratings.md").write_text(_render(out), encoding="utf-8")
    return out


def _r(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def _render(o: dict) -> str:
    L = ["# Human rating of explanations\n",
         f"{o['rated_by_both']} of {o['items']} items rated by both raters. Cohen's κ on faithful: **{o['kappa_faithful']:.2f}** "
         f"(raw agreement {o['percent_agreement_faithful']:.0%}); quadratic-weighted κ: top-3 named {_r(o['weighted_kappa_n_top3_named'])}, "
         f"direction correct {_r(o['weighted_kappa_n_direction_correct'])}, unsupported sentences "
         f"{_r(o['weighted_kappa_n_unsupported_sentences'])}.\n",
         f"Disagreements on faithful: {o['disagreements']} ({o['adjudicated']} adjudicated in `ratings/disagreements.csv`).\n",
         "| mode | consensus faithful | items with consensus |", "|---|---|---|"]
    for mode, v in o["consensus_faithful_by_mode"].items():
        rate = "n/a" if v["faithful"] is None else f"{v['faithful']:.0%}"
        L.append(f"| {mode} | {rate} | {v['n_with_consensus']} of {v['n']} |")
    a = o["auto_vs_human"]
    L += ["", "Automatic vs human: " + ", ".join(f"{k} {v:.2f}" for k, v in a.items() if v is not None) + "\n"]
    return "\n".join(L)
