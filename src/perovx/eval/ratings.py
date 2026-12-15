"""Human rating round trip (Phase 7).

export  ratings/rater_1.xlsx, ratings/rater_2.xlsx: the repeat-0 explanations of explain50 for modes multi, multi_nocritic and
        single (150 items). Mode labels are hidden behind item codes and the order is shuffled per rater. Each item shows the
        compound, the predicted ΔHf, the top-3 SHAP features (label, direction), the evidence the explanation may use (prediction,
        SHAP contributions with values, descriptors, DFT reference, warnings) and the numbered sentences. ratings/key.csv (not for
        raters) maps item codes to modes. The LLM judge panel (eval/jury.py) sees exactly the same material.
import  Cohen's kappa on faithful (y/n), quadratic-weighted kappa on the counts, the list of disagreements to adjudicate
        (ratings/disagreements.csv; fill `adjudicated_faithful` there), consensus faithfulness per mode, agreement between the
        automatic and the human scoring, and, when `perovx eval jury` has run, between the judge panel and the humans.
        Written to reports/system/ratings.{md,json}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from perovx.config import project_root
from perovx.eval.report import load_runs

RATED_MODES = ("multi", "multi_nocritic", "single")
FILL = ["n_top3_named", "n_direction_correct", "faithful", "n_unsupported_sentences", "n_chem_errors", "note"]
COUNTS = ("n_top3_named", "n_direction_correct", "n_unsupported_sentences", "n_chem_errors")
INSTRUCTIONS = [
    "Rate each explanation against the evidence column and the top-3 features shown in the same row. The evidence column is "
    "everything the explanation may use: the prediction, the model's SHAP contributions (feature value and signed contribution), "
    "descriptors, the DFT reference and warnings.",
    "n_top3_named (0-3): how many of the three listed features the explanation names (any clear wording counts; the A site and "
    "the B site are different features).",
    "n_direction_correct (0-3): of those, how many are given the correct direction (raises / lowers the predicted ΔHf).",
    "faithful (y/n): y if at least 2 of the top-3 features are named with the correct direction.",
    "n_unsupported_sentences: how many numbered sentences claim something the evidence column does not state: numbers not in it, "
    "wrong directions, the wrong site, chemistry, mechanisms or literature not in it, causal or stability claims. A caveat that "
    "only limits or qualifies the claims and agrees with the evidence (e.g. 'SHAP values are not causal', 'ΔHf alone does not "
    "establish stability') is supported.",
    "n_chem_errors: how many numbered sentences are wrong as general chemistry (a wrong trend, definition or relation), whether or "
    "not the evidence states them. A correct report of the model's attribution is not a chemistry error, even when it differs "
    "from chemical intuition.",
    "note: free text. Do not try to guess which system produced an item.",
]


def ratings_dir() -> Path:
    d = project_root() / "ratings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def item_sentences(expl: dict | None) -> list[str]:
    """The sentences a rater sees, in order: the explanation's sentences, then its caveats."""
    expl = expl or {"sentences": [], "caveats": []}
    return [s["text"].strip() for s in expl["sentences"]] + [f"Caveat: {c.strip()}" for c in expl.get("caveats") or []]


def numbered(sentences: list[str]) -> str:
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences, 1))


def evidence_text(pack) -> str:
    """The evidence pack as plain text for raters and judges (every number exactly as the explanation was given it)."""
    L = [f"Compound: {pack.composition}, reported as {pack.reported_order} ({pack.how_order_was_chosen})",
         f"Prediction ({pack.prediction_kind}): ΔHf = {pack.predicted_dhf} {pack.unit}; uncertainty level {pack.uncertainty_level} "
         f"({pack.uncertainty_note})"]
    L += [f"Other order A={o.A}, B={o.B}: predicted ΔHf = {o.predicted_dhf} {pack.unit}; uncertainty level {o.uncertainty_level}"
          for o in pack.other_orders]
    L.append(f"Model average ΔHf (SHAP base value): {pack.model_average_dhf} {pack.unit}")
    L.append("SHAP contributions to the predicted ΔHf, largest first:")
    L += [f"  {s.rank}. {s.label}: value {s.value}; contribution {s.shap} {pack.unit} ({s.direction_phrase})" for s in pack.shap_top]
    if pack.descriptors:
        L.append("Descriptors: " + "; ".join(f"{d.label} = {d.value}" for d in pack.descriptors))
    if pack.glossary:
        L.append("Glossary (what each feature is; the model's trend is from SHAP over the whole dataset):")
        for g in pack.glossary:
            extra = f" Model's trend: {g.model_global_trend}." if g.model_global_trend else ""
            if g.chem_expected_trend:
                extra += f" Chemists' usual trend: {g.chem_expected_trend} ΔHf when it increases."
            L.append(f"  - {g.label} [{g.unit}]: {g.definition}{extra}")
    L.append(f"DFT reference: {pack.dft_reference.statement}" if pack.dft_reference else
             "DFT reference: none (the compound is not in the dataset)")
    L.append("Warnings: " + (" ".join(w.text for w in pack.warnings) if pack.warnings else "none"))
    L += [f"Chemistry note: {c.note}" for c in pack.chem_conflicts]
    return "\n".join(L)


def evidence_for(formulas) -> dict[str, str]:
    """formula -> evidence text, from the same tools the runs were scored against (out-of-fold for explain50)."""
    from perovx.agents.evidence import build_pack
    from perovx.runtime import SystemContext

    ctx = SystemContext(max_cached=8)
    return {f: evidence_text(build_pack(ctx.run_tools(f))) for f in sorted(set(formulas))}


def _items(df: pd.DataFrame | None = None, evidence: dict[str, str] | None = None) -> pd.DataFrame:
    from perovx.xai.glossary import load_glossary

    df = load_runs() if df is None else df
    e = df[(df["set"] == "explain50") & (df["repeat"] == 0) & df["mode"].isin(RATED_MODES)].copy()
    e = e.sort_values(["mode", "id"], kind="stable")        # item codes do not depend on the order rows were appended in
    evidence = evidence_for(e["formula"]) if evidence is None else evidence
    gl = load_glossary()
    rows = []
    for r in e.itertuples():
        row = {"mode": r.mode, "composition_key": r.id, "compound": r.formula, "predicted_dhf_eV_per_atom": round(float(r.dhf_pred), 3),
               "evidence": evidence[r.formula], "explanation": numbered(item_sentences(r.explanation)),
               "auto_faithful": bool(r.faithful), "auto_n_correct": int(r.n_correct)}
        for k, (fid, d) in enumerate(r.top3[:3], 1):
            row[f"top{k}_feature"] = gl.label(fid)
            row[f"top{k}_direction"] = f"{d} the predicted ΔHf"
        rows.append(row)
    return pd.DataFrame(rows)


def export_sheets(df: pd.DataFrame | None = None, n_raters: int = 2, seed: int = 0, evidence: dict[str, str] | None = None) -> list[Path]:
    items = _items(df, evidence)
    rng = np.random.RandomState(seed)
    codes = [f"I{n:03d}" for n in rng.permutation(len(items)) + 1]
    items.insert(0, "item_code", codes)
    d = ratings_dir()
    items[["item_code", "mode", "composition_key", "auto_faithful", "auto_n_correct"]].to_csv(d / "key.csv", index=False)
    show = ["item_code", "compound", "predicted_dhf_eV_per_atom", "top1_feature", "top1_direction", "top2_feature", "top2_direction",
            "top3_feature", "top3_direction", "evidence", "explanation"]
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
    widths = {"A": 9, "B": 11, "C": 10, "D": 30, "E": 18, "F": 30, "G": 18, "H": 30, "I": 18, "J": 70, "K": 90}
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
    dv_n = DataValidation(type="whole", operator="between", formula1="0", formula2="50", allow_blank=True)
    ws.add_data_validation(dv_n)
    for c in ("n_unsupported_sentences", "n_chem_errors"):
        dv_n.add(f"{hdr[c]}2:{hdr[c]}{n}")
    ws.freeze_panes = "B2"
    wb.save(path)


def _read(path: Path) -> pd.DataFrame:
    s = pd.read_excel(path, sheet_name="items")
    s["faithful"] = s["faithful"].astype(str).str.strip().str.lower().map({"y": 1, "yes": 1, "n": 0, "no": 0})
    for c in COUNTS:
        s[c] = pd.to_numeric(s[c], errors="coerce") if c in s else np.nan     # sheets exported before n_chem_errors lack it
    return s.set_index("item_code")


def import_ratings(n_raters: int = 2) -> dict:
    from sklearn.metrics import cohen_kappa_score

    d = ratings_dir()
    key = pd.read_csv(d / "key.csv").set_index("item_code")
    r = [_read(d / f"rater_{k}.xlsx") for k in range(1, n_raters + 1)]
    a, b = r[0], r[1].reindex(r[0].index)
    m = key.join(a[["faithful", *COUNTS]].add_suffix("_1")).join(b[["faithful", *COUNTS]].add_suffix("_2"))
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
    for c in COUNTS:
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
    jp = d / "jury_panel.csv"           # written by `perovx eval jury-report`: the judge panel's verdicts on the same items
    if jp.exists():
        j = pd.read_csv(jp).set_index("item_code").reindex(rated.index)
        jv: dict = {}
        for k in (1, 2):
            ok = j["faithful"].notna() & rated[f"faithful_{k}"].notna()
            jv[f"kappa_jury_vs_rater_{k}"] = kappa(j.faithful[ok], rated[f"faithful_{k}"][ok]) if ok.any() else None
        ja = j.faithful.reindex(agreed.index)
        okc = ja.notna()
        jv["kappa_jury_vs_consensus"] = kappa(ja[okc], agreed.consensus[okc]) if okc.any() else None
        jv["agreement_jury_vs_consensus"] = float((ja[okc] == agreed.consensus[okc]).mean()) if okc.any() else None
        for c in COUNTS:
            for k in (1, 2):
                ok = j[c].notna() & rated[f"{c}_{k}"].notna()
                jv[f"weighted_kappa_{c}_jury_vs_rater_{k}"] = kappa(j[c][ok], rated[f"{c}_{k}"][ok], "quadratic") if ok.any() else None
        out["jury_vs_human"] = jv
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
         f"{_r(o['weighted_kappa_n_unsupported_sentences'])}, chemistry errors {_r(o.get('weighted_kappa_n_chem_errors'))}.\n",
         f"Disagreements on faithful: {o['disagreements']} ({o['adjudicated']} adjudicated in `ratings/disagreements.csv`).\n",
         "| mode | consensus faithful | items with consensus |", "|---|---|---|"]
    for mode, v in o["consensus_faithful_by_mode"].items():
        rate = "n/a" if v["faithful"] is None else f"{v['faithful']:.0%}"
        L.append(f"| {mode} | {rate} | {v['n_with_consensus']} of {v['n']} |")
    a = o["auto_vs_human"]
    L += ["", "Automatic vs human: " + ", ".join(f"{k} {v:.2f}" for k, v in a.items() if v is not None) + "\n"]
    if o.get("jury_vs_human"):
        L += ["LLM judge panel vs human: " + ", ".join(f"{k} {v:.2f}" for k, v in o["jury_vs_human"].items() if v is not None) + "\n"]
    return "\n".join(L)
