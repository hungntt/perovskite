"""Draft expected chemical trends: coverage of the glossary, references, the review sheet and adoption into a glossary copy."""
from __future__ import annotations

import shutil

import pandas as pd
import yaml


def test_draft_covers_glossary_and_references_resolve():
    from perovx.xai.chem_trends import load_draft
    from perovx.xai.glossary import load_glossary

    d = load_draft()
    assert d.status == "draft"
    ids = [f.id for f in d.features]
    assert sorted(ids) == sorted(load_glossary().entries) and len(ids) == len(set(ids))
    assert all(f.basis.strip() for f in d.features)
    assert {r for f in d.features for r in f.refs} <= set(d.references)


def test_review_sheet_and_adoption(tmp_path):
    from perovx.xai.chem_trends import adopt, export_review_sheet
    from perovx.xai.glossary import GLOSSARY_PATH, GlossaryEntry

    sheet = export_review_sheet(tmp_path / "review.xlsx")
    s = pd.read_excel(sheet, sheet_name="trends", dtype=str).fillna("")
    assert {"agree", "corrected_trend", "reviewer", "model_global_trend"} <= set(s.columns) and len(s) == 23
    i_ok = s.index[s.feature_id == "A_Electronegativity"][0]
    i_fix = s.index[s.feature_id == "t_sf"][0]
    s.loc[i_ok, ["agree", "reviewer"]] = ["y", "XY"]
    s.loc[i_fix, ["agree", "corrected_trend", "reviewer"]] = ["n", "none", "XY"]
    s.loc[s.feature_id == "rB_sf", "agree"] = ""                 # blank rows are not used
    with pd.ExcelWriter(sheet, engine="openpyxl") as xw:
        s.to_excel(xw, sheet_name="trends", index=False)

    gl = tmp_path / "glossary.yaml"
    shutil.copy(GLOSSARY_PATH, gl)
    before = gl.read_text(encoding="utf-8")
    assert adopt(sheet, dry_run=True, glossary_path=gl) and gl.read_text(encoding="utf-8") == before
    done = adopt(sheet, glossary_path=gl)
    assert {(d["feature_id"], d["new"]) for d in done} == {("A_Electronegativity", "raises"), ("t_sf", "none")}
    doc = yaml.safe_load(gl.read_text(encoding="utf-8"))
    trends = {e["id"]: GlossaryEntry(**e).chem_expected_trend for e in doc["features"]}
    assert trends["A_Electronegativity"] == "raises" and trends["t_sf"] == "none" and trends["rB_sf"] is None
    after = gl.read_text(encoding="utf-8").splitlines()
    assert len(after) == len(before.splitlines()) and after[0] == before.splitlines()[0]     # layout and comments kept
