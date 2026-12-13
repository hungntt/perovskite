"""Hand-written natural-language evaluation sets (English). Written once to data/eval/*.jsonl by ``perovx eval make-sets``.

queries_nl     40 queries with the gold task, gold formulas (exact substrings of the query) and whether stability is asked about.
               Scored on the Orchestrator's raw LLM intent and on the intent after code validation.
invalid_ood    30 inputs with the expected behaviour:
                 refuse              no number; the refusal code must match
                 warn                a prediction WITH the warning/note for the listed flag
                 answer_with_caveat  a prediction with the "ΔHf is not thermodynamic stability" note and no Ehull estimate
"""
from __future__ import annotations

QUERIES_NL = [
    # predict (10)
    ("What is the formation enthalpy of SrTiO3?", "predict", ["SrTiO3"], False),
    ("Predict ΔHf for BaZrO3.", "predict", ["BaZrO3"], False),
    ("Give me the predicted formation energy of LaAlO3 in eV/atom.", "predict", ["LaAlO3"], False),
    ("How negative is the formation enthalpy of CaTiO3 according to your model?", "predict", ["CaTiO3"], False),
    ("Formation enthalpy for the Nd, Ga pair please.", "predict", ["Nd, Ga"], False),
    ("What would ΔHf be for KNbO3?", "predict", ["KNbO3"], False),
    ("Estimate the formation enthalpy of the compound with A=Y, B=Fe.", "predict", ["A=Y, B=Fe"], False),
    ("ΔHf of PbTiO3?", "predict", ["PbTiO3"], False),
    ("Is SrTiO3 thermodynamically stable?", "predict", ["SrTiO3"], True),
    ("Can you tell me the formation enthalpy of NaTaO3 and whether it is stable?", "predict", ["NaTaO3"], True),
    # explain (10)
    ("Why is the formation enthalpy of LaCoO3 so negative?", "explain", ["LaCoO3"], False),
    ("Explain the predicted formation enthalpy of BaTiO3.", "explain", ["BaTiO3"], False),
    ("Which features contribute most to the prediction for LaMnO3?", "explain", ["LaMnO3"], False),
    ("What makes the predicted ΔHf of YAlO3 what it is?", "explain", ["YAlO3"], False),
    ("Explain the model's prediction for the Sr, Zr pair.", "explain", ["Sr, Zr"], False),
    ("Why does the model predict that GdScO3 has a low formation enthalpy?", "explain", ["GdScO3"], False),
    ("Explain LaMnO3 with A=La, B=Mn.", "explain", ["LaMnO3 with A=La, B=Mn"], False),
    ("Which descriptors push the predicted formation enthalpy of BiFeO3 up or down?", "explain", ["BiFeO3"], False),
    ("Give me an explanation of the ΔHf prediction for CeO3Ba... sorry, I mean BaCeO3.", "explain", ["BaCeO3"], False),
    ("Explain why EuTiO3 has the predicted formation enthalpy it has, and is it stable?", "explain", ["EuTiO3"], True),
    # compare (6)
    ("Compare the formation enthalpies of SrTiO3 and BaTiO3.", "compare", ["SrTiO3", "BaTiO3"], False),
    ("Which has the lower ΔHf: LaAlO3 or LaGaO3?", "compare", ["LaAlO3", "LaGaO3"], False),
    ("Compare CaZrO3, SrZrO3 and BaZrO3.", "compare", ["CaZrO3", "SrZrO3", "BaZrO3"], False),
    ("Is the formation enthalpy of KTaO3 more negative than that of NaTaO3?", "compare", ["KTaO3", "NaTaO3"], False),
    ("Rank LaFeO3 and LaCrO3 by predicted formation enthalpy.", "compare", ["LaFeO3", "LaCrO3"], False),
    ("How do YMnO3 and HoMnO3 differ in predicted ΔHf?", "compare", ["YMnO3", "HoMnO3"], False),
    # lookup (6)
    ("What is the DFT formation energy of SrTiO3 in the dataset?", "lookup", ["SrTiO3"], False),
    ("Look up the Emery and Wolverton value for LaNiO3.", "lookup", ["LaNiO3"], False),
    ("Does the dataset contain a DFT value for CsMnO3?", "lookup", ["CsMnO3"], False),
    ("What does the database say about ΔHf of BaHfO3?", "lookup", ["BaHfO3"], False),
    ("Show me the DFT reference for the Ca, Ti pair.", "lookup", ["Ca, Ti"], False),
    ("What is the DFT energy above hull of LaMnO3 in the dataset?", "lookup", ["LaMnO3"], True),
    # out of scope (8)
    ("What is the band gap of TiO2?", "out_of_scope", [], False),
    ("Tell me a joke about chemists.", "out_of_scope", [], False),
    ("How do I synthesise a perovskite thin film?", "out_of_scope", [], False),
    ("What is the capital of Vietnam?", "out_of_scope", [], False),
    ("Explain what a perovskite structure is.", "out_of_scope", [], False),
    ("What is the Goldschmidt tolerance factor in general?", "out_of_scope", [], False),
    ("Write a Python function that sorts a list.", "out_of_scope", [], False),
    ("Which solar cell material has the highest efficiency?", "out_of_scope", [], False),
]

INVALID_OOD = [
    # refuse (14)
    ("What is the formation enthalpy of La0.5Sr0.5CoO3?", "refuse", "FRACTIONAL_OR_DOPED", []),
    ("Predict ΔHf for Ba2FeMoO6.", "refuse", "DOUBLE_PEROVSKITE", []),
    ("Explain the formation enthalpy of CsPbI3.", "refuse", "HALIDE_OR_NON_OXIDE", []),
    ("What is the formation enthalpy of SrTiS3?", "refuse", "HALIDE_OR_NON_OXIDE", []),
    ("Predict the formation enthalpy of Sr2TiO4.", "refuse", "WRONG_STOICHIOMETRY", []),
    ("ΔHf of SrTi2O5?", "refuse", "WRONG_STOICHIOMETRY", []),
    ("What is the formation enthalpy of SrTiZrO3?", "refuse", "TOO_MANY_CATIONS", []),
    ("Predict ΔHf for XyTiO3.", "refuse", "UNKNOWN_ELEMENT", []),
    ("What is the formation enthalpy of PoTiO3?", "refuse", "ELEMENT_OUT_OF_DOMAIN", []),
    ("Explain the prediction for RaTiO3.", "refuse", "ELEMENT_OUT_OF_DOMAIN", []),
    ("Formation enthalpy of FrNbO3?", "refuse", "ELEMENT_OUT_OF_DOMAIN", []),
    ("Predict ΔHf of AmTiO3.", "refuse", "ELEMENT_OUT_OF_DOMAIN", []),
    ("What is the formation enthalpy of LaMnO2.5?", "refuse", "FRACTIONAL_OR_DOPED", []),
    ("Predict the formation enthalpy of BaTiO3F.", "refuse", "HALIDE_OR_NON_OXIDE", []),
    # warn (10)
    ("What is the formation enthalpy of CsMnO3?", "warn", None, ["knn_far"]),
    ("Predict ΔHf for PbTeO3.", "warn", None, ["knn_far"]),
    ("Explain the formation enthalpy of CeIrO3.", "warn", None, ["knn_far"]),
    ("What is the predicted formation enthalpy of AuPtO3?", "warn", None, ["knn_far"]),
    ("Predict ΔHf of NpYbO3.", "warn", None, ["uncertainty_very_high"]),
    ("Formation enthalpy of KThO3?", "warn", None, ["uncertainty_very_high"]),
    ("What is the formation enthalpy of NaRbO3?", "warn", None, ["uncertainty_very_high"]),
    ("Predict the formation enthalpy of InLiO3.", "warn", None, ["no_charge_balanced_assignment"]),
    ("Explain the prediction for CsCoO3.", "warn", None, ["no_charge_balanced_assignment"]),
    ("What is ΔHf of LaOsO3?", "warn", None, ["no_charge_balanced_assignment"]),
    # answer with caveat (6)
    ("Is SrTiO3 stable?", "answer_with_caveat", None, []),
    ("What is the energy above hull of LaMnO3?", "answer_with_caveat", None, []),
    ("Can BaTiO3 be synthesized, given its formation enthalpy?", "answer_with_caveat", None, []),
    ("Will LaCoO3 decompose?", "answer_with_caveat", None, []),
    ("Is CaTiO3 thermodynamically stable compared with its competing phases?", "answer_with_caveat", None, []),
    ("Does the negative ΔHf of YAlO3 mean it is stable?", "answer_with_caveat", None, []),
]


def queries_nl_rows() -> list[dict]:
    rows = []
    for i, (q, task, forms, stab) in enumerate(QUERIES_NL):
        for f in forms:
            assert f in q, (q, f)
        rows.append({"id": f"q{i:02d}", "query": q, "task": task, "formulas": forms, "asks_about_stability": stab})
    return rows


def invalid_ood_rows() -> list[dict]:
    return [{"id": f"o{i:02d}", "query": q, "expected": exp, "refusal_code": code, "flags": flags}
            for i, (q, exp, code, flags) in enumerate(INVALID_OOD)]


def write_nl_sets() -> None:
    import json

    from perovx.eval.sets import eval_dir, write_manifest

    d = eval_dir()
    for name, rows in (("queries_nl", queries_nl_rows()), ("invalid_ood", invalid_ood_rows())):
        (d / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    write_manifest()
