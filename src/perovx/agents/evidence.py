"""EvidencePack: the only material an LLM may use to explain a prediction (SHAP + descriptors + DFT reference + glossary).

Every number is formatted here by code; the prompt tells the LLM to copy numbers verbatim, and the Critic checks every number
in the prose against the numbers that occur in the serialised pack. Evidence ids: ``shap:<feature_id>``,
``glossary:<feature_id>``, ``descriptor:<name>``, ``dft:<composition_key>``.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from perovx.agents.llm import to_json
from perovx.runtime import ToolOutputs
from perovx.tools.policy import WARNING_FLAGS
from perovx.tools.render import fmt, fmt_shap, fmt_value, prediction_kind_text

DESCRIPTOR_LABELS = {
    "t_sf": ("t_sf", "Goldschmidt tolerance factor t"),
    "tau_sf": ("tau_sf", "Bartel tolerance factor τ"),
    "rA_sf": ("rA_sf", "Shannon ionic radius of the A-site cation (Å)"),
    "rB_sf": ("rB_sf", "Shannon ionic radius of the B-site cation (Å)"),
    "mu_sf": ("rB_sf", "Octahedral factor μ = rB / rO"),
    "oxA_sf": ("oxA_sf", "Oxidation state of the A-site cation"),
    "oxB_sf": ("oxA_sf", "Oxidation state of the B-site cation"),
}
GLOBAL_TREND_TEXT = {1: "across the dataset, larger values tend to push the predicted ΔHf up",
                     -1: "across the dataset, larger values tend to push the predicted ΔHf down",
                     0: "no clear monotone trend across the dataset"}


class ShapEvidence(BaseModel):
    evidence_id: str
    feature_id: str
    label: str
    rank: int
    value: str
    shap: str
    abs_shap: str
    direction: Literal["raises", "lowers"]
    direction_phrase: str


class DescriptorEvidence(BaseModel):
    evidence_id: str
    name: str
    glossary_feature_id: str
    label: str
    value: str


class GlossaryEvidence(BaseModel):
    evidence_id: str
    feature_id: str
    label: str
    definition: str
    unit: str
    source: str
    model_global_trend: str | None
    chem_expected_trend: str | None


class OrderEvidence(BaseModel):
    A: str
    B: str
    predicted_dhf: str
    uncertainty_level: str


class DFTEvidence(BaseModel):
    evidence_id: str
    statement: str
    values: list[str]


class WarningEvidence(BaseModel):
    code: str
    severity: str
    text: str


class ChemConflictEvidence(BaseModel):
    feature_id: str
    label: str
    note: str


class EvidencePack(BaseModel):
    composition: str
    composition_key: str
    reported_order: str
    how_order_was_chosen: str
    prediction_kind: str
    predicted_dhf: str
    unit: str
    uncertainty_level: str
    uncertainty_note: str
    other_orders: list[OrderEvidence]
    model_average_dhf: str
    shap_top: list[ShapEvidence]
    descriptors: list[DescriptorEvidence]
    glossary: list[GlossaryEvidence]
    dft_reference: DFTEvidence | None
    warnings: list[WarningEvidence]
    chem_conflicts: list[ChemConflictEvidence]
    user_asked_about_stability: bool
    allowed_evidence_ids: list[str]

    def to_prompt_json(self) -> str:
        return to_json(self)


def fmt_descriptor(name: str, v: float) -> str:
    """Oxidation states as integers; tolerance factors, mu and radii with 3 decimals (t = 1.002, not "1")."""
    return f"{v:.0f}" if name.startswith("ox") else f"{v:.3f}"


_NUM = re.compile(r"(?<![A-Za-z_])[-+−]?\d+(?:\.\d+)?")


def numbers_in(text: str) -> list[tuple[float, int]]:
    """(value, decimals) of the numbers in a piece of evidence JSON."""
    out = []
    for m in _NUM.finditer(text):
        tok = m.group(0).replace("−", "-")
        dec = len(tok.split(".")[1]) if "." in tok else 0
        out.append((float(tok), dec))
    return out


def build_pack(tools: ToolOutputs, question: str = "", k: int | None = None) -> EvidencePack:
    from perovx.config import agents_config
    from perovx.tools.render import DIRECTION_TEXT, HOW
    from perovx.xai.chem_rules import conflicts

    if tools.refused or tools.evidence is None:
        raise ValueError("an evidence pack needs a prediction with SHAP evidence")
    k = k or agents_config().top_k
    p, ev, gl = tools.prediction, tools.evidence, None
    from perovx.xai.glossary import load_glossary

    gl = load_glossary()
    a, b = p.chosen
    shap = [ShapEvidence(evidence_id=f"shap:{it.feature_id}", feature_id=it.feature_id, label=it.label_en, rank=it.rank,
                         value=fmt_value(it.value), shap=fmt_shap(it.shap), abs_shap=fmt(abs(it.shap)), direction=it.direction,
                         direction_phrase=DIRECTION_TEXT[it.direction])
            for it in ev.shap_top[:k]]
    desc = [DescriptorEvidence(evidence_id=f"descriptor:{name}", name=name, glossary_feature_id=DESCRIPTOR_LABELS[name][0],
                               label=DESCRIPTOR_LABELS[name][1], value=fmt_descriptor(name, v))
            for name, v in sorted(ev.descriptors.items()) if v is not None and name in DESCRIPTOR_LABELS]
    gl_ids = list(dict.fromkeys([s.feature_id for s in shap] + [d.glossary_feature_id for d in desc]))
    glossary = []
    for fid in gl_ids:
        e = gl.get(fid)
        sign = (e.global_trend or {}).get("sign")
        glossary.append(GlossaryEvidence(evidence_id=f"glossary:{fid}", feature_id=fid, label=e.label_en, definition=e.definition,
                                         unit=e.unit, source=e.source, model_global_trend=GLOBAL_TREND_TEXT.get(sign),
                                         chem_expected_trend=e.chem_expected_trend))
    dft = None
    if tools.dft is not None and tools.dft.in_dataset:
        dft = DFTEvidence(evidence_id=f"dft:{p.composition_key}", statement=tools.dft.statement_en,
                          values=[f"{o.A}{o.B}O3 (A={o.A}, B={o.B}): {fmt(o.dhf)} eV/atom" for o in tools.dft.orders if o.has_label])
    warns = [WarningEvidence(code=m.code, severity=m.severity, text=m.en) for m in tools.policy.messages]
    cc = [ChemConflictEvidence(feature_id=c.feature_id, label=gl.label(c.feature_id),
                               note=(f"The chemists' usual trend for this feature ({c.chem_expected_trend} ΔHf when it increases) would "
                                     f"suggest that this value {c.expected_direction} ΔHf, but the model's attribution {c.shap_direction} "
                                     "the predicted ΔHf. Say that the model's attribution differs from the usual chemical trend."))
          for c in conflicts(ev.shap_top, gl, top=agents_config().top_scored)]
    ids = [s.evidence_id for s in shap] + [g.evidence_id for g in glossary] + [d.evidence_id for d in desc] + ([dft.evidence_id] if dft else [])
    return EvidencePack(
        composition=p.formula, composition_key=p.composition_key, reported_order=f"A={a}, B={b}", how_order_was_chosen=HOW[p.chosen_by],
        prediction_kind=prediction_kind_text(p), predicted_dhf=fmt(p.dhf_pred), unit="eV/atom", uncertainty_level=p.uncertainty_level,
        uncertainty_note="a relative level from the spread of the ensemble members, not a confidence interval",
        other_orders=[OrderEvidence(A=o.A, B=o.B, predicted_dhf=fmt(o.mean), uncertainty_level=o.uncertainty_level) for o in p.other_orders],
        model_average_dhf=fmt(ev.base_value), shap_top=shap, descriptors=desc, glossary=glossary, dft_reference=dft, warnings=warns,
        chem_conflicts=cc, user_asked_about_stability=bool(tools.policy.stability_question), allowed_evidence_ids=ids)


def warning_flags(tools: ToolOutputs) -> list[str]:
    """Flags that every answer must echo as a warning."""
    return [f for f in tools.prediction.ad_flags if f in WARNING_FLAGS] if tools.prediction else []
