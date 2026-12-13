"""Deterministic text for `perovx predict` and for the agents' final responses. All numbers are formatted here, from tool
output only. This is also the deterministic SHAP text that the agent fallback reuses (`shap_sentences`)."""
from __future__ import annotations

from perovx.tools.explain import ExplanationEvidence, LabelledShapItem
from perovx.tools.formula import ParsedComposition
from perovx.tools.lookup import DFTLookup
from perovx.tools.policy import PolicyDecision
from perovx.tools.predict import Prediction
from perovx.tools.validate import Validation

GROUP_LABEL = {"lanthanides": "lanthanides", "actinides": "actinides", "tm3d": "3d transition metals",
               "alkali_alkaline_earth": "alkali and alkaline-earth metals", "noble_4d5d": "4d/5d noble metals"}
UNIT = "eV/atom"
SEVERITY_LABEL = {"strong": "STRONG WARNING", "warning": "WARNING", "note": "NOTE"}
DIRECTION_TEXT = {"raises": "raises the predicted ΔHf", "lowers": "lowers the predicted ΔHf"}
HOW = {"min": "the lower of the two predicted orders", "user": "the order you specified", "single": "single order (A2O3)"}


def fmt(x: float, digits: int = 3) -> str:
    """The one number format used in every response (eV/atom values)."""
    return f"{x:.{digits}f}"


def fmt_shap(x: float) -> str:
    return f"{x:+.3f}"


def fmt_value(x: float | None) -> str:
    """Feature values: 3 significant digits, no exponent (a melting temperature of 1193 K prints as 1193)."""
    if x is None:
        return "undefined"
    return f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}"


def render_refusal(parsed: ParsedComposition) -> str:
    return f"Cannot answer: {parsed.refusal_code}. {parsed.refusal_message} No number is produced."


def prediction_kind_text(pred: Prediction) -> str:
    if pred.prediction_kind == "out_of_fold":
        return "model prediction made without this compound in training (out-of-fold model)"
    if pred.prediction_kind == "deployed":
        return "made by the deployed model; the composition has no DFT value in the dataset, so it was not in the training data"
    group = pred.prediction_kind[len("leaveout_"):]
    return f"made by the model trained without {GROUP_LABEL.get(group, group)}"


def prediction_line(pred: Prediction) -> str:
    a, b = pred.chosen
    return (f"Predicted formation enthalpy (ΔHf): {fmt(pred.dhf_pred)} {UNIT} [order A={a}, B={b}; {HOW[pred.chosen_by]}; "
            f"{prediction_kind_text(pred)}]. Uncertainty: {pred.uncertainty_level} (a relative level from the ensemble spread, "
            f"not a confidence interval).")


def other_order_lines(pred: Prediction) -> list[str]:
    return [f"Other order (A={o.A}, B={o.B}): {fmt(o.mean)} {UNIT} (uncertainty: {o.uncertainty_level})" for o in pred.other_orders]


ROMAN = {4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X", 11: "XI", 12: "XII"}


def cn_note(pred: Prediction) -> str | None:
    o = pred.chosen_order
    if not o.radius_cn_fallback:
        return None
    parts = []
    if o.rA_cn is not None and o.rA_cn != 12:
        parts.append(f"A site ({o.A}) at CN {ROMAN.get(o.rA_cn, o.rA_cn)} instead of XII")
    if o.rB_cn is not None and o.rB_cn != 6:
        parts.append(f"B site ({o.B}) at CN {ROMAN.get(o.rB_cn, o.rB_cn)} instead of VI")
    return "Shannon radius taken at the nearest available coordination number: " + "; ".join(parts) + "."


def warning_lines(policy: PolicyDecision, validation: Validation | None = None, pred: Prediction | None = None) -> list[str]:
    out = [f"{SEVERITY_LABEL[m.severity]}: {m.en}" for m in policy.messages]
    if validation and validation.notes and not any(m.code == "no_charge_balanced_assignment" for m in policy.messages):
        out += [f"NOTE: {n}" for n in validation.notes]
    note = cn_note(pred) if pred is not None else None
    if note:
        out.append(f"NOTE: {note}")
    return out


def stability_lines(policy: PolicyDecision, lookup: DFTLookup) -> list[str]:
    if not policy.stability_question:
        return []
    out = [policy.stability_note_en]
    ehull = [f"{o.A}{o.B}O3 {fmt(o.ehull_ref)} {UNIT}" for o in lookup.orders if o.ehull_ref is not None]
    if ehull:
        out.append(f"Reference only (not predicted): DFT energy above hull from the dataset: {'; '.join(ehull)}.")
    return out


def shap_item_line(it: LabelledShapItem) -> str:
    return f"{it.rank}. {it.label_en} (value {fmt_value(it.value)}): {fmt_shap(it.shap)} {UNIT}, {DIRECTION_TEXT[it.direction]}"


def shap_sentences(evidence: ExplanationEvidence, k: int = 3) -> list[str]:
    """Deterministic explanation sentences for the top-k SHAP items (the agents' fallback text)."""
    out = []
    for it in evidence.shap_top[:k]:
        out.append(f"The {it.label_en[0].lower() + it.label_en[1:]} (value {fmt_value(it.value)}) {DIRECTION_TEXT[it.direction]} "
                   f"by {fmt(abs(it.shap))} {UNIT} relative to the model's average prediction.")
    return out


def render_prediction(parsed: ParsedComposition, pred: Prediction, lookup: DFTLookup, policy: PolicyDecision,
                      validation: Validation | None = None, evidence: ExplanationEvidence | None = None) -> str:
    L = [f"{pred.formula}  (composition {pred.composition_key})", "", prediction_line(pred)]
    L += other_order_lines(pred)
    L += ["", lookup.statement_en]
    st = stability_lines(policy, lookup)
    if st:
        L += [""] + st
    L += warning_lines(policy, validation, pred)
    if evidence:
        L += ["", "Features that contribute most to the model's prediction (SHAP, this order):"]
        L += ["  " + shap_item_line(it) for it in evidence.shap_top]
    return "\n".join(L)
