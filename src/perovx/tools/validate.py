"""Validation flags for a parsed composition. These are flags, not refusals: refusals come from the parser."""
from __future__ import annotations

from pydantic import BaseModel
from pymatgen.core import Element

from perovx.data.geometry_rules import features_from_symbols, oxidation_map
from perovx.tools.formula import ParsedComposition, domain_elements


class Validation(BaseModel):
    elements_in_domain: bool
    magpie_available: bool
    oxidation_map: dict[str, int] | None   # symmetric element -> state map with n + m = 6, from the structure-free rule
    common_states_balanced: bool           # n + m = 6 reachable with common oxidation states only
    states_observed_in_icsd: bool          # the rule-assigned states are both listed as ICSD-observed for their elements
    flags: list[str]
    notes: list[str]


def validate(parsed: ParsedComposition) -> Validation:
    if not parsed.ok:
        raise ValueError("validate() needs a successfully parsed composition")
    a, b = parsed.orders[0]
    elems = {a, b}
    in_domain = elems <= domain_elements()
    s = features_from_symbols(a, b)
    magpie = bool(all(s[c] == s[c] for c in s.index if c[:2] in ("A_", "B_")))  # no NaN in the Magpie columns
    omap = oxidation_map(a, b)
    common = {e: set(Element(e).common_oxidation_states) for e in elems}
    ea, eb = (a, b)
    common_ok = any((6 - n) in common[eb] for n in common[ea]) if a != b else 3 in common[a]
    icsd = all(omap[e] in set(Element(e).icsd_oxidation_states) for e in elems) if omap else False
    flags, notes = [], []
    if omap is None:
        flags.append("no_charge_balanced_assignment")
        notes.append("No oxidation-state pair with n + m = 6 (among known states with a Shannon radius) exists for these cations; "
                     "the oxidation-state and radius-based features are undefined and the prediction rests on the element properties alone.")
    elif not icsd:
        shown = ", ".join(f"{e}{omap[e]}+" for e in sorted(elems))
        notes.append(f"The assigned oxidation states ({shown}) are not both observed for these elements in the ICSD-derived tables, "
                     "so this composition is chemically unusual.")
    return Validation(elements_in_domain=in_domain, magpie_available=magpie, oxidation_map=omap, common_states_balanced=bool(common_ok),
                      states_observed_in_icsd=bool(icsd), flags=flags, notes=notes)
