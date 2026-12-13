"""SystemContext: one object per process that owns everything the tools need (addendum 2, Phase 4.1).

The router (bundles loaded lazily, LRU-cached), the glossary, the DFT lookup tables and the pair grid live here. The agents, the
evaluation runner, the notebook and the CLI all go through one context, so a bundle is loaded at most once per process.

``run_tools(text)`` is the deterministic tool chain (parse -> validate -> predict -> lookup -> policy -> SHAP). A refusal returns
before anything heavy is imported or loaded.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from perovx.tools import formula

if TYPE_CHECKING:  # pragma: no cover
    from perovx.models.router import ModelRouter
    from perovx.tools.explain import ExplanationEvidence
    from perovx.tools.lookup import DFTLookup
    from perovx.tools.policy import PolicyDecision
    from perovx.tools.predict import Prediction
    from perovx.tools.validate import Validation


class ToolOutputs(BaseModel):
    """Everything the deterministic tools produced for one composition. Every number in a final answer comes from here."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    parsed: formula.ParsedComposition
    validation: Any = None        # Validation
    prediction: Any = None        # Prediction
    dft: Any = None               # DFTLookup
    policy: Any = None            # PolicyDecision
    evidence: Any = None          # ExplanationEvidence (SHAP top-k of the reported order)
    timings_s: dict[str, float] = {}

    @property
    def refused(self) -> bool:
        return not self.parsed.ok

    def dump(self) -> dict:
        out = {"parsed": self.parsed.model_dump()}
        for k in ("validation", "prediction", "dft", "policy", "evidence"):
            v = getattr(self, k)
            out[k] = v.model_dump() if v is not None else None
        out["timings_s"] = dict(self.timings_s)
        return out


class SystemContext:
    def __init__(self, max_cached: int = 8):
        self.max_cached = max_cached
        self._router: ModelRouter | None = None

    # ------------------------------------------------------------------ shared state (lazy)
    @property
    def router(self) -> "ModelRouter":
        if self._router is None:
            from perovx.models.router import ModelRouter

            self._router = ModelRouter(max_cached=self.max_cached)
        return self._router

    @property
    def glossary(self):
        from perovx.xai.glossary import load_glossary

        return load_glossary()

    def warm(self, keys: list[str] | None = None, bundles: list[str] | None = None, variant: str | None = None) -> list[str]:
        """Preload the bundles a run will need: those routed to by ``keys`` and/or named in ``bundles``."""
        names = list(bundles or [])
        for k in keys or []:
            names.append(self.router.route(k, variant).bundle_name)
        names = list(dict.fromkeys(names))
        for n in names:
            self.router.bundle(n)
        from perovx.tools.lookup import lookup_dft

        lookup_dft("Sr|Ti")  # loads the lookup tables once
        return names

    # ------------------------------------------------------------------ tool chain
    def parse(self, text: str) -> formula.ParsedComposition:
        return formula.parse(text)

    def run_tools(self, text: str | formula.ParsedComposition, question: str = "", variant: str | None = None,
                  explain: bool = True, k: int | None = None) -> ToolOutputs:
        t0 = time.perf_counter()
        parsed = text if isinstance(text, formula.ParsedComposition) else formula.parse(text)
        timings = {"parse": time.perf_counter() - t0}
        if not parsed.ok:
            return ToolOutputs(parsed=parsed, timings_s=timings)
        from perovx.tools import explain as explain_tool
        from perovx.tools import lookup, policy, validate
        from perovx.tools import predict as predict_tool
        from perovx.config import xai_config

        t = time.perf_counter()
        val = validate.validate(parsed)
        timings["validate"] = time.perf_counter() - t
        t = time.perf_counter()
        pred = predict_tool.predict(parsed, router=self.router, variant=variant)
        timings["predict"] = time.perf_counter() - t
        t = time.perf_counter()
        look = lookup.lookup_dft(parsed.composition_key)
        timings["lookup"] = time.perf_counter() - t
        pol = policy.decide(f"{question} {parsed.input}", pred.ad_flags + [f for f in val.flags if f not in pred.ad_flags])
        ev = None
        if explain:
            t = time.perf_counter()
            ev = explain_tool.shap_top(pred, k=k or xai_config().top_k, router=self.router)
            timings["shap"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        return ToolOutputs(parsed=parsed, validation=val, prediction=pred, dft=look, policy=pol, evidence=ev, timings_s=timings)


_DEFAULT: SystemContext | None = None


def default_context() -> SystemContext:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = SystemContext()
    return _DEFAULT
