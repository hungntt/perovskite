"""ModelRouter: pick the model bundle whose training data does not contain the composition being predicted.

A labelled composition goes to the fold model that held it out (`prediction_kind = "out_of_fold"`). A composition with
no DFT label (7 of them in the grid) goes to `deployed` (`"deployed"`). With ``variant="leaveout_<group>"`` the P5
leave-out ensemble of that element group is used (`prediction_kind = "leaveout_<group>"`); ``variant="deployed"`` forces
the all-data model for sanity checks.

Bundles are loaded lazily, cached per process (LRU, ``max_cached`` bundles of ~0.2-0.3 GB each) and run with
n_jobs=1. `route()` never loads a model.
"""
from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from perovx.config import data_config
from perovx.data.build import load_fold_map
from perovx.models.export import ModelBundle, load_bundle, models_dir


@dataclass(frozen=True)
class Route:
    bundle_name: str
    prediction_kind: str  # out_of_fold | deployed | leaveout_<group>
    trained_on_this_composition: bool


def normalise_key(composition_key: str) -> str:
    parts = [p.strip() for p in composition_key.replace("-", "|").split("|") if p.strip()]
    if not 1 <= len(parts) <= 2:
        raise ValueError(f"not a composition key: {composition_key!r}")
    return "|".join(sorted(parts * 2 if len(parts) == 1 else parts))


class ModelRouter:
    def __init__(self, root: Path | None = None, max_cached: int = 4):
        self.root = Path(root) if root else models_dir()
        self.max_cached = max_cached
        self._fold_of: dict[str, int] | None = None
        self._bundles: OrderedDict[str, ModelBundle] = OrderedDict()
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- routing (no model is loaded)
    @property
    def fold_of(self) -> dict[str, int]:
        if self._fold_of is None:
            self._fold_of = load_fold_map()
        return self._fold_of

    def has_label(self, composition_key: str) -> bool:
        return normalise_key(composition_key) in self.fold_of

    def route(self, composition_key: str, variant: str | None = None) -> Route:
        key = normalise_key(composition_key)
        labelled = key in self.fold_of
        if variant is None:
            if labelled:
                return Route(f"fold{self.fold_of[key]}", "out_of_fold", False)
            return Route("deployed", "deployed", False)
        if variant == "deployed":
            return Route("deployed", "deployed", labelled)
        if variant.startswith("leaveout_"):
            group = variant[len("leaveout_"):]
            groups = data_config().element_groups
            if group not in groups:
                raise ValueError(f"unknown element group {group!r}; known: {sorted(groups)}")
            held_out = any(e in groups[group] for e in key.split("|"))
            return Route(variant, variant, labelled and not held_out)
        raise ValueError(f"unknown variant {variant!r}")

    def metadata(self, bundle_name: str) -> dict:
        """The bundle's metadata.json without loading the models."""
        return json.loads((self.root / bundle_name / "metadata.json").read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- loading (lazy, cached)
    def bundle(self, name: str) -> ModelBundle:
        with self._lock:
            if name in self._bundles:
                self._bundles.move_to_end(name)
                return self._bundles[name]
            b = load_bundle(name)
            self._bundles[name] = b
            while len(self._bundles) > self.max_cached:
                self._bundles.popitem(last=False)
            return b

    def for_composition(self, composition_key: str, variant: str | None = None) -> tuple[ModelBundle, str]:
        r = self.route(composition_key, variant)
        return self.bundle(r.bundle_name), r.prediction_kind
