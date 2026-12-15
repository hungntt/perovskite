"""YAML configs -> pydantic settings objects.

All paths in the configs are relative to the project root. The root is found by walking up from
this file until a ``pyproject.toml`` is seen; set ``PEROVX_ROOT`` to override.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


def project_root() -> Path:
    env = os.environ.get("PEROVX_ROOT")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists() and (parent / "configs").is_dir():
            return parent
    return Path.cwd()


def _load_yaml(name: str) -> dict[str, Any]:
    path = project_root() / "configs" / name
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- data.yaml
class SourceCfg(_Cfg):
    figshare_article: int
    url: str
    md5: str
    sha256: str
    rows: int
    tmp_cache: str


class PathsCfg(_Cfg):
    raw: str
    source_md: str
    processed_dir: str
    parquet: str
    csv: str
    grid: str
    manifest: str
    data_card: str


class OutlierCfg(_Cfg):
    robust_z_threshold: float


class PhysicsCfg(_Cfg):
    r_oxygen: float
    chi_oxygen: float


class SeedsCfg(_Cfg):
    folds: int


class DataConfig(_Cfg):
    version: str
    source: SourceCfg
    paths: PathsCfg
    seeds: SeedsCfg
    n_folds: int
    strict_cn: bool = False
    outlier: OutlierCfg
    physics: PhysicsCfg
    forbidden_columns: list[str]
    emery_derived_columns: list[str]
    element_groups: dict[str, list[str]]

    def path(self, key: str) -> Path:
        return project_root() / getattr(self.paths, key)


# --------------------------------------------------------------------------- features.yaml
class CompactCfg(_Cfg):
    site_properties: list[str]
    geometry_features: list[str]
    spearman_drop_threshold: float


class FeaturesConfig(_Cfg):
    magpie_preset: str
    magpie_properties: list[str]
    geometry_features: list[str]
    site_compact: CompactCfg


# --------------------------------------------------------------------------- models.yaml
class TuningCfg(_Cfg):
    n_trials: int
    inner_folds: int
    seed: int


class EnsembleCfg(_Cfg):
    k: int
    seeds: list[int]


class TargetsCfg(_Cfg):
    mae_max: float
    r2_min: float


class ApplicabilityCfg(_Cfg):
    knn_k: int
    knn_percentile: float
    std_percentile: float


class DeployedRuleCfg(_Cfg):
    compact_tolerance_mae: float


class ModelsConfig(_Cfg):
    n_jobs: int
    lightgbm_n_jobs: int
    lightgbm: dict[str, Any]
    random_forest: dict[str, Any]
    xgboost: dict[str, Any]
    tuning: TuningCfg
    ensemble: EnsembleCfg
    targets: TargetsCfg
    applicability: ApplicabilityCfg
    deployed_feature_rule: DeployedRuleCfg


@lru_cache(maxsize=None)
def data_config() -> DataConfig:
    return DataConfig(**_load_yaml("data.yaml"))


@lru_cache(maxsize=None)
def features_config() -> FeaturesConfig:
    return FeaturesConfig(**_load_yaml("features.yaml"))


@lru_cache(maxsize=None)
def models_config() -> ModelsConfig:
    return ModelsConfig(**_load_yaml("models.yaml"))


class XaiConfig(_Cfg):
    top_k: int
    additivity_tolerance: float
    permutation_repeats: int
    pdp_grid_points: int
    pdp_sample_rows: int
    top_features_plotted: int
    factor_groups: dict[str, list[str]]


@lru_cache(maxsize=None)
def xai_config() -> XaiConfig:
    return XaiConfig(**_load_yaml("xai.yaml"))


# --------------------------------------------------------------------------- llm.yaml / agents.yaml (Phases 6-7)
class LLMConfig(_Cfg):
    backend: str
    base_url: str
    model: str
    api_key_env: str
    temperature: float
    repeat_temperature: float
    seed: int
    max_tokens: int
    reasoning_effort: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
    timeout_s: float
    retry_deadline_s: float
    format_retries: int
    concurrency: int
    cache_path: str
    trace_dir: str
    judge: dict[str, Any] = Field(default_factory=dict)
    benchmark_models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    jury: dict[str, Any] = Field(default_factory=dict)


class AgentsConfig(_Cfg):
    top_k: int
    top_scored: int
    min_top3_named: int
    max_revisions: int
    compare_max: int
    number_tolerance: float
    direction_phrases: dict[str, list[str]]
    causal_lexicon: list[str]
    stability_lexicon: list[str]
    stability_caveats: list[str]
    ood_keywords: dict[str, list[str]]


@lru_cache(maxsize=None)
def llm_config() -> LLMConfig:
    return LLMConfig(**_load_yaml("llm.yaml"))


_PER_MODEL_KEYS = {"reasoning_effort", "extra_body", "max_tokens", "temperature", "repeat_temperature", "timeout_s"}


def llm_config_for(model: str | None = None) -> LLMConfig:
    """The LLM settings for one model of the comparison (``benchmark_models``); ``None`` = the deliverable model."""
    cfg = llm_config()
    if model is None or model == cfg.model:
        over = cfg.benchmark_models.get(cfg.model, {})
        model = cfg.model
    elif model in cfg.benchmark_models:
        over = cfg.benchmark_models[model]
    else:
        raise ValueError(f"model {model!r} is not in configs/llm.yaml benchmark_models ({', '.join(cfg.benchmark_models)})")
    bad = set(over) - _PER_MODEL_KEYS
    if bad:
        raise ValueError(f"benchmark_models.{model}: unsupported keys {sorted(bad)}")
    return cfg.model_copy(update={"model": model, **over})


def judge_config() -> LLMConfig:
    """The evaluation judge's settings (``judge`` in configs/llm.yaml; the deliverable model if unset)."""
    cfg = llm_config()
    bad = set(cfg.judge) - _PER_MODEL_KEYS - {"model"}
    if bad:
        raise ValueError(f"judge: unsupported keys {sorted(bad)}")
    return cfg.model_copy(update=dict(cfg.judge))


def jury_judges() -> dict[str, str]:
    """Judge model -> family, in config order (``jury.judges`` in configs/llm.yaml)."""
    return {m: v["family"] for m, v in llm_config().jury.get("judges", {}).items()}


def jury_judge_config(model: str) -> LLMConfig:
    """Settings of one jury judge: the main settings with the judge's overrides (``family`` is not an LLM setting)."""
    cfg = llm_config()
    judges = cfg.jury.get("judges", {})
    if model not in judges:
        raise ValueError(f"{model!r} is not a jury judge in configs/llm.yaml ({', '.join(judges)})")
    over = {k: v for k, v in judges[model].items() if k != "family"}
    bad = set(over) - _PER_MODEL_KEYS
    if bad:
        raise ValueError(f"jury.judges.{model}: unsupported keys {sorted(bad)}")
    return cfg.model_copy(update={"model": model, **over})


def model_family(model: str) -> str | None:
    """Family of a generator (``jury.families``) or of a judge (``jury.judges``)."""
    jury = llm_config().jury
    return jury.get("families", {}).get(model) or jury.get("judges", {}).get(model, {}).get("family")


def benchmark_models() -> list[str]:
    """Models of the comparison, deliverable model first."""
    cfg = llm_config()
    return [cfg.model] + [m for m in cfg.benchmark_models if m != cfg.model]


@lru_cache(maxsize=None)
def agents_config() -> AgentsConfig:
    return AgentsConfig(**_load_yaml("agents.yaml"))
