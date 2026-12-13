"""LLM client for an OpenAI-compatible server (default: the Alliance Aleph gateway, vLLM backend).

* Every call returns JSON validated against a pydantic schema (``response_format = json_schema``, strict). No native tool calls:
  the model chooses, Python dispatches.
* On a validation error the request is re-asked with the error appended (``format_retries`` times), then ``LLMFormatError``.
* 503 (model scaled to zero / not ready / no capacity), 429 and network errors are retried with back-off until
  ``retry_deadline_s``; 400 and 404 are never retried.
* Every response is cached on disk (SQLite) under a hash of model, messages, schema, temperature, seed, max_tokens, reasoning
  effort and extra_body, so evaluation runs replay for free. Every call (cached or not) is logged to a JSONL trace with tokens
  and latency.
* The API key comes from the environment variable named in ``configs/llm.yaml`` or from a git-ignored ``.env``. It is never
  printed or logged.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from perovx.config import LLMConfig, llm_config, project_root

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLMFormatError(LLMError):
    """The model did not return valid JSON for the schema after the allowed retries."""


class LLMUnavailable(LLMError):
    """The server stayed unavailable (503/429/network) until the retry deadline."""


# ---------------------------------------------------------------------------------------------- key
def load_api_key(env_name: str) -> tuple[str, str]:
    """(key, source) where source is "env" or ".env". Raises LLMError if missing. The key is never printed."""
    v = os.environ.get(env_name)
    if v:
        return v, "env"
    p = project_root() / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(f"{env_name}="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val, ".env"
    raise LLMError(f"no API key: set {env_name} in the environment or in {p} (git-ignored)")


# ---------------------------------------------------------------------------------------------- schema
def strict_schema(model: type[BaseModel]) -> dict:
    """JSON schema for structured output: every object closed (additionalProperties false) with all fields required."""
    schema = model.model_json_schema()

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for k in ("title", "default"):
                if k in node and not isinstance(node[k], dict):
                    node.pop(k)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    return schema


def schema_problems(schema: dict) -> list[str]:
    """Constructs that strict structured output does not allow (a test walks every schema sent to the API)."""
    bad = []

    def walk(node, path):
        if isinstance(node, dict):
            if node.get("type") == "object":
                if "properties" not in node:
                    bad.append(f"{path}: open object (dict field)")
                elif node.get("additionalProperties") is not False:
                    bad.append(f"{path}: additionalProperties not false")
                elif set(node.get("required", [])) != set(node["properties"]):
                    bad.append(f"{path}: not every property required")
            if isinstance(node.get("additionalProperties"), dict):
                bad.append(f"{path}: mapping (additionalProperties schema)")
            for k in ("minimum", "maximum", "minLength", "maxLength", "pattern"):
                if k in node:
                    bad.append(f"{path}: {k}")
            for k, v in node.items():
                walk(v, f"{path}/{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    walk(schema, "#")
    return bad


# ---------------------------------------------------------------------------------------------- cache + trace
class DiskCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, response TEXT NOT NULL, created TEXT NOT NULL)")
        self._db.commit()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT response FROM calls WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, response: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO calls VALUES (?, ?, ?)",
                             (key, json.dumps(response, sort_keys=True), datetime.now(timezone.utc).isoformat()))
            self._db.commit()


@dataclass
class CallRecord:
    purpose: str
    model: str
    key: str
    cached: bool
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    attempts: int = 1
    format_retries: int = 0
    system_fingerprint: str | None = None
    gpu: str | None = None
    node: str | None = None
    error: str | None = None
    trace_id: str | None = None
    extra: dict = field(default_factory=dict)


class Tracer:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"llm_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"
        self._lock = threading.Lock()

    def write(self, rec: CallRecord) -> None:
        d = {"ts": datetime.now(timezone.utc).isoformat(), **rec.__dict__}
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(d, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------------------------- client
def _retry_after(exc) -> float | None:
    try:
        v = exc.response.headers.get("retry-after")
        return float(v) if v else None
    except Exception:
        return None


class LLMClient:
    """``complete_json(messages, Schema, purpose=..., temperature=..., seed=...) -> (Schema instance, CallRecord)``."""

    def __init__(self, cfg: LLMConfig | None = None, cache: DiskCache | None = None, tracer: Tracer | None = None,
                 offline: bool = False):
        self.cfg = cfg or llm_config()
        root = project_root()
        self.cache = cache or DiskCache(root / self.cfg.cache_path)
        self.tracer = tracer or Tracer(root / self.cfg.trace_dir)
        self.offline = offline            # cache only: a miss raises (replaying an evaluation)
        self._client = None
        self.key_source: str | None = None
        self.records: list[CallRecord] = []
        self._rec_lock = threading.Lock()

    @property
    def model(self) -> str:
        return self.cfg.model

    def _sdk(self):
        if self._client is None:
            from openai import OpenAI

            key, self.key_source = load_api_key(self.cfg.api_key_env)
            self._client = OpenAI(base_url=self.cfg.base_url, api_key=key, max_retries=0, timeout=self.cfg.timeout_s)
        return self._client

    # ------------------------------------------------------------------ request
    def _body(self, messages: list[dict], schema_name: str, schema: dict, temperature: float, seed: int,
              max_tokens: int | None, reasoning_effort: str | None) -> dict:
        extra = dict(self.cfg.extra_body)
        if reasoning_effort is not None:
            extra["reasoning_effort"] = reasoning_effort
        return {
            "model": self.cfg.model, "messages": messages, "temperature": temperature, "seed": seed,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}},
            "extra_body": extra,
        }

    @staticmethod
    def cache_key(body: dict) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _send(self, body: dict) -> tuple[dict, int]:
        """Raw call with bounded retries on 503/429/network errors. Returns (response dict, attempts)."""
        import openai

        deadline = time.monotonic() + self.cfg.retry_deadline_s
        attempt, backoff = 0, 5.0
        while True:
            attempt += 1
            try:
                kw = {k: v for k, v in body.items() if k != "extra_body"}
                r = self._sdk().chat.completions.create(**kw, extra_body=body["extra_body"] or None)
                return r.model_dump(), attempt
            except (openai.BadRequestError, openai.NotFoundError, openai.AuthenticationError, openai.PermissionDeniedError):
                raise
            except openai.APIStatusError as e:
                if e.status_code not in (429, 500, 502, 503, 504):
                    raise
                wait = _retry_after(e) or backoff
                code = "429" if e.status_code == 429 else str(e.status_code)
            except (openai.APIConnectionError, openai.APITimeoutError):
                wait, code = backoff, "network"
            if time.monotonic() + wait > deadline:
                raise LLMUnavailable(f"server unavailable ({code}) until the {self.cfg.retry_deadline_s:.0f} s deadline")
            time.sleep(wait + random.uniform(0, 1))
            backoff = min(backoff * 2, 120.0)

    def complete_json(self, messages: list[dict], schema: type[T], *, purpose: str = "", temperature: float | None = None,
                      seed: int | None = None, max_tokens: int | None = None, reasoning_effort: str | None = "config",
                      trace_id: str | None = None) -> tuple[T, CallRecord]:
        temperature = self.cfg.temperature if temperature is None else temperature
        seed = self.cfg.seed if seed is None else seed
        effort = self.cfg.reasoning_effort if reasoning_effort == "config" else reasoning_effort
        sch = strict_schema(schema)
        msgs = list(messages)
        total = CallRecord(purpose=purpose, model=self.cfg.model, key="", cached=True, latency_s=0.0, trace_id=trace_id)
        last_err = None
        for fr in range(self.cfg.format_retries + 1):
            body = self._body(msgs, schema.__name__, sch, temperature, seed, max_tokens, effort)
            key = self.cache_key(body)
            total.key = key
            hit = self.cache.get(key)
            if hit is None:
                if self.offline:
                    raise LLMError(f"offline mode: no cached response for {purpose} ({key[:12]})")
                t = time.perf_counter()
                try:
                    resp, attempts = self._send(body)
                except Exception as e:  # recorded, then re-raised
                    total.error = f"{type(e).__name__}: {str(e)[:300]}"
                    total.latency_s += time.perf_counter() - t
                    self._log(total)
                    raise
                resp["_latency_s"] = time.perf_counter() - t   # stored, so replays report the original latency
                self.cache.put(key, resp)
                total.cached = False
                total.attempts += attempts - 1
            else:
                resp = hit
            total.latency_s += float(resp.get("_latency_s", 0.0))
            u = resp.get("usage") or {}
            total.prompt_tokens += int(u.get("prompt_tokens") or 0)
            total.completion_tokens += int(u.get("completion_tokens") or 0)
            total.reasoning_tokens += int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
            total.system_fingerprint = resp.get("system_fingerprint")
            res = resp.get("resources") or {}
            total.gpu, total.node = res.get("gpu_product"), res.get("node")
            choice = (resp.get("choices") or [{}])[0]
            content = ((choice.get("message") or {}).get("content")) or ""
            finish = choice.get("finish_reason")
            try:
                if finish == "length":
                    raise ValueError("the output was cut off at max_tokens")
                obj = schema.model_validate_json(_strip_fences(content))
                total.format_retries = fr
                self._log(total)
                return obj, total
            except (ValidationError, ValueError) as e:
                last_err = str(e)[:1500]
                msgs = list(messages) + [
                    {"role": "assistant", "content": content[:6000]},
                    {"role": "user", "content": "That output is not valid for the required JSON schema. Error:\n"
                                                f"{last_err}\nReturn only the corrected JSON object."}]
        total.format_retries = self.cfg.format_retries
        total.error = f"LLMFormatError: {last_err}"
        self._log(total)
        raise LLMFormatError(f"{purpose}: invalid JSON after {self.cfg.format_retries} retries: {last_err}")

    def _log(self, rec: CallRecord) -> None:
        self.tracer.write(rec)
        with self._rec_lock:
            self.records.append(rec)

    # ------------------------------------------------------------------ health check
    def check(self) -> dict:
        """One tiny request (not cached). Returns key source, answering model, tokens, latency, GPU. Never the key."""
        class Ok(BaseModel):
            ok: bool

        # 512 tokens: reasoning models (gpt-oss) spend part of max_tokens on reasoning before the answer
        body = self._body([{"role": "user", "content": 'Return {"ok": true}.'}], "Ok", strict_schema(Ok), 0.0, 0, 512,
                          self.cfg.reasoning_effort)
        body["messages"][0]["content"] += f" (check {uuid.uuid4().hex[:8]})"
        t = time.perf_counter()
        resp, attempts = self._send(body)
        u = resp.get("usage") or {}
        res = resp.get("resources") or {}
        return {"key_source": self.key_source, "base_url": self.cfg.base_url, "model": resp.get("model"),
                "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                "latency_s": round(time.perf_counter() - t, 2), "attempts": attempts, "gpu": res.get("gpu_product"),
                "system_fingerprint": resp.get("system_fingerprint"),
                "content_ok": _ok(Ok, resp)}


def _ok(schema, resp: dict) -> bool:
    try:
        return bool(schema.model_validate_json(_strip_fences(resp["choices"][0]["message"]["content"] or "{}")).ok)
    except (ValidationError, ValueError, KeyError, IndexError):
        return False


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def summarise(records: list[CallRecord]) -> dict:
    """Tokens and latency over a list of call records (for run summaries)."""
    import statistics

    lat = sorted(r.latency_s for r in records) or [0.0]   # original latencies, also for replayed (cached) calls
    return {
        "calls": len(records), "cache_hits": sum(r.cached for r in records), "errors": sum(r.error is not None for r in records),
        "prompt_tokens": sum(r.prompt_tokens for r in records), "completion_tokens": sum(r.completion_tokens for r in records),
        "reasoning_tokens": sum(r.reasoning_tokens for r in records), "format_retries": sum(r.format_retries for r in records),
        "latency_median_s": round(statistics.median(lat), 3), "latency_p90_s": round(lat[int(0.9 * (len(lat) - 1))], 3),
    }


def as_messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def to_json(obj: Any) -> str:
    """Deterministic serialisation of evidence (sorted keys) for prompts and cache keys."""
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=1)
