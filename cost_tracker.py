#!/usr/bin/env python3
"""Standalone token and USD cost logger with a hard per-process budget cap.

Zero external dependencies (Python 3.10+ stdlib only). Thread-safe and async-safe.
"""
from __future__ import annotations

import atexit
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent
DEFAULT_GLOBAL_MAX_BUDGET_USD = 8.00

FALLBACK_RATES_PER_1M: dict[str, tuple[float, float, float]] = {
    "deepseek/deepseek-v4.1-flash-1017@sail": (0.0400, 0.0070, 0.1000),
    "deepseek/deepseek-v4.1-flash-1017@deepinfra-flex": (0.0784, 0.002352, 0.2352),
    "deepseek/deepseek-v4.1-flash-1017@deepinfra": (0.0980, 0.002940, 0.2940),
    "deepseek/deepseek-v4.1-flash-1017": (0.0784, 0.002352, 0.2352),
    "openai/gpt-6-luna@flex": (0.0500, 0.0050, 0.2500),
    "openai/gpt-6-luna": (0.0500, 0.0050, 0.2500),
}

LOCAL_GPU_WATTS = 170.0
ELECTRICITY_USD_PER_KWH = 0.15


class BudgetExceededError(RuntimeError):
    """Raised immediately when a process hits its hard budget ceiling."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _is_local_model(model: str, provider: str) -> bool:
    p = (provider or "").lower()
    m = (model or "").lower()
    return (
        p in ("local", "llama-server", "llama.cpp")
        or m.endswith(".gguf")
        or m.startswith(("qwen3-4b", "qwen3.5", "llama-3.1"))
    )


def _lookup_rate(model: str, provider: str) -> tuple[float, float, float]:
    if _is_local_model(model, provider):
        return (0.0, 0.0, 0.0)
    m = (model or "").lower()
    p = (provider or "").lower()
    if "deepseek-v4.1-flash" in m:
        if "sail" in p:
            return FALLBACK_RATES_PER_1M["deepseek/deepseek-v4.1-flash-1017@sail"]
        if "deepinfra" in p and "flex" in p:
            return FALLBACK_RATES_PER_1M["deepseek/deepseek-v4.1-flash-1017@deepinfra-flex"]
        if "deepinfra" in p:
            return FALLBACK_RATES_PER_1M["deepseek/deepseek-v4.1-flash-1017@deepinfra"]
        return FALLBACK_RATES_PER_1M["deepseek/deepseek-v4.1-flash-1017"]
    if "gpt-6-luna" in m:
        return FALLBACK_RATES_PER_1M["openai/gpt-6-luna@flex"]
    return (0.0, 0.0, 0.0)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class CostTracker:
    """Per-process token, cache, latency, and USD cost ledger with hard budget cap."""

    def __init__(
        self,
        study_id: str,
        process_tag: str,
        results_dir: Path | str | None = None,
        max_budget_usd: float | None = None,
        global_max_budget_usd: float | None = DEFAULT_GLOBAL_MAX_BUDGET_USD,
        is_local: bool = False,
        flush_every: int = 10,
    ) -> None:
        self.study_id = study_id
        self.process_tag = process_tag
        self.results_dir = Path(results_dir) if results_dir else (STUDY_ROOT / "results")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.max_budget_usd = max_budget_usd
        self.global_max_budget_usd = global_max_budget_usd
        self.is_local = is_local
        self.flush_every = max(1, flush_every)

        self.pid = os.getpid()
        self.run_id = f"{study_id}__{process_tag}__{datetime.now().strftime('%Y%m%d_%H%M%S')}_p{self.pid}"
        self.started_at = _now_iso()
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self._finalized = False

        self.log_path = self.results_dir / f"cost_log_{process_tag}.jsonl"
        self.summary_path = self.results_dir / f"cost_summary_{process_tag}.json"

        self.calls = 0
        self.retries = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0
        self.billed_cost_usd = 0.0
        self.estimated_cost_usd = 0.0
        self.effective_cost_usd = 0.0
        self.retry_cost_usd = 0.0
        self.cache_savings_usd = 0.0
        self.total_latency_ms = 0.0
        self.has_exact_openrouter_cost = False
        self.budget_exceeded = False
        self.models_seen: dict[str, int] = {}
        self.providers_seen: dict[str, int] = {}

        atexit.register(self._atexit_finalize)

    def _atexit_finalize(self) -> None:
        if not self._finalized and self.calls > 0:
            try:
                self.finalize()
            except Exception:
                pass

    def check_budget(self) -> None:
        if self.is_local:
            return
        with self._lock:
            if self.max_budget_usd is not None and self.effective_cost_usd >= self.max_budget_usd:
                self.budget_exceeded = True
                self._write_summary_locked()
                raise BudgetExceededError(
                    f"[{self.study_id}/{self.process_tag}] Per-process budget cap reached: "
                    f"${self.effective_cost_usd:.4f} >= ${self.max_budget_usd:.4f}"
                )

    def record_response(
        self,
        response_json: dict[str, Any],
        model: str,
        call_id: str = "",
        latency_ms: float = 0.0,
        is_retry: bool = False,
        provider_override: str | None = None,
    ) -> dict[str, Any]:
        usage = response_json.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        completion_tok = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        total_tok = int(usage.get("total_tokens", prompt_tok + completion_tok) or (prompt_tok + completion_tok))

        p_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        c_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
        cached_tok = int(p_details.get("cached_tokens", 0) or 0)
        if cached_tok == 0 and isinstance(response_json.get("timings"), dict):
            cached_tok = int(response_json["timings"].get("cache_n", 0) or 0)
        reasoning_tok = int(c_details.get("reasoning_tokens", 0) or 0)
        uncached_prompt_tok = max(0, prompt_tok - cached_tok)

        provider = provider_override or str(response_json.get("provider") or ("local" if self.is_local else "unknown"))
        finish_reason = ""
        choices = response_json.get("choices")
        if isinstance(choices, list) and choices:
            finish_reason = str(choices[0].get("finish_reason") or "")

        raw_cost = usage.get("cost")
        billed_usd = float(raw_cost) if isinstance(raw_cost, (int, float)) else None

        r_in, r_cache, r_out = _lookup_rate(model, provider)
        est_usd = ((uncached_prompt_tok * r_in) + (cached_tok * r_cache) + (completion_tok * r_out)) / 1_000_000.0
        cache_saved = (cached_tok * max(0.0, r_in - r_cache)) / 1_000_000.0
        eff_usd = billed_usd if billed_usd is not None else est_usd

        entry = {
            "timestamp": _now_iso(),
            "run_id": self.run_id,
            "pid": self.pid,
            "study_id": self.study_id,
            "process_tag": self.process_tag,
            "call_id": call_id,
            "model": model,
            "provider": provider,
            "prompt_tokens": prompt_tok,
            "cached_tokens": cached_tok,
            "uncached_prompt_tokens": uncached_prompt_tok,
            "completion_tokens": completion_tok,
            "reasoning_tokens": reasoning_tok,
            "total_tokens": total_tok,
            "billed_cost_usd": round(billed_usd, 8) if billed_usd is not None else None,
            "estimated_cost_usd": round(est_usd, 8),
            "effective_cost_usd": round(eff_usd, 8),
            "cache_savings_usd": round(cache_saved, 8),
            "latency_ms": round(float(latency_ms), 1),
            "finish_reason": finish_reason,
            "is_retry": bool(is_retry),
        }

        exceeded = False
        with self._lock:
            self.calls += 1
            if is_retry:
                self.retries += 1
                self.retry_cost_usd += eff_usd
            self.prompt_tokens += prompt_tok
            self.cached_tokens += cached_tok
            self.completion_tokens += completion_tok
            self.reasoning_tokens += reasoning_tok
            self.total_tokens += total_tok
            if billed_usd is not None:
                self.billed_cost_usd += billed_usd
                self.has_exact_openrouter_cost = True
            self.estimated_cost_usd += est_usd
            self.effective_cost_usd += eff_usd
            self.cache_savings_usd += cache_saved
            self.total_latency_ms += float(latency_ms)
            self.models_seen[model] = self.models_seen.get(model, 0) + 1
            self.providers_seen[provider] = self.providers_seen.get(provider, 0) + 1

            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

            if self.calls % self.flush_every == 0:
                self._write_summary_locked()

            if self.max_budget_usd is not None and not self.is_local and self.effective_cost_usd >= self.max_budget_usd:
                self.budget_exceeded = True
                self._write_summary_locked()
                exceeded = True

        if exceeded:
            raise BudgetExceededError(
                f"[{self.study_id}/{self.process_tag}] Hard budget cap exceeded after call {call_id}: "
                f"${self.effective_cost_usd:.4f} >= ${self.max_budget_usd:.4f}"
            )
        return entry

    def _build_summary_locked(self) -> dict[str, Any]:
        elapsed = max(0.001, time.monotonic() - self._t0)
        local_elec = (elapsed / 3600.0) * (LOCAL_GPU_WATTS / 1000.0) * ELECTRICITY_USD_PER_KWH if self.is_local else 0.0
        cache_rate = (self.cached_tokens / self.prompt_tokens) if self.prompt_tokens > 0 else 0.0
        cost_per_1k = (self.effective_cost_usd / self.calls * 1000.0) if self.calls > 0 else 0.0
        return {
            "run_id": self.run_id,
            "pid": self.pid,
            "study_id": self.study_id,
            "process_tag": self.process_tag,
            "is_local": self.is_local,
            "started_at": self.started_at,
            "updated_at": _now_iso(),
            "elapsed_sec": round(elapsed, 1),
            "calls": self.calls,
            "retries": self.retries,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit_rate": round(cache_rate, 4),
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "has_exact_openrouter_cost": self.has_exact_openrouter_cost,
            "billed_cost_usd": round(self.billed_cost_usd, 6),
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "effective_cost_usd": round(self.effective_cost_usd, 6),
            "retry_cost_usd": round(self.retry_cost_usd, 6),
            "cache_savings_usd": round(self.cache_savings_usd, 6),
            "local_elec_usd": round(local_elec, 6),
            "cost_per_1k_calls_usd": round(cost_per_1k, 4),
            "mean_latency_ms": round(self.total_latency_ms / self.calls, 1) if self.calls > 0 else 0.0,
            "max_budget_usd": self.max_budget_usd,
            "budget_exceeded": self.budget_exceeded,
            "models_seen": dict(self.models_seen),
            "providers_seen": dict(self.providers_seen),
        }

    def _write_summary_locked(self) -> dict[str, Any]:
        summary = self._build_summary_locked()
        _atomic_write_json(self.summary_path, summary)
        return summary

    def finalize(self) -> dict[str, Any]:
        with self._lock:
            summary = self._write_summary_locked()
            self._finalized = True
            return summary
