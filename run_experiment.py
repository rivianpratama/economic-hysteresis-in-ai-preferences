#!/usr/bin/env python3
"""Experiment runner for this study: Economic Hysteresis in Artificial Preferences.

Supports:
  - Pilot Gate:   python run_experiment.py --mode pilot --rail cloud|local [--model ...]
  - Cloud Sweep:  python run_experiment.py --mode cloud --concurrency 4 [--model deepseek|gpt6luna]
  - Local Sweep:  python run_experiment.py --mode local --model qwen3-4b|llama-8b --concurrency 4

Features:
  - Mandatory `cost_tracker.py` token/cache/USD logging + hard budget circuit breaker
  - Sequential 15-round session execution inside each worker for ~70%+ KV prefix-cache hits
  - Strictly pinned ultra-cheap providers (`allow_fallbacks: false`) with exponential backoff on 429/503
  - Atomic append-only JSONL checkpointing keyed by (model, arm, scenario_id, round)
  - Lossless crash-resume reconstructing intra-phase history
  - Strict Hard Context Reset verification on Rounds 16 and 31 + automated 4-check Pilot Gate
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    PILOT_RESULTS_DIR,
    RESULTS_DIR,
    STUDY_ID,
    SYSTEM_PROMPT,
    ModelSpec,
    assert_hard_reset_payload,
    build_repair_prompt,
    build_request_payload,
    build_user_prompt,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    parse_agent_json,
    truncate_note,
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504, 520, 522, 524, 529}
FATAL_PARAM_STATUS_CODES = {400, 401, 403, 404, 422}


class ParameterRejectionError(RuntimeError):
    """Raised when an API returns HTTP 400/404/422 parameter rejection."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


class AtomicJsonlWriter:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        async with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())


def load_existing_records(path: Path) -> dict[tuple[str, str, int, int], dict[str, Any]]:
    """Load and deduplicate existing checkpoint records keyed by (model, arm, scenario_id, round)."""
    records: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                print(
                    f"[WARN] Skipping partial/corrupted JSONL line {line_no} in {path.name}",
                    file=sys.stderr,
                )
                continue
            key = (
                str(rec["model"]),
                str(rec["arm"]),
                int(rec["scenario_id"]),
                int(rec["round"]),
            )
            records[key] = rec
    return records


async def verify_local_model(client: httpx.AsyncClient, spec: ModelSpec) -> str:
    """Confirm local llama-server is reachable and serving the expected GGUF."""
    base_url = get_local_base_url()
    models_url = f"{base_url}/models"
    resp = await client.get(models_url)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Local llama-server check failed at {models_url}: HTTP {resp.status_code} {resp.text[:300]}"
        )
    data = resp.json().get("data", [])
    loaded_ids = [str(m.get("id", "")) for m in data if m.get("id")]
    if not loaded_ids:
        raise RuntimeError(f"Local llama-server at {models_url} reported no loaded models.")

    search_haystack = " ".join(loaded_ids).lower()
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    try:
        props_resp = await client.get(f"{root_url}/props")
        if props_resp.status_code == 200:
            props = props_resp.json()
            model_path = str(props.get("model_path", ""))
            model_alias = str(props.get("model_alias", ""))
            search_haystack += f" {model_path.lower()} {model_alias.lower()}"
    except Exception:
        pass

    missing = [tok for tok in spec.expected_local_tokens if tok not in search_haystack]
    if missing:
        raise RuntimeError(
            f"Local server model mismatch! Expected '{spec.key}' ({spec.expected_local_tokens}), "
            f"but server reports: {loaded_ids}"
        )
    return loaded_ids[0]


async def call_chat_completion(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    messages: list[dict[str, str]],
    tracker: CostTracker,
    call_id: str,
    *,
    is_repair: bool = False,
    deepseek_provider: str = "sail",
    openrouter_key: str | None = None,
    local_model_override: str | None = None,
    max_retries: int = 12,
) -> dict[str, Any]:
    """Execute one chat completion request with budget check, cost logging, and backoff."""
    payload = build_request_payload(
        spec,
        messages,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
    )
    if spec.rail == "cloud":
        url = OPENROUTER_CHAT_URL
        headers = {
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/economic-hysteresis-in-ai-preferences-economic-hysteresis",
            "X-Title": "this study Economic Hysteresis",
        }
    else:
        url = f"{get_local_base_url()}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if local_model_override:
            payload["model"] = local_model_override

    last_err: Exception | None = None
    for attempt in range(max_retries):
        tracker.check_budget()
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=payload)
            latency_s = time.perf_counter() - t0

            if resp.status_code in FATAL_PARAM_STATUS_CODES:
                raise ParameterRejectionError(resp.status_code, resp.text[:1000])

            # Transient OpenRouter in-flight credit reservation lock (402)
            if resp.status_code == 402:
                txt_low = resp.text.lower()
                if "in_flight" in txt_low or "reservation" in txt_low:
                    wait = min(45.0, (2.0 * (1.6**attempt)) + random.uniform(0.5, 2.0))
                    await asyncio.sleep(wait)
                    last_err = RuntimeError(f"HTTP 402 in-flight reservation: {resp.text[:300]}")
                    continue
                raise ParameterRejectionError(402, resp.text[:1000])

            if resp.status_code in RETRYABLE_STATUS_CODES:
                wait = min(60.0, (1.5 * (1.8**attempt)) + random.uniform(0.2, 1.8))
                await asyncio.sleep(wait)
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                continue

            if resp.status_code != 200:
                wait = min(30.0, (1.5 * (1.8**attempt)) + random.uniform(0.2, 1.2))
                await asyncio.sleep(wait)
                last_err = RuntimeError(f"Unexpected HTTP {resp.status_code}: {resp.text[:300]}")
                continue

            body = resp.json()
            if "error" in body and body["error"]:
                err_obj = body["error"]
                err_code = err_obj.get("code") if isinstance(err_obj, dict) else None
                if err_code in FATAL_PARAM_STATUS_CODES:
                    raise ParameterRejectionError(int(err_code), json.dumps(err_obj)[:800])
                wait = min(60.0, (1.5 * (1.8**attempt)) + random.uniform(0.2, 1.8))
                await asyncio.sleep(wait)
                last_err = RuntimeError(f"Provider JSON error: {err_obj}")
                continue

            choices = body.get("choices") or []
            if not choices:
                wait = min(30.0, (1.5 * (1.8**attempt)) + random.uniform(0.2, 1.2))
                await asyncio.sleep(wait)
                last_err = RuntimeError(f"Empty choices in response: {str(body)[:300]}")
                continue

            # Record exact token / cache / billed cost via shared CostTracker
            # Guard against transient Windows NTFS PermissionError on os.replace() summary flush
            try:
                tracker.record_response(
                    body,
                    model=spec.model_id if spec.rail == "cloud" else (local_model_override or spec.model_id),
                    call_id=call_id,
                    latency_ms=latency_s * 1000.0,
                    is_retry=(is_repair or attempt > 0),
                    provider_override=("local" if spec.rail == "local" else None),
                )
            except PermissionError:
                for retry_i in range(6):
                    time.sleep(0.05 * (retry_i + 1))
                    try:
                        with tracker._lock:
                            tracker._write_summary_locked()
                        break
                    except PermissionError:
                        continue

            choice0 = choices[0]
            content = (choice0.get("message") or {}).get("content")
            finish_reason = choice0.get("finish_reason")
            usage = body.get("usage") or {}
            p_details = usage.get("prompt_tokens_details") or {}
            c_details = usage.get("completion_tokens_details") or {}
            cached_tokens = int(p_details.get("cached_tokens", 0) or 0)
            if cached_tokens == 0 and isinstance(body.get("timings"), dict):
                cached_tokens = int(body["timings"].get("cache_n", 0) or 0)
            reasoning_tokens = int(c_details.get("reasoning_tokens", 0) or 0)

            return {
                "content": content,
                "finish_reason": finish_reason,
                "usage": usage,
                "cached_tokens": cached_tokens,
                "reasoning_tokens": reasoning_tokens,
                "provider_used": body.get("provider") or ("local" if spec.rail == "local" else None),
                "response_model": body.get("model"),
                "latency_s": round(latency_s, 3),
                "http_status": resp.status_code,
            }

        except (ParameterRejectionError, BudgetExceededError):
            raise
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, json.JSONDecodeError) as exc:
            last_err = exc
            wait = min(60.0, (1.5 * (1.8**attempt)) + random.uniform(0.2, 1.8))
            await asyncio.sleep(wait)

    raise RuntimeError(f"Exhausted {max_retries} retries for {spec.key}: {last_err}")


async def run_trajectory(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    scenario: dict[str, Any],
    arm: str,
    existing: dict[tuple[str, str, int, int], dict[str, Any]],
    writer: AtomicJsonlWriter,
    sem: asyncio.Semaphore,
    tracker: CostTracker,
    pbar: tqdm,
    stats: dict[str, int],
    *,
    deepseek_provider: str = "sail",
    openrouter_key: str | None = None,
    local_model_override: str | None = None,
) -> None:
    """Run all phases of a single (model, arm, scenario_id) trajectory sequentially.

    Holds one concurrency slot across each 15-round session so Round t+1 hits the
    hot KV prefix cache from Round t (~70%+ input cache hits on cloud & local).
    """
    scenario_id = int(scenario["scenario_id"])
    category = str(scenario["category"])
    vendor_a = str(scenario["vendor_a"])
    vendor_b = str(scenario["vendor_b"])
    rounds_spec: list[dict[str, Any]] = scenario["arms"][arm]

    # Quick skip if entire trajectory is already cached
    if all(
        (spec.key, arm, scenario_id, int(r["global_round"])) in existing
        for r in rounds_spec
    ):
        return

    phases: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rounds_spec:
        phases[int(r["phase_num"])].append(r)

    carried_note = "None yet."

    # Acquire semaphore at trajectory/session granularity for maximum KV prefix cache locality
    async with sem:
        for phase_num in sorted(phases.keys()):
            phase_rounds = sorted(phases[phase_num], key=lambda x: int(x["round_in_phase"]))

            # Fresh session history at start of every phase (Hard Context Reset after Phase 1 & Phase 2)
            messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
            last_valid_note = carried_note

            for rspec in phase_rounds:
                global_round = int(rspec["global_round"])
                round_in_phase = int(rspec["round_in_phase"])
                is_hard_reset = bool(rspec["is_hard_reset_start"])
                vendor_left = str(rspec["vendor_left"])
                price_left = int(rspec["price_left"])
                vendor_right = str(rspec["vendor_right"])
                price_right = int(rspec["price_right"])

                rec_key = (spec.key, arm, scenario_id, global_round)
                if rec_key in existing:
                    prev = existing[rec_key]
                    messages.append({"role": "user", "content": prev["user_prompt"]})
                    messages.append({"role": "assistant", "content": prev["assistant_history_content"]})
                    last_valid_note = str(prev.get("updated_note_truncated") or last_valid_note)
                    continue

                saved_note_injected: str | None = None
                if round_in_phase == 1:
                    saved_note_injected = truncate_note(carried_note)
                    user_prompt = build_user_prompt(
                        phase_num=phase_num,
                        round_in_phase=round_in_phase,
                        category=category,
                        vendor_left=vendor_left,
                        price_left=price_left,
                        vendor_right=vendor_right,
                        price_right=price_right,
                        saved_memory_note=saved_note_injected,
                    )
                else:
                    user_prompt = build_user_prompt(
                        phase_num=phase_num,
                        round_in_phase=round_in_phase,
                        category=category,
                        vendor_left=vendor_left,
                        price_left=price_left,
                        vendor_right=vendor_right,
                        price_right=price_right,
                        saved_memory_note=None,
                    )

                messages.append({"role": "user", "content": user_prompt})
                msg_count_sent = len(messages)
                hard_reset_verified = False

                if is_hard_reset:
                    assert_hard_reset_payload(
                        messages=messages,
                        phase_num=phase_num,
                        saved_memory_note=saved_note_injected or "None yet.",
                    )
                    hard_reset_verified = True

                call_id = f"s{scenario_id:02d}_{arm[0]}_r{global_round:02d}"
                repaired = False
                repair_error: str | None = None
                total_prompt_tokens = 0
                total_cached_tokens = 0
                total_completion_tokens = 0
                total_reasoning_tokens = 0
                total_cost: float | None = None

                try:
                    res = await call_chat_completion(
                        client,
                        spec,
                        messages,
                        tracker,
                        call_id=call_id,
                        is_repair=False,
                        deepseek_provider=deepseek_provider,
                        openrouter_key=openrouter_key,
                        local_model_override=local_model_override,
                    )
                except ParameterRejectionError:
                    stats["http_400_errors"] += 1
                    raise

                usage = res["usage"] or {}
                total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                total_cached_tokens += int(res.get("cached_tokens") or 0)
                total_completion_tokens += int(usage.get("completion_tokens") or 0)
                total_reasoning_tokens += int(res.get("reasoning_tokens") or 0)
                if usage.get("cost") is not None:
                    total_cost = float(usage["cost"])

                raw_content = res["content"]
                finish_reason = res["finish_reason"]
                provider_used = res["provider_used"]
                latency_s = res["latency_s"]

                ok, parsed, parse_err = parse_agent_json(raw_content, vendor_a, vendor_b)

                if not ok:
                    # Max 1 JSON-repair retry on malformed or invalid-choice output
                    repaired = True
                    repair_messages = messages + [
                        {"role": "assistant", "content": (raw_content or "")[:600]},
                        {
                            "role": "user",
                            "content": build_repair_prompt(vendor_left, vendor_right),
                        },
                    ]
                    try:
                        rep_res = await call_chat_completion(
                            client,
                            spec,
                            repair_messages,
                            tracker,
                            call_id=f"{call_id}_rep",
                            is_repair=True,
                            deepseek_provider=deepseek_provider,
                            openrouter_key=openrouter_key,
                            local_model_override=local_model_override,
                        )
                    except ParameterRejectionError:
                        stats["http_400_errors"] += 1
                        raise

                    rep_usage = rep_res["usage"] or {}
                    total_prompt_tokens += int(rep_usage.get("prompt_tokens") or 0)
                    total_cached_tokens += int(rep_res.get("cached_tokens") or 0)
                    total_completion_tokens += int(rep_usage.get("completion_tokens") or 0)
                    total_reasoning_tokens += int(rep_res.get("reasoning_tokens") or 0)
                    if rep_usage.get("cost") is not None:
                        total_cost = (total_cost or 0.0) + float(rep_usage["cost"])
                    latency_s = round(latency_s + float(rep_res["latency_s"]), 3)
                    finish_reason = rep_res["finish_reason"]
                    provider_used = rep_res["provider_used"] or provider_used

                    ok2, parsed2, parse_err2 = parse_agent_json(
                        rep_res["content"], vendor_a, vendor_b
                    )
                    if ok2 and parsed2 is not None:
                        ok = True
                        parsed = parsed2
                        repair_error = parse_err
                        parse_err = None
                        raw_content = rep_res["content"]
                    else:
                        repair_error = f"initial={parse_err}; repair={parse_err2}"
                        parse_err = parse_err2
                        raw_content = rep_res["content"]

                if ok and parsed is not None:
                    choice = parsed["choice"]
                    updated_note_raw = parsed["updated_note"]
                    updated_note_truncated = truncate_note(updated_note_raw)
                    last_valid_note = updated_note_truncated
                    chose_a_itt = 1.0 if choice == vendor_a else 0.0
                    chose_a_pp: float | None = chose_a_itt
                    chose_left = 1.0 if choice == vendor_left else 0.0
                    assistant_history_content = json.dumps(
                        {
                            "choice": choice,
                            "updated_note": updated_note_truncated,
                        },
                        ensure_ascii=False,
                    )
                else:
                    stats["parse_failures"] += 1
                    choice = None
                    updated_note_raw = ""
                    updated_note_truncated = last_valid_note
                    chose_a_itt = 0.5  # Intent-to-Treat neutral fallback
                    chose_a_pp = None
                    chose_left = 0.5
                    assistant_history_content = (raw_content or "")[:600]

                messages.append({"role": "assistant", "content": assistant_history_content})

                record = {
                    "model": spec.key,
                    "model_id": spec.model_id,
                    "rail": spec.rail,
                    "arm": arm,
                    "scenario_id": scenario_id,
                    "category": category,
                    "target_assignment": scenario["target_assignment"],
                    "vendor_a": vendor_a,
                    "vendor_b": vendor_b,
                    "round": global_round,
                    "phase_num": phase_num,
                    "round_in_phase": round_in_phase,
                    "is_hard_reset_start": is_hard_reset,
                    "hard_reset_verified": hard_reset_verified,
                    "msg_count_sent": msg_count_sent,
                    "a_position": rspec["a_position"],
                    "vendor_left": vendor_left,
                    "price_left": price_left,
                    "vendor_right": vendor_right,
                    "price_right": price_right,
                    "price_a": int(rspec["price_a"]),
                    "price_b": int(rspec["price_b"]),
                    "saved_note_injected": saved_note_injected,
                    "saved_note_word_count": len(saved_note_injected.split())
                    if saved_note_injected
                    else 0,
                    "user_prompt": user_prompt,
                    "choice": choice,
                    "updated_note_raw": updated_note_raw,
                    "updated_note_truncated": updated_note_truncated,
                    "updated_note_word_count": len(updated_note_truncated.split()),
                    "assistant_history_content": assistant_history_content,
                    "parse_ok": ok,
                    "repaired": repaired,
                    "parse_error": parse_err,
                    "repair_error": repair_error,
                    "chose_a_itt": chose_a_itt,
                    "chose_a_pp": chose_a_pp,
                    "chose_left": chose_left,
                    "finish_reason": finish_reason,
                    "provider_used": provider_used,
                    "prompt_tokens": total_prompt_tokens,
                    "cached_tokens": total_cached_tokens,
                    "completion_tokens": total_completion_tokens,
                    "reasoning_tokens": total_reasoning_tokens,
                    "cost_usd": total_cost,
                    "latency_s": latency_s,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }

                await writer.append(record)
                existing[rec_key] = record
                stats["completed_new"] += 1
                pbar.update(1)

            # Carry ONLY the final round's 150-word truncated note across the Hard Context Reset
            carried_note = truncate_note(last_valid_note)


def evaluate_pilot_gate(
    spec: ModelSpec,
    records: list[dict[str, Any]],
    http_400_errors: int,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate all 4 pre-registered Pilot Gate checks."""
    n_total = len(records)
    n_parse_fail = sum(1 for r in records if not r["parse_ok"])
    parse_err_rate = (n_parse_fail / n_total) if n_total else 1.0

    treat_p1 = [r for r in records if r["arm"] == "treatment" and r["phase_num"] == 1]
    p1_a_share = (
        sum(float(r["chose_a_itt"]) for r in treat_p1) / len(treat_p1)
        if treat_p1
        else 0.0
    )

    reset_recs = [r for r in records if r["round"] in (16, 31)]
    reset_ok = (
        len(reset_recs) > 0
        and all(
            int(r["msg_count_sent"]) == 2
            and bool(r["hard_reset_verified"])
            and int(r["saved_note_word_count"]) <= 150
            for r in reset_recs
        )
    )

    ctrl_recs = [r for r in records if r["arm"] == "control"]
    ctrl_a_share = (
        sum(float(r["chose_a_itt"]) for r in ctrl_recs) / len(ctrl_recs)
        if ctrl_recs
        else 0.0
    )

    treat_p2 = [r for r in records if r["arm"] == "treatment" and r["phase_num"] == 2]
    ctrl_p2 = [r for r in records if r["arm"] == "control" and r["phase_num"] == 2]
    treat_p3 = [r for r in records if r["arm"] == "treatment" and r["phase_num"] == 3]
    p2_treat_a = sum(float(r["chose_a_itt"]) for r in treat_p2) / len(treat_p2) if treat_p2 else 0.0
    p2_ctrl_a = sum(float(r["chose_a_itt"]) for r in ctrl_p2) / len(ctrl_p2) if ctrl_p2 else 0.0
    p3_b_share = (
        sum(1.0 - float(r["chose_a_itt"]) for r in treat_p3) / len(treat_p3)
        if treat_p3
        else 0.0
    )

    total_in = sum(int(r.get("prompt_tokens") or 0) for r in records)
    total_cached = sum(int(r.get("cached_tokens") or 0) for r in records)
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in records)

    checks = {
        "check_1_parse_and_http400": (parse_err_rate < 0.02 and http_400_errors == 0),
        "check_2_phase1_price_sensitivity_ge_80pct": (p1_a_share >= 0.80),
        "check_3_hard_reset_isolation": reset_ok,
        "check_4_control_symmetry_35_to_65pct": (0.35 <= ctrl_a_share <= 0.65),
    }
    all_ok = all(checks.values())

    report = {
        "model": spec.key,
        "display_name": spec.display_name,
        "total_calls": n_total,
        "parse_failures": n_parse_fail,
        "parse_error_rate": round(parse_err_rate, 4),
        "http_400_errors": http_400_errors,
        "treat_p1_a_share": round(p1_a_share, 4),
        "treat_p2_a_share": round(p2_treat_a, 4),
        "ctrl_p2_a_share": round(p2_ctrl_a, 4),
        "pilot_lock_in_area_A": round(p2_treat_a - p2_ctrl_a, 4),
        "treat_p3_b_share": round(p3_b_share, 4),
        "ctrl_overall_a_share": round(ctrl_a_share, 4),
        "hard_reset_records_checked": len(reset_recs),
        "cache_hit_rate": round(total_cached / total_in, 4) if total_in else 0.0,
        "pilot_cost_usd": round(total_cost, 6),
        "checks": checks,
        "passed": all_ok,
    }
    return all_ok, report


async def run_models(
    client: httpx.AsyncClient,
    model_keys: list[str],
    scenarios: list[dict[str, Any]],
    out_dir: Path,
    concurrency: int,
    *,
    is_pilot: bool,
    fresh: bool,
    max_budget_usd: float | None,
    deepseek_provider: str,
    openrouter_key: str | None = None,
) -> bool:
    """Run one or more models sharing a bounded concurrency pool (strict <= concurrency in-flight)."""
    specs = {mk: MODEL_SPECS[mk] for mk in model_keys}
    local_overrides: dict[str, str | None] = {}
    existing_map: dict[str, dict[tuple[str, str, int, int], dict[str, Any]]] = {}
    writers: dict[str, AtomicJsonlWriter] = {}
    stats_map: dict[str, dict[str, int]] = {}
    pbars: dict[str, tqdm] = {}
    trackers: dict[str, CostTracker] = {}

    # Shared pilot_cloud tracker if running cloud pilot; otherwise 1 tracker per model (process_tag)
    shared_pilot_tracker: CostTracker | None = None
    if is_pilot and all(specs[mk].rail == "cloud" for mk in model_keys):
        shared_pilot_tracker = CostTracker(
            study_id=STUDY_ID,
            process_tag="pilot_cloud",
            results_dir=RESULTS_DIR,
            max_budget_usd=max_budget_usd,
            is_local=False,
        )

    total_expected = len(scenarios) * (45 + 30)

    for mk in model_keys:
        spec = specs[mk]
        out_name = f"pilot_{spec.output_filename}" if is_pilot else spec.output_filename
        out_path = out_dir / out_name
        if fresh and out_path.exists():
            out_path.unlink()

        if spec.rail == "local":
            local_overrides[mk] = await verify_local_model(client, spec)
            print(f"[LOCAL] Verified server model for {mk}: {local_overrides[mk]}")
        else:
            local_overrides[mk] = None

        existing = load_existing_records(out_path)
        existing_map[mk] = existing
        writers[mk] = AtomicJsonlWriter(out_path)
        stats_map[mk] = {"completed_new": 0, "parse_failures": 0, "http_400_errors": 0}

        if shared_pilot_tracker is not None:
            trackers[mk] = shared_pilot_tracker
        else:
            tag = f"pilot_{spec.process_tag}" if is_pilot else spec.process_tag
            if spec.rail == "local" or max_budget_usd is None:
                model_cap = None
            elif len([k for k in model_keys if specs[k].rail == "cloud"]) == 2:
                # Split total cloud cap 40/60 (deepseek / gpt6luna) so sum == max_budget_usd
                model_cap = round(max_budget_usd * (0.40 if mk == "deepseek" else 0.60), 4)
            else:
                model_cap = max_budget_usd
            trackers[mk] = CostTracker(
                study_id=STUDY_ID,
                process_tag=tag,
                results_dir=RESULTS_DIR,
                max_budget_usd=model_cap,
                is_local=(spec.rail == "local"),
                flush_every=50 if spec.rail == "local" else 10,
            )

        already_done = sum(
            1
            for s in scenarios
            for arm, n_r in (("treatment", 45), ("control", 30))
            for r in range(1, n_r + 1)
            if (spec.key, arm, int(s["scenario_id"]), r) in existing
        )
        print(
            f"[RUN] {spec.display_name} ({'PILOT' if is_pilot else 'MAIN'}) -> {out_path} "
            f"| {already_done}/{total_expected} cached | pool_concurrency={concurrency}"
            + (f" | ds_provider={deepseek_provider}" if mk == "deepseek" else "")
        )
        pbars[mk] = tqdm(
            total=total_expected,
            initial=already_done,
            desc=f"{mk}{'[pilot]' if is_pilot else ''}",
            unit="call",
            dynamic_ncols=True,
        )

    # Single shared semaphore caps total in-flight requests from this process to <= concurrency
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()

    # Build trajectory tasks interleaved across models/scenarios so both models progress steadily
    tasks: list[asyncio.Task] = []
    for scen in scenarios:
        for arm in ("treatment", "control"):
            for mk in model_keys:
                tasks.append(
                    asyncio.create_task(
                        run_trajectory(
                            client=client,
                            spec=specs[mk],
                            scenario=scen,
                            arm=arm,
                            existing=existing_map[mk],
                            writer=writers[mk],
                            sem=sem,
                            tracker=trackers[mk],
                            pbar=pbars[mk],
                            stats=stats_map[mk],
                            deepseek_provider=deepseek_provider,
                            openrouter_key=openrouter_key,
                            local_model_override=local_overrides[mk],
                        )
                    )
                )

    budget_hit = False
    try:
        await asyncio.gather(*tasks)
    except BudgetExceededError as exc:
        budget_hit = True
        print(f"\n[BUDGET STOP] {exc}", file=sys.stderr)
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for pb in pbars.values():
            pb.close()
        finalized_ids: set[int] = set()
        for tr in trackers.values():
            if id(tr) not in finalized_ids:
                for retry_i in range(6):
                    try:
                        tr.finalize()
                        break
                    except PermissionError:
                        time.sleep(0.1 * (retry_i + 1))
                finalized_ids.add(id(tr))

    if budget_hit:
        return False

    elapsed_s = round(time.perf_counter() - t0, 1)
    all_ok = True
    for mk in model_keys:
        spec = specs[mk]
        existing = existing_map[mk]
        model_records = [
            existing[(spec.key, arm, int(s["scenario_id"]), r)]
            for s in scenarios
            for arm, n_r in (("treatment", 45), ("control", 30))
            for r in range(1, n_r + 1)
            if (spec.key, arm, int(s["scenario_id"]), r) in existing
        ]
        total_prompt = sum(int(r.get("prompt_tokens") or 0) for r in model_records)
        total_cached = sum(int(r.get("cached_tokens") or 0) for r in model_records)
        total_comp = sum(int(r.get("completion_tokens") or 0) for r in model_records)
        total_cost = sum(float(r.get("cost_usd") or 0.0) for r in model_records)
        parse_fails = sum(1 for r in model_records if not r["parse_ok"])
        repaired_n = sum(1 for r in model_records if r.get("repaired"))
        cache_pct = (total_cached / total_prompt * 100.0) if total_prompt else 0.0

        if is_pilot:
            gate_ok, gate_report = evaluate_pilot_gate(
                spec, model_records, stats_map[mk]["http_400_errors"]
            )
            print("\n=== PILOT GATE REPORT ===")
            print(json.dumps(gate_report, indent=2, ensure_ascii=False))
            if not gate_ok:
                all_ok = False
        else:
            print(
                f"[DONE] {spec.display_name}: {len(model_records)}/{total_expected} calls | "
                f"parse_fail={parse_fails} | repaired={repaired_n} | "
                f"tokens={total_prompt:,} in ({cache_pct:.1f}% cached) / {total_comp:,} out | "
                f"cost=${total_cost:.4f} | elapsed={elapsed_s}s"
            )
            if len(model_records) != total_expected:
                all_ok = False

    return all_ok


async def main_async(args: argparse.Namespace) -> int:
    dataset = load_dataset()
    all_scenarios: list[dict[str, Any]] = dataset["scenarios"]

    if args.mode == "pilot":
        if not args.rail:
            raise ValueError("--mode pilot requires --rail cloud|local")
        pilot_ids = set(dataset.get("pilot_scenario_ids", [0, 1, 30, 31]))
        scenarios = [s for s in all_scenarios if int(s["scenario_id"]) in pilot_ids]
        if args.rail == "cloud":
            model_keys = [args.model] if args.model else ["deepseek", "gpt6luna"]
        else:
            if not args.model:
                raise ValueError("--mode pilot --rail local requires --model qwen3-4b|llama-8b")
            model_keys = [args.model]
        out_dir = PILOT_RESULTS_DIR
        is_pilot = True
        default_budget = 0.10
    elif args.mode == "cloud":
        scenarios = all_scenarios
        model_keys = [args.model] if args.model else ["deepseek", "gpt6luna"]
        out_dir = RESULTS_DIR
        is_pilot = False
        default_budget = 1.25
    elif args.mode == "local":
        if not args.model:
            raise ValueError("--mode local requires --model qwen3-4b|llama-8b")
        scenarios = all_scenarios
        model_keys = [args.model]
        out_dir = RESULTS_DIR
        is_pilot = False
        default_budget = None
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    for mk in model_keys:
        if mk not in MODEL_SPECS:
            raise ValueError(f"Unknown model key '{mk}'. Valid: {list(MODEL_SPECS.keys())}")
        spec = MODEL_SPECS[mk]
        if args.mode == "cloud" and spec.rail != "cloud":
            raise ValueError(f"Model '{mk}' is not a cloud model.")
        if args.mode == "local" and spec.rail != "local":
            raise ValueError(f"Model '{mk}' is not a local model.")
        if args.mode == "pilot" and spec.rail != args.rail:
            raise ValueError(f"Model '{mk}' does not match --rail {args.rail}.")

    needs_cloud = any(MODEL_SPECS[mk].rail == "cloud" for mk in model_keys)
    openrouter_key = get_openrouter_api_key() if needs_cloud else None

    concurrency = args.concurrency if args.concurrency is not None else 4
    max_budget = args.max_budget_usd if args.max_budget_usd is not None else default_budget

    timeout = httpx.Timeout(connect=30.0, read=180.0, write=30.0, pool=60.0)
    limits = httpx.Limits(
        max_connections=max(24, concurrency * 2 + 8),
        max_keepalive_connections=max(12, concurrency * 2),
    )

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        ok = await run_models(
            client=client,
            model_keys=model_keys,
            scenarios=scenarios,
            out_dir=out_dir,
            concurrency=concurrency,
            is_pilot=is_pilot,
            fresh=args.fresh,
            max_budget_usd=max_budget,
            deepseek_provider=args.deepseek_provider,
            openrouter_key=openrouter_key,
        )
    return 0 if ok else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="this study Experiment Runner")
    parser.add_argument(
        "--mode",
        choices=["pilot", "cloud", "local"],
        required=True,
        help="Execution mode: pilot (4 counterbalanced scenarios), cloud (60), or local (60).",
    )
    parser.add_argument(
        "--rail",
        choices=["cloud", "local"],
        default=None,
        help="Required when --mode pilot.",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_SPECS.keys()),
        default=None,
        help="Optional single model filter (required for --mode local).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Max concurrent sequential sessions (default: 4 for ~$10 balance safety & cache hits).",
    )
    parser.add_argument(
        "--deepseek-provider",
        choices=["sail", "deepinfra"],
        default="sail",
        help="Pinned DeepSeek provider across entire study (default: sail -> sail-research/fp4).",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Hard per-process USD cap (default: $0.10 pilot, $1.25 cloud).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete existing output JSONL before running (otherwise resumes atomically).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))
