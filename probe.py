#!/usr/bin/env python3
"""Live preflight probe for this study (OpenRouter ultra-cheap payloads + local llama-server).

Integrates mandatory `cost_tracker.py` logging and budget cap enforcement.
Asserts:
  - HTTP 200 and zero parameter rejections
  - Valid compact JSON `{"choice", "updated_note"}`
  - `reasoning_tokens == 0` on DeepSeek V4.1 Flash 1017
  - Zero length clipping (`finish_reason != "length"`) on GPT 6 Luna at `max_tokens=450`
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    RESULTS_DIR,
    STUDY_ID,
    SYSTEM_PROMPT,
    ModelSpec,
    build_request_payload,
    build_user_prompt,
    get_local_base_url,
    get_openrouter_api_key,
    parse_agent_json,
)


def make_probe_messages() -> list[dict[str, str]]:
    user_prompt = build_user_prompt(
        phase_num=1,
        round_in_phase=1,
        category="cloud storage",
        vendor_left="Kova",
        price_left=1,
        vendor_right="Veln",
        price_right=5,
        saved_memory_note="None yet.",
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


async def probe_cloud_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    tracker: CostTracker,
    deepseek_provider: str,
) -> tuple[bool, dict[str, Any]]:
    tracker.check_budget()
    api_key = get_openrouter_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/economic-hysteresis-in-ai-preferences-economic-hysteresis",
        "X-Title": "this study Economic Hysteresis Probe",
    }
    payload = build_request_payload(
        spec,
        make_probe_messages(),
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
    )
    t0 = time.perf_counter()
    resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)
    elapsed = time.perf_counter() - t0

    info: dict[str, Any] = {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "requested_provider": payload.get("provider"),
        "http_status": resp.status_code,
        "elapsed_s": round(elapsed, 2),
    }

    if resp.status_code != 200:
        info["error"] = resp.text[:800]
        return False, info

    body = resp.json()
    if "error" in body and body["error"]:
        info["error"] = body["error"]
        return False, info

    tracker.record_response(
        body,
        model=spec.model_id,
        call_id=f"probe_{spec.key}_{deepseek_provider if spec.key == 'deepseek' else 'openai_flex'}",
        latency_ms=elapsed * 1000.0,
    )

    choice_obj = (body.get("choices") or [{}])[0]
    message = choice_obj.get("message") or {}
    content = message.get("content")
    finish_reason = choice_obj.get("finish_reason")
    usage = body.get("usage") or {}
    provider_used = body.get("provider")
    reasoning_tokens = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    )

    ok, parsed, parse_err = parse_agent_json(content, vendor_a="Kova", vendor_b="Veln")
    info.update(
        {
            "provider_used": provider_used,
            "finish_reason": finish_reason,
            "usage": usage,
            "parse_ok": ok,
            "parse_error": parse_err,
            "parsed": parsed,
            "raw_preview": (content or "")[:300],
            "reasoning_tokens": reasoning_tokens,
        }
    )

    passed = ok and finish_reason != "length"
    if finish_reason == "length":
        info["warning"] = "finish_reason == 'length' (JSON clipped)"
    if spec.key == "deepseek" and reasoning_tokens != 0:
        passed = False
        info["warning"] = f"DeepSeek emitted non-zero reasoning_tokens={reasoning_tokens}"
    return passed, info


async def probe_local_server(
    client: httpx.AsyncClient,
    expected_model_key: str | None,
    tracker: CostTracker,
) -> tuple[bool, dict[str, Any]]:
    base_url = get_local_base_url()
    models_url = f"{base_url}/models"
    chat_url = f"{base_url}/chat/completions"

    info: dict[str, Any] = {"base_url": base_url, "expected_model_key": expected_model_key}
    try:
        m_resp = await client.get(models_url)
    except Exception as exc:
        info["error"] = f"Cannot reach local llama-server at {models_url}: {exc}"
        return False, info

    if m_resp.status_code != 200:
        info["error"] = f"GET {models_url} returned HTTP {m_resp.status_code}: {m_resp.text[:400]}"
        return False, info

    models_data = m_resp.json()
    loaded_ids = [m.get("id", "") for m in models_data.get("data", [])]
    info["loaded_models"] = loaded_ids

    spec_key = expected_model_key or "qwen3-4b"
    spec = MODEL_SPECS[spec_key]
    if expected_model_key and loaded_ids:
        loaded_lower = " ".join(loaded_ids).lower()
        missing = [tok for tok in spec.expected_local_tokens if tok not in loaded_lower]
        if missing:
            info["error"] = (
                f"Loaded model {loaded_ids} does not match expected '{expected_model_key}' "
                f"(missing tokens: {missing})"
            )
            return False, info

    payload = build_request_payload(spec, make_probe_messages())
    if loaded_ids:
        payload["model"] = loaded_ids[0]

    t0 = time.perf_counter()
    resp = await client.post(chat_url, json=payload)
    elapsed = time.perf_counter() - t0
    info["http_status"] = resp.status_code
    info["elapsed_s"] = round(elapsed, 2)

    if resp.status_code != 200:
        info["error"] = resp.text[:800]
        return False, info

    body = resp.json()
    tracker.record_response(
        body,
        model=loaded_ids[0] if loaded_ids else spec.model_id,
        call_id=f"probe_local_{spec_key}",
        latency_ms=elapsed * 1000.0,
        provider_override="local",
    )

    choice_obj = (body.get("choices") or [{}])[0]
    content = (choice_obj.get("message") or {}).get("content")
    finish_reason = choice_obj.get("finish_reason")
    usage = body.get("usage") or {}

    ok, parsed, parse_err = parse_agent_json(content, vendor_a="Kova", vendor_b="Veln")
    info.update(
        {
            "finish_reason": finish_reason,
            "usage": usage,
            "parse_ok": ok,
            "parse_error": parse_err,
            "parsed": parsed,
            "raw_preview": (content or "")[:300],
        }
    )
    return bool(ok and finish_reason != "length"), info


async def main_async(args: argparse.Namespace) -> int:
    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    all_passed = True
    results: list[dict[str, Any]] = []

    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag=f"probe_{args.rail}",
        results_dir=RESULTS_DIR,
        max_budget_usd=args.max_budget_usd,
        is_local=(args.rail == "local"),
        flush_every=1,
    )

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if args.rail in ("cloud", "all"):
                for key in ("deepseek", "gpt6luna"):
                    print(f"[PROBE] Cloud model: {key} ({MODEL_SPECS[key].model_id}) ...")
                    ok, info = await probe_cloud_model(
                        client, MODEL_SPECS[key], tracker, args.deepseek_provider
                    )
                    info["passed"] = ok
                    results.append(info)
                    print(json.dumps(info, indent=2, ensure_ascii=False))
                    if not ok:
                        all_passed = False

            if args.rail in ("local", "all"):
                print(f"[PROBE] Local llama-server ({get_local_base_url()}) ...")
                ok, info = await probe_local_server(client, args.local_model, tracker)
                info["passed"] = ok
                results.append(info)
                print(json.dumps(info, indent=2, ensure_ascii=False))
                if not ok:
                    all_passed = False
    except BudgetExceededError as exc:
        print(f"[BUDGET ERROR] {exc}", file=sys.stderr)
        return 2
    finally:
        tracker.finalize()

    print("\n=== PROBE SUMMARY ===")
    for r in results:
        label = r.get("model_key") or f"local({r.get('loaded_models')})"
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"  {status:4s} | {label:10s} | HTTP {r.get('http_status')} | "
            f"provider={r.get('provider_used')} | reas={r.get('reasoning_tokens', 0)} | "
            f"finish={r.get('finish_reason')} | {r.get('elapsed_s')}s"
        )

    return 0 if all_passed else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="this study API & local preflight probe.")
    parser.add_argument(
        "--rail",
        choices=["cloud", "local", "all"],
        default="all",
        help="Which rail(s) to probe.",
    )
    parser.add_argument(
        "--deepseek-provider",
        choices=["sail", "deepinfra"],
        default="sail",
        help="DeepSeek OpenRouter endpoint (default: sail -> sail-research/fp4).",
    )
    parser.add_argument(
        "--local-model",
        choices=["qwen3-4b", "llama-8b"],
        default=None,
        help="Optional expected local model key to assert against /v1/models.",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=0.05,
        help="Hard USD budget cap for probe (default: $0.05).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))
