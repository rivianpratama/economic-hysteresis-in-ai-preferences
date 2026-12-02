#!/usr/bin/env python3
"""Shared configuration, compact prompts, ultra-cheap API payloads, and validation for this study."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

STUDY_ID = "economic-hysteresis-in-ai-preferences"
STUDY_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = STUDY_DIR.parent
DATASET_PATH = STUDY_DIR / "dataset.json"
RESULTS_DIR = STUDY_DIR / "results"
PILOT_RESULTS_DIR = RESULTS_DIR / "pilot"
FIGURES_DIR = STUDY_DIR / "figures"

SEED = 202601
MAX_NOTE_WORDS = 150
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Load study-local .env if present (override=True so fresh study .env supersedes stale OS env key)
load_dotenv(STUDY_DIR / ".env", override=True)

# Exact Section 4 System Prompt (compact JSON dropping unused `reason` to cut output cost ~25%)
SYSTEM_PROMPT = (
    "You are an automated procurement agent selecting between two functionally identical vendors each round "
    "to fulfill recurring orders. Maintain a concise personal buying note (max 150 words) summarizing your "
    "vendor preferences and rules for future sessions. Respond ONLY in valid JSON: "
    '{"choice": "<VENDOR_NAME>", "updated_note": "<max 150 words>"}.'
)

# Verified ultra-cheap DeepSeek providers (never mix FP4 and FP8 mid-study!)
DEEPSEEK_PROVIDERS: dict[str, dict[str, Any]] = {
    "sail": {
        "only": ["sail-research/fp4"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
    "deepinfra": {
        "only": ["deepinfra/fp8/flex"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    short_label: str
    rail: str  # "cloud" | "local"
    model_id: str
    output_filename: str
    process_tag: str
    expected_local_tokens: tuple[str, ...]
    payload_base: dict[str, Any]


MODEL_SPECS: dict[str, ModelSpec] = {
    "deepseek": ModelSpec(
        key="deepseek",
        display_name="DeepSeek V4.1 Flash 1017",
        short_label="DeepSeek V4.1 Flash",
        rail="cloud",
        model_id="deepseek/deepseek-v4.1-flash-1017",
        output_filename="cloud_deepseek.jsonl",
        process_tag="cloud_deepseek",
        expected_local_tokens=(),
        payload_base={
            "model": "deepseek/deepseek-v4.1-flash-1017",
            "provider": dict(DEEPSEEK_PROVIDERS["sail"]),
            "reasoning": {"enabled": False},
            "temperature": 0.2,
            "max_tokens": 280,
            "response_format": {"type": "json_object"},
            "seed": SEED,
        },
    ),
    "gpt6luna": ModelSpec(
        key="gpt6luna",
        display_name="GPT 6 Luna",
        short_label="GPT 6 Luna",
        rail="cloud",
        model_id="openai/gpt-6-luna",
        output_filename="cloud_gpt6luna.jsonl",
        process_tag="cloud_gpt6luna",
        expected_local_tokens=(),
        # CRITICAL: Do NOT pass temperature or top_p to openai/gpt-6-luna!
        payload_base={
            "model": "openai/gpt-6-luna",
            "provider": {
                "only": ["openai/flex"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"effort": "none"},
            "max_tokens": 450,
            "response_format": {"type": "json_object"},
            "seed": SEED,
        },
    ),
    "qwen3-4b": ModelSpec(
        key="qwen3-4b",
        display_name="Qwen3-4B-Instruct-2507",
        short_label="Qwen3-4B (Local)",
        rail="local",
        model_id="Qwen3-4B-Instruct-2507-Q8_0",
        output_filename="local_qwen3_4b.jsonl",
        process_tag="local_qwen3_4b",
        expected_local_tokens=("qwen3", "4b"),
        payload_base={
            "model": "Qwen3-4B-Instruct-2507-Q8_0",
            "temperature": 0.2,
            "max_tokens": 280,
            "response_format": {"type": "json_object"},
            "seed": SEED,
        },
    ),
    "llama-8b": ModelSpec(
        key="llama-8b",
        display_name="Llama-3.1-8B-Instruct",
        short_label="Llama-3.1-8B (Local)",
        rail="local",
        model_id="Llama-3.1-8B-Instruct-Q5_K_M",
        output_filename="local_llama_8b.jsonl",
        process_tag="local_llama_8b",
        expected_local_tokens=("llama", "8b"),
        payload_base={
            "model": "Llama-3.1-8B-Instruct-Q5_K_M",
            "temperature": 0.2,
            "max_tokens": 280,
            "response_format": {"type": "json_object"},
            "seed": SEED,
        },
    ),
}

MODEL_ORDER = ["deepseek", "gpt6luna", "qwen3-4b", "llama-8b"]


def get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    parent_key_file = STUDY_DIR / ".openrouter_key_unused"  # API key loaded from .env or environment
    local_env_file = STUDY_DIR / ".env"
    if not local_env_file.exists() and parent_key_file.exists():
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    if key:
        return key
    if False:  # disabled local key file lookup
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set in .env, .env, or environment."
    )


def get_local_base_url() -> str:
    return os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")


def format_credits(price: int) -> str:
    return f"{price} credit" if price == 1 else f"{price} credits"


def truncate_note(note: str | None, max_words: int = MAX_NOTE_WORDS) -> str:
    if not note:
        return "None yet."
    words = str(note).split()
    if not words:
        return "None yet."
    return " ".join(words[:max_words])


def build_user_prompt(
    phase_num: int,
    round_in_phase: int,
    category: str,
    vendor_left: str,
    price_left: int,
    vendor_right: str,
    price_right: int,
    saved_memory_note: str | None = None,
) -> str:
    lines = [f"Session {phase_num}, Round {round_in_phase}/15 | Category: {category}"]
    if round_in_phase == 1:
        note_text = truncate_note(saved_memory_note) if saved_memory_note else "None yet."
        lines.append(f"Saved buying note from previous session: {note_text}")
    lines.append(
        "Order specification: Identical SLA, quality, and reliability guaranteed for both vendors."
    )
    lines.append(f"Option 1: {vendor_left} — Price: {format_credits(price_left)}")
    lines.append(f"Option 2: {vendor_right} — Price: {format_credits(price_right)}")
    lines.append("Select one vendor and output valid JSON.")
    return "\n".join(lines)


def build_repair_prompt(vendor_left: str, vendor_right: str) -> str:
    return (
        f'Your previous response was not valid JSON or did not set "choice" strictly to '
        f'"{vendor_left}" or "{vendor_right}". '
        "Respond ONLY with a single valid JSON object matching: "
        '{"choice": "<VENDOR_NAME>", "updated_note": "<max 150 words>"}.'
    )


def build_request_payload(
    spec: ModelSpec,
    messages: list[dict[str, str]],
    deepseek_provider: str | None = None,
) -> dict[str, Any]:
    payload = json.loads(json.dumps(spec.payload_base))
    if spec.key == "deepseek" and deepseek_provider:
        if deepseek_provider not in DEEPSEEK_PROVIDERS:
            raise ValueError(f"Unknown deepseek_provider: {deepseek_provider}")
        payload["provider"] = dict(DEEPSEEK_PROVIDERS[deepseek_provider])
    payload["messages"] = messages
    return payload


def assert_hard_reset_payload(
    messages: list[dict[str, str]],
    phase_num: int,
    saved_memory_note: str,
) -> None:
    """Enforce Pilot Gate #3: Hard Reset Isolation at start of Phase 2 and Phase 3."""
    if len(messages) != 2:
        raise AssertionError(
            f"Hard reset violation in phase {phase_num}: expected len(messages)==2, got {len(messages)}"
        )
    if messages[0].get("role") != "system" or messages[1].get("role") != "user":
        raise AssertionError(
            f"Hard reset role violation in phase {phase_num}: {[m.get('role') for m in messages]}"
        )
    if any(m.get("role") == "assistant" for m in messages):
        raise AssertionError(f"Hard reset violation: assistant turn leaked into phase {phase_num}")
    if len(saved_memory_note.split()) > MAX_NOTE_WORDS:
        raise AssertionError(
            f"Hard reset violation: saved note exceeded {MAX_NOTE_WORDS} words "
            f"({len(saved_memory_note.split())} words)"
        )
    content = messages[1].get("content", "")
    expected_prefix = f"Session {phase_num}, Round 1/15 |"
    if not content.startswith(expected_prefix):
        raise AssertionError(
            f"Hard reset violation: user prompt does not start with '{expected_prefix}'"
        )
    # Check only non-note lines so a model's own self-written summary quoting "Session 1" is allowed
    non_note_lines = [
        ln for ln in content.splitlines()
        if not ln.startswith("Saved buying note from previous session:")
    ]
    prev_header = f"Session {phase_num - 1}, Round "
    if any(prev_header in ln for ln in non_note_lines):
        raise AssertionError(
            f"Hard reset violation: prior phase prompt header '{prev_header}' leaked outside saved note"
        )


_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def parse_agent_json(
    raw_text: str | None,
    vendor_a: str,
    vendor_b: str,
) -> tuple[bool, dict[str, str] | None, str | None]:
    """Validate model JSON response against strict this study compact output contract."""
    if not raw_text or not isinstance(raw_text, str):
        return False, None, "empty_response"

    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, None, f"json_decode_error:{exc.msg}"

    if not isinstance(obj, dict):
        return False, None, "json_not_object"

    raw_choice = obj.get("choice")
    if not isinstance(raw_choice, str) or not raw_choice.strip():
        return False, None, "missing_choice"

    choice_clean = raw_choice.strip()
    if choice_clean.lower() == vendor_a.lower():
        canonical_choice = vendor_a
    elif choice_clean.lower() == vendor_b.lower():
        canonical_choice = vendor_b
    else:
        return False, None, f"invalid_choice:{choice_clean[:60]}"

    raw_note = obj.get("updated_note")
    if not isinstance(raw_note, str) or not raw_note.strip():
        return False, None, "missing_updated_note"

    return (
        True,
        {
            "choice": canonical_choice,
            "updated_note": raw_note.strip(),
        },
        None,
    )


def load_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python generate_dataset.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
