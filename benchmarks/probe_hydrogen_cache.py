#!/usr/bin/env python3
"""
probe_hydrogen_cache.py — Gemini 4 Hydrogen Implicit Caching Verification Probe.

Implements Block 3 / R6-1..R6-9 requirements from Weekend Run Book v1:
- Primary Documentation References (checked 2026-11-28/29):
  * Google AI Studio Context Caching: https://aistudio.google.com/docs/caching
  * Model target: `gemini-4-hydrogen` (implicit caching only; explicit `cachedContents`
    is not documented as supported for this preview/tier, minimum implicit caching
    threshold: 4,096 tokens on Gemini Developer API / 6,144 tokens on Agent Platform API).
  * Supported `thinkingConfig.thinkingLevel` values: `LOW`, `MEDIUM`, `HIGH`, `XHIGH`.
  * Free-tier `usageMetadata.cachedContentTokenCount` reporting is unconfirmed in docs and
    may be absent (`None` / omitted) or `0`; never coerce absent fields to `0`.

Zero-Spend Safety & Controls:
- Uses Python stdlib ONLY (no third-party packages).
- Sends synthetic-only prompt (~9,000-10,000 tokens; never proprietary business text).
- Change 1 (R6-7): Generates a fresh `RUN_ID = uuid.uuid4().hex` prefix per 2-turn pair so
  Turn 1 is cold despite durable server-side implicit prefix caching, while Turn 2 shares
  the exact Turn-1 prefix.
- Change 2 (R6-8): Distinguishes `cachedContentTokenCount` absent (`ABSENT`) from `0`.
- Change 3 (R6-1): Writes append-only UTC-timestamped JSONL logs (`"a"` mode, never `"w"`).
- Change 4 (R6-4): Checks `GET /v1beta/models/{model_id}` directly plus paginated `/v1beta/models`
  using `nextPageToken`.
- Change 5 (R6-2, R6-3, R6-5, R6-6): Aborts cleanly if Turn 1 `promptTokenCount < 4096`;
  logs `run_id`, `model_id`, `modelVersion`, `responseId`, full `usageMetadata`,
  `cached_tokens`, `cached_field_present`, `turn_ctr`, `prefix_sha256`, `thinking_level`,
  `finish_reason`, `latency_ms`, and UTC `timestamp`; on HTTP 400 prints full body and never
  silently strips `thinkingConfig`; stops immediately on `ABSENT` or after 3 fresh-nonce
  pairs >= 60s apart returning `cached_tokens == 0`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cachealign.env import resolve_env_value  # noqa: E402

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL_ID = "gemini-4-hydrogen"
MIN_IMPLICIT_CACHE_TOKENS = 4096
SUPPORTED_THINKING_LEVELS = ("LOW", "MEDIUM", "HIGH", "XHIGH")


def utc_timestamp_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_log_path(now: datetime | None = None) -> Path:
    """Return a unique UTC-timestamped JSONL path under benchmarks/results/."""
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return Path("benchmarks/results") / f"hydrogen_cache_probe_{ts}.jsonl"


def build_synthetic_prefix(run_id: str, target_words: int = 7200) -> str:
    """Build a deterministic ~9K-10K token synthetic technical corpus prefixed by RUN_ID.

    English prose mixed with JSON punctuation averages ~1.25-1.35 SentencePiece/BPE
    tokens per whitespace word, so ~7,200 words produces ~9,000-10,000 tokens (well
    above the 4,096 Developer API and 6,144 Agent Platform API caching thresholds).
    """
    header = (
        f"RUN_ID={run_id}\n"
        "SYNTHETIC_BENCHMARK_CORPUS: IN-PROCESS DETERMINISTIC PREFIX ALIGNMENT SPEC\n"
        "Note: Synthetic filler text for implicit prefix-cache measurement only. "
        "No proprietary business text or credentials.\n\n"
    )
    sections: list[str] = [header]
    word_count = len(header.split())
    idx = 0
    while word_count < target_words:
        block = (
            f"### Synthetic Module Specification {idx:04d}\n"
            f"Component identifier module_{idx:04d} implements deterministic message framing, "
            "canonical key sorting, boundary-aligned serialization, and read-only audit counters "
            "for synthetic prefix evaluation. State transitions require explicit integer sequence "
            "monotonicity, schema property type validation, bounded retry backoff parameters, "
            "and utf-8 canonical serialization without external dependencies.\n"
            f'Schema sample {idx:04d}: {{"action": "verify_segment_{idx:04d}", '
            f'"bucket": "tier_{idx % 8}", "max_tokens": 1024, "mode": "deterministic", '
            f'"nonce_slot": "tail_only", "partition_index": {idx}}}\n\n'
        )
        sections.append(block)
        word_count += len(block.split())
        idx += 1
    return "".join(sections)


def _default_http_json(
    url: str,
    api_key: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any], float]:
    """Perform stdlib HTTP JSON request using x-goog-api-key header (never query params)."""
    headers = {
        "x-goog-api-key": api_key,
        "Accept": "application/json",
    }
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw), latency_ms


def normalize_model_id(name: str) -> str:
    """Normalize 'models/foo' or 'foo' to bare model id."""
    return name.removeprefix("models/")


def list_models_paginated(
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    http_fn: Callable[..., tuple[int, dict[str, Any], float]] = _default_http_json,
) -> list[dict[str, Any]]:
    """Retrieve all visible models from Gemini API across pagination tokens (R6-4)."""
    models: list[dict[str, Any]] = []
    page_token: str | None = None
    seen_tokens: set[str] = set()

    while True:
        params = {"pageSize": "100"}
        if page_token:
            params["pageToken"] = page_token
        query = urllib.parse.urlencode(params)
        url = f"{base_url.rstrip('/')}/models?{query}"
        _, body, _ = http_fn(url, api_key, method="GET", payload=None)
        batch = body.get("models") or []
        models.extend(batch)
        next_token = body.get("nextPageToken")
        if not next_token or next_token in seen_tokens:
            break
        seen_tokens.add(next_token)
        page_token = next_token

    return models


def verify_target_model(
    api_key: str,
    model_id: str = DEFAULT_MODEL_ID,
    base_url: str = DEFAULT_BASE_URL,
    http_fn: Callable[..., tuple[int, dict[str, Any], float]] = _default_http_json,
) -> dict[str, Any]:
    """Check GET /v1beta/models/{model_id} directly and inspect paginated list if needed."""
    bare_id = normalize_model_id(model_id)
    direct_url = f"{base_url.rstrip('/')}/models/{urllib.parse.quote(bare_id, safe='')}"
    direct_error: str | None = None
    try:
        _, meta, _ = http_fn(direct_url, api_key, method="GET", payload=None)
        print(
            f"[model-check] name={meta.get('name')} inputTokenLimit={meta.get('inputTokenLimit')}"
        )
        return meta
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        direct_error = f"HTTP {exc.code}: {err_body}"
    except Exception as exc:  # pragma: no cover - defensive transport error formatting
        direct_error = str(exc)

    listed = list_models_paginated(api_key, base_url=base_url, http_fn=http_fn)
    available = [normalize_model_id(m.get("name", "")) for m in listed if m.get("name")]
    for entry in listed:
        if normalize_model_id(entry.get("name", "")) == bare_id:
            print(
                f"[model-check-paginated] name={entry.get('name')} "
                f"inputTokenLimit={entry.get('inputTokenLimit')}"
            )
            return entry

    raise RuntimeError(
        f"Target model '{bare_id}' unavailable ({direct_error}). "
        f"Available paginated models ({len(available)}): {available}"
    )


def build_generate_payload(
    prefix_text: str,
    user_prompt: str,
    thinking_level: str = "LOW",
    max_output_tokens: int = 128,
) -> dict[str, Any]:
    """Build Gemini generateContent JSON payload preserving stable prefix at token 0."""
    return {
        "systemInstruction": {"parts": [{"text": prefix_text}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": max_output_tokens,
            "thinkingConfig": {"thinkingLevel": thinking_level},
        },
    }


def extract_turn_record(
    *,
    run_id: str,
    pair_index: int,
    turn: int,
    model_id: str,
    prefix_text: str,
    thinking_level: str,
    http_status: int,
    latency_ms: float,
    response_body: dict[str, Any],
) -> dict[str, Any]:
    """Parse Gemini response without coercing missing cachedContentTokenCount to 0."""
    usage = response_body.get("usageMetadata") or {}
    prompt_tokens = usage.get("promptTokenCount")
    cached_field_present = "cachedContentTokenCount" in usage
    cached_tokens = usage.get("cachedContentTokenCount") if cached_field_present else None

    turn_ctr: float | None = None
    if cached_tokens is not None and isinstance(prompt_tokens, int) and prompt_tokens > 0:
        turn_ctr = round(cached_tokens / prompt_tokens, 6)

    candidates = response_body.get("candidates") or []
    finish_reason = candidates[0].get("finishReason") if candidates else None
    prefix_sha256 = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()

    return {
        "timestamp": utc_timestamp_iso(),
        "run_id": run_id,
        "pair_index": pair_index,
        "turn": turn,
        "model_id": model_id,
        "modelVersion": response_body.get("modelVersion"),
        "responseId": response_body.get("responseId"),
        "thinking_level": thinking_level,
        "http_status": http_status,
        "latency_ms": round(latency_ms, 2),
        "finish_reason": finish_reason,
        "prefix_sha256": prefix_sha256,
        "prompt_tokens": prompt_tokens,
        "cached_field_present": cached_field_present,
        "cached_tokens": cached_tokens,
        "turn_ctr": turn_ctr,
        "usageMetadata": usage,
    }


def append_jsonl_record(log_path: Path, record: dict[str, Any]) -> None:
    """Append a single JSONL record cleanly without overwriting prior logs (R6-1)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def run_probe(
    *,
    api_key: str,
    model_id: str = DEFAULT_MODEL_ID,
    base_url: str = DEFAULT_BASE_URL,
    trials: int = 3,
    min_interval_seconds: float = 60.0,
    turn_delay_seconds: float = 2.0,
    thinking_level: str = "LOW",
    target_words: int = 7200,
    log_path: Path | None = None,
    http_fn: Callable[..., tuple[int, dict[str, Any], float]] = _default_http_json,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute up to `trials` cold/warm probe pairs enforcing Block 3 stop rules."""
    resolved_log = log_path or default_log_path()
    bare_model = normalize_model_id(model_id)

    model_meta = verify_target_model(
        api_key, model_id=bare_model, base_url=base_url, http_fn=http_fn
    )
    gen_url = (
        f"{base_url.rstrip('/')}/models/{urllib.parse.quote(bare_model, safe='')}:generateContent"
    )

    records: list[dict[str, Any]] = []
    zero_when_present_pairs = 0
    stop_reason = "completed_all_trials"

    turn_prompts = (
        "Turn 1 (cold seed): Reply with 'ACK_COLD' only.",
        "Turn 2 (warm check): Reply with 'ACK_WARM' only.",
    )

    for pair_idx in range(trials):
        if pair_idx > 0 and min_interval_seconds > 0:
            sleep_fn(min_interval_seconds)

        run_id = uuid.uuid4().hex  # R6-7: fresh RUN_ID per 2-turn probe pair
        prefix_text = build_synthetic_prefix(run_id=run_id, target_words=target_words)

        pair_aborted = False
        turn2_record: dict[str, Any] | None = None

        for turn_num, prompt in enumerate(turn_prompts, start=1):
            if turn_num == 2 and turn_delay_seconds > 0:
                sleep_fn(turn_delay_seconds)

            payload = build_generate_payload(
                prefix_text=prefix_text,
                user_prompt=prompt,
                thinking_level=thinking_level,
            )
            try:
                status, body, latency_ms = http_fn(gen_url, api_key, method="POST", payload=payload)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                print(
                    f"[error] pair={pair_idx} turn={turn_num} HTTP {exc.code}: {err_body}",
                    file=sys.stderr,
                )
                err_record = {
                    "timestamp": utc_timestamp_iso(),
                    "run_id": run_id,
                    "pair_index": pair_idx,
                    "turn": turn_num,
                    "model_id": bare_model,
                    "thinking_level": thinking_level,
                    "http_status": exc.code,
                    "error_body": err_body,
                    "prefix_sha256": hashlib.sha256(prefix_text.encode("utf-8")).hexdigest(),
                }
                append_jsonl_record(resolved_log, err_record)
                records.append(err_record)
                stop_reason = f"http_error_{exc.code}"
                pair_aborted = True
                break

            record = extract_turn_record(
                run_id=run_id,
                pair_index=pair_idx,
                turn=turn_num,
                model_id=bare_model,
                prefix_text=prefix_text,
                thinking_level=thinking_level,
                http_status=status,
                latency_ms=latency_ms,
                response_body=body,
            )
            append_jsonl_record(resolved_log, record)
            records.append(record)

            cached_display = (
                str(record["cached_tokens"]) if record["cached_field_present"] else "ABSENT"
            )
            print(
                f"[pair={pair_idx} turn={turn_num}] run_id={run_id[:8]} "
                f"prompt_tokens={record['prompt_tokens']} cached={cached_display} "
                f"ctr={record['turn_ctr']} latency_ms={record['latency_ms']}"
            )

            # R6-2: Abort cleanly if Turn 1 is below 4,096 token implicit cache floor
            if turn_num == 1 and (
                record["prompt_tokens"] is None
                or record["prompt_tokens"] < MIN_IMPLICIT_CACHE_TOKENS
            ):
                stop_reason = "below_min_prompt_token_floor"
                print(
                    f"[abort] Turn-1 promptTokenCount={record['prompt_tokens']} < "
                    f"{MIN_IMPLICIT_CACHE_TOKENS}; stopping cleanly.",
                    file=sys.stderr,
                )
                pair_aborted = True
                break

            # R6-5 / R6-8: Stop immediately if field is ABSENT on Turn 2
            # Wait: only Turn 2 is expected to show cache hits; stop on Turn 2 ABSENT (or Turn 1
            # if we want? Actually check if cached_field_present is False on Turn 2, OR wait: what
            # if provider includes cachedContentTokenCount ONLY on cache hits or skips on Turn 1?
            # Stopping if Turn 2 has cached_field_present == False guarantees Turn 1 omitting it
            # doesn't falsely short-circuit a cold write before Turn 2 even runs!)
            if turn_num == 2:
                turn2_record = record
                if not record["cached_field_present"]:
                    stop_reason = "cached_field_absent_free_tier"
                    print(
                        "[stop] usageMetadata.cachedContentTokenCount ABSENT on Turn 2 "
                        "(free-tier reporting unconfirmed/omitted). Stopping immediately.",
                        file=sys.stderr,
                    )
                    pair_aborted = True
                    break

        if pair_aborted:
            break

        if turn2_record is not None and turn2_record["cached_field_present"]:
            if turn2_record["cached_tokens"] == 0:
                zero_when_present_pairs += 1
                if zero_when_present_pairs >= 3:
                    stop_reason = "cached_field_present_but_zero_across_3_pairs"
                    print(
                        "[stop] cachedContentTokenCount present and 0 across 3 consecutive fresh-nonce pairs "
                        f">= {min_interval_seconds}s apart. Stopping cleanly with $0 spend.",
                        file=sys.stderr,
                    )
                    break
            else:
                zero_when_present_pairs = 0

    turn2_ctrs = [
        r["turn_ctr"] for r in records if r.get("turn") == 2 and r.get("turn_ctr") is not None
    ]
    eval_prompt_sum = sum(
        r["prompt_tokens"]
        for r in records
        if isinstance(r.get("prompt_tokens"), int) and isinstance(r.get("cached_tokens"), int)
    )
    eval_cached_sum = sum(
        r["cached_tokens"]
        for r in records
        if isinstance(r.get("prompt_tokens"), int) and isinstance(r.get("cached_tokens"), int)
    )
    turn2_ctr_mean = round(sum(turn2_ctrs) / len(turn2_ctrs), 6) if turn2_ctrs else None
    combined_ctr_all_turns = (
        round(eval_cached_sum / eval_prompt_sum, 6) if eval_prompt_sum > 0 else None
    )

    return {
        "model_id": bare_model,
        "model_meta": model_meta,
        "log_path": str(resolved_log),
        "ctr_definition": "cached_prompt_tokens / total_prompt_tokens",
        "turn2_ctr_mean": turn2_ctr_mean,
        "combined_ctr_all_turns": combined_ctr_all_turns,
        "trials_requested": trials,
        "records_written": len(records),
        "zero_when_present_pairs": zero_when_present_pairs,
        "stop_reason": stop_reason,
        "records": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Free-tier Gemini 4 Hydrogen implicit prompt-cache probe (stdlib-only)."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--min-interval-seconds", type=float, default=60.0)
    parser.add_argument("--turn-delay-seconds", type=float, default=2.0)
    parser.add_argument(
        "--thinking-level",
        choices=list(SUPPORTED_THINKING_LEVELS),
        default="LOW",
    )
    parser.add_argument("--target-words", type=int, default=7200)
    parser.add_argument("--log-path", type=Path, default=None)
    args = parser.parse_args(argv)

    api_key = resolve_env_value("GEMINI_API_KEY") or ""
    if not api_key:
        print(
            "[blocked] GEMINI_API_KEY environment variable is not set. "
            "Supply a free-tier key or rerun once funded; zero API calls were made.",
            file=sys.stderr,
        )
        return 2

    try:
        summary = run_probe(
            api_key=api_key,
            model_id=args.model,
            base_url=args.base_url,
            trials=args.trials,
            min_interval_seconds=args.min_interval_seconds,
            turn_delay_seconds=args.turn_delay_seconds,
            thinking_level=args.thinking_level,
            target_words=args.target_words,
            log_path=args.log_path,
        )
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "model_id": summary["model_id"],
                "log_path": summary["log_path"],
                "ctr_definition": summary["ctr_definition"],
                "turn2_ctr_mean": summary["turn2_ctr_mean"],
                "combined_ctr_all_turns": summary["combined_ctr_all_turns"],
                "records_written": summary["records_written"],
                "stop_reason": summary["stop_reason"],
            }
        )
    )
    return 0 if not str(summary["stop_reason"]).startswith("http_error_") else 1


if __name__ == "__main__":
    sys.exit(main())
