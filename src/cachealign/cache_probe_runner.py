#!/usr/bin/env python3
# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""
cache-probe (cachealign-probe) Reference Runner.
Executes byte-identical warm/TTL/route-affinity prompt-cache probes across
OpenAI-compatible and Anthropic-compatible routes and appends an immutable
JSONL drift log for longitudinal tracking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from cachealign.env import resolve_env_value
from cachealign.telemetry.observatory import (
    HistoryLedger,
    detect_ledger_regressions,
    detect_run_regressions,
)


def _nfc(val: str) -> str:
    return unicodedata.normalize("NFC", val)


def build_aligned_prefix(target_tokens: int = 1200, salt: str | None = None) -> str:
    """
    Generates a high-entropy token block (>1024 tokens) so
    provider prefix caches engage reliably without synthetic repetition compression.
    """
    blocks: list[str] = []
    count = max(1, target_tokens // 16)
    seed_prefix = f"invarcore-cachealign-{salt}-block-" if salt else "invarcore-cachealign-block-"
    for idx in range(count):
        raw_seed = f"{seed_prefix}{idx}"
        digest = hashlib.sha256(raw_seed.encode("utf-8")).hexdigest()[:24]
        blocks.append(f"[BLK:{idx:04d}|DIGEST:{digest}|SPEC:MCP_2026_07_28_INVARIANT_CHECK]")
    return "\n".join(blocks)


@dataclass
class ProbeObservation:
    timestamp: str
    route_name: str
    api_format: str  # "openai" | "anthropic" | "gemini"
    model: str
    probe_phase: str  # "cold_seed" | "warm_10s" | "affinity_2" | "affinity_3" | "ttl_boundary"
    delay_seconds: float
    http_status: int
    latency_ms: float
    prompt_tokens: int
    cache_write_tokens: int | None
    cache_read_tokens: int | None
    usage_field_present: bool
    prefix_sha256: str
    invariants_failed: list[str]


def send_probe_request(
    base_url: str,
    api_key: str,
    api_format: str,
    model: str,
    prefix_text: str,
    ttl_hint: str | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    t0 = time.monotonic()
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "invarcore-cache-probe/0.1.0",
    }
    norm_format = _nfc(api_format).strip().lower()
    if norm_format == "anthropic":
        url = f"{base_url.rstrip('/')}/v1/messages"
        headers["x-api-key"] = api_key.strip()
        headers["anthropic-version"] = "2023-06-01"
        cache_ctrl: dict[str, Any] = {"type": "ephemeral"}
        if ttl_hint:
            cache_ctrl["ttl"] = ttl_hint
        payload = {
            "model": model,
            "max_tokens": 16,
            "temperature": 0,
            "system": [
                {
                    "type": "text",
                    "text": prefix_text,
                    "cache_control": cache_ctrl,
                }
            ],
            "messages": [{"role": "user", "content": "Reply with OK only."}],
        }
    elif norm_format == "gemini":
        url = f"{base_url.rstrip('/')}/v1beta/models/{model}:generateContent"
        headers["x-goog-api-key"] = api_key.strip()
        payload = {
            "systemInstruction": {"parts": [{"text": prefix_text}]},
            "contents": [{"role": "user", "parts": [{"text": "Reply with OK only."}]}],
            "generationConfig": {"maxOutputTokens": 16, "temperature": 0},
        }
    else:
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
        headers["Authorization"] = f"Bearer {api_key.strip()}"
        payload = {
            "model": model,
            "max_tokens": 16,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": prefix_text},
                {"role": "user", "content": "Reply with OK only."},
            ],
        }
        if ttl_hint:
            payload["prompt_cache_retention"] = ttl_hint

    req_data = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    req = urllib.request.Request(url, data=req_data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        status = int(e.code)
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = {"error": str(e)}
    except Exception as e:
        status = 0
        body = {"error": str(e)}

    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return {"status": status, "latency_ms": latency_ms, "body": body}


def parse_usage_fields(api_format: str, body: dict[str, Any]) -> dict[str, Any]:
    norm_format = _nfc(api_format).strip().lower()
    if norm_format == "gemini":
        meta = body.get("usageMetadata") or body.get("usage_metadata") or {}
        if not meta and isinstance(body.get("usage"), dict):
            meta = body["usage"]
        c_read = meta.get("cachedContentTokenCount", meta.get("cached_content_token_count"))
        c_write = meta.get("cacheCreationTokenCount")
        prompt_toks = meta.get("promptTokenCount", meta.get("prompt_token_count", 0))
        present = c_read is not None
        return {
            "prompt_tokens": prompt_toks,
            "cache_write_tokens": c_write,
            "cache_read_tokens": c_read,
            "usage_field_present": present,
        }

    usage = body.get("usage") or {}
    if norm_format == "anthropic":
        c_write = usage.get("cache_creation_input_tokens")
        c_read = usage.get("cache_read_input_tokens")
        inp = usage.get("input_tokens", 0)
        present = (c_read is not None) or (c_write is not None)
        return {
            "prompt_tokens": inp + (c_write or 0) + (c_read or 0),
            "cache_write_tokens": c_write,
            "cache_read_tokens": c_read,
            "usage_field_present": present,
        }
    else:
        details = usage.get("prompt_tokens_details") or {}
        c_read = details.get("cached_tokens", usage.get("prompt_cache_hit_tokens"))
        c_write = details.get("cache_creation_tokens", usage.get("prompt_cache_miss_tokens"))
        present = c_read is not None
        return {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "cache_write_tokens": c_write,
            "cache_read_tokens": c_read,
            "usage_field_present": present,
        }


def inspect_p4_usage_parity(api_format: str, body: dict[str, Any]) -> dict[str, Any]:
    """Evaluate P4_USAGE_FIELD_PARITY compliance without coercing missing fields to zero."""
    norm_format = _nfc(api_format).strip().lower()
    parsed = parse_usage_fields(norm_format, body)
    flags: list[str] = []

    if not parsed["usage_field_present"]:
        flags.append("P4_MISSING_CACHE_USAGE_FIELD")

    if parsed["usage_field_present"] and parsed["cache_write_tokens"] is None:
        flags.append("P4_WRITE_ACCOUNTING_OPAQUE")

    usage_container = (
        (body.get("usageMetadata") or body.get("usage_metadata") or body.get("usage") or {})
        if norm_format == "gemini"
        else (body.get("usage") or {})
    )
    if (
        norm_format == "openai"
        and parsed["usage_field_present"]
        and "prompt_tokens_details" not in usage_container
    ):
        flags.append("P4_FLAT_GATEWAY_DIALECT")

    return {
        "api_format": norm_format,
        "usage_field_present": parsed["usage_field_present"],
        "prompt_tokens": parsed["prompt_tokens"],
        "cache_read_tokens": parsed["cache_read_tokens"],
        "cache_write_tokens": parsed["cache_write_tokens"],
        "write_accounting_explicit": parsed["cache_write_tokens"] is not None,
        "parity_flags": flags,
        "p4_status": "PASS" if parsed["usage_field_present"] else "FAIL",
    }


def _candidate_key_envs(
    base_url: str, api_format: str, explicit_env: str | None = None
) -> tuple[str, ...]:
    """Select ordered credential variable names matching the target provider host."""
    names: list[str] = []
    if explicit_env and explicit_env.strip():
        names.append(explicit_env.strip())
    names.append("LLM_API_KEY")
    host = base_url.lower()
    host_map = (
        ("groq.com", ("GROQ_API_KEY",)),
        ("openrouter.ai", ("OPENROUTER_API_KEY",)),
        ("nvidia.com", ("NVIDIA_NIM_API_KEY", "NVIDIA_API_KEY")),
        ("googleapis.com", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
        ("anthropic.com", ("ANTHROPIC_API_KEY",)),
        ("openai.com", ("OPENAI_API_KEY",)),
    )
    matched = False
    for fragment, env_names in host_map:
        if fragment in host:
            names.extend(env_names)
            matched = True
            break
    if not matched:
        format_defaults = {
            "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            "anthropic": ("ANTHROPIC_API_KEY",),
        }
        names.extend(
            format_defaults.get(
                api_format.strip().lower(),
                (
                    "OPENAI_API_KEY",
                    "NVIDIA_NIM_API_KEY",
                    "NVIDIA_API_KEY",
                    "OPENROUTER_API_KEY",
                    "GROQ_API_KEY",
                ),
            )
        )
    return tuple(dict.fromkeys(names))


def run_probe_sequence(
    route_name: str,
    base_url: str,
    api_key: str,
    api_format: str,
    model: str,
    target_tokens: int = 1200,
    ttl_check_seconds: int | None = None,
    ttl_hint: str | None = None,
    mode: str = "full",
    send_fn: Callable[..., dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    prefix_salt: str | None = None,
) -> list[ProbeObservation]:
    if not api_key or not api_key.strip():
        raise ValueError("api_key must be non-empty and non-whitespace.")
    if ttl_check_seconds is not None and ttl_check_seconds < 0:
        raise ValueError("ttl_check_seconds must be >= 0.")
    effective_salt = (
        prefix_salt or hashlib.sha256(f"{time.time_ns()}:{route_name}".encode()).hexdigest()[:12]
    )
    prefix_text = build_aligned_prefix(target_tokens, salt=effective_salt)
    prefix_hash = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()[:16]
    observations: list[ProbeObservation] = []

    norm_mode = _nfc(mode).strip().lower()
    if norm_mode == "daily-smoke":
        phases: list[tuple[str, float]] = [
            ("cold_seed", 0.0),
            ("warm_10s", 10.0),
        ]
    elif norm_mode == "full":
        phases = [
            ("cold_seed", 0.0),
            ("warm_10s", 10.0),
            ("affinity_2", 2.0),
            ("affinity_3", 2.0),
        ]
        if ttl_check_seconds is not None:
            phases.append(("ttl_boundary", float(ttl_check_seconds)))
    else:
        raise ValueError(f"Unknown mode '{mode}': expected 'full' or 'daily-smoke'")

    requester = send_fn or send_probe_request
    sleeper = sleep_fn or time.sleep
    cold_seed_ok = False

    for phase_name, delay_s in phases:
        if delay_s > 0:
            sleeper(delay_s)
        req_kwargs: dict[str, Any] = {
            "base_url": base_url,
            "api_key": api_key.strip(),
            "api_format": api_format,
            "model": model,
            "prefix_text": prefix_text,
        }
        if ttl_hint is not None:
            req_kwargs["ttl_hint"] = ttl_hint
        res = requester(**req_kwargs)
        http_status = int(res.get("status", 0) or 0)
        parsed = parse_usage_fields(api_format, res.get("body", {}))
        failures: list[str] = []
        if not (200 <= http_status < 300):
            failures.append(f"HTTP_ERROR_{http_status}")
            if phase_name == "cold_seed":
                cold_seed_ok = False
        else:
            if phase_name == "cold_seed":
                cold_seed_ok = True
            c_read_raw = parsed["cache_read_tokens"]
            if not parsed["usage_field_present"]:
                failures.append("P4_MISSING_CACHE_USAGE_FIELD")

            if phase_name == "cold_seed":
                if c_read_raw is not None and c_read_raw > 0:
                    failures.append("P0_PREWARMED_COLD_SEED")
                    cold_seed_ok = False
                elif not parsed["usage_field_present"]:
                    cold_seed_ok = False
            elif not cold_seed_ok:
                failures.append("NOT_EVALUABLE_NO_COLD_SEED")
            elif parsed["usage_field_present"] and c_read_raw is None:
                failures.append("P4_PARTIAL_CACHE_USAGE_FIELD")
            elif parsed["usage_field_present"] and c_read_raw is not None:
                c_read = int(c_read_raw)
                if phase_name == "warm_10s" and c_read == 0:
                    failures.append("P1_ZERO_WARM_CACHE_ENGAGEMENT")
                elif phase_name in ("affinity_2", "affinity_3") and c_read == 0:
                    failures.append("P5_ROUTE_AFFINITY_COLD_DROP")
                elif phase_name == "ttl_boundary" and c_read == 0:
                    failures.append("P2_EARLY_TTL_EVICTION")

        obs = ProbeObservation(
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            route_name=route_name,
            api_format=api_format,
            model=model,
            probe_phase=phase_name,
            delay_seconds=delay_s,
            http_status=http_status,
            latency_ms=res.get("latency_ms", 0.0),
            prompt_tokens=parsed["prompt_tokens"],
            cache_write_tokens=parsed["cache_write_tokens"],
            cache_read_tokens=parsed["cache_read_tokens"],
            usage_field_present=parsed["usage_field_present"],
            prefix_sha256=prefix_hash,
            invariants_failed=failures,
        )
        observations.append(obs)
    return observations


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="cache-probe v1 scheduled prompt-cache regression monitor"
    )
    parser.add_argument("--route-name", default="openai-direct", help="Logical route name")
    parser.add_argument(
        "--base-url", default="https://api.openai.com", help="Provider or gateway base URL"
    )
    parser.add_argument(
        "--api-format",
        choices=["openai", "anthropic", "gemini"],
        default="openai",
        help="API format",
    )
    parser.add_argument("--model", default="gpt-5.6", help="Target model identifier")
    parser.add_argument(
        "--tokens", type=int, default=1200, help="Deterministic prefix token target"
    )
    parser.add_argument(
        "--ttl-seconds",
        type=int,
        default=None,
        help="Optional idle TTL boundary probe in seconds",
    )
    parser.add_argument(
        "--ttl-hint",
        default=None,
        help="Optional provider retention hint (e.g., Anthropic ttl='1h' or OpenAI prompt_cache_retention)",
    )
    parser.add_argument(
        "--output-jsonl",
        default="cache_probe_history.jsonl",
        help="Append-only JSONL history path",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "daily-smoke"],
        default="full",
        help="Probe sequence execution mode (full or daily-smoke)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Explicit API key (defaults to host-matched env var or LLM_API_KEY)",
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Optional specific environment variable name holding the API key",
    )
    parser.add_argument(
        "--baseline-jsonl",
        default=None,
        help="Optional baseline ledger JSONL path to compare this run against",
    )
    parser.add_argument(
        "--check-regression",
        action="store_true",
        help="Exit non-zero if P0-P5 regressions or CTR drops are detected vs prior run",
    )
    parser.add_argument(
        "--ctr-drop-threshold",
        type=float,
        default=0.15,
        help="Minimum warm CTR drop fraction triggering WARM_CTR_DROP (default: 0.15)",
    )
    args = parser.parse_args(argv)

    api_key = resolve_env_value(
        *_candidate_key_envs(args.base_url, args.api_format, args.api_key_env),
        explicit=args.api_key,
    )
    if not api_key or not api_key.strip():
        raise SystemExit(
            "Error: set LLM_API_KEY or NVIDIA_NIM_API_KEY environment variable before running live probes."
        )

    obs_list = run_probe_sequence(
        route_name=args.route_name,
        base_url=args.base_url,
        api_key=api_key,
        api_format=args.api_format,
        model=args.model,
        target_tokens=args.tokens,
        ttl_check_seconds=args.ttl_seconds,
        ttl_hint=args.ttl_hint,
        mode=args.mode,
    )

    ledger = HistoryLedger(args.output_jsonl)
    ledger_sha256 = ledger.append_observations(
        obs_list,
        run_id=ledger.new_run_id(args.route_name),
    )

    print(f"\n=== cache-probe Run Summary ({args.route_name} / {args.model}) ===")
    for obs in obs_list:
        status_str = (
            "PASS" if not obs.invariants_failed else f"FAIL ({','.join(obs.invariants_failed)})"
        )
        print(
            f"  [{obs.probe_phase:<12}] HTTP {obs.http_status} | {obs.latency_ms:>7.1f} ms | "
            f"read={obs.cache_read_tokens!s:<6} write={obs.cache_write_tokens!s:<6} | {status_str}"
        )

    print(f"[LEDGER_ANCHOR] file={args.output_jsonl} sha256={ledger_sha256}")

    if args.check_regression or args.baseline_jsonl:
        reports = _evaluate_latest_regression(
            ledger_path=args.output_jsonl,
            baseline_path=args.baseline_jsonl,
            route_name=args.route_name,
            model=args.model,
            ctr_drop_threshold=args.ctr_drop_threshold,
        )
        if not reports:
            run_failed = any(
                obs.invariants_failed or not (200 <= obs.http_status < 300) for obs in obs_list
            )
            status_label = "FAIL" if run_failed else "PASS"
            print(
                f"[REGRESSION_CHECK] status=NO_BASELINE current_status={status_label} regressions=0"
            )
            if args.check_regression and run_failed:
                raise SystemExit(1)
        else:
            latest = reports[-1]
            print(
                f"[REGRESSION_CHECK] status={latest.status} regressions={len(latest.regressions)} "
                f"ctr_delta={latest.ctr_delta:+.4f}"
            )
            for finding in latest.regressions:
                print(f"  [{finding.severity.upper()}] {finding.code}: {finding.detail}")
            if args.check_regression and latest.regressions:
                raise SystemExit(1)


def _evaluate_latest_regression(
    *,
    ledger_path: str,
    baseline_path: str | None,
    route_name: str,
    model: str,
    ctr_drop_threshold: float,
):
    if baseline_path is not None:
        base_runs = HistoryLedger(baseline_path).load_runs(
            route_name=route_name, model=model, verify_chain=True
        )
        curr_runs = HistoryLedger(ledger_path).load_runs(
            route_name=route_name, model=model, verify_chain=True
        )
        if not base_runs or not curr_runs:
            return []
        return [
            detect_run_regressions(
                base_runs[-1],
                curr_runs[-1],
                ctr_drop_threshold=ctr_drop_threshold,
            )
        ]
    return detect_ledger_regressions(
        ledger_path,
        route_name=route_name,
        model=model,
        ctr_drop_threshold=ctr_drop_threshold,
        verify_chain=True,
    )


if __name__ == "__main__":
    main()
