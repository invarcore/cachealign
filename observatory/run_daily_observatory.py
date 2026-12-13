#!/usr/bin/env python3
# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""
Longitudinal Multi-Provider Cache Observatory Runner.
Executes scheduled daily smoke probes across Anthropic, OpenAI, AWS Bedrock,
and NVIDIA NIM when provider credentials are present, skips unconfigured
providers cleanly with exit code 0, and appends observation vectors to
observatory/cache_probe_history.jsonl.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from cachealign.cache_probe_runner import ProbeObservation, run_probe_sequence
from cachealign.env import resolve_env_value
from cachealign.telemetry.observatory import HistoryLedger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cache_observatory")

OBSERVATORY_DIR = Path(__file__).resolve().parent
DEFAULT_HISTORY_FILE = OBSERVATORY_DIR / "cache_probe_history.jsonl"


PROVIDER_MATRIX = [
    {
        "provider_id": "anthropic",
        "route_name": "anthropic-direct",
        "api_key_envs": ["ANTHROPIC_API_KEY"],
        "base_url_env": "ANTHROPIC_BASE_URL",
        "default_base_url": "https://api.anthropic.com",
        "api_format": "anthropic",
        "model": "claude-sonnet-4-6",
        "tokens": 1500,
    },
    {
        "provider_id": "openai",
        "route_name": "openai-direct",
        "api_key_envs": ["OPENAI_API_KEY"],
        "base_url_env": "OPENAI_BASE_URL",
        "default_base_url": "https://api.openai.com",
        "api_format": "openai",
        "model": "gpt-4o-mini",
        "tokens": 1500,
    },
    {
        "provider_id": "bedrock",
        "route_name": "aws-bedrock-gateway",
        "api_key_envs": ["AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_API_KEY"],
        "base_url_env": "BEDROCK_BASE_URL",
        "default_base_url": "https://bedrock-runtime.us-east-1.amazonaws.com",
        "api_format": "anthropic",
        "model": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "tokens": 1500,
    },
    {
        "provider_id": "nvidia_nim",
        "route_name": "nvidia-nim-direct",
        "api_key_envs": ["NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY"],
        "base_url_env": "NVIDIA_NIM_BASE_URL",
        "default_base_url": "https://integrate.api.nvidia.com",
        "api_format": "openai",
        "model": "nvidia/nemotron-3-ultra-550b-a55b",
        "tokens": 1500,
    },
    {
        "provider_id": "gemini",
        "route_name": "gemini-free-tier",
        "api_key_envs": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "base_url_env": "GEMINI_BASE_URL",
        "default_base_url": "https://generativelanguage.googleapis.com",
        "api_format": "gemini",
        "model": "gemini-4-hydrogen",
        "tokens": 5000,
    },
    {
        "provider_id": "groq",
        "route_name": "groq-direct",
        "api_key_envs": ["GROQ_API_KEY"],
        "base_url_env": "GROQ_BASE_URL",
        "default_base_url": "https://api.groq.com/openai",
        "api_format": "openai",
        "model": "openai/gpt-oss-20b",
        "tokens": 1200,
    },
    {
        "provider_id": "openrouter_free",
        "route_name": "openrouter-free",
        "api_key_envs": ["OPENROUTER_API_KEY"],
        "base_url_env": "OPENROUTER_BASE_URL",
        "default_base_url": "https://openrouter.ai/api",
        "api_format": "openai",
        "model": "openrouter/free",
        "tokens": 1500,
    },
]


def resolve_api_key(env_names: list[str]) -> str | None:
    return resolve_env_value(*env_names)


def run_provider_smoke_probes(
    mode: str = "daily-smoke",
    output_jsonl: Path | str = DEFAULT_HISTORY_FILE,
    provider_filter: str | None = None,
    mock_runner: Any = None,
    ttl_seconds: int | None = None,
) -> list[ProbeObservation]:
    out_path = Path(output_jsonl).resolve()
    ledger = HistoryLedger(out_path)

    all_observations: list[ProbeObservation] = []
    executed_providers: list[str] = []
    skipped_providers: list[str] = []
    error_count = 0

    for prov in PROVIDER_MATRIX:
        p_id = prov["provider_id"]
        if provider_filter and provider_filter.lower() not in (p_id, prov["route_name"]):
            continue

        api_key = resolve_api_key(prov["api_key_envs"])
        if not api_key:
            logger.info(
                "[SKIP] Provider '%s' skipped: none of %s configured in environment.",
                p_id,
                prov["api_key_envs"],
            )
            skipped_providers.append(p_id)
            continue

        base_url = resolve_env_value(prov["base_url_env"]) or prov["default_base_url"]
        logger.info(
            "[*] Executing %s smoke probe for '%s' (%s / %s)...",
            mode,
            p_id,
            base_url,
            prov["model"],
        )

        runner_fn = mock_runner or run_probe_sequence
        try:
            call_kwargs: dict[str, Any] = {
                "route_name": prov["route_name"],
                "base_url": base_url,
                "api_key": api_key,
                "api_format": prov["api_format"],
                "model": prov["model"],
                "target_tokens": prov["tokens"],
                "mode": mode,
            }
            if ttl_seconds is not None and mock_runner is None:
                call_kwargs["ttl_check_seconds"] = ttl_seconds
            obs_list = runner_fn(**call_kwargs)
            all_observations.extend(obs_list)
            executed_providers.append(p_id)

            anchor_sha = ledger.append_observations(
                obs_list,
                run_id=ledger.new_run_id(prov["route_name"]),
            )
            logger.info(
                "[+] Chained %d observations for '%s' (ledger sha256=%s).",
                len(obs_list),
                p_id,
                anchor_sha[:12],
            )
        except Exception as exc:
            error_count += 1
            logger.error("[-] Error during probe execution for '%s': %s", p_id, exc)

    logger.info("=== Daily Observatory Smoke Probes Complete ===")
    logger.info("  Executed providers: %s", executed_providers or "none")
    logger.info("  Skipped providers (clean 0 exit): %s", skipped_providers)
    logger.info(
        "  Total new observations: %d (runtime errors: %d)", len(all_observations), error_count
    )
    if error_count > 0 and mock_runner is None:
        raise RuntimeError(f"Observatory smoke failed on {error_count} executed provider(s).")
    return all_observations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run longitudinal daily smoke probes across LLM providers."
    )
    parser.add_argument(
        "--mode",
        choices=["daily-smoke", "full"],
        default="daily-smoke",
        help="Probe sequence mode",
    )
    parser.add_argument(
        "--ttl-seconds",
        type=int,
        default=None,
        help="Optional TTL idle boundary delay for full mode",
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(DEFAULT_HISTORY_FILE),
        help="Target history JSONL file",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help=(
            "Optional single provider to evaluate "
            "(anthropic, openai, bedrock, nvidia_nim, gemini, groq, openrouter_free)"
        ),
    )
    args = parser.parse_args(argv)

    try:
        run_provider_smoke_probes(
            mode=args.mode,
            output_jsonl=args.output_jsonl,
            provider_filter=args.provider,
            ttl_seconds=args.ttl_seconds,
        )
    except RuntimeError:
        return 1
    # Clean exit 0 when unconfigured providers were skipped cleanly
    return 0


if __name__ == "__main__":
    sys.exit(main())
