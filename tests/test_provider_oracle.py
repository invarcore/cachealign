# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""Unit tests for the dated Provider Cache Oracle and P4 contract validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observatory"))
from provider_oracle import (
    format_oracle_markdown,
    index_provider_specs,
    load_provider_oracle,
    validate_envelope_against_oracle,
)
from provider_oracle import (
    main as oracle_main,
)


def test_provider_oracle_schema_and_all_nine_providers_verified():
    oracle = load_provider_oracle()
    assert oracle["verified_at"] == "2026-12-06"
    specs = index_provider_specs()
    expected = {
        "openai",
        "anthropic",
        "gemini",
        "nvidia_nim",
        "groq",
        "cerebras",
        "cloudflare_workers_ai",
        "vllm_apc",
        "sglang_radix",
    }
    assert set(specs) == expected
    for spec in specs.values():
        assert spec.doc_url.startswith("https://")
        assert spec.verified_at == "2026-12-06"
        assert spec.write_accounting in {"explicit", "opaque"}


def test_validate_envelope_against_oracle_compliant_and_drift():
    anthropic_ok = validate_envelope_against_oracle(
        "anthropic",
        {
            "usage": {
                "input_tokens": 200,
                "cache_creation_input_tokens": 1200,
                "cache_read_input_tokens": 0,
            }
        },
        prompt_tokens_observed=1400,
    )
    assert anthropic_ok["compliant"] is True
    assert anthropic_ok["oracle_write_tokens"] == 1200

    openai_ok = validate_envelope_against_oracle(
        "openai",
        {"usage": {"prompt_tokens": 1536, "prompt_tokens_details": {"cached_tokens": 1024}}},
        prompt_tokens_observed=1536,
    )
    assert openai_ok["compliant"] is True
    assert "P4_WRITE_ACCOUNTING_OPAQUE" in openai_ok["drift_flags"]

    openai_stripped = validate_envelope_against_oracle(
        "openai",
        {"usage": {"prompt_tokens": 512}},
        prompt_tokens_observed=512,
    )
    assert openai_stripped["compliant"] is False
    assert "P4_MISSING_CACHE_USAGE_FIELD" in openai_stripped["drift_flags"]
    assert "BELOW_PUBLISHED_MIN_TOKEN_THRESHOLD" in openai_stripped["drift_flags"]

    gemini_ok = validate_envelope_against_oracle(
        "gemini",
        {"usageMetadata": {"promptTokenCount": 5000, "cachedContentTokenCount": 4096}},
        prompt_tokens_observed=5000,
    )
    assert gemini_ok["compliant"] is True
    assert gemini_ok["oracle_read_tokens"] == 4096


def test_validate_envelope_unknown_provider_raises():
    with pytest.raises(KeyError):
        validate_envelope_against_oracle("unknown_provider", {})


def test_oracle_markdown_and_cli_json(capsys):
    md = format_oracle_markdown()
    assert "OpenAI API" in md
    assert "Anthropic Claude API" in md
    assert "Cloudflare Workers AI" in md

    rc = oracle_main(["--format", "json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["providers"]) == 9
