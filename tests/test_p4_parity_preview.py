# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""Tests for P4_USAGE_FIELD_PARITY parsing and cache-observatory offline preview."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from cachealign.cache_probe_runner import inspect_p4_usage_parity, parse_usage_fields

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observatory"))
from p4_parity_preview import (
    format_markdown_report,
    generate_p4_preview_report,
)
from p4_parity_preview import (
    main as preview_main,
)


def test_parse_usage_fields_gemini_present_and_missing():
    present = parse_usage_fields(
        "gemini",
        {"usageMetadata": {"promptTokenCount": 4096, "cachedContentTokenCount": 3072}},
    )
    assert present["prompt_tokens"] == 4096
    assert present["cache_read_tokens"] == 3072
    assert present["cache_write_tokens"] is None
    assert present["usage_field_present"] is True

    absent = parse_usage_fields("gemini", {"usageMetadata": {"promptTokenCount": 4096}})
    assert absent["usage_field_present"] is False
    assert absent["cache_read_tokens"] is None


def test_inspect_p4_usage_parity_distinguishes_stripped_vs_explicit():
    stripped = inspect_p4_usage_parity("openai", {"usage": {"prompt_tokens": 1000}})
    assert stripped["p4_status"] == "FAIL"
    assert "P4_MISSING_CACHE_USAGE_FIELD" in stripped["parity_flags"]

    flat_gateway = inspect_p4_usage_parity(
        "openai",
        {"usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 800}},
    )
    assert flat_gateway["p4_status"] == "PASS"
    assert "P4_FLAT_GATEWAY_DIALECT" in flat_gateway["parity_flags"]

    anthropic = inspect_p4_usage_parity(
        "anthropic",
        {
            "usage": {
                "input_tokens": 10,
                "cache_creation_input_tokens": 1024,
                "cache_read_input_tokens": 0,
            }
        },
    )
    assert anthropic["p4_status"] == "PASS"
    assert anthropic["write_accounting_explicit"] is True
    assert anthropic["parity_flags"] == []


def test_p4_preview_report_on_recorded_observatory_and_live_logs(capsys):
    repo_root = Path(__file__).resolve().parents[1]
    report = generate_p4_preview_report(
        history_path=repo_root / "observatory" / "cache_probe_history.jsonl",
        live_logs_path=repo_root / "benchmarks" / "results" / "multirun_live_logs.jsonl",
    )
    assert report["live_api_calls"] == 0
    assert len(report["observatory_history_audit"]) == 1
    nim = report["observatory_history_audit"][0]
    assert nim["route_name"] == "nvidia-nim-direct"
    assert nim["usage_field_parity_pct"] == 100.0
    assert "P4_WRITE_ACCOUNTING_OPAQUE" in nim["parity_flags"]

    turn2_direct = [
        r
        for r in report["multirun_live_audit"]
        if r["arm"] == "cachealign_direct" and r["turn"] == 2
    ]
    assert len(turn2_direct) == 1
    assert turn2_direct[0]["iterations"] == 30
    assert turn2_direct[0]["min_cached_tokens"] == 4384
    assert turn2_direct[0]["max_cached_tokens"] == 4384

    md = format_markdown_report(report)
    assert "cache-observatory: P4 Usage-Field Parity Preview" in md
    assert "nvidia-nim-direct" in md
    assert "Dated 9-Provider Cache Oracle Contract Matrix" in md
    assert len(report["provider_oracle_matrix"]) == 9
    assert all(row["compliant"] is True for row in report["provider_oracle_matrix"])

    rc = preview_main(
        [
            "--history",
            str(repo_root / "observatory" / "cache_probe_history.jsonl"),
            "--live-logs",
            str(repo_root / "benchmarks" / "results" / "multirun_live_logs.jsonl"),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    parsed_stdout = json.loads(capsys.readouterr().out)
    assert parsed_stdout["live_api_calls"] == 0
