# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""Sprint A regression and Hypothesis property-based tests for cachealign."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cachealign.adapters.anthropic import AnthropicAdapter
from cachealign.adapters.openai import OpenAIAdapter
from cachealign.normalizers.schema import canonicalize_object, canonicalize_tool_schemas
from cachealign.telemetry.observatory import (
    HistoryLedger,
    LedgerEntry,
    _parse_bool_strict,
    _phase_ctr,
    active_latest_regressions,
    detect_run_regressions,
)


def _obs(run_id: str, phase: str = "warm_10s", http_status: int = 200, c_read: int | None = 0, inv: list[str] | None = None) -> dict:
    return {
        "timestamp": "2026-12-22T10:00:00Z",
        "route_name": "test-route",
        "api_format": "openai",
        "model": "m1",
        "probe_phase": phase,
        "delay_seconds": 0.0,
        "http_status": http_status,
        "latency_ms": 12.0,
        "prompt_tokens": 1000,
        "cache_write_tokens": 0,
        "cache_read_tokens": c_read,
        "usage_field_present": c_read is not None,
        "prefix_sha256": "abc123",
        "invariants_failed": inv or [],
        "run_id": run_id,
    }


def test_history_ledger_rejects_head_truncation_and_legacy_tamper(tmp_path: Path) -> None:
    p = tmp_path / "hist.jsonl"
    ledger = HistoryLedger(p)
    ledger.append_observations([_obs("r1", "cold_seed", c_read=0), _obs("r2", "warm_10s", c_read=500)])
    lines = p.read_text(encoding="utf-8").splitlines()
    # Delete line 0 (head truncation)
    p.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"genesis|truncation|chain"):
        ledger.verify_chain()

    # Legacy prefix tampering before chained lines
    p2 = tmp_path / "legacy.jsonl"
    legacy_line = json.dumps(_obs("legacy", "cold_seed", c_read=0), sort_keys=True)
    p2.write_text(legacy_line + "\n", encoding="utf-8")
    ledger2 = HistoryLedger(p2)
    ledger2.append_observations([_obs("r2", "warm_10s", c_read=500)])
    assert ledger2.verify_chain()["valid"] is True
    lines2 = p2.read_text(encoding="utf-8").splitlines()
    tampered_legacy = json.loads(lines2[0])
    tampered_legacy["prompt_tokens"] = 9999
    p2.write_text(json.dumps(tampered_legacy, sort_keys=True) + "\n" + "\n".join(lines2[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"legacy|prefix|tamper|chain"):
        ledger2.verify_chain()


def test_parse_bool_strict_and_bool_int_coercion() -> None:
    with pytest.raises(ValueError):
        _parse_bool_strict("invalid")
    with pytest.raises(ValueError):
        LedgerEntry.from_mapping(_obs("r1", http_status=True))  # type: ignore[arg-type]


def test_phase_ctr_filters_non_2xx_and_clamps_ratio() -> None:
    e_err = LedgerEntry.from_mapping(_obs("r1", http_status=500, c_read=500))
    assert _phase_ctr([e_err]) == (None, False, 0, 0)
    e_over = LedgerEntry.from_mapping({**_obs("r1", http_status=200, c_read=150), "prompt_tokens": 100})
    ratio, obs, _, _ = _phase_ctr([e_over])
    assert obs is True
    assert ratio <= 1.0


def test_regression_reflexivity_and_persistent_failure(tmp_path: Path) -> None:
    p = tmp_path / "pers.jsonl"
    ledger = HistoryLedger(p)
    ledger.append_observations([
        _obs("r1", "warm_10s", c_read=0, inv=["P1_ZERO_WARM_CACHE_ENGAGEMENT"]),
        _obs("r2", "warm_10s", c_read=0, inv=["P1_ZERO_WARM_CACHE_ENGAGEMENT"]),
    ])
    runs = ledger.load_runs(verify_chain=True)
    rep_same = detect_run_regressions(runs[0], runs[0], ctr_drop_threshold=0.0)
    assert rep_same.regressions == ()
    assert rep_same.status == "UNCHANGED"

    rep_pair = detect_run_regressions(runs[0], runs[1])
    active = active_latest_regressions(runs, [rep_pair])
    assert len(active) >= 1


@settings(max_examples=40, deadline=None)
@given(
    a=st.integers(min_value=-10, max_value=10),
    b=st.integers(min_value=-10, max_value=10),
)
def test_pbt_unnamed_tool_order_and_utf16_sort(a: int, b: int) -> None:
    t1_a = {"b": b, "a": a}
    t1_b = {"a": a, "b": b}
    t2 = {"a": a + 100, "b": b - 100}
    assert canonicalize_tool_schemas([t1_a, t2]) == canonicalize_tool_schemas([t2, t1_b])

    d = {"\uff21": 1, "\U0001f600": 2}
    assert list(canonicalize_object(d).keys()) == ["\U0001f600", "\uff21"]


def test_adapters_parse_usage_handles_none_fields() -> None:
    anth = AnthropicAdapter()
    usage_a = SimpleNamespace(input_tokens=100, output_tokens=10, cache_creation_input_tokens=None, cache_read_input_tokens=None)
    res_a = anth.parse_usage(SimpleNamespace(usage=usage_a), "claude-sonnet-4-6")
    assert res_a.cached_tokens == 0

    oai = OpenAIAdapter()
    usage_o = SimpleNamespace(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=SimpleNamespace(cached_tokens=None))
    res_o = oai.parse_usage(SimpleNamespace(usage=usage_o), "gpt-4o")
    assert res_o.cached_tokens == 0
