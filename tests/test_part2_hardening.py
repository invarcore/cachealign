"""Regression tests for Track 1 Sprint A Part 2 hardening in cachealign."""

from __future__ import annotations

import pytest

from cachealign.cache_probe_runner import run_probe_sequence
from cachealign.cli.probe import CacheProbeEngine


def test_ttl_check_seconds_zero_is_executed_and_negative_rejected():
    calls = []

    def fake_send(**kwargs):
        calls.append(kwargs)
        is_first = len(calls) == 1
        return {
            "status": 200,
            "latency_ms": 10.0,
            "body": {
                "usage": {
                    "prompt_tokens": 1200,
                    "prompt_tokens_details": {"cached_tokens": 0 if is_first else 1000},
                }
            },
        }

    obs = run_probe_sequence(
        route_name="r1",
        base_url="https://api.openai.com",
        api_key="test-key",
        api_format="openai",
        model="gpt-4o",
        ttl_check_seconds=0,
        ttl_hint="24h",
        send_fn=fake_send,
        sleep_fn=lambda _: None,
    )
    assert [o.probe_phase for o in obs][-1] == "ttl_boundary"
    assert all(c.get("ttl_hint") == "24h" for c in calls)

    with pytest.raises(ValueError, match="ttl_check_seconds"):
        run_probe_sequence(
            route_name="r1",
            base_url="https://api.openai.com",
            api_key="test-key",
            api_format="openai",
            model="gpt-4o",
            ttl_check_seconds=-5,
            send_fn=fake_send,
            sleep_fn=lambda _: None,
        )


def test_anthropic_partial_usage_flags_p4_instead_of_silent_pass():
    calls = 0

    def fake_send(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "status": 200,
                "latency_ms": 10.0,
                "body": {
                    "usage": {
                        "input_tokens": 200,
                        "cache_creation_input_tokens": 1000,
                        "cache_read_input_tokens": 0,
                    }
                },
            }
        # Omit cache_read_input_tokens while keeping cache_creation_input_tokens present
        return {
            "status": 200,
            "latency_ms": 10.0,
            "body": {
                "usage": {
                    "input_tokens": 200,
                    "cache_creation_input_tokens": 1000,
                }
            },
        }

    obs = run_probe_sequence(
        route_name="anthropic-direct",
        base_url="https://api.anthropic.com",
        api_key="test-key",
        api_format="anthropic",
        model="claude-sonnet-4-6",
        mode="daily-smoke",
        send_fn=fake_send,
        sleep_fn=lambda _: None,
    )
    warm = obs[1]
    assert "P4_PARTIAL_CACHE_USAGE_FIELD" in warm.invariants_failed


def test_openai_probe_threshold_checks_no_synthetic_padding():
    engine = CacheProbeEngine(provider="openai", route="direct")
    res = engine.probe_threshold()
    assert res.status == "PASS"
    assert res.metrics["synthetic_padding_added"] is False
