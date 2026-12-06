"""Mocked HTTP tests for benchmarks/probe_hydrogen_cache.py (Block 3 / R6-1..R6-9)."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from benchmarks.probe_hydrogen_cache import (
    DEFAULT_MODEL_ID,
    list_models_paginated,
    main,
    run_probe,
)


def _make_fake_http(
    turn_responses: list[dict],
    *,
    models_pages: list[dict] | None = None,
    direct_model_status: int = 200,
    generate_error: tuple[int, str] | None = None,
):
    """Build deterministic mocked HTTP handler capturing URLs, headers, and payloads."""
    calls: list[dict] = []
    gen_idx = 0

    def fake_http(url: str, api_key: str, method: str = "GET", payload=None, timeout=120.0):
        nonlocal gen_idx
        calls.append({"url": url, "api_key": api_key, "method": method, "payload": payload})
        assert "?key=" not in url and "&key=" not in url, "API key must stay in header, not URL"

        if method == "GET" and f"/models/{DEFAULT_MODEL_ID}" in url:
            if direct_model_status >= 400:
                raise urllib.error.HTTPError(
                    url,
                    direct_model_status,
                    "Not Found",
                    hdrs=None,
                    fp=io.BytesIO(b'{"error":{"message":"model not found"}}'),
                )
            return 200, {"name": f"models/{DEFAULT_MODEL_ID}", "inputTokenLimit": 1048576}, 12.0

        if method == "GET" and "/models?" in url:
            pages = models_pages or [
                {"models": [{"name": f"models/{DEFAULT_MODEL_ID}", "inputTokenLimit": 1048576}]}
            ]
            if "pageToken=page2" in url and len(pages) > 1:
                return 200, pages[1], 10.0
            return 200, pages[0], 10.0

        if method == "POST" and ":generateContent" in url:
            if generate_error is not None:
                code, body_str = generate_error
                raise urllib.error.HTTPError(
                    url,
                    code,
                    "Bad Request",
                    hdrs=None,
                    fp=io.BytesIO(body_str.encode("utf-8")),
                )
            resp = turn_responses[gen_idx]
            gen_idx += 1
            return 200, resp, 45.0

        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    return fake_http, calls


def test_list_models_paginated_follows_next_page_token():
    fake_http, calls = _make_fake_http(
        [],
        models_pages=[
            {"models": [{"name": "models/gemini-a"}], "nextPageToken": "page2"},
            {"models": [{"name": f"models/{DEFAULT_MODEL_ID}", "inputTokenLimit": 1000000}]},
        ],
    )
    models = list_models_paginated("test-key", http_fn=fake_http)
    assert [m["name"] for m in models] == ["models/gemini-a", f"models/{DEFAULT_MODEL_ID}"]
    assert any("pageToken=page2" in c["url"] for c in calls)


def test_run_probe_absent_field_stops_immediately_without_zero_coercion(tmp_path: Path):
    """R6-5 & R6-8: ABSENT cachedContentTokenCount on Turn 2 stops after pair 0 and logs None."""
    log_path = tmp_path / "probe_absent.jsonl"
    responses = [
        {
            "modelVersion": "gemini-4-hydrogen-001",
            "responseId": "resp-1",
            "candidates": [{"finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9500, "candidatesTokenCount": 4},
        },
        {
            "modelVersion": "gemini-4-hydrogen-001",
            "responseId": "resp-2",
            "candidates": [{"finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9505, "candidatesTokenCount": 4},
        },
    ]
    fake_http, calls = _make_fake_http(responses)
    sleeps: list[float] = []

    summary = run_probe(
        api_key="test-key",
        trials=3,
        min_interval_seconds=60.0,
        turn_delay_seconds=0.0,
        log_path=log_path,
        http_fn=fake_http,
        sleep_fn=sleeps.append,
    )

    assert summary["stop_reason"] == "cached_field_absent_free_tier"
    assert summary["records_written"] == 2
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[1]["cached_field_present"] is False
    assert lines[1]["cached_tokens"] is None
    assert lines[1]["turn_ctr"] is None
    assert lines[0]["run_id"] == lines[1]["run_id"]
    post_calls = [c for c in calls if c["method"] == "POST"]
    assert (
        post_calls[0]["payload"]["systemInstruction"]
        == post_calls[1]["payload"]["systemInstruction"]
    )


def test_run_probe_present_zero_across_3_pairs_fresh_nonces_and_append(tmp_path: Path):
    """R6-1, R6-5, R6-7: Fresh RUN_ID per pair, append mode preserves existing lines, stops at 3."""
    log_path = tmp_path / "probe_append.jsonl"
    log_path.write_text('{"prior": true}\n', encoding="utf-8")

    pair_resp = {
        "modelVersion": "gemini-4-hydrogen-001",
        "responseId": "resp-zero",
        "candidates": [{"finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 9400,
            "cachedContentTokenCount": 0,
            "candidatesTokenCount": 4,
        },
    }
    fake_http, _calls = _make_fake_http([pair_resp] * 6)
    sleeps: list[float] = []

    summary = run_probe(
        api_key="test-key",
        trials=3,
        min_interval_seconds=60.0,
        turn_delay_seconds=0.0,
        log_path=log_path,
        http_fn=fake_http,
        sleep_fn=sleeps.append,
    )

    assert summary["stop_reason"] == "cached_field_present_but_zero_across_3_pairs"
    assert summary["zero_when_present_pairs"] == 3
    assert sleeps == [60.0, 60.0]

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert lines[0] == {"prior": True}
    assert len(lines) == 7
    run_ids = [rec["run_id"] for rec in lines[1:]]
    assert len({run_ids[0], run_ids[2], run_ids[4]}) == 3
    assert run_ids[0] == run_ids[1]
    assert run_ids[2] == run_ids[3]
    assert run_ids[4] == run_ids[5]
    assert all(
        rec["cached_field_present"] is True and rec["cached_tokens"] == 0 for rec in lines[1:]
    )


def test_run_probe_aborts_below_4096_floor(tmp_path: Path):
    """R6-2: Abort cleanly if Turn-1 promptTokenCount < 4096."""
    log_path = tmp_path / "probe_floor.jsonl"
    fake_http, calls = _make_fake_http(
        [
            {
                "modelVersion": "gemini-4-hydrogen-001",
                "responseId": "resp-small",
                "candidates": [{"finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 3200, "cachedContentTokenCount": 0},
            }
        ]
    )
    summary = run_probe(
        api_key="test-key",
        trials=3,
        min_interval_seconds=60.0,
        turn_delay_seconds=0.0,
        target_words=100,
        log_path=log_path,
        http_fn=fake_http,
        sleep_fn=lambda _: None,
    )
    assert summary["stop_reason"] == "below_min_prompt_token_floor"
    assert summary["records_written"] == 1
    assert len([c for c in calls if c["method"] == "POST"]) == 1


def test_run_probe_http_400_thinking_config_never_silently_dropped(tmp_path: Path, capsys):
    """R6-6: Print full HTTP 400 body and never retry without thinkingConfig."""
    log_path = tmp_path / "probe_400.jsonl"
    err_json = '{"error":{"code":400,"message":"Unknown thinkingLevel XHIGH"}}'
    fake_http, calls = _make_fake_http([], generate_error=(400, err_json))

    summary = run_probe(
        api_key="test-key",
        thinking_level="XHIGH",
        turn_delay_seconds=0.0,
        log_path=log_path,
        http_fn=fake_http,
        sleep_fn=lambda _: None,
    )
    captured = capsys.readouterr()
    assert "Unknown thinkingLevel XHIGH" in captured.err
    assert summary["stop_reason"] == "http_error_400"
    post_calls = [c for c in calls if c["method"] == "POST"]
    assert len(post_calls) == 1
    assert post_calls[0]["payload"]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "XHIGH"
    }


def test_main_exits_cleanly_without_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
):
    monkeypatch.setenv("CACHEALIGN_DISABLE_DOTENV", "1")
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    rc = main([])
    assert rc == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_run_probe_warm_hit_records_positive_ctr_and_paginated_fallback(tmp_path: Path):
    """Positive warm hit computes turn_ctr and direct 404 falls back to paginated model listing."""
    log_path = tmp_path / "probe_hit.jsonl"
    responses = [
        {
            "modelVersion": "gemini-4-hydrogen-001",
            "responseId": "resp-cold",
            "candidates": [{"finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9000, "cachedContentTokenCount": 0},
        },
        {
            "modelVersion": "gemini-4-hydrogen-001",
            "responseId": "resp-warm",
            "candidates": [{"finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9000, "cachedContentTokenCount": 7200},
        },
    ]
    fake_http, calls = _make_fake_http(
        responses,
        direct_model_status=404,
        models_pages=[
            {"models": [{"name": "models/gemini-other"}], "nextPageToken": "page2"},
            {"models": [{"name": f"models/{DEFAULT_MODEL_ID}", "inputTokenLimit": 1048576}]},
        ],
    )
    summary = run_probe(
        api_key="test-key",
        trials=1,
        turn_delay_seconds=0.0,
        log_path=log_path,
        http_fn=fake_http,
        sleep_fn=lambda _: None,
    )
    assert summary["stop_reason"] == "completed_all_trials"
    assert summary["zero_when_present_pairs"] == 0
    assert summary["ctr_definition"] == "cached_prompt_tokens / total_prompt_tokens"
    assert summary["turn2_ctr_mean"] == pytest.approx(0.8)
    assert summary["combined_ctr_all_turns"] == pytest.approx(7200 / 18000)
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert lines[1]["cached_tokens"] == 7200
    assert lines[1]["turn_ctr"] == pytest.approx(0.8)
    assert any("pageToken=page2" in c["url"] for c in calls)


def test_run_probe_zero_counter_resets_after_cache_hit(tmp_path: Path):
    """Scattered 0-hit turns do not falsely trigger the 3-consecutive-zero stop rule."""
    log_path = tmp_path / "probe_reset.jsonl"
    zero_turn = {
        "modelVersion": "gemini-4-hydrogen-001",
        "responseId": "r0",
        "candidates": [{"finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 9000, "cachedContentTokenCount": 0},
    }
    hit_turn = {
        "modelVersion": "gemini-4-hydrogen-001",
        "responseId": "r1",
        "candidates": [{"finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 9000, "cachedContentTokenCount": 7200},
    }
    responses = [
        zero_turn,
        zero_turn,  # pair 0: 0
        zero_turn,
        zero_turn,  # pair 1: 0 (consecutive=2)
        zero_turn,
        hit_turn,  # pair 2: hit resets consecutive=0
        zero_turn,
        zero_turn,  # pair 3: 0 (consecutive=1)
    ]
    fake_http, _ = _make_fake_http(responses)
    summary = run_probe(
        api_key="test-key",
        trials=4,
        min_interval_seconds=0.0,
        turn_delay_seconds=0.0,
        log_path=log_path,
        http_fn=fake_http,
        sleep_fn=lambda _: None,
    )
    assert summary["stop_reason"] == "completed_all_trials"
    assert summary["zero_when_present_pairs"] == 1
    assert summary["records_written"] == 8
