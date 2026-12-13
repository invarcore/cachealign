# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""Tests for cache-observatory append-only JSONL ledger and P0-P5 drift detector."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from cachealign.cache_probe_runner import ProbeObservation
from cachealign.cache_probe_runner import main as runner_main
from cachealign.cli.main import cli
from cachealign.telemetry.observatory import (
    HistoryLedger,
    detect_ledger_regressions,
    detect_run_regressions,
)


def _make_obs(
    *,
    route: str = "nvidia-nim-direct",
    model: str = "nvidia/nemotron-3-ultra-550b-a55b",
    phase: str = "cold_seed",
    status: int = 200,
    prompt_tokens: int = 5000,
    cache_read_tokens: int | None = 0,
    usage_field_present: bool = True,
    prefix_sha256: str = "aaa111",
    invariants_failed: list[str] | None = None,
    timestamp: str = "2026-12-13T00:00:00Z",
) -> ProbeObservation:
    return ProbeObservation(
        timestamp=timestamp,
        route_name=route,
        api_format="openai",
        model=model,
        probe_phase=phase,
        delay_seconds=0.0 if phase == "cold_seed" else 10.0,
        http_status=status,
        latency_ms=100.0,
        prompt_tokens=prompt_tokens,
        cache_write_tokens=None,
        cache_read_tokens=cache_read_tokens,
        usage_field_present=usage_field_present,
        prefix_sha256=prefix_sha256,
        invariants_failed=list(invariants_failed or []),
    )


def test_parse_real_free_tier_p4_probe_jsonl():
    archive = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "results"
        / "free_tier_p4_probe_2026-12-06.jsonl"
    )
    runs = HistoryLedger(archive).load_runs()
    assert len(runs) == 4
    by_route = {r.route_name: r for r in runs}

    assert by_route["groq-direct"].status == "FAIL"
    assert by_route["groq-direct"].usage_field_present is False
    assert "P4_MISSING_CACHE_USAGE_FIELD" in by_route["groq-direct"].invariants_failed

    assert by_route["openrouter-free"].status == "FAIL"
    assert by_route["openrouter-free"].usage_field_present is True
    assert by_route["openrouter-free"].warm_ctr == 0.0

    nim = by_route["nvidia-nim-direct"]
    assert nim.status == "PASS"
    assert nim.usage_field_present is True
    assert nim.warm_cached_tokens == 4384
    assert nim.warm_ctr == pytest.approx(4384 / 5365, abs=1e-5)


def test_ledger_append_splits_repeated_fixed_salt_and_rejects_corrupt_jsonl(tmp_path: Path):
    ledger_path = tmp_path / "nested" / "history.jsonl"
    ledger = HistoryLedger(ledger_path)

    run1 = [
        _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="fixedsalt"),
        _make_obs(phase="warm_10s", cache_read_tokens=4200, prefix_sha256="fixedsalt"),
    ]
    run2 = [
        _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="fixedsalt"),
        _make_obs(phase="warm_10s", cache_read_tokens=4200, prefix_sha256="fixedsalt"),
    ]
    sha1 = ledger.append_observations(run1)
    sha2 = ledger.append_observations(run2)
    assert sha1 != sha2
    assert sha2 == ledger.ledger_sha256()

    runs = ledger.load_runs()
    assert len(runs) == 2
    assert runs[0].run_key != runs[1].run_key

    # Corrupt line triggers explicit line-numbered ValueError
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write("{broken json\n")
    with pytest.raises(ValueError, match="line 5"):
        ledger.load_entries()


def test_detect_all_p0_to_p5_and_ctr_regressions(tmp_path: Path):
    ledger = HistoryLedger(tmp_path / "drift.jsonl")
    healthy = [
        _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="run0"),
        _make_obs(
            phase="warm_10s", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="run0"
        ),
        _make_obs(
            phase="affinity_2", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="run0"
        ),
        _make_obs(
            phase="ttl_boundary", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="run0"
        ),
    ]
    # Small jitter (85% -> 81%) stays UNCHANGED
    minor_jitter = [
        _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="run1"),
        _make_obs(
            phase="warm_10s", cache_read_tokens=4050, prompt_tokens=5000, prefix_sha256="run1"
        ),
    ]
    # Partial CTR drop (81% -> 50%, no total 0 hit)
    partial_drop = [
        _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="run2"),
        _make_obs(
            phase="warm_10s", cache_read_tokens=2500, prompt_tokens=5000, prefix_sha256="run2"
        ),
    ]
    # Severe regression hitting P0, P1, P2, P4, P5 simultaneously
    broken = [
        _make_obs(
            phase="cold_seed",
            cache_read_tokens=100,
            usage_field_present=False,
            prefix_sha256="run3",
            invariants_failed=["P0_PREWARMED_COLD_SEED", "P4_MISSING_CACHE_USAGE_FIELD"],
        ),
        _make_obs(
            phase="warm_10s",
            cache_read_tokens=0,
            usage_field_present=False,
            prefix_sha256="run3",
            invariants_failed=["P4_MISSING_CACHE_USAGE_FIELD", "P1_ZERO_WARM_CACHE_ENGAGEMENT"],
        ),
        _make_obs(
            phase="affinity_2",
            cache_read_tokens=0,
            usage_field_present=False,
            prefix_sha256="run3",
            invariants_failed=["P4_MISSING_CACHE_USAGE_FIELD", "P5_ROUTE_AFFINITY_COLD_DROP"],
        ),
        _make_obs(
            phase="ttl_boundary",
            cache_read_tokens=0,
            usage_field_present=False,
            prefix_sha256="run3",
            invariants_failed=["P4_MISSING_CACHE_USAGE_FIELD", "P2_EARLY_TTL_EVICTION"],
        ),
    ]
    # Recovery run heals back to PASS
    recovered = [
        _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="run4"),
        _make_obs(
            phase="warm_10s", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="run4"
        ),
    ]

    for batch_idx, batch in enumerate([healthy, minor_jitter, partial_drop, broken, recovered]):
        ledger.append_observations(batch, run_id=f"r{batch_idx}")

    reports = detect_ledger_regressions(ledger.path)
    assert len(reports) == 4
    assert reports[0].status == "UNCHANGED"
    assert [f.code for f in reports[1].regressions] == ["WARM_CTR_DROP"]

    codes_r2 = {f.code for f in reports[2].regressions}
    assert codes_r2 == {
        "P0_COLD_SEED_CONTAMINATION",
        "P1_WARM_ENGAGEMENT_REGRESSION",
        "P2_TTL_BOUNDARY_REGRESSION",
        "P4_USAGE_FIELD_REGRESSION",
        "P5_ROUTE_AFFINITY_REGRESSION",
        "WARM_CTR_DROP",
    }
    assert reports[2].exit_code == 1

    assert reports[3].status == "IMPROVED"
    assert "P4_MISSING_CACHE_USAGE_FIELD" in reports[3].recoveries


def test_detect_http_availability_and_legacy_p4_fallback(tmp_path: Path):
    base_ledger = HistoryLedger(tmp_path / "base.jsonl")
    curr_ledger = HistoryLedger(tmp_path / "curr.jsonl")

    base_ledger.append_observations(
        [
            _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="b1"),
            _make_obs(
                phase="warm_10s", cache_read_tokens=4000, prompt_tokens=5000, prefix_sha256="b1"
            ),
        ],
        run_id="base-1",
    )
    # 503 outage without explicit P4 flag change
    curr_ledger.append_observations(
        [
            _make_obs(
                phase="cold_seed",
                status=503,
                cache_read_tokens=None,
                usage_field_present=False,
                invariants_failed=["HTTP_ERROR_503"],
                prefix_sha256="c1",
            )
        ],
        run_id="curr-1",
    )
    reports = detect_ledger_regressions(curr_ledger.path, baseline_path=base_ledger.path)
    assert len(reports) == 1
    assert [f.code for f in reports[0].regressions] == ["HTTP_AVAILABILITY_REGRESSION"]

    # Legacy 2xx log with usage_field_present=False and empty invariants_failed
    runs_base = base_ledger.load_runs()
    legacy_curr_path = HistoryLedger(tmp_path / "legacy_curr.jsonl")
    legacy_curr_path.append_observations(
        [
            _make_obs(
                phase="cold_seed",
                cache_read_tokens=0,
                usage_field_present=False,
                invariants_failed=[],
                prefix_sha256="l1",
            )
        ],
        run_id="leg-1",
    )
    rep_legacy = detect_run_regressions(runs_base[0], legacy_curr_path.load_runs()[0])
    assert [f.code for f in rep_legacy.regressions] == ["P4_USAGE_FIELD_REGRESSION"]


def test_runner_check_regression_and_cli_drift_command(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    ledger_path = tmp_path / "observatory.jsonl"

    warm_hit = {
        "status": 200,
        "latency_ms": 20.0,
        "body": {
            "usage": {
                "prompt_tokens": 5000,
                "prompt_tokens_details": {"cached_tokens": 4200},
            }
        },
    }
    cold_seed = {
        "status": 200,
        "latency_ms": 20.0,
        "body": {
            "usage": {
                "prompt_tokens": 5000,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
        },
    }
    missing_usage = {"status": 200, "latency_ms": 20.0, "body": {"usage": {"prompt_tokens": 5000}}}

    # Run 1 (healthy baseline)
    with patch(
        "cachealign.cache_probe_runner.send_probe_request",
        MagicMock(side_effect=[cold_seed, warm_hit]),
    ):
        with patch("cachealign.cache_probe_runner.time.sleep", lambda _: None):
            runner_main(
                [
                    "--route-name",
                    "nim-route",
                    "--api-format",
                    "openai",
                    "--model",
                    "nvidia/nemotron-3-ultra",
                    "--output-jsonl",
                    str(ledger_path),
                    "--mode",
                    "daily-smoke",
                    "--check-regression",
                ]
            )

    # Run 2 regresses P4 + P1 + CTR -> must exit with code 1
    with patch(
        "cachealign.cache_probe_runner.send_probe_request",
        MagicMock(side_effect=[missing_usage, missing_usage]),
    ):
        with patch("cachealign.cache_probe_runner.time.sleep", lambda _: None):
            with pytest.raises(SystemExit) as exc_info:
                runner_main(
                    [
                        "--route-name",
                        "nim-route",
                        "--api-format",
                        "openai",
                        "--model",
                        "nvidia/nemotron-3-ultra",
                        "--output-jsonl",
                        str(ledger_path),
                        "--mode",
                        "daily-smoke",
                        "--check-regression",
                    ]
                )
            assert exc_info.value.code == 1

    # Verify CLI `cachealign drift` JSON + Rich + fail-on-regression exit code
    cli_runner = CliRunner()
    json_res = cli_runner.invoke(cli, ["drift", str(ledger_path), "--json-output"])
    assert json_res.exit_code == 0
    payload = json.loads(json_res.output)
    assert payload["run_count"] == 2
    assert payload["regression_count"] == 3
    reg_codes = {f["code"] for f in payload["comparisons"][0]["regressions"]}
    assert reg_codes == {
        "P4_USAGE_FIELD_REGRESSION",
        "P1_WARM_ENGAGEMENT_REGRESSION",
        "WARM_CTR_DROP",
    }

    fail_res = cli_runner.invoke(cli, ["drift", str(ledger_path), "--fail-on-regression"])
    assert fail_res.exit_code == 1
    assert "P4_USAGE_FIELD_REGRESSION" in fail_res.output
