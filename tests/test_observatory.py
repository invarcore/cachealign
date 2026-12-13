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
    assert payload["chain_status"]["valid"] is True
    assert payload["regression_count"] == 1
    assert payload["active_issue_count"] == 1
    reg_codes = {f["code"] for f in payload["comparisons"][0]["regressions"]}
    assert reg_codes == {"P4_USAGE_FIELD_REGRESSION"}

    fail_res = cli_runner.invoke(cli, ["drift", str(ledger_path), "--fail-on-regression"])
    assert fail_res.exit_code == 1
    assert "P4_USAGE_FIELD_REGRESSION" in fail_res.output


def test_hash_chain_tamper_outage_improvement_and_cold_seed_guards(tmp_path: Path, monkeypatch):
    from cachealign.cache_probe_runner import parse_usage_fields, run_probe_sequence

    # 1. JSON null cached_tokens must NOT satisfy P4
    assert (
        parse_usage_fields(
            "openai",
            {"usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": None}}},
        )["usage_field_present"]
        is False
    )

    # 2. Failed cold_seed gates subsequent 2xx phases cleanly as NOT_EVALUABLE_NO_COLD_SEED
    cold_fail_warm_ok = [
        {"status": 503, "latency_ms": 12.0, "body": {}},
        {
            "status": 200,
            "latency_ms": 15.0,
            "body": {
                "usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 0}}
            },
        },
    ]
    obs_gated = run_probe_sequence(
        route_name="gate-test",
        base_url="https://api.openai.com",
        api_key="test-key",
        api_format="openai",
        model="gpt-5.6",
        mode="daily-smoke",
        send_fn=MagicMock(side_effect=cold_fail_warm_ok),
        sleep_fn=lambda _: None,
    )
    assert obs_gated[0].invariants_failed == ["HTTP_ERROR_503"]
    assert obs_gated[1].invariants_failed == ["NOT_EVALUABLE_NO_COLD_SEED"]

    # 3. Partial 429 + P1 FAIL degrading to total 503 outage must return REGRESSION, never IMPROVED
    ledger = HistoryLedger(tmp_path / "chained.jsonl")
    run_partial = [
        _make_obs(
            phase="cold_seed",
            cache_read_tokens=0,
            prefix_sha256="p1",
            timestamp="2026-12-13T01:00:00Z",
        ),
        _make_obs(
            phase="warm_10s",
            cache_read_tokens=0,
            invariants_failed=["P1_ZERO_WARM_CACHE_ENGAGEMENT"],
            prefix_sha256="p1",
            timestamp="2026-12-13T01:00:10Z",
        ),
        _make_obs(
            phase="affinity_2",
            status=429,
            cache_read_tokens=None,
            usage_field_present=False,
            invariants_failed=["HTTP_ERROR_429"],
            prefix_sha256="p1",
            timestamp="2026-12-13T01:00:12Z",
        ),
    ]
    run_outage = [
        _make_obs(
            phase="cold_seed",
            status=503,
            cache_read_tokens=None,
            usage_field_present=False,
            invariants_failed=["HTTP_ERROR_503"],
            prefix_sha256="p2",
            timestamp="2026-12-13T02:00:00Z",
        )
    ]
    ledger.append_observations(run_partial, run_id="r-part")
    ledger.append_observations(run_outage, run_id="r-out")
    rep = detect_ledger_regressions(ledger.path, verify_chain=True)[0]
    assert rep.status == "REGRESSION"
    assert [f.code for f in rep.regressions] == ["HTTP_AVAILABILITY_REGRESSION"]
    assert rep.recoveries == ()

    # 4. Mid-file mutation triggers explicit ValueError in verify_chain() and drift CLI
    assert ledger.verify_chain()["valid"] is True
    raw_lines = ledger.path.read_text(encoding="utf-8").splitlines()
    tampered_row = json.loads(raw_lines[0])
    tampered_row["prompt_tokens"] = 99999
    raw_lines[0] = json.dumps(tampered_row, sort_keys=True, separators=(",", ":"))
    ledger.path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        ledger.verify_chain()

    cli_runner = CliRunner()
    tamper_cli = cli_runner.invoke(cli, ["drift", str(ledger.path)])
    assert tamper_cli.exit_code != 0

    # 5. `--live` simulation stub must fail closed instead of printing fake LIVE PASS
    live_res = cli_runner.invoke(cli, ["probe", "--provider", "anthropic", "--live"])
    assert live_res.exit_code == 2
    assert "ALL PROBES PASSED" not in live_res.output

    # 6. Recovered historical incident passes `--fail-on-regression` while single failing run exits 1
    rec_ledger = HistoryLedger(tmp_path / "rec.jsonl")
    rec_ledger.append_observations(
        [
            _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="a"),
            _make_obs(
                phase="warm_10s", cache_read_tokens=4200, prompt_tokens=5000, prefix_sha256="a"
            ),
        ],
        run_id="ok-1",
    )
    rec_ledger.append_observations(
        [
            _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="b"),
            _make_obs(
                phase="warm_10s",
                cache_read_tokens=0,
                prompt_tokens=5000,
                invariants_failed=["P1_ZERO_WARM_CACHE_ENGAGEMENT"],
                prefix_sha256="b",
            ),
        ],
        run_id="bad-2",
    )
    rec_ledger.append_observations(
        [
            _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="c"),
            _make_obs(
                phase="warm_10s", cache_read_tokens=4200, prompt_tokens=5000, prefix_sha256="c"
            ),
        ],
        run_id="ok-3",
    )
    assert (
        cli_runner.invoke(cli, ["drift", str(rec_ledger.path), "--fail-on-regression"]).exit_code
        == 0
    )
    assert (
        cli_runner.invoke(cli, ["drift", str(rec_ledger.path), "--fail-on-any-history"]).exit_code
        == 1
    )

    # Single-run ledger with FAIL exits 1 under --fail-on-regression AND under runner_main --check-regression
    single_fail = HistoryLedger(tmp_path / "single_fail.jsonl")
    single_fail.append_observations(
        [
            _make_obs(
                phase="cold_seed",
                status=503,
                usage_field_present=False,
                invariants_failed=["HTTP_ERROR_503"],
            )
        ],
        run_id="single-1",
    )
    assert (
        cli_runner.invoke(cli, ["drift", str(single_fail.path), "--fail-on-regression"]).exit_code
        == 1
    )
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    with patch(
        "cachealign.cache_probe_runner.send_probe_request",
        MagicMock(return_value={"status": 503, "latency_ms": 10.0, "body": {}}),
    ):
        with patch("cachealign.cache_probe_runner.time.sleep", lambda _: None):
            with pytest.raises(SystemExit) as exc:
                runner_main(
                    [
                        "--route-name",
                        "s",
                        "--model",
                        "m",
                        "--output-jsonl",
                        str(tmp_path / "initial_fail.jsonl"),
                        "--mode",
                        "daily-smoke",
                        "--check-regression",
                    ]
                )
            assert exc.value.code == 1


def test_shared_run_id_preserves_distinct_routes_and_per_phase_drop(tmp_path: Path):
    ledger = HistoryLedger(tmp_path / "multi_route.jsonl")
    batch = [
        _make_obs(route="route-a", model="model-a", phase="cold_seed", cache_read_tokens=0),
        _make_obs(
            route="route-a",
            model="model-a",
            phase="warm_10s",
            cache_read_tokens=4200,
            prompt_tokens=5000,
        ),
        _make_obs(route="route-b", model="model-b", phase="cold_seed", cache_read_tokens=0),
        _make_obs(
            route="route-b",
            model="model-b",
            phase="warm_10s",
            cache_read_tokens=0,
            prompt_tokens=5000,
            invariants_failed=["P1_ZERO_WARM_CACHE_ENGAGEMENT"],
        ),
    ]
    ledger.append_observations(batch, run_id="shared-batch-1")
    runs = ledger.load_runs()
    assert len(runs) == 2
    assert {r.route_name for r in runs} == {"route-a", "route-b"}

    # Per-phase TTL drop caught even when pooled warm_ctr drops <15%
    base = [
        _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="x"),
        _make_obs(phase="warm_10s", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="x"),
        _make_obs(
            phase="affinity_2", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="x"
        ),
        _make_obs(
            phase="affinity_3", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="x"
        ),
        _make_obs(
            phase="ttl_boundary", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="x"
        ),
    ]
    partial_ttl = [
        _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="y"),
        _make_obs(phase="warm_10s", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="y"),
        _make_obs(
            phase="affinity_2", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="y"
        ),
        _make_obs(
            phase="affinity_3", cache_read_tokens=4250, prompt_tokens=5000, prefix_sha256="y"
        ),
        _make_obs(
            phase="ttl_boundary", cache_read_tokens=2000, prompt_tokens=5000, prefix_sha256="y"
        ),
    ]
    p_ledger = HistoryLedger(tmp_path / "ttl_partial.jsonl")
    p_ledger.append_observations(base, run_id="b1")
    p_ledger.append_observations(partial_ttl, run_id="b2")
    reps = detect_ledger_regressions(p_ledger.path)
    assert [f.code for f in reps[0].regressions] == ["WARM_CTR_DROP"]
    assert "ttl_boundary" in reps[0].regressions[0].detail


def test_daily_observatory_writes_hash_chained_ledger(tmp_path: Path, monkeypatch):
    import sys

    obs_dir = Path(__file__).resolve().parent.parent / "observatory"
    if str(obs_dir) not in sys.path:
        sys.path.insert(0, str(obs_dir))
    import run_daily_observatory  # type: ignore[import-not-found]

    monkeypatch.setenv("NVIDIA_API_KEY", "test-nim-key")
    out_jsonl = tmp_path / "daily.jsonl"
    mock_runner = MagicMock(
        return_value=[
            _make_obs(phase="cold_seed", cache_read_tokens=0, prefix_sha256="d1"),
            _make_obs(
                phase="warm_10s",
                cache_read_tokens=4200,
                prompt_tokens=5000,
                prefix_sha256="d1",
            ),
        ]
    )
    rows = run_daily_observatory.run_provider_smoke_probes(
        mode="daily-smoke",
        output_jsonl=out_jsonl,
        provider_filter="nvidia_nim",
        mock_runner=mock_runner,
    )
    assert len(rows) == 2
    chain = HistoryLedger(out_jsonl).verify_chain()
    assert chain["valid"] is True
    assert chain["chained_entries"] == 2
    assert len(HistoryLedger(out_jsonl).load_runs()) == 1
