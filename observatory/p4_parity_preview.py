# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""Offline P4_USAGE_FIELD_PARITY preview for cache-observatory (Track 1 preview).

Audits recorded probe traces (`cache_probe_history.jsonl`), live multi-run JSONL traces
(`multirun_live_logs.jsonl`), and provider usage response envelopes across OpenAI, Anthropic,
and Gemini formats with zero live network calls ($0 spend).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from cachealign.cache_probe_runner import inspect_p4_usage_parity

try:
    from provider_oracle import (
        DEFAULT_ORACLE_PATH,
        index_provider_specs,
        validate_envelope_against_oracle,
    )
except ImportError:
    from observatory.provider_oracle import (
        DEFAULT_ORACLE_PATH,
        index_provider_specs,
        validate_envelope_against_oracle,
    )


def audit_probe_history_jsonl(path: Path) -> list[dict[str, Any]]:
    """Evaluate recorded observatory JSONL rows for P4 usage-field parity and opaque write billing."""
    if not path.exists():
        return []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (
            str(row.get("route_name", "unknown")),
            str(row.get("model", "unknown")),
            str(row.get("api_format", "openai")),
        )
        grouped[key].append(row)

    summaries: list[dict[str, Any]] = []
    for (route_name, model, api_format), rows in sorted(grouped.items()):
        n = len(rows)
        present_count = sum(1 for r in rows if r.get("usage_field_present") is True)
        explicit_write_count = sum(1 for r in rows if r.get("cache_write_tokens") is not None)
        zero_read_warm = [
            r
            for r in rows
            if r.get("probe_phase") in ("warm_10s", "affinity_2", "affinity_3", "ttl_boundary")
            and (r.get("cache_read_tokens") or 0) == 0
        ]
        flags: list[str] = []
        if present_count < n:
            flags.append("P4_MISSING_CACHE_USAGE_FIELD")
        if explicit_write_count == 0:
            flags.append("P4_WRITE_ACCOUNTING_OPAQUE")
        if zero_read_warm:
            flags.append("P4_WARM_ZERO_READ_OBSERVED")

        summaries.append(
            {
                "source": "observatory_history",
                "route_name": route_name,
                "model": model,
                "api_format": api_format,
                "observations": n,
                "usage_field_present_count": present_count,
                "usage_field_parity_pct": round((present_count / n) * 100.0, 2) if n else 0.0,
                "explicit_write_accounting_count": explicit_write_count,
                "parity_flags": flags,
                "status": "PASS" if present_count == n else "DEGRADED",
            }
        )
    return summaries


def audit_multirun_live_logs(path: Path) -> list[dict[str, Any]]:
    """Summarize cache-token reporting stability across arms in recorded multi-run live logs."""
    if not path.exists():
        return []
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (
            str(row.get("provider", "unknown")),
            str(row.get("arm", "unknown")),
            int(row.get("turn", 0)),
        )
        grouped[key].append(row)

    summaries: list[dict[str, Any]] = []
    for (provider, arm, turn), rows in sorted(grouped.items()):
        cached_vals = [r.get("cached_tokens") for r in rows]
        write_vals = [r.get("cache_write_tokens") for r in rows]
        non_null_cached = [v for v in cached_vals if v is not None]
        summaries.append(
            {
                "source": "multirun_live_logs",
                "provider": provider,
                "arm": arm,
                "turn": turn,
                "iterations": len(rows),
                "usage_field_present_count": len(non_null_cached),
                "min_cached_tokens": min(non_null_cached) if non_null_cached else None,
                "max_cached_tokens": max(non_null_cached) if non_null_cached else None,
                "all_write_zero_or_opaque": all(v in (None, 0) for v in write_vals),
            }
        )
    return summaries


def audit_reference_envelope_matrix() -> list[dict[str, Any]]:
    """Evaluate canonical provider/gateway envelopes to expose P4 normalization drift."""
    fixtures = [
        (
            "openai-direct-envelope",
            "openai",
            {"usage": {"prompt_tokens": 2048, "prompt_tokens_details": {"cached_tokens": 1536}}},
        ),
        (
            "gateway-stripped-envelope",
            "openai",
            {"usage": {"prompt_tokens": 2048}},
        ),
        (
            "anthropic-direct-envelope",
            "anthropic",
            {
                "usage": {
                    "input_tokens": 120,
                    "cache_creation_input_tokens": 1400,
                    "cache_read_input_tokens": 0,
                }
            },
        ),
        (
            "gemini-direct-envelope",
            "gemini",
            {"usageMetadata": {"promptTokenCount": 4096, "cachedContentTokenCount": 3072}},
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, fmt, payload in fixtures:
        inspected = inspect_p4_usage_parity(fmt, payload)
        inspected["fixture_name"] = name
        rows.append(inspected)
    return rows


def audit_oracle_envelope_parity(oracle_path: Path | None = None) -> list[dict[str, Any]]:
    """Validate canonical provider envelopes against the dated 9-provider cache oracle."""
    target = Path(oracle_path) if oracle_path else DEFAULT_ORACLE_PATH
    if not target.exists():
        return []
    specs = index_provider_specs(target)
    sample_payloads: dict[str, tuple[dict[str, Any], int]] = {
        "anthropic": (
            {
                "usage": {
                    "input_tokens": 120,
                    "cache_creation_input_tokens": 1400,
                    "cache_read_input_tokens": 0,
                }
            },
            1520,
        ),
        "gemini": (
            {"usageMetadata": {"promptTokenCount": 5000, "cachedContentTokenCount": 4096}},
            5000,
        ),
    }
    rows: list[dict[str, Any]] = []
    for pid, spec in specs.items():
        payload, total_toks = sample_payloads.get(
            pid,
            (
                {
                    "usage": {
                        "prompt_tokens": 2048,
                        "prompt_tokens_details": {"cached_tokens": 1536},
                    }
                },
                2048,
            ),
        )
        res = validate_envelope_against_oracle(
            pid,
            payload,
            prompt_tokens_observed=total_toks,
            oracle_path=target,
        )
        res["caching_mode"] = spec.caching_mode
        rows.append(res)
    return rows


def generate_p4_preview_report(
    history_path: Path | None = None,
    live_logs_path: Path | None = None,
    oracle_path: Path | None = None,
) -> dict[str, Any]:
    """Build the combined Track 1 P4_USAGE_FIELD_PARITY offline preview payload."""
    history_audit = audit_probe_history_jsonl(history_path) if history_path else []
    live_audit = audit_multirun_live_logs(live_logs_path) if live_logs_path else []
    envelope_matrix = audit_reference_envelope_matrix()
    oracle_matrix = audit_oracle_envelope_parity(oracle_path)
    return {
        "preview": "cache-observatory P4_USAGE_FIELD_PARITY (Track 1 offline preview)",
        "live_api_calls": 0,
        "observatory_history_audit": history_audit,
        "multirun_live_audit": live_audit,
        "provider_envelope_matrix": envelope_matrix,
        "provider_oracle_matrix": oracle_matrix,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format the P4 parity preview dictionary cleanly as Markdown tables."""
    lines = [
        "# cache-observatory: P4 Usage-Field Parity Preview",
        "",
        f"- Mode: `{report['preview']}`",
        f"- Live API Spend Calls: `{report['live_api_calls']}`",
        "",
        "## 1. Recorded Observatory History (`cache_probe_history.jsonl`)",
        "",
        "| Route | Model | Format | Obs | Usage Present | Parity Flags |",
        "| :--- | :--- | :--- | :---: | :---: | :--- |",
    ]
    for row in report["observatory_history_audit"]:
        flags = ", ".join(row["parity_flags"]) or "NONE"
        lines.append(
            f"| `{row['route_name']}` | `{row['model']}` | `{row['api_format']}` | "
            f"{row['observations']} | {row['usage_field_present_count']}/{row['observations']} | `{flags}` |"
        )
    if not report["observatory_history_audit"]:
        lines.append("| *(none recorded)* | - | - | 0 | 0/0 | `-` |")

    lines.extend(
        [
            "",
            "## 2. Recorded Live Multi-Run Trace Parity (`multirun_live_logs.jsonl`)",
            "",
            "| Provider | Arm | Turn | Iterations | Cached Min | Cached Max | Write Accounting |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for row in report["multirun_live_audit"]:
        w_note = (
            "Zero / Opaque (`0` or `null`)"
            if row["all_write_zero_or_opaque"]
            else "Explicit writes present"
        )
        lines.append(
            f"| `{row['provider']}` | `{row['arm']}` | {row['turn']} | {row['iterations']} | "
            f"{row['min_cached_tokens']} | {row['max_cached_tokens']} | {w_note} |"
        )

    lines.extend(
        [
            "",
            "## 3. Provider Envelope Schema Matrix (P4 Normalization Audit)",
            "",
            "| Envelope Fixture | Format | Usage Present | Write Explicit | Parity Flags | Status |",
            "| :--- | :--- | :---: | :---: | :--- | :---: |",
        ]
    )
    for row in report["provider_envelope_matrix"]:
        flags = ", ".join(row["parity_flags"]) or "NONE"
        lines.append(
            f"| `{row['fixture_name']}` | `{row['api_format']}` | {row['usage_field_present']} | "
            f"{row['write_accounting_explicit']} | `{flags}` | **{row['p4_status']}** |"
        )
    if report.get("provider_oracle_matrix"):
        lines.extend(
            [
                "",
                "## 4. Dated 9-Provider Cache Oracle Contract Matrix (Verified 2026-12-06)",
                "",
                "| Provider | Mode | Min Tokens | Write Contract | Observed Drift Flags | Compliant |",
                "| :--- | :--- | :---: | :--- | :--- | :---: |",
            ]
        )
        for row in report["provider_oracle_matrix"]:
            min_tok = (
                str(row["min_tokens_oracle"])
                if row["min_tokens_oracle"] is not None
                else "backend-dependent"
            )
            flags = ", ".join(row["drift_flags"]) or "NONE"
            lines.append(
                f"| `{row['provider_id']}` | `{row['caching_mode']}` | {min_tok} | "
                f"`{row['write_accounting_oracle']}` | `{flags}` | **{row['compliant']}** |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline cache-observatory P4 usage-field parity preview"
    )
    parser.add_argument(
        "--history", type=Path, default=Path("observatory/cache_probe_history.jsonl")
    )
    parser.add_argument(
        "--live-logs", type=Path, default=Path("benchmarks/results/multirun_live_logs.jsonl")
    )
    parser.add_argument("--oracle", type=Path, default=DEFAULT_ORACLE_PATH)
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args(argv)

    report = generate_p4_preview_report(
        history_path=args.history,
        live_logs_path=args.live_logs,
        oracle_path=args.oracle,
    )
    if args.format == "json":
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
