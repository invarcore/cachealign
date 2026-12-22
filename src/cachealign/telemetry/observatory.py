# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""
Cache Observatory: Hash-chained JSONL history ledger and cross-run drift detector.

Ingests ProbeObservation JSONL streams (including legacy unchained logs) and compares
consecutive runs or baseline vs candidate logs for usage-field parity (P4), warm cache
engagement (P1), TTL retention (P2), route affinity (P5), cold-seed isolation (P0),
HTTP availability, and partial cached-token ratio (CTR) drops.

Note: Unkeyed SHA-256 record chaining detects accidental truncation, reordering, or
mid-file corruption; external anchoring or keyed HMAC/Ed25519 signing is required to
resist an adversary with write access to the ledger file.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

# Tuple: (invariant_failure_code, regression_code, severity, description)
_INVARIANT_TRANSITIONS: tuple[tuple[str, str, str, str], ...] = (
    (
        "P4_MISSING_CACHE_USAGE_FIELD",
        "P4_USAGE_FIELD_REGRESSION",
        "critical",
        "Provider stopped returning prompt-cache usage metadata (P4 parity lost).",
    ),
    (
        "P1_ZERO_WARM_CACHE_ENGAGEMENT",
        "P1_WARM_ENGAGEMENT_REGRESSION",
        "critical",
        "Warm follow-up probe dropped to 0 cached tokens (P1 zero warm engagement).",
    ),
    (
        "P2_EARLY_TTL_EVICTION",
        "P2_TTL_BOUNDARY_REGRESSION",
        "high",
        "Prefix evicted before target TTL boundary (P2 early eviction).",
    ),
    (
        "P5_ROUTE_AFFINITY_COLD_DROP",
        "P5_ROUTE_AFFINITY_REGRESSION",
        "high",
        "Repeated route-affinity turn dropped to cold read (P5 route-affinity loss).",
    ),
    (
        "P0_PREWARMED_COLD_SEED",
        "P0_COLD_SEED_CONTAMINATION",
        "medium",
        "Initial cold seed unexpectedly hit a pre-warmed prefix (P0 contamination).",
    ),
)

_WARM_PHASES = frozenset({"warm_10s", "affinity_2", "affinity_3", "ttl_boundary"})
_GENESIS_PREV_SHA256 = "0" * 64


def _compute_entry_sha256(prev_sha256: str, payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 link hash over prev_sha256 + observation payload."""
    body = {k: v for k, v in payload.items() if k not in ("prev_entry_sha256", "entry_sha256")}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{prev_sha256}\n{canonical}".encode()).hexdigest()


def _parse_bool_strict(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no", ""):
            return False
    raise ValueError(f"Expected boolean value, got {value!r}")


def _parse_int_strict(value: Any, *, field_name: str, default: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Expected integer for '{field_name}', got bool {value!r}")
    if value is None:
        return default
    return int(value)


def _parse_timestamp_epoch(timestamp: str) -> float | None:
    if not timestamp:
        return None
    try:
        iso = timestamp.strip()
        if iso.endswith("Z"):
            iso = iso[:-1] + "+00:00"
        return datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return None


@dataclass(frozen=True)
class LedgerEntry:
    """Normalized observation row loaded from or appended to a JSONL probe ledger."""

    timestamp: str
    route_name: str
    api_format: str
    model: str
    probe_phase: str
    delay_seconds: float
    http_status: int
    latency_ms: float
    prompt_tokens: int
    cache_write_tokens: int | None
    cache_read_tokens: int | None
    usage_field_present: bool
    prefix_sha256: str
    invariants_failed: tuple[str, ...] = field(default_factory=tuple)
    run_id: str | None = None
    prev_entry_sha256: str | None = None
    entry_sha256: str | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> LedgerEntry:
        """Normalize either a ProbeObservation instance dict or raw JSONL record."""
        required = ("route_name", "model", "probe_phase")
        for key in required:
            val = raw.get(key)
            if val is None or not str(val).strip():
                raise ValueError(f"Ledger record missing required field {key!r}.")

        raw_inv = raw.get("invariants_failed")
        if raw_inv is None:
            invariants: tuple[str, ...] = ()
        elif isinstance(raw_inv, (list, tuple)):
            invariants = tuple(str(x) for x in raw_inv)
        else:
            raise ValueError("Ledger record field 'invariants_failed' must be a list.")

        cache_write = raw.get("cache_write_tokens")
        cache_read = raw.get("cache_read_tokens")
        raw_run_id = raw.get("run_id")
        run_id = (
            str(raw_run_id).strip() if raw_run_id is not None and str(raw_run_id).strip() else None
        )

        return cls(
            timestamp=str(raw.get("timestamp") or ""),
            route_name=str(raw["route_name"]).strip(),
            api_format=str(raw.get("api_format") or "openai"),
            model=str(raw["model"]).strip(),
            probe_phase=str(raw["probe_phase"]).strip(),
            delay_seconds=float(raw.get("delay_seconds") or 0.0),
            http_status=_parse_int_strict(raw.get("http_status"), field_name="http_status", default=0),
            latency_ms=float(raw.get("latency_ms") or 0.0),
            prompt_tokens=_parse_int_strict(raw.get("prompt_tokens"), field_name="prompt_tokens", default=0),
            cache_write_tokens=_parse_int_strict(cache_write, field_name="cache_write_tokens") if cache_write is not None else None,
            cache_read_tokens=_parse_int_strict(cache_read, field_name="cache_read_tokens") if cache_read is not None else None,
            usage_field_present=_parse_bool_strict(raw.get("usage_field_present"), default=False),
            prefix_sha256=str(raw.get("prefix_sha256") or ""),
            invariants_failed=invariants,
            run_id=run_id,
            prev_entry_sha256=(
                str(raw["prev_entry_sha256"]) if raw.get("prev_entry_sha256") else None
            ),
            entry_sha256=str(raw["entry_sha256"]) if raw.get("entry_sha256") else None,
        )

    def to_record_dict(self) -> dict[str, Any]:
        """Serialize in canonical ProbeObservation JSONL layout (omitting None optional fields)."""
        payload = asdict(self)
        payload["invariants_failed"] = list(self.invariants_failed)
        for opt_key in ("run_id", "prev_entry_sha256", "entry_sha256"):
            if payload.get(opt_key) is None:
                payload.pop(opt_key, None)
        return payload


@dataclass(frozen=True)
class ProbeRunSummary:
    """Aggregated P0/P1/P2/P4/P5 telemetry metrics across one multi-phase probe run."""

    run_key: str
    route_name: str
    api_format: str
    model: str
    prefix_sha256: str
    started_at: str
    ended_at: str
    phases: tuple[str, ...]
    usage_field_present: bool
    warm_prompt_tokens: int
    warm_cached_tokens: int
    warm_ctr: float
    warm_10s_ctr: float | None
    invariants_failed: tuple[str, ...]
    http_errors: tuple[int, ...]
    status: str  # "PASS" | "FAIL" | "ERROR"
    warm_ctr_observable: bool = True
    ttl_boundary_ctr: float | None = None
    ok_count: int = 0


@dataclass(frozen=True)
class RegressionFinding:
    """Typed cross-run regression or availability failure detected between two runs."""

    code: str
    severity: str  # "critical" | "high" | "medium"
    route_name: str
    model: str
    baseline_run_key: str
    current_run_key: str
    detail: str
    baseline_value: Any = None
    current_value: Any = None


@dataclass(frozen=True)
class RegressionReport:
    """Comparison summary between a baseline probe run and a candidate probe run."""

    baseline: ProbeRunSummary
    current: ProbeRunSummary
    ctr_delta: float
    status: str  # "REGRESSION" | "IMPROVED" | "UNCHANGED"
    regressions: tuple[RegressionFinding, ...] = field(default_factory=tuple)
    recoveries: tuple[str, ...] = field(default_factory=tuple)

    @property
    def exit_code(self) -> int:
        return 1 if self.regressions else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_name": self.current.route_name,
            "model": self.current.model,
            "baseline_run_key": self.baseline.run_key,
            "current_run_key": self.current.run_key,
            "baseline_status": self.baseline.status,
            "current_status": self.current.status,
            "baseline_warm_ctr": round(self.baseline.warm_ctr, 6),
            "current_warm_ctr": round(self.current.warm_ctr, 6),
            "ctr_delta": round(self.ctr_delta, 6),
            "status": self.status,
            "regressions": [asdict(r) for r in self.regressions],
            "recoveries": list(self.recoveries),
        }


def _to_mapping(item: Any) -> Mapping[str, Any]:
    if isinstance(item, LedgerEntry):
        return item.to_record_dict()
    if isinstance(item, Mapping):
        return item
    if hasattr(item, "__dataclass_fields__"):
        return asdict(item)
    raise TypeError(f"Unsupported observation record type: {type(item).__name__}")


def _phase_ctr(
    entries: Sequence[LedgerEntry], phase: str | None = None
) -> tuple[float | None, bool, int, int]:
    """Compute CTR exclusively across 2xx entries with observable usage fields."""
    pool = [
        e
        for e in entries
        if (phase is None or e.probe_phase == phase)
        and 200 <= e.http_status < 300
        and e.usage_field_present
        and e.cache_read_tokens is not None
        and e.prompt_tokens > 0
    ]
    if not pool:
        return None, False, 0, 0
    prompt_sum = sum(e.prompt_tokens for e in pool)
    cached_sum = sum(min(e.prompt_tokens, max(0, int(e.cache_read_tokens or 0))) for e in pool)
    if prompt_sum <= 0:
        return None, False, 0, 0
    return round(min(1.0, cached_sum / prompt_sum), 6), True, prompt_sum, cached_sum


def _summarize_group(run_key: str, entries: list[LedgerEntry]) -> ProbeRunSummary:
    first = entries[0]
    ok_2xx = [e for e in entries if 200 <= e.http_status < 300]
    http_errors = tuple(
        sorted({e.http_status for e in entries if not (200 <= e.http_status < 300)})
    )

    failure_set = {code for e in entries for code in e.invariants_failed}
    # Reconcile legacy logs that recorded warm_read > 0 on cold_seed without emitting P0.
    for e in ok_2xx:
        if e.probe_phase == "cold_seed" and (e.cache_read_tokens or 0) > 0:
            failure_set.add("P0_PREWARMED_COLD_SEED")
    all_failures = tuple(sorted(failure_set))

    p4_ok = bool(ok_2xx) and all(
        e.usage_field_present and "P4_MISSING_CACHE_USAGE_FIELD" not in e.invariants_failed
        for e in ok_2xx
    )

    warm_entries = [e for e in ok_2xx if e.probe_phase in _WARM_PHASES]
    warm_ctr_opt, warm_observable, warm_prompt, warm_cached = _phase_ctr(warm_entries)
    warm_ctr = warm_ctr_opt if warm_ctr_opt is not None else 0.0
    warm_10s_ctr, _, _, _ = _phase_ctr(warm_entries, "warm_10s")
    ttl_boundary_ctr, _, _, _ = _phase_ctr(warm_entries, "ttl_boundary")

    if http_errors:
        status = "ERROR"
    elif all_failures:
        status = "FAIL"
    else:
        status = "PASS"

    return ProbeRunSummary(
        run_key=run_key,
        route_name=first.route_name,
        api_format=first.api_format,
        model=first.model,
        prefix_sha256=first.prefix_sha256,
        started_at=first.timestamp,
        ended_at=entries[-1].timestamp,
        phases=tuple(e.probe_phase for e in entries),
        usage_field_present=p4_ok,
        warm_prompt_tokens=warm_prompt,
        warm_cached_tokens=warm_cached,
        warm_ctr=warm_ctr,
        warm_10s_ctr=warm_10s_ctr,
        invariants_failed=all_failures,
        http_errors=http_errors,
        status=status,
        warm_ctr_observable=warm_observable,
        ttl_boundary_ctr=ttl_boundary_ctr,
        ok_count=len(ok_2xx),
    )


def _group_entries_into_runs(entries: list[LedgerEntry]) -> list[ProbeRunSummary]:
    """Group JSONL observations chronologically into distinct per-route/model probe runs."""
    indexed = list(enumerate(entries))
    indexed.sort(
        key=lambda pair: (
            0 if _parse_timestamp_epoch(pair[1].timestamp) is not None else 1,
            _parse_timestamp_epoch(pair[1].timestamp) or 0.0,
            pair[0],
        )
    )
    ordered = [pair[1] for pair in indexed]

    groups: list[tuple[str, list[LedgerEntry]]] = []
    active_by_signature: dict[tuple[str, str, str, str], int] = {}

    for entry in ordered:
        if entry.run_id:
            sig = ("run", entry.run_id, entry.route_name, entry.model)
            existing_idx = active_by_signature.get(sig)
            if existing_idx is not None:
                groups[existing_idx][1].append(entry)
            else:
                key = f"{entry.run_id}:{entry.route_name}:{entry.model}"
                if all(k != entry.run_id for k, _ in groups) and not any(
                    o.run_id == entry.run_id
                    and (o.route_name != entry.route_name or o.model != entry.model)
                    for o in ordered
                ):
                    key = entry.run_id
                active_by_signature[sig] = len(groups)
                groups.append((key, [entry]))
            continue

        sig = ("legacy", entry.route_name, entry.model, entry.prefix_sha256)
        existing_idx = active_by_signature.get(sig)
        if existing_idx is not None:
            group_entries = groups[existing_idx][1]
            existing_phases = {e.probe_phase for e in group_entries}
            last_ts = _parse_timestamp_epoch(group_entries[-1].timestamp)
            curr_ts = _parse_timestamp_epoch(entry.timestamp)
            time_gap_exceeded = (
                last_ts is not None
                and curr_ts is not None
                and (curr_ts - last_ts) > 7200.0
                and entry.probe_phase != "ttl_boundary"
            )
            if entry.probe_phase in existing_phases or time_gap_exceeded:
                existing_idx = None

        if existing_idx is None:
            base_key = f"{entry.route_name}:{entry.model}:{entry.prefix_sha256 or 'nosalt'}"
            seq = sum(1 for key, _ in groups if key == base_key or key.startswith(f"{base_key}#"))
            run_key = base_key if seq == 0 else f"{base_key}#{seq + 1}"
            active_by_signature[sig] = len(groups)
            groups.append((run_key, [entry]))
        else:
            groups[existing_idx][1].append(entry)

    return [_summarize_group(key, rows) for key, rows in groups]


class HistoryLedger:
    """Append-only SHA-256-chained JSONL ledger for provider prompt-cache observations."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def ledger_sha256(self) -> str:
        """Compute SHA-256 digest of the ledger file (empty SHA-256 if file does not exist)."""
        if not self.path.exists():
            return hashlib.sha256(b"").hexdigest()
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def _raw_records(self) -> list[tuple[int, dict[str, Any]]]:
        if not self.path.exists():
            return []
        rows: list[tuple[int, dict[str, Any]]] = []
        for line_no, raw_line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in ledger {self.path} line {line_no}: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Expected JSON object in ledger {self.path} line {line_no}, got {type(parsed).__name__}"
                )
            rows.append((line_no, parsed))
        return rows

    def verify_chain(self) -> dict[str, Any]:
        """Verify SHA-256 hash-chain integrity across chained ledger records."""
        records = self._raw_records()
        chained_count = 0
        legacy_count = 0
        last_chained_sha: str | None = None
        seen_chained = False

        for line_no, raw in records:
            prev_sha = raw.get("prev_entry_sha256")
            entry_sha = raw.get("entry_sha256")
            if prev_sha is None and entry_sha is None:
                if seen_chained:
                    raise ValueError(
                        f"Ledger chain break at {self.path} line {line_no}: "
                        "unchained entry appears after chained entries."
                    )
                legacy_count += 1
                continue

            if not prev_sha or not entry_sha:
                raise ValueError(
                    f"Ledger chain corruption at {self.path} line {line_no}: "
                    "partial chain fields (expected both prev_entry_sha256 and entry_sha256)."
                )
            if last_chained_sha is None:
                if legacy_count == 0:
                    if str(prev_sha) != _GENESIS_PREV_SHA256:
                        raise ValueError(
                            f"Ledger genesis/head-truncation detected at {self.path} line {line_no}: "
                            f"expected genesis prev_entry_sha256={_GENESIS_PREV_SHA256}, got {prev_sha}."
                        )
                else:
                    raw_lines = [
                        ln for ln in self.path.read_bytes().splitlines(keepends=True) if ln.strip()
                    ]
                    legacy_digest = hashlib.sha256(b"".join(raw_lines[:legacy_count])).hexdigest()
                    if str(prev_sha) != legacy_digest:
                        raise ValueError(
                            f"Ledger legacy prefix tamper detected at {self.path} line {line_no}: "
                            f"expected prev_entry_sha256={legacy_digest}, got {prev_sha}."
                        )
            elif prev_sha != last_chained_sha:
                raise ValueError(
                    f"Ledger chain discontinuity at {self.path} line {line_no}: "
                    f"expected prev_entry_sha256={last_chained_sha}, got {prev_sha}."
                )
            expected_sha = _compute_entry_sha256(str(prev_sha), raw)
            if str(entry_sha) != expected_sha:
                raise ValueError(
                    f"Ledger hash mismatch at {self.path} line {line_no}: "
                    f"expected entry_sha256={expected_sha}, got {entry_sha}."
                )
            seen_chained = True
            chained_count += 1
            last_chained_sha = str(entry_sha)

        return {
            "valid": True,
            "total_entries": len(records),
            "chained_entries": chained_count,
            "legacy_unchained_entries": legacy_count,
            "head_entry_sha256": last_chained_sha,
            "ledger_sha256": self.ledger_sha256(),
        }

    def append_observations(
        self,
        observations: Sequence[Any],
        run_id: str | None = None,
    ) -> str:
        """Append normalized SHA-256-chained observations cleanly as canonical JSONL lines."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        chain_info = self.verify_chain() if self.path.exists() else {"head_entry_sha256": None}
        prev_sha = chain_info["head_entry_sha256"] or (
            self.ledger_sha256()
            if self.path.exists() and chain_info.get("legacy_unchained_entries", 0) > 0
            else _GENESIS_PREV_SHA256
        )

        normalized: list[LedgerEntry] = []
        for item in observations:
            entry = LedgerEntry.from_mapping(_to_mapping(item))
            rec = entry.to_record_dict()
            if run_id is not None and entry.run_id is None:
                rec["run_id"] = run_id
            entry_sha = _compute_entry_sha256(prev_sha, rec)
            rec["prev_entry_sha256"] = prev_sha
            rec["entry_sha256"] = entry_sha
            normalized.append(LedgerEntry.from_mapping(rec))
            prev_sha = entry_sha

        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            for entry in normalized:
                line = json.dumps(
                    entry.to_record_dict(),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

        return self.ledger_sha256()

    @staticmethod
    def new_run_id(route_name: str) -> str:
        """Generate a unique sortable run identifier."""
        return f"{route_name}-{uuid.uuid4().hex[:12]}"

    def load_entries(
        self,
        *,
        route_name: str | None = None,
        model: str | None = None,
        verify_chain: bool = False,
    ) -> list[LedgerEntry]:
        """Parse and validate JSONL records from disk."""
        if not self.path.exists():
            return []
        if verify_chain:
            self.verify_chain()

        entries: list[LedgerEntry] = []
        for line_no, parsed in self._raw_records():
            try:
                entry = LedgerEntry.from_mapping(parsed)
            except ValueError as exc:
                raise ValueError(f"Invalid record in {self.path} line {line_no}: {exc}") from exc

            if route_name and entry.route_name != route_name:
                continue
            if model and entry.model != model:
                continue
            entries.append(entry)

        return entries

    def load_runs(
        self,
        *,
        route_name: str | None = None,
        model: str | None = None,
        verify_chain: bool = False,
    ) -> list[ProbeRunSummary]:
        """Load entries and aggregate them into ordered ProbeRunSummary records."""
        entries = self.load_entries(route_name=route_name, model=model, verify_chain=verify_chain)
        return _group_entries_into_runs(entries)


def detect_run_regressions(
    baseline: ProbeRunSummary,
    current: ProbeRunSummary,
    *,
    ctr_drop_threshold: float = 0.15,
) -> RegressionReport:
    """Compare two ProbeRunSummary runs and classify invariant regressions and recoveries."""
    if ctr_drop_threshold < 0.0 or ctr_drop_threshold > 1.0:
        raise ValueError("ctr_drop_threshold must lie between 0.0 and 1.0.")

    regressions: list[RegressionFinding] = []
    base_fail = set(baseline.invariants_failed)
    curr_fail = set(current.invariants_failed)

    if current.http_errors and (
        not baseline.http_errors
        or set(current.http_errors) != set(baseline.http_errors)
        or current.ok_count < baseline.ok_count
    ):
        regressions.append(
            RegressionFinding(
                code="HTTP_AVAILABILITY_REGRESSION",
                severity="critical",
                route_name=current.route_name,
                model=current.model,
                baseline_run_key=baseline.run_key,
                current_run_key=current.run_key,
                detail=(
                    f"HTTP availability degraded ({list(baseline.http_errors) or '2xx'} -> "
                    f"{list(current.http_errors)}; 2xx ok={baseline.ok_count}->{current.ok_count})."
                ),
                baseline_value=list(baseline.http_errors) or "2xx",
                current_value=list(current.http_errors),
            )
        )

    emitted_codes: set[str] = set()
    for inv_code, reg_code, severity, description in _INVARIANT_TRANSITIONS:
        if inv_code not in base_fail and inv_code in curr_fail:
            emitted_codes.add(reg_code)
            regressions.append(
                RegressionFinding(
                    code=reg_code,
                    severity=severity,
                    route_name=current.route_name,
                    model=current.model,
                    baseline_run_key=baseline.run_key,
                    current_run_key=current.run_key,
                    detail=description,
                    baseline_value=False,
                    current_value=True,
                )
            )

    if (
        "P4_USAGE_FIELD_REGRESSION" not in emitted_codes
        and baseline.usage_field_present
        and not current.usage_field_present
        and not current.http_errors
    ):
        regressions.append(
            RegressionFinding(
                code="P4_USAGE_FIELD_REGRESSION",
                severity="critical",
                route_name=current.route_name,
                model=current.model,
                baseline_run_key=baseline.run_key,
                current_run_key=current.run_key,
                detail="Usage-field parity (P4) dropped to absent on 2xx response.",
                baseline_value=True,
                current_value=False,
            )
        )

    both_ctr_observable = (
        not current.http_errors and baseline.warm_ctr_observable and current.warm_ctr_observable
    )
    ctr_delta = round(current.warm_ctr - baseline.warm_ctr, 6) if both_ctr_observable else 0.0
    if both_ctr_observable:
        phase_checks: list[tuple[str, float, float]] = [
            ("warm", baseline.warm_ctr, current.warm_ctr),
        ]
        if baseline.warm_10s_ctr is not None and current.warm_10s_ctr is not None:
            phase_checks.append(("warm_10s", baseline.warm_10s_ctr, current.warm_10s_ctr))
        if baseline.ttl_boundary_ctr is not None and current.ttl_boundary_ctr is not None:
            phase_checks.append(
                ("ttl_boundary", baseline.ttl_boundary_ctr, current.ttl_boundary_ctr)
            )

        for label, b_val, c_val in phase_checks:
            if ctr_drop_threshold > 0 and (b_val - c_val) >= (ctr_drop_threshold - 1e-9):
                regressions.append(
                    RegressionFinding(
                        code="WARM_CTR_DROP",
                        severity="high",
                        route_name=current.route_name,
                        model=current.model,
                        baseline_run_key=baseline.run_key,
                        current_run_key=current.run_key,
                        detail=(
                            f"Cached-token ratio ({label}) dropped by {b_val - c_val:.1%} "
                            f"({b_val:.1%} -> {c_val:.1%}, threshold={ctr_drop_threshold:.1%})."
                        ),
                        baseline_value=round(b_val, 6),
                        current_value=round(c_val, 6),
                    )
                )
                break

    # HTTP outages never count disappeared cache invariants as "recoveries".
    recoveries = tuple(sorted(base_fail - curr_fail)) if not current.http_errors else ()
    if regressions:
        overall = "REGRESSION"
    elif not current.http_errors and (
        recoveries
        or (both_ctr_observable and ctr_delta >= ctr_drop_threshold and ctr_drop_threshold > 0)
    ):
        overall = "IMPROVED"
    else:
        overall = "UNCHANGED"

    return RegressionReport(
        baseline=baseline,
        current=current,
        ctr_delta=ctr_delta,
        status=overall,
        regressions=tuple(regressions),
        recoveries=recoveries,
    )


def detect_ledger_regressions(
    ledger_path: str | Path,
    *,
    baseline_path: str | Path | None = None,
    route_name: str | None = None,
    model: str | None = None,
    ctr_drop_threshold: float = 0.15,
    verify_chain: bool = False,
) -> list[RegressionReport]:
    """Compare either consecutive runs in one ledger or baseline-vs-current ledgers per route/model."""
    current_runs = HistoryLedger(ledger_path).load_runs(
        route_name=route_name, model=model, verify_chain=verify_chain
    )
    reports: list[RegressionReport] = []

    if baseline_path is not None:
        base_runs = HistoryLedger(baseline_path).load_runs(
            route_name=route_name, model=model, verify_chain=verify_chain
        )
        latest_base: dict[tuple[str, str], ProbeRunSummary] = {}
        for run in base_runs:
            latest_base[(run.route_name, run.model)] = run
        latest_curr: dict[tuple[str, str], ProbeRunSummary] = {}
        for run in current_runs:
            latest_curr[(run.route_name, run.model)] = run

        for key, curr_run in latest_curr.items():
            base_run = latest_base.get(key)
            if base_run is not None:
                reports.append(
                    detect_run_regressions(
                        base_run,
                        curr_run,
                        ctr_drop_threshold=ctr_drop_threshold,
                    )
                )
        return reports

    by_route_model: dict[tuple[str, str], list[ProbeRunSummary]] = defaultdict(list)
    for run in current_runs:
        by_route_model[(run.route_name, run.model)].append(run)

    for series in by_route_model.values():
        for prev_run, next_run in pairwise(series):
            reports.append(
                detect_run_regressions(
                    prev_run,
                    next_run,
                    ctr_drop_threshold=ctr_drop_threshold,
                )
            )
    return reports


def active_latest_regressions(
    runs: Sequence[ProbeRunSummary],
    reports: Sequence[RegressionReport],
) -> list[RegressionFinding]:
    """Return regressions active on the latest run per (route_name, model) only."""
    latest_report: dict[tuple[str, str], RegressionReport] = {}
    for rep in reports:
        latest_report[(rep.current.route_name, rep.current.model)] = rep

    latest_run: dict[tuple[str, str], ProbeRunSummary] = {}
    for run in runs:
        latest_run[(run.route_name, run.model)] = run

    active: list[RegressionFinding] = []
    for key, run in latest_run.items():
        rep = latest_report.get(key)
        if rep is not None and rep.regressions:
            active.extend(rep.regressions)
        elif run.status != "PASS":
            active.append(
                RegressionFinding(
                    code="UNRESOLVED_RUN_FAILURE"
                    if not run.http_errors
                    else "HTTP_AVAILABILITY_REGRESSION",
                    severity="critical",
                    route_name=run.route_name,
                    model=run.model,
                    baseline_run_key="(none)" if rep is None else rep.baseline.run_key,
                    current_run_key=run.run_key,
                    detail=f"Unresolved run status={run.status} ({list(run.invariants_failed)}).",
                    baseline_value=None,
                    current_value=list(run.invariants_failed),
                )
            )
    return active


def iter_all_regressions(reports: Iterable[RegressionReport]) -> list[RegressionFinding]:
    """Flatten RegressionFinding objects across multiple RegressionReport entries."""
    return [finding for report in reports for finding in report.regressions]
