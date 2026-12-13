# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""
Cache Observatory: Append-only JSONL history ledger and cross-run P0-P5 drift detector.

Ingests ProbeObservation JSONL streams (including historical free-tier logs) and compares
consecutive runs or baseline vs candidate logs for usage-field parity (P4), warm cache
engagement (P1), TTL retention (P2), route affinity (P5), cold-seed isolation (P0),
HTTP availability, and partial cached-token ratio (CTR) drops.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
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

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> LedgerEntry:
        """Normalize either a ProbeObservation instance dict or raw JSONL record."""
        required = ("route_name", "model", "probe_phase")
        for key in required:
            if key not in raw or not str(raw[key]).strip():
                raise ValueError(f"Ledger record missing required field {key!r}.")

        invariants = tuple(str(x) for x in (raw.get("invariants_failed") or []))
        cache_write = raw.get("cache_write_tokens")
        cache_read = raw.get("cache_read_tokens")
        return cls(
            timestamp=str(raw.get("timestamp") or ""),
            route_name=str(raw["route_name"]),
            api_format=str(raw.get("api_format") or "openai"),
            model=str(raw["model"]),
            probe_phase=str(raw["probe_phase"]),
            delay_seconds=float(raw.get("delay_seconds") or 0.0),
            http_status=int(raw.get("http_status") or 0),
            latency_ms=float(raw.get("latency_ms") or 0.0),
            prompt_tokens=int(raw.get("prompt_tokens") or 0),
            cache_write_tokens=int(cache_write) if cache_write is not None else None,
            cache_read_tokens=int(cache_read) if cache_read is not None else None,
            usage_field_present=bool(raw.get("usage_field_present", False)),
            prefix_sha256=str(raw.get("prefix_sha256") or ""),
            invariants_failed=invariants,
            run_id=str(raw["run_id"]) if raw.get("run_id") else None,
        )

    def to_record_dict(self) -> dict[str, Any]:
        """Serialize in canonical ProbeObservation JSONL layout (omitting null run_id if absent)."""
        payload = asdict(self)
        payload["invariants_failed"] = list(self.invariants_failed)
        if self.run_id is None:
            payload.pop("run_id", None)
        return payload


@dataclass(frozen=True)
class ProbeRunSummary:
    """Aggregated P0-P5 telemetry metrics across one multi-phase probe run."""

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


def _summarize_group(run_key: str, entries: list[LedgerEntry]) -> ProbeRunSummary:
    first = entries[0]
    ok_2xx = [e for e in entries if 200 <= e.http_status < 300]
    http_errors = tuple(
        sorted({e.http_status for e in entries if not (200 <= e.http_status < 300)})
    )

    all_failures = tuple(sorted({code for e in entries for code in e.invariants_failed}))
    p4_ok = bool(ok_2xx) and all(
        e.usage_field_present and "P4_MISSING_CACHE_USAGE_FIELD" not in e.invariants_failed
        for e in ok_2xx
    )

    warm_entries = [e for e in ok_2xx if e.probe_phase in _WARM_PHASES]
    warm_prompt = sum(max(0, e.prompt_tokens) for e in warm_entries)
    warm_cached = sum(max(0, e.cache_read_tokens or 0) for e in warm_entries)
    warm_ctr = round(warm_cached / warm_prompt, 6) if warm_prompt > 0 else 0.0

    warm_10s = [e for e in ok_2xx if e.probe_phase == "warm_10s"]
    warm_10s_ctr: float | None = None
    if warm_10s:
        p10 = sum(max(0, e.prompt_tokens) for e in warm_10s)
        c10 = sum(max(0, e.cache_read_tokens or 0) for e in warm_10s)
        warm_10s_ctr = round(c10 / p10, 6) if p10 > 0 else 0.0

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
    )


def _group_entries_into_runs(entries: list[LedgerEntry]) -> list[ProbeRunSummary]:
    """Group flat JSONL observations cleanly into distinct chronological probe runs."""
    groups: list[tuple[str, list[LedgerEntry]]] = []
    active_by_signature: dict[tuple[str, str, str], int] = {}

    for entry in entries:
        if entry.run_id:
            sig = ("run", entry.run_id, "")
            if sig in active_by_signature:
                groups[active_by_signature[sig]][1].append(entry)
            else:
                active_by_signature[sig] = len(groups)
                groups.append((entry.run_id, [entry]))
            continue

        sig = (entry.route_name, entry.model, entry.prefix_sha256)
        existing_idx = active_by_signature.get(sig)
        # Split into a new run if any phase repeats on an identical prefix salt.
        if existing_idx is not None:
            existing_phases = {e.probe_phase for e in groups[existing_idx][1]}
            if entry.probe_phase in existing_phases:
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
    """Append-only SHA-256-anchored JSONL ledger for provider prompt-cache observations."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def ledger_sha256(self) -> str:
        """Compute SHA-256 digest of the ledger file (empty SHA-256 if file does not exist)."""
        if not self.path.exists():
            return hashlib.sha256(b"").hexdigest()
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def append_observations(
        self,
        observations: Sequence[Any],
        run_id: str | None = None,
    ) -> str:
        """Append normalized observations atomically as canonical JSONL lines."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        normalized: list[LedgerEntry] = []
        for item in observations:
            entry = LedgerEntry.from_mapping(_to_mapping(item))
            if run_id is not None and entry.run_id is None:
                entry = LedgerEntry.from_mapping({**entry.to_record_dict(), "run_id": run_id})
            normalized.append(entry)

        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            for entry in normalized:
                line = json.dumps(
                    entry.to_record_dict(),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                f.write(line + "\n")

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
    ) -> list[LedgerEntry]:
        """Parse and validate JSONL records from disk."""
        if not self.path.exists():
            return []

        entries: list[LedgerEntry] = []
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
    ) -> list[ProbeRunSummary]:
        """Load entries and aggregate them into ordered ProbeRunSummary records."""
        entries = self.load_entries(route_name=route_name, model=model)
        return _group_entries_into_runs(entries)


def detect_run_regressions(
    baseline: ProbeRunSummary,
    current: ProbeRunSummary,
    *,
    ctr_drop_threshold: float = 0.15,
) -> RegressionReport:
    """Compare two ProbeRunSummary runs and classify P0-P5 regressions and recoveries."""
    if ctr_drop_threshold < 0.0 or ctr_drop_threshold > 1.0:
        raise ValueError("ctr_drop_threshold must lie between 0.0 and 1.0.")

    regressions: list[RegressionFinding] = []
    base_fail = set(baseline.invariants_failed)
    curr_fail = set(current.invariants_failed)

    if not baseline.http_errors and current.http_errors:
        regressions.append(
            RegressionFinding(
                code="HTTP_AVAILABILITY_REGRESSION",
                severity="critical",
                route_name=current.route_name,
                model=current.model,
                baseline_run_key=baseline.run_key,
                current_run_key=current.run_key,
                detail=f"2xx baseline degraded to non-2xx HTTP status {list(current.http_errors)}.",
                baseline_value="2xx",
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

    ctr_delta = round(current.warm_ctr - baseline.warm_ctr, 6)
    if (
        baseline.warm_prompt_tokens > 0
        and current.warm_prompt_tokens > 0
        and (baseline.warm_ctr - current.warm_ctr) >= (ctr_drop_threshold - 1e-9)
    ):
        regressions.append(
            RegressionFinding(
                code="WARM_CTR_DROP",
                severity="high",
                route_name=current.route_name,
                model=current.model,
                baseline_run_key=baseline.run_key,
                current_run_key=current.run_key,
                detail=(
                    f"Warm cached-token ratio dropped by {baseline.warm_ctr - current.warm_ctr:.1%} "
                    f"({baseline.warm_ctr:.1%} -> {current.warm_ctr:.1%}, "
                    f"threshold={ctr_drop_threshold:.1%})."
                ),
                baseline_value=round(baseline.warm_ctr, 6),
                current_value=round(current.warm_ctr, 6),
            )
        )

    recoveries = tuple(sorted(base_fail - curr_fail))
    if regressions:
        overall = "REGRESSION"
    elif recoveries or (ctr_delta >= ctr_drop_threshold and ctr_drop_threshold > 0):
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
) -> list[RegressionReport]:
    """Compare either consecutive runs in one ledger or baseline-vs-current ledgers per route/model."""
    current_runs = HistoryLedger(ledger_path).load_runs(route_name=route_name, model=model)
    reports: list[RegressionReport] = []

    if baseline_path is not None:
        base_runs = HistoryLedger(baseline_path).load_runs(route_name=route_name, model=model)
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


def iter_all_regressions(reports: Iterable[RegressionReport]) -> list[RegressionFinding]:
    """Flatten RegressionFinding objects across multiple RegressionReport entries."""
    return [finding for report in reports for finding in report.regressions]
