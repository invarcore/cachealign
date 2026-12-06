# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""Dated Provider Cache Oracle loader and P4 usage-field parity validator."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cachealign.cache_probe_runner import inspect_p4_usage_parity

DEFAULT_ORACLE_PATH = Path(__file__).resolve().parent / "provider_oracle.json"


@dataclass(frozen=True)
class ProviderCacheSpec:
    """Published prompt-caching contract for a single provider or inference runtime."""

    provider_id: str
    display_name: str
    api_format: str
    caching_mode: str
    min_tokens: int | None
    block_increment_tokens: int | None
    ttl_policy: str
    explicit_control: str
    usage_read_path: str
    usage_write_path: str | None
    write_accounting: str
    doc_url: str
    verified_at: str
    notes: str = ""


def load_provider_oracle(path: Path | None = None) -> dict[str, Any]:
    """Load the dated provider cache oracle JSON file."""
    target = Path(path) if path else DEFAULT_ORACLE_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    if "providers" not in payload or not isinstance(payload["providers"], list):
        raise ValueError(f"Invalid provider oracle schema at {target}")
    return payload


def index_provider_specs(path: Path | None = None) -> dict[str, ProviderCacheSpec]:
    """Return provider cache specs indexed by lowercase provider_id."""
    oracle = load_provider_oracle(path)
    specs: dict[str, ProviderCacheSpec] = {}
    for item in oracle["providers"]:
        spec = ProviderCacheSpec(
            provider_id=str(item["provider_id"]).lower(),
            display_name=str(item["display_name"]),
            api_format=str(item["api_format"]).lower(),
            caching_mode=str(item["caching_mode"]),
            min_tokens=item.get("min_tokens"),
            block_increment_tokens=item.get("block_increment_tokens"),
            ttl_policy=str(item["ttl_policy"]),
            explicit_control=str(item["explicit_control"]),
            usage_read_path=str(item["usage_read_path"]),
            usage_write_path=item.get("usage_write_path"),
            write_accounting=str(item["write_accounting"]),
            doc_url=str(item["doc_url"]),
            verified_at=str(item["verified_at"]),
            notes=str(item.get("notes", "")),
        )
        specs[spec.provider_id] = spec
    return specs


def _resolve_dotted_path(payload: dict[str, Any], dotted_path: str) -> Any:
    current: Any = payload
    for segment in dotted_path.split("."):
        if not isinstance(current, dict) or segment not in current:
            return None
        current = current[segment]
    return current


def validate_envelope_against_oracle(
    provider_id: str,
    response_payload: dict[str, Any],
    *,
    prompt_tokens_observed: int | None = None,
    oracle_path: Path | None = None,
) -> dict[str, Any]:
    """Validate an observed response payload against the provider's dated oracle spec and P4 parser."""
    specs = index_provider_specs(oracle_path)
    key = provider_id.lower().strip()
    if key not in specs:
        raise KeyError(f"Unknown provider_id '{provider_id}' in provider cache oracle.")
    spec = specs[key]

    p4 = inspect_p4_usage_parity(spec.api_format, response_payload)
    oracle_read_val = _resolve_dotted_path(response_payload, spec.usage_read_path)
    oracle_write_val = (
        _resolve_dotted_path(response_payload, spec.usage_write_path) if spec.usage_write_path else None
    )

    drift_flags = list(p4["parity_flags"])
    if oracle_read_val is None and "P4_MISSING_CACHE_USAGE_FIELD" not in drift_flags:
        drift_flags.append("ORACLE_USAGE_READ_PATH_ABSENT")
    if spec.write_accounting == "explicit" and oracle_write_val is None:
        drift_flags.append("ORACLE_EXPECTED_WRITE_COUNTER_ABSENT")
    if (
        spec.min_tokens is not None
        and prompt_tokens_observed is not None
        and prompt_tokens_observed < spec.min_tokens
    ):
        drift_flags.append("BELOW_PUBLISHED_MIN_TOKEN_THRESHOLD")

    return {
        "provider_id": spec.provider_id,
        "display_name": spec.display_name,
        "api_format": spec.api_format,
        "verified_at": spec.verified_at,
        "doc_url": spec.doc_url,
        "min_tokens_oracle": spec.min_tokens,
        "write_accounting_oracle": spec.write_accounting,
        "oracle_read_tokens": oracle_read_val,
        "oracle_write_tokens": oracle_write_val,
        "p4_status": p4["p4_status"],
        "drift_flags": sorted(set(drift_flags)),
        "compliant": len(drift_flags) == 0
        or (
            drift_flags == ["P4_WRITE_ACCOUNTING_OPAQUE"]
            and spec.write_accounting == "opaque"
        ),
    }


def format_oracle_markdown(oracle_path: Path | None = None) -> str:
    """Render the dated Provider Cache Oracle table in GitHub-flavored Markdown."""
    oracle = load_provider_oracle(oracle_path)
    specs = index_provider_specs(oracle_path)
    lines = [
        "# cache-observatory: Dated Provider Cache Oracle",
        "",
        f"- Schema Version: `{oracle.get('schema_version')}`",
        f"- Verified Date: `{oracle.get('verified_at')}`",
        f"- Providers Indexed: `{len(specs)}`",
        "",
        "| Provider | API Format | Mode | Min Tokens | Write Accounting | Usage Read Path | Verified |",
        "| :--- | :--- | :--- | :---: | :--- | :--- | :---: |",
    ]
    for spec in specs.values():
        min_tok = str(spec.min_tokens) if spec.min_tokens is not None else "backend-dependent"
        lines.append(
            f"| [{spec.display_name}]({spec.doc_url}) | `{spec.api_format}` | `{spec.caching_mode}` | "
            f"{min_tok} | `{spec.write_accounting}` | `{spec.usage_read_path}` | `{spec.verified_at}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the dated Provider Cache Oracle offline")
    parser.add_argument("--oracle", type=Path, default=DEFAULT_ORACLE_PATH)
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args(argv)

    if args.format == "json":
        print(json.dumps(load_provider_oracle(args.oracle), indent=2))
    else:
        print(format_oracle_markdown(args.oracle))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
