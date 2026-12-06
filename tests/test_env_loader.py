# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""Tests for cachealign.env dotfile fallback, Gemini probe request, and observatory free-tier matrix."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from cachealign.cache_probe_runner import send_probe_request
from cachealign.env import (
    load_user_env,
    parse_env_file,
    resolve_env_value,
    resolve_provider_api_key,
)
from observatory.run_daily_observatory import PROVIDER_MATRIX, resolve_api_key


def test_parse_env_file_handles_bom_quotes_and_exports(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_bytes(
        b"\xef\xbb\xbf# comment line\n"
        b"\n"
        b'GEMINI_API_KEY="gem-123"\n'
        b"export GROQ_API_KEY='groq-456'\n"
        b"OPENROUTER_API_KEY=or-789\n"
        b"EMPTY_KEY=\n"
        b"MALFORMED_LINE\n"
    )
    parsed = parse_env_file(env_file)
    assert parsed == {
        "GEMINI_API_KEY": "gem-123",
        "GROQ_API_KEY": "groq-456",
        "OPENROUTER_API_KEY": "or-789",
    }
    assert parse_env_file(tmp_path / "missing.env") == {}


def test_resolve_env_value_precedence_and_disable_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    primary = tmp_path / ".env"
    secondary = tmp_path / ".fcc" / ".env"
    secondary.parent.mkdir(parents=True)
    primary.write_text("GEMINI_API_KEY=from-home\nGROQ_API_KEY=from-home-groq\n", encoding="utf-8")
    secondary.write_text(
        "GEMINI_API_KEY=from-fcc\nNVIDIA_NIM_API_KEY=nvapi-from-fcc\n", encoding="utf-8"
    )

    for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "NVIDIA_NIM_API_KEY", "CACHEALIGN_DISABLE_DOTENV"):
        monkeypatch.delenv(k, raising=False)

    files = (primary, secondary)
    assert resolve_env_value("GEMINI_API_KEY", env_files=files) == "from-home"
    assert resolve_env_value("NVIDIA_NIM_API_KEY", env_files=files) == "nvapi-from-fcc"
    assert resolve_env_value("GEMINI_API_KEY", explicit="cli-key", env_files=files) == "cli-key"

    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    assert resolve_env_value("GEMINI_API_KEY", env_files=files) == "env-key"

    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("CACHEALIGN_DISABLE_DOTENV", "1")
    assert resolve_env_value("GEMINI_API_KEY", env_files=files) is None


def test_load_user_env_populates_missing_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    primary = tmp_path / ".env"
    primary.write_text("GEMINI_API_KEY=dot-gem\nGROQ_API_KEY=dot-groq\n", encoding="utf-8")

    monkeypatch.delenv("CACHEALIGN_DISABLE_DOTENV", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "already-set")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    loaded = load_user_env(env_files=(primary,))
    assert loaded == ["GROQ_API_KEY"]
    assert resolve_env_value("GEMINI_API_KEY", env_files=(primary,)) == "already-set"
    assert resolve_env_value("GROQ_API_KEY", env_files=(primary,)) == "dot-groq"


def test_resolve_provider_api_key_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dotfile = tmp_path / ".env"
    dotfile.write_text(
        "NVIDIA_NIM_API_KEY=nvapi-abc\nOPENROUTER_API_KEY=sk-or-xyz\n", encoding="utf-8"
    )
    for k in (
        "NVIDIA_NIM_API_KEY",
        "NVIDIA_API_KEY",
        "OPENROUTER_API_KEY",
        "CACHEALIGN_DISABLE_DOTENV",
    ):
        monkeypatch.delenv(k, raising=False)

    prov, key = resolve_provider_api_key("nvidia", env_files=(dotfile,))
    assert (prov, key) == ("nvidia_nim", "nvapi-abc")

    prov2, key2 = resolve_provider_api_key(None, explicit="sk-or-explicit", env_files=(dotfile,))
    assert (prov2, key2) == ("openrouter", "sk-or-explicit")

    prov3, key3 = resolve_provider_api_key(None, env_files=(dotfile,))
    assert (prov3, key3) == ("nvidia_nim", "nvapi-abc")


def test_send_probe_request_gemini_format():
    mock_body = {
        "usageMetadata": {
            "promptTokenCount": 5120,
            "cachedContentTokenCount": 4096,
        }
    }
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.read.return_value = json.dumps(mock_body).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        res = send_probe_request(
            base_url="https://generativelanguage.googleapis.com",
            api_key="gem-secret-test",
            api_format="gemini",
            model="gemini-4-hydrogen",
            prefix_text="synthetic prefix",
        )
    assert res["status"] == 200
    req = mock_open.call_args[0][0]
    assert req.full_url == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"
    )
    assert "?key=" not in req.full_url
    header_map = {k.lower(): v for k, v in req.header_items()}
    assert header_map["x-goog-api-key"] == "gem-secret-test"


def test_observatory_free_tier_matrix_and_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ids = {entry["provider_id"]: entry for entry in PROVIDER_MATRIX}
    assert "groq" in ids
    assert ids["groq"]["model"] == "openai/gpt-oss-20b"
    assert "gemini" in ids
    assert ids["gemini"]["tokens"] >= 4096
    assert "openrouter_free" in ids
    assert ids["openrouter_free"]["model"] == "openrouter/free"

    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=groq-from-home\n", encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("CACHEALIGN_DISABLE_DOTENV", raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))

    assert resolve_api_key(["GROQ_API_KEY"]) == "groq-from-home"
