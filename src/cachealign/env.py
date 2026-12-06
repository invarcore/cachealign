# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: MIT

"""Stdlib-only API key resolution across process env, ~/.env, and ~/.fcc/.env."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

PROVIDER_KEY_ENV_MAP: dict[str, tuple[str, ...]] = {
    "nvidia": ("NVIDIA_NIM_API_KEY", "NVIDIA_API_KEY"),
    "nvidia_nim": ("NVIDIA_NIM_API_KEY", "NVIDIA_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
    "openrouter_free": ("OPENROUTER_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "groq": ("GROQ_API_KEY",),
    "bedrock": ("AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_API_KEY"),
    "opencode": ("OPENCODE_API_KEY",),
}

DEFAULT_PROVIDER_ORDER: tuple[str, ...] = (
    "nvidia_nim",
    "openrouter",
    "anthropic",
    "openai",
    "gemini",
    "groq",
)


def _dotenv_enabled() -> bool:
    flag = os.environ.get("CACHEALIGN_DISABLE_DOTENV", "").strip().lower()
    return flag not in {"1", "true", "yes"}


def default_env_files() -> tuple[Path, ...]:
    """Return user dotfile lookup paths in priority order."""
    override = os.environ.get("CACHEALIGN_ENV_FILES", "").strip()
    if override:
        return tuple(Path(p).expanduser() for p in override.split(os.pathsep) if p.strip())
    home = Path.home()
    return (home / ".env", home / ".fcc" / ".env")


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a UTF-8 dotenv file without mutating os.environ."""
    if not path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1].strip()
        if key and value:
            parsed[key] = value
    return parsed


def resolve_env_value(
    *names: str,
    explicit: str | None = None,
    env_files: Sequence[Path] | None = None,
) -> str | None:
    """Resolve the first non-empty credential across explicit arg, os.environ, and user dotfiles."""
    if explicit and explicit.strip():
        return explicit.strip()
    for name in names:
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()
    if not _dotenv_enabled():
        return None
    files = tuple(env_files) if env_files is not None else default_env_files()
    for env_path in files:
        mapping = parse_env_file(env_path)
        for name in names:
            val = mapping.get(name)
            if val and val.strip():
                return val.strip()
    return None


def load_user_env(
    *names: str,
    env_files: Sequence[Path] | None = None,
    overwrite: bool = False,
) -> list[str]:
    """Populate missing env vars from ~/.env and ~/.fcc/.env; returns loaded variable names only."""
    if not _dotenv_enabled():
        return []
    wanted = set(names) if names else None
    loaded: list[str] = []
    files = tuple(env_files) if env_files is not None else default_env_files()
    merged: dict[str, str] = {}
    for env_path in files:
        for key, value in parse_env_file(env_path).items():
            merged.setdefault(key, value)
    for key, value in merged.items():
        if wanted is not None and key not in wanted:
            continue
        if overwrite or not os.environ.get(key, "").strip():
            os.environ[key] = value
            loaded.append(key)
    return loaded


def resolve_provider_api_key(
    provider: str | None = None,
    *,
    explicit: str | None = None,
    env_files: Sequence[Path] | None = None,
) -> tuple[str | None, str | None]:
    """Resolve (provider, api_key) cleanly from os.environ and user dotfiles."""
    norm = provider.strip().lower() if provider else None
    if explicit and explicit.strip():
        inferred = norm
        if not inferred:
            val = explicit.strip()
            if val.startswith("nvapi-"):
                inferred = "nvidia_nim"
            elif "sk-or-" in val:
                inferred = "openrouter"
            else:
                inferred = "anthropic"
        return inferred, explicit.strip()

    if norm:
        env_names = PROVIDER_KEY_ENV_MAP.get(norm, ())
        if not env_names:
            return norm, None
        return ("nvidia_nim" if norm == "nvidia" else norm), resolve_env_value(
            *env_names, env_files=env_files
        )

    for candidate in DEFAULT_PROVIDER_ORDER:
        key = resolve_env_value(*PROVIDER_KEY_ENV_MAP[candidate], env_files=env_files)
        if key:
            return candidate, key
    return None, None
