"""Read-only API key loading + redaction. Nothing here writes a file, keyring entry or environment variable.

Sources (first hit wins):
* Environment variables (when ``KeyStore()`` uses the default host home):
  - google:    ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``
  - anthropic: ``ANTHROPIC_API_KEY`` or ``ANTHROPIC_API_PROVIDER_KEY``
  - openai:    ``OPENAI_API_KEY``
  - explabs:   ``EXPLABS_API_KEY``
* User dotenv file: ``~/.config/popoff/.env`` (same variable names as above)
* Local fallbacks:
  - google:    ``secret-tool lookup service gemini-api username api-key`` (read-only OS keyring lookup)
  - openai:    ``~/.config/openai/api-key``

Keys are never written back into ``os.environ`` (so child processes do not inherit file/keyring secrets) and every
loaded value is registered for ``redact()``; reports only ever carry the *source label*.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

REDACTED = "[REDACTED]"
_SECRETS: set[str] = set()
_LOCK = threading.Lock()
_PATTERNS = [
    re.compile(r'(?i)("?(?:authorization|x-api-key|x-goog-api-key|api_key|api-key)"?\s*[:=]\s*"?(?:bearer\s+)?)[^\s,"\'}\]]+'),
    re.compile(r"(?i)([?&](?:key|api_key)=)[^&\s\"']+"),
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"\bxai-[A-Za-z0-9_\-]{16,}"),
]


class Secret:
    __slots__ = ("_v", "source")

    def __init__(self, value: str, source: str) -> None:
        self._v = value
        self.source = source
        if len(value) >= 8:
            with _LOCK:
                _SECRETS.add(value)

    def reveal(self) -> str:
        return self._v

    def __repr__(self) -> str:
        return f"Secret({self.source}, {REDACTED})"

    __str__ = __repr__


def redact(text: object) -> str:
    s = str(text)
    with _LOCK:
        vals = sorted(_SECRETS, key=len, reverse=True)
    for v in vals:
        s = s.replace(v, REDACTED)
    for i, p in enumerate(_PATTERNS):
        s = p.sub((lambda m: m.group(1) + REDACTED) if i < 2 else (lambda m: REDACTED), s)
    return s


def loaded_secret_values() -> list[str]:
    """For the secret-leak scan only."""
    with _LOCK:
        return list(_SECRETS)


def _parse_env(text: str, want: set[str]) -> dict[str, str]:
    out = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[7:]
        k, sep, v = line.partition("=")
        k = k.strip()
        if not sep or k not in want:
            continue
        v = v.strip()
        v = v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"" else v.split(" #", 1)[0].strip()
        out[k] = v
    return out


@dataclass(frozen=True)
class KeyStatus:
    provider: str
    present: bool
    source: str


class KeyStore:
    DOTENV = ".config/popoff/.env"
    ENV_VARS: dict[str, tuple[str, ...]] = {
        "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_API_PROVIDER_KEY"),
        "openai": ("OPENAI_API_KEY",),
        "explabs": ("EXPLABS_API_KEY",),
    }

    def __init__(self, home: Path | None = None) -> None:
        self._use_host_sources = home is None
        self.home = home or Path.home()
        self._cache: dict[str, Secret | None] = {}

    def get(self, provider: str) -> Secret | None:
        if provider not in self._cache:
            self._cache[provider] = self._load(provider)
        return self._cache[provider]

    def status(self, providers: tuple[str, ...] = ("google", "anthropic", "openai", "explabs")) -> list[KeyStatus]:
        out = []
        for p in providers:
            s = self.get(p)
            out.append(KeyStatus(p, s is not None, s.source if s else ""))
        return out

    def _from_env_file(self, relpath: str, names: tuple[str, ...], prefix: str) -> Secret | None:
        try:
            env = _parse_env((self.home / relpath).read_text(encoding="utf-8"), set(names))
        except OSError:
            return None
        for n in names:
            v = env.get(n, "").strip()
            if v:
                return Secret(v, f"{prefix}:{n}")
        return None

    def _load(self, provider: str) -> Secret | None:
        names = self.ENV_VARS.get(provider, ())
        # 1. Standard process environment variables (default host KeyStore only; keeps home=tmp_path tests isolated)
        if self._use_host_sources and names:
            for n in names:
                v = os.environ.get(n, "").strip()
                if v:
                    return Secret(v, f"env:{n}")
        # 2. ~/.config/popoff/.env
        if names:
            found = self._from_env_file(self.DOTENV, names, f"file:~/{self.DOTENV}")
            if found is not None:
                return found
        # 3. Local fallbacks
        if provider == "google":
            return self._keyring() if self._use_host_sources else None
        if provider == "openai":
            f = self.home / ".config/openai/api-key"
            try:
                v = f.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            return Secret(v, "file:~/.config/openai/api-key") if v else None
        return None

    @staticmethod
    def _keyring() -> Secret | None:
        # secret-tool talks to the *host* session bus: load keys before switching to a nested session env.
        env = {k: v for k, v in os.environ.items() if k in ("HOME", "PATH", "DBUS_SESSION_BUS_ADDRESS",
                                                             "XDG_RUNTIME_DIR")}
        try:
            r = subprocess.run(["secret-tool", "lookup", "service", "gemini-api", "username", "api-key"],
                               capture_output=True, text=True, timeout=3, env=env, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        v = r.stdout.strip()
        return Secret(v, "keyring:gemini-api") if r.returncode == 0 and v else None
