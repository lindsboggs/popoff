"""Persistent user settings (``~/.config/popoff/config.json``) and custom instructions (``instructions.md``).

* ``action_speed``: ``deliberate`` / ``balanced`` (default) / ``fast`` — the *physical* pointer / click / drag /
  typing cadence of the ``Actuator``, independent of which model plans the steps.
* ``planner``: ``terra-priority`` (default, Terra Fast) / ``terra`` / ``haiku`` — the fast planner model (switched strictly
  via the HUD toggle, CLI ``popoff ctl planner``, or this file; never by voice).
* ``instructions.md``: the user's standing custom instructions, injected into every
  planner call as a separate cached system block; read with a hard size cap and re-read only when the file changes.

Nothing here touches the network or the desktop. Writes are atomic (temp file + rename) and keep unknown keys, so an
older daemon never drops a setting a newer one wrote.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ACTION_SPEEDS = ("deliberate", "balanced", "fast")
DEFAULT_SPEED = "balanced"
PLANNERS = ("haiku", "terra", "terra-priority")
DEFAULT_PLANNER = "terra-priority"
PLANNER_LABELS = {
    "haiku": "Haiku",
    "terra": "Terra",
    "terra-priority": "Terra Fast",
}
_PLANNER_ALIASES = {
    "haiku": "haiku",
    "terra": "terra",
    "terra-priority": "terra-priority",
    "terra_priority": "terra-priority",
}
INSTRUCTIONS_MAX_CHARS = 4000  # bounded: instructions ride on every planner call
_SPEED_ALIASES = {
    "deliberate": "deliberate", "slow": "deliberate", "slower": "deliberate", "careful": "deliberate",
    "carefully": "deliberate", "relaxed": "deliberate",
    "balanced": "balanced", "normal": "balanced", "default": "balanced", "medium": "balanced", "regular": "balanced",
    "fast": "fast", "faster": "fast", "quick": "fast", "quicker": "fast", "rapid": "fast", "speedy": "fast",
}


def config_dir(home: Path | None = None) -> Path:
    """``$XDG_CONFIG_HOME/popoff`` (default ``~/.config/popoff``)."""
    if home is not None:
        return home / ".config" / "popoff"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else Path.home() / ".config") / "popoff"


def normalize_speed(value: Any) -> str | None:
    """``"Fast"`` / ``"slow"`` / ``"normal"`` -> a member of ``ACTION_SPEEDS`` (None if it names no speed)."""
    if not isinstance(value, str):
        return None
    return _SPEED_ALIASES.get(value.strip().lower())


def step_speed(current: str, direction: int) -> str:
    """One notch faster (``direction > 0``) or slower, clamped at the ends."""
    cur = normalize_speed(current) or DEFAULT_SPEED
    i = ACTION_SPEEDS.index(cur) + (1 if direction > 0 else -1)
    return ACTION_SPEEDS[max(0, min(len(ACTION_SPEEDS) - 1, i))]


def normalize_planner(value: Any) -> str | None:
    """Normalize a planner setting into ``PLANNERS`` (None if unknown or forbidden, e.g. ultra-fast)."""
    if not isinstance(value, str):
        return None
    return _PLANNER_ALIASES.get(value.strip().lower())


def next_planner(current: str) -> str:
    """Cycle ``haiku`` -> ``terra`` -> ``terra-priority`` -> ``haiku``."""
    cur = normalize_planner(current) or DEFAULT_PLANNER
    return PLANNERS[(PLANNERS.index(cur) + 1) % len(PLANNERS)]


@dataclass
class Settings:
    action_speed: str = DEFAULT_SPEED
    planner: str = DEFAULT_PLANNER

    def to_dict(self) -> dict[str, Any]:
        return {"action_speed": self.action_speed, "planner": self.planner}


class SettingsStore:
    """Load / save ``config.json``. A missing, unreadable or malformed file yields defaults (never raises)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or config_dir() / "config.json"

    def _raw(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def configured_planner(self) -> str | None:
        """Explicit valid ``planner`` saved in ``config.json`` (None if file/key absent or invalid)."""
        return normalize_planner(self._raw().get("planner"))

    def load(self) -> Settings:
        raw = self._raw()
        return Settings(
            action_speed=normalize_speed(raw.get("action_speed")) or DEFAULT_SPEED,
            planner=normalize_planner(raw.get("planner")) or DEFAULT_PLANNER,
        )

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".config-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=1, sort_keys=True)
                f.write("\n")
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def save(self, settings: Settings) -> None:
        data = self._raw()  # keep keys this version doesn't know
        data.update(settings.to_dict())
        self._write(data)

    def set_speed(self, speed: str) -> Settings:
        mode = normalize_speed(speed)
        if mode is None:
            raise ValueError(f"unknown action speed {speed!r} (deliberate|balanced|fast)")
        data = self._raw()
        data["action_speed"] = mode
        self._write(data)
        return self.load()

    def set_planner(self, planner: str) -> Settings:
        mode = normalize_planner(planner)
        if mode is None:
            raise ValueError(f"unknown planner {planner!r} ({'|'.join(PLANNERS)})")
        data = self._raw()
        data["planner"] = mode
        self._write(data)
        return self.load()


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def read_instructions(path: Path, max_chars: int = INSTRUCTIONS_MAX_CHARS) -> str:
    """The custom instructions text, stripped of control characters and capped at ``max_chars`` ("" if absent)."""
    try:
        with open(path, "rb") as f:
            raw = f.read(max_chars * 4 + 4)  # utf-8: at most 4 bytes a char; never slurp a huge file
    except OSError:
        return ""
    text = _CTRL.sub("", raw.decode("utf-8", errors="replace")).strip()
    if len(text) > max_chars:
        cut = text[:max_chars]
        nl = cut.rfind("\n")
        text = (cut[:nl] if nl >= max_chars // 2 else cut).rstrip() + "\n[…truncated]"
    return text


class InstructionsFile:
    """``get()`` returns the current instructions, re-reading the file only when its mtime / size change."""

    def __init__(self, path: Path | None = None, max_chars: int = INSTRUCTIONS_MAX_CHARS) -> None:
        self.path = path or config_dir() / "instructions.md"
        self.max_chars = max_chars
        self._sig: tuple[float, int] | None = None
        self._text = ""

    def get(self) -> str:
        try:
            st = self.path.stat()
            sig: tuple[float, int] | None = (st.st_mtime, st.st_size)
        except OSError:
            sig = None
        if sig != self._sig:
            self._sig = sig
            self._text = read_instructions(self.path, self.max_chars) if sig is not None else ""
        return self._text
