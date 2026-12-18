"""Which desktop session the engine drives. Every subprocess and socket path comes from here, never from a
stray ``os.environ`` read, so a nested bench session can never leak onto the host and vice versa."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Variables a child process may inherit from the session env (everything else, notably API keys, is dropped).
PASS_VARS = ("HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "XDG_RUNTIME_DIR", "WAYLAND_DISPLAY",
             "HYPRLAND_INSTANCE_SIGNATURE", "DBUS_SESSION_BUS_ADDRESS", "XDG_CACHE_HOME", "XDG_STATE_HOME",
             "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_DATA_DIRS", "XDG_CURRENT_DESKTOP", "GNOME_ACCESSIBILITY",
             "QT_LINUX_ACCESSIBILITY_ALWAYS_ON", "QT_ACCESSIBILITY", "ACCESSIBILITY_ENABLED", "GDK_BACKEND",
             "QT_QPA_PLATFORM", "AT_SPI_BUS_ADDRESS", "DISPLAY", "XCURSOR_SIZE", "XCURSOR_THEME",
             "POPOFF_AUDIO_FILTER")


@dataclass
class Session:
    env: dict[str, str]
    is_host: bool
    label: str = "host"
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def runtime_dir(self) -> Path:
        return Path(self.env["XDG_RUNTIME_DIR"])

    @property
    def signature(self) -> str:
        return self.env["HYPRLAND_INSTANCE_SIGNATURE"]

    @property
    def hypr_dir(self) -> Path:
        return self.runtime_dir / "hypr" / self.signature

    def child_env(self, **overrides: str) -> dict[str, str]:
        out = {k: v for k, v in self.env.items() if k in PASS_VARS}
        out.update(overrides)
        return out

    @classmethod
    def host(cls) -> Session:
        env = dict(os.environ)
        uid = os.getuid()
        rt = env.get("XDG_RUNTIME_DIR", f"/run/user/{uid}")
        is_host = rt == f"/run/user/{uid}" and bool(env.get("HYPRLAND_INSTANCE_SIGNATURE"))
        return cls(env=env, is_host=is_host, label="host")


def host_signature() -> str | None:
    """The Hyprland instance signature of the *host* session (from the real runtime dir), or None."""
    hypr = Path(f"/run/user/{os.getuid()}/hypr")
    try:
        sigs = sorted((p for p in hypr.iterdir() if (p / ".socket.sock").exists()), key=lambda p: p.stat().st_mtime)
    except OSError:
        return None
    return sigs[-1].name if sigs else None
