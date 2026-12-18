"""Hyprland request socket (``.socket.sock``): one request per connection, sub-millisecond.

Hyprland 0.56 with a Lua config (``hyprland.lua``) rejects legacy ``dispatch movecursor X Y``; the
dispatcher is ``hl.dsp.cursor.move({ x = X, y = Y })``. ``lua_mode`` is detected once with a harmless ``eval``.
"""
from __future__ import annotations

import json
import socket
import time
from typing import Any

from ..core.session import Session
from ..core.types import Client, GPoint, GRect, Monitor


class HyprError(RuntimeError):
    pass


def lua_str(value: str) -> str:
    """Safely quote a string literal for Hyprland Lua dispatch calls."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "").replace("\r", "")
    return f'"{escaped}"'


def _monitor(m: dict[str, Any]) -> Monitor:
    scale = float(m.get("scale") or 1.0)
    if scale <= 0.0:
        scale = 1.0
    w, h = int(m["width"]), int(m["height"])
    if int(m.get("transform", 0)) % 2 == 1:  # 90/270 (and flipped variants): logical size swaps
        w, h = h, w
    aw = m.get("activeWorkspace") or {}
    ws = str(aw.get("name") or aw.get("id") or "")
    lw = max(1, int(round(w / scale)))
    lh = max(1, int(round(h / scale)))
    return Monitor(m["name"], GRect(int(m["x"]), int(m["y"]), lw, lh),
                   int(m.get("transform", 0)), scale, bool(m.get("focused")), ws)


def _client(c: dict[str, Any]) -> Client:
    raw_fs = c.get("fullscreen", 0)
    if isinstance(raw_fs, bool):
        fs_mode = 2 if raw_fs else 0
    else:
        try:
            fs_mode = int(raw_fs or 0)
        except (TypeError, ValueError):
            fs_mode = 0
    return Client(c["address"], int(c.get("pid", 0)), c.get("class", ""), c.get("title", ""),
                  GRect(int(c["at"][0]), int(c["at"][1]), int(c["size"][0]), int(c["size"][1])),
                  str((c.get("workspace") or {}).get("name", "")), int(c.get("monitor", -1)),
                  bool(c.get("xwayland")), int(c.get("focusHistoryID", 99)), bool(c.get("floating")),
                  bool(fs_mode & 2), bool(c.get("pinned")), fs_mode)


class HyprIPC:
    def __init__(self, session: Session, timeout: float = 1.0) -> None:
        self.session = session
        self.path = str(session.hypr_dir / ".socket.sock")
        self.timeout = timeout
        self._lua: bool | None = None

    def raw(self, cmd: str) -> str:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        try:
            s.connect(self.path)
            s.sendall(cmd.encode())
            chunks = []
            while True:
                b = s.recv(65536)
                if not b:
                    break
                chunks.append(b)
        except OSError as e:
            raise HyprError(f"hyprland ipc {cmd.split()[0]!r} failed: {e}") from e
        finally:
            s.close()
        return b"".join(chunks).decode(errors="replace")

    def json(self, what: str) -> Any:
        out = self.raw(f"j/{what}")
        try:
            return json.loads(out)
        except json.JSONDecodeError as e:
            raise HyprError(f"hyprland ipc {what!r}: non-JSON reply {out[:120]!r}") from e

    # ── queries ──
    def monitors(self) -> list[Monitor]:
        return [_monitor(m) for m in self.json("monitors")]

    def clients(self) -> list[Client]:
        return [_client(c) for c in self.json("clients") if c.get("mapped", True) and not c.get("hidden", False)]

    def active_client(self) -> Client | None:
        c = self.json("activewindow")
        return _client(c) if c and c.get("address") else None

    def layers(self) -> list[Any]:
        """Mapped layer surfaces (launcher, bar, dock, notifications, ...): ``hypr.layers.Layer`` list."""
        from .layers import parse_layers
        return parse_layers(self.json("layers"))

    def cursor(self) -> GPoint:
        c = self.json("cursorpos")
        return GPoint(int(c["x"]), int(c["y"]))

    def option(self, name: str) -> Any:
        return self.json(f"getoption {name}")

    @property
    def lua_mode(self) -> bool:
        if self._lua is None:
            out = self.raw("eval return 1").strip()
            self._lua = not out.lower().startswith(("unknown", "error", "invalid"))
        return self._lua

    # ── commands ──
    def dispatch(self, arg: str) -> None:
        out = self.raw(f"dispatch {arg}").strip()
        if out != "ok":
            raise HyprError(f"dispatch {arg!r} -> {out[:200]!r}")

    def move_cursor(self, p: GPoint) -> float:
        t = time.perf_counter()
        if self.lua_mode:
            self.dispatch(f"hl.dsp.cursor.move({{ x = {int(p.x)}, y = {int(p.y)} }})")
        else:
            self.dispatch(f"movecursor {int(p.x)} {int(p.y)}")
        return (time.perf_counter() - t) * 1000
