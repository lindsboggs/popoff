"""Shared fakes for the compositor boundary (Hyprland IPC). Nothing here mocks PopOff's own modules."""
from __future__ import annotations

import dataclasses
import re

import pytest

from popoff.core.types import Client, GPoint, GRect
from popoff.hypr.geometry import Layout
from popoff.hypr.ipc import _monitor

# Multi-monitor L-shaped hyprctl monitors -j layout (trimmed to the fields PopOff reads)
SAMPLE_MONITORS = [
    {"name": "DP-1", "x": 6560, "y": 0, "width": 2560, "height": 1440, "scale": 1.0, "transform": 1},
    {"name": "DP-2", "x": 5120, "y": 0, "width": 2560, "height": 1440, "scale": 1.0, "transform": 1},
    {"name": "DP-3", "x": 0, "y": 600, "width": 5120, "height": 1440, "scale": 1.0, "transform": 0,
     "focused": True},
]


@pytest.fixture
def layout() -> Layout:
    return Layout(tuple(_monitor(m) for m in SAMPLE_MONITORS))


class FakeHypr:
    """Stand-in for the compositor: cursor moves clamp into the nearest monitor like Hyprland's do."""

    def __init__(self, layout: Layout, clients: list[Client] | None = None) -> None:
        self.layout = layout
        self._clients = clients or []
        self._cursor = GPoint(100, 700)
        self.moves: list[GPoint] = []

    def monitors(self):  # noqa: ANN201
        mons = list(self.layout.monitors)
        foc = getattr(self, "_focused_mon", "")
        ws = getattr(self, "_workspace", "")
        if not foc and not ws:
            return mons
        out = []
        for m in mons:
            focused = (m.name == foc) if foc else m.focused
            out.append(dataclasses.replace(m, focused=focused,
                                           active_workspace=ws if (focused and ws) else m.active_workspace))
        return out

    def clients(self) -> list[Client]:
        return list(self._clients)

    def cursor(self) -> GPoint:
        return self._cursor

    def move_cursor(self, p: GPoint) -> float:
        self.moves.append(p)
        if self.layout.is_legal(p):
            self._cursor = p
        else:  # Hyprland clamps a move into a dead zone onto the nearest monitor edge
            m = min(self.layout.monitors, key=lambda m: abs(m.rect.center.x - p.x) + abs(m.rect.center.y - p.y))
            self._cursor = GPoint(min(max(p.x, m.rect.x), m.rect.x2 - 1), min(max(p.y, m.rect.y), m.rect.y2 - 1))
        return 0.1

    def human_moves_to(self, p: GPoint) -> None:
        self._cursor = p

    # dispatcher side (Tier 0 focus/workspace): Hyprland warps the cursor to the newly focused window
    lua_mode = True
    on_dispatch = None

    def dispatch(self, arg: str) -> None:
        self.dispatched = getattr(self, "dispatched", []) + [arg]
        self._cursor = GPoint(self._cursor.x + 400, self._cursor.y)  # focus-change warp
        self._apply(arg)
        if self.on_dispatch is not None:
            self.on_dispatch(arg)

    def _apply(self, arg: str) -> None:
        """What the real compositor does with the Tier-0 dispatchers PopOff sends (so post-action verification sees
        the same state change it would see on Hyprland)."""
        if m := re.search(r'focus\(\{ window = "address:(\w+)" \}\)|^focuswindow address:(\w+)$', arg):
            addr = m.group(1) or m.group(2)
            hit = [c for c in self._clients if c.address == addr]
            if hit:
                self._clients = hit + [c for c in self._clients if c.address != addr]
        elif m := re.search(r'focus\(\{ workspace = "([^"]+)" \}\)|^workspace (\S+)$', arg):
            self._workspace = m.group(1) or m.group(2)
        elif m := re.search(r'focus\(\{ monitor = "([^"]+)" \}\)|^focusmonitor (\S+)$', arg):
            self._focused_mon = m.group(1) or m.group(2)
        elif m := re.search(r'window\.move\(\{ monitor = "([^"]+)", window = "address:(\w+)" \}\)', arg):
            mon = next((x for x in self.layout.monitors if x.name == m.group(1)), None)
            if mon is not None:
                self._clients = [dataclasses.replace(c, rect=GRect(mon.rect.x + 10, mon.rect.y + 10, c.rect.w, c.rect.h))
                                 if c.address == m.group(2) else c for c in self._clients]
        elif m := re.search(r'window\.move\(\{ workspace = "([^"]+)", follow = \w+, window = "address:(\w+)" \}\)', arg):
            self._clients = [dataclasses.replace(c, workspace=m.group(1)) if c.address == m.group(2) else c
                             for c in self._clients]
        elif m := re.search(r'window\.resize\(\{ x = (-?\d+), y = (-?\d+), relative = true'
                            r'(?:, window = "address:(\w+)")? \}\)', arg):
            # Hyprland resizes silently (no socket2 event); a tiled window at its limit doesn't change at all
            dx, dy, addr = int(m.group(1)), int(m.group(2)), m.group(3)
            if not getattr(self, "resize_locked", False):
                tgt = addr or (self._clients[0].address if self._clients else "")
                self._clients = [dataclasses.replace(c, rect=GRect(c.rect.x, c.rect.y, c.rect.w + dx, c.rect.h + dy))
                                 if c.address == tgt else c for c in self._clients]

    def active_client(self):  # noqa: ANN201
        return self._clients[0] if self._clients else None


WIN = Client("0xabc", 42, "google-chrome", "Account settings", GRect(5134, 14, 1412, 2532), "2", 1, False, 0)


@pytest.fixture
def hypr(layout: Layout) -> FakeHypr:
    return FakeHypr(layout, [WIN])
