"""Nested-session input backend: Wayland virtual pointer + virtual keyboard on the *nested* compositor socket.

Refuses the host session (the bench must never inject into the host desktop through Wayland either).
"""
from __future__ import annotations

from ...core.session import Session
from ...core.types import GPoint
from ...hypr.ipc import HyprIPC
from ...wayland.wire import VirtualKeyboard, VirtualPointer, WaylandClient, us_keymap

AXIS_VERTICAL, AXIS_HORIZONTAL = 0, 1


class VirtualRefused(RuntimeError):
    pass


class VirtualBackend:
    name = "virtual"

    def __init__(self, session: Session, ipc: HyprIPC) -> None:
        if session.is_host:
            raise VirtualRefused("virtual backend is for isolated nested sessions only")
        self.ipc = ipc
        self.client = WaylandClient.from_env(session.env)
        self.pointer = VirtualPointer(self.client)
        self.keyboard = VirtualKeyboard(self.client, us_keymap())

    def move(self, p: GPoint) -> None:
        self.ipc.move_cursor(p)

    def button(self, code: int, down: bool) -> None:
        self.pointer.button(code, down)

    def key(self, code: int, down: bool) -> None:
        self.keyboard.key(code, down)

    def wheel(self, dy: int, dx: int = 0) -> None:
        if dy:
            self.pointer.axis(AXIS_VERTICAL, 15.0 * dy)
        if dx:
            self.pointer.axis(AXIS_HORIZONTAL, 15.0 * dx)

    def sync(self) -> None:
        self.client.roundtrip()

    def close(self) -> None:
        self.client.close()


class RecordingBackend:
    """Test double for the kernel/compositor boundary: records every primitive emitted."""

    name = "recording"

    def __init__(self, ipc: HyprIPC | None = None) -> None:
        self.ipc = ipc
        self.log: list[tuple] = []
        self.cursor = GPoint(0, 0)

    def move(self, p: GPoint) -> None:
        self.log.append(("move", p.x, p.y))
        if self.ipc is not None:
            self.ipc.move_cursor(p)
        self.cursor = p

    def button(self, code: int, down: bool) -> None:
        self.log.append(("button", code, down))

    def key(self, code: int, down: bool) -> None:
        self.log.append(("key", code, down))

    def wheel(self, dy: int, dx: int = 0) -> None:
        self.log.append(("wheel", dy, dx))

    def sync(self) -> None:
        pass

    def close(self) -> None:
        self.log.append(("close",))
