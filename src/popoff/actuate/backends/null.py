"""Input disabled: the daemon on the host *without* ``--live-host`` perceives, plans and highlights, but every
primitive raises before anything is emitted (and the brain refuses Tier 0 fast paths in this mode too)."""
from __future__ import annotations

from ...core.types import GPoint


class InputDisabled(RuntimeError):
    pass


class NullBackend:
    name = "null"

    def move(self, p: GPoint) -> None:
        raise InputDisabled("input disabled (start the daemon with --live-host to act)")

    def button(self, code: int, down: bool) -> None:
        if down:
            raise InputDisabled("input disabled")

    def key(self, code: int, down: bool) -> None:
        if down:
            raise InputDisabled("input disabled")

    def wheel(self, dy: int, dx: int = 0) -> None:
        raise InputDisabled("input disabled")

    def sync(self) -> None:
        return None

    def close(self) -> None:
        return None
