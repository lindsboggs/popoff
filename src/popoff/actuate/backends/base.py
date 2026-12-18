from __future__ import annotations

from typing import Protocol

from ...core.types import GPoint


class InputBackend(Protocol):
    """Raw input primitives. The ``Actuator`` owns every safety invariant; backends just emit."""

    name: str

    def move(self, p: GPoint) -> None: ...  # absolute logical positioning (Hyprland cursor.move)

    def button(self, code: int, down: bool) -> None: ...

    def key(self, code: int, down: bool) -> None: ...

    def wheel(self, dy: int, dx: int = 0) -> None: ...

    def sync(self) -> None: ...  # make sure everything emitted so far reached the compositor

    def close(self) -> None: ...
