"""Monotonic epoch clock: cancel() bumps the epoch *first*, so every in-flight action becomes stale at once."""
from __future__ import annotations

import threading


class StaleEpoch(Exception):
    """Raised when an action's epoch is no longer current (it was cancelled)."""


class EpochClock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._epoch = 1
        self.last_reason = ""

    @property
    def current(self) -> int:
        return self._epoch

    def bump(self, reason: str = "") -> int:
        with self._lock:
            self._epoch += 1
            self.last_reason = reason
            return self._epoch

    def check(self, epoch: int) -> None:
        if epoch != self._epoch:
            raise StaleEpoch(f"epoch {epoch} is stale (current {self._epoch}: {self.last_reason or 'cancelled'})")

    def is_current(self, epoch: int) -> bool:
        return epoch == self._epoch
