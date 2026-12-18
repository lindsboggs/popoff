"""Hard session spend cap. Every paid call reserves its worst case first; nothing runs that could cross the cap."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class SpendMeter:
    cap_usd: float
    spent: float = 0.0
    by_source: dict[str, float] = field(default_factory=dict)
    _reserved: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def remaining(self) -> float:
        return self.cap_usd - self.spent - self._reserved

    @property
    def exhausted(self) -> bool:
        return self.spent >= self.cap_usd

    def reserve(self, worst_usd: float, what: str = "") -> float:
        with self._lock:
            if self.spent + self._reserved + worst_usd > self.cap_usd:
                raise BudgetExceeded(f"session spend cap ${self.cap_usd:.2f} reached (spent ${self.spent:.4f}"
                                     f"{', next: ' + what if what else ''})")
            self._reserved += worst_usd
            return worst_usd

    def settle(self, reserved: float, actual_usd: float, source: str) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - reserved)
            self._charge(actual_usd, source)

    def charge(self, usd: float, source: str) -> None:
        """Unreserved spend (STT audio that was already spoken): counted, may push the meter over the cap."""
        with self._lock:
            self._charge(usd, source)

    def _charge(self, usd: float, source: str) -> None:
        self.spent += max(0.0, usd)
        self.by_source[source] = self.by_source.get(source, 0.0) + max(0.0, usd)


class Tab:
    """One reservation for a unit of work whose paid calls can outlive it: a cancelled engine step's model call keeps
    running in its worker thread and is still billed. Each paid call reports what it actually cost when it really
    finishes (``begin`` / ``done``); ``close`` ends the work. The reservation is released once the tab is closed *and*
    no paid call is still in flight, so the cap stays protected until the money is known, and the meter (the HUD
    spend chip) shows only real spend instead of the flat worst case."""

    def __init__(self, meter: SpendMeter, reserved: float, source: str) -> None:
        self.meter = meter
        self.reserved = reserved
        self.source = source
        self.inflight = 0
        self.closed = False
        self.released = False
        self.charged = 0.0

    def begin(self) -> None:
        with self.meter._lock:
            self.inflight += 1

    def try_begin(self) -> bool:
        """Atomically start a paid call only if the tab has not already been closed."""
        with self.meter._lock:
            if self.closed:
                return False
            self.inflight += 1
            return True

    def done(self, usd: float | None) -> None:
        """A paid call finished. ``None``: billed but the amount is unknown (charged at the reservation)."""
        with self.meter._lock:
            self.inflight = max(0, self.inflight - 1)
            amount = self.reserved if usd is None else usd
            self.charged += max(0.0, amount)
            self.meter._charge(amount, self.source)
            self._maybe_release()

    def close(self) -> None:
        with self.meter._lock:
            self.closed = True
            self._maybe_release()

    def _maybe_release(self) -> None:
        if self.closed and self.inflight == 0 and not self.released:
            self.released = True
            self.meter._reserved = max(0.0, self.meter._reserved - self.reserved)


def open_tab(meter: SpendMeter, worst_usd: float, source: str) -> Tab:
    """Reserve ``worst_usd`` (raises ``BudgetExceeded``) and return the tab that settles it."""
    return Tab(meter, meter.reserve(worst_usd, source), source)
