"""Typed engine events: the Slice 2 HUD and voice layer subscribe here (in-process or via control.sock)."""
from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

# idle: no voice session (Slice 1 / bench). The daemon's rest states are muted / listening; the brain adds
# thinking / confirm while it plans or waits for a spoken "yes".
EngineState = Literal["idle", "muted", "listening", "thinking", "acting", "confirm", "paused_by_human"]


@dataclass
class EngineEvent:
    # Slice 2 adds: partial (live transcript), heard (final transcript), action (HUD verb phrase), confirm /
    # confirm_done (destructive gate), say (silent text card), metrics (turn latency + spend), hud (suppression:
    # hide/show requests the HUD process acks over control.sock)
    kind: Literal["state", "target", "step_started", "step_done", "cancelled", "takeover", "log", "partial", "heard",
                  "action", "confirm", "confirm_done", "say", "metrics", "hud"]
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class EventBus:
    """Fan-out to any number of subscribers; slow subscribers drop the oldest events instead of blocking the engine.

    ``publish`` may be called from any thread (the takeover watcher, ``asyncio.to_thread`` workers): each queue is
    fed on its own subscriber's event loop via ``call_soon_threadsafe`` (asyncio queues are not thread-safe)."""

    def __init__(self, maxsize: int = 256) -> None:
        self._subs: dict[asyncio.Queue[EngineEvent], asyncio.AbstractEventLoop] = {}
        self._maxsize = maxsize
        self.history: list[EngineEvent] = []
        self._lock = threading.Lock()  # publish runs on background threads while (un)subscribe mutate _subs

    @staticmethod
    def _put(q: asyncio.Queue[EngineEvent], ev: EngineEvent) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        q.put_nowait(ev)

    def publish(self, ev: EngineEvent) -> None:
        """Never raises: a subscriber whose loop has closed is dropped, the rest still get the event."""
        with self._lock:
            self.history.append(ev)
            del self.history[:-500]
            subs = list(self._subs.items())
        try:
            here = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        dead = []
        for q, loop in subs:
            try:
                if loop is here:
                    self._put(q, ev)
                else:
                    loop.call_soon_threadsafe(self._put, q, ev)  # raises RuntimeError once the loop is closed
            except RuntimeError:
                dead.append(q)
        if dead:
            with self._lock:
                for q in dead:
                    self._subs.pop(q, None)

    def emit(self, kind: str, **data: Any) -> None:
        self.publish(EngineEvent(kind, data))  # type: ignore[arg-type]

    def subscribe(self) -> asyncio.Queue[EngineEvent]:
        """Call from the subscriber's running event loop."""
        q: asyncio.Queue[EngineEvent] = asyncio.Queue(self._maxsize)
        loop = asyncio.get_running_loop()
        with self._lock:
            self._subs[q] = loop
        return q

    def unsubscribe(self, q: asyncio.Queue[EngineEvent]) -> None:
        with self._lock:
            self._subs.pop(q, None)
