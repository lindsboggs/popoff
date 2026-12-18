"""Warm active-window observation cache (keeps the active window ready locally for $0).

While PopOff is unmuted, listens to Hyprland ``.socket2`` window/focus/workspace events and refreshes the
active window's woken AT-SPI candidate tree asynchronously off the event loop (so Chrome/Discord/T3 Code
are already awake before the user finishes speaking).

Strict invariants:
* Muted (``stopped``): zero timers, zero background threads running work, zero CPU.
* Invalidated immediately on any ``act()``, window/workspace/monitor/title/geometry event, or TTL expiry.
* Never serves an observation for a different window, rect, title, workspace, or stale ``A11yReader`` ref map.
* Never runs a background AT-SPI walk while ``DesktopEngine`` is mid-step (protecting ``reader._refs``).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..hypr.events import HyprEvent
from .types import Client

INVALIDATE_EVENTS = frozenset({
    "activewindow", "activewindowv2",
    "workspace", "workspacev2",
    "focusedmon", "focusedmonv2",
    "openwindow", "closewindow",
    "movewindow", "movewindowv2",
    "changefloatingmode", "fullscreen", "pin", "minimized",
    "windowtitle", "windowtitlev2",
    "monitoradded", "monitorremoved", "monitoraddedv2", "monitorremovedv2",
})

REFRESH_EVENTS = frozenset({
    "activewindow", "activewindowv2",
    "workspace", "workspacev2",
    "focusedmon", "focusedmonv2",
    "openwindow", "closewindow",
    "movewindow", "movewindowv2",
    "changefloatingmode", "fullscreen",
    "windowtitle", "windowtitlev2",
})


def _same_client(a: Client, b: Client) -> bool:
    return (
        a.address == b.address
        and a.pid == b.pid
        and a.rect == b.rect
        and a.workspace == b.workspace
        and a.title == b.title
        and a.fullscreen == b.fullscreen
        and getattr(a, "fullscreen_mode", 0) == getattr(b, "fullscreen_mode", 0)
        and a.floating == b.floating
    )


@dataclass(frozen=True)
class WarmEntry:
    client: Client
    read_result: Any  # ReadResult
    ts: float  # monotonic completion time
    gen: int
    read_gen: int


class WarmCache:
    """Thread-safe, event-invalidated, TTL-bounded warm AT-SPI observation cache."""

    def __init__(
        self,
        ipc: Any,
        reader: Any,
        *,
        ttl_s: float = 2.0,
        debounce_s: float = 0.08,
        busy_fn: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ipc = ipc
        self.reader = reader
        self.ttl_s = ttl_s
        self.debounce_s = debounce_s
        self._busy_fn = busy_fn
        self._clock = clock

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._enabled = False
        self._closed = False
        self._gen = 0  # invalidation generation (bumped only on invalidate/event/start/stop/close)
        self._refresh_seq = 0  # per-refresh sequence (allows keeping _entry readable while refresh runs)
        self._entry: WarmEntry | None = None
        self._timer: threading.Timer | None = None
        self._inflight = False
        self._inflight_gen = -1
        self._inflight_seq = -1
        self._pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="popoff-warm")

        # Stats for telemetry & tests
        self.hits = 0
        self.misses = 0
        self.refreshes = 0
        self.invalidations = 0
        self._reader_accepts_commit_if = self._detect_commit_if(reader)

    @staticmethod
    def _detect_commit_if(reader: Any) -> bool:
        fn = getattr(reader, "read", None)
        if fn is None:
            return False
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        return "commit_if" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def age_s(self) -> float | None:
        with self._lock:
            if self._entry is None or self._entry.gen != self._gen:
                return None
            return self._clock() - self._entry.ts

    def start(self) -> None:
        """Enable on unmute and kick off an initial warm refresh of the active window."""
        with self._lock:
            if self._closed or self._enabled:
                return
            self._enabled = True
            self._gen += 1
            self._entry = None
        self.trigger_refresh(immediate=True)

    def stop(self) -> None:
        """Disable on mute: cancel pending debounce, clear cache, zero background activity."""
        with self._lock:
            self._enabled = False
            self._gen += 1
            self._entry = None
            t, self._timer = self._timer, None
            self._cond.notify_all()
        if t is not None:
            t.cancel()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._enabled = False
            self._gen += 1
            self._entry = None
            t, self._timer = self._timer, None
            self._cond.notify_all()
        if t is not None:
            t.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def invalidate(self, _reason: str = "") -> int:
        """Immediately invalidate any cached observation (and prevent an in-flight read from landing)."""
        with self._lock:
            self._gen += 1
            self._entry = None
            self.invalidations += 1
            t, self._timer = self._timer, None
            self._cond.notify_all()
            gen = self._gen
        if t is not None:
            t.cancel()
        return gen

    def on_hypr_event(self, ev: HyprEvent) -> None:
        """Socket2 listener (runs on the EventStream thread; no-op when muted)."""
        with self._lock:
            if not self._enabled or self._closed:
                return
            if ev.name not in INVALIDATE_EVENTS:
                return
            self._gen += 1
            self._entry = None
            self.invalidations += 1
            t, self._timer = self._timer, None
            self._cond.notify_all()
            should_refresh = ev.name in REFRESH_EVENTS
            gen = self._gen
        if t is not None:
            t.cancel()
        if should_refresh:
            self._schedule_debounced(gen)

    def _schedule_debounced(self, gen: int) -> None:
        def _fire() -> None:
            with self._lock:
                self._timer = None
                if not self._enabled or self._closed or self._gen != gen:
                    return
            self.trigger_refresh(immediate=True)

        timer = threading.Timer(self.debounce_s, _fire)
        timer.daemon = True
        with self._lock:
            if not self._enabled or self._closed or self._gen != gen:
                return
            old, self._timer = self._timer, timer
        if old is not None:
            old.cancel()
        timer.start()

    def trigger_refresh(self, *, immediate: bool = False, min_stale_s: float = 0.35) -> bool:
        """Coalesced async background refresh. Returns True if a new refresh was queued.

        Keeps any valid ``self._entry`` readable while the background walk runs (so speech-onset refreshes
        never cause spurious cache misses), while ``_can_commit`` ensures ``reader._refs`` is never mutated
        if a foreground step pins refs or an invalidation arrives before the walk completes.
        """
        if self._busy_fn is not None and self._busy_fn():
            return False
        with self._lock:
            if not self._enabled or self._closed:
                return False
            if self._inflight and self._inflight_gen == self._gen:
                return False
            if not immediate and self._entry is not None and self._entry.gen == self._gen:
                if (self._clock() - self._entry.ts) < min_stale_s:
                    return False
            gen = self._gen
            self._refresh_seq += 1
            rseq = self._refresh_seq
            self._inflight = True
            self._inflight_gen = gen
            self._inflight_seq = rseq
            t, self._timer = self._timer, None
        if t is not None:
            t.cancel()
        try:
            self._pool.submit(self._do_refresh, gen, rseq)
            return True
        except RuntimeError:
            with self._lock:
                if self._inflight_seq == rseq:
                    self._inflight = False
                self._cond.notify_all()
            return False

    def seed(self, client: Client, read_result: Any) -> bool:
        """Seed the cache with an already-verified fresh AT-SPI ``ReadResult`` (e.g. post-action settle)."""
        rr_gen = getattr(read_result, "read_gen", 0)
        if rr_gen < 0:
            return False
        read_gen = int(rr_gen) if rr_gen > 0 else int(getattr(self.reader, "read_gen", 0))
        cur_rgen = int(getattr(self.reader, "read_gen", 0))
        if read_gen != cur_rgen:
            return False
        now = self._clock()
        with self._lock:
            if not self._enabled or self._closed:
                return False
            self._entry = WarmEntry(client=client, read_result=read_result, ts=now, gen=self._gen, read_gen=read_gen)
            self._cond.notify_all()
            return True

    def _can_commit(self, gen: int, rseq: int | None = None) -> bool:
        with self._lock:
            if not self._enabled or self._closed or self._gen != gen:
                return False
            if rseq is not None and self._refresh_seq != rseq:
                return False
        if self._busy_fn is not None and self._busy_fn():
            return False
        return True

    def _do_refresh(self, gen: int, rseq: int) -> None:
        try:
            if not self._can_commit(gen, rseq):
                return
            client = self.ipc.active_client()
            if client is None or not self._can_commit(gen, rseq):
                return
            if self._reader_accepts_commit_if:
                rr = self.reader.read(client, wake=True, commit_if=lambda: self._can_commit(gen, rseq))
            else:
                rr = self.reader.read(client, wake=True)
            rr_gen = getattr(rr, "read_gen", 0)
            if rr_gen < 0:
                return
            read_gen = int(rr_gen) if rr_gen > 0 else int(getattr(self.reader, "read_gen", 0))
            now = self._clock()
            with self._lock:
                if not self._enabled or self._closed or self._gen != gen or self._refresh_seq != rseq:
                    return
                if self._busy_fn is not None and self._busy_fn():
                    return
                self._entry = WarmEntry(client=client, read_result=rr, ts=now, gen=gen, read_gen=read_gen)
                self.refreshes += 1
        except Exception:  # noqa: BLE001 - background warm-up must never crash the daemon
            pass
        finally:
            with self._lock:
                if self._inflight_seq == rseq:
                    self._inflight = False
                self._cond.notify_all()

    def _match_locked(self, client: Client) -> tuple[Any, float] | None:
        if not self._enabled or self._entry is None:
            return None
        e = self._entry
        if e.gen != self._gen:
            return None
        age = self._clock() - e.ts
        if age < 0 or age > self.ttl_s:
            self._entry = None
            return None
        if not _same_client(e.client, client):
            return None
        cur_rgen = int(getattr(self.reader, "read_gen", 0))
        if e.read_gen != cur_rgen:
            self._entry = None
            return None
        return e.read_result, age

    def get(self, client: Client) -> tuple[Any, float] | None:
        """Synchronous <0.1 ms lookup. Returns ``(ReadResult, age_s)`` on hit, else ``None``."""
        with self._lock:
            hit = self._match_locked(client)
            if hit is not None:
                self.hits += 1
                return hit
            return None

    def _wait_inflight_sync(self, client: Client, timeout_s: float) -> tuple[Any, float] | None:
        deadline = self._clock() + timeout_s
        with self._cond:
            while self._enabled and not self._closed and self._inflight and self._inflight_gen == self._gen:
                rem = deadline - self._clock()
                if rem <= 0:
                    break
                self._cond.wait(timeout=rem)
            hit = self._match_locked(client)
            if hit is not None:
                self.hits += 1
                return hit
            self.misses += 1
            return None

    async def get_async(self, client: Client, *, wait_inflight_s: float = 0.20) -> tuple[Any, float] | None:
        """Async lookup: instant synchronous fast-path on hit, or briefly joins an already-running refresh."""
        with self._lock:
            if not self._enabled:
                return None
            hit = self._match_locked(client)
            if hit is not None:
                self.hits += 1
                return hit
            waiting = self._inflight and self._inflight_gen == self._gen and wait_inflight_s > 0
            if not waiting:
                self.misses += 1
                return None
        return await asyncio.to_thread(self._wait_inflight_sync, client, wait_inflight_s)
