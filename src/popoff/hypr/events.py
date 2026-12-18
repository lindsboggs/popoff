"""``.socket2.sock`` event stream (read-only) with resilient auto-reconnect + event-driven settle.

A background thread keeps the latest events with monotonic timestamps; ``wait_quiet`` returns once no event has
arrived for ``quiet_ms`` (or ``max_ms`` passes). Many clicks emit *no* socket2 event at all, so settle never trusts
"quiet" alone: callers combine it with a content-change check (see ``engine.settle``).

If Hyprland reloads or ``.socket2.sock`` resets/closes, the reader automatically reconnects with bounded exponential
backoff, fires ``on_reconnect`` hooks (so ``WarmCache`` invalidates stale state), and resumes delivering events to all
registered listeners without silently dying.
"""
from __future__ import annotations

import socket
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ..core.session import Session
from ..core.verify import DESKTOP_EVENTS, _WINDOW_SCOPED_EVENTS, _addr


@dataclass(frozen=True)
class HyprEvent:
    name: str
    data: str
    t: float  # time.monotonic()


class EventStream:
    def __init__(
        self,
        session: Session,
        keep: int = 512,
        *,
        reconnect_initial_s: float = 0.1,
        reconnect_max_s: float = 5.0,
        reconnect_factor: float = 2.0,
        socket_path: str | None = None,
    ) -> None:
        self.path = socket_path or str(session.hypr_dir / ".socket2.sock")
        self.events: deque[HyprEvent] = deque(maxlen=keep)
        self.last_t = time.monotonic()
        self.last_relevant_t = self.last_t
        self.reconnect_initial_s = max(0.005, float(reconnect_initial_s))
        self.reconnect_max_s = max(self.reconnect_initial_s, float(reconnect_max_s))
        self.reconnect_factor = max(1.0, float(reconnect_factor))
        self._listeners: list[Callable[[HyprEvent], None]] = []
        self._reconnect_listeners: list[Callable[[], None]] = []
        self._stop = threading.Event()
        self._sock_lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self.connected = False
        self.reconnect_count = 0
        self.disconnect_count = 0

    def _connect(self) -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(self.path)
            return s
        except BaseException:
            s.close()
            raise

    def start(self, *, allow_deferred: bool = False) -> EventStream:
        """Connect to ``.socket2.sock`` and start the reader thread.

        With ``allow_deferred=True``, a transient connect failure at startup still starts the background reconnect loop.
        """
        self._stop.clear()
        sock: socket.socket | None = None
        try:
            sock = self._connect()
        except OSError:
            if not allow_deferred:
                raise
        with self._sock_lock:
            self._sock = sock
            self.connected = sock is not None
        self._thread = threading.Thread(target=self._run, name="hypr-socket2", daemon=True)
        self._thread.start()
        return self

    def on_event(self, fn: Callable[[HyprEvent], None]) -> None:
        self._listeners.append(fn)

    def on_reconnect(self, fn: Callable[[], None]) -> None:
        """Register a callback invoked after every automatic reconnect (e.g., to invalidate ``WarmCache``)."""
        self._reconnect_listeners.append(fn)

    def _close_sock_locked(self) -> None:
        sock, self._sock = self._sock, None
        self.connected = False
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def _wait_reconnect(self) -> socket.socket | None:
        delay = self.reconnect_initial_s
        while not self._stop.is_set():
            if self._stop.wait(timeout=delay):
                return None
            try:
                s = self._connect()
            except OSError:
                delay = min(self.reconnect_max_s, delay * self.reconnect_factor)
                continue
            with self._sock_lock:
                if self._stop.is_set():
                    s.close()
                    return None
                self._sock = s
                self.reconnect_count += 1
            now = time.monotonic()
            with self._cond:
                self.last_t = now
                self.last_relevant_t = now
                self._cond.notify_all()
            for fn in list(self._reconnect_listeners):
                try:
                    fn()
                except Exception:  # noqa: BLE001 - a reconnect hook must never kill the reader
                    pass
            # Publish "connected" only after every reconnect hook ran: whoever sees it can rely on stale state (e.g.
            # WarmCache) already being invalidated.
            with self._sock_lock:
                if self._sock is s and not self._stop.is_set():
                    self.connected = True
            return s
        return None

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._sock_lock:
                sock = self._sock
            if sock is None:
                sock = self._wait_reconnect()
                if sock is None:
                    return
            buf = b""
            while not self._stop.is_set():
                try:
                    b = sock.recv(65536)
                except OSError:
                    break
                if not b:
                    break
                buf += b
                *lines, buf = buf.split(b"\n")
                now = time.monotonic()
                for line in lines:
                    if not line:
                        continue
                    name, _, data = line.decode(errors="replace").partition(">>")
                    ev = HyprEvent(name, data, now)
                    with self._cond:
                        self.events.append(ev)
                        self.last_t = now
                        if name in DESKTOP_EVENTS:
                            self.last_relevant_t = now
                        self._cond.notify_all()
                    for fn in list(self._listeners):
                        try:
                            fn(ev)
                        except Exception:  # noqa: BLE001 - a listener must never kill the reader
                            pass
            with self._sock_lock:
                if self._sock is sock:
                    self._close_sock_locked()
            if self._stop.is_set():
                return
            self.disconnect_count += 1

    def since(self, t: float) -> list[HyprEvent]:
        with self._cond:
            return [e for e in self.events if e.t >= t]

    def _last_matching_t_locked(self, ref: float, allowed: frozenset[str], target: str) -> float:
        """Latest timestamp >= ``ref`` among events matching ``allowed`` (and ``target`` for window-scoped events)."""
        for ev in reversed(self.events):
            if ev.t < ref:
                break
            if ev.name not in allowed:
                continue
            if target and ev.name in _WINDOW_SCOPED_EVENTS:
                if _addr(ev.data.split(",", 1)[0]) != target:
                    continue
            return ev.t
        return ref

    def wait_quiet(
        self,
        quiet_ms: float = 60,
        max_ms: float = 800,
        since: float | None = None,
        *,
        target: str | None = None,
        kinds: Iterable[str] | None = None,
    ) -> tuple[float, bool]:
        """Block until ``quiet_ms`` without relevant desktop events (measured from ``since`` or now).

        Filters out non-desktop socket2 noise (PopOff's own ``openlayer``/``closelayer`` HUD events,
        ``screencast``, ``activelayout``, etc.) and, when ``target`` is provided, ignores per-window
        ``windowtitle``/``urgent`` chatter from unrelated background windows.
        Returns ``(elapsed_ms, quiet)``.
        """
        start = time.monotonic()
        ref = since if since is not None else start
        deadline = start + max_ms / 1000
        allowed = DESKTOP_EVENTS if kinds is None else frozenset(kinds)
        tgt = _addr(target) if target else ""
        with self._cond:
            while True:
                last = self._last_matching_t_locked(ref, allowed, tgt)
                now = time.monotonic()
                if now - last >= quiet_ms / 1000:
                    return (now - start) * 1000, True
                if now >= deadline:
                    return (now - start) * 1000, False
                self._cond.wait(timeout=min(deadline, last + quiet_ms / 1000) - now)

    def stop(self) -> None:
        self._stop.set()
        with self._sock_lock:
            self._close_sock_locked()
        with self._cond:
            self._cond.notify_all()
        thr = self._thread
        if thr is not None and thr.is_alive() and threading.current_thread() is not thr:
            thr.join(timeout=1.0)
