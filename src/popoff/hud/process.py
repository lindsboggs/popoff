"""Daemon side of the HUD: spawns the GTK4 child, implements ``OverlayHook.suppressed()``,
streams upward UI events cleanly over stdout, and automatically recovers from HUD crashes.

The child runs its own GLib main loop in its own process (no GLib/asyncio thread sharing), is
started with ``LD_PRELOAD=libgtk4-layer-shell.so`` and gets only the session's display variables
(``Session.child_env``: no API keys).

Suppression handshake: the daemon publishes ``hud {op: hide, id, scope}`` (``all`` / ``pill`` / ``overlays``: only the
surfaces that overlap the capture); the HUD clears them via ``OPERATOR_CLEAR`` and acks ``{"cmd": "hud_ack", "op":
"hidden", "id"}`` on control.sock only after two frame-clock ticks across all mapped windows. PopOff's own captures go
through ``lazy_suppressed`` (via ``capture.grim.suppress_overlay``): nothing is hidden up front; a real frame hides just
what it overlaps right before the grab, and a luma settle signature masks the bar out of its hash instead of blinking
it. Bounds are exact: the HUD acks its bar / caption ``geometry`` inside its fixed-size surface (``hud/layout.py``) and
the daemon reads the surface's real origin from Hyprland's layer list.

Upward UI events (``overlay_dismissed``, ``text_submit``, ``stop_clicked``,
``toggle_mute_clicked``, ``tts_toggled``, ``planner_changed``, ``bar_anchor_changed``, ``quit``) flow over the child's stdout
JSONL pipe into ``on_event()`` / ``poll_events()`` so they never contend with ``hide``/``ping``
RPC replies.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import math
import os
import signal
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..capture.grim import LAZY_SUPPRESSION
from ..core.bus import EngineEvent, EventBus
from ..core.session import Session
from ..core.types import GPoint, GRect
from .layout import SURFACE_H, SURFACE_W, local_to_global, surface_bounds, surface_x
from .model import DEFAULT_PLANNER, Annotation, HudModel, annotation_monitors, normalize_hud_planner

LAYER_SHELL_LIB = "/usr/lib/libgtk4-layer-shell.so"
MAX_STDOUT_LINE_BYTES = 256 * 1024  # resilient per-line cap on HUD stdout pipe (4x asyncio default)
INTERACTIVE_PAD = 4  # px around the bar's border box for pointer-passthrough decisions
VISUAL_PAD = 28  # px around the bar / caption for screenshot decisions: covers the bar's soft drop shadow
HUD_LAYER_MAX_AGE_S = 1.0  # re-read the HUD surface's real origin from Hyprland at most this stale
BAR_DRAG_MAX_S = 15.0  # safety expiry for an active HUD grip drag if drag-end is lost


class _LazyHide:
    """One lazy suppression scope (``HudProcess.lazy_suppressed``), consulted by the capture backends from their worker
    threads: a real frame hides only the HUD surfaces it overlaps (``ensure_frame``); a luma settle signature never
    hides the bar at all, it masks the bar's (constant) bounds out of the signature instead (``luma_masks``), and
    hides only overlay visuals (target ring, cards) it overlaps. Every decision and hide runs on the daemon loop."""

    def __init__(self, hud: HudProcess, loop: asyncio.AbstractEventLoop) -> None:
        self.hud = hud
        self.loop = loop
        self.ids: list[int] = []
        self.hidden: set[str] = set()  # "pill" / "overlays" already hidden in this scope
        self.closed = False
        self.mons: tuple[dict[str, GRect], str | None] | None = None  # monitor layout, read once per scope

    def _run(self, frame: bool, rect: GRect | Sequence[GRect]) -> list[GRect]:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            # called synchronously on the daemon loop itself: we cannot block for the HUD's frame ack here
            return self.hud._lazy_decide_nowait(self, rect, frame=frame)
        fut = asyncio.run_coroutine_threadsafe(self.hud._lazy_decide(self, rect, frame=frame), self.loop)
        try:
            return fut.result(timeout=self.hud.ack_timeout_s + 1.0)
        except Exception:  # noqa: BLE001 - loop gone / timed out: capture as-is rather than hang the capture thread
            fut.cancel()
            return []

    def ensure_frame(self, rect: GRect | Sequence[GRect]) -> None:
        self._run(True, rect)

    def luma_masks(self, rect: GRect | Sequence[GRect]) -> list[GRect]:
        return self._run(False, rect)


class HudProcess:
    def __init__(
        self,
        session: Session,
        bus: EventBus,
        monitor: str = "DP-3",
        ack_timeout_s: float = 0.40,
        log_path: Path | None = None,
        extra_args: list[str] | None = None,
        *,
        auto_restart: bool = True,
        max_restarts: int = 5,
        restart_backoff_s: float = 0.25,
        max_backoff_s: float = 4.0,
        healthy_reset_s: float = 5.0,
        layout_fn: Callable[[], Any] | None = None,
        passthrough_restore_delay_s: float = 0.02,
    ) -> None:
        self.session = session
        self.bus = bus
        self.monitor = monitor
        self.ack_timeout_s = ack_timeout_s
        self.passthrough_restore_delay_s = max(0.0, float(passthrough_restore_delay_s))
        self.log_path = log_path
        self.extra_args = extra_args or []
        self.auto_restart = auto_restart
        self.max_restarts = max_restarts
        self.restart_backoff_s = restart_backoff_s
        self.max_backoff_s = max_backoff_s
        self.healthy_reset_s = healthy_reset_s
        self.layout_fn = layout_fn  # optional () -> Layout for rect-aware HUD suppression

        self.proc: asyncio.subprocess.Process | None = None
        self.connected = False
        self.hello: dict[str, Any] = {}
        self.last_hidden: dict[str, Any] | None = None
        self.last_passthrough: dict[str, Any] | None = None
        self.last_pong: dict[str, Any] | None = None
        self._waiting: dict[int, asyncio.Future[float]] = {}
        self._passthrough_waiting: dict[int, asyncio.Future[float]] = {}
        self._ping_waiting: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._next = 0
        self.timeouts = 0
        self.hide_ms: list[float] = []
        self.hide_skipped = 0
        self.passthrough_timeouts = 0
        self.passthrough_ms: list[float] = []
        self.passthrough_skipped = 0
        self.geometry: dict[str, Any] | None = None  # latest ``geometry`` ack: bar / caption bounds in the surface
        self.hud_layer: tuple[int, int, int, int] | None = None  # the HUD surface's global (x, y, w, h) per Hyprland
        self._hud_layer_at = -1e9  # monotonic time of the last read (successful or not)
        self._hypr_ipc: Any = None
        self._layer_task: asyncio.Task[None] | None = None
        self.lazy_hides = 0  # real hides a lazy scope needed (frames over the HUD, overlay visuals over a signature)
        self.lazy_masked = 0  # luma signatures that masked the bar instead of blinking it

        # Upward event stream & crash recovery state
        self._event_callbacks: list[Callable[[dict[str, Any]], Any]] = []
        self._event_queue: deque[dict[str, Any]] = deque(maxlen=512)
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._stdout_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._mirror_task: asyncio.Task[None] | None = None
        self._mirror_q: asyncio.Queue[EngineEvent] | None = None
        self._mirror_seen: set[int] = set()
        self._mirror = HudModel(focused_monitor=monitor)
        self._state_lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._bar_dragging = False
        self._bar_drag_at = 0.0
        self._overlay_hits_by_mon: dict[str, list[GRect]] = {}
        self._overlay_hits_acked = False
        self._stopping = False
        self._connected_at = 0.0
        self._consecutive_crashes = 0
        self.restarts = 0
        self.replay_count = 0
        self.dropped_stdout_lines = 0
        self.last_exit_code: int | None = None

    def argv(self) -> list[str]:
        return [
            sys.executable,
            "-m",
            "popoff.hud",
            "--runtime-dir",
            str(self.session.runtime_dir),
            "--monitor",
            self.monitor,
            *self.extra_args,
        ]

    def env(self) -> dict[str, str]:
        src = str(Path(__file__).resolve().parents[2])  # .../src: the child imports this same popoff
        pp = os.environ.get("PYTHONPATH", "")
        return self.session.child_env(
            LD_PRELOAD=LAYER_SHELL_LIB,
            GDK_BACKEND="wayland",
            PYTHONPATH=f"{src}:{pp}" if pp else src,
        )

    async def _spawn_proc(self) -> asyncio.subprocess.Process:
        err = open(self.log_path, "ab") if self.log_path else asyncio.subprocess.DEVNULL  # noqa: SIM115
        try:
            proc = await asyncio.create_subprocess_exec(
                *self.argv(),
                env=self.env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=err,
                start_new_session=True,
            )
        finally:
            if self.log_path and err is not asyncio.subprocess.DEVNULL:
                err.close()  # type: ignore[union-attr]
        self.proc = proc
        self.connected = False
        if self._stdout_task is not None and not self._stdout_task.done():
            self._stdout_task.cancel()
        self._stdout_task = asyncio.get_running_loop().create_task(self._read_stdout(proc))
        return proc

    async def start(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            return
        self._loop = asyncio.get_running_loop()
        self._stopping = False
        self._consecutive_crashes = 0
        if self._mirror_task is None or self._mirror_task.done():
            self._mirror_task = self._loop.create_task(self._run_bus_mirror())
        await self._spawn_proc()
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = self._loop.create_task(self._run_watchdog())

    async def wait_connected(self, timeout: float = 8.0) -> bool:
        end = time.monotonic() + timeout
        while not self.alive_and_connected and time.monotonic() < end:
            if self.proc is not None and self.proc.returncode is not None:
                if not self.auto_restart or self._stopping or self._consecutive_crashes >= self.max_restarts:
                    return False
            await asyncio.sleep(0.02)
        return self.alive_and_connected

    @property
    def alive_and_connected(self) -> bool:
        return self.connected and self.proc is not None and self.proc.returncode is None

    def _reset_interaction_state(self) -> None:
        """Clear transient interactive HUD state when the HUD disconnects, crashes, or stops."""
        with self._state_lock:
            self._bar_dragging = False
            self._bar_drag_at = 0.0
            self._overlay_hits_by_mon.clear()
            self._overlay_hits_acked = False
            self._mirror.text_input_open = False

    async def stop(self) -> None:
        self._stopping = True
        for attr in ("_watchdog_task", "_stdout_task", "_mirror_task", "_layer_task"):
            t = getattr(self, attr)
            setattr(self, attr, None)
            if t is not None and not t.done():
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
        for t in list(self._bg_tasks):
            t.cancel()
        self._bg_tasks.clear()
        self._fail_pending()

        p, self.proc = self.proc, None
        self.connected = False
        self._reset_interaction_state()
        if p is None or p.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(p.wait(), 2.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            await p.wait()

    # ── upward event pipe & callback hooks ──
    def on_event(self, cb: Callable[[dict[str, Any]], Any]) -> Callable[[], None]:
        """Register a callback invoked for each upward UI event from the HUD child."""
        self._event_callbacks.append(cb)

        def unsubscribe() -> None:
            with contextlib.suppress(ValueError):
                self._event_callbacks.remove(cb)

        return unsubscribe

    def poll_events(self) -> list[dict[str, Any]]:
        """Non-blocking drain of all queued upward UI events received since the last poll."""
        out = list(self._event_queue)
        self._event_queue.clear()
        return out

    def _handle_stdout_line(self, raw_line: bytes) -> None:
        text = raw_line.decode("utf-8", errors="replace").strip()
        if not text:
            return
        if text.startswith("{"):
            try:
                ev = json.loads(text)
            except json.JSONDecodeError:
                ev = None
            if isinstance(ev, dict) and isinstance(ev.get("type"), str):
                self._dispatch_upward_event(ev)
                return
        # Mirror non-JSON stdout (e.g. debug probes) to log_path if configured
        if self.log_path:
            with contextlib.suppress(OSError):
                with open(self.log_path, "ab") as f:
                    f.write(raw_line if raw_line.endswith(b"\n") else raw_line + b"\n")

    def _dispatch_upward_event(self, ev: dict[str, Any]) -> None:
        # Drain any queued bus events first so dismiss/update applies strictly after prior bus emissions
        self._drain_mirror_nowait()
        # Keep crash-recovery mirror synchronized with user interactions on the HUD
        etype = ev.get("type")
        with self._state_lock:
            if etype == "overlay_dismissed" and ev.get("id"):
                had_anns = bool(self._mirror.annotations)
                self._mirror.clear_annotation(str(ev["id"]))
                if had_anns and not self._mirror.annotations:
                    self._overlay_hits_by_mon.clear()
            elif etype == "bar_drag":
                active = bool(ev.get("active", False))
                self._bar_dragging = active
                self._bar_drag_at = time.monotonic() if active else 0.0
            elif etype == "bar_anchor_changed" and ev.get("anchor"):
                self._mirror.bar_anchor = str(ev["anchor"])
                self._bar_dragging = False
                self._bar_drag_at = 0.0
            elif etype == "tts_toggled" and "enabled" in ev:
                self._mirror.tts_enabled = bool(ev["enabled"])
            elif etype == "planner_changed" and ev.get("planner"):
                self._mirror.planner = normalize_hud_planner(ev["planner"], default=self._mirror.planner)
            elif etype == "text_input_changed":
                self._mirror.text_input_open = bool(ev.get("open", False))
            elif etype == "text_submit":
                self._mirror.text_input_open = False

        self._event_queue.append(ev)
        for cb in list(self._event_callbacks):
            try:
                res = cb(ev)
                if inspect.isawaitable(res):
                    try:
                        t = asyncio.get_running_loop().create_task(res)
                        self._bg_tasks.add(t)
                        t.add_done_callback(self._bg_tasks.discard)
                    except RuntimeError:
                        pass
            except Exception:  # noqa: BLE001
                pass

    async def _read_stdout(self, proc: asyncio.subprocess.Process) -> None:
        """Read newline-delimited stdout events resiliently without failing on oversized lines."""
        stream = proc.stdout
        if stream is None:
            return
        buf = bytearray()
        dropping = False
        try:
            while True:
                chunk = await stream.read(65536)
                if not chunk:
                    if buf and not dropping:
                        self._handle_stdout_line(bytes(buf))
                    break
                start = 0
                while True:
                    nl = chunk.find(b"\n", start)
                    if nl == -1:
                        rem = chunk[start:]
                        if not dropping:
                            if len(buf) + len(rem) > MAX_STDOUT_LINE_BYTES:
                                buf.clear()
                                dropping = True
                                self.dropped_stdout_lines += 1
                            else:
                                buf.extend(rem)
                        break
                    part = chunk[start : nl + 1]
                    start = nl + 1
                    if dropping:
                        dropping = False
                        continue
                    if len(buf) + len(part) > MAX_STDOUT_LINE_BYTES:
                        buf.clear()
                        self.dropped_stdout_lines += 1
                        continue
                    if buf:
                        buf.extend(part)
                        line = bytes(buf)
                        buf.clear()
                    else:
                        line = part
                    self._handle_stdout_line(line)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            pass

    # ── bus mirroring & crash-recovery watchdog ──
    def _drain_mirror_nowait(self) -> None:
        q = self._mirror_q
        if q is None:
            return
        while True:
            try:
                ev = q.get_nowait()
            except asyncio.QueueEmpty:
                break
            if id(ev) in self._mirror_seen:
                self._mirror_seen.discard(id(ev))
                continue
            self._fold_mirror(ev.to_json())

    async def _run_bus_mirror(self) -> None:
        q = self.bus.subscribe()
        self._mirror_q = q
        try:
            hist = list(self.bus.history)
            self._mirror_seen = {id(e) for e in hist}
            for ev in hist:
                self._fold_mirror(ev.to_json())
            while True:
                ev = await q.get()
                if id(ev) in self._mirror_seen:
                    self._mirror_seen.discard(id(ev))
                    continue
                self._fold_mirror(ev.to_json())
        except asyncio.CancelledError:
            raise
        finally:
            self._mirror_q = None
            self.bus.unsubscribe(q)

    def _drain_mirror_if_on_loop(self) -> None:
        """Drain queued bus events only when called on the daemon asyncio loop thread (safe from worker threads)."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._loop is None or running is self._loop:
            self._drain_mirror_nowait()

    def _fold_mirror(self, ev_json: dict[str, Any]) -> None:
        kind = ev_json.get("kind")
        data = ev_json.get("data") or {}
        # Don't record hide/show/passthrough/ping/replay control ops into persistent mirror state
        if kind == "hud" and data.get("op") in ("hide", "show", "passthrough_on", "passthrough_off", "ping", "replay"):
            return
        with self._state_lock:
            had_anns = bool(self._mirror.annotations)
            self._mirror.apply(ev_json)
            if had_anns and not self._mirror.annotations:
                self._overlay_hits_by_mon.clear()
            if self._mirror.focused_monitor:
                self.monitor = self._mirror.focused_monitor

    def _fail_pending(self) -> None:
        # Fail pending RPC futures with ConnectionResetError (never f.cancel()) so real task
        # asyncio.CancelledError propagates cleanly through suppressed() and ping().
        err = ConnectionResetError("HUD disconnected")
        for f in list(self._waiting.values()):
            if not f.done():
                f.set_exception(err)
        self._waiting.clear()
        for f in list(self._passthrough_waiting.values()):
            if not f.done():
                f.set_exception(err)
        self._passthrough_waiting.clear()
        for f in list(self._ping_waiting.values()):
            if not f.done():
                f.set_exception(err)
        self._ping_waiting.clear()

    async def _run_watchdog(self) -> None:
        try:
            while not self._stopping:
                proc = self.proc
                if proc is None:
                    await asyncio.sleep(0.05)
                    continue
                rc = await proc.wait()
                if self._stopping or proc is not self.proc:
                    return
                self.last_exit_code = rc
                was_healthy = self.connected and (time.monotonic() - self._connected_at >= self.healthy_reset_s)
                self.connected = False
                self._reset_interaction_state()
                self._fail_pending()
                if not self.auto_restart:
                    return
                if was_healthy:
                    self._consecutive_crashes = 0
                self._consecutive_crashes += 1
                if self._consecutive_crashes > self.max_restarts:
                    return
                delay = min(self.max_backoff_s, self.restart_backoff_s * (2 ** (self._consecutive_crashes - 1)))
                await asyncio.sleep(delay)
                if self._stopping:
                    return
                new_proc = await self._spawn_proc()
                self.restarts += 1
                if await self._wait_proc_connected(new_proc, timeout=8.0):
                    self.replay_state(target_pid=new_proc.pid)
        except asyncio.CancelledError:
            raise

    async def _wait_proc_connected(self, proc: asyncio.subprocess.Process, timeout: float = 8.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end and not self._stopping:
            if proc.returncode is not None:
                return False
            if self.connected and self.proc is proc:
                return True
            await asyncio.sleep(0.02)
        return self.connected and self.proc is proc and proc.returncode is None

    def replay_state(self, target_pid: int | None = None) -> dict[str, Any]:
        """Replay current mirrored state, focused monitor, and persistent overlays onto the HUD.

        Never forces ``text_input_open=True`` on a crash respawn so a restarted HUD cannot
        unsolicitedly steal keyboard focus.
        """
        self._drain_mirror_nowait()
        with self._state_lock:
            self._mirror.text_input_open = False
            snap = self._mirror.export_snapshot()
        snap["text_input_open"] = False
        if not snap.get("focused_monitor") and self.monitor:
            snap["focused_monitor"] = self.monitor
        self.replay_count += 1
        self.bus.emit("hud", op="replay", target_pid=target_pid, snapshot=snap)
        return snap

    # ── control.sock acks (ControlServer on_ack) ──
    def on_ack(self, msg: dict[str, Any]) -> None:
        op = msg.get("op")
        if op == "hello":
            self.connected = True
            self._connected_at = time.monotonic()
            self.hello = msg
            if self._mirror.planner != DEFAULT_PLANNER:
                self.bus.emit("hud", op="set_planner", planner=self._mirror.planner)
            if self._mirror.tts_enabled:
                self.bus.emit("hud", op="set_tts", enabled=True)
        elif op == "bye":
            self.connected = False
            self._reset_interaction_state()
        elif op == "geometry":
            self.geometry = msg
            self._refresh_hud_layer()
        elif op == "overlay_hits":
            mon_key = str(msg.get("monitor") or "")
            raw_rects = msg.get("rects")
            parsed: list[GRect] = []
            if isinstance(raw_rects, (list, tuple)):
                for r in raw_rects:
                    if isinstance(r, (list, tuple)) and len(r) == 4:
                        with contextlib.suppress(TypeError, ValueError):
                            rx, ry, rw, rh = int(r[0]), int(r[1]), int(r[2]), int(r[3])
                            if rw > 0 and rh > 0:
                                parsed.append(GRect(rx, ry, rw, rh))
            with self._state_lock:
                self._overlay_hits_by_mon[mon_key] = parsed
                self._overlay_hits_acked = True
        elif op == "hidden":
            self.last_hidden = msg
            f = self._waiting.pop(int(msg.get("id") or 0), None)
            if f is not None and not f.done():
                f.set_result(time.monotonic())
        elif op == "passthrough_ready":
            self.last_passthrough = msg
            f = self._passthrough_waiting.pop(int(msg.get("id") or 0), None)
            if f is not None and not f.done():
                f.set_result(time.monotonic())
        elif op == "pong":
            self.last_pong = msg
            f = self._ping_waiting.pop(int(msg.get("id") or 0), None)
            if f is not None and not f.done():
                f.set_result(msg)
        elif op == "event" and isinstance(msg.get("event"), dict):
            self._dispatch_upward_event(msg["event"])

    def _refresh_hud_layer(self) -> None:
        """Re-read the HUD surface's real global position from Hyprland (``j/layers``) after it reported new
        geometry: the daemon cannot otherwise know how far below other exclusive zones Hyprland placed it. Read a few
        times over half a second, since the compositor may still be applying an anchor / monitor change."""
        try:
            if self.session is None or not self.session.hypr_dir:
                return
        except (KeyError, AttributeError, TypeError):  # no Hyprland instance signature (tests, other compositors)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._layer_task is not None and not self._layer_task.done():
            self._layer_task.cancel()
        self._layer_task = loop.create_task(self._read_hud_layer())

    def _read_hud_layer_sync(self) -> tuple[int, int, int, int] | None:
        """The ``popoff-hud`` layer's global ``(x, y, w, h)`` from Hyprland's IPC, or None (no Hyprland / not mapped)."""
        try:
            if self.session is None or not self.session.hypr_dir:
                return None
        except (KeyError, AttributeError, TypeError):
            return None
        try:
            if self._hypr_ipc is None:
                from ..hypr.ipc import HyprIPC

                self._hypr_ipc = HyprIPC(self.session, timeout=0.3)
            layers = self._hypr_ipc.json("layers")
        except Exception:  # noqa: BLE001 - no Hyprland IPC (other compositor, tests): stay conservative
            return None
        found = None
        for mdata in (layers or {}).values() if isinstance(layers, dict) else ():
            for entries in ((mdata or {}).get("levels") or {}).values():
                for e in entries or ():
                    if isinstance(e, dict) and e.get("namespace") == "popoff-hud":
                        found = e
        if found is None:
            return None
        try:
            return (int(found["x"]), int(found["y"]), int(found["w"]), int(found["h"]))
        except (KeyError, TypeError, ValueError):
            return None

    def _store_hud_layer(self, layer: tuple[int, int, int, int] | None) -> None:
        self.hud_layer = layer
        self._hud_layer_at = time.monotonic()

    def _hud_layer_now(self) -> tuple[int, int, int, int] | None:
        """The HUD surface's global origin, never older than ``HUD_LAYER_MAX_AGE_S``: Hyprland moves the surface
        vertically when another exclusive zone (Omarchy's top bar) appears, disappears or restarts, without the HUD's
        surface-local geometry changing, so a cached origin must expire rather than be trusted forever."""
        if time.monotonic() - self._hud_layer_at > HUD_LAYER_MAX_AGE_S:
            self._store_hud_layer(self._read_hud_layer_sync())
        return self.hud_layer

    async def _read_hud_layer(self) -> None:
        for delay in (0.0, 0.15, 0.5):
            await asyncio.sleep(delay)
            layer = await asyncio.to_thread(self._read_hud_layer_sync)
            if layer is not None:
                self._store_hud_layer(layer)

    # ── RPC & P3 command helpers ──
    async def ping(self, timeout: float = 1.0) -> bool:
        if not self.alive_and_connected:
            return False
        self._next += 1
        i = self._next
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._ping_waiting[i] = fut
        self.bus.emit("hud", op="ping", id=i)
        try:
            await asyncio.wait_for(fut, timeout)
            return True
        except (TimeoutError, ConnectionError):
            return False
        finally:
            self._ping_waiting.pop(i, None)
            if fut.done() and not fut.cancelled():
                fut.exception()

    def set_focused_monitor(self, name: str) -> None:
        with self._state_lock:
            self.monitor = name
            self._mirror.focused_monitor = name
        self.bus.emit("hud", op="set_focused_monitor", monitor=name)

    def toggle_text_input(self, open: bool | None = None) -> None:  # noqa: A002
        if open is None:
            # Let the bus mirror apply the single toggle (avoid flipping once here and flipping back on fold)
            self.bus.emit("hud", op="toggle_text_input")
        else:
            with self._state_lock:
                self._mirror.text_input_open = bool(open)
            self.bus.emit("hud", op="set_text_input", open=bool(open))

    def set_bar_anchor(self, anchor: str) -> None:
        self.bus.emit("hud", op="set_bar_anchor", anchor=anchor)

    def set_tts(self, enabled: bool) -> None:
        with self._state_lock:
            self._mirror.tts_enabled = bool(enabled)
        self.bus.emit("hud", op="set_tts", enabled=bool(enabled))

    def set_planner(self, planner: str) -> None:
        with self._state_lock:
            p = normalize_hud_planner(planner, default=self._mirror.planner)
            self._mirror.planner = p
        self.bus.emit("hud", op="set_planner", planner=p)

    def add_annotation(self, ann_id: str | None = None, kind: str = "ring", **kwargs: Any) -> str:
        payload = {"kind": kind, **kwargs}
        if ann_id is not None:
            payload["id"] = ann_id
        else:
            self._next += 1
            ann_id = f"{kind}-{self._next}"
            payload["id"] = ann_id
        self.bus.publish(EngineEvent("overlay_add", payload))  # type: ignore[arg-type]
        return ann_id

    def update_annotation(
        self,
        ann_id: str | None = None,
        *,
        promote_say: bool = False,
        **kwargs: Any,
    ) -> None:
        payload = dict(kwargs)
        if ann_id is not None:
            payload["id"] = ann_id
        if promote_say:
            payload["promote_say"] = True
            self.bus.publish(EngineEvent("overlay_style", payload))  # type: ignore[arg-type]
            return
        self.bus.publish(EngineEvent("overlay_update", payload))  # type: ignore[arg-type]

    def style_annotation(self, ann_id: str | None = None, **style: Any) -> None:
        payload = dict(style)
        if ann_id is not None:
            payload["id"] = ann_id
        self.bus.publish(EngineEvent("overlay_style", payload))  # type: ignore[arg-type]

    def clear_annotation(self, ann_id: str) -> None:
        with self._state_lock:
            had_anns = bool(self._mirror.annotations)
            self._mirror.clear_annotation(ann_id)
            if had_anns and not self._mirror.annotations:
                self._overlay_hits_by_mon.clear()
        self.bus.emit("hud", op="clear_annotation", annotation_id=ann_id)

    def clear_all_annotations(self) -> None:
        with self._state_lock:
            self._mirror.clear_all_annotations()
            self._overlay_hits_by_mon.clear()
        self.bus.emit("hud", op="clear_all_annotations")

    def set_checklist(
        self,
        items: list[dict[str, Any] | str],
        title: str = "Steps",
        ann_id: str = "checklist",
        **kwargs: Any,
    ) -> str:
        self.bus.emit("checklist", id=ann_id, title=title, items=items, **kwargs)
        return ann_id

    def update_checklist_item(
        self,
        item_id: str,
        *,
        status: str | None = None,
        done: bool | None = None,
        text: str | None = None,
        checklist_id: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {"item_id": item_id}
        if checklist_id is not None:
            payload["id"] = checklist_id
        if status is not None:
            payload["status"] = status
        if done is not None:
            payload["done"] = done
        if text is not None:
            payload["text"] = text
        self.bus.emit("checklist_item", **payload)

    # ── OverlayHook (rect-aware suppression & pointer passthrough) ──
    def _monitor_rects_and_focused(self) -> tuple[dict[str, GRect], str | None]:
        out: dict[str, GRect] = {}
        live_focused: str | None = None
        if self.layout_fn is not None:
            try:
                layout = self.layout_fn()
                for m in getattr(layout, "monitors", ()) or ():
                    name = getattr(m, "name", "")
                    rect = getattr(m, "rect", None)
                    if name and rect is not None:
                        out[name] = rect
                        if getattr(m, "focused", False):
                            live_focused = name
            except Exception:  # noqa: BLE001
                pass
        if not out:
            raw_mons = self.hello.get("monitors")
            if isinstance(raw_mons, dict):
                for name, r in raw_mons.items():
                    if isinstance(r, (list, tuple)) and len(r) == 4:
                        with contextlib.suppress(TypeError, ValueError):
                            out[str(name)] = GRect(int(r[0]), int(r[1]), int(r[2]), int(r[3]))
        return out, live_focused

    def _monitor_rects(self) -> dict[str, GRect]:
        return self._monitor_rects_and_focused()[0]

    @staticmethod
    def _pad_rect(r: GRect, px: int, py: int) -> GRect:
        return GRect(r.x - px, r.y - py, r.w + 2 * px, r.h + 2 * py)

    def _geometry_for(self, anchor: str, expanded: bool) -> dict[str, Any] | None:
        """The HUD's latest reported bar / caption bounds, if they describe this anchor, drawer and TTS state."""
        g = self.geometry
        if not g or g.get("anchor") != anchor or bool(g.get("expanded")) != bool(expanded):
            return None
        # the TTS button widens the bar: an ack from before a toggle no longer bounds it (and its Quit button)
        if bool(g.get("tts")) != bool(self._mirror.tts_enabled):
            return None
        shell, surf = g.get("shell"), g.get("surface")
        if not (isinstance(shell, (list, tuple)) and len(shell) == 4 and isinstance(surf, (list, tuple)) and surf):
            return None
        return g

    def _pill_rects(self, mon: GRect, anchor: str, expanded: bool, *, interactive: bool = False) -> list[GRect]:
        """Global bounds of the floating HUD surface on ``mon``.

        The bar + caption live on one constant-size surface (``hud/layout.py``) at a known anchor. With the HUD's
        ``geometry`` ack the bounds are exact: ``interactive`` -> just the bar's border box (the only clickable part;
        the caption is click-through), else the bar + the caption pill's whole area + the bar's shadow. Before the
        first ack (or while it is stale) the whole fixed surface is used. The y range always spans the reserved strip
        above the surface (Hyprland may push it below another exclusive zone, e.g. Omarchy's 30 px bar)."""
        g = self._geometry_for(anchor, expanded)
        if g is None:
            sw, sh = SURFACE_W, SURFACE_H
            if self.geometry and isinstance(self.geometry.get("surface"), (list, tuple)):
                with contextlib.suppress(TypeError, ValueError, IndexError):
                    sw = max(sw, int(self.geometry["surface"][0]))
                    sh = max(sh, int(self.geometry["surface"][1]))
            return [surface_bounds(mon, anchor, sw, sh)]
        sw = int(g["surface"][0]) or SURFACE_W
        shell = tuple(int(v) for v in g["shell"])
        # Hyprland's real surface origin, trusted only if it is where this anchor puts the surface on ``mon``
        oy = None
        hl = self._hud_layer_now()
        if hl is not None and hl[2] == sw and abs(hl[0] - surface_x(mon, anchor, sw)) <= 1 and mon.y <= hl[1] < mon.y2:
            oy = hl[1]
        if interactive:
            return [local_to_global(mon, anchor, shell, sw, pad=INTERACTIVE_PAD, origin_y=oy)]  # type: ignore[arg-type]
        x0, y0, x1, y1 = shell[0], shell[1], shell[0] + shell[2], shell[1] + shell[3]
        cap = g.get("caption")
        if isinstance(cap, (list, tuple)) and len(cap) == 4:
            cx, cy, cw, ch = (int(v) for v in cap)
            x0, y0, x1, y1 = min(x0, cx), min(y0, cy), max(x1, cx + cw), max(y1, cy + ch)
        return [local_to_global(mon, anchor, (x0, y0, x1 - x0, y1 - y0), sw, pad=VISUAL_PAD, origin_y=oy)]

    def _pill_rect(self, mon: GRect, anchor: str, expanded: bool) -> GRect:
        """Bounding box of the HUD surface's visible parts on ``mon`` (see ``_pill_rects``)."""
        return self._pill_rects(mon, anchor, expanded)[0]

    @staticmethod
    def _estimate_card_size(ann: Annotation, mon: GRect) -> tuple[int, int]:
        """Conservative (width, height) bound for a card or checklist annotation on ``mon``."""
        scale = max(1.0, float(ann.style.font_scale or 1.0))
        pad_shadow = 44  # outer drop shadow + stroke + safety margin
        if ann.kind == "checklist":
            cw = min(mon.w, int(round(360 * min(1.35, max(0.9, scale)))) + pad_shadow)
            rows_h = 0.0
            for it in getattr(ann, "items", ()) or ():
                txt = str(getattr(it, "text", "") or "")
                lines = sum(max(1, (len(ln) + 25) // 26) for ln in (txt.splitlines() or [""]))
                rows_h += max(34.0, lines * 24.0 * scale + 16.0) + 6.0
            ch = int(round((80.0 * scale) + max(48.0, rows_h) + pad_shadow))
            return cw, min(mon.h, ch)
        # Card / note / answer card
        cw = min(mon.w, int(round(760 * scale)) + pad_shadow)
        body = "\n".join(p for p in (ann.title, ann.text, ann.label) if p)
        if body:
            lines = sum(max(1, (len(ln) + 33) // 34) for ln in body.splitlines())
            est_h = int(round((lines * 28.0 + 160.0) * scale)) + pad_shadow
        else:
            est_h = int(round(560 * scale)) + pad_shadow
        ch = max(int(round(560 * scale)), est_h)
        return cw, min(mon.h, ch)

    @property
    def drawer_open(self) -> bool:
        """True while the HUD is alive/connected and its text-input drawer is open (thread-safe for TakeoverWatch)."""
        if not self.alive_and_connected:
            return False
        self._drain_mirror_if_on_loop()
        with self._state_lock:
            return bool(self._mirror.text_input_open)

    def owns_interactive_point(self, pt: GPoint | tuple[int, int] | None) -> bool:
        """True when global point ``pt`` belongs to an active interactive HUD control (thread-safe for TakeoverWatch).

        Covers the clickable HUD bar (Stop, planner toggle, Mic, keyboard, Quit, text drawer), active HUD grip drags,
        and overlay interactive buttons (card/annotation ``X`` dismiss and overflow scroll arrows). Fails safe to
        ``False`` whenever the HUD is disconnected or monitor geometry is unknown so real takeover is never weakened.
        """
        if pt is None or not self.alive_and_connected:
            return False
        if isinstance(pt, GPoint):
            gpoint = pt
        elif isinstance(pt, (tuple, list)) and len(pt) == 2:
            try:
                gpoint = GPoint(int(pt[0]), int(pt[1]))
            except (TypeError, ValueError):
                return False
        else:
            return False

        self._drain_mirror_if_on_loop()
        now = time.monotonic()
        with self._state_lock:
            if self._bar_dragging:
                if now - self._bar_drag_at <= BAR_DRAG_MAX_S:
                    return True
                self._bar_dragging = False
                self._bar_drag_at = 0.0
            hits_acked = self._overlay_hits_acked
            had_anns = bool(self._mirror.annotations)
            view = self._mirror.view(now=now)
            if had_anns and not self._mirror.annotations:
                self._overlay_hits_by_mon.clear()
            reported_hits = [r for rects in self._overlay_hits_by_mon.values() for r in rects]
            mon_name = view.focused_monitor or self.monitor

        if hits_acked and any(self._pad_rect(r, INTERACTIVE_PAD, INTERACTIVE_PAD).contains(gpoint) for r in reported_hits):
            return True

        mons, live_focused = self._monitor_rects_and_focused()
        if not mons:
            return False

        for name in dict.fromkeys(n for n in (mon_name, live_focused) if n):
            mon = mons.get(name)
            if mon is None:
                continue
            for hr in self._pill_rects(mon, view.bar_anchor, view.text_input_open, interactive=True):
                if hr.contains(gpoint):
                    return True

        if not hits_acked and view.annotations:
            # Fallback before live HUD reports exact overlay_hits (e.g. headless unit tests): tight interactive bounds
            # for visible dismissible annotations/cards only — never whole-monitor spotlight or 500px bloat.
            focused_mon = mons.get(mon_name)
            stack_offsets: dict[tuple[str, str], int] = {}
            for ann in view.annotations:
                if ann.alpha(now) <= 0.0:
                    continue
                if ann.kind in ("card", "checklist"):
                    ann_rects = self._annotation_rects(
                        ann, mons, focused_mon, stack_offsets=stack_offsets,
                        interactive_only=True, focused_name=mon_name,
                    )
                    if ann_rects and any(r.contains(gpoint) for r in ann_rects):
                        return True
                elif ann.dismissible:
                    tight_rects: list[GRect] = []
                    if ann.rect is not None:
                        tight_rects.append(self._pad_rect(GRect(*ann.rect), 180, 80))
                    elif ann.point is not None:
                        rad = int(ann.radius or 48)
                        px, py = ann.point
                        tight_rects.append(GRect(px - rad - 180, py - rad - 80, 2 * (rad + 180), 2 * (rad + 80)))
                    elif ann.kind == "arrow":
                        pts = [p for p in (ann.from_pt, ann.to_pt) if p is not None]
                        if pts:
                            x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
                            x1, y1 = max(p[0] for p in pts), max(p[1] for p in pts)
                            tight_rects.append(self._pad_rect(GRect(x0, y0, max(1, x1 - x0), max(1, y1 - y0)), 180, 80))
                    if any(r.contains(gpoint) for r in tight_rects):
                        return True
        return False

    def _annotation_rects(
        self,
        ann: Annotation,
        mons: dict[str, GRect],
        focused_mon: GRect | None,
        stack_offsets: dict[tuple[str, str], int] | None = None,
        *,
        interactive_only: bool = False,
        focused_name: str | None = None,
    ) -> list[GRect] | None:
        """Conservative global rects covered by ``ann``, or ``None`` if bounds cannot be proven (must suppress).

        Uses the exact same monitor-membership rule (``annotation_belongs_to_monitor``) as ``hud/canvas.py`` so
        positioned annotations and spotlights on unfocused monitors suppress everywhere they render, while genuinely
        unpositioned annotations fall back to the focused monitor. When ``interactive_only=True``, returns only rects
        that can contain Wayland pointer hit-regions (dismiss ``X`` buttons or card scroll arrows), while still
        advancing shared card/checklist stack offsets.
        """
        eff_focused = focused_name
        if eff_focused is None and focused_mon is not None:
            eff_focused = next((name for name, rect in mons.items() if rect == focused_mon), None)
        target_mons: list[tuple[str, GRect]] = annotation_monitors(ann, mons, fallback_name=eff_focused)
        primary_mon = target_mons[0][1] if target_mons else (mons.get(ann.monitor) if ann.monitor else focused_mon)
        scale = max(1.0, float(ann.style.font_scale or 1.0))
        if interactive_only:
            # Cover monitor-edge clamping in canvas._draw_label_pill (px = clamp(..., 12, ...),
            # max_text_w = 360 * scale, X button at right end) as well as multi-line wrapped labels.
            pad_x = max(500, int(math.ceil(360.0 * scale + 160.0)))
            if ann.label:
                est_lines = sum(max(1, (len(ln) + 21) // 22) for ln in ann.label.splitlines())
                label_h = int(math.ceil(est_lines * 24.0 * scale + 40.0))
            else:
                label_h = 40
            pad_y = max(140, label_h + (100 if ann.kind == "arrow" else 48))
        else:
            pad_x, pad_y = 240, 110
        if ann.kind == "spotlight":
            if interactive_only:
                if not ann.dismissible:
                    return []
                if ann.rect is not None:
                    return [self._pad_rect(GRect(*ann.rect), pad_x, pad_y)]
                if ann.point is not None:
                    rad = int(ann.radius or 56)
                    px, py = ann.point
                    return [GRect(px - rad - pad_x, py - rad - pad_y, 2 * (rad + pad_x), 2 * (rad + pad_y))]
                return []
            if target_mons:
                return [mrect for _, mrect in target_mons]
            if not mons:
                return [focused_mon] if focused_mon is not None else None
            return []
        if ann.kind in ("ring", "highlight", "circle", "step"):
            if interactive_only and not ann.dismissible:
                return []
            if ann.rect is not None:
                return [self._pad_rect(GRect(*ann.rect), pad_x, pad_y)]
            if ann.point is not None:
                rad = int(ann.radius or 48)
                px, py = ann.point
                return [GRect(px - rad - pad_x, py - rad - pad_y, 2 * (rad + pad_x), 2 * (rad + pad_y))]
            if target_mons:
                return [mrect for _, mrect in target_mons]
            return [primary_mon] if primary_mon is not None else ([] if mons else None)
        if ann.kind == "arrow":
            if interactive_only and not ann.dismissible:
                return []
            pts: list[tuple[int, int]] = []
            if ann.from_pt is not None:
                pts.append(ann.from_pt)
            if ann.to_pt is not None:
                pts.append(ann.to_pt)
            if ann.rect is not None:
                rx, ry, rw, rh = ann.rect
                pts.extend([(rx, ry), (rx + rw, ry + rh)])
            if pts:
                x0 = min(p[0] for p in pts)
                y0 = min(p[1] for p in pts)
                x1 = max(p[0] for p in pts)
                y1 = max(p[1] for p in pts)
                return [self._pad_rect(GRect(x0, y0, max(1, x1 - x0), max(1, y1 - y0)), pad_x, pad_y)]
            if target_mons:
                return [mrect for _, mrect in target_mons]
            return [primary_mon] if primary_mon is not None else ([] if mons else None)
        # Cards / checklists: account for near_target, tall checklists, and multi-card stacking per anchor!
        has_hit = ann.dismissible or ann.kind == "card"
        default_anc = "top_right" if ann.kind == "checklist" else "top"
        anc = ann.style.anchor or default_anc
        if anc == "near_target":
            if interactive_only and not has_hit:
                return []
            if ann.rect is not None:
                cw, ch = self._estimate_card_size(ann, primary_mon) if primary_mon is not None else (760, 560)
                return [self._pad_rect(GRect(*ann.rect), max(520, cw), max(460, ch))]
            anchor_pt = ann.style.anchor_point or ann.point
            if anchor_pt is not None:
                cw, ch = self._estimate_card_size(ann, primary_mon) if primary_mon is not None else (760, 560)
                px, py = anchor_pt
                return [GRect(px - cw, py - ch, cw * 2, ch * 2)]
            if target_mons:
                return [mrect for _, mrect in target_mons]
            return [primary_mon] if primary_mon is not None else ([] if mons else None)
        if not target_mons:
            if not mons and primary_mon is None:
                return [] if (interactive_only and not has_hit) else None
            if primary_mon is not None:
                target_mons = [(ann.monitor or eff_focused or "", primary_mon)]
            else:
                return []
        top_clearance = 96
        gap = 16
        out_rects: list[GRect] = []
        for mname, mon in target_mons:
            cw, ch = self._estimate_card_size(ann, mon)
            skey = (mname, anc)
            used = stack_offsets.get(skey, 0) if stack_offsets is not None else 0
            if stack_offsets is not None:
                stack_offsets[skey] = used + ch + gap
            if interactive_only and not has_hit:
                continue
            # If multiple cards/checklists stack on the same anchor, conservatively cover the entire stacked band
            # from anchor edge through (top_clearance + used + ch), clamped inside ``mon``.
            if anc in ("top_left", "top_right", "top"):
                span_h = min(mon.h, top_clearance + used + ch)
                if anc == "top_left":
                    out_rects.append(GRect(mon.x, mon.y, cw, span_h))
                elif anc == "top_right":
                    out_rects.append(GRect(mon.x2 - cw, mon.y, cw, span_h))
                else:
                    out_rects.append(GRect(mon.x + (mon.w - cw) // 2, mon.y, cw, span_h))
            elif anc in ("bottom_left", "bottom_right", "bottom"):
                span_h = min(mon.h, 24 + used + ch)
                if anc == "bottom_left":
                    out_rects.append(GRect(mon.x, mon.y2 - span_h, cw, span_h))
                elif anc == "bottom_right":
                    out_rects.append(GRect(mon.x2 - cw, mon.y2 - span_h, cw, span_h))
                else:
                    out_rects.append(GRect(mon.x + (mon.w - cw) // 2, mon.y2 - span_h, cw, span_h))
            elif anc == "center":
                top_y = max(mon.y, mon.y + (mon.h - ch) // 2)
                bot_y = min(mon.y2, top_y + used + ch)
                out_rects.append(GRect(mon.x + (mon.w - cw) // 2, top_y, cw, max(1, bot_y - top_y)))
            else:
                out_rects.append(mon)
        return out_rects

    def _visual_overlap(
        self, rect: GRect | Sequence[GRect] | None, mons: dict[str, GRect] | None = None
    ) -> tuple[bool, bool]:
        """``(bar_surface_hit, overlay_hit)``: could the bar / caption surface, or any visible ring, card or annotation,
        intersect ``rect``? Both True whenever ``rect`` is None or the geometry cannot be proven."""
        if rect is None:
            return True, True
        rects = [rect] if isinstance(rect, GRect) else [r for r in rect if isinstance(r, GRect)]
        if not rects:
            return False, False
        self._drain_mirror_nowait()
        if mons is None:
            mons = self._monitor_rects()
        if not mons:
            return True, True  # unknown monitor geometry: hide conservatively
        now = time.monotonic()
        view = self._mirror.view(now=now)
        mon_name = view.focused_monitor or self.monitor
        focused_mon = mons.get(mon_name)
        if focused_mon is None:
            return True, True  # cannot prove where the bar sits

        pill_rects = self._pill_rects(focused_mon, view.bar_anchor, view.text_input_open)
        pill_hit = any(hr.intersect(cr) is not None for hr in pill_rects for cr in rects)
        ov_rects: list[GRect] = []
        if view.ring is not None and view.ring.alpha(now) > 0.0:
            ov_rects.append(self._pad_rect(GRect(*view.ring.rect), 240, 110))
        stack_offsets: dict[tuple[str, str], int] = {}
        for ann in view.annotations:
            if ann.alpha(now) <= 0.0:
                continue
            ann_rects = self._annotation_rects(
                ann, mons, focused_mon, stack_offsets=stack_offsets, focused_name=mon_name
            )
            if ann_rects is None:
                return pill_hit, True
            ov_rects.extend(ann_rects)
        ov_hit = any(hr.intersect(cr) is not None for hr in ov_rects for cr in rects)
        return pill_hit, ov_hit

    def overlaps_rect(self, rect: GRect | Sequence[GRect] | None) -> bool:
        """True if any visible HUD bar / caption, ring, card, or annotation could intersect ``rect``.

        Conservatively returns True whenever ``rect`` is None or monitor geometry is unknown.
        """
        return any(self._visual_overlap(rect))

    def _bar_masks(self, layout: tuple[dict[str, GRect], str | None] | None = None) -> list[GRect]:
        """Global bounds of the bar surface's visible parts (luma signatures mask these instead of hiding the bar)."""
        mons, live_focused = layout if layout is not None else self._monitor_rects_and_focused()
        view = self._mirror.view()
        mon_name = view.focused_monitor or self.monitor
        out: list[GRect] = []
        for name in dict.fromkeys(n for n in (mon_name, live_focused) if n):
            mon = mons.get(name)
            if mon is not None:
                out.extend(self._pill_rects(mon, view.bar_anchor, view.text_input_open))
        return out

    def overlaps_interactive_rect(self, rect: GRect | Sequence[GRect] | None) -> bool:
        """True if any interactive HUD surface (pill bar or overlay dismiss/scroll hit-region) could intersect ``rect``.

        Ignores purely click-through visuals such as the legacy target/confirm ring and non-dismissible non-card
        annotations so common pointer actions pay zero passthrough round-trip latency. Conservatively returns True
        whenever ``rect`` is None or monitor geometry is unknown.
        """
        if rect is None:
            return True
        rects = [rect] if isinstance(rect, GRect) else [r for r in rect if isinstance(r, GRect)]
        if not rects:
            return False
        self._drain_mirror_nowait()
        mons, live_focused = self._monitor_rects_and_focused()
        if not mons:
            return True
        now = time.monotonic()
        view = self._mirror.view(now=now)
        mon_name = view.focused_monitor or self.monitor
        focused_mon = mons.get(mon_name)
        if focused_mon is None:
            return True

        hit_rects: list[GRect] = self._pill_rects(focused_mon, view.bar_anchor, view.text_input_open, interactive=True)
        if live_focused and live_focused != mon_name and live_focused in mons:
            hit_rects += self._pill_rects(mons[live_focused], view.bar_anchor, view.text_input_open, interactive=True)
        stack_offsets: dict[tuple[str, str], int] = {}
        for ann in view.annotations:
            if ann.alpha(now) <= 0.0:
                continue
            ann_rects = self._annotation_rects(
                ann, mons, focused_mon, stack_offsets=stack_offsets, interactive_only=True, focused_name=mon_name
            )
            if ann_rects is None:
                return True
            hit_rects.extend(ann_rects)
        return any(hr.intersect(cr) is not None for hr in hit_rects for cr in rects)

    def suppressed(self, rect: GRect | Sequence[GRect] | None = None) -> contextlib.AbstractAsyncContextManager[None]:
        """Eager: hide (before the body runs) every HUD surface that overlaps ``rect`` (all of them for ``None``)."""
        return self._suppress(rect)

    def lazy_suppressed(
        self, rect: GRect | Sequence[GRect] | None = None
    ) -> contextlib.AbstractAsyncContextManager[None]:
        """Lazy (what ``capture.grim.suppress_overlay`` uses around PopOff's own captures): hides nothing up front.
        The capture backends consult the scope from their worker threads: a real frame hides just the surfaces it
        overlaps, right before the grab; a luma settle signature masks the bar out instead of blinking it (and hides
        only overlay visuals it overlaps). Everything hidden is shown again when the scope exits."""
        return self._lazy(rect)

    def passthrough(self, rect: GRect | Sequence[GRect] | None = None) -> contextlib.AbstractAsyncContextManager[None]:
        return self._passthrough(rect)

    @staticmethod
    def _scope_for(pill_hit: bool, ov_hit: bool) -> str | None:
        if pill_hit and ov_hit:
            return "all"
        return "pill" if pill_hit else "overlays" if ov_hit else None

    @contextlib.asynccontextmanager
    async def _suppress(self, rect: GRect | Sequence[GRect] | None = None):  # noqa: ANN202
        if not self.alive_and_connected:
            yield
            return
        scope = "all" if rect is None else self._scope_for(*self._visual_overlap(rect))
        if scope is None:
            self.hide_skipped += 1
            yield
            return
        self._next += 1
        i = self._next
        fut: asyncio.Future[float] = asyncio.get_running_loop().create_future()
        self._waiting[i] = fut
        t0 = time.monotonic()
        self.bus.emit("hud", op="hide", id=i, scope=scope)
        try:
            try:
                await asyncio.wait_for(fut, self.ack_timeout_s)
                self.hide_ms.append((time.monotonic() - t0) * 1000)
            except (TimeoutError, ConnectionError):
                self.timeouts += 1
            yield
        finally:
            self._waiting.pop(i, None)
            if fut.done() and not fut.cancelled():
                fut.exception()
            self.bus.emit("hud", op="show", id=i)

    @contextlib.asynccontextmanager
    async def _lazy(self, _rect: GRect | Sequence[GRect] | None = None):  # noqa: ANN202
        outer = LAZY_SUPPRESSION.get()
        if not self.alive_and_connected or (isinstance(outer, _LazyHide) and outer.hud is self and not outer.closed):
            yield  # no HUD, or already inside one of our lazy scopes (it shows what it hid on its own exit)
            return
        tok = _LazyHide(self, asyncio.get_running_loop())
        token = LAZY_SUPPRESSION.set(tok)
        try:
            yield
        finally:
            try:
                LAZY_SUPPRESSION.reset(token)
            except ValueError:  # exited from another context: just clear it there
                LAZY_SUPPRESSION.set(None)
            tok.closed = True
            for i in tok.ids:
                self._waiting.pop(i, None)
                self.bus.emit("hud", op="show", id=i)

    def _lazy_plan(self, tok: _LazyHide, rect: GRect | Sequence[GRect], *, frame: bool) -> tuple[str | None, list[GRect]]:
        """What this capture needs hidden, and (for a luma signature) the bar bounds to mask out of its hash.

        A signature masks the bar instead of hiding it only when the bar's bounds are actually known; when they are
        not (no layout, an IPC hiccup, the bar's monitor missing) it falls back to hiding the bar like a real frame.
        A closed scope or a disconnected HUD needs nothing: nothing to hide, nothing to mask."""
        if tok.closed or not self.alive_and_connected:
            return None, []
        if tok.mons is None:
            tok.mons = self._monitor_rects_and_focused()
        pill_hit, ov_hit = self._visual_overlap(rect, tok.mons[0] or None)
        masks = [] if frame else self._bar_masks(tok.mons)
        need_pill = pill_hit and "pill" not in tok.hidden and (frame or not masks)
        need_ov = ov_hit and "overlays" not in tok.hidden
        if masks:
            self.lazy_masked += 1
        return self._scope_for(need_pill, need_ov), masks

    def _lazy_begin_hide(self, tok: _LazyHide, scope: str) -> tuple[int, asyncio.Future[float]]:
        tok.hidden |= {"pill", "overlays"} if scope == "all" else {scope}
        self._next += 1
        i = self._next
        fut: asyncio.Future[float] = asyncio.get_running_loop().create_future()
        self._waiting[i] = fut
        tok.ids.append(i)
        self.lazy_hides += 1
        self.bus.emit("hud", op="hide", id=i, scope=scope)
        return i, fut

    async def _lazy_decide(self, tok: _LazyHide, rect: GRect | Sequence[GRect], *, frame: bool) -> list[GRect]:
        """Runs on the daemon loop for a capture thread: hide what this capture needs hidden (and wait for the HUD's
        frame ack), then return the bar bounds a luma signature must mask."""
        scope, masks = self._lazy_plan(tok, rect, frame=frame)
        if scope is not None:
            i, fut = self._lazy_begin_hide(tok, scope)
            t0 = time.monotonic()
            try:
                await asyncio.wait_for(asyncio.shield(fut), self.ack_timeout_s)
                self.hide_ms.append((time.monotonic() - t0) * 1000)
            except (TimeoutError, ConnectionError):
                self.timeouts += 1
            finally:
                self._waiting.pop(i, None)
                if fut.done() and not fut.cancelled():
                    fut.exception()
        return masks

    def _lazy_decide_nowait(self, tok: _LazyHide, rect: GRect | Sequence[GRect], *, frame: bool) -> list[GRect]:
        """Same decision when a capture runs synchronously on the loop: the hide is requested but cannot be awaited."""
        scope, masks = self._lazy_plan(tok, rect, frame=frame)
        if scope is not None:
            i, fut = self._lazy_begin_hide(tok, scope)
            self._waiting.pop(i, None)
            fut.cancel()
        return masks

    @contextlib.asynccontextmanager
    async def _passthrough(self, rect: GRect | Sequence[GRect] | None = None):  # noqa: ANN202
        """Temporarily clear HUD/overlay Wayland input regions (zero visual flicker) for overlapping pointer actions."""
        if not self.alive_and_connected:
            yield
            return
        if rect is not None and not self.overlaps_interactive_rect(rect):
            self.passthrough_skipped += 1
            yield
            return
        self._next += 1
        i = self._next
        fut: asyncio.Future[float] = asyncio.get_running_loop().create_future()
        self._passthrough_waiting[i] = fut
        t0 = time.monotonic()
        self.bus.emit("hud", op="passthrough_on", id=i)
        yielded = False
        try:
            try:
                await asyncio.wait_for(fut, self.ack_timeout_s)
                self.passthrough_ms.append((time.monotonic() - t0) * 1000)
            except (TimeoutError, ConnectionError):
                self.passthrough_timeouts += 1
            yielded = True
            yield
        finally:
            self._passthrough_waiting.pop(i, None)
            if fut.done() and not fut.cancelled():
                fut.exception()
            try:
                if yielded and self.passthrough_restore_delay_s > 0:
                    await asyncio.sleep(self.passthrough_restore_delay_s)
            finally:
                self.bus.emit("hud", op="passthrough_off", id=i)
