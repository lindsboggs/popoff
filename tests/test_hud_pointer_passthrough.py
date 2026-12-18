"""Regression tests for zero-flicker HUD/overlay pointer passthrough during PopOff's own pointer actions."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cairo
import pytest

from popoff.actuate.actuator import Actuator, GuardFailed, Paused
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.core.bus import EventBus
from popoff.core.control import ControlServer
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock, StaleEpoch
from popoff.core.session import Session
from popoff.core.types import Candidate, Click, Client, Drag, GPoint, GRect, Hover, Key, Monitor, Scroll
from popoff.hud.canvas import HitTarget
from popoff.hud.model import HudModel
from popoff.hud.process import LAYER_SHELL_LIB, HudProcess
from popoff.hypr.geometry import Layout


def _layout() -> Layout:
    return Layout((
        Monitor("DP-3", GRect(0, 600, 5120, 1440), 0, 1.0, focused=True, active_workspace="1"),
        Monitor("DP-1", GRect(5120, 0, 1440, 2560), 1, 1.0, focused=False, active_workspace="2"),
    ))


def _sess() -> Session:
    return Session({"WAYLAND_DISPLAY": "wayland-test", "XDG_RUNTIME_DIR": "/tmp", "HYPRLAND_INSTANCE_SIGNATURE": "t"},
                   False, "test")


async def _until(pred: Any, timeout: float = 4.0) -> None:
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.02)


class _AliveProc:
    returncode = None


def _connected_hud(
    bus: EventBus,
    *,
    layout_fn: Any = None,
    ack_timeout_s: float = 0.40,
    passthrough_restore_delay_s: float = 0.02,
) -> HudProcess:
    hp = HudProcess(
        _sess(),
        bus,
        monitor="DP-3",
        ack_timeout_s=ack_timeout_s,
        layout_fn=layout_fn or _layout,
        passthrough_restore_delay_s=passthrough_restore_delay_s,
    )
    hp.proc = _AliveProc()  # type: ignore[assignment]
    hp.connected = True
    return hp


# ── 1. HUD model & app layer tests (no live desktop) ──


def test_hud_model_passthrough_ops_nest_and_compose_with_hide() -> None:
    m = HudModel(focused_monitor="DP-3")
    assert m.view().passthrough is False
    assert m.view().hidden is False

    # Nested passthrough IDs stay active until all IDs release
    assert m.apply({"kind": "hud", "data": {"op": "passthrough_on", "id": 1}}) == [("passthrough_on", 1)]
    assert m.apply({"kind": "hud", "data": {"op": "passthrough_on", "id": 2}}) == [("passthrough_on", 2)]
    v = m.view()
    assert v.passthrough is True
    assert v.hidden is False

    # Screenshot hide composes independently of passthrough
    assert m.apply({"kind": "hud", "data": {"op": "hide", "id": 10}}) == [("hide", 10)]
    v = m.view()
    assert v.hidden is True and v.passthrough is True

    assert m.apply({"kind": "hud", "data": {"op": "show", "id": 10}}) == [("show", 10)]
    v = m.view()
    assert v.hidden is False and v.passthrough is True

    assert m.apply({"kind": "hud", "data": {"op": "passthrough_off", "id": 1}}) == [("passthrough_off", 1)]
    assert m.view().passthrough is True
    assert m.apply({"kind": "hud", "data": {"op": "passthrough_off", "id": 2}}) == [("passthrough_off", 2)]
    assert m.view().passthrough is False

    # HudProcess mirror ignores transient passthrough ops so crash replay never restores stuck passthrough
    bus = EventBus()
    hp = _connected_hud(bus)
    hp._fold_mirror({"kind": "hud", "data": {"op": "passthrough_on", "id": 99}})
    assert hp._mirror.view().passthrough is False


def test_hud_app_input_region_passthrough_commit_and_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise Hud + OverlaySurface passthrough state machine without opening a real display."""
    from popoff.hud import app as hud_app

    class _FakeSurface:
        def __init__(self) -> None:
            self.regions: list[list[tuple[int, int, int, int]]] = []

        def set_input_region(self, reg: cairo.Region) -> None:
            rects = []
            for i in range(reg.num_rectangles()):
                r = reg.get_rectangle(i)
                rects.append((r.x, r.y, r.width, r.height))
            self.regions.append(rects)

    class _FakeWin:
        def __init__(self, surf: _FakeSurface) -> None:
            self._surf = surf
            self._mapped = True
            self._visible = True
            self.draws = 0

        def get_surface(self) -> _FakeSurface:
            return self._surf

        def get_mapped(self) -> bool:
            return self._mapped

        def get_visible(self) -> bool:
            return self._visible

        def set_visible(self, v: bool) -> None:
            self._visible = v

        def present(self) -> None:
            self._visible = True

        def queue_draw(self) -> None:
            self.draws += 1

    class _FakeShell:
        def __init__(self) -> None:
            self._opacity = 1.0
            self.classes: set[str] = set()

        def get_css_classes(self) -> list[str]:
            return list(self.classes)

        def add_css_class(self, c: str) -> None:
            self.classes.add(c)

        def remove_css_class(self, c: str) -> None:
            self.classes.discard(c)

        def set_opacity(self, a: float) -> None:
            self._opacity = a

        def get_opacity(self) -> float:
            return self._opacity

        def compute_bounds(self, _rel: Any) -> tuple[bool, Any]:
            rect = SimpleNamespace(
                origin=SimpleNamespace(x=14.0, y=10.0),
                size=SimpleNamespace(width=420.0, height=44.0),
            )
            return True, rect

    class _FakeDrawArea:
        def __init__(self) -> None:
            self.draws = 0

        def queue_draw(self) -> None:
            self.draws += 1

    # Stub GLib timers/idles and Gdk.Display.sync so no GTK main loop is needed
    synced: list[int] = []
    monkeypatch.setattr(hud_app.GLib, "idle_add", lambda _fn, *_a: 0)
    monkeypatch.setattr(hud_app.GLib, "timeout_add", lambda _ms, _fn, *_a: 0)
    monkeypatch.setattr(hud_app.Hud, "_sync_display", staticmethod(lambda: synced.append(1)))

    pill_surf = _FakeSurface()
    ov_surf = _FakeSurface()
    pill_win = _FakeWin(pill_surf)
    ov_win = _FakeWin(ov_surf)

    hud = hud_app.Hud.__new__(hud_app.Hud)
    hud.model = HudModel(focused_monitor="DP-3")
    hud.model.add_annotation({"id": "c1", "kind": "card", "text": "Notice", "monitor": "DP-3"})
    hud.view = hud.model.view()
    hud.accept_input = False
    hud.current_monitor_name = "DP-3"
    hud.monitor_name = "DP-3"
    hud.current_bar_anchor = "top-center"
    hud.current_kbd_on_demand = False
    hud._last_pill_region = "unset"
    hud.pending_hides = {}
    hud.pending_passthroughs = {}
    hud.pill = pill_win  # type: ignore[assignment]
    hud.shell = _FakeShell()  # type: ignore[assignment]
    hud.keeper = _FakeDrawArea()  # type: ignore[assignment]
    sent_acks: list[dict[str, Any]] = []
    upward: list[dict[str, Any]] = []
    hud.send = lambda **kw: sent_acks.append(kw)  # type: ignore[method-assign]
    hud.emit_upward = lambda ev: upward.append(ev)  # type: ignore[method-assign]

    ov = hud_app.OverlaySurface.__new__(hud_app.OverlaySurface)
    ov.hud = hud
    ov.connector = "DP-3"
    ov.win = ov_win  # type: ignore[assignment]
    ov.area = _FakeDrawArea()  # type: ignore[assignment]
    ov.hits = [HitTarget("dismiss", "c1", 260, 120, 30, 30)]
    ov._last_hit_sig = None
    ov.hovered = ("dismiss", "c1")
    ov.geometry = lambda: (0, 600, 5120, 1440)  # type: ignore[method-assign]
    hud.overlays = {"DP-3": ov}

    # Replace render() with the input-region + opacity + overlay sync core (skip widget label/CSS plumbing)
    def _light_render() -> None:
        v = hud.model.view()
        hud.view = v
        hud.shell.set_opacity(0.0 if v.hidden else 1.0)
        hud._apply_pill_input_region()
        hud.keeper.queue_draw()
        hud._sync_overlay_windows(v)

    hud.render = _light_render  # type: ignore[method-assign]
    hud.render()
    assert pill_surf.regions[-1] == [(14, 10, 420, 44)]
    assert ov_surf.regions[-1] == [(260, 120, 30, 30)]

    # Enter passthrough: pill stays visually opaque (opacity 1.0!), BOTH surfaces get empty input regions
    hud._on_event({"kind": "hud", "data": {"op": "passthrough_on", "id": 7}})
    assert hud.shell.get_opacity() == 1.0
    assert pill_surf.regions[-1] == []
    assert ov_surf.regions[-1] == []
    assert ov.hovered is None
    assert sent_acks == []  # must NOT ack until both windows complete 2 frame ticks + display sync

    # Defense-in-depth: button/overlay click handlers ignore clicks while passthrough is active
    hud._on_stop_clicked(None)  # type: ignore[arg-type]
    hud._on_mic_clicked(None)  # type: ignore[arg-type]
    ov._on_click(None, 1, 270, 130)
    assert upward == []
    assert "c1" in hud.model.annotations

    # Frame tick 1 on both windows -> still not acked
    hud._count_tick(pill_win)  # type: ignore[arg-type]
    hud._count_tick(ov_win)  # type: ignore[arg-type]
    assert sent_acks == []
    assert synced == []

    # Frame tick 2 on pill only -> still waiting for overlay window tick 2
    hud._count_tick(pill_win)  # type: ignore[arg-type]
    assert sent_acks == []

    # Frame tick 2 on overlay -> syncs Wayland display and emits passthrough_ready
    hud._count_tick(ov_win)  # type: ignore[arg-type]
    assert len(synced) == 1
    assert sent_acks == [{"op": "passthrough_ready", "id": 7, "via": "frame", "wins": 2}]

    # Exit passthrough -> restores exact pill and overlay interactive input regions immediately
    hud._on_event({"kind": "hud", "data": {"op": "passthrough_off", "id": 7}})
    assert pill_surf.regions[-1] == [(14, 10, 420, 44)]
    assert ov_surf.regions[-1] == [(260, 120, 30, 30)]

    # Pending passthrough cancelled before ticks finish must not emit a stale ack later
    sent_acks.clear()
    hud._on_event({"kind": "hud", "data": {"op": "passthrough_on", "id": 8}})
    hud._on_event({"kind": "hud", "data": {"op": "passthrough_off", "id": 8}})
    hud._count_tick(pill_win)  # type: ignore[arg-type]
    hud._count_tick(ov_win)  # type: ignore[arg-type]
    hud._count_tick(pill_win)  # type: ignore[arg-type]
    hud._count_tick(ov_win)  # type: ignore[arg-type]
    assert sent_acks == []


# ── 2. HudProcess overlap, fast-path skip, cancellation, disconnect & error restore ──


def test_hud_process_overlaps_interactive_rect_and_fast_skip() -> None:
    bus = EventBus()
    hp = _connected_hud(bus, ack_timeout_s=0.05)

    async def go() -> None:
        # 1. Exact Wireshark Stop button coordinates underneath top-center HUD pill on DP-3 [0, 600, 5120, 1440]
        wireshark_stop = GRect(2613 - 2, 638 - 2, 5, 5)
        assert hp.overlaps_interactive_rect(wireshark_stop) is True

        # 2. Click clear of HUD pill (even with an active legacy target Ring right on the click point!) skips RPC
        hp._mirror.apply({"kind": "target", "data": {"rect": [800, 1100, 120, 40], "label": "Submit"}})
        clear_pt = GRect(860 - 2, 1120 - 2, 5, 5)
        assert hp.overlaps_rect(clear_pt) is True  # screenshots still hide the visible ring
        assert hp.overlaps_interactive_rect(clear_pt) is False  # ring is 100% click-through -> no passthrough needed!
        before = len(bus.history)
        async with hp.passthrough(clear_pt):
            pass
        assert len(bus.history) == before
        assert hp.passthrough_skipped == 1

        # 3. Dismissible overlay annotation on DP-1 triggers passthrough at its hit region, skips away from it
        hp._mirror.apply({"kind": "overlay_add", "data": {
            "id": "card-dp1", "kind": "card", "title": "Info", "text": "Hello", "monitor": "DP-1",
            "style": {"anchor": "top_left"},
        }})
        assert hp.overlaps_interactive_rect(GRect(5300, 180, 5, 5)) is True
        assert hp.overlaps_interactive_rect(GRect(5300, 2200, 5, 5)) is False

        # 4. Spotlight interactive check only covers dismissible cutout region (not the whole dimmed monitor!)
        hp._mirror.clear_all_annotations()
        hp._mirror.apply({"kind": "overlay_add", "data": {
            "id": "spot-1", "kind": "spotlight", "rect": [5500, 1000, 200, 80], "monitor": "DP-1", "dismissible": True,
        }})
        assert hp.overlaps_interactive_rect(GRect(5600, 1020, 5, 5)) is True
        assert hp.overlaps_interactive_rect(GRect(5250, 2400, 5, 5)) is False

        # 5. Non-dismissible circle annotation has zero hit regions -> skips passthrough
        hp._mirror.clear_all_annotations()
        hp._mirror.apply({"kind": "overlay_add", "data": {
            "id": "c-nodismiss", "kind": "circle", "rect": [5500, 1000, 100, 100],
            "monitor": "DP-1", "dismissible": False,
        }})
        assert hp.overlaps_interactive_rect(GRect(5550, 1050, 5, 5)) is False

        # 6. Unknown monitor geometry -> conservatively returns True
        hp_unknown = _connected_hud(EventBus(), layout_fn=lambda: Layout(()))
        assert hp_unknown.overlaps_interactive_rect(GRect(500, 500, 5, 5)) is True

    asyncio.run(go())


def test_edge_clamped_long_label_dismiss_hits_covered_against_real_renderer() -> None:
    """Every dismiss X pixel rendered by real render_monitor_overlay near monitor edges with long wrapped labels
    and varied font scales must be covered by HudProcess.overlaps_interactive_rect."""
    from popoff.hud.canvas import render_monitor_overlay

    mon = Monitor("DP-3", GRect(0, 600, 5120, 1440), 0, 1.0, focused=True, active_workspace="1")
    lay = Layout((mon,))
    long_label = (
        "Click this tiny control near the monitor edge to verify wrapped label pill clamping "
        "never pushes the X dismiss button outside interactive passthrough bounds"
    )
    cases: list[tuple[str, dict[str, Any]]] = [
        ("highlight-left-1.0", {"kind": "highlight", "rect": [0, 900, 8, 8], "label": long_label, "font_scale": 1.0}),
        ("highlight-left-1.25", {"kind": "highlight", "rect": [0, 900, 8, 8], "label": long_label, "font_scale": 1.25}),
        ("highlight-left-1.65", {"kind": "highlight", "rect": [0, 900, 8, 8], "label": long_label, "font_scale": 1.65}),
        ("ring-left-1.25", {"kind": "ring", "rect": [0, 900, 8, 8], "label": long_label, "font_scale": 1.25}),
        ("circle-left-1.25", {"kind": "circle", "point": [4, 904], "radius": 6, "label": long_label, "font_scale": 1.25}),
        ("arrow-left-1.0", {"kind": "arrow", "from_pt": [5, 1200], "to_pt": [120, 1260], "label": long_label, "font_scale": 1.0}),
        ("arrow-left-1.25", {"kind": "arrow", "from_pt": [5, 1200], "to_pt": [120, 1260], "label": long_label, "font_scale": 1.25}),
        ("arrow-nofrom-left-1.25", {"kind": "arrow", "to_pt": [5, 1200], "label": long_label, "font_scale": 1.25}),
        ("step-left-1.25", {"kind": "step", "step": 1, "rect": [0, 900, 8, 8], "label": long_label, "font_scale": 1.25}),
        ("spotlight-left-1.25", {"kind": "spotlight", "rect": [0, 900, 8, 8], "label": long_label, "font_scale": 1.25}),
        ("highlight-top-1.25", {"kind": "highlight", "rect": [120, 602, 8, 8], "label": long_label, "font_scale": 1.25}),
        ("highlight-bottom-1.25", {"kind": "highlight", "rect": [120, 2030, 8, 8], "label": long_label, "font_scale": 1.25}),
        ("highlight-right-1.25", {"kind": "highlight", "rect": [5110, 1200, 8, 8], "label": long_label, "font_scale": 1.25}),
    ]

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, mon.rect.w, mon.rect.h)
    ctx = cairo.Context(surf)
    now = time.monotonic()

    for name, payload in cases:
        bus = EventBus()
        hp = _connected_hud(bus, layout_fn=lambda: lay)
        hp._mirror.apply({"kind": "overlay_add", "data": {"id": name, "monitor": "DP-3", "dismissible": True, **payload}}, now=now)
        hits = render_monitor_overlay(
            ctx,
            mon.name,
            (mon.rect.x, mon.rect.y, mon.rect.w, mon.rect.h),
            hp._mirror.view(now=now),
            now=now,
            fallback_monitor=True,
        )
        assert hits, f"{name}: expected at least one dismiss HitTarget from render_monitor_overlay"
        for h in hits:
            gx, gy = mon.rect.x + h.x, mon.rect.y + h.y
            sample_pts = (
                (gx, gy),
                (gx + h.w - 1, gy),
                (gx, gy + h.h - 1),
                (gx + h.w - 1, gy + h.h - 1),
                (gx + h.w // 2, gy + h.h // 2),
            )
            for px, py in sample_pts:
                assert hp.overlaps_interactive_rect(GRect(px, py, 1, 1)), (
                    f"{name}: HitTarget {h} global pixel ({px},{py}) missed by overlaps_interactive_rect"
                )


def test_passthrough_restore_dwell_runs_only_when_entered_and_ack_margin() -> None:
    """Post-emit settle dwell runs only when passthrough actually entered (zero cost when skipped or cancelled
    pre-body), and default ack_timeout_s leaves comfortable headroom over the 220 ms HUD fallback timer."""
    default_hp = HudProcess(_sess(), EventBus(), monitor="DP-3", layout_fn=_layout)
    assert default_hp.ack_timeout_s >= 0.35
    assert default_hp.passthrough_restore_delay_s > 0.0

    async def go() -> None:
        bus = EventBus()
        hp = _connected_hud(bus, ack_timeout_s=1.0, passthrough_restore_delay_s=0.045)

        # 1. Non-overlapping click skips passthrough AND skips the restore dwell (0 ms fast path)
        clear_pt = GRect(600, 1400, 5, 5)
        t0 = time.monotonic()
        async with hp.passthrough(clear_pt):
            pass
        dt_skip = time.monotonic() - t0
        assert dt_skip < 0.02, f"expected zero dwell on skipped passthrough, took {dt_skip * 1000:.1f} ms"
        assert hp.passthrough_skipped == 1
        assert [e for e in bus.history if e.kind == "hud"] == []

        # 2. Overlapping click holds passthrough open for passthrough_restore_delay_s before emitting passthrough_off
        pill_pt = GRect(2611, 636, 5, 5)

        async def _ack_soon() -> None:
            await _until(lambda: len(hp._passthrough_waiting) == 1)
            hp.on_ack({"op": "passthrough_ready", "id": next(iter(hp._passthrough_waiting)), "via": "frame"})

        acker = asyncio.create_task(_ack_soon())
        body_done_t = 0.0
        async with hp.passthrough(pill_pt):
            body_done_t = time.monotonic()
        off_t = time.monotonic()
        await acker
        assert (off_t - body_done_t) >= 0.038, f"expected restore dwell before passthrough_off, got {(off_t - body_done_t) * 1000:.1f} ms"
        assert [e.data["op"] for e in bus.history if e.kind == "hud"] == ["passthrough_on", "passthrough_off"]

        # 3. Task cancelled before entering body skips restore dwell and still immediately emits passthrough_off
        bus.history.clear()

        async def _cancel_me() -> None:
            async with hp.passthrough(pill_pt):
                pass

        task = asyncio.create_task(_cancel_me())
        await _until(lambda: len(hp._passthrough_waiting) == 1)
        t_cancel = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (time.monotonic() - t_cancel) < 0.025
        assert [e.data["op"] for e in bus.history if e.kind == "hud"] == ["passthrough_on", "passthrough_off"]

    asyncio.run(go())


def test_hud_process_passthrough_cancellation_disconnect_and_exception_restore() -> None:
    async def go() -> None:
        bus = EventBus()
        hp = _connected_hud(bus, ack_timeout_s=5.0)
        pill_pt = GRect(2611, 636, 5, 5)

        # 1. Task cancellation mid-wait propagates CancelledError and still emits passthrough_off
        entered = False

        async def _cancelled_op() -> None:
            nonlocal entered
            async with hp.passthrough(pill_pt):
                entered = True

        t = asyncio.create_task(_cancelled_op())
        await _until(lambda: len(hp._passthrough_waiting) == 1)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert entered is False
        assert hp.passthrough_timeouts == 0
        assert [e.data["op"] for e in bus.history if e.kind == "hud"] == ["passthrough_on", "passthrough_off"]

        # 2. Exception raised inside passthrough body still emits passthrough_off
        bus.history.clear()

        async def _ack_soon() -> None:
            await _until(lambda: len(hp._passthrough_waiting) == 1)
            req_id = next(iter(hp._passthrough_waiting))
            hp.on_ack({"op": "passthrough_ready", "id": req_id, "via": "frame"})

        acker = asyncio.create_task(_ack_soon())
        with pytest.raises(RuntimeError, match="boom"):
            async with hp.passthrough(pill_pt):
                raise RuntimeError("boom")
        await acker
        assert [e.data["op"] for e in bus.history if e.kind == "hud"] == ["passthrough_on", "passthrough_off"]
        assert len(hp.passthrough_ms) == 1

        # 3. HUD disconnect (_fail_pending) unblocks passthrough cleanly and still emits passthrough_off
        bus.history.clear()
        ran = False

        async def _disconnect_op() -> None:
            nonlocal ran
            async with hp.passthrough(pill_pt):
                ran = True

        t2 = asyncio.create_task(_disconnect_op())
        await _until(lambda: len(hp._passthrough_waiting) == 1)
        hp._fail_pending()
        await t2
        assert ran is True
        assert hp.passthrough_timeouts == 1
        assert [e.data["op"] for e in bus.history if e.kind == "hud"] == ["passthrough_on", "passthrough_off"]

    asyncio.run(go())


# ── 3. DesktopEngine pointer actuation integration tests ──


class _FakeHypr:
    def __init__(self, layout: Layout, client: Client) -> None:
        self.layout = layout
        self.client = client
        self._cursor = GPoint(100, 1000)

    def monitors(self) -> list[Monitor]:
        return list(self.layout.monitors)

    def clients(self) -> list[Client]:
        return [self.client]

    def active_client(self) -> Client:
        return self.client

    def cursor(self) -> GPoint:
        return self._cursor

    def move_cursor(self, p: GPoint) -> None:
        self._cursor = p

    def layers(self) -> list[Any]:
        return []


def _make_engine(hud: HudProcess, client: Client, *, trace: list[str] | None = None) -> tuple[DesktopEngine, RecordingBackend]:
    lay = _layout()
    hypr = _FakeHypr(lay, client)
    backend = RecordingBackend(hypr)  # type: ignore[arg-type]
    if trace is not None:
        orig_move = backend.move
        orig_btn = backend.button
        orig_wheel = backend.wheel

        def _move(p: GPoint) -> None:
            trace.append(f"move:{p.x},{p.y}")
            orig_move(p)

        def _btn(c: int, down: bool) -> None:
            trace.append(f"btn:{c}:{'down' if down else 'up'}")
            orig_btn(c, down)

        def _wheel(dy: int, dx: int = 0) -> None:
            trace.append(f"wheel:{dy},{dx}")
            orig_wheel(dy, dx)

        backend.move = _move  # type: ignore[method-assign]
        backend.button = _btn  # type: ignore[method-assign]
        backend.wheel = _wheel  # type: ignore[method-assign]

    eng = DesktopEngine.__new__(DesktopEngine)
    eng.session = _sess()
    eng.ipc = hypr  # type: ignore[assignment]
    eng.events = SimpleNamespace(wait_quiet=lambda *a, **kw: (0.0, True), since=lambda *a: [], stop=lambda *a: None)  # type: ignore[assignment]
    eng.bus = hud.bus
    eng.epoch = EpochClock()
    eng.redactor = None
    eng.reader = SimpleNamespace(read=lambda *a, **kw: None, read_gen=1)  # type: ignore[assignment]
    eng.capture = SimpleNamespace(overlay=hud)  # type: ignore[assignment]
    eng.actuator = Actuator(backend, hypr, lambda: lay, eng.epoch, drag_step_s=0.0, double_click_gap_s=0.0)  # type: ignore[arg-type]
    eng.watch = SimpleNamespace(
        is_active=False,
        arm=lambda: None,
        disarm=lambda: None,
        expect_transition=lambda: None,
        mark_synthetic=lambda: None,
        check_now=lambda: False,
        begin_turn=lambda: 1,
        end_turn=lambda *_a: None,
    )  # type: ignore[assignment]
    eng.tier0 = None  # type: ignore[assignment]
    eng.decider = None
    eng.grounder = None
    eng.prefer_semantic = False
    eng.decision_cap = 150
    eng.recorder = None
    eng.state = "idle"
    eng._last_obs = None
    eng._text_field = None
    eng._text_field_sensitive = False
    eng._refs_pinned = 0
    eng._popup_hint = None
    eng._state_turn_token = 0
    eng._confirm_suspended = False
    eng._settled_rr = None
    eng._pre_resolved = None
    eng._act_seq = 0
    eng.last_act_at = None
    eng._baseline = None
    eng._last_fast = None
    eng.pause_gen = 0
    eng.pause_listeners = ()
    eng.warm = None
    return eng, backend


def test_engine_pointer_actions_passthrough_ordering_all_kinds_and_fast_skip() -> None:
    """Every overlapping pointer action (Click/mods/Hover/Scroll/Drag/Slider) commits passthrough BEFORE emitting input
    and restores afterward; non-overlapping actions & keyboard actions skip passthrough completely."""
    wireshark = Client("0xws", 42, "wireshark", "Wireshark", GRect(0, 600, 5120, 1440), "1", 0, False, 0)
    trace: list[str] = []
    bus = EventBus()
    hp = _connected_hud(bus, ack_timeout_s=0.5)
    eng, _backend = _make_engine(hp, wireshark, trace=trace)

    # Simulate the HUD child acknowledging passthrough_on asynchronously after recording the event order
    async def _hud_responder(q: asyncio.Queue[Any]) -> None:
        try:
            while True:
                ev = await q.get()
                if ev.kind == "hud":
                    op = ev.data.get("op")
                    req_id = int(ev.data.get("id") or 0)
                    if op == "passthrough_on":
                        trace.append(f"hud:passthrough_on:{req_id}")
                        await asyncio.sleep(0.005)
                        trace.append(f"hud:passthrough_ready:{req_id}")
                        hp.on_ack({"op": "passthrough_ready", "id": req_id, "via": "frame"})
                    elif op == "passthrough_off":
                        trace.append(f"hud:passthrough_off:{req_id}")
        finally:
            bus.unsubscribe(q)

    async def go() -> None:
        q = bus.subscribe()
        resp = asyncio.create_task(_hud_responder(q))
        try:
            ep = eng.epoch.current

            # 1. Click directly under HUD bar (Wireshark Stop at (2613, 638)) with modifier + double click
            trace.clear()
            await eng.act(Click(GPoint(2613, 638), ep, button="left", count=2, modifiers=("ctrl",),
                                target_client=wireshark.address, target_rect=wireshark.rect))
            await asyncio.sleep(0.01)
            assert trace[0].startswith("hud:passthrough_on:")
            assert trace[1].startswith("hud:passthrough_ready:")
            assert trace[2] == "move:2613,638"
            assert trace[-1].startswith("hud:passthrough_off:")

            # 2. Hover overlapping HUD bar
            trace.clear()
            await eng.act(Hover(GPoint(2560, 640), ep, target_client=wireshark.address, target_rect=wireshark.rect))
            await asyncio.sleep(0.01)
            assert trace[0].startswith("hud:passthrough_on:")
            assert trace[1].startswith("hud:passthrough_ready:")
            assert trace[2] == "move:2560,640"
            assert trace[-1].startswith("hud:passthrough_off:")

            # 3. Scroll overlapping HUD bar
            trace.clear()
            await eng.act(Scroll(GPoint(2560, 640), ep, dy=3, dx=0))
            await asyncio.sleep(0.01)
            assert trace[0].startswith("hud:passthrough_on:")
            assert trace[1].startswith("hud:passthrough_ready:")
            assert "wheel:3,0" in trace[2:-1]
            assert trace[-1].startswith("hud:passthrough_off:")

            # 4. Drag whose start and end are OUTSIDE the pill on opposite sides, but whose path crosses the pill!
            trace.clear()
            await eng.act(Drag(GPoint(1500, 640), GPoint(3600, 640), ep, steps=4,
                               target_client=wireshark.address, target_rect=wireshark.rect,
                               end_client=wireshark.address, end_rect=wireshark.rect))
            await asyncio.sleep(0.01)
            assert trace[0].startswith("hud:passthrough_on:")
            assert trace[1].startswith("hud:passthrough_ready:")
            assert trace[2] == "move:1500,640"
            assert trace[-1].startswith("hud:passthrough_off:")

            # 5. Slider pointer click via set_slider() under the HUD bar
            trace.clear()
            slider_cand = Candidate(1, "slider", "Zoom", GRect(2400, 625, 240, 24), value="50%")
            eng.reader = SimpleNamespace(
                read=lambda *_a, **_kw: SimpleNamespace(
                    candidates=[slider_cand], total_nodes=1, screen_hash="h1", walk_ms=1.0,
                    wake_rounds=0, geom_ok=True, read_gen=1, popup_rect=None,
                ),
                read_gen=1,
            )  # type: ignore[assignment]
            res = await eng.set_slider("Zoom", 75.0, ep, settle_mode="none")
            await asyncio.sleep(0.01)
            assert res.ok
            assert trace[0].startswith("hud:passthrough_on:")
            assert trace[1].startswith("hud:passthrough_ready:")
            assert any(t.startswith("move:") for t in trace[2:-1])
            assert trace[-1].startswith("hud:passthrough_off:")

            # 6. Click overlapping an interactive overlay card's dismiss area triggers passthrough
            hp._mirror.apply({"kind": "overlay_add", "data": {
                "id": "note1", "kind": "card", "title": "Note", "text": "Body",
                "monitor": "DP-3", "style": {"anchor": "bottom_right"},
            }})
            trace.clear()
            await eng.act(Click(GPoint(4900, 1800), ep, target_client=wireshark.address, target_rect=wireshark.rect))
            await asyncio.sleep(0.01)
            assert trace[0].startswith("hud:passthrough_on:")
            assert trace[1].startswith("hud:passthrough_ready:")
            assert trace[-1].startswith("hud:passthrough_off:")
            hp._mirror.clear_all_annotations()

            # 7. Fast path: pointer action clear of HUD/overlay (even with active legacy target ring) skips passthrough!
            hp._mirror.apply({"kind": "target", "data": {"rect": [500, 1400, 120, 40], "label": "Apply"}})
            skips_before = hp.passthrough_skipped
            trace.clear()
            await eng.act(Click(GPoint(560, 1420), ep, target_client=wireshark.address, target_rect=wireshark.rect))
            await asyncio.sleep(0.01)
            assert hp.passthrough_skipped == skips_before + 1
            assert not any(t.startswith("hud:passthrough_") for t in trace)
            assert trace[0] == "move:560,1420"

            # 8. Non-pointer action (Key) never triggers passthrough
            trace.clear()
            await eng.act(Key(("ctrl", "s"), ep))
            await asyncio.sleep(0.01)
            assert not any(t.startswith("hud:passthrough_") for t in trace)
        finally:
            resp.cancel()
            with pytest.raises(asyncio.CancelledError):
                await resp

    asyncio.run(go())


def test_engine_pointer_passthrough_restores_on_guard_failure_takeover_and_cancel() -> None:
    """GuardFailed, human takeover during passthrough wait, and epoch cancellation all emit passthrough_off and
    never emit input after cancel/takeover."""
    win = Client("0x1", 42, "app", "App", GRect(0, 600, 5120, 1440), "1", 0, False, 0)
    bus = EventBus()
    hp = _connected_hud(bus, ack_timeout_s=0.5)
    eng, backend = _make_engine(hp, win)

    async def go() -> None:
        # 1. GuardFailed (window moved/wrong rect) -> still restores passthrough_off
        bus.history.clear()

        async def _ack_once() -> None:
            await _until(lambda: len(hp._passthrough_waiting) == 1)
            hp.on_ack({"op": "passthrough_ready", "id": next(iter(hp._passthrough_waiting)), "via": "frame"})

        t_ack = asyncio.create_task(_ack_once())
        with pytest.raises(GuardFailed):
            await eng.act(Click(GPoint(2613, 638), eng.epoch.current,
                                target_client=win.address, target_rect=GRect(0, 600, 1000, 500)))
        await t_ack
        assert [e.data["op"] for e in bus.history if e.kind == "hud"] == ["passthrough_on", "passthrough_off"]
        assert backend.log == []

        # 2. Human takeover during passthrough wait -> raises Paused, emits ZERO pointer events, restores passthrough_off
        bus.history.clear()
        backend.log.clear()

        async def _takeover_mid_wait() -> None:
            await _until(lambda: len(hp._passthrough_waiting) == 1)
            req_id = next(iter(hp._passthrough_waiting))
            eng.pause("human moved mouse")
            hp.on_ack({"op": "passthrough_ready", "id": req_id, "via": "frame"})

        t_to = asyncio.create_task(_takeover_mid_wait())
        with pytest.raises(Paused):
            await eng.act(Click(GPoint(2613, 638), eng.epoch.current, target_client=win.address, target_rect=win.rect))
        await t_to
        assert [e.data["op"] for e in bus.history if e.kind == "hud"] == ["passthrough_on", "passthrough_off"]
        assert backend.log == []
        eng.resume()

        # 3. Epoch cancel during passthrough wait -> raises StaleEpoch, emits ZERO pointer events, restores passthrough_off
        bus.history.clear()
        backend.log.clear()

        async def _cancel_mid_wait() -> None:
            await _until(lambda: len(hp._passthrough_waiting) == 1)
            req_id = next(iter(hp._passthrough_waiting))
            eng.cancel("stop word")
            hp.on_ack({"op": "passthrough_ready", "id": req_id, "via": "frame"})

        t_cn = asyncio.create_task(_cancel_mid_wait())
        with pytest.raises(StaleEpoch):
            await eng.act(Click(GPoint(2613, 638), eng.epoch.current, target_client=win.address, target_rect=win.rect))
        await t_cn
        assert [e.data["op"] for e in bus.history if e.kind == "hud"] == ["passthrough_on", "passthrough_off"]
        assert backend.log == []

    asyncio.run(go())


# ── 4. Real NestedDesktop GTK4 + gtk4-layer-shell + Hyprland E2E regression test ──


def _nested_prereqs_ok() -> bool:
    for bin_name in ("sway", "Hyprland", "hyprctl", "grim", "dbus-daemon"):
        if shutil.which(bin_name) is None:
            return False
    return Path(LAYER_SHELL_LIB).exists()


def _hypr_layers(env: dict[str, str]) -> dict[str, Any]:
    out = subprocess.run(["hyprctl", "-j", "layers"], env=env, capture_output=True, text=True, timeout=5).stdout
    return json.loads(out or "{}")


def _find_layer(layers: dict[str, Any], namespace: str) -> tuple[str, dict[str, Any]] | None:
    for mon_name, mdata in layers.items():
        for entries in (mdata.get("levels") or {}).values():
            for entry in entries:
                if entry.get("namespace") == namespace:
                    return mon_name, entry
    return None


def _grim_png(env: dict[str, str], rect: tuple[int, int, int, int], path: Path) -> None:
    x, y, w, h = rect
    subprocess.run(
        ["grim", "-g", f"{x},{y} {w}x{h}", "-t", "png", str(path)],
        env=env,
        check=True,
        capture_output=True,
        timeout=5,
    )


def _img_diff_ratio(p1: Path, p2: Path) -> float:
    from PIL import Image, ImageChops

    a = Image.open(p1).convert("RGB")
    b = Image.open(p2).convert("RGB")
    diff = ImageChops.difference(a, b)
    raw = diff.tobytes()
    total = len(raw) // 3
    changed = sum(1 for i in range(0, len(raw), 3) if raw[i] > 4 or raw[i + 1] > 4 or raw[i + 2] > 4)
    return changed / max(1, total)


_UNDERNEATH_APP_SCRIPT = """
import sys
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

def on_activate(app):
    win = Gtk.ApplicationWindow(application=app, title="UnderneathTarget")
    win.maximize()
    box = Gtk.Box()
    box.set_hexpand(True)
    box.set_vexpand(True)
    click = Gtk.GestureClick()
    click.set_button(1)
    click.connect("pressed", lambda _g, _n, x, y: print(f"CLICK {int(x)} {int(y)}", flush=True))
    box.add_controller(click)
    win.set_child(box)
    win.present()
    print("READY", flush=True)

app = Gtk.Application(application_id=None)
app.connect("activate", on_activate)
sys.exit(app.run([]))
"""


@pytest.mark.skipif(not _nested_prereqs_ok(), reason="NestedDesktop prerequisites (sway/Hyprland/grim/layer-shell) missing")
def test_nested_desktop_pointer_passthrough_reaches_underneath_without_flicker(tmp_path: Path) -> None:
    """Real GTK4 + gtk4-layer-shell HUD in isolated NestedDesktop: pointer actions under the HUD Stop button and
    under an overlay X dismiss button pass straight through to the app underneath with zero visual flicker, and
    normal HUD/overlay interactivity restores cleanly afterward."""
    from popoff.actuate.backends.virtual import VirtualBackend
    from popoff.bench.nested import NestedDesktop
    from popoff.hud.canvas import render_monitor_overlay
    from popoff.hypr.ipc import HyprIPC

    BTN_LEFT = 0x110

    def _click(vb: VirtualBackend, p: GPoint) -> None:
        vb.move(p)
        vb.sync()
        vb.button(BTN_LEFT, True)
        vb.sync()
        time.sleep(0.03)
        vb.button(BTN_LEFT, False)
        vb.sync()

    class _MinEngine:
        def __init__(self) -> None:
            self.bus = EventBus()
            self.state = "listening"

        def cancel(self, reason: str = "cancel") -> int:
            return 1

        def panic(self) -> int:
            return 1

        def pause(self, reason: str = "paused") -> None:
            self.state = "paused_by_human"

        def resume(self) -> None:
            self.state = "listening"

        def set_state(self, s: str) -> None:
            self.state = s
            self.bus.emit("state", state=s)

    async def go() -> None:
        nd = NestedDesktop()
        srv = None
        hp = None
        vb = None
        target_proc = None
        target_clicks: list[tuple[int, int]] = []
        target_ready = asyncio.Event()

        async def _read_target(proc: asyncio.subprocess.Process) -> None:
            assert proc.stdout is not None
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                txt = line.decode("utf-8", errors="replace").strip()
                if txt == "READY":
                    target_ready.set()
                elif txt.startswith("CLICK "):
                    parts = txt.split()
                    if len(parts) == 3:
                        target_clicks.append((int(parts[1]), int(parts[2])))

        reader_task = None
        try:
            session = nd.start()
            env = session.child_env()
            ipc = HyprIPC(session)
            vb = VirtualBackend(session, ipc)
            mons = {m.name: m for m in ipc.monitors()}
            m2 = mons["HEADLESS-2"]

            # Launch a real maximized GTK4 target window on HEADLESS-2 underneath the HUD
            target_proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", _UNDERNEATH_APP_SCRIPT,
                env=session.child_env(GDK_BACKEND="wayland"),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            reader_task = asyncio.create_task(_read_target(target_proc))
            await asyncio.wait_for(target_ready.wait(), timeout=8.0)
            await _until(lambda: any("UnderneathTarget" in c.title for c in ipc.clients()), timeout=6.0)
            await asyncio.sleep(0.25)

            # Capture baseline of the top-center bar region with only the target window (no HUD yet)
            bar_rect = (m2.rect.x + m2.rect.w // 2 - 420, m2.rect.y, 840, 130)
            base_bar = tmp_path / "base_bar.png"
            _grim_png(env, bar_rect, base_bar)

            eng = _MinEngine()
            hp = HudProcess(
                session,
                eng.bus,
                monitor="HEADLESS-2",
                log_path=tmp_path / "hud.log",
                layout_fn=lambda: Layout(tuple(ipc.monitors())),
            )
            srv = ControlServer(eng, session.runtime_dir, on_ack=hp.on_ack)  # type: ignore[arg-type]
            await srv.start()
            hud_events: list[dict[str, Any]] = []
            hp.on_event(hud_events.append)

            await hp.start()
            assert await hp.wait_connected(10.0)
            eng.set_state("acting")
            eng.bus.emit("action", phrase="Stop the Wireshark capture")
            await asyncio.sleep(0.35)

            found = _find_layer(_hypr_layers(env), "popoff-hud")
            assert found is not None and found[0] == "HEADLESS-2"
            # Exact coordinates of PopOff's Stop button on the HUD pill
            from .test_hud_p3 import _hud_widget_center

            sx, sy = await _hud_widget_center(hp, env, "stop")
            stop_rect = GRect(sx - 2, sy - 2, 5, 5)
            assert hp.overlaps_interactive_rect(stop_rect) is True

            # Test A: Inside passthrough(), HUD stays visually visible (zero flicker), Stop button is NOT clicked,
            # and the click passes cleanly through to UnderneathTarget!
            hud_events.clear()
            target_clicks.clear()
            pt_bar = tmp_path / "pt_bar.png"
            async with hp.passthrough(stop_rect):
                assert hp.passthrough_timeouts == 0
                await asyncio.to_thread(_grim_png, env, bar_rect, pt_bar)
                _click(vb, GPoint(sx, sy))
                await _until(lambda: len(target_clicks) == 1, timeout=3.0)
            assert _img_diff_ratio(pt_bar, base_bar) > 0.01, "HUD bar must remain visible during passthrough (zero flicker)"
            await asyncio.sleep(0.15)
            assert not any(e.get("type") == "stop_clicked" for e in hud_events), "HUD Stop button intercepted synthetic click!"

            # After passthrough exits, normal HUD interactivity is restored: clicking Stop emits stop_clicked!
            await asyncio.sleep(0.2)
            target_clicks.clear()
            hud_events.clear()
            _click(vb, GPoint(sx, sy))
            await _until(lambda: any(e.get("type") == "stop_clicked" for e in hud_events), timeout=4.0)
            assert target_clicks == []

            # Cursor is now ALREADY parked directly on the HUD Stop button: re-entering passthrough and clicking
            # the exact same coordinate (0-delta move) must STILL route cleanly to UnderneathTarget!
            hud_events.clear()
            target_clicks.clear()
            async with hp.passthrough(stop_rect):
                assert hp.passthrough_timeouts == 0
                _click(vb, GPoint(sx, sy))
                await _until(lambda: len(target_clicks) == 1, timeout=3.0)
            await asyncio.sleep(0.15)
            assert not any(e.get("type") == "stop_clicked" for e in hud_events)

            # Test B: Overlay X dismiss button passthrough -> reaches UnderneathTarget, does NOT dismiss overlay!
            eng.set_state("listening")
            hp.add_annotation("x-pt", "card", title="Keep Open", text="Do not dismiss during PopOff click.", anchor="top_left")
            await asyncio.sleep(0.35)
            s_probe = cairo.ImageSurface(cairo.FORMAT_ARGB32, m2.rect.w, m2.rect.h)
            probe_hits = render_monitor_overlay(
                cairo.Context(s_probe),
                "HEADLESS-2",
                (m2.rect.x, m2.rect.y, m2.rect.w, m2.rect.h),
                hp._mirror.view(),
                now=time.monotonic(),
                fallback_monitor=True,
            )
            xhit = next(h for h in probe_hits if h.ann_id == "x-pt" and h.action == "dismiss")
            x_pt = GPoint(m2.rect.x + xhit.x + xhit.w // 2, m2.rect.y + xhit.y + xhit.h // 2)
            x_rect = GRect(x_pt.x - 2, x_pt.y - 2, 5, 5)
            assert hp.overlaps_interactive_rect(x_rect) is True

            hud_events.clear()
            target_clicks.clear()
            async with hp.passthrough(x_rect):
                assert hp.passthrough_timeouts == 0
                _click(vb, x_pt)
                await _until(lambda: len(target_clicks) == 1, timeout=3.0)
            await asyncio.sleep(0.15)
            assert not any(e.get("type") == "overlay_dismissed" and e.get("id") == "x-pt" for e in hud_events)

            # After passthrough exits, clicking the exact same X dismiss button restores & dismisses cleanly!
            await asyncio.sleep(0.2)
            hud_events.clear()
            _click(vb, x_pt)
            await _until(lambda: any(e.get("type") == "overlay_dismissed" and e.get("id") == "x-pt" for e in hud_events), timeout=4.0)
        finally:
            if reader_task is not None:
                reader_task.cancel()
            if target_proc is not None and target_proc.returncode is None:
                target_proc.terminate()
                try:
                    await asyncio.wait_for(target_proc.wait(), 2.0)
                except TimeoutError:
                    target_proc.kill()
            if vb is not None:
                vb.close()
            if hp is not None:
                await hp.stop()
            if srv is not None:
                await srv.close()
            nd.stop()

    asyncio.run(go())
