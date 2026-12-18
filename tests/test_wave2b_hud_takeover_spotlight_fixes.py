"""Wave 2B regression tests:
1. HUD self-interaction exemption in TakeoverWatch + HudProcess helpers (owns_interactive_point, drawer_open) + Hud drag/hits.
2. Shared monitor-membership & unfocused-monitor spotlight suppression (canvas.py / model.py / process.py).
3. Short-reply overlay restyling & expiry TTL refresh (hud/model.py / hud/app.py / hud/process.py).
4. Quickshell IPC return values & DND control (tier0/router.py).
5. Private/incognito window title redaction in pre-focus target-window router (brain/target_window.py).
"""
from __future__ import annotations

import os
import time
from typing import Any

import pytest

from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.takeover import TakeoverWatch
from popoff.brain.brain import DeskContext, Win
from popoff.brain.target_window import (
    CURRENT,
    PRIVATE_TITLE_PLACEHOLDER,
    TargetWindowRouter,
    app_groups,
    build_question,
    is_private_window,
)
from popoff.capture.redact import PrivacyPolicy
from popoff.core.bus import EventBus
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Client, GPoint, GRect, Monitor, Usage
from popoff.hud.canvas import HitTarget, annotation_belongs_to_monitor
from popoff.hud.model import (
    SAY_CARD_ID,
    HudModel,
    annotation_belongs_to_monitor as model_annotation_belongs_to_monitor,
)
from popoff.hud.process import HudProcess
from popoff.hypr.events import HyprEvent
from popoff.hypr.geometry import Layout
from popoff.tier0.router import Tier0Router

from .conftest import FakeHypr


HOST = Session({"PATH": os.environ["PATH"]}, True, "host")
TEST_SESS = Session(
    {"WAYLAND_DISPLAY": "wayland-test", "XDG_RUNTIME_DIR": "/tmp", "HYPRLAND_INSTANCE_SIGNATURE": "t"},
    False,
    "test",
)


class _AliveProc:
    returncode = None


def _layout() -> Layout:
    return Layout((
        Monitor("DP-3", GRect(0, 600, 5120, 1440), 0, 1.0, focused=True, active_workspace="1"),
        Monitor("DP-1", GRect(5120, 0, 1440, 2560), 1, 1.0, focused=False, active_workspace="2"),
    ))


def _connected_hud(
    bus: EventBus | None = None,
    *,
    layout_fn: Any = None,
    with_geometry: bool = True,
) -> HudProcess:
    hp = HudProcess(
        TEST_SESS,
        bus or EventBus(),
        monitor="DP-3",
        ack_timeout_s=0.05,
        layout_fn=layout_fn or _layout,
    )
    hp.proc = _AliveProc()  # type: ignore[assignment]
    hp.connected = True
    if with_geometry:
        # Exact bar bounds inside the 680x200 surface at top-center of DP-3 (x=2220..2900, y=600..800):
        # shell local [110, 10, 460, 44] -> global [2330, 610, 460, 44]
        # caption local [110, 60, 460, 60] -> global [2330, 660, 460, 60] (click-through!)
        hp.on_ack({
            "op": "geometry",
            "surface": [680, 200],
            "shell": [110, 10, 460, 44],
            "caption": [110, 60, 460, 60],
            "anchor": "top-center",
            "monitor": "DP-3",
            "expanded": False,
            "tts": False,
        })
        # Surface placed by Hyprland at top-center of DP-3 with zero top bar reserve (y=600)
        hp._store_hud_layer((2220, 600, 680, 200))
    return hp


# ═══════════════════════════════════════════════════════════════════════════════
# 1. HUD self-interaction exemption in TakeoverWatch + HudProcess + Hud
# ═══════════════════════════════════════════════════════════════════════════════


def test_hud_process_owns_interactive_point_and_drawer_open() -> None:
    hp = _connected_hud()

    # Inside .hud-shell bar on DP-3 (global x=2330..2790, y=610..654) -> owned
    assert hp.owns_interactive_point(GPoint(2560, 632)) is True
    assert hp.owns_interactive_point((2332, 612)) is True

    # Inside click-through caption pill underneath the bar (y=680) or real app window -> NOT owned
    assert hp.owns_interactive_point(GPoint(2560, 680)) is False
    assert hp.owns_interactive_point(GPoint(800, 1100)) is False

    # Exact overlay X dismiss hit-rect acked from OverlaySurface -> owned; outside it -> NOT owned
    hp.on_ack({"op": "overlay_hits", "monitor": "DP-3", "rects": [[3100, 740, 30, 30]]})
    assert hp.owns_interactive_point(GPoint(3115, 755)) is True
    assert hp.owns_interactive_point(GPoint(3115, 850)) is False

    # Active HUD grip drag -> exempt anywhere while dragging, stops immediately on drag-end
    hp._dispatch_upward_event({"type": "bar_drag", "active": True})
    assert hp.owns_interactive_point(GPoint(4200, 632)) is True
    hp._dispatch_upward_event({"type": "bar_drag", "active": False})
    assert hp.owns_interactive_point(GPoint(4200, 632)) is False

    # Drawer open tracking via upward events
    assert hp.drawer_open is False
    hp._dispatch_upward_event({"type": "text_input_changed", "open": True})
    assert hp.drawer_open is True
    hp._dispatch_upward_event({"type": "text_submit", "text": "open settings"})
    assert hp.drawer_open is False

    # Disconnected HUD fails safe to False for both pointer & keyboard exemptions (never weakens takeover)
    hp._dispatch_upward_event({"type": "text_input_changed", "open": True})
    hp._dispatch_upward_event({"type": "bar_drag", "active": True})
    hp.on_ack({"op": "bye"})
    assert hp.drawer_open is False
    assert hp.owns_interactive_point(GPoint(2560, 632)) is False
    assert hp.owns_interactive_point(GPoint(3115, 755)) is False

    # Unknown monitor geometry with no overlay hits fails safe to False (unlike conservative passthrough)
    hp_unknown = _connected_hud(layout_fn=lambda: Layout(()), with_geometry=False)
    assert hp_unknown.owns_interactive_point(GPoint(500, 500)) is False


def test_takeover_watch_exempts_hud_clicks_drags_and_drawer_typing_without_weakening_real_takeover(
    hypr: FakeHypr,
) -> None:
    hp = _connected_hud()
    hp.on_ack({"op": "overlay_hits", "monitor": "DP-3", "rects": [[3100, 740, 30, 30]]})

    # Place real app windows on DP-3 (FakeHypr treats _clients[0] as active_client)
    win_a = Client("0x111", 101, "google-chrome", "Docs", GRect(0, 600, 2200, 1400), "1", 0, False, 0)
    win_b = Client("0x222", 102, "discord", "Discord", GRect(2200, 700, 2000, 1300), "1", 0, False, 1)
    hypr._clients = [win_a, win_b]
    hypr._cursor = GPoint(500, 1000)

    fired: list[str] = []
    act = Actuator(RecordingBackend(hypr), hypr, _layout, EpochClock())  # type: ignore[arg-type]
    watch = TakeoverWatch(
        hypr,  # type: ignore[arg-type]
        act,
        fired.append,
        poll_ms=5000.0,  # drive checks deterministically via check_now() / notify_input_activity()
        grace_s=0.0,
        enable_evdev=False,
        enable_wayland_idle=False,
    )
    watch.set_exempt_fn(hp.owns_interactive_point, lambda: hp.drawer_open)
    try:
        watch.begin_turn()
        assert act.last_commanded == GPoint(500, 1000)

        # 1. Moving onto PopOff's HUD bar (Stop / planner toggle / kbd button) does NOT fire takeover
        hypr.human_moves_to(GPoint(2560, 632))
        assert watch.check_now() is False
        assert fired == []

        # 2. Clicking a card X dismiss button does NOT fire takeover
        hypr.human_moves_to(GPoint(3115, 755))
        assert watch.check_now() is False
        assert fired == []

        # 3. Dragging the HUD grip horizontally outside the initial bar rect does NOT fire takeover,
        #    and releasing stationary after drag-end does NOT falsely trip either
        hp._dispatch_upward_event({"type": "bar_drag", "active": True})
        hypr.human_moves_to(GPoint(4200, 632))
        assert watch.check_now() is False
        hp._dispatch_upward_event({"type": "bar_drag", "active": False})
        assert watch.check_now() is False
        assert fired == []

        # 4. Typing physical keys while HUD text drawer is open does NOT fire takeover
        hp._dispatch_upward_event({"type": "text_input_changed", "open": True})
        assert watch.notify_input_activity("evdev-keyboard", "USB Kbd key=30", physical=True) is False
        assert watch.notify_input_activity("wayland-idle", "seat activity", physical=False) is False
        assert fired == []

        # 5. Layer-shell taking keyboard focus (empty activewindowv2) and returning to win_a on submit
        #    does NOT fire takeover
        watch._on_event(HyprEvent("activewindowv2", "", time.monotonic()))
        hp._dispatch_upward_event({"type": "text_submit", "text": "scroll down"})
        watch._on_event(HyprEvent("activewindowv2", "111", time.monotonic()))
        assert fired == []

        # 6. Once drawer is closed, typing a real key in an app IMMEDIATELY fires takeover!
        assert watch.notify_input_activity("evdev-keyboard", "USB Kbd key=30", physical=True) is True
        assert len(fired) == 1 and "keyboard" in fired[0].lower()

        # 7. After resume, real user mouse movement OUTSIDE the HUD immediately fires takeover!
        fired.clear()
        watch.on_resume()
        hypr._cursor = GPoint(500, 1000)
        watch.begin_turn()
        hypr.human_moves_to(GPoint(800, 1100))  # inside real Chrome window, outside HUD
        assert watch.check_now() is True
        assert len(fired) == 1 and "cursor moved" in fired[0]

        # 8. After resume, switching focus to a DIFFERENT real app window while drawer was open still trips takeover!
        fired.clear()
        watch.on_resume()
        hypr._cursor = GPoint(500, 1000)
        hypr._clients = [win_a, win_b]
        watch.begin_turn()
        hp._dispatch_upward_event({"type": "text_input_changed", "open": True})
        watch._on_event(HyprEvent("activewindowv2", "", time.monotonic()))
        hypr._clients = [win_b, win_a]
        watch._on_event(HyprEvent("activewindowv2", "222", time.monotonic()))
        assert len(fired) == 1 and "focus changed" in fired[0]
    finally:
        watch.close()


def test_takeover_watch_exempt_predicate_error_fails_safe(hypr: FakeHypr) -> None:
    """Broken exemption callbacks must never silence real human takeover."""
    fired: list[str] = []
    act = Actuator(RecordingBackend(hypr), hypr, _layout, EpochClock())  # type: ignore[arg-type]

    def _boom(*_a: Any) -> bool:
        raise RuntimeError("boom")

    watch = TakeoverWatch(
        hypr,  # type: ignore[arg-type]
        act,
        fired.append,
        poll_ms=5000.0,
        enable_evdev=False,
        enable_wayland_idle=False,
        pointer_exempt=_boom,
        key_exempt=_boom,
    )
    try:
        hypr._cursor = GPoint(500, 1000)
        watch.begin_turn()
        hypr.human_moves_to(GPoint(900, 1000))
        assert watch.check_now() is True
        assert len(fired) == 1
        fired.clear()
        watch.on_resume()
        watch.begin_turn()
        assert watch.notify_input_activity("evdev-keyboard", "kbd key=28", physical=True) is True
        assert len(fired) == 1
    finally:
        watch.close()


def test_hud_app_drag_events_and_overlay_hits_reporting() -> None:
    """Verify Hud emits bar_drag begin/end/cancel and OverlaySurface reports exact global hit rects."""
    from popoff.hud import app as hud_app

    sent: list[dict[str, Any]] = []
    upward: list[dict[str, Any]] = []

    hud = hud_app.Hud.__new__(hud_app.Hud)
    hud.model = HudModel(focused_monitor="DP-3")
    hud.view = hud.model.view()
    hud.current_bar_anchor = "top-center"
    hud._dragging = False
    hud.sock = object()  # type: ignore[assignment]
    hud.send = lambda **kw: sent.append(kw)  # type: ignore[method-assign]
    hud.emit_upward = lambda ev: upward.append(ev)  # type: ignore[method-assign]
    hud._apply_bar_anchor = lambda a: setattr(hud, "current_bar_anchor", a)  # type: ignore[method-assign]
    hud.render = lambda: None  # type: ignore[method-assign]

    hud._on_drag_begin(None, 10.0, 10.0)
    assert hud._dragging is True
    assert upward[-1] == {"type": "bar_drag", "active": True}

    hud._on_drag_end(None, 260.0, 0.0)
    assert hud._dragging is False
    assert {"type": "bar_drag", "active": False} in upward
    assert {"type": "bar_anchor_changed", "anchor": "top-right"} in upward

    upward.clear()
    hud._on_drag_begin(None, 10.0, 10.0)
    hud._on_drag_cancel(None)
    assert hud._dragging is False
    assert upward == [{"type": "bar_drag", "active": True}, {"type": "bar_drag", "active": False}]

    ov = hud_app.OverlaySurface.__new__(hud_app.OverlaySurface)
    ov.hud = hud
    ov.connector = "DP-1"
    ov.hits = [HitTarget("dismiss", "c1", 200, 80, 28, 28)]
    ov._last_reported_hits = None
    ov.geometry = lambda: (5120, 0, 1440, 2560)  # type: ignore[method-assign]
    ov._report_hits()
    assert sent == [{"op": "overlay_hits", "monitor": "DP-1", "rects": [[5320, 80, 28, 28]]}]

    # Identical hits are deduplicated
    ov._report_hits()
    assert len(sent) == 1

    # Temporary hidden/passthrough frames must NOT overwrite reported interactive hits
    hud.view = hud.model.view()
    hud.view.passthrough = True
    ov.hits = []
    ov._report_hits()
    assert len(sent) == 1


def test_stale_overlay_hits_cleared_on_removal_and_destroy_even_while_hidden_or_passthrough() -> None:
    """Regression: clearing or destroying an overlay while hidden/passthrough must still clear HudProcess hit rects."""
    from popoff.hud import app as hud_app

    class _FakeWin:
        def __init__(self) -> None:
            self.visible = True
            self.destroyed = False

        def get_visible(self) -> bool:
            return self.visible

        def set_visible(self, v: bool) -> None:
            self.visible = v

        def present(self) -> None:
            self.visible = True

        def destroy(self) -> None:
            self.destroyed = True

    hp = _connected_hud()
    sent: list[dict[str, Any]] = []

    def _send(**kw: Any) -> None:
        sent.append(kw)
        hp.on_ack(kw)

    hud = hud_app.Hud.__new__(hud_app.Hud)
    hud.model = HudModel(focused_monitor="DP-3")
    hud.model.add_annotation({"id": "c1", "kind": "card", "text": "Hi", "monitor": "DP-1"})
    hud.current_monitor_name = "DP-3"
    hud.monitor_name = "DP-3"
    hud.sock = object()  # type: ignore[assignment]
    hud.send = _send  # type: ignore[method-assign]

    ov = hud_app.OverlaySurface.__new__(hud_app.OverlaySurface)
    ov.hud = hud
    ov.connector = "DP-1"
    ov.win = _FakeWin()  # type: ignore[assignment]
    ov.area = type("_A", (), {"queue_draw": lambda self: None})()  # type: ignore[assignment]
    ov.hits = [HitTarget("dismiss", "c1", 200, 80, 28, 28)]
    ov._last_reported_hits = None
    ov.hovered = None
    ov.geometry = lambda: (5120, 0, 1440, 2560)  # type: ignore[method-assign]
    ov.apply_input_region = lambda force=False: False  # type: ignore[method-assign]
    hud.overlays = {"DP-1": ov}

    # 1. Card renders -> exact hit rect acked to HudProcess -> point on X is owned
    hud.view = hud.model.view()
    ov._report_hits()
    x_pt = GPoint(5334, 94)
    assert hp.owns_interactive_point(x_pt) is True

    # 2. Enter screenshot hidden mode, then remove the card and sync overlay windows:
    #    the empty clear report MUST still fire and clear HudProcess's hit rects!
    hud.model.apply({"kind": "hud", "data": {"op": "hide", "id": 1}})
    hud.model.clear_annotation("c1")
    hud.view = hud.model.view()
    assert hud.view.hidden is True
    hud._sync_overlay_windows(hud.view)
    assert sent[-1] == {"op": "overlay_hits", "monitor": "DP-1", "rects": []}
    assert hp.owns_interactive_point(x_pt) is False

    # 3. Same guarantee for OverlaySurface.destroy() while passthrough is active
    hud.model.apply({"kind": "hud", "data": {"op": "show", "id": 1}})
    hud.model.add_annotation({"id": "c2", "kind": "card", "text": "Bye", "monitor": "DP-1"})
    hud.view = hud.model.view()
    ov.win.visible = True
    ov.hits = [HitTarget("dismiss", "c2", 200, 80, 28, 28)]
    ov._report_hits()
    assert hp.owns_interactive_point(x_pt) is True

    hud.model.apply({"kind": "hud", "data": {"op": "passthrough_on", "id": 2}})
    hud.view = hud.model.view()
    assert hud.view.passthrough is True
    ov.destroy()
    assert sent[-1] == {"op": "overlay_hits", "monitor": "DP-1", "rects": []}
    assert hp.owns_interactive_point(x_pt) is False

    # 4. Belt-and-suspenders on HudProcess: clearing the last annotation immediately prunes stale hits
    hp2 = _connected_hud()
    hp2._mirror.add_annotation({"id": "only", "kind": "card", "text": "Note", "monitor": "DP-1"})
    hp2.on_ack({"op": "overlay_hits", "monitor": "DP-1", "rects": [[5320, 80, 28, 28]]})
    assert hp2.owns_interactive_point(x_pt) is True
    hp2.clear_annotation("only")
    assert hp2.owns_interactive_point(x_pt) is False


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Unfocused-monitor spotlight suppression (shared monitor membership)
# ═══════════════════════════════════════════════════════════════════════════════


def test_unfocused_monitor_spotlight_without_explicit_monitor_suppresses_where_it_renders() -> None:
    """Spotlight with geometry on unfocused DP-1 and monitor=None must suppress captures on DP-1 (not DP-3),
    while keeping interactive hit-region checks scoped to the dismissible cutout only."""
    assert annotation_belongs_to_monitor is model_annotation_belongs_to_monitor

    hp = _connected_hud()
    # Focused monitor is DP-3 (0, 600, 5120, 1440). Spotlight targets a button on unfocused DP-1 (5120, 0, 1440, 2560)
    # with NO explicit `monitor` field!
    hp._mirror.apply({"kind": "overlay_add", "data": {
        "id": "spot-dp1",
        "kind": "spotlight",
        "rect": [5400, 300, 200, 80],
        "dismissible": True,
    }})
    ann = hp._mirror.annotations["spot-dp1"]
    assert ann.monitor is None
    assert annotation_belongs_to_monitor(ann, "DP-1", (5120, 0, 1440, 2560), fallback_monitor=False) is True
    assert annotation_belongs_to_monitor(ann, "DP-3", (0, 600, 5120, 1440), fallback_monitor=True) is False

    # Capture anywhere on unfocused DP-1 (even far from the cutout!) MUST suppress because the dim veil covers DP-1
    dp1_far_capture = GRect(5200, 2100, 400, 300)
    assert hp.overlaps_rect(dp1_far_capture) is True

    # Capture on focused DP-3 clear of the HUD pill does NOT overlap DP-1's spotlight
    dp3_clear_capture = GRect(100, 1200, 400, 300)
    assert hp.overlaps_rect(dp3_clear_capture) is False

    # Interactive hit-region check stays separate: dim veil away from cutout is click-through (False), cutout is True
    assert hp.overlaps_interactive_rect(GRect(5200, 2100, 5, 5)) is False
    assert hp.overlaps_interactive_rect(GRect(5450, 320, 5, 5)) is True


def test_spanning_spotlight_suppresses_every_monitor_and_unpositioned_uses_focused_fallback() -> None:
    hp = _connected_hud()

    # 1. Spotlight rect spanning DP-3 (x=0..5120) and DP-1 (x=5120..6560) suppresses on BOTH monitors
    hp._mirror.apply({"kind": "overlay_add", "data": {
        "id": "spot-span",
        "kind": "spotlight",
        "rect": [5040, 700, 200, 80],
    }})
    assert hp.overlaps_rect(GRect(100, 1200, 300, 300)) is True   # DP-3
    assert hp.overlaps_rect(GRect(5800, 2000, 300, 300)) is True  # DP-1

    # 2. Point-only spotlight on unfocused DP-1 suppresses DP-1, not DP-3
    hp._mirror.clear_all_annotations()
    hp._mirror.apply({"kind": "overlay_add", "data": {
        "id": "spot-pt",
        "kind": "spotlight",
        "point": [5500, 400],
    }})
    assert hp.overlaps_rect(GRect(5200, 2100, 300, 300)) is True
    assert hp.overlaps_rect(GRect(100, 1200, 300, 300)) is False

    # 3. Genuinely unpositioned spotlight falls back to focused monitor DP-3 only
    hp._mirror.clear_all_annotations()
    hp._mirror.apply({"kind": "overlay_add", "data": {
        "id": "spot-unpos",
        "kind": "spotlight",
    }})
    assert hp.overlaps_rect(GRect(100, 1200, 300, 300)) is True
    assert hp.overlaps_rect(GRect(5200, 2100, 300, 300)) is False


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Short-reply overlay restyling & expiry TTL refresh
# ═══════════════════════════════════════════════════════════════════════════════


def test_short_reply_overlay_style_promotes_to_card_and_clears_duplicate_caption() -> None:
    m = HudModel(focused_monitor="DP-3")
    m.apply({"kind": "state", "data": {"state": "listening"}}, now=1.0)
    m.apply({"kind": "say", "data": {"text": "It's 3:40 PM."}}, now=1.0)

    v1 = m.view(now=1.5)
    assert v1.subtitle == "It's 3:40 PM."
    assert v1.annotations == ()

    # Direct overlay_style (no id) promotes the short reply into a styled say-card and clears duplicate caption
    m.apply({"kind": "overlay_style", "data": {"color": "red"}}, now=2.0)
    v2 = m.view(now=2.1)
    assert v2.subtitle == ""
    assert len(v2.annotations) == 1
    card = m.annotations[SAY_CARD_ID]
    assert card.text == "It's 3:40 PM."
    assert card.style.fg == "red"
    assert card.duration_ms >= 14_000
    assert card.t0 == 2.0


def test_short_reply_overlay_style_works_after_caption_expires_and_with_explicit_say_card_id() -> None:
    m = HudModel(focused_monitor="DP-3")
    m.apply({"kind": "overlay_add", "data": {"id": "ring-1", "kind": "ring", "rect": [100, 700, 80, 40]}}, now=0.0)
    m.apply({"kind": "say", "data": {"text": "Battery is 82%."}}, now=1.0)
    # Simulate app.py _pill_tick clearing m.say after SAY_S (3s) expires
    m.say = ""

    # Explicit id="say-card" or alias "answer" promotes the short reply even when another annotation exists
    m.apply({"kind": "overlay_style", "data": {"id": "answer", "color": "red", "size": "large"}}, now=6.0)
    assert SAY_CARD_ID in m.annotations
    assert "ring-1" in m.annotations
    card = m.annotations[SAY_CARD_ID]
    assert card.text == "Battery is 82%."
    assert card.style.fg == "red"
    assert card.style.font_scale == 1.3
    assert card.t0 == 6.0 and card.duration_ms >= 14_000


def test_overlay_style_refreshes_timed_card_ttl_and_preserves_persistent_t0() -> None:
    m = HudModel(focused_monitor="DP-3")
    # Timed answer card created at t=0 with 14s TTL
    m.apply({"kind": "say", "data": {"text": "This is a multi-sentence answer card " * 3}}, now=0.0)
    card = m.annotations[SAY_CARD_ID]
    orig_dur = card.duration_ms
    assert orig_dur >= 14_000 and card.t0 == 0.0

    # Restyle 1 second before original expiry -> refreshes t0 so card stays fully visible past original deadline!
    restyle_t = (orig_dur / 1000.0) - 1.0
    m.apply({"kind": "overlay_style", "data": {"color": "yellow", "size": "bigger"}}, now=restyle_t)
    assert card.t0 == restyle_t
    assert card.style.fg == "yellow" and card.style.font_scale == 1.25
    # Well past original expiry: still alpha == 1.0!
    check_t = (orig_dur / 1000.0) + 5.0
    assert m.view(now=check_t).annotations[0].alpha(check_t) == 1.0

    # Even if a styled answer card already expired and got pruned, a follow-up restyle resurrects it with prior color!
    expired_t = restyle_t + (orig_dur / 1000.0) + 2.0
    assert m.view(now=expired_t).annotations == ()
    m.apply({"kind": "overlay_style", "data": {"size": "huge"}}, now=expired_t + 1.0)
    revived = m.annotations[SAY_CARD_ID]
    assert revived.style.fg == "yellow" and revived.style.font_scale == 1.65
    assert revived.t0 == expired_t + 1.0

    # Persistent card (duration_ms == 0) keeps its original t0 when restyled (no spurious fade-in animation)
    m.apply({"kind": "overlay_add", "data": {"id": "pinned", "kind": "card", "text": "Hi", "duration_ms": 0}}, now=5.0)
    m.apply({"kind": "overlay_style", "data": {"id": "pinned", "anchor": "bottom_right"}}, now=50.0)
    assert m.annotations["pinned"].t0 == 5.0
    assert m.annotations["pinned"].style.anchor == "bottom_right"

    # Explicit clear removes _last_say so dismissed cards are not resurrected unexpectedly
    m.clear_all_annotations()
    assert m.update_annotation({"color": "red"}, now=60.0, promote_say=True) is None


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Quickshell IPC return values & DND control
# ═══════════════════════════════════════════════════════════════════════════════


def test_qs_ipc_returns_real_stdout_and_supports_dnd_control(hypr: FakeHypr) -> None:
    calls: list[list[str]] = []
    replies: list[str] = ["0\n", "3", "off\n", "on", "off", "off", ""]

    def fake_sh(argv: list[str], data: bytes | None = None) -> str:
        calls.append(list(argv))
        return replies.pop(0)

    r = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    r.qs_config = "/usr/share/omarchy/shell"
    r._sh = fake_sh  # type: ignore[method-assign]

    # 1. notifications.count returning "0" or "3" returns real stdout (never replaced with "... ok")
    assert r.handlers["qs_ipc"]({"target": "notifications", "function": "count"}) == "0"
    assert calls[-1] == ["qs", "ipc", "-p", "/usr/share/omarchy/shell", "call", "notifications", "count"]
    assert r.handlers["qs_ipc"]({"target": "notifications", "function": "count"}) == "3"

    # 2. notifications.isDnd returns real DND state
    assert r.handlers["qs_ipc"]({"target": "notifications", "function": "isDnd"}) == "off"
    assert calls[-1] == ["qs", "ipc", "-p", "/usr/share/omarchy/shell", "call", "notifications", "isDnd"]

    # 3. notifications.setDnd normalizes on/off/enable/disable/bool (including falsy args=False!)
    assert r.handlers["qs_ipc"]({"target": "notifications", "function": "setDnd", "args": ["enable"]}) == "on"
    assert calls[-1] == ["qs", "ipc", "-p", "/usr/share/omarchy/shell", "call", "notifications", "setDnd", "true"]

    assert r.handlers["qs_ipc"]({"target": "notifications", "function": "setDnd", "args": False}) == "off"
    assert calls[-1] == ["qs", "ipc", "-p", "/usr/share/omarchy/shell", "call", "notifications", "setDnd", "false"]

    assert r.handlers["qs_ipc"]({"target": "notifications", "function": "setDnd", "state": "off"}) == "off"
    assert calls[-1] == ["qs", "ipc", "-p", "/usr/share/omarchy/shell", "call", "notifications", "setDnd", "false"]

    # 4. Void Quickshell IPC target still returns "<target>.<fn> ok"
    assert r.handlers["qs_ipc"]({"target": "omarchy.audio", "function": "toggle"}) == "omarchy.audio.toggle ok"

    # 5. Missing or invalid DND state raises ValueError instead of silently turning DND off
    with pytest.raises(ValueError, match="setDnd"):
        r.handlers["qs_ipc"]({"target": "notifications", "function": "setDnd"})
    with pytest.raises(ValueError, match="Unknown DND state"):
        r.handlers["qs_ipc"]({"target": "notifications", "function": "setDnd", "args": ["maybe"]})

    # 6. Falsy non-DND args (0 / False) are preserved and bools format lowercase
    assert r.qs_argv("osd", "show", False, 0) == [
        "qs", "ipc", "-p", "/usr/share/omarchy/shell", "call", "osd", "show", "false", "0",
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Private/incognito window title redaction in pre-focus router
# ═══════════════════════════════════════════════════════════════════════════════


def test_prefocus_router_redacts_private_and_incognito_window_titles() -> None:
    normal_chrome = Win("google-chrome", "YouTube - Google Chrome", "1", "0x1")
    incognito_chrome = Win("google-chrome", "Secret Medical Portal - Google Chrome (Incognito)", "2", "0x2")
    private_ff = Win("firefox", "Tax Return 2026 — Mozilla Firefox Private Browsing", "3", "0x3")
    inprivate_edge = Win("microsoft-edge", "Bank Balance - Microsoft Edge (InPrivate)", "4", "0x4")
    brave_private = Win("brave-browser", "Personal Therapy - Brave (Private)", "5", "0x5")
    onepass = Win("1password", "Master Vault - 1Password", "6", "0x6")
    non_private_equity = Win("google-chrome", "Private Equity News - Google Chrome", "1", "0x7")
    discord = Win("discord", "#general - Discord", "2", "0x8")

    # Detection sanity: private/incognito & password managers redacted; ordinary "Private Equity" NOT redacted
    for w in (incognito_chrome, private_ff, inprivate_edge, brave_private, onepass):
        assert is_private_window(w) is True, w
    for w in (normal_chrome, non_private_equity, discord):
        assert is_private_window(w) is False, w

    # Case 1: Focused window is incognito; open list contains private Firefox, Brave, 1Password, and normal Discord
    ctx = DeskContext(incognito_chrome, "DP-3", [incognito_chrome, private_ff, brave_private, onepass, discord])
    groups = app_groups(ctx)
    instr, criteria = build_question("reply hi on discord", ctx, groups)
    blob = instr + "\n" + "\n".join(criteria.values())

    for secret in ("Secret Medical Portal", "Tax Return 2026", "Personal Therapy", "Master Vault"):
        assert secret not in blob, f"Leaked private window title: {secret}"
    # Window classes, workspaces, and non-private titles remain intact
    assert 'google-chrome "[private window]"' in instr
    assert any(v == f'firefox window "{PRIVATE_TITLE_PLACEHOLDER}" (workspace 3)' for v in criteria.values())
    assert any(v == f'brave-browser window "{PRIVATE_TITLE_PLACEHOLDER}" (workspace 5)' for v in criteria.values())
    assert any(v == f'1password window "{PRIVATE_TITLE_PLACEHOLDER}" (workspace 6)' for v in criteria.values())
    assert any(v == 'discord window "#general - Discord" (workspace 2)' for v in criteria.values())

    # Case 2: Multi-window group (regular Chrome + incognito Chrome) preserves count & non-private title, redacts incognito
    ctx2 = DeskContext(discord, "DP-3", [discord, normal_chrome, incognito_chrome])
    groups2 = app_groups(ctx2)
    _i2, crit2 = build_question("check chrome", ctx2, groups2)
    chrome_crit = next(v for v in crit2.values() if v.startswith("google-chrome"))
    assert "2 windows" in chrome_crit
    assert "YouTube - Google Chrome" in chrome_crit
    assert PRIVATE_TITLE_PLACEHOLDER in chrome_crit
    assert "Secret Medical Portal" not in chrome_crit

    # Case 3: End-to-end TargetWindowRouter.decide() + to_record() never leaks private titles (including custom policy)
    seen_payloads: list[tuple[str, dict[str, str]]] = []

    def fake_decide(instruction: str, choices: dict[str, str]) -> tuple[list[tuple[str, float]], Usage]:
        seen_payloads.append((instruction, choices))
        # Pick the firefox window (W1) or discord
        target_key = next((k for k, v in choices.items() if v.startswith("firefox")), CURRENT)
        return [(target_key, 0.95), (CURRENT, 0.05)], Usage("gemini-decision-2", 50, 0, 0, 0.00003, 10.0, 20.0)

    custom_pol = PrivacyPolicy(titles=("acme bank",))
    bank_win = Win("firefox", "Acme Bank Checking #9876", "3", "0x9")
    ctx3 = DeskContext(discord, "DP-3", [discord, bank_win])
    router = TargetWindowRouter(decide_fn=fake_decide, privacy=custom_pol)
    dec = router.decide("open firefox", ctx3)
    assert dec.prefocus is True
    assert dec.window is not None
    assert dec.window.cls == "firefox" and dec.window.address == "0x9" and dec.window.workspace == "3"
    # Neither cloud prompt nor decision record leaks the private title
    assert "Acme Bank" not in seen_payloads[0][0]
    assert all("Acme Bank" not in v for v in seen_payloads[0][1].values())
    rec = dec.to_record()
    assert rec["window"] == {
        "cls": "firefox",
        "title": PRIVATE_TITLE_PLACEHOLDER,
        "address": "0x9",
        "workspace": "3",
    }
