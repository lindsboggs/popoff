"""Milestone P3 HUD & Global Multi-Monitor Overlay tests (unit, Cairo offscreen, crash recovery, and NestedDesktop E2E)."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from popoff.core.bus import EventBus
from popoff.core.control import ControlServer
from popoff.core.epoch import EpochClock
from popoff.hud.model import (
    SUB_MAX,
    HudModel,
    OverlayStyle,
    Ring,
    normalize_anchor,
    normalize_bar_anchor,
    parse_color,
    parse_font_scale,
)
from popoff.hud.process import LAYER_SHELL_LIB, HudProcess
from .test_daemon_hud import FakeEngine
from .test_brain import until


# ── P3.1 / P3.2 / P3.3 / P3.4 pure model tests ──


def test_color_scale_and_anchor_parsing() -> None:
    r, g, b, a = parse_color("red")  # type: ignore[misc]
    assert r > 0.9 and g < 0.5 and a == 1.0
    assert parse_color("#0f8") == (0.0, 1.0, 0x88 / 255.0, 1.0)
    assert parse_color("#11223380") == pytest.approx((17 / 255, 34 / 255, 51 / 255, 128 / 255), abs=1e-3)
    assert parse_color("rgba(255, 128, 0, 0.5)") == pytest.approx((1.0, 128 / 255, 0.0, 0.5), abs=1e-3)
    assert parse_color((0.2, 0.4, 0.6)) == (0.2, 0.4, 0.6, 1.0)
    assert parse_color("not-a-color") is None

    assert parse_font_scale("small") == 0.85
    assert parse_font_scale("normal") == 1.0
    assert parse_font_scale("large") == 1.3
    assert parse_font_scale("huge") == 1.65
    assert parse_font_scale("bigger", current=1.0) == 1.25
    assert parse_font_scale("smaller", current=1.25) == 1.0
    assert parse_font_scale(font_scale=5.0) == 3.0  # clamped
    assert parse_font_scale(font_scale=0.1) == 0.6  # clamped

    assert normalize_anchor("top-right") == "top_right"
    assert normalize_anchor("near target") == "near_target"
    assert normalize_anchor("invalid", default="center") == "center"

    assert normalize_bar_anchor("left") == "top-left"
    assert normalize_bar_anchor("top_right") == "top-right"
    assert normalize_bar_anchor("bogus") == "top-center"


def test_multi_annotation_teaching_checklist_and_verbal_styling() -> None:
    m = HudModel(focused_monitor="DP-3")

    # Persistent teaching circle + arrow + spotlight + numbered step badges
    m.apply({"kind": "overlay_add", "data": {
        "id": "c1", "kind": "circle", "rect": [400, 800, 120, 44], "label": "Click Settings", "duration_ms": 0,
    }}, now=10.0)
    m.apply({"kind": "overlay_add", "data": {
        "id": "a1", "kind": "arrow", "from_pt": [260, 740], "to_pt": [400, 820], "label": "Start here", "duration_ms": 0,
    }}, now=10.0)
    m.apply({"kind": "overlay_add", "data": {
        "id": "s1", "kind": "step", "step": 1, "rect": [400, 800, 120, 44], "label": "Open Preferences", "duration_ms": 0,
    }}, now=10.0)
    m.apply({"kind": "overlay_add", "data": {
        "id": "sp1", "kind": "spotlight", "rect": [5300, 300, 260, 90], "label": "Portrait control", "monitor": "DP-2",
    }}, now=10.0)
    # Timed highlight that expires after 500ms + 300ms fade
    m.apply({"kind": "overlay_add", "data": {
        "id": "h-tmp", "kind": "highlight", "rect": [700, 900, 80, 30], "duration_ms": 500,
    }}, now=10.0)

    # Live checklist with 3 items
    m.apply({"kind": "checklist", "data": {
        "id": "walkthrough",
        "title": "Enable Dark Mode",
        "items": [
            {"id": "open", "text": "Open Settings", "status": "active"},
            {"id": "theme", "text": "Select Appearance", "status": "pending"},
            {"id": "dark", "text": "Switch to Dark", "status": "pending"},
        ],
    }}, now=10.0)

    v = m.view(10.2)
    ids = {a.id for a in v.annotations}
    assert ids == {"c1", "a1", "s1", "sp1", "h-tmp", "walkthrough"}

    # Tick checklist items live by ID
    m.apply({"kind": "checklist_item", "data": {"item_id": "open", "done": True}}, now=10.5)
    m.apply({"kind": "checklist_item", "data": {"item_id": "theme", "status": "active"}}, now=10.5)
    cl = m.annotations["walkthrough"]
    assert [(it.id, it.status) for it in cl.items] == [
        ("open", "done"), ("theme", "active"), ("dark", "pending"),
    ]

    # Timed highlight fades out cleanly while persistent teaching annotations stay lit indefinitely
    v_late = m.view(100.0)
    assert {a.id for a in v_late.annotations} == {"c1", "a1", "s1", "sp1", "walkthrough"}

    # Verbal styling on latest annotation or explicit ID ("write that in red", "make it bigger")
    m.apply({"kind": "overlay_add", "data": {
        "id": "ans1", "kind": "card", "title": "Config issue", "text": "Line 14 is missing a closing brace.",
    }}, now=100.0)
    m.apply({"kind": "overlay_style", "data": {
        "fg": "red", "bg": "#111827", "size": "huge", "anchor": "center",
    }}, now=101.0)
    ans = m.annotations["ans1"]
    assert ans.style.fg == "red"
    assert ans.style.bg == "#111827"
    assert ans.style.font_scale == 1.65
    assert ans.style.anchor == "center"

    # Single clear and clear-all
    m.apply({"kind": "hud", "data": {"op": "clear_annotation", "annotation_id": "a1"}}, now=102.0)
    assert "a1" not in m.annotations and "c1" in m.annotations
    m.apply({"kind": "hud", "data": {"op": "clear_all_annotations"}}, now=103.0)
    assert m.annotations == {}


def test_rich_say_promotes_to_card_while_short_say_stays_snappy() -> None:
    m = HudModel()
    m.apply({"kind": "state", "data": {"state": "listening"}}, now=0.0)

    # Brief status stays snappy in pill subtitle (3s ttl, no card created)
    m.apply({"kind": "say", "data": {"text": "Stopped"}}, now=1.0)
    v = m.view(1.5)
    assert v.subtitle == "Stopped" and v.annotations == ()
    assert m.view(5.0).subtitle == ""

    # Multi-sentence answer (>80 chars) promotes automatically to a rich card with zero truncation
    long_answer = (
        "Your Hyprland config sets follow_mouse = 1 on line 18, which causes focus to follow the pointer. "
        "To keep focus locked to clicks, change it to follow_mouse = 2 and reload."
    )
    assert len(long_answer) > SUB_MAX
    m.apply({"kind": "say", "data": {"text": long_answer}}, now=10.0)
    v2 = m.view(20.0)  # well past the 3s pill — still readable
    assert len(v2.annotations) == 1
    assert v2.annotations[0].kind == "card"
    assert v2.annotations[0].text == long_answer

    # Remains visible even while state transitions to acting!
    m.apply({"kind": "state", "data": {"state": "acting"}}, now=21.0)
    m.apply({"kind": "action", "data": {"phrase": "Opening hypr.lua"}}, now=21.0)
    v3 = m.view(22.0)
    assert v3.badge == "Acting"
    assert v3.subtitle == "Opening hypr.lua"
    assert v3.show_stop is True
    assert len(v3.annotations) == 1 and v3.annotations[0].text == long_answer


def test_hud_bar_state_controls_error_and_snapshot_replay() -> None:
    m = HudModel(focused_monitor="DP-3")
    m.apply({"kind": "state", "data": {"state": "acting"}}, now=0.0)
    m.apply({"kind": "heard", "data": {"text": "open terminal"}}, now=0.0)
    # Acting with empty action still shows heard text (not blank)
    assert m.view(0.0).subtitle == "open terminal"
    assert m.view(0.0).show_stop is True

    # Error state accent & message
    m.apply({"kind": "error", "data": {"text": "Microphone disconnected"}}, now=1.0)
    ve = m.view(1.0)
    assert ve.state == "error" and ve.badge == "Error" and ve.subtitle == "Microphone disconnected"

    # Focused monitor, text input toggle, bar anchor, P3.5 TTS toggle
    m.apply({"kind": "hud", "data": {"op": "set_focused_monitor", "monitor": "DP-2"}}, now=2.0)
    m.apply({"kind": "hud", "data": {"op": "toggle_text_input"}}, now=2.0)
    m.apply({"kind": "hud", "data": {"op": "set_bar_anchor", "anchor": "top-right"}}, now=2.0)
    m.apply({"kind": "hud", "data": {"op": "set_tts", "enabled": True}}, now=2.0)
    m.apply({"kind": "overlay_add", "data": {"id": "p1", "kind": "circle", "rect": [5200, 200, 100, 40], "label": "Save"}}, now=2.0)

    snap = m.export_snapshot(now=2.0)
    m2 = HudModel()
    m2.import_snapshot(snap, now=5.0)
    v2 = m2.view(5.0)
    assert v2.focused_monitor == "DP-2"
    assert v2.bar_anchor == "top-right"
    assert v2.text_input_open is True
    assert v2.tts_enabled is True
    assert len(v2.annotations) == 1 and v2.annotations[0].id == "p1" and v2.annotations[0].label == "Save"


# ── Offscreen Cairo/Pango canvas rendering + hit-region precision tests ──


def test_cairo_canvas_renders_all_overlay_types_and_strict_hit_regions() -> None:
    cairo = pytest.importorskip("cairo")
    pytest.importorskip("gi")
    from popoff.hud.canvas import render_monitor_overlay

    m = HudModel(focused_monitor="DP-3")
    m.apply({"kind": "target", "data": {"rect": [220, 740, 130, 40], "label": "Save Changes"}}, now=10.0)
    m.apply({"kind": "overlay_add", "data": {
        "id": "sp", "kind": "spotlight", "rect": [420, 760, 180, 50], "label": "Spotlight Target",
    }}, now=10.0)
    m.apply({"kind": "overlay_add", "data": {
        "id": "circ", "kind": "circle", "rect": [700, 760, 140, 50], "label": "Circle Label", "fg": "emerald",
    }}, now=10.0)
    m.apply({"kind": "overlay_add", "data": {
        "id": "arr", "kind": "arrow", "from_pt": [600, 920], "to_pt": [760, 815], "label": "Look here",
    }}, now=10.0)
    m.apply({"kind": "overlay_add", "data": {
        "id": "st1", "kind": "step", "step": 1, "rect": [960, 760, 120, 44], "label": "Step One",
    }}, now=10.0)
    m.apply({"kind": "checklist", "data": {
        "id": "cl1", "title": "Setup Progress",
        "items": [
            {"id": "a", "text": "Verify network", "status": "done"},
            {"id": "b", "text": "Apply patch", "status": "active"},
            {"id": "c", "text": "Restart service", "status": "pending"},
        ],
    }}, now=10.0)
    m.apply({"kind": "overlay_add", "data": {
        "id": "card1", "kind": "card", "title": "Detailed Answer",
        "text": ("This is a long multi-line explanation card that wraps cleanly across lines.\n" * 24),
        "fg": "red", "bg": "#101420", "size": "large", "anchor": "top_left",
    }}, now=10.0)
    # Annotation belonging to portrait monitor DP-2 (must NOT render on DP-3)
    m.apply({"kind": "overlay_add", "data": {
        "id": "dp2-only", "kind": "circle", "rect": [5300, 240, 120, 44], "label": "Portrait Monitor Only",
    }}, now=10.0)

    mon_dp3 = (0, 600, 1920, 1080)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1920, 1080)
    cr = cairo.Context(surf)
    hits = render_monitor_overlay(cr, "DP-3", mon_dp3, m.view(10.1), now=10.1, fallback_monitor=True)

    # Every dismissible DP-3 annotation produced a hit target; DP-2 annotation did NOT
    dismiss_ids = {h.ann_id for h in hits if h.action == "dismiss"}
    assert dismiss_ids == {"sp", "circ", "arr", "st1", "cl1", "card1"}
    assert "dp2-only" not in dismiss_ids
    # Long overflowing card exposes scroll_up / scroll_down hit targets
    scroll_actions = {h.action for h in hits if h.ann_id == "card1"}
    assert {"dismiss", "scroll_up", "scroll_down"}.issubset(scroll_actions)
    # Interactive area stays strictly targeted (< 1% of monitor area) -> rest is 100% click-through
    total_hit_area = sum(h.w * h.h for h in hits)
    assert total_hit_area / (1920 * 1080) < 0.01

    # Actually drew non-zero pixels
    buf = bytes(surf.get_data())
    assert any(b != 0 for b in buf)

    # DP-2 portrait monitor renders ONLY dp2-only
    mon_dp2 = (5120, 0, 1440, 2560)
    surf2 = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1440, 2560)
    hits2 = render_monitor_overlay(cairo.Context(surf2), "DP-2", mon_dp2, m.view(10.1), now=10.1, fallback_monitor=False)
    assert {h.ann_id for h in hits2} == {"dp2-only"}

    # Screenshot suppression: hidden=True paints 100% transparent and returns zero hit targets
    m.apply({"kind": "hud", "data": {"op": "hide", "id": 1}}, now=10.2)
    hits_hidden = render_monitor_overlay(cr, "DP-3", mon_dp3, m.view(10.2), now=10.2, fallback_monitor=True)
    assert hits_hidden == []
    assert all(b == 0 for b in bytes(surf.get_data()))


# ── HudProcess upward IPC, non-blocking ping/hide, and automatic crash recovery ──


def test_hud_process_upward_events_and_crash_recovery(tmp_path: Path) -> None:
    """Real subprocess crash recovery: SIGKILL child -> automatic bounded-backoff respawn -> full state replay."""
    fake_hud = tmp_path / "fake_hud.py"
    fake_hud.write_text(
        """
import json, os, socket, sys, time
from pathlib import Path

rt = Path(sys.argv[1])
mon = sys.argv[2]
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(str(rt / "popoff" / "control.sock"))
sock.sendall(b'{"cmd": "subscribe"}\\n')
f = sock.makefile("rb")
f.readline()  # initial ok/state
sock.sendall(json.dumps({"cmd": "hud_ack", "op": "hello", "pid": os.getpid(), "monitor": mon}).encode() + b"\\n")
print(json.dumps({"type": "text_submit", "text": f"boot-{os.getpid()}"}), flush=True)
print("probe: non-json stdout line", flush=True)
for line in f:
    ev = json.loads(line)
    if ev.get("kind") == "hud":
        d = ev.get("data") or {}
        op = d.get("op")
        if op == "ping":
            sock.sendall(json.dumps({"cmd": "hud_ack", "op": "pong", "id": d["id"], "pid": os.getpid()}).encode() + b"\\n")
        elif op == "hide":
            sock.sendall(json.dumps({"cmd": "hud_ack", "op": "hidden", "id": d["id"]}).encode() + b"\\n")
        elif op == "replay":
            print(json.dumps({"type": "replay_received", "pid": os.getpid(), "snapshot": d.get("snapshot")}), flush=True)
""",
        encoding="utf-8",
    )

    class _FakeSession:
        def __init__(self, rt: Path) -> None:
            self.runtime_dir = rt

        def child_env(self, **extra: str) -> dict[str, str]:
            return {**os.environ, **extra}

    class _TestHudProcess(HudProcess):
        def argv(self) -> list[str]:
            return [sys.executable, str(fake_hud), str(self.session.runtime_dir), self.monitor]

    async def go() -> None:
        eng = FakeEngine(EpochClock())
        log_file = tmp_path / "hud.log"
        hp = _TestHudProcess(
            _FakeSession(tmp_path),  # type: ignore[arg-type]
            eng.bus,
            monitor="DP-3",
            log_path=log_file,
            restart_backoff_s=0.05,
            max_backoff_s=0.2,
        )
        srv = ControlServer(eng, tmp_path, on_ack=hp.on_ack)  # type: ignore[arg-type]
        await srv.start()
        seen_cb: list[dict[str, Any]] = []
        hp.on_event(seen_cb.append)
        try:
            await hp.start()
            assert await hp.wait_connected(5.0)
            pid1 = hp.proc.pid  # type: ignore[union-attr]
            await until(lambda: any(e.get("type") == "text_submit" for e in seen_cb))

            # Non-blocking ping and hide RPC while stdout event stream is active
            assert await hp.ping(timeout=1.0) is True
            async with hp.suppressed():
                pass
            assert hp.timeouts == 0

            # Push rich state, focused monitor switch, and persistent overlay + dismiss one overlay
            eng.set_state("listening")
            hp.set_focused_monitor("DP-2")
            hp.add_annotation("keep-me", "card", title="Tip", text="Persistent card survives crash", duration_ms=0)
            hp.add_annotation("drop-me", "circle", rect=[100, 100, 50, 50], duration_ms=0)
            # Simulate upward dismiss on drop-me so crash recovery must NOT resurrect it
            hp._dispatch_upward_event({"type": "overlay_dismissed", "id": "drop-me"})
            await asyncio.sleep(0.05)

            # Force crash with SIGKILL
            os.killpg(pid1, signal.SIGKILL)
            await until(lambda: hp.restarts >= 1 and hp.alive_and_connected and hp.proc.pid != pid1, timeout=5.0)  # type: ignore[union-attr]
            pid2 = hp.proc.pid  # type: ignore[union-attr]
            assert pid2 != pid1
            assert hp.hello.get("monitor") == "DP-2"  # respawned directly on focused monitor!

            # Verify replay snapshot arrived at the new process with keep-me (and NOT drop-me!)
            await until(lambda: any(e.get("type") == "replay_received" and e.get("pid") == pid2 for e in seen_cb), timeout=5.0)
            replay_ev = next(e for e in seen_cb if e.get("type") == "replay_received" and e.get("pid") == pid2)
            snap = replay_ev["snapshot"]
            assert snap["state"] == "listening"
            assert snap["focused_monitor"] == "DP-2"
            assert [a["id"] for a in snap["annotations"]] == ["keep-me"]
            assert await hp.ping(timeout=1.0) is True

            # poll_events drains cleanly, and non-JSON stdout mirrored to log_path
            polled = hp.poll_events()
            assert any(e.get("type") == "text_submit" for e in polled)
            assert hp.poll_events() == []
            assert "probe: non-json stdout line" in log_file.read_text()
        finally:
            await hp.stop()
            await srv.close()

    asyncio.run(go())


# ── Review regression tests (Findings 1–5) ──


def test_suppressed_and_ping_propagate_task_cancellation_while_disconnect_unblocks() -> None:
    """Finding 1 [High]: task.cancel() mid-wait propagates CancelledError; HUD crash unblocks cleanly."""

    class _AliveProc:
        returncode = None

    async def go() -> None:
        bus = EventBus()
        hp = HudProcess.__new__(HudProcess)
        HudProcess.__init__(hp, None, bus, ack_timeout_s=5.0)  # type: ignore[arg-type]
        hp.proc = _AliveProc()  # type: ignore[assignment]
        hp.connected = True

        # 1. Real task cancellation during suppressed() must propagate CancelledError and still emit show
        ran_body = False

        async def do_capture() -> None:
            nonlocal ran_body
            async with hp.suppressed():
                ran_body = True

        t = asyncio.create_task(do_capture())
        await until(lambda: len(hp._waiting) == 1)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert ran_body is False
        assert hp.timeouts == 0
        assert [e.data["op"] for e in bus.history if e.kind == "hud"] == ["hide", "show"]

        # 2. Real task cancellation during ping() must propagate CancelledError
        tp = asyncio.create_task(hp.ping(timeout=5.0))
        await until(lambda: len(hp._ping_waiting) == 1)
        tp.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tp

        # 3. HUD disconnect (_fail_pending) must unblock suppressed() cleanly into yield + return False from ping()
        ran_after_crash = False

        async def do_capture_crash() -> None:
            nonlocal ran_after_crash
            async with hp.suppressed():
                ran_after_crash = True

        t2 = asyncio.create_task(do_capture_crash())
        tp2 = asyncio.create_task(hp.ping(timeout=5.0))
        await until(lambda: len(hp._waiting) == 1 and len(hp._ping_waiting) == 1)
        hp._fail_pending()
        await t2
        assert ran_after_crash is True
        assert hp.timeouts == 1
        assert await tp2 is False

    asyncio.run(go())


def test_stdout_reader_survives_oversized_lines_and_keeps_streaming() -> None:
    """Finding 2 [Medium]: 70 KB line parses cleanly; >256 KB oversized line is dropped without killing stream."""
    from popoff.hud.process import MAX_STDOUT_LINE_BYTES

    async def go() -> None:
        hp = HudProcess.__new__(HudProcess)
        HudProcess.__init__(hp, None, EventBus())  # type: ignore[arg-type]
        seen: list[dict[str, Any]] = []
        hp.on_event(seen.append)

        reader = asyncio.StreamReader()  # default 64 KiB limit
        proc = type("P", (), {"stdout": reader})()
        task = asyncio.create_task(hp._read_stdout(proc))  # type: ignore[arg-type]

        # 70 KB valid JSON line (> 64 KiB asyncio readline default, < 256 KiB cap)
        big_ok = json.dumps({"type": "text_submit", "text": "x" * 70_000}).encode() + b"\n"
        # Oversized line (> 256 KiB cap) followed immediately in the same feed by a valid stop_clicked event
        huge_drop = json.dumps({"type": "text_submit", "text": "y" * (MAX_STDOUT_LINE_BYTES + 20_000)}).encode() + b"\n"
        after = b'{"type":"stop_clicked"}\n'

        reader.feed_data(big_ok)
        reader.feed_data(huge_drop + after)
        reader.feed_eof()
        await task

        assert hp.dropped_stdout_lines == 1
        assert len(seen) == 2
        assert seen[0]["type"] == "text_submit" and len(seen[0]["text"]) == 70_000
        assert seen[1] == {"type": "stop_clicked"}

    asyncio.run(go())

    # Also verify Hud.emit_upward bounds oversized text_submit payloads
    pytest.importorskip("gi")
    import io
    import threading
    from popoff.hud import app as hud_app

    h = hud_app.Hud.__new__(hud_app.Hud)
    h._out_lock = threading.Lock()
    buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = buf
        h.emit_upward({"type": "text_submit", "text": "z" * 50_000})
    finally:
        sys.stdout = old_stdout
    raw = buf.getvalue().encode("utf-8")
    assert len(raw) <= hud_app.MAX_UPWARD_LINE_BYTES
    parsed = json.loads(raw.decode("utf-8"))
    assert parsed["type"] == "text_submit" and parsed["truncated"] is True


def test_text_input_mirror_toggle_and_crash_replay_never_opens_drawer() -> None:
    """Finding 4 [Medium]: no double-flip on toggle_text_input(); Esc/close syncs; crash replay never opens drawer."""

    async def go() -> None:
        bus = EventBus()
        hp = HudProcess.__new__(HudProcess)
        HudProcess.__init__(hp, None, bus)  # type: ignore[arg-type]
        mirror_task = asyncio.create_task(hp._run_bus_mirror())
        try:
            await asyncio.sleep(0.02)
            assert hp._mirror.text_input_open is False

            # No-arg toggle flips ONCE (not double-flipped back to False)
            hp.toggle_text_input()
            await asyncio.sleep(0.02)
            assert hp._mirror.text_input_open is True

            # Upward text_input_changed (Esc / empty submit / kbd button) syncs mirror cleanly
            hp._dispatch_upward_event({"type": "text_input_changed", "open": False})
            assert hp._mirror.text_input_open is False

            # Even if drawer was open right before a crash, replay_state NEVER forces text_input_open=True
            hp.toggle_text_input(True)
            await asyncio.sleep(0.02)
            assert hp._mirror.text_input_open is True
            snap = hp.replay_state()
            assert snap["text_input_open"] is False
            assert hp._mirror.text_input_open is False
        finally:
            mirror_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await mirror_task

    asyncio.run(go())


# ── Live NestedDesktop E2E behavioral test ──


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


async def _hud_widget_center(hp: HudProcess, env: dict[str, str], widget: str) -> tuple[int, int]:
    """Global center of a HUD control: the layer surface origin (hyprctl) + the widget's surface-local bounds the HUD
    reports in ``pong.layout`` (the surface has a fixed size, so fractions of it say nothing about where controls are)."""
    assert await hp.ping(timeout=2.0) is True
    lay = (hp.last_pong or {}).get("layout") or {}
    box = lay.get(widget)
    assert box, f"HUD widget {widget!r} not laid out: {lay}"
    found = _find_layer(_hypr_layers(env), "popoff-hud")
    assert found is not None
    return int(found[1]["x"] + box[0] + box[2] / 2), int(found[1]["y"] + box[1] + box[3] / 2)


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


@pytest.mark.skipif(not _nested_prereqs_ok(), reason="NestedDesktop prerequisites (sway/Hyprland/grim/layer-shell) missing")
def test_nested_desktop_p3_hud_overlays_focus_suppression_and_recovery(tmp_path: Path) -> None:
    """Real GTK4 + gtk4-layer-shell HUD inside isolated NestedDesktop across 3 monitors (landscape + rotated portrait)."""
    from popoff.actuate.backends.virtual import VirtualBackend
    from popoff.actuate.keys import NAMED, char_keys
    from popoff.bench.nested import NestedDesktop
    from popoff.core.types import GPoint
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

    def _type_ascii(vb: VirtualBackend, text: str) -> None:
        for ch in text:
            ck = char_keys(ch)
            assert ck is not None
            code, shift = ck
            if shift:
                vb.key(NAMED["shift"], True)
            vb.key(code, True)
            vb.sync()
            vb.key(code, False)
            if shift:
                vb.key(NAMED["shift"], False)
            vb.sync()
            time.sleep(0.015)

    def _tap_key(vb: VirtualBackend, name: str) -> None:
        code = NAMED[name]
        vb.key(code, True)
        vb.sync()
        time.sleep(0.02)
        vb.key(code, False)
        vb.sync()

    async def go() -> None:
        nd = NestedDesktop()
        srv = None
        hp = None
        vb = None
        try:
            session = nd.start()
            env = session.child_env()
            ipc = HyprIPC(session)
            vb = VirtualBackend(session, ipc)
            mons = {m.name: m for m in ipc.monitors()}
            m2 = mons["HEADLESS-2"]  # 5120x1440 @ 0,600
            m3 = mons["HEADLESS-3"]  # 1440x2560 @ 5120,0 (rotated portrait)

            # Capture clean baselines before HUD starts
            bar_rect = (m2.rect.x + m2.rect.w // 2 - 420, m2.rect.y, 840, 130)
            ov_rect = (m2.rect.x + 220, m2.rect.y + 180, 900, 520)
            base_bar = tmp_path / "base_bar.png"
            base_ov = tmp_path / "base_ov.png"
            _grim_png(env, bar_rect, base_bar)
            _grim_png(env, ov_rect, base_ov)

            eng = FakeEngine(EpochClock())
            eng.set_state("listening")
            hp = HudProcess(
                session,
                eng.bus,
                monitor="HEADLESS-2",
                log_path=tmp_path / "hud.log",
                restart_backoff_s=0.1,
                max_backoff_s=0.4,
            )
            srv = ControlServer(eng, session.runtime_dir, on_ack=hp.on_ack)  # type: ignore[arg-type]
            await srv.start()
            events: list[dict[str, Any]] = []
            hp.on_event(events.append)

            await hp.start()
            assert await hp.wait_connected(10.0), f"HUD failed to connect: {hp.log_path}"
            assert await hp.ping(timeout=2.0) is True
            await asyncio.sleep(0.3)

            # 1. Floating HUD starts on HEADLESS-2 top-center
            found = _find_layer(_hypr_layers(env), "popoff-hud")
            assert found is not None and found[0] == "HEADLESS-2"
            bar_info = found[1]
            center_x = bar_info["x"] + bar_info["w"] / 2.0
            assert abs(center_x - (m2.rect.x + m2.rect.w / 2.0)) < 120

            # 2. Corner anchor switching (top-left -> top-right -> top-center)
            hp.set_bar_anchor("top-left")
            await asyncio.sleep(0.25)
            found_l = _find_layer(_hypr_layers(env), "popoff-hud")
            assert found_l is not None and found_l[1]["x"] < m2.rect.x + 200
            hp.set_bar_anchor("top-right")
            await asyncio.sleep(0.25)
            found_r = _find_layer(_hypr_layers(env), "popoff-hud")
            assert found_r is not None and (found_r[1]["x"] + found_r[1]["w"]) > m2.rect.x + m2.rect.w - 200
            hp.set_bar_anchor("top-center")
            await asyncio.sleep(0.25)

            # 3. Dynamic focused-monitor placement onto rotated portrait HEADLESS-3 and back
            hp.set_focused_monitor("HEADLESS-3")
            await until(
                lambda: (_find_layer(_hypr_layers(env), "popoff-hud") or ("", {}))[0] == "HEADLESS-3",
                timeout=4.0,
            )
            hp.set_focused_monitor("HEADLESS-2")
            await until(
                lambda: (_find_layer(_hypr_layers(env), "popoff-hud") or ("", {}))[0] == "HEADLESS-2",
                timeout=4.0,
            )

            # 4. Expandable text input drawer -> type command across screenshot suppression (Finding 5: focus kept!)
            # -> Enter emits text_submit and collapses cleanly; Esc emits text_input_changed(open=False) (Finding 4)
            hp.toggle_text_input(True)
            await asyncio.sleep(0.35)
            assert await hp.ping(timeout=2.0) is True
            assert hp.last_pong is not None and hp.last_pong.get("text_input_open") is True
            # Click inside the expanded text entry and type part 1
            ex, ey = await _hud_widget_center(hp, env, "entry")
            _click(vb, GPoint(ex, ey))
            await asyncio.sleep(0.15)
            _type_ascii(vb, "hello ")
            # Screenshot suppression mid-typing must NOT drop keyboard focus from the text drawer!
            async with hp.suppressed():
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.1)
            _type_ascii(vb, "popoff")
            await asyncio.sleep(0.1)
            _tap_key(vb, "enter")
            await until(lambda: any(e.get("type") == "text_submit" for e in events), timeout=4.0)
            submit_ev = next(e for e in events if e.get("type") == "text_submit")
            assert submit_ev["text"] == "hello popoff"
            await asyncio.sleep(0.25)
            assert await hp.ping(timeout=2.0) is True
            assert hp.last_pong is not None and hp.last_pong.get("text_input_open") is False

            # Esc closes drawer and emits text_input_changed(open=False) so mirror stays synced
            events.clear()
            hp.toggle_text_input(True)
            await asyncio.sleep(0.3)
            _click(vb, GPoint(ex, ey))
            await asyncio.sleep(0.1)
            _tap_key(vb, "esc")
            await until(lambda: any(e.get("type") == "text_input_changed" and e.get("open") is False for e in events), timeout=4.0)
            assert hp._mirror.text_input_open is False

            # 5. Clickable Stop button while acting + clickable Mic toggle button + pill input-region precision (Finding 3)
            eng.set_state("acting")
            eng.bus.emit("action", phrase="Updating firewall rules")
            await asyncio.sleep(0.35)
            found_act = _find_layer(_hypr_layers(env), "popoff-hud")
            assert found_act is not None
            # Transparent CSS margin (top 10px / left 14px) must be click-through (zero pointer-enter)
            vb.move(GPoint(m2.rect.x + 20, m2.rect.y + 1000))
            vb.sync()
            await asyncio.sleep(0.1)
            before_enters = (tmp_path / "hud.log").read_text(errors="replace").count("pointer-enter pill")
            vb.move(GPoint(int(found_act[1]["x"] + 4), int(found_act[1]["y"] + 4)))
            vb.sync()
            await asyncio.sleep(0.15)
            after_margin_enters = (tmp_path / "hud.log").read_text(errors="replace").count("pointer-enter pill")
            assert after_margin_enters == before_enters
            sx, sy = await _hud_widget_center(hp, env, "stop")
            # While suppressed (hidden), clicking Stop must pass through (no stop_clicked emitted!)
            events.clear()
            async with hp.suppressed():
                _click(vb, GPoint(sx, sy))
                await asyncio.sleep(0.1)
            assert not any(e.get("type") == "stop_clicked" for e in events)
            await asyncio.sleep(0.2)
            # Once visible again, clicking Stop emits stop_clicked
            _click(vb, GPoint(sx, sy))
            await until(lambda: any(e.get("type") == "stop_clicked" for e in events), timeout=4.0)
            mx_btn, my_btn = await _hud_widget_center(hp, env, "mic")
            _click(vb, GPoint(mx_btn, my_btn))
            await until(lambda: any(e.get("type") == "toggle_mute_clicked" for e in events), timeout=4.0)

            # 6. Multi-monitor simultaneous overlays (HEADLESS-2 + rotated portrait HEADLESS-3)
            eng.set_state("listening")
            hp.add_annotation("c-main", "circle", rect=[m2.rect.x + 340, m2.rect.y + 300, 180, 54], label="Settings Button")
            hp.add_annotation("a-main", "arrow", from_pt=[m2.rect.x + 260, m2.rect.y + 440], to_pt=[m2.rect.x + 410, m2.rect.y + 356], label="Click here")
            hp.add_annotation("step-1", "step", step=1, rect=[m2.rect.x + 620, m2.rect.y + 300, 160, 48], label="Open Privacy")
            hp.set_checklist(
                [
                    {"id": "k1", "text": "Open settings", "status": "done"},
                    {"id": "k2", "text": "Toggle shield", "status": "active"},
                ],
                title="Walkthrough",
                ann_id="cl-main",
                anchor="top_right",
            )
            hp.add_annotation(
                "card-main",
                "card",
                title="Why this failed",
                text="Port 8443 is already bound by another service.\nStop the old listener or pick a free port.",
                fg="gold",
                size="normal",
                anchor="top_left",
            )
            hp.add_annotation(
                "c-portrait",
                "circle",
                rect=[m3.rect.x + 300, m3.rect.y + 400, 220, 64],
                label="Portrait Target",
            )
            await asyncio.sleep(0.45)

            layers_now = _hypr_layers(env)
            assert _find_layer(layers_now, "popoff-overlay-HEADLESS-2") is not None
            assert _find_layer(layers_now, "popoff-overlay-HEADLESS-3") is not None

            # Park cursor outside capture rects so Hyprland's software cursor doesn't sit in the diff crop
            vb.move(GPoint(m2.rect.x + 20, m2.rect.y + 1000))
            vb.sync()
            await asyncio.sleep(0.15)

            # Verify visible overlays actually differ from clean baselines
            vis_bar = tmp_path / "vis_bar.png"
            vis_ov = tmp_path / "vis_ov.png"
            _grim_png(env, bar_rect, vis_bar)
            _grim_png(env, ov_rect, vis_ov)
            assert _img_diff_ratio(vis_bar, base_bar) > 0.01
            assert _img_diff_ratio(vis_ov, base_ov) > 0.01

            # 7. GTK 4.24.1 synchronous screenshot suppression hides BOTH HUD bar AND ALL overlay windows!
            sup_bar = tmp_path / "sup_bar.png"
            sup_ov = tmp_path / "sup_ov.png"
            async with hp.suppressed():
                await asyncio.to_thread(_grim_png, env, bar_rect, sup_bar)
                await asyncio.to_thread(_grim_png, env, ov_rect, sup_ov)
            assert hp.timeouts == 0
            assert _img_diff_ratio(sup_bar, base_bar) == 0.0
            assert _img_diff_ratio(sup_ov, base_ov) == 0.0
            await asyncio.sleep(0.25)

            # 8. Click-through outside X + hover & click X dismiss button on a persistent overlay card
            import cairo as _cairo
            from popoff.hud.canvas import render_monitor_overlay

            hp.clear_all_annotations()
            await asyncio.sleep(0.2)
            hp.add_annotation("x-test", "card", title="Dismiss Me", text="Click the X button at top-right.", anchor="top_left")
            await asyncio.sleep(0.35)
            # Compute exact local X hit center using the same deterministic renderer
            s_probe = _cairo.ImageSurface(_cairo.FORMAT_ARGB32, m2.rect.w, m2.rect.h)
            probe_hits = render_monitor_overlay(
                _cairo.Context(s_probe),
                "HEADLESS-2",
                (m2.rect.x, m2.rect.y, m2.rect.w, m2.rect.h),
                hp._mirror.view(),
                now=time.monotonic(),
                fallback_monitor=True,
            )
            xhit = next(h for h in probe_hits if h.ann_id == "x-test" and h.action == "dismiss")
            # Clicking on the card body (well left of X) must NOT dismiss it (100% click-through!)
            _click(vb, GPoint(m2.rect.x + max(40, xhit.x - 100), m2.rect.y + xhit.y + 30))
            await asyncio.sleep(0.2)
            assert not any(e.get("type") == "overlay_dismissed" and e.get("id") == "x-test" for e in events)
            # Clicking directly on the X button immediately dismisses and emits overlay_dismissed
            vb.move(GPoint(m2.rect.x + xhit.x + xhit.w // 2, m2.rect.y + xhit.y + xhit.h // 2))
            vb.sync()
            await asyncio.sleep(0.15)
            _click(vb, GPoint(m2.rect.x + xhit.x + xhit.w // 2, m2.rect.y + xhit.y + xhit.h // 2))
            await until(lambda: any(e.get("type") == "overlay_dismissed" and e.get("id") == "x-test" for e in events), timeout=4.0)

            # 9. Real HUD subprocess crash recovery in NestedDesktop!
            hp.add_annotation("survive-crash", "card", title="Recovered", text="Still here after SIGKILL!", anchor="center")
            await asyncio.sleep(0.3)
            old_pid = hp.proc.pid  # type: ignore[union-attr]
            os.killpg(old_pid, signal.SIGKILL)
            await until(lambda: hp.restarts >= 1 and hp.alive_and_connected and hp.proc.pid != old_pid, timeout=10.0)  # type: ignore[union-attr]
            await asyncio.sleep(0.4)
            assert await hp.ping(timeout=2.0) is True
            assert hp.last_pong is not None and hp.last_pong.get("annotations") == 1
        finally:
            if vb is not None:
                vb.close()
            if hp is not None:
                await hp.stop()
            if srv is not None:
                await srv.close()
            nd.stop()

    asyncio.run(go())


def test_answer_card_auto_dismisses_but_explicit_persistent_cards_stay() -> None:
    """Regression: answer cards stayed up forever (even after muting). They now fade after a
    length-scaled TTL; the X still closes them early and explicit persistent / duration_ms=0 cards stay."""
    m = HudModel()
    short = "GIMP and Krita are installed. Pinta is not."
    m.apply({"kind": "say", "data": {"text": short, "card": True, "id": "say-card"}}, now=0.0)
    assert [a.id for a in m.view(13.0).annotations] == ["say-card"]  # readable for at least ~14 s
    assert m.view(16.0).annotations == ()  # then gone on its own

    long_text = "word " * 120  # 600 chars: stays up longer, capped
    m.apply({"kind": "say", "data": {"text": long_text, "card": True, "id": "say-card"}}, now=100.0)
    assert len(m.view(125.0).annotations) == 1
    assert m.view(131.0).annotations == ()

    # a streaming update re-arms the timer from the latest text
    m.apply({"kind": "say", "data": {"text": short, "card": True, "id": "say-card", "streaming": True}}, now=200.0)
    m.apply({"kind": "say", "data": {"text": short + " Done.", "card": True, "id": "say-card"}}, now=210.0)
    assert len(m.view(222.0).annotations) == 1

    m2 = HudModel()
    m2.apply({"kind": "say", "data": {"text": "Dictating…", "card": True, "id": "dictation-card",
                                      "duration_ms": 0}}, now=0.0)
    m2.apply({"kind": "say", "data": {"text": "Pinned. Stays.", "card": True, "id": "pinned",
                                      "persistent": True}}, now=0.0)
    assert {a.id for a in m2.view(10_000.0).annotations} == {"dictation-card", "pinned"}
