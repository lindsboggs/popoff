"""Steady HUD bar + separate caption pill, and flicker-free (lazy, scoped) screenshot suppression.

Live in an isolated NestedDesktop (real GTK4 + gtk4-layer-shell HUD, real Hyprland, real screencopy/grim captures).
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.capture.auto import AutoSource
from popoff.capture.grim import suppress_overlay
from popoff.core.bus import EventBus
from popoff.core.control import ControlServer
from popoff.core.epoch import EpochClock
from popoff.core.types import GRect
from popoff.hud.model import HudModel
from popoff.hud.process import HudProcess, _LazyHide

from .test_daemon_hud import FakeEngine
from .test_hud_p3 import _find_layer, _hypr_layers, _nested_prereqs_ok


def test_scoped_hides_keep_the_bar_and_overlays_independent() -> None:
    m = HudModel()
    m.apply({"kind": "hud", "data": {"op": "hide", "id": 1, "scope": "overlays"}})
    v = m.view()
    assert v.hidden is True and v.pill_hidden is False  # a capture over a ring never blinks the bar
    m.apply({"kind": "hud", "data": {"op": "hide", "id": 2, "scope": "pill"}})
    m.apply({"kind": "hud", "data": {"op": "show", "id": 1}})
    v = m.view()
    assert v.hidden is False and v.pill_hidden is True
    m.apply({"kind": "hud", "data": {"op": "show", "id": 2}})
    m.apply({"kind": "hud", "data": {"op": "hide", "id": 3}})  # no scope: everything (eager legacy callers)
    v = m.view()
    assert v.hidden is True and v.pill_hidden is True


DP3 = GRect(0, 600, 5120, 1440)  # surface_x(top-center, 640) = 2240
NARROW_GEOMETRY = {"op": "geometry", "surface": [640, 200], "shell": [140, 10, 360, 46], "caption": [154, 56, 332, 72],
                   "anchor": "top-center", "monitor": "DP-3", "expanded": False, "tts": False}


class _AliveProc:
    returncode = None
    pid = 0


def _hp(layout: bool = True, **kw: Any) -> HudProcess:
    mons = (SimpleNamespace(name="DP-3", rect=DP3, focused=True),)
    hp = HudProcess(None, EventBus(), monitor="DP-3",  # type: ignore[arg-type]
                    layout_fn=(lambda: SimpleNamespace(monitors=mons)) if layout else None, **kw)
    hp.on_ack(dict(NARROW_GEOMETRY))
    return hp


def test_tts_toggle_invalidates_the_reported_bar_bounds_until_a_fresh_ack() -> None:
    hp = _hp()
    # TTS widens the bar 360 -> 423 px: the (re-centered) Quit button now sits right of the old narrow bar
    quit_pt = GRect(2240 + 511, 600 + 33, 2, 2)
    assert hp.overlaps_interactive_rect(quit_pt) is False  # the narrow bar really does not reach there
    hp.set_tts(True)  # the daemon knows at once; the HUD's next geometry ack comes a frame or more later
    assert hp.overlaps_interactive_rect(quit_pt) is True
    assert hp.overlaps_rect(quit_pt) is True
    hp.on_ack({**NARROW_GEOMETRY, "shell": [108, 10, 423, 46], "tts": True})
    assert hp.overlaps_interactive_rect(quit_pt) is True


def test_lazy_signature_hides_the_bar_when_it_cannot_be_masked_and_does_nothing_disconnected() -> None:
    async def go() -> None:
        over_bar = GRect(2300, 600, 400, 200)
        # no monitor layout: the bar's bounds are unknown, so the signature cannot mask it -> it must hide it
        hp = _hp(layout=False, ack_timeout_s=0.02)
        hp.proc, hp.connected = _AliveProc(), True  # type: ignore[assignment]
        tok = _LazyHide(hp, asyncio.get_running_loop())
        masks = await hp._lazy_decide(tok, over_bar, frame=False)
        hides = [e.data for e in hp.bus.history if e.kind == "hud" and e.data.get("op") == "hide"]
        assert masks == [] and len(hides) == 1 and hides[0]["scope"] in ("pill", "all")
        # with the layout known the bar is masked instead (no hide at all)
        hp2 = _hp(ack_timeout_s=0.02)
        hp2.proc, hp2.connected = _AliveProc(), True  # type: ignore[assignment]
        tok2 = _LazyHide(hp2, asyncio.get_running_loop())
        masks2 = await hp2._lazy_decide(tok2, over_bar, frame=False)
        assert masks2 and hp2.lazy_masked == 1
        assert not [e for e in hp2.bus.history if e.kind == "hud" and e.data.get("op") == "hide"]

    asyncio.run(go())


def test_lazy_scope_with_a_disconnected_hud_or_closed_scope_neither_hides_nor_masks() -> None:
    async def go() -> None:
        over_bar = GRect(2300, 600, 400, 200)
        hp = _hp(ack_timeout_s=0.02)
        hp.proc, hp.connected = _AliveProc(), False  # type: ignore[assignment]
        assert await hp._lazy_decide(_LazyHide(hp, asyncio.get_running_loop()), over_bar, frame=False) == []
        hp.connected = True
        closed = _LazyHide(hp, asyncio.get_running_loop())
        closed.closed = True
        assert hp._lazy_decide_nowait(closed, over_bar, frame=False) == []
        assert hp.lazy_masked == 0
        assert not [e for e in hp.bus.history if e.kind == "hud" and e.data.get("op") == "hide"]

    asyncio.run(go())


def test_hud_layer_origin_expires_so_a_vertical_shift_is_picked_up() -> None:
    hp = _hp()
    hp.hud_layer, hp._hud_layer_at = (2240, 600, 640, 200), time.monotonic()  # read when the HUD reported geometry
    lower_bar = GRect(2240 + 300, 600 + 30 + 50, 2, 2)  # lower part of the bar after it moved down 30 px
    # Omarchy's 30 px top bar appeared: Hyprland pushed the HUD down; its surface-local geometry did not change
    hp._read_hud_layer_sync = lambda: (2240, 630, 640, 200)  # type: ignore[method-assign]
    hp._hud_layer_at -= 5.0  # the cached origin has aged past HUD_LAYER_MAX_AGE_S
    assert hp.overlaps_interactive_rect(lower_bar) is True
    assert hp.hud_layer == (2240, 630, 640, 200)


def _hud_ops(eng: FakeEngine, start: int) -> list[dict[str, Any]]:
    return [e.data for e in list(eng.bus.history)[start:] if e.kind == "hud" and e.data.get("op") in ("hide", "show")]


@pytest.mark.skipif(not _nested_prereqs_ok(), reason="NestedDesktop prerequisites (sway/Hyprland/grim/layer-shell) missing")
def test_nested_steady_bar_caption_pill_and_lazy_capture_suppression(tmp_path: Path) -> None:
    from popoff.bench.nested import NestedDesktop
    from popoff.hypr.geometry import Layout
    from popoff.hypr.ipc import HyprIPC

    async def go() -> None:
        nd = NestedDesktop()
        srv = hp = src = None
        try:
            session = nd.start()
            env = session.child_env()
            ipc = HyprIPC(session)

            def layout() -> Layout:
                return Layout(tuple(ipc.monitors()))

            m2 = {m.name: m for m in ipc.monitors()}["HEADLESS-2"].rect
            over_bar = GRect(m2.x + m2.w // 2 - 500, m2.y, 1000, 320)
            far = GRect(m2.x + 200, m2.y + 900, 800, 400)
            src = AutoSource(session, layout)
            base_frame = await asyncio.to_thread(src.capture_sync, over_bar, 1280)  # no HUD yet

            eng = FakeEngine(EpochClock())
            eng.set_state("listening")
            hp = HudProcess(session, eng.bus, monitor="HEADLESS-2", log_path=tmp_path / "hud.log", layout_fn=layout)
            srv = ControlServer(eng, session.runtime_dir, on_ack=hp.on_ack)  # type: ignore[arg-type]
            await srv.start()
            await hp.start()
            assert await hp.wait_connected(10.0), f"HUD failed to connect: {hp.log_path}"
            src.overlay = hp
            await asyncio.sleep(0.4)

            # 1. Words streaming in never move or resize the surface, nor shift the bar's controls
            words = "open the firewall settings and turn off the shield for port 8443 then restart the listener".split()
            seen: set[tuple[Any, ...]] = set()
            for k in range(1, len(words) + 1):
                eng.bus.emit("partial", text=" ".join(words[:k]))
                await asyncio.sleep(0.06)
                assert await hp.ping(timeout=2.0)
                layer = (_find_layer(_hypr_layers(env), "popoff-hud") or ("", {}))[1]
                lay = (hp.last_pong or {}).get("layout") or {}
                seen.add((layer.get("x"), layer.get("w"), layer.get("h"), tuple(lay.get("shell") or ()),
                          tuple(lay.get("stop") or ()), tuple(lay.get("quit") or ())))
            for state in ("thinking", "acting", "confirm", "listening"):  # Stop arms / disarms in place
                eng.set_state(state)
                await asyncio.sleep(0.08)
                assert await hp.ping(timeout=2.0)
                layer = (_find_layer(_hypr_layers(env), "popoff-hud") or ("", {}))[1]
                lay = (hp.last_pong or {}).get("layout") or {}
                seen.add((layer.get("x"), layer.get("w"), layer.get("h"), tuple(lay.get("shell") or ()),
                          tuple(lay.get("stop") or ()), tuple(lay.get("quit") or ())))
            assert len(seen) == 1, f"HUD geometry moved while speaking / changing state: {seen}"
            assert hp.geometry is not None and hp.geometry.get("caption")

            # the caption pill is visible (and click-through: it is outside the reported interactive bar)
            eng.bus.emit("partial", text="hello there popoff")
            await asyncio.sleep(0.4)
            cap = hp.geometry["caption"]
            shell = hp.geometry["shell"]
            assert cap[1] >= shell[1] + shell[3]
            cap_pt = GRect(m2.x + (m2.w - hp.geometry["surface"][0]) // 2 + cap[0] + 30, m2.y + cap[1] + 14, 2, 2)
            assert hp.overlaps_rect(cap_pt) is True
            assert hp.overlaps_interactive_rect(cap_pt) is False

            # 2. Luma settle signatures over the bar never blink it: the bar is masked out of the hash instead, so
            #    the caption changing under it cannot change the signature either
            mark = len(eng.bus.history)
            async with suppress_overlay(hp, over_bar):
                sig1 = await asyncio.to_thread(src.luma_sig_sync, over_bar)
                eng.bus.emit("partial", text="something completely different and much longer than before, two lines")
                eng.set_state("acting")
                await asyncio.sleep(0.4)
                sig2 = await asyncio.to_thread(src.luma_sig_sync, over_bar)
            assert _hud_ops(eng, mark) == [], "a luma signature blinked the HUD"
            assert sig1 == sig2
            assert hp.lazy_masked >= 2

            # 3. A real planner frame over the bar hides just the bar surface, and is pixel-identical to the HUD-less
            #    screen; a frame elsewhere hides nothing at all
            mark = len(eng.bus.history)
            frame = await src.capture(over_bar, 1280)
            ops = _hud_ops(eng, mark)
            assert [o["op"] for o in ops] == ["hide", "show"] and ops[0].get("scope") == "pill", ops
            assert hp.timeouts == 0
            assert frame.jpeg == base_frame.jpeg, "the HUD leaked into a planner frame"
            await asyncio.sleep(0.2)
            mark = len(eng.bus.history)
            await src.capture(far, 1280)
            assert _hud_ops(eng, mark) == []

            # 4. A signature over a click-through overlay visual hides only the overlay canvases, never the bar
            hp.add_annotation("ring-far", "circle", rect=[far.x + 100, far.y + 100, 160, 50], label="Target")
            await asyncio.sleep(0.35)
            mark = len(eng.bus.history)
            async with suppress_overlay(hp, far):
                await asyncio.to_thread(src.luma_sig_sync, far)
            ops = _hud_ops(eng, mark)
            assert [o["op"] for o in ops] == ["hide", "show"] and ops[0].get("scope") == "overlays", ops
        finally:
            if src is not None:
                src.close()
            if hp is not None:
                await hp.stop()
            if srv is not None:
                await srv.close()
            nd.stop()

    asyncio.run(go())


@pytest.mark.skipif(not _nested_prereqs_ok(), reason="NestedDesktop prerequisites (sway/Hyprland/grim/layer-shell) missing")
def test_nested_bar_metrics_meter_is_persistent_and_never_shifts_the_bar(tmp_path: Path) -> None:
    """The latency / session-spend meter sits in a pinned slot on the bar itself: a muted placeholder before the first
    turn, the live figure afterwards (still there long after the turn), and neither ever moves a control, resizes the
    Wayland surface, or pops the caption pill up just to show numbers."""
    from popoff.bench.nested import NestedDesktop
    from popoff.hud.layout import SHELL_MARGIN_X, SURFACE_W
    from popoff.hud.model import METRICS_PLACEHOLDER
    from popoff.hypr.geometry import Layout
    from popoff.hypr.ipc import HyprIPC

    async def go() -> None:
        nd = NestedDesktop()
        srv = hp = None
        try:
            session = nd.start()
            env = session.child_env()
            ipc = HyprIPC(session)
            eng = FakeEngine(EpochClock())
            eng.set_state("listening")
            hp = HudProcess(session, eng.bus, monitor="HEADLESS-2", log_path=tmp_path / "hud.log",
                            layout_fn=lambda: Layout(tuple(ipc.monitors())))
            srv = ControlServer(eng, session.runtime_dir, on_ack=hp.on_ack)  # type: ignore[arg-type]
            await srv.start()
            await hp.start()
            assert await hp.wait_connected(10.0), f"HUD failed to connect: {hp.log_path}"
            await asyncio.sleep(0.4)

            async def snap(settle: float = 0.3) -> tuple[tuple[Any, ...], dict[str, Any]]:
                await asyncio.sleep(settle)
                assert await hp.ping(timeout=2.0)
                layer = (_find_layer(_hypr_layers(env), "popoff-hud") or ("", {}))[1]
                lay = (hp.last_pong or {}).get("layout") or {}
                geo = (layer.get("x"), layer.get("w"), layer.get("h"),
                       *(tuple(lay.get(k) or ()) for k in ("shell", "chip", "planner", "stop", "kbd", "quit")))
                return geo, lay

            # before the first turn: the slot is already there (muted placeholder) and the caption stays away
            geo0, lay = await snap()
            assert lay.get("chip_text") == METRICS_PLACEHOLDER and lay.get("caption_text") == ""
            shell, chip = lay["shell"], lay["chip"]
            assert shell[0] <= chip[0] and chip[0] + chip[2] <= shell[0] + shell[2] and chip[1] < shell[1] + shell[3]
            assert geo0[1] == SURFACE_W

            # turns report: the figure lands on the bar, the bar never moves, the caption never pops up empty
            for ms, usd, text in ((1667, 0.025, "1667 ms · $0.025"), (12345, 0.123, "12345 ms · $0.123"),
                                  (578, 0.00026, "578 ms · $0.0003"), (123456, 123.456, "123456 ms · $123.456")):
                eng.bus.emit("metrics", ms=ms, session_usd=usd)
                geo, lay = await snap()
                assert lay.get("chip_text") == text and lay.get("caption_text") == "", lay
                assert geo == geo0, f"the bar moved when a turn reported {text!r}: {geo} != {geo0}"

            # persistent: still on the bar long after the old 4 s caption flash would have faded
            eng.bus.emit("metrics", ms=12345, session_usd=0.123)
            geo, lay = await snap(settle=4.8)
            assert lay.get("chip_text") == "12345 ms · $0.123" and geo == geo0

            # speaking: words go to the caption, the meter stays put on the bar
            eng.bus.emit("partial", text="open the firewall settings and turn off the shield for port 8443 please")
            geo, lay = await snap()
            assert lay.get("caption_text", "").startswith("open the firewall") and geo == geo0
            assert lay.get("chip_text") == "12345 ms · $0.123"
            cx = geo0[0] + chip[0] + chip[2] // 2
            m2 = {m.name: m for m in ipc.monitors()}["HEADLESS-2"].rect
            assert hp.overlaps_interactive_rect(GRect(cx, m2.y + chip[1] + chip[3] // 2, 2, 2)) is True

            # widest bar (TTS on) at every anchor still fits the fixed surface with its side margins, meter intact
            hp.set_tts(True)
            widths = set()
            for anchor in ("top-left", "top-right", "top-center"):
                hp.set_bar_anchor(anchor)
                geo, lay = await snap(settle=0.4)
                sh = lay["shell"]
                widths.add(sh[2])
                assert geo[1] == SURFACE_W and lay.get("surface") == [SURFACE_W, geo[2]]
                assert sh[0] >= SHELL_MARGIN_X and sh[0] + sh[2] <= SURFACE_W - SHELL_MARGIN_X, (anchor, sh)
                assert lay.get("chip") and lay["chip"][2] == chip[2]
            assert len(widths) == 1, widths
        finally:
            if hp is not None:
                await hp.stop()
            if srv is not None:
                await srv.close()
            nd.stop()

    asyncio.run(go())
