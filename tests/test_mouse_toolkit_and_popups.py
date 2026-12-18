"""Complete human mouse toolkit, popup/context-menu visibility, closed-loop no_change planning, and NestedDesktop E2E.

Covers:
1. Actuator primitives: right_click, double_click, middle_click, hover, drag (epoch cancel mid-drag releases button,
   TakeoverWatch suppression during moves & takeover on human interference, popup_bounds overhang safety, dead-zone guard).
2. Keyboard aliases in keys.py (-, =, /, del, menu, pgup, etc.) and horizontal scroll (dx) through VoiceBrain & EngineDesk.
3. DesktopEngine: right/double/middle-click & hover NEVER substitute semantic Activate; escalate to Tier 2 when
   geom_ok=False; drag supports element-to-element (`to`) and offset (`dx`/`dy`) with gate, epoch, and flight recorder.
4. A11yReader popup frame classification, screen-offset coordinate calibration, overhang preservation, menu-item prune
   priority, and Tier 2 capture expansion (`_capture_rect_for`) for popup menus.
5. VoiceBrain: plan parsing, destructive gates for new ops, multi-round `right_click` (`done=False`) -> context-menu
   click, `hover` (`done=False`) -> relative `slider`, closed-loop `no_change` self-correction without infinite loops,
   and no pointless re-planning for `hover` / `point` / `fast` / `scroll`.
6. Isolated NestedDesktop E2E on real Hyprland + real Chromium (private XDG_RUNTIME_DIR subprocess; never touches host):
   right_click Chrome tab -> observe popup menu (`Mute site`) -> click `Mute site` -> re-open shows `Unmute site`,
   plus smooth `drag` on an HTML range slider.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from popoff.a11y.reader import A11yReader, ReadResult, prune, screen_hash
from popoff.actuate import keys as K
from popoff.actuate.actuator import Actuator, GuardFailed, Paused
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.takeover import TakeoverWatch
from popoff.brain.brain import DeskContext, EngineDesk, Outcome, VoiceBrain, Win
from popoff.brain.fastlane import fast_settle_mode, match_direct_click
from popoff.brain.llm import BrainLLM
from popoff.brain.plan import Plan, PlanError, Step, needs_confirm, parse_plan
from popoff.brain.spend import SpendMeter
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock, StaleEpoch
from popoff.core.session import Session
from popoff.core.types import (Activate, Candidate, Click, Client, Drag, Frame, GPoint, GRect, Hover, Intent,
                               Observation, Scroll, StepResult, Usage)
from popoff.debug.recorder import FlightRecorder
from popoff.hypr.geometry import IllegalPoint
from popoff.models.creds import Secret
from popoff.models.deciders import Choice
from popoff.models.grounders import Grounding

from .conftest import WIN, FakeHypr

NESTED = Session({"XDG_RUNTIME_DIR": "/tmp/popoff-test-rt", "HYPRLAND_INSTANCE_SIGNATURE": "nested-sig"}, False, "nested")


# ── 1. Actuator: hover, right/double/middle click, drag, safety, epoch cancel, TakeoverWatch, popup_bounds ──

def _make_act(hypr: FakeHypr, backend: RecordingBackend | None = None,
              drag_step_s: float = 0.0) -> tuple[Actuator, RecordingBackend, EpochClock]:
    b = backend or RecordingBackend(hypr)  # type: ignore[arg-type]
    ep = EpochClock()
    return Actuator(b, hypr, lambda: hypr.layout, ep, drag_step_s=drag_step_s, double_click_gap_s=0.0), b, ep  # type: ignore[arg-type]


def test_actuator_hover_moves_without_pressing_any_button(hypr: FakeHypr) -> None:
    a, b, ep = _make_act(hypr)
    a.hover(Hover(GPoint(5300, 800), ep.current, target_client=WIN.address, target_rect=WIN.rect))
    assert b.log == [("move", 5300, 800)]
    assert not a.pressed


def test_actuator_right_double_middle_click_deliver_exact_buttons_and_counts(hypr: FakeHypr) -> None:
    a, b, ep = _make_act(hypr)
    a.click(Click(GPoint(5300, 800), ep.current, button="right", count=1, target_client=WIN.address, target_rect=WIN.rect))
    a.click(Click(GPoint(5310, 810), ep.current, button="left", count=2, target_client=WIN.address, target_rect=WIN.rect))
    a.click(Click(GPoint(5320, 820), ep.current, button="middle", count=1, target_client=WIN.address, target_rect=WIN.rect))
    btns = [e for e in b.log if e[0] == "button"]
    assert btns == [
        ("button", K.BTN_RIGHT, True), ("button", K.BTN_RIGHT, False),
        ("button", K.BTN_LEFT, True), ("button", K.BTN_LEFT, False),
        ("button", K.BTN_LEFT, True), ("button", K.BTN_LEFT, False),
        ("button", K.BTN_MIDDLE, True), ("button", K.BTN_MIDDLE, False),
    ]
    assert not a.pressed


def test_actuator_drag_smooth_path_and_release(hypr: FakeHypr) -> None:
    a, b, ep = _make_act(hypr)
    a.drag(Drag(
        GPoint(5200, 700), GPoint(5600, 900), ep.current, steps=4,
        target_client=WIN.address, target_rect=WIN.rect,
        end_client=WIN.address, end_rect=WIN.rect,
    ))
    assert b.log[0] == ("move", 5200, 700)
    assert b.log[1] == ("button", K.BTN_LEFT, True)
    assert b.log[-1] == ("button", K.BTN_LEFT, False)
    # Normal drag completion MUST NOT emit Escape!
    assert ("key", K.NAMED["esc"], True) not in b.log
    moves = [e for e in b.log if e[0] == "move"]
    assert moves == [("move", 5200, 700), ("move", 5300, 750), ("move", 5400, 800), ("move", 5500, 850), ("move", 5600, 900)]
    assert not a.pressed


def test_actuator_drag_cancel_mid_drag_sends_escape_before_releasing_button(hypr: FakeHypr) -> None:
    ep_ref: list[EpochClock] = []

    class CancelMidDragBackend(RecordingBackend):
        def __init__(self) -> None:
            super().__init__(hypr)  # type: ignore[arg-type]
            self.moves = 0

        def move(self, p: GPoint) -> None:
            super().move(p)
            self.moves += 1
            if self.moves == 3:
                ep_ref[0].bump("barge-in mid drag")

    b = CancelMidDragBackend()
    a, _, ep = _make_act(hypr, b)
    ep_ref.append(ep)
    with pytest.raises(StaleEpoch):
        a.drag(Drag(GPoint(5200, 700), GPoint(5600, 900), ep.current, steps=6,
                    target_client=WIN.address, target_rect=WIN.rect,
                    end_client=WIN.address, end_rect=WIN.rect))
    # Escape MUST be sent while button is still held so the app cancels the drag instead of dropping mid-path!
    esc_down_idx = b.log.index(("key", K.NAMED["esc"], True))
    esc_up_idx = b.log.index(("key", K.NAMED["esc"], False))
    btn_down_idx = b.log.index(("button", K.BTN_LEFT, True))
    btn_up_idx = b.log.index(("button", K.BTN_LEFT, False))
    assert btn_down_idx < esc_down_idx < esc_up_idx < btn_up_idx
    assert not a.pressed


def test_actuator_drag_readback_mismatch_mid_drag_sends_escape_before_release(hypr: FakeHypr) -> None:
    class DriftBackend(RecordingBackend):
        def __init__(self) -> None:
            super().__init__(hypr)  # type: ignore[arg-type]
            self.moves = 0

        def move(self, p: GPoint) -> None:
            super().move(p)
            self.moves += 1
            if self.moves == 2:
                hypr.human_moves_to(GPoint(p.x + 50, p.y))

    b = DriftBackend()
    a, _, ep = _make_act(hypr, b)
    with pytest.raises(GuardFailed, match="read-back"):
        a.drag(Drag(GPoint(5200, 700), GPoint(5600, 900), ep.current, steps=4,
                    target_client=WIN.address, target_rect=WIN.rect,
                    end_client=WIN.address, end_rect=WIN.rect))
    assert b.log.index(("key", K.NAMED["esc"], True)) < b.log.index(("button", K.BTN_LEFT, False))
    assert not a.pressed


def test_actuator_drag_dead_zone_and_paused_refused(hypr: FakeHypr) -> None:
    a, b, ep = _make_act(hypr)
    with pytest.raises(IllegalPoint):
        a.drag(Drag(GPoint(5200, 700), GPoint(100, 100), ep.current))  # dead zone end
    assert b.log == []

    a.pause()
    with pytest.raises(Paused):
        a.hover(Hover(GPoint(5300, 800), ep.current))
    with pytest.raises(Paused):
        a.drag(Drag(GPoint(5200, 700), GPoint(5400, 800), ep.current))
    assert b.log == []


def test_actuator_popup_bounds_allows_overhang_but_guards_window_and_outside(hypr: FakeHypr) -> None:
    a, b, ep = _make_act(hypr)
    # WIN.rect is [5120, 0, 1440, 2560]; point (6600, 200) is on DP-1 (legal monitor) outside WIN.rect!
    overhang_pt = GPoint(6600, 200)
    with pytest.raises(GuardFailed, match="outside target window"):
        a.click(Click(overhang_pt, ep.current, target_client=WIN.address, target_rect=WIN.rect))
    assert b.log == []

    # With popup_bounds covering the overhang, click succeeds while still guarding WIN's rect!
    pb = GRect(5120, 0, 1800, 2560)
    a.click(Click(overhang_pt, ep.current, target_client=WIN.address, target_rect=WIN.rect, popup_bounds=pb))
    assert ("move", 6600, 200) in b.log

    # Still refuses if parent window moved/resized!
    with pytest.raises(GuardFailed, match="moved"):
        a.click(Click(overhang_pt, ep.current, target_client=WIN.address, target_rect=GRect(0, 0, 10, 10), popup_bounds=pb))


def test_takeover_watch_allows_smooth_drag_and_catches_human_yank(hypr: FakeHypr) -> None:
    fired: list[str] = []
    a, _, ep = _make_act(hypr, drag_step_s=0.01)

    def on_takeover(reason: str) -> None:
        fired.append(reason)
        ep.bump(reason)
        a.pause()

    w = TakeoverWatch(hypr, a, on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    try:
        w.arm()
        a.drag(Drag(GPoint(5200, 700), GPoint(5500, 700), ep.current, steps=5))
        w.disarm()
        assert fired == []

        # Yank cursor between drag steps (after move_to readback succeeded, during inter-step sleep)
        sync_count = 0

        def yank_on_sync() -> None:
            nonlocal sync_count
            sync_count += 1
            if sync_count == 2:
                cur = hypr.cursor()
                hypr.human_moves_to(GPoint(cur.x + 80, cur.y))

        a.backend.sync = yank_on_sync  # type: ignore[method-assign]
        w.arm()
        with pytest.raises((StaleEpoch, Paused)):
            a.drag(Drag(GPoint(5200, 700), GPoint(5500, 700), ep.current, steps=10))
        w.disarm()
        assert fired and "cursor moved" in fired[0]
        assert not a.pressed  # button was released cleanly on takeover!
    finally:
        w.close()


def test_key_aliases_and_direct_click_guards() -> None:
    for alias in ("-", "=", "/", ".", ",", "del", "spacebar", "pgup", "pgdn", "menu", "printscreen"):
        assert isinstance(K.code(alias), int)
    # Volume media keys MUST NOT be exposed in keys.py (they trigger Hyprland master system audio bindings
    # and would bypass set_volume/mute scoping!).
    for blocked in ("mute", "volumeup", "volumedown"):
        assert blocked not in K.NAMED
        with pytest.raises(KeyError):
            K.code(blocked)
    # Direct click fast-lane must NEVER claim hover/right-click/double-click/middle-click/drag
    for phrase in ("right click the tab", "double click reports", "middle click the link",
                   "hover over the player", "drag file to trash"):
        assert match_direct_click(phrase) is None


# ── 2. DesktopEngine: never substitute Activate for non-left clicks/hover; drag & recorder ──

def test_plan_for_never_substitutes_semantic_activate_for_right_double_middle_or_hover() -> None:
    eng = SimpleNamespace(prefer_semantic=True)
    btn = Candidate(0, "push button", "Twitch tab", GRect(5200, 20, 200, 40), actions=("click", "doDefault"))
    txt = Candidate(1, "text", "Search", GRect(5200, 80, 200, 30), actions=("activate",))

    # Primary left single-click is a real pointer click too (AT-SPI is only a read-only map)
    lc = DesktopEngine.plan_for(eng, btn, WIN, 1, geom_ok=True)  # type: ignore[arg-type]
    assert isinstance(lc, Click) and lc.point == btn.rect.center and lc.button == "left" and lc.count == 1
    tc = DesktopEngine.plan_for(eng, txt, WIN, 1, geom_ok=True)  # type: ignore[arg-type]
    assert isinstance(tc, Click) and tc.point == txt.rect.center

    # Right-click, double-click, middle-click, hover NEVER substitute Activate!
    rc = DesktopEngine.plan_for(eng, btn, WIN, 1, geom_ok=True, button="right")  # type: ignore[arg-type]
    assert isinstance(rc, Click) and rc.button == "right" and rc.count == 1
    dc = DesktopEngine.plan_for(eng, btn, WIN, 1, geom_ok=True, count=2)  # type: ignore[arg-type]
    assert isinstance(dc, Click) and dc.button == "left" and dc.count == 2
    mc = DesktopEngine.plan_for(eng, btn, WIN, 1, geom_ok=True, button="middle")  # type: ignore[arg-type]
    assert isinstance(mc, Click) and mc.button == "middle" and mc.count == 1
    hv = DesktopEngine.plan_for(eng, btn, WIN, 1, geom_ok=True, hover_only=True)  # type: ignore[arg-type]
    assert isinstance(hv, Hover) and hv.point == btn.rect.center

    # Untrusted geometry (GTK4) escalates to Tier 2 vision (returns None) instead of Activate!
    assert DesktopEngine.plan_for(eng, btn, WIN, 1, geom_ok=False, button="right") is None  # type: ignore[arg-type]
    assert DesktopEngine.plan_for(eng, btn, WIN, 1, geom_ok=False, count=2) is None  # type: ignore[arg-type]
    assert DesktopEngine.plan_for(eng, btn, WIN, 1, geom_ok=False, button="middle") is None  # type: ignore[arg-type]
    assert DesktopEngine.plan_for(eng, btn, WIN, 1, geom_ok=False, hover_only=True) is None  # type: ignore[arg-type]


def test_engine_right_click_hover_drag_gate_and_recorder(hypr: FakeHypr, tmp_path: Path) -> None:
    cands = [
        Candidate(0, "page tab", "Twitch", GRect(5160, 20, 200, 40), actions=("doDefault",)),
        Candidate(1, "list item", "report.pdf", GRect(5200, 200, 120, 30), actions=("click",)),
        Candidate(2, "list item", "Archive", GRect(5500, 200, 120, 30), actions=("click",)),
    ]

    class FakeReader:
        read_gen = 1

        def read(self, c: Client, wake: bool = True, **kw: Any) -> ReadResult:
            return ReadResult(cands, 3, screen_hash(c, cands), 1.0, 1, "chrome", "chromium", "", read_gen=1)

        def activate(self, *a: Any, **kw: Any) -> str:
            raise AssertionError("Semantic Activate MUST NOT be called for right/double/middle/hover/drag!")

    class FakeDecider:
        class spec:
            id = "fake-decider"
            max_choices = 150

        def choose(self, text: str, cs: list[Candidate], rect: GRect, cls: str) -> Choice:
            tl = text.lower()
            hit = next((c.id for c in cs if c.name.lower() in tl), cs[0].id)
            return Choice(hit, 0.99, [(str(hit), 0.99)], Usage("fake-decider"))

    backend = RecordingBackend(hypr)  # type: ignore[arg-type]
    rec = FlightRecorder(root=tmp_path, enabled=True, auto_start=True)
    eng = DesktopEngine.__new__(DesktopEngine)
    eng.session = NESTED
    eng.ipc = hypr  # type: ignore[assignment]
    eng.events = SimpleNamespace(wait_quiet=lambda *a, **kw: (0.0, True), stop=lambda *a: None)  # type: ignore[assignment]
    eng.bus = EventBus()
    eng.epoch = EpochClock()
    eng.reader = FakeReader()  # type: ignore[assignment]
    eng.capture = None  # type: ignore[assignment]
    eng.actuator = Actuator(backend, hypr, lambda: hypr.layout, eng.epoch, drag_step_s=0.0, double_click_gap_s=0.0)  # type: ignore[arg-type]
    eng.watch = SimpleNamespace(arm=lambda: None, disarm=lambda: None, expect_transition=lambda: None)  # type: ignore[assignment]
    eng.tier0 = None  # type: ignore[assignment]
    eng.decider = FakeDecider()  # type: ignore[assignment]
    eng.grounder = None
    eng.prefer_semantic = True
    eng.decision_cap = 150
    eng.recorder = rec
    eng.state = "idle"
    eng._last_obs = None
    eng._text_field = None
    eng._refs_pinned = 0
    eng._popup_hint = None
    eng.warm = None

    async def run() -> None:
        r_rc = await eng.step(Intent("Twitch tab", eng.epoch.current), tier0=False, button="right", settle_mode="none")
        assert r_rc.ok and isinstance(r_rc.action, Click) and r_rc.action.button == "right"
        assert eng._popup_hint is not None  # recorded right-click hint for follow-up popup capture!

        r_hv = await eng.step(Intent("Twitch tab", eng.epoch.current), tier0=False, hover_only=True, settle_mode="none")
        assert r_hv.ok and isinstance(r_hv.action, Hover)

        r_dg = await eng.drag("report.pdf", eng.epoch.current, to="Archive", settle_mode="none")
        assert r_dg.ok and isinstance(r_dg.action, Drag)
        assert r_dg.action.start == cands[1].rect.center and r_dg.action.end == cands[2].rect.center

        # Offset drag
        r_off = await eng.drag("report.pdf", eng.epoch.current, dx=100, dy=-20, settle_mode="none")
        assert r_off.ok and isinstance(r_off.action, Drag)
        assert r_off.action.end == GPoint(cands[1].rect.center.x + 100, cands[1].rect.center.y - 20)

        # Declined drag emits zero input
        before_len = len(backend.log)
        r_dec = await eng.drag("report.pdf", eng.epoch.current, to="Archive",
                               gate=lambda _res: asyncio.sleep(0, result=False), settle_mode="none")
        assert not r_dec.ok and r_dec.reason == "declined"
        assert len(backend.log) == before_len

    try:
        asyncio.run(run())
        rec.flush(timeout=2.0)
        assert rec.events_path is not None
        evs = [json.loads(line) for line in rec.events_path.read_text().splitlines() if line.strip()]
        act_kinds = [e["data"]["action"]["kind"] for e in evs if e["kind"] == "engine.act"]
        assert act_kinds == ["click", "hover", "drag", "drag"]
    finally:
        rec.close()


# ── 3. Popup menu visibility in A11yReader & capture expansion ──

def test_a11y_classify_frames_keeps_unnamed_popup_and_skips_notification() -> None:
    class FakeStateSet:
        def __init__(self, states: set[str]) -> None:
            self._s = states

        def contains(self, s: str) -> bool:
            return s in self._s

    class FakeFrame:
        def __init__(self, role: str, name: str, states: set[str], s_rect: tuple[int, int, int, int]) -> None:
            self._role = role
            self._name = name
            self._st = FakeStateSet(states)
            self._s = s_rect

        def get_role_name(self) -> str:
            return self._role

        def get_name(self) -> str:
            return self._name

        def get_state_set(self) -> FakeStateSet:
            return self._st

        def get_component_iface(self) -> Any:
            s = self._s
            return SimpleNamespace(get_extents=lambda _c: SimpleNamespace(x=s[0], y=s[1], width=s[2], height=s[3]))

    class FakeApp:
        def __init__(self, kids: list[FakeFrame]) -> None:
            self._kids = kids

        def get_child_count(self) -> int:
            return len(self._kids)

        def get_child_at_index(self, i: int) -> FakeFrame:
            return self._kids[i]

    fake_atspi = SimpleNamespace(
        StateType=SimpleNamespace(SHOWING="SHOW", VISIBLE="VIS", ACTIVE="ACT"),
        CoordType=SimpleNamespace(WINDOW="W", SCREEN="S"),
    )
    reader = A11yReader.__new__(A11yReader)
    reader.Atspi = fake_atspi

    client = Client("0xchr", 1, "google-chrome", "Twitch - Google Chrome", GRect(14, 614, 2560, 1440), "21", 0, False, 0)
    main_f = FakeFrame("frame", "Twitch - Google Chrome", {"SHOW", "VIS"}, (0, 0, 2560, 1440))
    toast_f = FakeFrame("notification", "Page added", {"SHOW", "VIS"}, (1000, 80, 300, 60))
    popup_f = FakeFrame("frame", "", {"SHOW", "VIS", "ACT"}, (2450, 1300, 350, 420))  # overhangs right/bottom!
    app = FakeApp([main_f, toast_f, popup_f])

    popups, main = reader._classify_frames([app], client)
    assert main == [main_f]
    assert popups == [popup_f]

    off = reader._screen_offset(main, client)
    assert off == (14, 614)
    prect = reader._popup_union_rect(popups, client, off)
    assert prect == GRect(2464, 1914, 350, 420)  # overhangs client.rect cleanly preserved!


def test_prune_prioritizes_open_menu_items_over_tabs_and_dom_links() -> None:
    dom_links = [Candidate(i, "link", f"Video {i}", GRect(100, 200 + i, 80, 20)) for i in range(200)]
    tab = Candidate(200, "page tab", "Twitch", GRect(40, 10, 180, 36))
    menu_item = Candidate(201, "menu item", "Mute site", GRect(140, 260, 220, 32))
    kept = prune([*dom_links, tab, menu_item], instruction="silence", cap=10)
    kept_ids = {c.id for c in kept}
    assert 201 in kept_ids and 200 in kept_ids


def test_capture_rect_expands_for_popup_rect_and_right_click_hint() -> None:
    eng = DesktopEngine.__new__(DesktopEngine)
    eng._popup_hint = None
    client = Client("0xchr", 1, "google-chrome", "Twitch", GRect(100, 600, 1000, 800), "21", 0, False, 0)
    obs = Observation(1, client, [], "h", popup_rect=GRect(950, 1200, 350, 400))
    assert eng._capture_rect_for(obs) == GRect(100, 600, 1200, 1000)
    # Click guard popup_bounds MUST be the exact observed popup_rect, NEVER the bounding hull with client.rect!
    assert eng._popup_bounds_for(obs) == GRect(950, 1200, 350, 400)

    # Without AT-SPI popup_rect, a recent right_click hint still expands screenshot capture around the right-click
    # point, but MUST NOT widen the click guard (_popup_bounds_for stays None)!
    obs2 = Observation(1, client, [], "h", popup_rect=None)
    eng._popup_hint = ("0xchr", GPoint(1080, 1380), time.monotonic())
    cap = eng._capture_rect_for(obs2)
    assert cap.x2 >= 1500 and cap.y2 >= 1800
    assert eng._popup_bounds_for(obs2) is None


def test_popup_guard_never_allows_clicking_neighboring_tiled_window(layout: Any) -> None:
    """Reviewer finding 1: clicks must NEVER land inside an unrelated neighboring tiled window."""
    win_a = Client("0xa", 10, "google-chrome", "Window A", GRect(0, 600, 960, 1080), "1", 0, False, 0)
    win_b = Client("0xb", 11, "discord", "Window B", GRect(960, 600, 960, 1080), "1", 0, False, 1)
    h = FakeHypr(layout, [win_a, win_b])
    backend = RecordingBackend(h)  # type: ignore[arg-type]
    ep = EpochClock()
    act = Actuator(backend, h, lambda: h.layout, ep, drag_step_s=0.0, double_click_gap_s=0.0)  # type: ignore[arg-type]

    # Case A: speculative _popup_hint (no AT-SPI popup) must NEVER permit clicking (1300, 1000) in neighbor B.
    eng = DesktopEngine.__new__(DesktopEngine)
    eng._popup_hint = ("0xa", GPoint(900, 630), time.monotonic())
    obs_no_popup = Observation(ep.current, win_a, [], "h", popup_rect=None)
    assert eng._popup_bounds_for(obs_no_popup) is None
    with pytest.raises(GuardFailed, match="outside target window"):
        act.click(Click(GPoint(1300, 1000), ep.current, target_client=win_a.address, target_rect=win_a.rect,
                        popup_bounds=eng._popup_bounds_for(obs_no_popup)))

    # Case B: real AT-SPI overhanging popup at (880, 620, 220, 180): point inside popup (1000, 700) IS allowed,
    # while point (1000, 1100) inside neighbor B (which would lie in the bounding hull!) is REFUSED!
    popup = GRect(880, 620, 220, 180)
    obs_popup = Observation(ep.current, win_a, [], "h", popup_rect=popup)
    pb = eng._popup_bounds_for(obs_popup)
    assert pb == popup
    act.click(Click(GPoint(1000, 700), ep.current, target_client=win_a.address, target_rect=win_a.rect, popup_bounds=pb))
    with pytest.raises(GuardFailed, match="outside target window"):
        act.click(Click(GPoint(1000, 1100), ep.current, target_client=win_a.address, target_rect=win_a.rect,
                        popup_bounds=pb))


def test_drag_clamps_offset_to_active_window_and_guards_endpoint(layout: Any) -> None:
    """Reviewer finding 1: offset drags stay inside active window and always carry end_client/end_rect guards."""
    win_a = Client("0xa", 10, "google-chrome", "Window A", GRect(0, 600, 960, 1080), "1", 0, False, 0)
    win_b = Client("0xb", 11, "discord", "Window B", GRect(960, 600, 960, 1080), "1", 0, False, 1)
    h = FakeHypr(layout, [win_a, win_b])
    cand = Candidate(0, "slider", "Volume", GRect(800, 900, 100, 20))

    class FakeReader:
        read_gen = 1

        def read(self, c: Client, wake: bool = True, **kw: Any) -> ReadResult:
            return ReadResult([cand], 1, screen_hash(c, [cand]), 1.0, 1, "chrome", "chromium", "", read_gen=1)

    class FakeDecider:
        class spec:
            id = "fake-decider"
            max_choices = 150

        def choose(self, *_a: Any) -> Choice:
            return Choice(0, 0.99, [("0", 0.99)], Usage("fake-decider"))

    backend = RecordingBackend(h)  # type: ignore[arg-type]
    eng = DesktopEngine.__new__(DesktopEngine)
    eng.session = NESTED
    eng.ipc = h  # type: ignore[assignment]
    eng.events = SimpleNamespace(wait_quiet=lambda *a, **kw: (0.0, True), stop=lambda *a: None)  # type: ignore[assignment]
    eng.bus = EventBus()
    eng.epoch = EpochClock()
    eng.reader = FakeReader()  # type: ignore[assignment]
    eng.capture = None  # type: ignore[assignment]
    eng.actuator = Actuator(backend, h, lambda: h.layout, eng.epoch, drag_step_s=0.0, double_click_gap_s=0.0)  # type: ignore[arg-type]
    eng.watch = SimpleNamespace(arm=lambda: None, disarm=lambda: None, expect_transition=lambda: None)  # type: ignore[assignment]
    eng.tier0 = None  # type: ignore[assignment]
    eng.decider = FakeDecider()  # type: ignore[assignment]
    eng.grounder = None
    eng.prefer_semantic = True
    eng.decision_cap = 150
    eng.recorder = None
    eng.state = "idle"
    eng._last_obs = None
    eng._text_field = None
    eng._refs_pinned = 0
    eng._popup_hint = None
    eng.warm = None

    async def run() -> None:
        r = await eng.drag("Volume", eng.epoch.current, dx=600, dy=0, steps=4, settle_mode="none")
        assert r.ok and isinstance(r.action, Drag)
        # Clamped to active window A's right edge (x2 - 1 = 959), NEVER spilling into neighbor B (x >= 960)!
        assert r.action.end.x == 959 and win_a.rect.contains(r.action.end)
        assert r.action.end_client == win_a.address and r.action.end_rect == win_a.rect

    asyncio.run(run())


def test_vision_settle_uses_identical_rect_pre_and_post_and_clears_stale_popup_hint(layout: Any) -> None:
    """Reviewer findings 1 & 3: vision settle compares identical capture rects and clears _popup_hint on no_change."""
    win_a = Client("0xa", 10, "google-chrome", "Window A", GRect(0, 600, 960, 1080), "1", 0, False, 0)
    h = FakeHypr(layout, [win_a])
    backend = RecordingBackend(h)  # type: ignore[arg-type]

    def _solid_jpeg(rect: GRect) -> bytes:
        # Color depends deterministically on rect dimensions so mismatched capture rects WOULD produce different sigs!
        color = ((rect.w * 7) % 256, (rect.h * 13) % 256, (rect.x + rect.y) % 256)
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color).save(buf, "JPEG")
        return buf.getvalue()

    class FakeCapture:
        def __init__(self) -> None:
            self.sync_rects: list[GRect] = []

        async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
            return Frame(_solid_jpeg(rect), rect, 64, 64)

        def capture_sync(self, rect: GRect, max_side: int = 96) -> Frame:
            self.sync_rects.append(rect)
            return Frame(_solid_jpeg(rect), rect, 64, 64)

    class FakeGrounder:
        class spec:
            id = "fake-grounder"
            max_side = 1280

        def locate(self, text: str, frame: Frame) -> Grounding:
            return Grounding(True, GPoint(900, 630), GRect(880, 610, 40, 40), text, 0.99, Usage("fake-grounder"))

    class EmptyReader:
        read_gen = 1

        def read(self, c: Client, wake: bool = True, **kw: Any) -> ReadResult:
            return ReadResult([], 0, "empty", 1.0, 1, "app", "unknown", "", read_gen=1)

    cap = FakeCapture()
    eng = DesktopEngine.__new__(DesktopEngine)
    eng.session = NESTED
    eng.ipc = h  # type: ignore[assignment]
    eng.events = SimpleNamespace(wait_quiet=lambda *a, **kw: (0.0, True), stop=lambda *a: None)  # type: ignore[assignment]
    eng.bus = EventBus()
    eng.epoch = EpochClock()
    eng.reader = EmptyReader()  # type: ignore[assignment]
    eng.capture = cap  # type: ignore[assignment]
    eng.actuator = Actuator(backend, h, lambda: h.layout, eng.epoch, drag_step_s=0.0, double_click_gap_s=0.0)  # type: ignore[arg-type]
    eng.watch = SimpleNamespace(arm=lambda: None, disarm=lambda: None, expect_transition=lambda: None)  # type: ignore[assignment]
    eng.tier0 = None  # type: ignore[assignment]
    eng.decider = None
    eng.grounder = FakeGrounder()  # type: ignore[assignment]
    eng.prefer_semantic = True
    eng.decision_cap = 150
    eng.recorder = None
    eng.state = "idle"
    eng._last_obs = None
    eng._text_field = None
    eng._refs_pinned = 0
    eng._popup_hint = None
    eng.warm = None

    async def run() -> None:
        # 1. Vision right_click near edge that opens nothing -> pre & post capture_sync MUST use the EXACT same rect
        #    and report no_change, AND clear stale _popup_hint!
        r_rc = await eng.step(Intent("edge target", eng.epoch.current), tier0=False, button="right", settle_mode="full")
        assert r_rc.ok and r_rc.settle_reason == "no_change"
        assert len(cap.sync_rects) >= 2 and len(set(cap.sync_rects)) == 1
        assert eng._popup_hint is None

        # 2. Vision left_click while a prior _popup_hint is active -> clearing _popup_hint inside act() MUST NOT
        #    change the settle rect between pre_sig and post_sig!
        cap.sync_rects.clear()
        eng._popup_hint = ("0xa", GPoint(900, 630), time.monotonic())
        r_lc = await eng.step(Intent("edge target", eng.epoch.current), tier0=False, button="left", settle_mode="full")
        assert r_lc.ok and r_lc.settle_reason == "no_change"
        assert len(cap.sync_rects) >= 2 and len(set(cap.sync_rects)) == 1
        assert eng._popup_hint is None

    asyncio.run(run())


# ── 4. VoiceBrain: plan parsing, destructive backstop, multi-round context menu, closed-loop no_change ──

def test_plan_parse_and_destructive_gates_for_full_mouse_toolkit() -> None:
    p = parse_plan({
        "done": False,
        "steps": [
            {"op": "right_click", "target": "the Twitch tab"},
            {"op": "double_click", "target": "report.pdf"},
            {"op": "middle_click", "target": "the docs link"},
            {"op": "hover", "target": "the video player"},
            {"op": "drag", "target": "report.pdf", "to": "Archive folder"},
            {"op": "drag", "target": "timeline scrubber", "dx": 120, "dy": 0},
            {"op": "scroll", "dx": 5, "target": "the timeline"},
        ],
    })
    assert [s.op for s in p.steps] == ["right_click", "double_click", "middle_click", "hover", "drag", "drag", "scroll"]
    assert p.steps[4].to == "Archive folder"
    assert p.steps[5].dx == 120 and p.steps[6].dx == 5

    # Drag validation
    with pytest.raises(PlanError, match="destination"):
        parse_plan({"done": True, "steps": [{"op": "drag", "target": "report.pdf"}]})
    with pytest.raises(PlanError, match="source target"):
        parse_plan({"done": True, "steps": [{"op": "drag", "to": "Archive"}]})

    # Destructive backstop:
    # - right_click & hover never false-gate on target name unless destructive=True
    assert needs_confirm(Step("right_click", target="Delete item")) is None
    assert needs_confirm(Step("hover", target="Delete button")) is None
    assert needs_confirm(Step("right_click", target="item", destructive=True)) is not None
    # - double_click / middle_click / drag to Trash DO gate automatically!
    assert needs_confirm(Step("double_click", target="Delete account")) is not None
    assert needs_confirm(Step("middle_click", target="Delete item")) is not None
    assert needs_confirm(Step("drag", target="report.pdf", to="Trash")) is not None
    assert needs_confirm(Step("drag", target="report.pdf", to="Archive")) is None

    # Settle policy: right_click is ALWAYS full; hover/drag/double/middle full when done=False
    assert fast_settle_mode([Step("right_click", target="tab")], 0, done=True) == "full"
    assert fast_settle_mode([Step("hover", target="player")], 0, done=False) == "full"
    assert fast_settle_mode([Step("hover", target="player")], 0, done=True) == "fast"
    assert fast_settle_mode([Step("drag", target="a", to="b")], 0, done=False) == "full"


class _FakeKeys:
    def get(self, p: str) -> Secret | None:
        return Secret("sk-ant-test-0000000000000000", "test") if p == "anthropic" else None


class _QueueTransport:
    def __init__(self, plans: list[dict[str, Any]]) -> None:
        self.plans = list(plans)
        self.prompts: list[str] = []

    def post_json(self, _u: str, _h: dict[str, str], payload: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
        self.prompts.append(payload["messages"][0]["content"])
        p = self.plans.pop(0) if self.plans else {"steps": [], "done": True}
        data = {"content": [{"type": "text", "text": json.dumps(p)}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 200, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 0,
                          "output_tokens": 60}}
        return data, 4.0, 5.0

    def warm(self, *_a: Any) -> float:
        return 0.0


class _ToolkitDesk:
    dry = False

    def __init__(self, settle_by_op: dict[str, str] | None = None) -> None:
        self.epoch = EpochClock()
        self.calls: list[tuple[Any, ...]] = []
        self.settle_by_op = settle_by_op or {}

    def context(self) -> DeskContext:
        return DeskContext(Win("google-chrome", "Twitch - Google Chrome", "21", "0xchr"))

    def cancel(self, reason: str) -> int:
        return self.epoch.bump(reason)

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None,
                    *, button: str = "left", count: int = 1) -> Outcome:
        op_key = "right_click" if button == "right" else ("middle_click" if button == "middle" else ("double_click" if count == 2 else "click"))
        res = StepResult(epoch, True, "tier1", target=GRect(100, 20, 180, 36), target_label=f"item '{target}'")
        if gate is not None and not highlight_only and not await gate(res):
            return Outcome(False, "declined", declined=True)
        self.calls.append((op_key, target))
        return Outcome(True, op_key, res.target, res.target_label, settle=self.settle_by_op.get(op_key, "changed"), acted=True)

    async def hover(self, target: str, epoch: int, gate: Any = None, bill: Any = None) -> Outcome:
        self.calls.append(("hover", target))
        return Outcome(True, "hover", GRect(200, 300, 600, 400), f"region '{target}'",
                       settle=self.settle_by_op.get("hover", "no_change"), acted=True)

    async def drag(self, target: str, epoch: int, *, to: str = "", dx: int = 0, dy: int = 0,
                   gate: Any = None, bill: Any = None) -> Outcome:
        self.calls.append(("drag", target, to, dx, dy))
        return Outcome(True, "drag", GRect(300, 300, 40, 40), f"{target} -> {to or (dx, dy)}",
                       settle=self.settle_by_op.get("drag", "changed"), acted=True)

    async def set_slider(self, target: str, percent: int | None, epoch: int, gate: Any = None,
                         bill: Any = None, *, delta: int | None = None) -> Outcome:
        self.calls.append(("slider", target, percent, delta))
        return Outcome(True, "set_value", GRect(150, 700, 120, 20), f"slider '{target}'",
                       settle=self.settle_by_op.get("slider", "changed"), acted=True)

    async def scroll(self, amount: int, epoch: int, target: str = "", bill: Any = None, dx: int = 0) -> Outcome:
        self.calls.append(("scroll", amount, dx, target))
        return Outcome(True, "scroll", settle=self.settle_by_op.get("scroll", "no_change"), acted=True)

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
        self.calls.append(("fast", name, args))
        return Outcome(True, "ok", settle=self.settle_by_op.get("fast", "no_change"), acted=True)

    async def type_text(self, text: str, epoch: int, mode: str = "insert") -> Outcome:
        self.calls.append(("type", text))
        return Outcome(True, "keys", acted=True)

    async def key(self, keys: list[str], epoch: int) -> Outcome:
        self.calls.append(("key", keys))
        return Outcome(True, "key", acted=True)


def test_voicebrain_two_round_right_click_context_menu_mute_site() -> None:
    plans = [
        {"done": False, "steps": [{"op": "right_click", "target": "the Twitch tab"}]},
        {"done": True, "steps": [{"op": "click", "target": "Mute site"}]},
    ]
    desk = _ToolkitDesk()
    tr = _QueueTransport(plans)
    bus = EventBus()
    brain = VoiceBrain(desk, BrainLLM(_FakeKeys(), tr), bus, SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]

    async def run() -> None:
        await brain.hear("mute the Twitch tab")  # type: ignore[misc]
        assert desk.calls == [("right_click", "the Twitch tab"), ("click", "Mute site")]
        assert len(tr.prompts) == 2
        assert "right_click 'the Twitch tab': ok" in tr.prompts[1]
        assert brain.metrics[-1].outcome == "done" and brain.metrics[-1].rounds == 2

    asyncio.run(run())


def test_voicebrain_closed_loop_no_change_self_corrects_and_never_loops_infinitely() -> None:
    # Scenario 1: round 1 clicks with done=True, gets settle=no_change -> VoiceBrain gives round 2 a chance to
    # self-correct (hover + slider delta) instead of blindly stopping!
    plans = [
        {"done": True, "steps": [{"op": "click", "target": "Mute button"}]},
        {"done": True, "steps": [{"op": "hover", "target": "the video player"},
                                 {"op": "slider", "target": "the volume slider", "delta": -15}]},
    ]
    desk = _ToolkitDesk(settle_by_op={"click": "no_change", "slider": "changed"})
    tr = _QueueTransport(plans)
    brain = VoiceBrain(desk, BrainLLM(_FakeKeys(), tr), EventBus(), SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]

    async def run() -> None:
        await brain.hear("turn down the video volume")  # type: ignore[misc]
        assert len(tr.prompts) == 2
        assert "settle=no_change: screen unchanged" in tr.prompts[1]
        assert desk.calls == [
            ("click", "Mute button"),
            ("hover", "the video player"),
            ("slider", "the volume slider", None, -15),
        ]
        assert brain.metrics[-1].outcome == "done"

        # Scenario 2: hover and non-visual copy_text with settle=no_change and done=True MUST NOT trigger a pointless
        # replan; a scroll that verifiably moved nothing does get one more try
        desk2 = _ToolkitDesk(settle_by_op={"hover": "no_change", "scroll": "no_change", "fast": "no_change"})
        tr2 = _QueueTransport([
            {"done": True, "steps": [{"op": "hover", "target": "the video player"}]},
            {"done": True, "steps": [{"op": "scroll", "dx": 5, "target": "the timeline"}]},
            {"done": True, "steps": [], "say": "Already at the end of the timeline"},
            {"done": True, "steps": [{"op": "fast", "fast": "copy_text", "args": '{"text":"abc"}'}]},
        ])
        b2 = VoiceBrain(desk2, BrainLLM(_FakeKeys(), tr2), EventBus(), SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        await b2.hear("hover over the video player")  # type: ignore[misc]
        assert b2.metrics[-1].rounds == 1 and b2.metrics[-1].outcome == "done"
        await b2.hear("scroll right in the timeline")  # type: ignore[misc]
        assert b2.metrics[-1].rounds == 2 and b2.metrics[-1].outcome == "done"
        assert desk2.calls[-1] == ("scroll", 0, 5, "the timeline")
        await b2.hear('copy "abc"')  # type: ignore[misc]
        assert b2.metrics[-1].rounds == 1 and b2.metrics[-1].outcome == "done"

        # Scenario 3: bounded replan cap: two more tries (the second on the frontier model), then a clear HUD message
        # instead of a silent "done"
        desk3 = _ToolkitDesk(settle_by_op={"click": "no_change"})
        tr3 = _QueueTransport([
            {"done": True, "steps": [{"op": "click", "target": "button A"}]},
            {"done": True, "steps": [{"op": "click", "target": "button B"}]},
            {"done": True, "steps": [{"op": "click", "target": "button C"}]},
            {"done": True, "steps": [{"op": "click", "target": "button D"}]},
        ])
        bus3 = EventBus()
        b3 = VoiceBrain(desk3, BrainLLM(_FakeKeys(), tr3), bus3, SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        await b3.hear("click the control")  # type: ignore[misc]
        assert b3.metrics[-1].rounds == 3 and b3.metrics[-1].outcome == "failed"
        assert desk3.calls == [("click", "button A"), ("click", "button B"), ("click", "button C")]
        assert b3.metrics[-1].models[-1] == "claude-sonnet-5-5"
        said = [e.data["text"] for e in bus3.history if e.kind == "say"]
        assert said and said[-1] == "Tried, but clicking Button C changed nothing"

    asyncio.run(run())


# ── 5. Real NestedDesktop E2E: Chrome right_click tab -> popup observed -> click "Mute site" -> "Unmute site" + drag ──

_NESTED_E2E_SCRIPT = r"""
import asyncio
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from popoff.actuate.backends.virtual import VirtualBackend
from popoff.bench.fixtures.server import FixtureServer
from popoff.bench.nested import NestedDesktop
from popoff.bench.scenes import enter
from popoff.core.engine import DesktopEngine
from popoff.core.types import Candidate, GRect, Intent, Usage
from popoff.models.deciders import Choice

signal.signal(signal.SIGTERM, lambda *_a: (_ for _ in ()).throw(SystemExit(143)))

PAGE_HTML = '''<!doctype html>
<html><head><title>NativeMenuTest</title></head>
<body style="margin:40px;font-family:sans-serif;">
  <input id="vol" type="range" min="0" max="100" value="50" style="width:400px;height:40px;" />
  <script>
    const vol = document.getElementById('vol');
    vol.addEventListener('input', () => {
      fetch('/ev', {method: 'POST', body: JSON.stringify({vol: Number(vol.value)})});
    });
  </script>
</body></html>'''


class StubDecider:
    class spec:
        id = "stub"
        max_choices = 150

    def choose(self, text, cands, rect, cls):
        q = text.lower()
        for c in cands:
            if q == "chrome tab" and c.role in ("page tab", "tab"):
                return Choice(c.id, 1.0, [(str(c.id), 1.0)], Usage("stub"))
            if q in (c.name or "").lower():
                return Choice(c.id, 1.0, [(str(c.id), 1.0)], Usage("stub"))
            if q == "volume slider" and c.role == "slider":
                return Choice(c.id, 1.0, [(str(c.id), 1.0)], Usage("stub"))
        return Choice(None, 0.0, [("NONE", 1.0)], Usage("stub"))


class OcrGrounder:
    # Offline Tier-2 vision for the E2E: real pixels of the real frame, located with the tesseract CLI (no cloud model)
    class spec:
        id = "tesseract-ocr"
        max_side = 4000

    def __init__(self, workdir):
        self.workdir = workdir
        self.calls = []

    def locate(self, text, frame):
        import re as _re
        from popoff.models.grounders import Grounding
        m = _re.search(r"'([^']+)'\)\s*$", text)
        want = (m.group(1) if m else text.split(" (the ")[0]).lower().split()
        self.calls.append(" ".join(want))
        img = self.workdir / "ocr.jpg"
        img.write_bytes(frame.jpeg)
        tsv = subprocess.run(["tesseract", str(img), "-", "tsv"], capture_output=True, text=True, timeout=20).stdout
        lines = {}
        for row in tsv.splitlines()[1:]:
            f = row.split("\t")
            if len(f) < 12 or not f[11].strip():
                continue
            lines.setdefault((f[2], f[3], f[4]), []).append(
                (f[11].strip().lower(), int(f[6]), int(f[7]), int(f[8]), int(f[9])))
        for words in lines.values():
            toks = [w[0] for w in words]
            for i in range(len(toks) - len(want) + 1):
                if toks[i:i + len(want)] == want:
                    seg = words[i:i + len(want)]
                    x0, y0 = min(w[1] for w in seg), min(w[2] for w in seg)
                    x1, y1 = max(w[1] + w[3] for w in seg), max(w[2] + w[4] for w in seg)
                    box = frame.rect_to_global(x0, y0, x1, y1)
                    return Grounding(True, box.center, box, " ".join(want), 0.9, Usage(self.spec.id), "ocr")
        return Grounding(False, usage=Usage(self.spec.id), raw="ocr: not found")


async def run_e2e():
    nd = NestedDesktop()
    rt_file = os.environ.get("POPOFF_E2E_RT_FILE")
    if rt_file:
        Path(rt_file).write_text(str(nd.rt))
    with nd as session:
        enter(session)
        nd_rt = Path(session.env["XDG_RUNTIME_DIR"])
        www = nd_rt / "www"
        www.mkdir()
        (www / "index.html").write_text(PAGE_HTML)
        srv = FixtureServer(extra_dir=www)
        proc = None
        eng = None
        try:
            # Launch isolated Chromium inside NestedDesktop
            from popoff.hypr.ipc import HyprIPC
            ipc_tmp = HyprIPC(session)
            m2 = next(m for m in ipc_tmp.monitors() if m.name == "HEADLESS-2")
            ipc_tmp.move_cursor(m2.rect.center)
            proc = subprocess.Popen(
                [
                    "google-chrome-stable", "--ozone-platform=wayland",
                    f"--user-data-dir={nd_rt}/chrome",
                    "--no-first-run", "--no-default-browser-check", "--password-store=basic",
                    "--disable-sync", "--disable-background-networking",
                    "--disable-features=Translate,MediaRouter,OptimizationHints,AutofillServerCommunication",
                    "--new-window", srv.url("index.html"),
                ],
                env=session.env,
                stdout=open(nd_rt / "chrome.log", "wb"),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + 20.0
            chr_c = None
            while time.monotonic() < deadline and chr_c is None:
                chr_c = next((c for c in ipc_tmp.clients() if "NativeMenuTest" in c.title), None)
                time.sleep(0.1)
            assert chr_c is not None, "Chrome did not map in NestedDesktop"
            time.sleep(2.0)
            ipc_tmp.dispatch(f'hl.dsp.focus({{ window = "address:{chr_c.address}" }})')
            time.sleep(0.3)

            ocr = OcrGrounder(nd_rt)
            eng = DesktopEngine(session, VirtualBackend(session, ipc_tmp), decider=StubDecider(), grounder=ocr)
            eng.tier0.allow_external = False

            # Wake Chrome AT-SPI
            obs0 = await eng.observe()
            assert any(c.role in ("page tab", "tab") for c in obs0.candidates), "Chrome tab not visible in AT-SPI"

            # 1. Right-click Chrome tab (MUST deliver real pointer BTN_RIGHT, never Activate!)
            r_rc = await eng.step(Intent("chrome tab", eng.epoch.current), tier0=False, button="right", settle_mode="full")
            assert r_rc.ok and r_rc.reason == "right_click", f"right_click failed: {r_rc}"

            # 2. Observe opened context menu via A11yReader: popup_rect + "Mute site" MUST be visible!
            obs_menu = await eng.observe()
            menu_names = [c.name for c in obs_menu.candidates if c.role == "menu item"]
            assert obs_menu.popup_rect is not None, f"popup_rect missing! menu_names={menu_names}"
            assert "Mute site" in menu_names, f"'Mute site' not found in menu: {menu_names}"

            # 3. Click "Mute site" via DesktopEngine: a REAL pointer click. The open popup's AT-SPI rects are guesses
            # (Wayland), so the target is grounded on real pixels (Tier 2) instead of clicked at its AT-SPI rect.
            assert all(not c.pointer_ok for c in obs_menu.candidates if c.role == "menu item")
            r_mute = await eng.step(Intent("Mute site", eng.epoch.current), tier0=False, settle_mode="full")
            assert r_mute.ok, f"clicking Mute site failed: {r_mute}"
            assert r_mute.tier == "tier2" and r_mute.reason == "click", f"not a grounded pointer click: {r_mute}"
            assert ocr.calls and ocr.calls[-1] == "mute site", ocr.calls

            # 4. Re-open tab context menu via right_click -> MUST now show "Unmute site"!
            r_rc2 = await eng.step(Intent("chrome tab", eng.epoch.current), tier0=False, button="right", settle_mode="full")
            assert r_rc2.ok
            obs_menu2 = await eng.observe()
            menu_names2 = [c.name for c in obs_menu2.candidates if c.role == "menu item"]
            assert "Unmute site" in menu_names2, f"'Unmute site' not found after muting: {menu_names2}"

            # Dismiss menu with Escape
            from popoff.core.types import Key
            await eng.act(Key(("esc",), eng.epoch.current))
            time.sleep(0.2)

            # 5. Drag the HTML range slider left by -120px via DesktopEngine.drag!
            since = time.time()
            r_drag = await eng.drag("volume slider", eng.epoch.current, dx=-120, dy=0, steps=6, settle_mode="fast")
            assert r_drag.ok, f"drag failed: {r_drag}"
            time.sleep(0.25)
            evs = [e["vol"] for e in srv.events(since) if "vol" in e]
            assert evs and evs[-1] < 45, f"slider did not move down on drag: evs={evs}"

            print(json.dumps({
                "ok": True,
                "popup_rect": obs_menu.popup_rect.as_list(),
                "menu_count": len(menu_names),
                "muted_verified": "Unmute site" in menu_names2,
                "drag_slider_values": evs,
            }))
        finally:
            if eng is not None:
                eng.close()
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    pass
            srv.close()

asyncio.run(run_e2e())
"""


def _sweep_nested_strays(rt_path: Path) -> None:
    """Kill any process still holding ``XDG_RUNTIME_DIR=<rt_path>`` and remove ``rt_path`` (timeout safety net)."""
    marker = f"XDG_RUNTIME_DIR={rt_path}".encode()
    me = os.getpid()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        found = False
        for d in Path("/proc").iterdir():
            if not d.name.isdigit() or int(d.name) == me:
                continue
            try:
                if marker in (d / "environ").read_bytes().split(b"\0"):
                    os.kill(int(d.name), sig)
                    found = True
            except (OSError, ProcessLookupError):
                continue
        if not found:
            break
        if sig == signal.SIGTERM:
            time.sleep(0.5)
    shutil.rmtree(rt_path, ignore_errors=True)


def test_nested_desktop_chrome_right_click_mute_site_and_drag_e2e() -> None:
    """Strictly isolated NestedDesktop E2E: right_click Chrome tab -> observe popup -> click Mute site -> drag slider."""
    missing = [
        tool for tool in ("google-chrome-stable", "Hyprland", "sway", "dbus-daemon", "busctl", "hyprctl", "tesseract")
        if shutil.which(tool) is None
    ]
    if not Path("/usr/lib/at-spi2-registryd").exists():
        missing.append("/usr/lib/at-spi2-registryd")
    if missing:
        pytest.skip(f"NestedDesktop Chrome E2E unavailable (missing: {', '.join(missing)})")

    with tempfile.NamedTemporaryFile(prefix="pp-e2e-rt-", delete=False) as tf:
        rt_file = Path(tf.name)
    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "POPOFF_E2E_RT_FILE": str(rt_file),
    }
    proc = subprocess.Popen(
        [sys.executable, "-c", _NESTED_E2E_SCRIPT],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        try:
            stdout, stderr = proc.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                stdout, stderr = proc.communicate()
            pytest.fail(f"NestedDesktop E2E timed out after 60s:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}")
        assert proc.returncode == 0, f"NestedDesktop E2E failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        payload = json.loads(stdout.strip().splitlines()[-1])
        assert payload["ok"] is True
        assert payload["muted_verified"] is True
        assert payload["menu_count"] >= 8
        assert payload["drag_slider_values"][-1] < 45
    finally:
        try:
            rt_txt = rt_file.read_text().strip()
        except OSError:
            rt_txt = ""
        rt_file.unlink(missing_ok=True)
        if rt_txt:
            _sweep_nested_strays(Path(rt_txt))
