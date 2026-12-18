"""Milestones P1.3 / P1.4b / P1.5b and P2.1-P2.5 (parity checklist): keyboard + click primitives, layer surfaces,
HUD-ring-free vision settle, honest outcomes after a confirmed step, visual/UI-aware planning, screen text + full
answers, multi-monitor + clock context, read-only clipboard, native screencopy with grim fallback, low-confidence
grounding refusal.

Everything here runs against fakes of the compositor / input / model boundaries, except the last test, which runs
the real native screencopy + clipboard + AT-SPI screen text inside an isolated NestedDesktop subprocess (private
``XDG_RUNTIME_DIR``; never the host session).
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from popoff.a11y.reader import A11yReader, ReadResult
from popoff.actuate import keys as K
from popoff.actuate.actuator import Actuator, GuardFailed
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.clipboard import read_capped
from popoff.brain.brain import DeskContext, EngineDesk, Outcome, VoiceBrain, Win, summary
from popoff.brain.llm import BrainLLM, image_tokens
from popoff.brain.perceive import Perception, ScreenNeed, clock_line, screen_need
from popoff.brain.plan import PlanError, Step, parse_plan
from popoff.brain.spend import SpendMeter
from popoff.capture.auto import AutoSource
from popoff.capture.grim import CaptureError
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock, StaleEpoch
from popoff.core.session import Session
from popoff.core.types import Click, Client, Frame, GPoint, GRect, Intent, Key, StepResult, Usage
from popoff.hypr.layers import Layer, match_layer, parse_layers
from popoff.models.creds import Secret
from popoff.models.grounders import Grounder, Grounding
from popoff.models import registry

from .conftest import FakeHypr

NESTED = Session({"XDG_RUNTIME_DIR": "/tmp/popoff-test-rt", "HYPRLAND_INSTANCE_SIGNATURE": "nested-sig"}, False, "nested")
WIN_A = Client("0xa", 10, "google-chrome", "Window A", GRect(0, 600, 960, 1080), "1", 0, False, 0)


# ── P1.3 keyboard + click primitives ──

def test_named_keys_cover_keypad_function_and_lock_keys_but_never_volume() -> None:
    assert [K.code(f"kp_{i}") for i in range(10)] == [82, 79, 80, 81, 75, 76, 77, 71, 72, 73]
    assert (K.code("kp_enter"), K.code("kp_plus"), K.code("kp_minus"), K.code("kp_multiply"), K.code("kp_divide"),
            K.code("kp_dot")) == (96, 78, 74, 55, 98, 83)
    assert [K.code(f"f{i}") for i in range(13, 25)] == list(range(183, 195))
    assert (K.code("pause"), K.code("numlock"), K.code("scrolllock")) == (119, 69, 70)
    assert (K.code("arrowup"), K.code("arrowdown"), K.code("arrowleft"), K.code("arrowright")) == \
        (K.code("up"), K.code("down"), K.code("left"), K.code("right"))
    for blocked in ("mute", "volumedown", "volumeup"):
        with pytest.raises(KeyError):
            K.code(blocked)


def _act(hypr: FakeHypr, backend: RecordingBackend | None = None, **kw: Any) -> tuple[Actuator, RecordingBackend,
                                                                                         EpochClock]:
    b = backend or RecordingBackend(hypr)  # type: ignore[arg-type]
    ep = EpochClock()
    a = Actuator(b, hypr, lambda: hypr.layout, ep, double_click_gap_s=0.0, key_repeat_gap_s=0.0, **kw)  # type: ignore[arg-type]
    return a, b, ep


def test_modifier_click_holds_modifiers_around_every_press_and_releases_them(layout: Any) -> None:
    h = FakeHypr(layout, [WIN_A])
    a, b, ep = _act(h)
    a.click(Click(GPoint(400, 900), ep.current, count=1, target_client="0xa", target_rect=WIN_A.rect,
                  modifiers=("ctrl", "shift")))
    keys = [e for e in b.log if e[0] in ("key", "button")]
    ctrl, shift, left = K.CLICK_MODIFIERS["ctrl"], K.CLICK_MODIFIERS["shift"], K.BUTTONS["left"]
    assert keys[:2] == [("key", ctrl, True), ("key", shift, True)]
    assert keys[2:4] == [("button", left, True), ("button", left, False)]
    assert ("key", ctrl, False) in keys[4:] and ("key", shift, False) in keys[4:]
    assert not a.pressed

    # a triple click with a modifier: three press/release pairs, all inside the held modifier
    b.log.clear()
    a.click(Click(GPoint(400, 900), ep.current, count=3, target_client="0xa", target_rect=WIN_A.rect,
                  modifiers=("alt",)))
    seq = [e for e in b.log if e[0] in ("key", "button")]
    alt = K.CLICK_MODIFIERS["alt"]
    assert seq[0] == ("key", alt, True) and seq[-1] == ("key", alt, False)
    assert [e for e in seq if e[0] == "button"] == [("button", left, True), ("button", left, False)] * 3

    with pytest.raises(GuardFailed, match="modifier"):
        a.click(Click(GPoint(400, 900), ep.current, target_client="0xa", target_rect=WIN_A.rect,
                      modifiers=("hyper",)))
    assert not a.pressed


def test_modifier_click_failing_mid_press_never_leaves_a_modifier_latched(layout: Any) -> None:
    h = FakeHypr(layout, [WIN_A])

    class Exploding(RecordingBackend):
        def button(self, code: int, down: bool) -> None:
            super().button(code, down)
            if down:
                raise OSError("uinput write failed")

    a, b, ep = _act(h, Exploding(h))  # type: ignore[arg-type]
    with pytest.raises(OSError):
        a.click(Click(GPoint(400, 900), ep.current, target_client="0xa", target_rect=WIN_A.rect, modifiers=("super",)))
    assert not a.pressed
    sup = K.CLICK_MODIFIERS["super"]
    assert b.log[-1] == ("key", sup, False)  # the held modifier is released even though the click blew up


def test_key_repeat_counts_presses_and_a_barge_in_stops_between_presses(layout: Any) -> None:
    h = FakeHypr(layout, [WIN_A])
    a, b, ep = _act(h)
    down = K.code("down")
    a.key(Key(("down",), ep.current, repeat=5))
    assert [e for e in b.log if e[0] == "key"] == [("key", down, True), ("key", down, False)] * 5
    b.log.clear()
    a.key(Key(("down",), ep.current, repeat=500))  # capped
    assert sum(1 for e in b.log if e == ("key", down, True)) == K.MAX_KEY_REPEAT

    class BargeIn(RecordingBackend):
        presses = 0

        def key(self, code: int, down_: bool) -> None:
            super().key(code, down_)
            if code == down and down_:
                BargeIn.presses += 1
                if BargeIn.presses == 2:
                    ep2.bump("barge-in")

    a2, b2, ep2 = _act(h, BargeIn(h))  # type: ignore[arg-type]
    with pytest.raises(StaleEpoch):
        a2.key(Key(("ctrl", "down"), ep2.current, repeat=10))
    assert BargeIn.presses == 2
    assert not a2.pressed  # ctrl and down both released


def test_key_hold_is_cancellable_while_held(layout: Any) -> None:
    h = FakeHypr(layout, [WIN_A])
    a, b, ep = _act(h, hold_slice_s=0.01)
    space = K.code("space")
    t0 = time.monotonic()
    a.key(Key(("space",), ep.current, hold_ms=120))
    assert time.monotonic() - t0 >= 0.11
    assert [e for e in b.log if e[0] == "key"] == [("key", space, True), ("key", space, False)]

    b.log.clear()
    threading.Timer(0.05, lambda: ep.bump("stop")).start()
    t0 = time.monotonic()
    with pytest.raises(StaleEpoch):
        a.key(Key(("space",), ep.current, hold_ms=5000))
    assert time.monotonic() - t0 < 1.0
    assert ("key", space, False) in b.log and not a.pressed


def test_plan_parses_triple_click_modifiers_repeat_and_hold() -> None:
    p = parse_plan({"done": True, "steps": [
        {"op": "triple_click", "target": "the address bar"},
        {"op": "click", "target": "the docs link", "modifiers": ["ctrl"]},
        {"op": "key", "keys": ["down"], "amount": 99},
        {"op": "key", "keys": ["space"], "hold_ms": 99999},
        {"op": "key", "keys": ["t"], "modifiers": ["ctrl"]},
    ]})
    assert p.steps[0].op == "triple_click"
    assert p.steps[1].modifiers == ["ctrl"] and p.steps[1].describe().startswith("ctrl+click")
    assert p.steps[2].amount == K.MAX_KEY_REPEAT
    assert p.steps[3].hold_ms == K.MAX_KEY_HOLD_MS
    assert p.steps[4].keys == ["ctrl", "t"]  # modifiers on a key step fold into the chord
    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "type", "text": "x", "modifiers": ["ctrl"]}]})
    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "click", "target": "x", "hold_ms": 300}]})
    long_answer = "The error says the config file is missing a closing brace on line 12. " * 6
    assert parse_plan({"done": True, "steps": [], "say": long_answer}).say == long_answer.strip()


# ── shared fakes for VoiceBrain ──

class _Keys:
    def get(self, p: str) -> Secret | None:
        return Secret("sk-ant-test-0000000000000000", "test") if p == "anthropic" else None


class _Transport:
    def __init__(self, plans: list[dict[str, Any]]) -> None:
        self.plans = list(plans)
        self.payloads: list[dict[str, Any]] = []

    def post_json(self, _u: str, _h: dict[str, str], payload: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
        self.payloads.append(payload)
        p = self.plans.pop(0) if self.plans else {"steps": [], "done": True}
        data = {"content": [{"type": "text", "text": json.dumps(p)}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 200, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 0,
                          "output_tokens": 60}}
        return data, 4.0, 5.0

    def warm(self, *_a: Any) -> float:
        return 0.0

    def text(self, i: int) -> str:
        c = self.payloads[i]["messages"][0]["content"]
        return c if isinstance(c, str) else next(b["text"] for b in c if b["type"] == "text")

    def images(self, i: int) -> list[dict[str, Any]]:
        c = self.payloads[i]["messages"][0]["content"]
        return [] if isinstance(c, str) else [b for b in c if b["type"] == "image"]


def _jpeg(color: tuple[int, int, int] = (40, 80, 120), size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


class _Desk:
    dry = False

    def __init__(self, perception: Perception | None = None) -> None:
        self.epoch = EpochClock()
        self.calls: list[tuple[Any, ...]] = []
        self.needs: list[ScreenNeed] = []
        self.perception = perception or Perception()

    def context(self) -> DeskContext:
        return DeskContext(Win("google-chrome", "Docs - Google Chrome", "1", "0xc"), "DP-3")

    def cancel(self, reason: str) -> int:
        return self.epoch.bump(reason)

    async def perceive(self, need: ScreenNeed) -> Perception:
        self.needs.append(need)
        p = self.perception
        out = Perception(ui=list(p.ui), ui_count=p.ui_count, text=p.text if need.text else "",
                         clipboard=p.clipboard if need.clipboard else "",
                         images=list(p.images) if need.image else [], layers=list(p.layers))
        return out

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None, *,
                    button: str = "left", count: int = 1, modifiers: tuple[str, ...] = ()) -> Outcome:
        res = StepResult(epoch, True, "tier1", target=GRect(100, 20, 180, 36), target_label=f"link '{target}'")
        if gate is not None and not highlight_only and not await gate(res):
            return Outcome(False, "declined", declined=True)
        self.calls.append(("click", target, button, count, tuple(modifiers)))
        return Outcome(True, "click", res.target, res.target_label, settle="changed", acted=True)

    async def key(self, keys: list[str], epoch: int, repeat: int = 1, hold_ms: int = 0) -> Outcome:
        self.calls.append(("key", tuple(keys), repeat, hold_ms))
        return Outcome(True, "key", acted=True)

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
        self.calls.append(("fast", name, args))
        if name == "list_tabs":
            return Outcome(True, "3 tabs: 1. Inbox; 2. Docs; 3. Twitch", acted=False)
        return Outcome(True, "ok", acted=True)

    async def type_text(self, text: str, epoch: int, mode: str = "insert") -> Outcome:
        self.calls.append(("type", text))
        return Outcome(True, "keys", acted=True)


def _brain(desk: Any, plans: list[dict[str, Any]], **kw: Any) -> tuple[VoiceBrain, _Transport, EventBus]:
    tr = _Transport(plans)
    bus = EventBus()
    b = VoiceBrain(desk, BrainLLM(_Keys(), tr), bus, SpendMeter(2.0), fast_lane=False, confirm_timeout_s=3, **kw)  # type: ignore[arg-type]
    b.clock = lambda: datetime(2026, 12, 15, 14, 3, tzinfo=timezone(timedelta(hours=-5), "EST"))
    return b, tr, bus


def _hear(b: VoiceBrain, text: str) -> None:
    async def go() -> None:
        t = b.hear(text)
        if t is not None:
            await t
    asyncio.run(go())


def test_brain_passes_modifiers_triple_click_and_key_repeat_hold_to_the_desk() -> None:
    desk = _Desk()
    b, tr, _bus = _brain(desk, [{"done": True, "steps": [
        {"op": "click", "target": "the docs link", "modifiers": ["ctrl"]},
        {"op": "triple_click", "target": "the address bar"},
        {"op": "key", "keys": ["down"], "amount": 4},
        {"op": "key", "keys": ["space"], "hold_ms": 800},
    ]}])
    _hear(b, "ctrl click the docs link then select the address bar and press down four times")
    assert desk.calls == [
        ("click", "the docs link", "left", 1, ("ctrl",)),
        ("click", "the address bar", "left", 3, ()),
        ("key", ("down",), 4, 0),
        ("key", ("space",), 1, 800),
    ]
    assert b.metrics[-1].outcome == "done"


# ── P1.5b: honest outcome after a confirmed step ──

def test_confirmed_step_with_unrun_followups_in_the_last_round_is_incomplete_not_done() -> None:
    desk = _Desk()
    b, tr, bus = _brain(desk, [{"done": True, "steps": [
        {"op": "click", "target": "Delete account", "destructive": True, "label": "Delete account"},
        {"op": "click", "target": "the Confirm button"},
        {"op": "type", "text": "bye"},
    ]}])
    b.max_rounds = 1

    async def go() -> None:
        task = b.hear("delete my account and confirm it")
        end = time.monotonic() + 2
        while not b.confirming:
            assert time.monotonic() < end
            await asyncio.sleep(0.005)
        b.hear("yes")
        await task  # type: ignore[misc]

    asyncio.run(go())
    assert [c[1] for c in desk.calls] == ["Delete account"]
    assert b.metrics[-1].outcome == "incomplete"
    says = [e.data.get("text", "") for e in bus.history if e.kind == "say"]
    assert any("2 more steps not run" in s for s in says), says


# ── P1.5b: the HUD target ring never pollutes vision settle ──

class _RingOverlay:
    """PopOff's HUD as the compositor sees it: the target ring fades in after the ``target`` event (each captured
    frame shows it brighter until it is fully drawn) unless the HUD is suppressed for the capture."""

    def __init__(self) -> None:
        self.ring_frames = -1  # -1: no ring yet
        self.hidden = 0
        self.suppressions = 0

    @contextlib.asynccontextmanager
    async def _ctx(self):  # noqa: ANN202
        self.hidden += 1
        self.suppressions += 1
        try:
            yield
        finally:
            self.hidden -= 1

    def suppressed(self) -> Any:
        return self._ctx()


class _RingBus(EventBus):
    def __init__(self, overlay: _RingOverlay) -> None:
        super().__init__()
        self.overlay = overlay

    def emit(self, kind: str, **data: Any) -> None:
        if kind == "target":
            self.overlay.ring_frames = 0
        super().emit(kind, **data)


class _RingCapture:
    def __init__(self, overlay: _RingOverlay) -> None:
        self.overlay = overlay

    def _frame(self, rect: GRect) -> Frame:
        ov = self.overlay
        if ov.ring_frames < 0 or ov.hidden:
            color = (90, 90, 90)  # the app itself never changes: the click opened nothing
        else:
            alpha = min(1.0, 0.25 + 0.25 * ov.ring_frames)
            ov.ring_frames += 1
            color = (90 + int(160 * alpha), 90, 90)
        return Frame(_jpeg(color), rect, 64, 48)

    async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
        return self._frame(rect)

    def capture_sync(self, rect: GRect, max_side: int = 96) -> Frame:
        return self._frame(rect)


class _FixedGrounder:
    class spec:
        id = "fake-grounder"
        max_side = 1280

    def __init__(self, g: Grounding | None = None) -> None:
        self.g = g

    def locate(self, text: str, frame: Frame) -> Grounding:
        return self.g or Grounding(True, GPoint(400, 900), GRect(380, 880, 40, 40), text, 0.95, Usage("fake-grounder"))


class _EmptyReader:
    read_gen = 1

    def read(self, c: Client, wake: bool = True, **kw: Any) -> ReadResult:
        return ReadResult([], 0, "empty", 1.0, 1, "app", "unknown", "", read_gen=1)


def _fake_engine(h: FakeHypr, capture: Any, grounder: Any, bus: EventBus | None = None) -> DesktopEngine:
    eng = DesktopEngine.__new__(DesktopEngine)
    eng.session = NESTED
    eng.ipc = h  # type: ignore[assignment]
    eng.events = SimpleNamespace(wait_quiet=lambda *a, **kw: (0.0, True), stop=lambda *a: None)  # type: ignore[assignment]
    eng.bus = bus or EventBus()
    eng.epoch = EpochClock()
    eng.reader = _EmptyReader()  # type: ignore[assignment]
    eng.capture = capture
    eng.actuator = Actuator(RecordingBackend(h), h, lambda: h.layout, eng.epoch, double_click_gap_s=0.0)  # type: ignore[arg-type]
    eng.watch = SimpleNamespace(arm=lambda: None, disarm=lambda: None, expect_transition=lambda: None)  # type: ignore[assignment]
    eng.tier0 = None  # type: ignore[assignment]
    eng.decider = None
    eng.grounder = grounder
    eng.prefer_semantic = True
    eng.decision_cap = 150
    eng.recorder = None
    eng.state = "idle"
    eng._last_obs = None
    eng._text_field = None
    eng._refs_pinned = 0
    eng._popup_hint = None
    eng.warm = None
    return eng


def test_vision_settle_signatures_are_taken_with_the_hud_ring_hidden(layout: Any) -> None:
    h = FakeHypr(layout, [WIN_A])
    ov = _RingOverlay()
    cap = _RingCapture(ov)
    cap.overlay = ov  # type: ignore[attr-defined]  # the engine finds the HUD hook on its capture source
    eng = _fake_engine(h, cap, _FixedGrounder(), _RingBus(ov))
    r = asyncio.run(eng.step(Intent("the dead button", eng.epoch.current), tier0=False, settle_mode="full"))
    assert r.ok
    assert r.settle_reason == "no_change", "the ring fading in must not read as the click changing the screen"
    assert ov.suppressions >= 2  # pre-signature + the settle poll loop


# ── P1.4b: layer surfaces (launcher / bar / notifications) ──

LAYERS_JSON = {
    "DP-3": {"levels": {
        "0": [{"address": "0xbg", "x": 0, "y": 600, "w": 5120, "h": 1440, "namespace": "omarchy-background", "pid": 9}],
        "2": [{"address": "0xbar3", "x": 0, "y": 600, "w": 5120, "h": 1440, "namespace": "omarchy-bar", "pid": 9}],
        "3": [{"address": "0xnote", "x": 4700, "y": 640, "w": 400, "h": 120, "namespace": "omarchy-notifications",
               "pid": 9}],
    }},
    "DP-2": {"levels": {
        "2": [{"address": "0xbar2", "x": 5120, "y": 0, "w": 1440, "h": 2560, "namespace": "omarchy-bar", "pid": 9}],
    }},
}


def test_parse_and_match_layers_prefers_spoken_surface_on_the_cursor_monitor(layout: Any) -> None:
    layers = parse_layers(LAYERS_JSON)
    assert {ly.namespace for ly in layers} == {"omarchy-background", "omarchy-bar", "omarchy-notifications"}
    assert not next(ly for ly in layers if ly.namespace == "omarchy-background").interactive
    mons = layout.monitors
    bar = match_layer("click the wifi icon in the top bar", layers, mons, GPoint(5500, 300))
    assert bar is not None and bar.address == "0xbar2"  # the bar on the monitor under the cursor
    note = match_layer("dismiss the notification", layers, mons, GPoint(100, 700))
    assert note is not None and note.address == "0xnote"
    assert match_layer("click the Save button", layers, mons, GPoint(100, 700)) is None
    launcher = Layer("0xl", "walker", GRect(2000, 900, 800, 500), 3, "DP-3")
    assert match_layer("Firefox", [*layers, launcher], mons, GPoint(100, 700)) == launcher  # an open launcher


class _LayerHypr(FakeHypr):
    def __init__(self, layout: Any, clients: list[Client], layers: list[Layer]) -> None:
        super().__init__(layout, clients)
        self._layers = layers

    def layers(self) -> list[Layer]:
        return list(self._layers)

    def active_client(self) -> Client | None:
        return self._clients[0] if self._clients else None


def test_engine_clicks_inside_a_layer_with_a_layer_guard_and_window_guard_unchanged(layout: Any) -> None:
    note = Layer("0xnote", "omarchy-notifications", GRect(4700, 640, 400, 120), 3, "DP-3", 9)
    h = _LayerHypr(layout, [WIN_A], [note])

    class Cap:
        overlay = None

        def __init__(self) -> None:
            self.rects: list[GRect] = []

        async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
            self.rects.append(rect)
            return Frame(_jpeg(), rect, 64, 48)

        def capture_sync(self, rect: GRect, max_side: int = 96) -> Frame:
            return Frame(_jpeg(), rect, 64, 48)

    cap = Cap()
    eng = _fake_engine(h, cap, _FixedGrounder(Grounding(True, GPoint(4900, 700), GRect(4880, 690, 40, 20), "x", 0.9,
                                                                 Usage("fake-grounder"))))
    r = asyncio.run(eng.step(Intent("dismiss the notification", eng.epoch.current), tier0=False, settle_mode="none"))
    assert r.ok, r.reason
    assert cap.rects[0] == note.rect  # grounded inside the layer, not the active window
    act = eng.actuator
    # the layer moved between observe and click: refused
    with pytest.raises(GuardFailed, match="layer moved"):
        act.click(Click(GPoint(4900, 700), eng.epoch.current, target_client="0xnote",
                        target_rect=GRect(4700, 700, 400, 120)))
    # a point outside the layer: refused
    with pytest.raises(GuardFailed, match="outside target layer"):
        act.click(Click(GPoint(4600, 700), eng.epoch.current, target_client="0xnote", target_rect=note.rect))
    # the layer unmapped: refused
    h._layers = []
    with pytest.raises(GuardFailed, match="gone"):
        act.click(Click(GPoint(4900, 700), eng.epoch.current, target_client="0xnote", target_rect=note.rect))
    # a window target is still guarded against its window, never a layer that happens to overlap it
    h._layers = [Layer("0xbig", "omarchy-bar", GRect(0, 600, 5120, 1440), 2, "DP-3")]
    with pytest.raises(GuardFailed, match="outside target window"):
        act.click(Click(GPoint(2000, 900), eng.epoch.current, target_client="0xa", target_rect=WIN_A.rect))


# ── P2.5: low-confidence grounding is refused ──

def test_grounder_refuses_a_low_confidence_box_and_the_engine_says_so(layout: Any) -> None:
    class T:
        def post_json(self, *_a: Any) -> tuple[dict[str, Any], float, float]:
            body = {"found": True, "box": [10, 10, 30, 30], "label": "maybe", "confidence": 0.31}
            return ({"content": [{"type": "text", "text": json.dumps(body)}],
                     "usage": {"input_tokens": 100, "output_tokens": 9}}, 1.0, 2.0)

    g = Grounder(registry.get("claude-haiku-5-5"), _Keys(), T())  # type: ignore[arg-type]
    frame = Frame(_jpeg(), GRect(0, 600, 640, 480), 640, 480)
    low = g.locate("the Save button", frame)
    assert not low.found and low.point is None and low.refused.startswith("low_confidence")
    assert Grounder(registry.get("claude-haiku-5-5"), _Keys(), T(), min_confidence=0.2).locate("x", frame).found

    h = FakeHypr(layout, [WIN_A])

    class Cap:
        overlay = None

        async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
            return Frame(_jpeg(), rect, 64, 48)

        def capture_sync(self, rect: GRect, max_side: int = 96) -> Frame:
            return Frame(_jpeg(), rect, 64, 48)

    eng = _fake_engine(h, Cap(), _FixedGrounder(low))
    r = asyncio.run(eng.step(Intent("the Save button", eng.epoch.current), tier0=False, settle_mode="none"))
    assert not r.ok and "low confidence" in r.reason
    assert not [e for e in eng.actuator.backend.log if e[0] == "button"]  # nothing was clicked


# ── P2.1 / P2.2 / P2.3: perception policy, prompt context, screenshots only when needed ──

def test_screen_need_keeps_plain_commands_light_and_questions_visual() -> None:
    for cmd in ("click Save", "go to workspace 2", "open calculator on the ultrawide", "scroll down",
                "move this window to the left monitor", "close this tab"):
        n = screen_need(cmd)
        assert not n.image and not n.text, cmd
    q = screen_need("what does this error say?")
    assert q.image and q.text
    assert screen_need("what's on my left monitor?").scope == "monitor"
    assert screen_need("summarize everything on all my screens").scope == "desktop"
    clip = screen_need("summarize what I copied to the clipboard")
    assert clip.clipboard and not clip.image
    assert not screen_need("what time is it?").image
    assert screen_need("click OK", 2, ["click 'OK': ok (settle=no_change: screen unchanged)"]).image  # recovery


def test_question_round_gets_clock_ui_screen_text_and_a_screenshot_and_a_full_answer() -> None:
    shot = Frame(_jpeg(), GRect(0, 600, 960, 1080), 64, 48)
    desk = _Desk(Perception(ui=["button 'Save'", "entry 'Search'"], ui_count=2,
                            text="[heading] Build failed\nerror: missing '}' at line 12",
                            images=[("active window google-chrome 'Docs'", shot)]))
    answer = ("The build failed because the config is missing a closing brace on line 12. Add the '}' after the "
              "last block and rebuild; nothing else on screen points to another error.")
    b, tr, _bus = _brain(desk, [{"done": True, "steps": [], "say": answer}])
    _hear(b, "what does this error mean?")
    prompt = tr.text(0)
    assert "Now: Tuesday 2026-12-15 14:03" in prompt
    assert "button 'Save'" in prompt and "missing '}' at line 12" in prompt
    assert "Attached screenshots: 1) active window google-chrome 'Docs'" in prompt
    imgs = tr.images(0)
    assert len(imgs) == 1 and imgs[0]["source"]["media_type"] == "image/jpeg"
    assert b.metrics[-1].outcome == "answered"
    assert b.history[-1].note == answer  # the whole answer, not cut at 8 words


def test_plain_command_round_sends_no_screenshot_and_a_plain_string_prompt() -> None:
    desk = _Desk(Perception(ui=["button 'Save'"], ui_count=1, images=[("x", Frame(_jpeg(), GRect(0, 0, 9, 9), 9, 9))]))
    b, tr, _bus = _brain(desk, [{"done": True, "steps": [{"op": "click", "target": "Save"}]}])
    _hear(b, "click save")
    assert isinstance(tr.payloads[0]["messages"][0]["content"], str)
    assert desk.needs[0].image is False and not desk.needs[0].heavy
    assert "button 'Save'" in tr.text(0)  # the warm UI summary still rides along (no capture, no fresh read)


def test_look_op_attaches_the_screenshot_to_the_next_round() -> None:
    shot = Frame(_jpeg(), GRect(5120, 0, 1440, 2560), 64, 48)
    desk = _Desk(Perception(ui_count=None, images=[("monitor DP-2 (whole screen)", shot)]))
    b, tr, _bus = _brain(desk, [
        {"done": True, "steps": [{"op": "look", "target": "monitor right"}, {"op": "click", "target": "guess"}]},
        {"done": True, "steps": [{"op": "click", "target": "the Play button"}]},
    ])
    _hear(b, "click play on the right screen")
    assert [c[1] for c in desk.calls if c[0] == "click"] == ["the Play button"]  # the pre-look guess never ran
    assert desk.needs[1].image and desk.needs[1].scope == "monitor" and desk.needs[1].monitor == "right"
    assert tr.images(1) and not tr.images(0)
    assert b.metrics[-1].outcome == "done"


def test_zero_atspi_window_gets_a_screenshot_even_for_a_plain_command() -> None:
    shot = Frame(_jpeg(), GRect(0, 600, 960, 1080), 64, 48)
    desk = _Desk(Perception(ui=[], ui_count=0, images=[("active window steam_app_1 'Game'", shot)]))
    b, tr, _bus = _brain(desk, [{"done": True, "steps": [{"op": "click", "target": "Start"}]}])
    _hear(b, "click start")
    assert len(tr.images(0)) == 1
    assert "no accessibility tree" in tr.text(0)


def test_read_tools_keep_their_output_for_the_next_round() -> None:
    st = Step("fast", fast="list_tabs")
    assert summary(st, Outcome(True, "3 tabs: 1. Inbox; 2. Docs; 3. Twitch")).endswith("Inbox; 2. Docs; 3. Twitch")
    clip = Step("fast", fast="read_clipboard")
    assert 'clipboard (11 chars): "hello world"' in summary(clip, Outcome(True, 'clipboard (11 chars): "hello world"'))
    desk = _Desk()
    b, tr, _bus = _brain(desk, [
        {"done": False, "steps": [{"op": "fast", "fast": "list_tabs", "args": "{}"}]},
        {"done": True, "steps": [], "say": "You have 3 tabs: Inbox, Docs and Twitch."},
    ])
    _hear(b, "which tabs do I have open?")
    assert "1. Inbox; 2. Docs; 3. Twitch" in tr.text(1)


def test_clock_line_and_image_cost_reservation() -> None:
    assert clock_line(datetime(2026, 12, 15, 9, 5, tzinfo=timezone(timedelta(hours=1), "CET"))) == \
        "Now: Tuesday 2026-12-15 09:05 CET (UTC+01:00)"
    big = Frame(b"", GRect(0, 0, 10, 10), 1568, 1568)
    assert image_tokens([big]) == 1650 and image_tokens(None) == 0


# ── P2.2: screen text reading (A11yReader, fake AT-SPI tree) ──

class _St:
    def __init__(self, *states: str) -> None:
        self.s = set(states)

    def contains(self, s: str) -> bool:
        return s in self.s


class _Node:
    def __init__(self, role: str, name: str = "", text: str | None = None, kids: list[_Node] | None = None,
                 states: tuple[str, ...] = ("SHOW", "VIS")) -> None:
        self.role, self.name, self.text, self.kids, self.st = role, name, text, kids or [], _St(*states)

    def get_role_name(self) -> str:
        return self.role

    def get_name(self) -> str:
        return self.name

    def get_state_set(self) -> _St:
        return self.st

    def get_child_count(self) -> int:
        return len(self.kids)

    def get_child_at_index(self, i: int) -> _Node:
        return self.kids[i]

    def get_text_iface(self) -> Any:
        return self if self.text is not None else None

    def get_attributes(self) -> dict[str, str]:
        return {}

    def get_process_id(self) -> int:
        return 10


def test_read_text_collects_visible_prose_terminal_and_dialogs_but_not_secrets() -> None:
    O = "￼"
    page = _Node("frame", "Window A", kids=[
        _Node("heading", "Build failed"),
        _Node("paragraph", text=f"See {O} for details.", kids=[_Node("link", "the log")]),
        _Node("push button", "Retry"),
        _Node("password text", text="hunter2"),
        _Node("label", "hidden note", states=()),
        _Node("terminal", text="$ make\n" + "x" * 10 + "\nerror: missing '}'\n\n"),
        # Chromium: each inline run is also a text-leaf child; only the link and the list get an object char
        _Node("section", text=f"Revenue grew 12 percent; see {O} for details.{O}", kids=[
            _Node("static", "Revenue grew", text="Revenue grew"), _Node("static", "12 percent", text="12 percent"),
            _Node("static", "; see", text="; see"),
            _Node("link", "the appendix", kids=[_Node("static", "the appendix", text="the appendix")]),
            _Node("static", " for details.", text=" for details."),
            _Node("list", kids=[_Node("list item", text="Q4 forecast"), _Node("list item", text="Hiring plan")]),
        ]),
    ])
    dialog = _Node("dialog", "Unsaved changes", kids=[_Node("label", "Save before closing?")],
                   states=("SHOW", "VIS", "ACT"))
    app = _Node("application", kids=[page, dialog])
    desktop = _Node("desktop", kids=[app])

    class Text:
        @staticmethod
        def get_character_count(n: _Node) -> int:
            return len(n.text or "")

        @staticmethod
        def get_text(n: _Node, a: int, b: int) -> str:
            return (n.text or "")[a:b]

    r = A11yReader.__new__(A11yReader)
    r.Atspi = SimpleNamespace(StateType=SimpleNamespace(SHOWING="SHOW", VISIBLE="VIS", ACTIVE="ACT"),
                              CoordType=SimpleNamespace(WINDOW="W", SCREEN="S"), Text=Text,
                              get_desktop=lambda _i: desktop)
    r.max_nodes = 5000
    st = r._read_text(WIN_A, 6000)
    out = st.render(6000)
    assert out.index("Unsaved changes") < out.index("Build failed")  # the dialog is read first
    assert "Save before closing?" in out
    assert "See the log for details." in out  # inline link spelled into its paragraph
    assert "error: missing '}'" in out
    lines = out.splitlines()
    assert "Revenue grew 12 percent; see the appendix for details." in lines
    assert "Revenue grew" not in lines and "the appendix" not in lines  # inline runs are not read twice
    assert "Q4 forecast" in lines and "Hiring plan" in lines  # an unnamed embedded list is still walked
    assert "hunter2" not in out and "hidden note" not in out and "Retry" not in out
    capped = r._read_text(WIN_A, 20)
    assert capped.truncated and capped.chars <= 20


# ── P2.4: read-only clipboard ──

def test_read_capped_cuts_a_huge_or_stuck_source() -> None:
    env = dict(os.environ)
    code, data, trunc = read_capped([sys.executable, "-c", "import sys; sys.stdout.write('a' * 100000)"], env, 1000, 5)
    assert len(data) == 1000 and trunc
    t0 = time.monotonic()
    code, data, trunc = read_capped([sys.executable, "-c", "import time; print('x', flush=True); time.sleep(30)"],
                                    env, 1000, 0.5)
    assert code is None and time.monotonic() - t0 < 3


# ── P2.5: native capture falls back to grim ──

def test_auto_source_falls_back_to_grim_and_rests_native_after_repeated_failures() -> None:
    src = AutoSource(NESTED, lambda: None, native=False, max_failures=2, retry_after_s=60)
    calls: list[str] = []

    class Native:
        def capture_sync(self, rect: GRect, max_side: int = 1280) -> Frame:
            calls.append("native")
            raise CaptureError("screencopy failed")

        def close(self) -> None:
            pass

    class Grim:
        def capture_sync(self, rect: GRect, max_side: int = 1280) -> Frame:
            calls.append("grim")
            return Frame(b"j", rect, 1, 1)

    src.native, src.grim = Native(), Grim()  # type: ignore[assignment]
    for _ in range(3):
        assert src.capture_sync(GRect(0, 0, 10, 10)).jpeg == b"j"
    assert calls == ["native", "grim", "native", "grim", "grim"]  # rested after two failures
    assert src.last_backend == "grim" and "screencopy failed" in src.last_error


# ── EngineDesk.perceive: read-only screen context (fake engine) ──

class _ClipTier0:
    """Tier 0 as the desk sees it (the router's ``run`` contract): records what it was asked to run."""

    allow_external = True

    def __init__(self) -> None:
        self.ran: list[Any] = []

    def run(self, fp: Any) -> Any:
        from popoff.actuate.clipboard import ClipText
        from popoff.tier0.router import FastPathResult
        self.ran.append(fp)
        return FastPathResult(True, ClipText("copied words", bool(fp.args.get("primary")), "text/plain").describe(),
                              0.1)


def test_engine_desk_perceive_scopes_captures_and_reads_clipboard(layout: Any) -> None:
    from popoff.a11y.reader import ScreenText
    from popoff.core.types import Candidate
    h = _LayerHypr(layout, [WIN_A], parse_layers(LAYERS_JSON))
    rects: list[tuple[GRect, int]] = []

    class Cap:
        async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
            rects.append((rect, max_side))
            return Frame(_jpeg(), rect, 64, 48)

    reads: list[Any] = []

    class Reader:
        def read(self, c: Client, wake: bool = True, *, commit_if: Any = None) -> ReadResult:
            reads.append(commit_if() if commit_if else None)
            return ReadResult([Candidate(0, "push button", "Save", GRect(10, 610, 50, 20))], 1, "h", 1.0, 1, "app",
                              "unknown", "", read_gen=-1)

        def read_text(self, c: Client, max_chars: int = 6000) -> ScreenText:
            return ScreenText([("paragraph", f"text of {c.cls}")], 10, False, 1.0, 3)

    eng = SimpleNamespace(ipc=h, warm=None, reader=Reader(), capture=Cap(), layout=lambda: h.layout,
                          actuator=SimpleNamespace(paused=False), epoch=EpochClock(), tier0=_ClipTier0())
    desk = EngineDesk(eng)
    p = asyncio.run(desk.perceive(ScreenNeed(text=True, image=True, clipboard=True, layers=True)))
    assert p.ui == ["#0 push button 'Save'"] and p.ui_source == "fresh" and reads == [False]  # read-only walk
    assert rects == [(WIN_A.rect, 1280)] and p.text == "text of google-chrome"
    assert p.clipboard == 'clipboard (12 chars): "copied words"'
    assert any("omarchy-notifications" in ly for ly in p.layers)

    rects.clear()
    p = asyncio.run(desk.perceive(ScreenNeed(ui=False, image=True, scope="desktop")))
    assert [r for r, _s in rects] == [m.rect for m in layout.monitors]
    rects.clear()
    p = asyncio.run(desk.perceive(ScreenNeed(ui=False, image=True, scope="monitor", monitor="ultrawide")))
    assert rects == [(next(m.rect for m in layout.monitors if m.name == "DP-3"), 1568)]
    rects.clear()
    p = asyncio.run(desk.perceive(ScreenNeed(ui=False, image=True, scope="layer", layer="notification")))
    assert [r for r, _s in rects] == [GRect(4700, 640, 400, 120)]
    out = asyncio.run(desk.fast("read_clipboard", {}, eng.epoch.current))
    assert out.ok and "copied words" in out.detail
    assert [fp.name for fp in eng.tier0.ran] == ["read_clipboard", "read_clipboard"]  # perceive + fast, both via Tier 0


# ── review fixes (Gemini review of 0945188) ──

def test_review1_read_clipboard_is_external_and_gated_on_epoch_and_pause(layout: Any) -> None:
    from popoff.actuate.actuator import Paused
    from popoff.core.types import FastPath
    from popoff.tier0.router import EXTERNAL, Tier0Router
    assert "read_clipboard" in EXTERNAL
    refused_router = Tier0Router(NESTED, None, allow_external=False)  # type: ignore[arg-type]
    r = refused_router.run(FastPath("read_clipboard", {}, 0))
    assert not r.ok and "ExternalRefused" in r.detail  # refused, never a KeyError, never wl-paste

    h = _LayerHypr(layout, [WIN_A], [])
    act = SimpleNamespace(paused=False)
    eng = SimpleNamespace(ipc=h, warm=None, reader=None, capture=None, layout=lambda: h.layout, actuator=act,
                          epoch=EpochClock(), tier0=refused_router)
    desk = EngineDesk(eng, dry=True)
    out = asyncio.run(desk.fast("read_clipboard", {}, eng.epoch.current))
    assert not out.ok and "ExternalRefused" in out.detail
    p = asyncio.run(desk.perceive(ScreenNeed(ui=False, clipboard=True, selection=True)))
    assert p.clipboard == "" and p.selection == "" and any("clipboard unavailable" in n for n in p.notes)

    eng.tier0 = _ClipTier0()
    stale = eng.epoch.current
    eng.epoch.bump("barge-in")
    with pytest.raises(StaleEpoch):
        asyncio.run(desk.fast("read_clipboard", {}, stale))
    act.paused = True
    with pytest.raises(Paused):
        asyncio.run(desk.fast("read_clipboard", {}, eng.epoch.current))
    assert eng.tier0.ran == []  # neither a stale nor a paused turn reached the clipboard


def _fake_reader(desktop: _Node) -> A11yReader:
    class Text:
        @staticmethod
        def get_character_count(n: _Node) -> int:
            return len(n.text or "")

        @staticmethod
        def get_text(n: _Node, a: int, b: int) -> str:
            return (n.text or "")[a:b]

    r = A11yReader.__new__(A11yReader)
    r.Atspi = SimpleNamespace(StateType=SimpleNamespace(SHOWING="SHOW", VISIBLE="VIS", ACTIVE="ACT"),
                              CoordType=SimpleNamespace(WINDOW="W", SCREEN="S"), Text=Text,
                              get_desktop=lambda _i: desktop)
    r.max_nodes = 5000
    return r


def test_review2_password_subtrees_are_never_read() -> None:
    O = "￼"
    pw_shadow = _Node("password text", "Password", text="", kids=[
        _Node("section", text="hunter2", kids=[_Node("static", "hunter2", text="hunter2")])])
    pw_inline = _Node("password text", "PIN", kids=[_Node("static", "4321", text="4321")])
    page = _Node("frame", "Window A", kids=[
        _Node("label", "Password"), pw_shadow,
        _Node("paragraph", text=f"Enter PIN {O} then continue.", kids=[pw_inline]),
    ])
    r = _fake_reader(_Node("desktop", kids=[_Node("application", kids=[page])]))
    out = r._read_text(WIN_A, 6000).render(6000)
    assert "hunter2" not in out and "4321" not in out and "PIN" not in out.replace("Enter PIN", "")
    assert "Enter PIN then continue." in out


def test_review7_render_cuts_instead_of_dropping_and_terminals_keep_their_tail() -> None:
    from popoff.a11y.reader import ScreenText
    st = ScreenText([("heading", "Quarterly results for the whole company")], 0, False, 0.0)
    out = st.render(25)
    assert out.startswith("[heading] Quarterly") and out.endswith("…") and len(out) <= 25
    term = "\n".join(f"line {i}" for i in range(200)) + "\nerror: build failed"
    out = ScreenText([("terminal", term)], 0, False, 0.0).render(60)
    assert out.startswith("[terminal] …") and out.endswith("error: build failed") and len(out) <= 60
    r = _fake_reader(_Node("desktop", kids=[_Node("application", kids=[
        _Node("frame", "Window A", kids=[_Node("terminal", text=term)])])]))
    read = r._read_text(WIN_A, 80)
    assert read.truncated and read.items[0][1].endswith("error: build failed")
    assert read.render(80).endswith("error: build failed") and len(read.render(80)) <= 80


def test_review3_screencopy_failures_are_capture_errors_and_never_leak_fds(tmp_path: Path) -> None:
    from popoff.capture.screencopy import NativeSource, Output, WlrScreencopy, _ShmBuffer
    with pytest.raises(CaptureError):
        WlrScreencopy({"XDG_RUNTIME_DIR": str(tmp_path), "WAYLAND_DISPLAY": "no-such-display"})
    with pytest.raises(CaptureError):
        WlrScreencopy({})  # no XDG_RUNTIME_DIR

    class DeadConn:
        def __init__(self) -> None:
            self.handlers: dict[int, Any] = {}
            self._n = 10

        def new_id(self) -> int:
            self._n += 1
            return self._n

        def send(self, *_a: Any) -> None:
            raise BrokenPipeError("compositor went away")

        def send_fds(self, *_a: Any) -> None:
            raise BrokenPipeError("compositor went away")

    fds_before = len(os.listdir("/proc/self/fd"))
    for _ in range(5):
        with pytest.raises(BrokenPipeError):
            _ShmBuffer(DeadConn(), 2, 1, 64, 64, 256)  # type: ignore[arg-type]
    assert len(os.listdir("/proc/self/fd")) == fds_before  # memfd + mapping released on a failed setup

    sc = WlrScreencopy.__new__(WlrScreencopy)
    sc.c, sc.outputs, sc.mgr, sc.mgr_ver, sc.shm, sc._buf = DeadConn(), [Output(5, "DP-1")], 1, 3, 2, None
    with pytest.raises(CaptureError, match="BrokenPipeError"):
        sc.grab_view("DP-1", 0, 0, 10, 10)

    class OkConn(DeadConn):
        def send(self, *_a: Any) -> None:
            pass

        def send_fds(self, *_a: Any) -> None:
            pass

    buf = _ShmBuffer(OkConn(), 2, 1, 64, 64, 256)  # type: ignore[arg-type]
    buf.destroy()
    buf.destroy()  # idempotent: a second teardown never closes a (possibly reused) fd number again
    assert len(os.listdir("/proc/self/fd")) == fds_before

    # close() waits for an in-flight capture instead of unmapping the buffer under it
    nat = NativeSource(NESTED, lambda: None)
    closed = threading.Event()
    nat._lock.acquire()
    th = threading.Thread(target=lambda: (nat.close(), closed.set()))
    th.start()
    assert not closed.wait(0.1)
    nat._lock.release()
    assert closed.wait(1.0)
    th.join()


def test_review3_auto_source_falls_back_on_any_native_error() -> None:
    src = AutoSource(NESTED, lambda: None, native=False)

    class Native:
        def capture_sync(self, rect: GRect, max_side: int = 1280) -> Frame:
            raise OSError("EPIPE")

    class Grim:
        def capture_sync(self, rect: GRect, max_side: int = 1280) -> Frame:
            return Frame(b"g", rect, 1, 1)

    src.native, src.grim = Native(), Grim()  # type: ignore[assignment]
    assert src.capture_sync(GRect(0, 0, 9, 9)).jpeg == b"g" and "OSError" in src.last_error


# live `hyprctl layers -j` shape: dock + notifications stay mapped on every monitor
LIVE_LAYERS = parse_layers({
    "DP-3": {"levels": {
        "0": [{"address": "0xbg", "x": 0, "y": 600, "w": 5120, "h": 1440, "namespace": "omarchy-background"}],
        "2": [{"address": "0xdock3", "x": 0, "y": 1795, "w": 5120, "h": 245, "namespace": "omarchy-dock"}],
        "3": [{"address": "0xnote3", "x": 4660, "y": 600, "w": 460, "h": 1440, "namespace": "omarchy-notifications"},
              {"address": "0xcur", "x": 0, "y": 600, "w": 5120, "h": 1440, "namespace": "cua-agent-cursor"}],
    }},
    "DP-2": {"levels": {
        "2": [{"address": "0xbar2", "x": 5120, "y": 0, "w": 1440, "h": 2560, "namespace": "omarchy-bar"}],
    }},
})


def test_review4_always_mapped_layers_never_hijack_in_app_words(layout: Any) -> None:
    mons, cur = layout.monitors, GPoint(100, 700)
    for in_app in ("click Notifications", "open the notifications settings", "click Dock to bottom",
                   "click the app menu", "click the search bar", "open the tab bar menu", "click the progress bar"):
        assert match_layer(in_app, LIVE_LAYERS, mons, cur) is None, in_app
    assert match_layer("dismiss the notification", LIVE_LAYERS, mons, cur).address == "0xnote3"
    assert match_layer("click firefox in the dock", LIVE_LAYERS, mons, cur).address == "0xdock3"
    assert match_layer("the wifi icon in the top bar", LIVE_LAYERS, mons, cur).address == "0xbar2"
    assert match_layer("layer omarchy-bar", LIVE_LAYERS, mons, cur).address == "0xbar2"
    n = screen_need("what's there?", 2, look="layer omarchy-bar")
    assert n.scope == "layer" and n.layer == "omarchy-bar"


def test_review4_a_layer_miss_falls_back_to_the_active_window(layout: Any) -> None:
    note = next(ly for ly in LIVE_LAYERS if ly.namespace == "omarchy-notifications")
    win = Client("0xa", 10, "google-chrome", "Settings", GRect(0, 600, 4000, 1440), "1", 0, False, 0)
    h = _LayerHypr(layout, [win], [note])

    class Cap:
        overlay = None

        async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
            return Frame(_jpeg(), rect, 64, 48)

        def capture_sync(self, rect: GRect, max_side: int = 96) -> Frame:
            return Frame(_jpeg(), rect, 64, 48)

    class G:
        class spec:
            id = "g"
            max_side = 1280

        def locate(self, text: str, frame: Frame) -> Grounding:
            if frame.crop == note.rect:  # the (empty) notification surface has no such thing
                return Grounding(False, usage=Usage("g"))
            return Grounding(True, GPoint(300, 900), GRect(280, 880, 40, 40), text, 0.9, Usage("g"))

    bus = EventBus()
    eng = _fake_engine(h, Cap(), G(), bus)
    r = asyncio.run(eng.step(Intent("clear the notification badge", eng.epoch.current), tier0=False,
                             settle_mode="none"))
    assert r.ok, r.reason
    assert ("button", K.BUTTONS["left"], True) in eng.actuator.backend.log
    assert len(r.usage) == 2  # both groundings reported
    assert sum(1 for e in bus.history if e.kind == "step_done") == 1


def test_review5_pause_interrupts_a_key_hold_and_total_hold_is_capped(layout: Any) -> None:
    from popoff.actuate.actuator import Paused
    h = FakeHypr(layout, [WIN_A])
    a, b, ep = _act(h, hold_slice_s=0.01)
    errs: list[BaseException] = []

    def hold() -> None:
        try:
            a.key(Key(("space",), ep.current, hold_ms=3000))
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    th = threading.Thread(target=hold)
    th.start()
    time.sleep(0.05)
    t0 = time.monotonic()
    a.pause()
    assert time.monotonic() - t0 < 0.3  # not the rest of the 3 s hold
    th.join(1.0)
    assert errs and isinstance(errs[0], Paused) and not a.pressed
    assert K.key_hold_ms(50, 5000) == K.MAX_KEY_TOTAL_HOLD_MS // 50
    assert parse_plan({"done": True, "steps": [{"op": "key", "keys": ["x"], "amount": 50, "hold_ms": 5000}]}
                      ).steps[0].hold_ms == K.MAX_KEY_TOTAL_HOLD_MS // 50


def test_review6_look_on_the_last_round_is_incomplete_and_never_leaks() -> None:
    desk = _Desk(Perception(ui_count=None))
    b, tr, _bus = _brain(desk, [
        {"done": True, "steps": [{"op": "look", "target": "desktop"}]},
        {"done": True, "steps": [{"op": "click", "target": "Save"}]},
    ])
    b.max_rounds = 1
    _hear(b, "what's on all my screens")
    assert b.metrics[-1].outcome == "incomplete" and b._look is None
    _hear(b, "click save")
    assert "look" not in desk.needs[-1].reasons and desk.needs[-1].scope == "window"


def test_review8_monitor_screen_text_reads_only_windows_on_active_workspaces() -> None:
    from popoff.a11y.reader import ScreenText
    from popoff.hypr.geometry import Layout
    from popoff.hypr.ipc import _monitor
    mons = Layout(tuple(_monitor(m) for m in [
        {"name": "DP-3", "x": 0, "y": 600, "width": 5120, "height": 1440, "focused": True,
         "activeWorkspace": {"id": 1, "name": "1"}},
        {"name": "DP-2", "x": 5120, "y": 0, "width": 2560, "height": 1440, "transform": 1,
         "activeWorkspace": {"id": 4, "name": "4"}},
    ]))
    shown = Client("0xs", 11, "foot", "shown", GRect(0, 600, 2560, 1440), "1", 0, False, 1)
    hidden = Client("0xh", 12, "discord", "secret DMs", GRect(0, 600, 2560, 1440), "2", 0, False, 2)
    other = Client("0xo", 13, "chrome", "other monitor", GRect(5120, 0, 1440, 2560), "4", 1, False, 3)
    h = _LayerHypr(mons, [shown, hidden, other], [])
    read: list[str] = []

    class Reader:
        def read_text(self, c: Client, max_chars: int = 6000) -> ScreenText:
            read.append(c.cls)
            return ScreenText([("paragraph", c.title)], 5, False, 1.0)

    class Cap:
        async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
            return Frame(_jpeg(), rect, 64, 48)

    eng = SimpleNamespace(ipc=h, warm=None, reader=Reader(), capture=Cap(), layout=lambda: mons,
                          actuator=SimpleNamespace(paused=False), epoch=EpochClock(), tier0=None)
    desk = EngineDesk(eng)
    p = asyncio.run(desk.perceive(ScreenNeed(ui=False, text=True, image=True, scope="monitor", monitor="DP-3")))
    assert read == ["foot"] and "secret DMs" not in p.text
    read.clear()
    p = asyncio.run(desk.perceive(ScreenNeed(ui=False, text=True, scope="desktop")))
    assert sorted(read) == ["chrome", "foot"]
    read.clear()
    p = asyncio.run(desk.perceive(ScreenNeed(ui=False, text=True, scope="monitor", monitor="no-such-screen")))
    assert read == ["foot"] and any("no monitor matched" in n for n in p.notes)  # just the active window


# ── real NestedDesktop: native screencopy vs grim (pixels + latency), clipboard read, Chromium screen text ──

_NESTED_SCRIPT = r"""
import asyncio, io, json, os, shutil, signal, statistics, subprocess, time
from pathlib import Path
from PIL import Image, ImageChops

signal.signal(signal.SIGTERM, lambda *_a: (_ for _ in ()).throw(SystemExit(143)))

from popoff.actuate.clipboard import Clipboard, wl_copy
from popoff.bench.nested import NestedDesktop
from popoff.capture.auto import AutoSource
from popoff.capture.grim import GrimSource
from popoff.capture.screencopy import NativeSource
from popoff.core.types import GRect
from popoff.hypr.geometry import Layout
from popoff.hypr.ipc import HyprIPC

out = {}
nd = NestedDesktop()
rt_file = os.environ.get("POPOFF_E2E_RT_FILE")
if rt_file:
    Path(rt_file).write_text(str(nd.rt))
with nd as s:
    ipc = HyprIPC(s)
    lay = lambda: Layout(tuple(ipc.monitors()))
    procs = []
    sh = "for i in $(seq 1 60); do printf '\\033[4%dm row %d %s \\033[0m\\n' $((i%8)) $i $(printf '%*s' $i | tr ' ' X); done; sleep 60"
    for m in ipc.monitors():
        ipc.dispatch(f'hl.dsp.focus({{ monitor = "{m.name}" }})') if ipc.lua_mode else ipc.dispatch(f"focusmonitor {m.name}")
        procs.append(subprocess.Popen(["foot", "sh", "-c", sh], env=s.env, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, start_new_session=True))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and len(ipc.clients()) < len(procs):
            time.sleep(0.05)
    time.sleep(1.0)
    nat = NativeSource(s, lay)
    grim = GrimSource(s, lay)
    try:
        diffs = {}
        for m in ipc.monitors():
            im_n, crop, _ms = nat.grab(m.rect)
            g = subprocess.run(["grim", "-t", "ppm", "-g", f"{crop.x},{crop.y} {crop.w}x{crop.h}", "-"],
                               env=s.child_env(), capture_output=True, timeout=10)
            im_g = Image.open(io.BytesIO(g.stdout)).convert("RGB")
            assert im_n.size == im_g.size, (m.name, im_n.size, im_g.size)
            diffs[f"{m.name}/t{m.transform}"] = max(b[1] for b in ImageChops.difference(im_n, im_g).getextrema())
        out["maxdiff"] = diffs
        win = max(ipc.clients(), key=lambda c: c.rect.w * c.rect.h)
        nt, gt, wl = [], [], []
        for _ in range(25):
            t = time.perf_counter(); nat.capture_sync(win.rect); nt.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); grim.capture_sync(win.rect); gt.append((time.perf_counter() - t) * 1000)
            _im, _c, w = nat.grab_view(win.rect) if hasattr(nat, "grab_view") else nat.grab(win.rect)
            wl.append(w)
        out["bench"] = {"window": [win.rect.w, win.rect.h], "native_frame_p50_ms": statistics.median(nt),
                        "grim_frame_p50_ms": statistics.median(gt), "wayland_p50_ms": statistics.median(wl),
                        "wayland_p90_ms": sorted(wl)[int(len(wl) * 0.9)]}
        auto = AutoSource(s, lay)
        auto.capture_sync(win.rect)
        out["auto_backend"] = auto.last_backend
        auto.close()
    finally:
        nat.close()

    clip = Clipboard(s)
    wl_copy(["wl-copy"], s.child_env(), b"hello nested clipboard", 3)
    out["clip"] = clip.read_selection().describe()
    wl_copy(["wl-copy"], s.child_env(), b"z" * 50000, 3)
    big = clip.read_selection(max_bytes=4096)
    out["clip_big"] = [len(big.text), big.truncated]
    buf = io.BytesIO(); Image.new("RGB", (4, 4)).save(buf, "PNG")
    wl_copy(["wl-copy", "--type", "image/png"], s.child_env(), buf.getvalue(), 3)
    out["clip_png"] = clip.read_selection().describe()

    if shutil.which("google-chrome-stable") and os.environ.get("POPOFF_E2E_CHROME") != "0":
        from popoff.a11y.reader import A11yReader
        from popoff.bench.scenes import enter
        enter(s)
        page = s.env["XDG_RUNTIME_DIR"] + "/page.html"
        Path(page).write_text("<!doctype html><title>ReadTextTest</title><h1>Quarterly report</h1>"
                              "<p>Revenue grew <b>12 percent</b>; see <a href='#'>the appendix</a> for details.</p>"
                              "<button>Download</button><input type=password value=hunter2>")
        chrome = subprocess.Popen(["google-chrome-stable", "--ozone-platform=wayland",
                                   f"--user-data-dir={s.env['XDG_RUNTIME_DIR']}/chrome", "--no-first-run",
                                   "--no-default-browser-check", "--password-store=basic", "--disable-sync",
                                   "--disable-background-networking", "--force-renderer-accessibility",
                                   "--new-window", f"file://{page}"],
                                  env=s.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True)
        try:
            deadline = time.monotonic() + 20
            c = None
            while time.monotonic() < deadline and c is None:
                c = next((x for x in ipc.clients() if "ReadTextTest" in x.title), None)
                time.sleep(0.1)
            assert c is not None, "Chrome did not map"
            r = A11yReader()
            text = ""
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and "appendix" not in text:
                r.read(c)  # wakes Chromium's bridge
                text = r.read_text(c).render(6000)
                time.sleep(0.3)
            out["chrome_text"] = text
            r.close()
        finally:
            os.killpg(chrome.pid, signal.SIGTERM)
    for p in procs:
        with __import__("contextlib").suppress(OSError):
            os.killpg(p.pid, signal.SIGTERM)
print(json.dumps(out))
"""


def _sweep_nested_strays(rt_path: Path) -> None:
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


def test_nested_native_screencopy_matches_grim_and_is_faster_plus_clipboard_and_screen_text() -> None:
    missing = [t for t in ("Hyprland", "sway", "hyprctl", "grim", "foot", "wl-copy", "wl-paste", "dbus-daemon")
               if shutil.which(t) is None]
    if missing:
        pytest.skip(f"NestedDesktop capture check unavailable (missing: {', '.join(missing)})")
    with tempfile.NamedTemporaryFile(prefix="pp-cap-rt-", delete=False) as tf:
        rt_file = Path(tf.name)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
           "POPOFF_E2E_RT_FILE": str(rt_file)}
    proc = subprocess.Popen([sys.executable, "-c", _NESTED_SCRIPT], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        try:
            stdout, stderr = proc.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
            pytest.fail(f"nested capture check timed out:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr[-3000:]}")
        assert proc.returncode == 0, f"nested capture check failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr[-3000:]}"
        res = json.loads(stdout.strip().splitlines()[-1])
        print("nested capture:", json.dumps(res.get("bench")), json.dumps(res.get("maxdiff")))
        assert len(res["maxdiff"]) >= 3 and all(v <= 2 for v in res["maxdiff"].values()), res["maxdiff"]
        b = res["bench"]
        assert b["native_frame_p50_ms"] < b["grim_frame_p50_ms"], b
        assert res["auto_backend"] == "native"
        assert res["clip"] == 'clipboard (22 chars): "hello nested clipboard"'
        assert res["clip_big"] == [4096, True]
        assert "non-text (image/png)" in res["clip_png"]
        if "chrome_text" in res:
            t = res["chrome_text"]
            assert "Quarterly report" in t and "Revenue grew 12 percent; see the appendix for details." in t, t
            assert "hunter2" not in t
            assert "Revenue grew" not in t.splitlines() and "the appendix" not in t.splitlines()  # read once
    finally:
        try:
            rt_txt = rt_file.read_text().strip()
        except OSError:
            rt_txt = ""
        rt_file.unlink(missing_ok=True)
        if rt_txt:
            _sweep_nested_strays(Path(rt_txt))
