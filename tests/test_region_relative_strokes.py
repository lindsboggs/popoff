"""Behavior-guarding tests for within-region relative targeting, multi-point curved strokes, and region caching.

Covers:
1. Natural-language relative coordinate parsing & zero false positives on ordinary UI controls.
2. Structured ``at`` / ``to_at`` / ``path`` schema & ``parse_plan`` (flat and ``args``-packed, Anthropic schema limit).
3. Structured ``at`` / ``to_at`` on ``click``, ``hover``, and ``drag`` landing at exact proportional pixels (never center collapse).
4. Exact Turn-7 Pinta smiley plan replay through ``VoiceBrain`` -> ``EngineDesk`` -> ``DesktopEngine`` -> ``Actuator``.
5. Multi-point curved ``drag`` ``path`` interpolation with continuous button hold & clean cancel/takeover abort.
6. Same-turn region-box caching (1 grounder call across 8 consecutive strokes), invalidation on window/focus/geometry/turn/scroll/zoom/cancel, and fast inter-stroke settle with end-of-batch verification.
7. Screenshot scale note in ``VoiceBrain.prompt`` so desktop-px ``dx``/``dy`` offsets are unambiguous.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.a11y.reader import ReadResult
from popoff.actuate import keys as K
from popoff.actuate.actuator import Actuator, DragPath, Paused
from popoff.actuate.backends.base import InputBackend
from popoff.brain.brain import DeskContext, EngineDesk, VoiceBrain, Win, _step_sig
from popoff.brain.fastlane import fast_settle_mode
from popoff.brain.llm import HAIKU, SYSTEM, BrainLLM
from popoff.brain.perceive import Perception
from popoff.brain.plan import PLAN_SCHEMA, PlanError, Step, parse_plan
from popoff.brain.region import parse_region_target, project_region_point, region_cache_key
from popoff.brain.spend import SpendMeter
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock, StaleEpoch
from popoff.core.types import Candidate, Client, Click, Drag, Frame, GPoint, GRect, Hover, Intent, Key, Scroll, Usage
from popoff.hypr.geometry import Layout
from popoff.hypr.ipc import _monitor
from popoff.models.deciders import Choice
from popoff.models.grounders import Grounding

from .conftest import SAMPLE_MONITORS, FakeHypr

PINTA_RECT = GRect(2560, 600, 2560, 1440)
CANVAS_BOX = GRect(3344, 1038, 804, 604)  # center = (3746, 1340), exact Turn 7 Pinta geometry on DP-3
PINTA_WIN = Client("0x558dda3a9730", 1234, "com.github.PintaProject.Pinta", "Unsaved Image 1 - Pinta",
                   PINTA_RECT, "21", 0, False, 0)
OTHER_WIN = Client("0x9999", 5678, "google-chrome", "Docs - Google Chrome",
                   GRect(0, 600, 2560, 1440), "21", 0, False, 1)


class _RecordingBackend(InputBackend):
    name = "recording"

    def __init__(self, hypr: FakeHypr, on_move: Any = None) -> None:
        self.hypr = hypr
        self.on_move = on_move
        self.log: list[tuple[Any, ...]] = []

    def move(self, p: GPoint) -> None:
        self.hypr.move_cursor(p)
        self.log.append(("move", p.x, p.y))
        if self.on_move is not None:
            self.on_move(p)

    def button(self, code: int, down: bool) -> None:
        self.log.append(("button", code, down))

    def wheel(self, dy: int, dx: int = 0) -> None:
        self.log.append(("wheel", dy, dx))

    def key(self, code: int, down: bool) -> None:
        self.log.append(("key", code, down))

    def sync(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeEvents:
    connected = True

    def __init__(self) -> None:
        self._cbs: list[Any] = []

    def on_event(self, cb: Any) -> None:
        self._cbs.append(cb)

    def emit(self, name: str, data: str = "") -> None:
        ev = SimpleNamespace(name=name, data=data)
        for cb in list(self._cbs):
            cb(ev)

    def wait_quiet(self, quiet_ms: float, max_ms: float, since: float | None = None, *, target: str | None = None):  # noqa: ANN201
        return 0.0, True

    def since(self, ts: float) -> list[Any]:
        return []

    def stop(self) -> None:
        pass


class _FakeWatch:
    is_active = False

    def arm(self) -> None:
        pass

    def disarm(self, force: bool = False) -> None:
        pass

    def begin_turn(self) -> int:
        return 1

    def end_turn(self, token: int | None = None) -> None:
        pass

    def expect_transition(self) -> None:
        pass

    def mark_synthetic(self) -> None:
        pass

    def suspend(self) -> None:
        pass

    def unsuspend(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeCapture:
    overlay = None

    def __init__(self, *, sig_changes: bool = True) -> None:
        self.sig_changes = sig_changes
        self._sig_seq = 0
        self.capture_calls = 0

    async def capture(self, rect: GRect, max_side: int) -> Frame:
        return self.capture_sync(rect, max_side)

    def capture_sync(self, rect: GRect, max_side: int) -> Frame:
        self.capture_calls += 1
        return Frame(b"jpg", rect, min(rect.w, max_side), min(rect.h, max_side), 1.0, 0.5)

    def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
        if self.sig_changes:
            self._sig_seq += 1
            return f"sig-{self._sig_seq:04d}"
        return "sig-constant"


class _FakeReader:
    def __init__(self, cands: list[Candidate], *, geom_ok: bool = False) -> None:
        self.cands = cands
        self.geom_ok = geom_ok
        self.read_gen = 1
        self.read_calls = 0

    def read(self, client: Client, wake: bool = True, commit_if: Any = None) -> ReadResult:
        self.read_calls += 1
        tk, tkv = ("", "") if self.geom_ok else ("gtk", "4.24.1")
        return ReadResult(list(self.cands), len(self.cands), f"h-{self.read_calls}", 1.0, 0,
                          toolkit=tk, toolkit_version=tkv, read_gen=self.read_gen)

    def node(self, cid: int, expected_gen: int | None = None) -> Any:
        return None

    def close(self) -> None:
        pass


class _FakeDecider:
    spec = SimpleNamespace(id="fake-decider", max_choices=128)

    def __init__(self) -> None:
        self.calls: list[str] = []

    def choose(self, instruction: str, cands: list[Candidate], win_rect: GRect, app: str) -> Choice:
        self.calls.append(instruction)
        return Choice(None, 0.0, usage=Usage("fake-decider"))


class _FakeGrounder:
    spec = SimpleNamespace(id="fake-grounder", max_side=1280)

    def __init__(self, boxes: dict[str, GRect]) -> None:
        self.boxes = boxes
        self.calls: list[str] = []

    def locate(self, instruction: str, frame: Frame) -> Grounding:
        self.calls.append(instruction)
        low = instruction.lower()
        for key, box in self.boxes.items():
            if key.lower() in low:
                return Grounding(True, box.center, box, key, 0.92, Usage("fake-grounder"))
        return Grounding(False, usage=Usage("fake-grounder"))


class _FakeKeys:
    def get(self, provider: str) -> Any:
        return SimpleNamespace(reveal=lambda: "sk-test") if provider == "anthropic" else None


class _QueueTransport:
    def __init__(self, plans: list[dict[str, Any]]) -> None:
        self._plans = list(plans)
        self.prompts: list[str] = []

    def post_json(self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: Any = None):  # noqa: ANN201
        content = body["messages"][0]["content"]
        text = content if isinstance(content, str) else next(b["text"] for b in content if b["type"] == "text")
        self.prompts.append(text)
        plan = self._plans.pop(0) if self._plans else {"done": True, "steps": []}
        return {"content": [{"type": "text", "text": json.dumps(plan)}],
                "usage": {"input_tokens": 100, "output_tokens": 20}}, 1.0, 2.0


def _make_engine(
    *,
    clients: list[Client] | None = None,
    cands: list[Candidate] | None = None,
    geom_ok: bool = False,
    boxes: dict[str, GRect] | None = None,
    on_move: Any = None,
    sig_changes: bool = True,
) -> tuple[DesktopEngine, FakeHypr, _RecordingBackend, _FakeGrounder, _FakeDecider, _FakeReader, _FakeEvents]:
    lay = Layout(tuple(_monitor(m) for m in SAMPLE_MONITORS))
    hypr = FakeHypr(lay, list(clients) if clients is not None else [PINTA_WIN])
    backend = _RecordingBackend(hypr, on_move=on_move)
    events = _FakeEvents()
    reader = _FakeReader(cands or [], geom_ok=geom_ok)
    decider = _FakeDecider()
    grounder = _FakeGrounder(boxes if boxes is not None else {"canvas": CANVAS_BOX})

    eng = DesktopEngine.__new__(DesktopEngine)
    eng.session = SimpleNamespace(env={})  # type: ignore[assignment]
    eng.ipc = hypr  # type: ignore[assignment]
    eng.events = events  # type: ignore[assignment]
    eng.bus = EventBus()
    eng.epoch = EpochClock()
    eng.redactor = None
    eng.reader = reader  # type: ignore[assignment]
    eng.capture = _FakeCapture(sig_changes=sig_changes)  # type: ignore[assignment]
    eng.actuator = Actuator(backend, hypr, lambda: hypr.layout, eng.epoch, drag_step_s=0.0,
                            double_click_gap_s=0.0, key_repeat_gap_s=0.0)  # type: ignore[arg-type]
    eng.watch = _FakeWatch()  # type: ignore[assignment]
    eng.tier0 = SimpleNamespace(match=lambda *_a, **_kw: None)  # type: ignore[assignment]
    eng.decider = decider  # type: ignore[assignment]
    eng.grounder = grounder  # type: ignore[assignment]
    eng.prefer_semantic = True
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
    eng._region_cache = {}
    eng._act_seq = 0
    eng.last_act_at = None
    eng._baseline = None
    eng._last_fast = None
    eng.pause_gen = 0
    eng.pause_listeners = ()
    eng.warm = None
    events.on_event(eng._on_hypr_event_region_cache)
    return eng, hypr, backend, grounder, decider, reader, events


# ── 1. Natural-language relative coordinate parser & false-positive safety ──

@pytest.mark.parametrize("raw,exp_base,exp_xy", [
    ("canvas at 35% across and 15% down", "canvas", (0.35, 0.15)),
    ("canvas at 65% across and 85% down", "canvas", (0.65, 0.85)),
    ("canvas at 44% across and 40% down", "canvas", (0.44, 0.40)),
    ("canvas at 56% across and 40% down", "canvas", (0.56, 0.40)),
    ("canvas at 42% across and 60% down", "canvas", (0.42, 0.60)),
    ("canvas at 50% across and 68% down", "canvas", (0.50, 0.68)),
    ("canvas at 58% across and 60% down", "canvas", (0.58, 0.60)),
    ("drawing area at (0.4, 0.6)", "drawing area", (0.4, 0.6)),
    ("drawing area at (35%, 15%)", "drawing area", (0.35, 0.15)),
    ("color wheel at (0.3, 0.7)", "color wheel", (0.3, 0.7)),
    ("canvas at x=40%, y=70%", "canvas", (0.40, 0.70)),
    ("canvas at x=0.2, y=0.9", "canvas", (0.2, 0.9)),
    ("canvas at 30% down and 60% across", "canvas", (0.60, 0.30)),
    ("canvas at 20% from right and 10% from bottom", "canvas", (0.80, 0.90)),
    ("35% across and 15% down on the canvas", "the canvas", (0.35, 0.15)),
    ("canvas at 1/4 across and 3/4 down", "canvas", (0.25, 0.75)),
    ("top-left quarter of canvas", "canvas", (0.25, 0.25)),
    ("bottom-right quadrant of the drawing area", "the drawing area", (0.75, 0.75)),
    ("left half of the timeline", "the timeline", (0.25, 0.50)),
    ("timeline at 25% across", "timeline", (0.25, 0.50)),
    ("#12 canvas at 35% across and 15% down", "#12 canvas", (0.35, 0.15)),
])
def test_parse_region_target_natural_language(raw: str, exp_base: str, exp_xy: tuple[float, float]) -> None:
    base, rel = parse_region_target(raw)
    assert base == exp_base
    assert rel is not None
    assert rel[0] == pytest.approx(exp_xy[0], abs=1e-6)
    assert rel[1] == pytest.approx(exp_xy[1], abs=1e-6)


@pytest.mark.parametrize("raw", [
    "50% zoom button",
    "100% volume",
    "battery 85%",
    "the Save button at the bottom right",
    "button in the top-left corner of the window",
    "item (1, 2)",
    "#22 Ellipse",
    "Center of Gravity",
    "#14 Middle of the Road",
    "Centre of attention",
    "Margin 10% from top",
    "Indent 10% from left",
    "Volume 30% down",
    "Scale (50%, 50%)",
    "Gamma (0.5, 1)",
    "Left half of screen",
    "Bottom third of the screen",
])
def test_parse_region_target_zero_false_positives_on_normal_ui(raw: str) -> None:
    base, rel = parse_region_target(raw)
    assert base == raw and rel is None


def test_ordinary_ui_labels_route_to_atspi_never_mangled_by_region_parser() -> None:
    cands = [
        Candidate(1, "push button", "Center of Gravity", GRect(2700, 700, 120, 32)),
        Candidate(2, "push button", "Scale (50%, 50%)", GRect(2700, 750, 120, 32)),
        Candidate(14, "menu item", "Middle of the Road", GRect(2700, 800, 140, 32)),
    ]
    eng, _hypr, _backend, grounder, decider, _reader, _events = _make_engine(
        cands=cands, geom_ok=True, boxes={"Gravity": CANVAS_BOX, "Scale": CANVAS_BOX, "Road": CANVAS_BOX},
    )

    async def run() -> None:
        ep = eng.epoch.current
        r1 = await eng.step(Intent("Center of Gravity", ep), tier0=False, settle_mode="none")
        assert r1.ok and r1.tier == "tier1" and isinstance(r1.action, Click)
        assert r1.action.point == cands[0].rect.center

        r2 = await eng.step(Intent("Scale (50%, 50%)", ep), tier0=False, settle_mode="none")
        assert r2.ok and r2.tier == "tier1" and isinstance(r2.action, Click)
        assert r2.action.point == cands[1].rect.center

        r3 = await eng.step(Intent("#14 Middle of the Road", ep, cid=14, cid_read_gen=1,
                                   cid_window=PINTA_WIN.address), tier0=False, settle_mode="none")
        assert r3.ok and r3.tier == "tier1" and isinstance(r3.action, Click)
        assert r3.action.point == cands[2].rect.center
        assert grounder.calls == []
        assert decider.calls == []

    asyncio.run(run())


def test_parse_region_target_explicit_at_overrides_and_strips_nl() -> None:
    base, rel = parse_region_target("the canvas at 35% across and 15% down", (0.8, 0.2))
    assert base == "the canvas" and rel == (0.8, 0.2)
    assert region_cache_key(base) == "canvas"


# ── 2. Schema & parse_plan for at / to_at / path ──

def test_schema_budget_and_parse_plan_structured_region_coords() -> None:
    def _count_opt(schema: Any) -> int:
        total = 0
        if isinstance(schema, dict):
            props = schema.get("properties")
            if isinstance(props, dict):
                req = set(schema.get("required") or ())
                total += sum(1 for k in props if k not in req)
                for v in props.values():
                    total += _count_opt(v)
            if isinstance(schema.get("items"), dict):
                total += _count_opt(schema["items"])
        return total

    assert _count_opt(PLAN_SCHEMA) <= 20
    assert len(SYSTEM) < 11_500

    p = parse_plan({
        "done": True,
        "steps": [
            {"op": "click", "target": "canvas", "at": [0.44, 0.40]},
            {"op": "hover", "target": "timeline", "args": json.dumps({"at": [25, 50]})},
            {"op": "drag", "target": "canvas", "at": [0.35, 0.15], "to_at": [0.65, 0.85]},
            {"op": "drag", "target": "canvas", "path": [[0.40, 0.62], [0.50, 0.70], [0.60, 0.62]]},
            {"op": "drag", "target": "canvas", "path": [[0, 1], [50, 50], [100, 1]]},
        ],
    })
    assert p.steps[0].at == (0.44, 0.40)
    assert p.steps[1].at == (0.25, 0.50)
    assert p.steps[2].at == (0.35, 0.15) and p.steps[2].to_at == (0.65, 0.85)
    assert p.steps[3].path == ((0.40, 0.62), (0.50, 0.70), (0.60, 0.62))
    # Whole-path percentage detection keeps [0, 1] as (0.0, 0.01), NOT (0.0, 1.0)!
    assert p.steps[4].path == ((0.0, 0.01), (0.5, 0.5), (1.0, 0.01))

    # Distinct region points must yield distinct _step_sig values (no false stuck-loop detection)
    s_left = Step("click", target="canvas", at=(0.44, 0.40))
    s_right = Step("click", target="canvas", at=(0.56, 0.40))
    assert _step_sig(s_left) != _step_sig(s_right)

    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "click", "target": "canvas", "at": [-0.1, 0.5]}]})
    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "drag", "target": "canvas", "path": [[0.5, 0.5]]}]})

    # point/annotate accept `at`; stray at/to_at/path on ops that don't use them are ignored instead of dropping the plan
    p_lenient = parse_plan({
        "done": True,
        "steps": [
            {"op": "point", "target": "canvas", "text": "Here", "at": [0.3, 0.4]},
            {"op": "slider", "target": "Volume", "amount": 40, "at": [0.5, 0.5],
             "to_at": [0.8, 0.5], "path": [[0.1, 0.1], [0.9, 0.1]]},
            {"op": "click", "target": "canvas", "at": [0.2, 0.3], "to_at": [0.8, 0.8]},
        ],
    })
    assert p_lenient.steps[0].at == (0.3, 0.4)
    assert p_lenient.steps[1].at is None and p_lenient.steps[1].to_at is None and p_lenient.steps[1].path == ()
    assert p_lenient.steps[2].at == (0.2, 0.3) and p_lenient.steps[2].to_at is None


def test_point_op_with_at_highlights_projected_subregion_not_whole_canvas() -> None:
    eng, _hypr, _backend, grounder, _decider, _reader, _events = _make_engine()
    desk = EngineDesk(eng, dry=False)
    bus = EventBus()
    tr = _QueueTransport([
        {"done": True, "steps": [{"op": "point", "target": "canvas", "text": "Here", "at": [0.3, 0.4]}]},
    ])
    llm = BrainLLM(_FakeKeys(), tr, stream=False)  # type: ignore[arg-type]
    brain = VoiceBrain(desk, llm, bus, SpendMeter(5.0), fast=HAIKU, escalation=HAIKU, fast_lane=False)

    async def run() -> None:
        await brain.hear("point at the spot")  # type: ignore[misc]
        assert brain.metrics[-1].outcome == "done"
        assert grounder.calls == ["canvas"]
        overlays = [ev.data for ev in bus.history if ev.kind == "overlay_add"]
        assert len(overlays) == 1
        rx, ry, rw, rh = overlays[0]["rect"]
        exp_pt = project_region_point(CANVAS_BOX, (0.3, 0.4))
        assert GRect(rx, ry, rw, rh).contains(exp_pt)
        assert rw < 100 and rh < 100  # tight ring around the relative point, not the 804x604 canvas

    asyncio.run(run())


# ── 3. Structured at / to_at on click, hover, and drag + edge clamp + zero-pixel guard ──

def test_structured_at_and_to_at_hit_exact_pixels_not_center() -> None:
    eng, _hypr, backend, grounder, decider, _reader, _events = _make_engine()

    async def run() -> None:
        ep = eng.epoch.current
        # Click at (0.44, 0.40) inside CANVAS_BOX [3344, 1038, 804, 604]
        r_click = await eng.step(Intent("canvas", ep), tier0=False, settle_mode="none", at=(0.44, 0.40))
        assert r_click.ok and isinstance(r_click.action, Click)
        exp_click = project_region_point(CANVAS_BOX, (0.44, 0.40))
        assert r_click.action.point == exp_click == GPoint(3698, 1280)
        assert r_click.action.point != CANVAS_BOX.center

        # Hover at (0.25, 0.75) reuses cached canvas box
        r_hover = await eng.step(Intent("canvas", ep), tier0=False, hover_only=True, settle_mode="none", at=(0.25, 0.75))
        assert r_hover.ok and isinstance(r_hover.action, Hover)
        assert r_hover.action.point == project_region_point(CANVAS_BOX, (0.25, 0.75)) == GPoint(3545, 1491)

        # Drag with structured at -> to_at (omitting `to`)
        r_drag = await eng.drag("canvas", ep, at=(0.35, 0.15), to_at=(0.65, 0.85), settle_mode="none")
        assert r_drag.ok and isinstance(r_drag.action, Drag)
        assert r_drag.action.start == GPoint(3625, 1129)
        assert r_drag.action.end == GPoint(3867, 1551)
        assert r_drag.action.start != r_drag.action.end

        # Edge clamping: 0.0 and 1.0 stay strictly inside CANVAS_BOX (so Actuator._guard_target never fails)
        r_tl = await eng.step(Intent("canvas", ep), tier0=False, settle_mode="none", at=(0.0, 0.0))
        r_br = await eng.step(Intent("canvas", ep), tier0=False, settle_mode="none", at=(1.0, 1.0))
        assert r_tl.ok and isinstance(r_tl.action, Click) and r_tl.action.point == GPoint(3344, 1038)
        assert r_br.ok and isinstance(r_br.action, Click) and r_br.action.point == GPoint(4147, 1641)
        assert CANVAS_BOX.contains(r_tl.action.point) and CANVAS_BOX.contains(r_br.action.point)

        # Only 1 grounder call total and 0 decider calls across all 5 actions!
        assert grounder.calls == ["canvas"]
        assert decider.calls == []

    asyncio.run(run())


def test_zero_pixel_collapse_guard_rejects_degenerate_region_box() -> None:
    eng, _hypr, _backend, _grounder, _decider, _reader, _events = _make_engine(
        boxes={"canvas": GRect(3500, 1200, 1, 1)},
    )

    async def run() -> None:
        r = await eng.drag("canvas", eng.epoch.current, at=(0.2, 0.2), to_at=(0.8, 0.8), settle_mode="none")
        assert not r.ok and "too small" in r.reason

    asyncio.run(run())


# ── 4. Replay exact Turn 7 Pinta smiley plan end-to-end ──

def test_turn7_pinta_smiley_replay_lands_proportional_and_caches_canvas() -> None:
    # 11-step Round-2 drawing plan from a recorded multi-stroke session trace
    turn7_plan = {
        "say": "",
        "done": True,
        "ignore": False,
        "steps": [
            {"op": "click", "target": "#22 Ellipse"},
            {"op": "drag", "target": "canvas at 35% across and 15% down", "to": "canvas at 65% across and 85% down"},
            {"op": "click", "target": "#12 Paintbrush"},
            {"op": "click", "target": "#0 Change brush width"},
            {"op": "key", "keys": ["ctrl", "a"]},
            {"op": "type", "text": "20"},
            {"op": "click", "target": "canvas at 44% across and 40% down"},
            {"op": "click", "target": "canvas at 56% across and 40% down"},
            {"op": "click", "target": "#19 Line/Curve"},
            {"op": "drag", "target": "canvas at 42% across and 60% down", "to": "canvas at 50% across and 68% down"},
            {"op": "drag", "target": "canvas at 50% across and 68% down", "to": "canvas at 58% across and 60% down"},
        ],
    }
    pinta_cands = [
        Candidate(0, "spin button", "Change brush width", GRect(2800, 680, 60, 28)),
        Candidate(12, "toggle button", "Paintbrush", GRect(2574, 1200, 32, 32)),
        Candidate(19, "toggle button", "Line/Curve", GRect(2574, 1500, 32, 32)),
        Candidate(22, "toggle button", "Ellipse", GRect(2574, 1612, 32, 40)),
    ]
    boxes = {
        "Ellipse": GRect(2574, 1612, 32, 40),
        "Paintbrush": GRect(2574, 1200, 32, 32),
        "Change brush width": GRect(2800, 680, 60, 28),
        "Line/Curve": GRect(2574, 1500, 32, 32),
        "canvas": CANVAS_BOX,
    }
    eng, hypr, backend, grounder, decider, _reader, _events = _make_engine(
        cands=pinta_cands, geom_ok=False, boxes=boxes,
    )
    # Record every Click/Drag executed by eng.act, and simulate Pinta adding "*" to its title after stroke 1!
    executed: list[Any] = []
    orig_act = eng.act

    async def spy_act(action: Any) -> str:
        executed.append(action)
        out = await orig_act(action)
        if isinstance(action, Drag) and hypr._clients[0].title == "Unsaved Image 1 - Pinta":
            hypr._clients[0] = dataclasses.replace(hypr._clients[0], title="Unsaved Image 1* - Pinta")
            # Live Hyprland fires BOTH activewindow and activewindowv2 when the focused window's title updates!
            _events.emit("activewindow", "com.github.PintaProject.Pinta,Unsaved Image 1* - Pinta")
            _events.emit("activewindowv2", PINTA_WIN.address.removeprefix("0x"))
        return out

    eng.act = spy_act  # type: ignore[method-assign]
    desk = EngineDesk(eng, dry=False)
    tr = _QueueTransport([turn7_plan])
    llm = BrainLLM(_FakeKeys(), tr, stream=False)  # type: ignore[arg-type]
    brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(5.0), fast=HAIKU, escalation=HAIKU, fast_lane=False)

    async def run() -> None:
        await brain.hear("Draw a smiley face in Pinta.")  # type: ignore[misc]
        assert brain.metrics[-1].outcome == "done"

        # Grounder was called for "canvas" EXACTLY ONCE (not 7+ times!), with clean stripped instruction "canvas"
        canvas_ground_calls = [c for c in grounder.calls if "canvas" in c.lower()]
        assert canvas_ground_calls == ["canvas"]
        assert all("35%" not in c and "44%" not in c and "65%" not in c for c in grounder.calls)
        assert not any("canvas" in c.lower() for c in decider.calls)

        # Verify exact proportional coordinates (NEVER collapsing to center (3746, 1340)!)
        drags = [a for a in executed if isinstance(a, Drag)]
        assert len(drags) == 3
        head, smile_l, smile_r = drags
        assert (head.start, head.end) == (GPoint(3625, 1129), GPoint(3867, 1551))
        assert (smile_l.start, smile_l.end) == (GPoint(3682, 1400), GPoint(3746, 1449))
        assert (smile_r.start, smile_r.end) == (GPoint(3746, 1449), GPoint(3810, 1400))

        # Eyes: clicks inside CANVAS_BOX (exclude toolbar clicks at x < 3000)
        eye_clicks = [a.point for a in executed if isinstance(a, Click) and CANVAS_BOX.contains(a.point)]
        assert eye_clicks == [GPoint(3698, 1280), GPoint(3794, 1280)]
        assert eye_clicks[0].x < CANVAS_BOX.center.x < eye_clicks[1].x
        assert eye_clicks[0].y == eye_clicks[1].y < CANVAS_BOX.center.y

    asyncio.run(run())


# ── 5. Multi-point curved drag path interpolation & cancel/takeover safety ──

def test_multipoint_curved_drag_path_holds_button_and_visits_all_waypoints() -> None:
    eng, _hypr, backend, grounder, _decider, _reader, _events = _make_engine()
    smile_rel = [
        (0.40, 0.62),
        (0.45, 0.68),
        (0.50, 0.70),
        (0.55, 0.68),
        (0.60, 0.62),
    ]
    expected_wps = [project_region_point(CANVAS_BOX, rp) for rp in smile_rel]

    async def run() -> None:
        r = await eng.drag("canvas", eng.epoch.current, path=smile_rel, settle_mode="none")
        assert r.ok and isinstance(r.action, DragPath)
        assert r.action.waypoints == tuple(expected_wps)
        assert grounder.calls == ["canvas"]

        # HUD passthrough rect must cover the entire curved arc (including apex y=1461 > chord y=1412)
        ptr_rect = DesktopEngine._pointer_action_rect(r.action)
        assert ptr_rect is not None
        for wp in expected_wps:
            assert ptr_rect.contains(wp)

        # Button pressed ONCE at first waypoint, released ONCE at last waypoint, every waypoint visited while held
        left_code = K.BUTTONS["left"]
        downs = [i for i, e in enumerate(backend.log) if e == ("button", left_code, True)]
        ups = [i for i, e in enumerate(backend.log) if e == ("button", left_code, False)]
        assert len(downs) == 1 and len(ups) == 1 and downs[0] < ups[0]
        held_moves = [GPoint(e[1], e[2]) for e in backend.log[downs[0] + 1 : ups[0]] if e[0] == "move"]
        assert len(held_moves) >= len(expected_wps) - 1
        # Every interior + end waypoint appears in order while button is held down
        pos = 0
        for wp in expected_wps[1:]:
            idx = held_moves.index(wp, pos)
            pos = idx + 1
        assert eng.actuator.pressed == set()

    asyncio.run(run())


def test_multipoint_drag_path_aborts_cleanly_on_cancel_and_takeover() -> None:
    # Case A: epoch bump (cancel / stop-word) mid-curve
    move_count = 0

    def cancel_midway(_p: GPoint) -> None:
        nonlocal move_count
        move_count += 1
        if move_count == 4:
            eng.epoch.bump("stop")

    eng, _hypr, backend, _grounder, _decider, _reader, _events = _make_engine(on_move=cancel_midway)
    curve = [(0.2, 0.5), (0.4, 0.3), (0.6, 0.7), (0.8, 0.5)]

    async def run_cancel() -> None:
        r = await eng.drag("canvas", eng.epoch.current, path=curve, settle_mode="none")
        assert not r.ok and r.reason.startswith("cancelled")
        assert eng.actuator.pressed == set()
        assert ("key", K.NAMED["esc"], True) in backend.log
        assert ("button", K.BUTTONS["left"], False) in backend.log

    asyncio.run(run_cancel())

    # Case B: human takeover (actuator.pause()) mid-curve
    move_count2 = 0

    def pause_midway(_p: GPoint) -> None:
        nonlocal move_count2
        move_count2 += 1
        if move_count2 == 3:
            eng2.actuator.pause()

    eng2, _hypr2, backend2, _g2, _d2, _r2, _e2 = _make_engine(on_move=pause_midway)

    async def run_pause() -> None:
        r = await eng2.drag("canvas", eng2.epoch.current, path=curve, settle_mode="none")
        assert not r.ok and r.reason.startswith("cancelled")
        assert eng2.actuator.pressed == set()
        assert ("key", K.NAMED["esc"], True) in backend2.log
        assert ("button", K.BUTTONS["left"], False) in backend2.log

    asyncio.run(run_pause())


# ── 6. Same-turn region cache reuse (8 strokes = 1 ground), invalidation & fast consecutive settle ──

def test_region_cache_reuses_one_ground_across_eight_strokes_and_invalidates() -> None:
    eng, hypr, _backend, grounder, decider, reader, events = _make_engine()

    async def run() -> None:
        ep = eng.epoch.current
        # 8 consecutive strokes on "canvas" (mixed click / drag at+to_at / drag NL / drag path)
        assert (await eng.drag("canvas", ep, at=(0.2, 0.2), to_at=(0.8, 0.2), settle_mode="none")).ok
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.3, 0.4), settle_mode="none")).ok
        assert (await eng.step(Intent("the canvas at 70% across and 40% down", ep), tier0=False, settle_mode="none")).ok
        assert (await eng.drag("canvas at 25% across and 60% down", ep, to="canvas at 75% across and 60% down", settle_mode="none")).ok
        assert (await eng.drag("canvas", ep, path=[(0.3, 0.7), (0.5, 0.8), (0.7, 0.7)], settle_mode="none")).ok
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.5, 0.5), settle_mode="none")).ok
        assert (await eng.drag("canvas", ep, at=(0.1, 0.9), to_at=(0.9, 0.9), settle_mode="none")).ok
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.6, 0.3), settle_mode="full")).ok

        # Exactly 1 grounder call, 0 decider calls, and only 1 AT-SPI read across all 8 strokes!
        assert len(grounder.calls) == 1
        assert decider.calls == []
        assert reader.read_calls == 1

        # Same-window title update events (live Hyprland CWindow::onUpdateMeta) MUST NOT wipe region cache!
        events.emit("activewindow", "com.github.PintaProject.Pinta,Unsaved Image 1* - Pinta")
        events.emit("activewindow", "Pinta,Unsaved Image 1* - Pinta")
        events.emit("activewindowv2", PINTA_WIN.address.removeprefix("0x"))
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.45, 0.45), settle_mode="none")).ok
        assert len(grounder.calls) == 1

        # Invalidation 1: window resize -> re-grounds
        hypr._clients[0] = dataclasses.replace(PINTA_WIN, rect=GRect(2560, 600, 2000, 1200))
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.5, 0.5), settle_mode="none")).ok
        assert len(grounder.calls) == 2

        # Invalidation 2a: focus change event to another app (activewindow) -> re-grounds
        events.emit("activewindow", "google-chrome,Docs")
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.5, 0.5), settle_mode="none")).ok
        assert len(grounder.calls) == 3

        # Invalidation 2b: focus change to another window address (activewindowv2, even same app class) -> re-grounds
        events.emit("activewindowv2", "9999deadbeef")
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.5, 0.5), settle_mode="none")).ok
        assert len(grounder.calls) == 4

        # Invalidation 3: scroll inside window -> re-grounds
        await eng.act(Scroll(CANVAS_BOX.center, ep, dy=3))
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.5, 0.5), settle_mode="none")).ok
        assert len(grounder.calls) == 5

        # Invalidation 4: Ctrl++ zoom shortcut -> re-grounds (while plain Ctrl+A does NOT bust cache!)
        await eng.act(Key(("ctrl", "a"), ep))
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.4, 0.5), settle_mode="none")).ok
        assert len(grounder.calls) == 5  # still cached after Ctrl+A!
        await eng.act(Key(("ctrl", "equal"), ep))
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.4, 0.5), settle_mode="none")).ok
        assert len(grounder.calls) == 6  # busted after Ctrl+= zoom!

        # Invalidation 5: different window focused -> re-grounds
        hypr._clients = [OTHER_WIN, PINTA_WIN]
        grounder.boxes["canvas"] = GRect(100, 700, 600, 400)
        assert (await eng.step(Intent("canvas", ep), tier0=False, at=(0.5, 0.5), settle_mode="none")).ok
        assert len(grounder.calls) == 7

        # Invalidation 6: cancel / epoch bump -> clears cache
        new_ep = eng.cancel("stop")
        assert (await eng.step(Intent("canvas", new_ep), tier0=False, at=(0.5, 0.5), settle_mode="none")).ok
        assert len(grounder.calls) == 8

    asyncio.run(run())


def test_new_voicebrain_turn_invalidates_region_cache() -> None:
    eng, _hypr, _backend, grounder, _decider, _reader, _events = _make_engine()
    desk = EngineDesk(eng, dry=False)
    tr = _QueueTransport([
        {"done": True, "steps": [{"op": "click", "target": "canvas", "at": [0.4, 0.4]}]},
        {"done": True, "steps": [{"op": "click", "target": "canvas", "at": [0.6, 0.6]}]},
    ])
    llm = BrainLLM(_FakeKeys(), tr, stream=False)  # type: ignore[arg-type]
    brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(5.0), fast=HAIKU, escalation=HAIKU, fast_lane=False)

    async def run() -> None:
        await brain.hear("dot left")  # type: ignore[misc]
        await brain.hear("dot right")  # type: ignore[misc]
        assert len(grounder.calls) == 2

    asyncio.run(run())


def test_fast_settle_mode_batches_same_region_strokes_and_verifies_end() -> None:
    steps = [
        Step("click", target="canvas", at=(0.44, 0.40)),
        Step("click", target="the canvas at 56% across and 40% down"),
        Step("drag", target="canvas", path=((0.42, 0.60), (0.50, 0.68), (0.58, 0.60))),
        Step("click", target="#19 Line/Curve"),
        Step("drag", target="canvas", at=(0.2, 0.2), to_at=(0.8, 0.8)),
        Step("drag", target="canvas", at=(0.8, 0.2), to_at=(0.2, 0.8)),
    ]
    # Strokes 0->1->2 are consecutive on "canvas": 0 and 1 skip inter-stroke settle, 2 verifies before switching tool!
    assert fast_settle_mode(steps, 0, True) == "none"
    assert fast_settle_mode(steps, 1, True) == "none"
    assert fast_settle_mode(steps, 2, True) == "full"
    # Tool switch verifies before drawing again
    assert fast_settle_mode(steps, 3, True) == "full"
    # Consecutive drags 4->5: 4 skips inter-stroke settle, terminal 5 ALWAYS verifies closed-loop!
    assert fast_settle_mode(steps, 4, True) == "none"
    assert fast_settle_mode(steps, 5, True) == "full"


# ── 7. Screenshot scale note for desktop-px dx/dy clarity ──

def test_prompt_annotates_downscaled_screenshot_desktop_dimensions() -> None:
    eng, _hypr, _backend, _g, _d, _r, _e = _make_engine()
    desk = EngineDesk(eng, dry=False)
    llm = BrainLLM(_FakeKeys(), _QueueTransport([]), stream=False)  # type: ignore[arg-type]
    brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(5.0), fast=HAIKU, escalation=HAIKU, fast_lane=False)
    ctx = DeskContext(Win("com.github.PintaProject.Pinta", "Unsaved Image 1 - Pinta", "21", "0x558",
                          PINTA_RECT.as_list()), monitor="DP-3")
    scaled_frame = Frame(b"jpg", PINTA_RECT, 1280, 720)
    percept = Perception(images=[("active window Pinta", scaled_frame)])
    p = brain.prompt(ctx, "draw a line", 1, [], percept)
    assert "active window Pinta (1280x720 image of 2560x1440 desktop px)" in p
