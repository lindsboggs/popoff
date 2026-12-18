"""Wave 1B regression tests:
1. Missing chord key symbols (+, plus, *, ?, !, #, <, >, ~) with shifted chord semantics.
2. Cross-window/cross-monitor drags, drag modifiers (Shift/Ctrl), middle-button drags, degenerate same-point guard,
   and PLAN_SCHEMA optional param budget (<= 20 <= 24).
3. Thin 1-2 px stroke settle sensitivity (8-bit luma + scale-invariant change check) without false positives from
   blinking text cursors or small clock ticks.
4. gemini-decision-2 confidence floor and suppression of bad/low-confidence GTK4 hints into Haiku vision.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from popoff.a11y.reader import ReadResult
from popoff.actuate import keys as K
from popoff.actuate.actuator import Actuator, DragAction, DragPath, GuardFailed
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.brain.brain import EngineDesk, VoiceBrain
from popoff.brain.llm import HAIKU, BrainLLM
from popoff.brain.plan import PLAN_SCHEMA, PlanError, parse_plan
from popoff.brain.spend import SpendMeter
from popoff.capture.grim import GrimSource, luma_sig_from_image, luma_sigs_changed
from popoff.capture.screencopy import NativeSource
from popoff.core.bus import EventBus
from popoff.core.engine import VERIFY_SIG_SIZE, DesktopEngine
from popoff.core.epoch import EpochClock, StaleEpoch
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, Drag, Frame, GPoint, GRect, Intent, Key, Usage
from popoff.hypr.geometry import Layout
from popoff.hypr.ipc import _monitor
from popoff.models import registry
from popoff.models.creds import Secret
from popoff.models.deciders import MIN_CONFIDENCE as DECIDER_MIN_CONFIDENCE, Choice, Decider
from popoff.models.grounders import Grounding

from .conftest import SAMPLE_MONITORS, WIN, FakeHypr

NESTED = Session({}, True, "test")


# ── Helpers ──

def _make_layout() -> Layout:
    return Layout(tuple(_monitor(m) for m in SAMPLE_MONITORS))


def _make_actuator(hypr: FakeHypr, backend: RecordingBackend | None = None
                   ) -> tuple[Actuator, RecordingBackend, EpochClock]:
    b = backend or RecordingBackend(hypr)  # type: ignore[arg-type]
    ep = EpochClock()
    return Actuator(b, hypr, lambda: hypr.layout, ep, drag_step_s=0.0, double_click_gap_s=0.0), b, ep  # type: ignore[arg-type]


class _FakeEvents:
    connected = True

    def wait_quiet(self, *a: Any, **kw: Any) -> tuple[float, bool]:
        return 0.0, True

    def since(self, since: float) -> list[Any]:
        return []

    def stop(self) -> None:
        pass


class _PerWindowReader:
    def __init__(self, by_addr: dict[str, tuple[list[Candidate], bool]]) -> None:
        self.by_addr = by_addr
        self.read_gen = 1

    def read(self, client: Client, wake: bool = True, commit_if: Any = None) -> ReadResult:
        cands, geom_ok = self.by_addr.get(client.address, ([], True))
        tk, tkv = ("", "") if geom_ok else ("gtk", "4.24.1")
        return ReadResult(list(cands), len(cands), f"h-{client.address}", 1.0, 0,
                          toolkit=tk, toolkit_version=tkv, read_gen=self.read_gen)

    def node(self, cid: int, expected_gen: int | None = None) -> Any:
        return None


class _StaticCapture:
    def __init__(self, by_rect: dict[tuple[int, int, int, int], Image.Image] | None = None,
                 default_im: Image.Image | None = None) -> None:
        self.by_rect = by_rect or {}
        self.default_im = default_im or Image.new("RGB", (200, 200), (255, 255, 255))

    def _im(self, rect: GRect) -> Image.Image:
        return self.by_rect.get((rect.x, rect.y, rect.w, rect.h), self.default_im)

    def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
        return luma_sig_from_image(self._im(rect), rect, size)

    def capture_sync(self, rect: GRect, max_side: int = 1280) -> Frame:
        return Frame(b"\xff\xd8\xff\xd9", rect, rect.w, rect.h)

    async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
        return self.capture_sync(rect, max_side)


class _SpyGrounder:
    spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

    def __init__(self, hits: dict[str, GRect] | None = None) -> None:
        self.hits = hits or {}
        self.calls: list[str] = []

    def locate(self, instruction: str, frame: Frame) -> Grounding:
        self.calls.append(instruction)
        low = instruction.lower()
        for k, box in self.hits.items():
            if k.lower() in low and frame.crop.contains(box.center):
                return Grounding(True, box.center, box, k, 0.95, Usage("claude-haiku-5-5"))
        return Grounding(False, usage=Usage("claude-haiku-5-5"))


class _StubDecider:
    spec = SimpleNamespace(id="gemini-decision-2", max_choices=128)
    min_confidence = DECIDER_MIN_CONFIDENCE

    def __init__(self, pick: Choice | None = None) -> None:
        self.pick = pick or Choice(None, 0.0, [("NONE", 1.0)], Usage("gemini-decision-2"))
        self.calls: list[str] = []

    def choose(self, instruction: str, cands: list[Candidate], win_rect: GRect, app: str) -> Choice:
        self.calls.append(instruction)
        return self.pick


def _build_engine(
    hypr: FakeHypr,
    *,
    by_addr: dict[str, tuple[list[Candidate], bool]] | None = None,
    decider: Any = None,
    grounder: Any = None,
    capture: Any = None,
) -> tuple[DesktopEngine, RecordingBackend]:
    backend = RecordingBackend(hypr)  # type: ignore[arg-type]
    eng = DesktopEngine.__new__(DesktopEngine)
    eng.session = NESTED
    eng.ipc = hypr  # type: ignore[assignment]
    eng.events = _FakeEvents()  # type: ignore[assignment]
    eng.bus = EventBus()
    eng.epoch = EpochClock()
    eng.reader = _PerWindowReader(by_addr or {})  # type: ignore[assignment]
    eng.capture = capture if capture is not None else _StaticCapture()  # type: ignore[assignment]
    eng.actuator = Actuator(backend, hypr, lambda: hypr.layout, eng.epoch, drag_step_s=0.0, double_click_gap_s=0.0)  # type: ignore[arg-type]
    eng.watch = SimpleNamespace(arm=lambda: None, disarm=lambda: None, expect_transition=lambda: None,
                                mark_synthetic=lambda: None)  # type: ignore[assignment]
    eng.tier0 = SimpleNamespace(match=lambda *a, **kw: None)  # type: ignore[assignment]
    eng.decider = decider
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
    eng._region_cache = {}
    return eng, backend


# ── 1. Missing chord key symbols (+, plus, *, ?, !, #, <, >, ~) ──

@pytest.mark.parametrize("sym,expected_code", [
    ("+", K.NAMED["equal"]),
    ("plus", K.NAMED["equal"]),
    ("*", K.NAMED["8"]),
    ("?", K.NAMED["slash"]),
    ("!", K.NAMED["1"]),
    ("#", K.NAMED["3"]),
    ("<", K.NAMED["comma"]),
    (">", K.NAMED["dot"]),
    ("~", K.NAMED["grave"]),
])
def test_shifted_symbol_keys_resolve_with_shift(sym: str, expected_code: int) -> None:
    assert K.code(sym) == expected_code
    code, needs_shift = K.resolve_key(sym)
    assert code == expected_code and needs_shift is True
    mods, last = K.chord_codes((sym,))
    assert mods == [K.KEY_LEFTSHIFT] and last == expected_code


def test_ctrl_plus_zoom_chord_holds_ctrl_and_shift_without_duplicate(hypr: FakeHypr) -> None:
    a, b, ep = _make_actuator(hypr)

    # Ctrl++ and Ctrl+plus both hold Ctrl + Shift around KEY_EQUAL
    for chord in (("ctrl", "+"), ("ctrl", "plus"), ("ctrl", "shift", "+")):
        b.log.clear()
        a.key(Key(chord, ep.current))
        key_events = [e for e in b.log if e[0] == "key"]
        assert key_events == [
            ("key", K.KEY_LEFTCTRL, True),
            ("key", K.KEY_LEFTSHIFT, True),
            ("key", K.NAMED["equal"], True),
            ("key", K.NAMED["equal"], False),
            ("key", K.KEY_LEFTSHIFT, False),
            ("key", K.KEY_LEFTCTRL, False),
        ]
        assert not a.pressed

    # Unshifted '=' and numpad 'kp_plus' must NOT add Shift
    b.log.clear()
    a.key(Key(("ctrl", "="), ep.current))
    assert [e for e in b.log if e[0] == "key"] == [
        ("key", K.KEY_LEFTCTRL, True),
        ("key", K.NAMED["equal"], True),
        ("key", K.NAMED["equal"], False),
        ("key", K.KEY_LEFTCTRL, False),
    ]
    b.log.clear()
    a.key(Key(("ctrl", "kp_plus"), ep.current))
    assert K.KEY_LEFTSHIFT not in [e[1] for e in b.log if e[0] == "key"]

    # Blocked volume keys stay blocked
    for blocked in ("mute", "volumeup", "volumedown"):
        with pytest.raises(KeyError):
            K.chord_codes((blocked,))


# ── 2. Cross-window/monitor drags, drag modifiers, middle button, degenerate guard, schema limit ──

def test_plan_parses_drag_modifiers_and_button_and_keeps_schema_under_24() -> None:
    def _count_optional(schema: dict[str, Any]) -> int:
        total = 0
        if isinstance(schema, dict):
            props = schema.get("properties")
            if isinstance(props, dict):
                req = set(schema.get("required") or ())
                total += sum(1 for k in props if k not in req)
                for v in props.values():
                    total += _count_optional(v)
            if isinstance(schema.get("items"), dict):
                total += _count_optional(schema["items"])
        return total

    assert _count_optional(PLAN_SCHEMA) <= 20 < 24

    p = parse_plan({
        "done": True,
        "steps": [
            {"op": "drag", "target": "canvas", "dx": 120, "dy": 0,
             "args": json.dumps({"modifiers": ["shift", "ctrl"], "button": "middle"})},
            {"op": "drag", "target": "file.png", "to": "Discord", "modifiers": ["ctrl"], "button": "right"},
        ],
    })
    assert p.steps[0].modifiers == ["shift", "ctrl"]
    assert p.steps[0].button == "middle"
    assert "shift+ctrl+middle-drag" in p.steps[0].describe()
    assert p.steps[1].modifiers == ["ctrl"]
    assert p.steps[1].button == "right"

    with pytest.raises(PlanError, match="unknown button"):
        parse_plan({"done": True, "steps": [{"op": "drag", "target": "canvas", "dx": 10, "button": "side"}]})
    with pytest.raises(PlanError, match="modifiers only apply"):
        parse_plan({"done": True, "steps": [{"op": "type", "text": "hi", "modifiers": ["shift"]}]})


def test_actuator_modifier_middle_drag_and_cancel_releases_all_keys(hypr: FakeHypr) -> None:
    a, b, ep = _make_actuator(hypr)
    a.drag(DragAction(
        GPoint(5200, 700), GPoint(5600, 900), ep.current,
        button="middle", steps=4,
        target_client=WIN.address, target_rect=WIN.rect,
        end_client=WIN.address, end_rect=WIN.rect,
        modifiers=("shift",),
    ))
    shift_down = b.log.index(("key", K.KEY_LEFTSHIFT, True))
    btn_down = b.log.index(("button", K.BTN_MIDDLE, True))
    btn_up = b.log.index(("button", K.BTN_MIDDLE, False))
    shift_up = b.log.index(("key", K.KEY_LEFTSHIFT, False))
    assert shift_down < btn_down < btn_up < shift_up
    assert not a.pressed

    # Cancel mid-drag releases modifiers FIRST so bare Escape cancels the drag (never Super/Alt/Shift+Escape!),
    # then releases the drag button cleanly.
    ep_ref: list[EpochClock] = []

    class _CancelMidDrag(RecordingBackend):
        def __init__(self) -> None:
            super().__init__(hypr)  # type: ignore[arg-type]
            self.moves = 0

        def move(self, p: GPoint) -> None:
            super().move(p)
            self.moves += 1
            if self.moves == 3:
                ep_ref[0].bump("stop")

    for mod_names, mod_codes, btn_name, btn_code in (
        (("super",), (K.KEY_LEFTMETA,), "left", K.BTN_LEFT),
        (("alt",), (K.KEY_LEFTALT,), "left", K.BTN_LEFT),
        (("shift", "ctrl"), (K.KEY_LEFTSHIFT, K.KEY_LEFTCTRL), "middle", K.BTN_MIDDLE),
    ):
        ep_ref.clear()
        cb = _CancelMidDrag()
        a2, _, ep2 = _make_actuator(hypr, cb)
        ep_ref.append(ep2)
        with pytest.raises(StaleEpoch):
            a2.drag(DragAction(
                GPoint(5200, 700), GPoint(5600, 900), ep2.current,
                button=btn_name, steps=6,  # type: ignore[arg-type]
                target_client=WIN.address, target_rect=WIN.rect,
                end_client=WIN.address, end_rect=WIN.rect,
                modifiers=mod_names,
            ))
        esc_down = cb.log.index(("key", K.NAMED["esc"], True))
        esc_up = cb.log.index(("key", K.NAMED["esc"], False))
        btn_up = cb.log.index(("button", btn_code, False))
        for mc in mod_codes:
            mod_down = cb.log.index(("key", mc, True))
            mod_up = cb.log.index(("key", mc, False))
            assert mod_down < mod_up < esc_down < esc_up < btn_up
        assert not a2.pressed

    # Direct all_keys_up() / pause() while a modifier drag is active ALSO releases modifiers before bare Escape
    a3, b3, _ep3 = _make_actuator(hypr)
    a3._dragging = True
    a3.pressed.update({K.KEY_LEFTMETA, K.BTN_LEFT})
    released = a3.all_keys_up()
    assert K.KEY_LEFTMETA in released and K.BTN_LEFT in released
    assert b3.log.index(("key", K.KEY_LEFTMETA, False)) < b3.log.index(("key", K.NAMED["esc"], True))
    assert b3.log.index(("key", K.NAMED["esc"], False)) < b3.log.index(("button", K.BTN_LEFT, False))
    assert not a3.pressed


def test_same_point_degenerate_drag_never_degrades_to_click(hypr: FakeHypr) -> None:
    a, b, ep = _make_actuator(hypr)
    with pytest.raises(GuardFailed, match="degenerate drag"):
        a.drag(Drag(
            GPoint(5300, 800), GPoint(5300, 800), ep.current,
            target_client=WIN.address, target_rect=WIN.rect,
            end_client=WIN.address, end_rect=WIN.rect,
        ))
    assert b.log == []

    with pytest.raises(GuardFailed, match="degenerate drag"):
        a.drag(DragPath(
            GPoint(5300, 800), GPoint(5300, 800), ep.current,
            target_client=WIN.address, target_rect=WIN.rect,
            end_client=WIN.address, end_rect=WIN.rect,
            waypoints=(GPoint(5300, 800), GPoint(5300, 800)),
        ))
    assert b.log == []

    # Engine-level same-point drag also fails cleanly without touching the backend
    cands = [Candidate(1, "list item", "report.pdf", GRect(5200, 700, 120, 30))]
    eng, eb = _build_engine(hypr, by_addr={WIN.address: (cands, True)})

    async def run() -> None:
        r = await eng.drag("report.pdf", eng.epoch.current, to="report.pdf", settle_mode="none")
        assert not r.ok and "same point" in r.reason
        assert eb.log == []

    asyncio.run(run())


def test_cross_window_and_cross_monitor_drags_resolve_end_client_and_settle() -> None:
    lay = _make_layout()
    # Dolphin on DP-3 (left main ultrawide), Discord on DP-2 (center portrait), DP-1 empty on right
    dolphin = Client("0xdol", 10, "org.kde.dolphin", "Documents — Dolphin", GRect(100, 700, 1200, 1000), "1", 0, False, 0)
    discord = Client("0xdis", 20, "discord", "#general - Discord", GRect(5200, 100, 1200, 1800), "2", 1, False, 1)
    hypr = FakeHypr(lay, [dolphin, discord])

    dol_cands = [Candidate(1, "list item", "report.pdf", GRect(300, 900, 160, 30))]
    dis_cands = [Candidate(5, "entry", "Message #general", GRect(5300, 1700, 900, 40))]

    # Destination pixel buffer flips on drop while source Dolphin stays unchanged
    dol_im = Image.new("RGB", (1200, 1000), (245, 245, 245))
    dis_im_before = Image.new("RGB", (1200, 1800), (45, 48, 54))
    dis_im_after = dis_im_before.copy()
    ImageDraw.Draw(dis_im_after).rectangle([100, 1200, 700, 1600], fill=(88, 101, 242))

    dropped = [False]

    class _CrossCap(_StaticCapture):
        def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
            if rect == dolphin.rect:
                return luma_sig_from_image(dol_im, rect, size)
            if rect == discord.rect:
                return luma_sig_from_image(dis_im_after if dropped[0] else dis_im_before, rect, size)
            return super().luma_sig_sync(rect, size)

    eng, backend = _build_engine(
        hypr,
        by_addr={dolphin.address: (dol_cands, True), discord.address: (dis_cands, True)},
        capture=_CrossCap(),
    )
    orig_drag = eng.actuator.drag

    def _spy_drag(act: Drag) -> None:
        orig_drag(act)
        dropped[0] = True

    eng.actuator.drag = _spy_drag  # type: ignore[method-assign]

    async def run() -> None:
        # 1. Explicit cross-window sub-element drag ("Message #general in Discord") across monitors + L-dead-zone
        r1 = await eng.drag("report.pdf", eng.epoch.current, to="Message #general in Discord", settle_mode="full")
        assert r1.ok and isinstance(r1.action, Drag)
        assert r1.action.target_client == dolphin.address and r1.action.target_rect == dolphin.rect
        assert r1.action.end_client == discord.address and r1.action.end_rect == discord.rect
        assert r1.action.end == dis_cands[0].rect.center
        assert r1.settle_reason == "changed"  # destination window visual change detected!

        # 2. Implicit cross-window fallback (target element name only, lives in Discord, not Dolphin)
        r2 = await eng.drag("report.pdf", eng.epoch.current, to="Message #general", settle_mode="none")
        assert r2.ok and isinstance(r2.action, Drag)
        assert r2.action.end_client == discord.address and r2.action.end == dis_cands[0].rect.center

        # 3. Whole-window drop onto named visible window ("Discord")
        r3 = await eng.drag("report.pdf", eng.epoch.current, to="Discord", settle_mode="none")
        assert r3.ok and isinstance(r3.action, Drag)
        assert r3.action.end_client == discord.address and r3.action.end == discord.rect.center

        # 4. Cross-monitor drop onto empty right monitor ("right monitor" -> DP-1)
        r4 = await eng.drag("report.pdf", eng.epoch.current, to="right monitor", settle_mode="none")
        assert r4.ok and isinstance(r4.action, Drag)
        assert r4.action.end_client == "" and r4.action.end_rect is None
        assert r4.action.end == GPoint(6560 + 1440 // 2, 2560 // 2)

    asyncio.run(run())


def test_brain_forwards_drag_button_and_modifiers_end_to_end() -> None:
    lay = _make_layout()
    win = Client("0xcan", 10, "blender", "Scene - Blender", GRect(100, 700, 1400, 1000), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win])
    cands = [Candidate(1, "panel", "Viewport", GRect(300, 800, 1000, 800))]
    eng, backend = _build_engine(hypr, by_addr={win.address: (cands, True)})
    desk = EngineDesk(eng, dry=False)

    plan_payload = {
        "say": "Panning viewport.",
        "done": True,
        "ignore": False,
        "steps": [
            {
                "op": "drag",
                "target": "Viewport",
                "dx": 200,
                "dy": -80,
                "args": json.dumps({"button": "middle", "modifiers": ["shift"]}),
            }
        ],
    }

    class _FakeKeys:
        def get(self, provider: str) -> Secret | None:
            return Secret("sk-ant-test", provider) if provider == "anthropic" else None

    class _FakeTransport:
        def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: Any = None):
            return {"content": [{"type": "text", "text": json.dumps(plan_payload)}],
                    "usage": {"input_tokens": 100, "output_tokens": 50}}, 10.0, 20.0

    brain = VoiceBrain(desk, BrainLLM(_FakeKeys(), _FakeTransport(), stream=False),  # type: ignore[arg-type]
                       EventBus(), SpendMeter(1.0), fast=HAIKU, escalation=HAIKU, fast_lane=False)

    async def run() -> None:
        await brain.hear("Pan the viewport")
        assert ("key", K.KEY_LEFTSHIFT, True) in backend.log
        assert ("button", K.BTN_MIDDLE, True) in backend.log
        assert ("button", K.BTN_MIDDLE, False) in backend.log
        assert ("key", K.KEY_LEFTSHIFT, False) in backend.log
        assert backend.log.index(("key", K.KEY_LEFTSHIFT, True)) < backend.log.index(("button", K.BTN_MIDDLE, True))
        assert backend.log.index(("button", K.BTN_MIDDLE, False)) < backend.log.index(("key", K.KEY_LEFTSHIFT, False))
        assert not eng.actuator.pressed

    asyncio.run(run())


# ── 3. Thin 1-2 px stroke settle sensitivity vs blinking carets & clock ticks ──

def test_thin_strokes_and_small_ui_changes_register_while_caret_and_clock_do_not() -> None:
    font12 = ImageFont.load_default(size=12)
    font14 = ImageFont.load_default(size=14)
    font15 = ImageFont.load_default(size=15)
    font16 = ImageFont.load_default(size=16)

    for w, h in ((800, 600), (1280, 900), (1440, 1280), (1440, 2560), (1920, 1080), (2560, 1440), (5120, 1440)):
        rect = GRect(0, 600, w, h)
        base = Image.new("RGB", (w, h), (255, 255, 255))
        sig_base = luma_sig_from_image(base, rect, VERIFY_SIG_SIZE)

        # Thin 1 px horizontal, vertical, diagonal colored, circular, and 2 px strokes MUST register as changed
        for draw_fn in (
            lambda d: d.line([(w // 2 - 40, h // 2), (w // 2 + 40, h // 2)], fill=(0, 0, 0), width=1),
            lambda d: d.line([(w // 2, h // 2 - 40), (w // 2, h // 2 + 40)], fill=(0, 0, 0), width=1),
            lambda d: d.line([(w // 2 - 50, h // 2 - 35), (w // 2 + 50, h // 2 + 35)], fill=(190, 40, 40), width=1),
            lambda d: d.ellipse([w // 2 - 50, h // 2 - 50, w // 2 + 50, h // 2 + 50], outline=(0, 0, 0), width=1),
            lambda d: d.line([(w // 2 - 30, h // 2), (w // 2 + 30, h // 2)], fill=(0, 0, 0), width=2),
        ):
            after = base.copy()
            draw_fn(ImageDraw.Draw(after))
            sig_after = luma_sig_from_image(after, rect, VERIFY_SIG_SIZE)
            assert luma_sigs_changed(sig_base, sig_after, rect, VERIFY_SIG_SIZE) is True

        # Small real UI changes (outlined checkbox tick, 6-8 px radio dots, typing "hi"/"ok") MUST register as changed
        cb0 = base.copy()
        ImageDraw.Draw(cb0).rectangle([200, 200, 215, 215], outline=(80, 80, 80), width=1)
        cb1 = cb0.copy()
        ImageDraw.Draw(cb1).line([(203, 208), (207, 212), (213, 203)], fill=(0, 0, 0), width=2)
        assert luma_sigs_changed(
            luma_sig_from_image(cb0, rect, VERIFY_SIG_SIZE),
            luma_sig_from_image(cb1, rect, VERIFY_SIG_SIZE),
            rect, VERIFY_SIG_SIZE,
        ) is True

        rd0 = base.copy()
        ImageDraw.Draw(rd0).ellipse([200, 200, 215, 215], outline=(80, 80, 80), width=1)
        rd6 = rd0.copy()
        ImageDraw.Draw(rd6).ellipse([205, 205, 210, 210], fill=(30, 120, 220))
        rd8 = rd0.copy()
        ImageDraw.Draw(rd8).ellipse([204, 204, 211, 211], fill=(30, 120, 220))
        sig_rd0 = luma_sig_from_image(rd0, rect, VERIFY_SIG_SIZE)
        assert luma_sigs_changed(sig_rd0, luma_sig_from_image(rd6, rect, VERIFY_SIG_SIZE), rect, VERIFY_SIG_SIZE) is True
        assert luma_sigs_changed(sig_rd0, luma_sig_from_image(rd8, rect, VERIFY_SIG_SIZE), rect, VERIFY_SIG_SIZE) is True

        t_hi = base.copy()
        ImageDraw.Draw(t_hi).text((200, 200), "hi", fill=(0, 0, 0), font=font14)
        t_ok = base.copy()
        ImageDraw.Draw(t_ok).text((200, 200), "ok", fill=(0, 0, 0), font=font15)
        assert luma_sigs_changed(sig_base, luma_sig_from_image(t_hi, rect, VERIFY_SIG_SIZE), rect, VERIFY_SIG_SIZE) is True
        assert luma_sigs_changed(sig_base, luma_sig_from_image(t_ok, rect, VERIFY_SIG_SIZE), rect, VERIFY_SIG_SIZE) is True

        # Blinking carets (1x18, 2x20, 2x24 including cell-border straddles) MUST NOT false-positive
        bx = round(w / VERIFY_SIG_SIZE[0] * 20) - 1
        by = round(h / VERIFY_SIG_SIZE[1] * 30) - 1
        for x0, y0, x1, y1 in ((200, 200, 200, 217), (200, 200, 201, 219), (bx, by, bx + 1, by + 23)):
            caret = base.copy()
            ImageDraw.Draw(caret).rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
            assert luma_sigs_changed(sig_base, luma_sig_from_image(caret, rect, VERIFY_SIG_SIZE),
                                     rect, VERIFY_SIG_SIZE) is False

        # Small clock ticks (12pt top bar, 16pt bottom status bar) MUST NOT false-positive
        for y_pos, fnt in ((6, font12), (h - 24, font16)):
            c0 = base.copy()
            ImageDraw.Draw(c0).text((w - 95, y_pos), "12:34:56", fill=(30, 30, 30), font=fnt)
            c1 = base.copy()
            ImageDraw.Draw(c1).text((w - 95, y_pos), "12:34:57", fill=(30, 30, 30), font=fnt)
            assert luma_sigs_changed(
                luma_sig_from_image(c0, rect, VERIFY_SIG_SIZE),
                luma_sig_from_image(c1, rect, VERIFY_SIG_SIZE),
                rect, VERIFY_SIG_SIZE,
            ) is False


def test_native_and_grim_settle_detect_thin_stroke_and_ignore_blinking_caret() -> None:
    lay = _make_layout()
    rect = GRect(0, 600, 2560, 1440)
    canvas_win = Client("0xpnt", 10, "pinta", "Unsaved - Pinta", rect, "1", 0, False, 0)
    hypr = FakeHypr(lay, [canvas_win])

    blank = Image.new("RGB", (2560, 1440), (255, 255, 255))
    stroked = blank.copy()
    ImageDraw.Draw(stroked).line([(1000, 700), (1120, 700)], fill=(0, 0, 0), width=1)
    radio_dot = blank.copy()
    ImageDraw.Draw(radio_dot).ellipse([405, 405, 410, 410], fill=(30, 120, 220))
    typed_hi = blank.copy()
    ImageDraw.Draw(typed_hi).text((400, 400), "hi", fill=(0, 0, 0), font=ImageFont.load_default(size=14))
    with_caret = blank.copy()
    ImageDraw.Draw(with_caret).rectangle([400, 400, 401, 419], fill=(0, 0, 0))

    # NativeSource 8-bit luma_sig_sync preserves 1px stroke & small UI changes
    cur_im = [blank]

    class _FakeSC:
        def grab_view(self, *_a: Any) -> tuple[Image.Image, tuple[Any, ...], float]:
            return cur_im[0], (), 1.0

    src = NativeSource(SimpleNamespace(env={}), lambda: lay)  # type: ignore[arg-type]
    src._sc = _FakeSC()  # type: ignore[assignment]
    eng, _ = _build_engine(hypr, capture=src)

    async def run() -> None:
        # 1. Thin 1px stroke, 6px radio dot, and typing "hi" all settle as "changed"
        for after_im in (stroked, radio_dot, typed_hi):
            cur_im[0] = blank
            pre = await eng._sig(canvas_win, False, rect, size=VERIFY_SIG_SIZE)
            cur_im[0] = after_im
            _ms, why = await eng.settle(canvas_win, pre, False, 0.0, max_ms=300, capture_rect=rect,
                                        sig_size=VERIFY_SIG_SIZE, min_ms=50)
            assert why == "changed"

        # 2. Blinking text cursor settles as "no_change" (not "changed" and not "timeout")
        cur_im[0] = blank
        pre_c = await eng._sig(canvas_win, False, rect, size=VERIFY_SIG_SIZE)
        polls = [0]

        def _blink_grab(*_a: Any) -> tuple[Image.Image, tuple[Any, ...], float]:
            polls[0] += 1
            return (with_caret if polls[0] % 2 else blank), (), 1.0

        src._sc.grab_view = _blink_grab  # type: ignore[method-assign]
        _ms, why_c = await eng.settle(canvas_win, pre_c, False, 0.0, max_ms=400, capture_rect=rect,
                                      sig_size=VERIFY_SIG_SIZE, min_ms=60)
        assert why_c == "no_change"

    asyncio.run(run())

    # GrimSource also emits 8-bit luma sigs matching NativeSource
    grim = GrimSource(SimpleNamespace(child_env=lambda: {}), lambda: lay)  # type: ignore[arg-type]
    grim._grab_ppm = lambda r: (stroked, r, lay, 1.0)  # type: ignore[method-assign]
    cur_im[0] = stroked
    src._sc.grab_view = lambda *_a: (cur_im[0], (), 1.0)  # type: ignore[method-assign]
    assert grim.luma_sig_sync(rect, VERIFY_SIG_SIZE) == src.luma_sig_sync(rect, VERIFY_SIG_SIZE)


# ── 4. gemini-decision-2 confidence floor & bad GTK4 hints ──

def test_decider_enforces_confidence_floor_and_preserves_ranking() -> None:
    class _Keys:
        def get(self, provider: str) -> Secret | None:
            return Secret("AIzaTestKey123456789012345", provider) if provider == "google" else None

    class _Trans:
        def __init__(self, probs: dict[str, float]) -> None:
            self.probs = probs

        def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]):
            return {"answers": {"pick": {"probabilities": self.probs}},
                    "usage": {"total_input_tokens": 500}}, 15.0, 40.0

    cands = [
        Candidate(7, "push button", "Swap Colors", GRect(10, 10, 30, 30)),
        Candidate(12, "toggle button", "Paintbrush", GRect(10, 50, 30, 30)),
    ]
    spec = registry.get("gemini-decision-2")

    # Low-confidence guess (0.42 < 0.60) MUST be rejected as NONE with refused reason
    low_d = Decider(spec, _Keys(), _Trans({"7": 0.42, "12": 0.35, "NONE": 0.23}))  # type: ignore[arg-type]
    ch_low = low_d.choose("click the red color swatch", cands)
    assert ch_low.id is None
    assert ch_low.confidence == pytest.approx(0.42)
    assert "low_confidence" in ch_low.refused
    assert ch_low.ranking[0] == ("7", 0.42)

    # Confident pick (0.88 >= 0.60) succeeds cleanly
    hi_d = Decider(spec, _Keys(), _Trans({"12": 0.88, "NONE": 0.12}))  # type: ignore[arg-type]
    ch_hi = hi_d.choose("select Paintbrush", cands)
    assert ch_hi.id == 12 and ch_hi.refused == ""


def test_engine_blocks_low_conf_decider_and_bad_gtk4_hints_into_haiku() -> None:
    lay = _make_layout()
    rect = GRect(100, 700, 1200, 900)
    pinta = Client("0xpnt", 10, "com.github.PintaProject.Pinta", "Unsaved - Pinta", rect, "1", 0, False, 0)
    chrome = Client("0xchr", 20, "google-chrome", "Page - Google Chrome", rect, "1", 0, False, 0)
    wrong_cand = Candidate(7, "push button", "Swap Colors", GRect(120, 720, 30, 30))
    swatch_box = GRect(120, 1200, 20, 20)

    # Case A: GTK4 app (geom_ok=False) with grounder — skips decider and sends clean instruction (no misleading hint!)
    hypr_gtk = FakeHypr(lay, [pinta])
    dec_gtk = _StubDecider(Choice(7, 0.91, [("7", 0.91)], Usage("gemini-decision-2")))
    gnd_gtk = _SpyGrounder({"red color swatch": swatch_box})
    eng_gtk, _ = _build_engine(
        hypr_gtk,
        by_addr={pinta.address: ([wrong_cand], False)},
        decider=dec_gtk,
        grounder=gnd_gtk,
    )

    # Case B: geom_ok=True app where decider returns a low-confidence guess (0.41) — floor blocks it & Haiku gets NO hint
    hypr_chr = FakeHypr(lay, [chrome])
    dec_low = _StubDecider(Choice(7, 0.41, [("7", 0.41), ("NONE", 0.35)], Usage("gemini-decision-2")))
    gnd_chr = _SpyGrounder({"red color swatch": swatch_box})
    eng_chr, _ = _build_engine(
        hypr_chr,
        by_addr={chrome.address: ([wrong_cand], True)},
        decider=dec_low,
        grounder=gnd_chr,
    )

    # Case C: geom_ok=True app with low-confidence decider and NO grounder — refuses cleanly instead of clicking wrong btn
    eng_nognd, b_nognd = _build_engine(
        hypr_chr,
        by_addr={chrome.address: ([wrong_cand], True)},
        decider=dec_low,
        grounder=None,
    )

    async def run() -> None:
        r_gtk = await eng_gtk.step(Intent("red color swatch", eng_gtk.epoch.current), tier0=False, settle_mode="none")
        assert r_gtk.ok and r_gtk.tier == "tier2"
        assert dec_gtk.calls == []  # did not waste a decider call on GTK4 geom_ok=False
        assert gnd_gtk.calls == ["red color swatch"]  # zero "(the push button 'Swap Colors')" hint pollution!

        r_chr = await eng_chr.step(Intent("red color swatch", eng_chr.epoch.current), tier0=False, settle_mode="none")
        assert r_chr.ok and r_chr.tier == "tier2"
        assert gnd_chr.calls == ["red color swatch"]  # low-confidence guess never passed as a hint!

        r_no = await eng_nognd.step(Intent("red color swatch", eng_nognd.epoch.current), tier0=False, settle_mode="none")
        assert not r_no.ok and "low confidence" in r_no.reason
        assert b_nognd.log == []

    asyncio.run(run())
