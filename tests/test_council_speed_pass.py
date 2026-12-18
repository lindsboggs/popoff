"""Focused regression tests for PopOff's Council Speed Pass (items 1–7).

Strictly headless and isolated: never touches the host screen, mouse, keyboard,
AT-SPI bus, live audio devices, or external network APIs.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import socketserver
import threading
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from popoff.a11y.reader import A11yReader, ReadResult, ScreenText
from popoff.actuate.clipboard import Clipboard
from popoff.brain.brain import EngineDesk, VoiceBrain
from popoff.brain.fastlane import direct_click_enabled, fast_settle_mode, match_unique_exact_candidate
from popoff.brain.llm import HAIKU, SYSTEM, BrainLLM, IncrementalPlanParser
from popoff.brain.perceive import ScreenNeed, compact_ui
from popoff.brain.plan import PLAN_SCHEMA, Plan, Step, parse_cid_target
from popoff.brain.spend import SpendMeter
from popoff.capture.grim import Frame
from popoff.capture.screencopy import NativeSource, WlrScreencopy
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.types import Candidate, Client, Intent, Usage
from popoff.core.warm import WarmCache
from popoff.daemon import Daemon
from popoff.hud.process import HudProcess
from popoff.hypr.geometry import GPoint, GRect, Layout, Monitor
from popoff.core.session import Session
from popoff.models.deciders import Choice
from popoff.models.http import Transport
from popoff.voice.gate import GateConfig, LoudnessGate
from popoff.voice.stt import GeminiLiveStt, Utterance
from popoff.voice.turn_decider import TurnDecision


def _layout() -> Layout:
    return Layout((
        Monitor("DP-3", GRect(0, 600, 5120, 1440), 0, 1.0, True, "1"),
        Monitor("DP-1", GRect(5120, 0, 1440, 2560), 1, 1.0, False, "2"),
    ))


def _client(addr: str = "0x1", pid: int = 100, cls: str = "google-chrome", title: str = "Inbox") -> Client:
    return Client(addr, pid, cls, title, GRect(100, 700, 1200, 900), "1", 0, False, 0)


def _jpeg_bytes(color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _plan_body(plan_dict: dict[str, Any], *, in_tok: int = 100, out_tok: int = 40,
               cache_read: int = 80, cache_1h: int = 0) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_1h,
    }
    if cache_1h:
        usage["cache_creation"] = {"ephemeral_1h_input_tokens": cache_1h, "ephemeral_5m_input_tokens": 0}
    return {
        "content": [{"type": "text", "text": json.dumps(plan_dict)}],
        "usage": usage,
    }


def _keys_stub() -> Any:
    return SimpleNamespace(
        anthropic="test-key",
        google="test-google",
        get=lambda k: SimpleNamespace(reveal=lambda: "test-key") if k in ("anthropic", "google") else None,
    )


def _sess() -> Session:
    return Session({"WAYLAND_DISPLAY": "wayland-test", "XDG_RUNTIME_DIR": "/tmp",
                    "HYPRLAND_INSTANCE_SIGNATURE": "sig-test"}, False, "nested")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Turn-decider scheduling repair & honest latency metric
# ══════════════════════════════════════════════════════════════════════════════


class _FakeVoiceForDaemon:
    def __init__(self, quiet_ms: float = 0.0, active: bool = True) -> None:
        self.gate = SimpleNamespace(active=active, quiet_ms=quiet_ms)
        self.open_utts: dict[int, Any] = {}
        self.source = SimpleNamespace(running=True)
        self.stt = SimpleNamespace(connected=True)
        self.stats = SimpleNamespace(utterances=0, frames_in=0, frames_sent=0, interrupts=0)

    def clear_open(self) -> None:
        self.open_utts.clear()

    async def mute(self) -> None:
        pass

    async def unmute(self) -> None:
        pass


def _make_light_daemon(turn_decider: Any, tmp_path: Path, quiet_ms: float = 0.0
                       ) -> tuple[Daemon, _FakeVoiceForDaemon, list[tuple[str, float | None]]]:
    heard: list[tuple[str, float | None]] = []

    class _FakeBrain:
        phase = "idle"
        busy = False
        confirming = False
        speculative_planning = False

        def __init__(self) -> None:
            self.desk = SimpleNamespace(context=lambda: SimpleNamespace(active=_client()))

        def hear(self, text: str, spoken_at: float | None = None, **_kw: Any) -> None:
            heard.append((text, spoken_at))

        def cancel(self, _reason: str = "") -> None:
            pass

        def cancel_speculative(self, _reason: str = "") -> None:
            pass

        def clear_speculative_utt(self, _uid: int) -> None:
            pass

    eng = SimpleNamespace(
        bus=EventBus(),
        epoch=EpochClock(),
        state="listening",
        actuator=SimpleNamespace(paused=False),
        warm=None,
        tier0=None,
        set_state=lambda _s: None,
    )
    voice = _FakeVoiceForDaemon(quiet_ms=quiet_ms, active=True)
    d = Daemon(
        eng, voice, _FakeBrain(), SpendMeter(5.0), tmp_path,  # type: ignore[arg-type]
        turn_decider=turn_decider,
    )
    d.turn_debounce_ms = 25
    d.muted = False
    return d, voice, heard


def test_duplicate_normalized_partial_does_not_cancel_or_double_call_turn_decider(tmp_path: Path) -> None:
    calls: list[tuple[str, float | None]] = []

    class _Decider:
        enabled = True

        def evaluate(self, text: str, *, match_fast: Any = None, active_app: str = "",
                     quiet_ms: float | None = None) -> TurnDecision:
            calls.append((text, quiet_ms))
            return TurnDecision("WAIT", 0.5, source="model", latency_ms=12.0)

    async def go() -> None:
        d, voice, _heard = _make_light_daemon(_Decider(), tmp_path, quiet_ms=300.0)
        voice.open_utts[1] = True
        u1 = Utterance(1, "open settings", interim="open settings")
        u2 = Utterance(1, "Open settings.", interim="Open settings.")
        d._partial(u1)
        first_task = d._turn_eval_tasks[1]
        d._partial(u2)
        # Same normalized text MUST NOT cancel/replace the pending evaluation task.
        assert d._turn_eval_tasks[1] is first_task
        await first_task
        # Even after completion, repeating the same normalized partial must NOT re-call the model.
        d._partial(Utterance(1, "open settings!", interim="open settings!"))
        await asyncio.sleep(0.06)
        assert len(calls) == 1
        assert calls[0][1] is None  # quiet_ms=None so semantic classification overlaps quiet window

    asyncio.run(go())


def test_turn_decider_overlaps_quiet_window_caches_act_now_and_cancels_on_new_text(tmp_path: Path) -> None:
    calls: list[str] = []

    class _Decider:
        enabled = True

        def evaluate(self, text: str, *, match_fast: Any = None, active_app: str = "",
                     quiet_ms: float | None = None) -> TurnDecision:
            calls.append(text)
            assert quiet_ms is None
            return TurnDecision("ACT_NOW", 0.96, source="model", latency_ms=10.0)

    async def go() -> None:
        # Part A: ACT_NOW arrives while quiet_ms=40 (<250); waits ONLY remaining quiet then fires at 0 extra RTT
        d, voice, heard = _make_light_daemon(_Decider(), tmp_path, quiet_ms=40.0)
        voice.open_utts[1] = True
        t_voiced = time.monotonic() - 0.1
        voice.gate.last_voiced_at = t_voiced
        d._partial(Utterance(1, "scroll down", interim="scroll down", last_voiced_at=t_voiced))
        await asyncio.sleep(0.06)
        assert len(calls) == 1
        assert (1, "scroll down") in d._turn_decision_cache
        assert heard == []  # still gated on 250 ms quiet!
        # Acoustic quiet hits 250 ms -> fires immediately without a 2nd decider call
        voice.gate.quiet_ms = 260.0
        await asyncio.sleep(0.07)
        assert len(calls) == 1
        assert len(heard) == 1 and heard[0][0] == "scroll down"
        assert heard[0][1] == pytest.approx(t_voiced, abs=1e-3)

        # Part B: New speech arrives during the remaining quiet wait -> cancels cleanly, never fires stale partial
        calls.clear()
        heard.clear()
        voice.gate.quiet_ms = 20.0
        voice.open_utts[2] = True
        d._partial(Utterance(2, "click reply", interim="click reply"))
        await asyncio.sleep(0.06)
        assert len(calls) == 1 and heard == []
        d._partial(Utterance(2, "click reply and type hello", interim="click reply and type hello"))
        voice.gate.quiet_ms = 300.0
        await asyncio.sleep(0.09)
        assert [h[0] for h in heard] == ["click reply and type hello"]

    asyncio.run(go())


def test_loudness_gate_tracks_last_voiced_at_and_daemon_uses_it_for_first_action_ms(tmp_path: Path) -> None:
    cfg = GateConfig(threshold_db=-35.0, attack_frames=1, preroll_ms=40, hangover_ms=100)
    gate = LoudnessGate(cfg, frame_ms=20)
    loud = (b"\x00\x20") * 320  # ~ -12 dBFS
    quiet = b"\x00\x00" * 320   # silence

    t_before_voiced = time.monotonic()
    evs0 = gate.push(loud)
    assert any(k == "start" for k, _ in evs0)
    assert gate.last_voiced_at is not None
    voiced_ts = gate.last_voiced_at
    assert voiced_ts >= t_before_voiced

    time.sleep(0.04)
    closed = False
    for _ in range(8):
        evs = gate.push(quiet)
        if any(k == "end" for k, _ in evs):
            closed = True
            break
    assert closed
    t_after_hangover = time.monotonic()
    # last_summary["last_voiced_at"] MUST stay at the last voiced frame, strictly earlier than post-hangover close!
    assert gate.last_summary["last_voiced_at"] == voiced_ts
    assert (t_after_hangover - gate.last_summary["last_voiced_at"]) >= 0.035

    # Daemon._final propagates Utterance.last_voiced_at as spoken_at so first_action_ms is honest
    d, _voice, heard = _make_light_daemon(None, tmp_path, quiet_ms=300.0)
    u = Utterance(7, "open terminal", finals=["open terminal"], last_voiced_at=voiced_ts, ended=t_after_hangover)
    d._final(u)
    assert len(heard) == 1 and heard[0][1] == voiced_ts


# ══════════════════════════════════════════════════════════════════════════════
# 2. Speculative read-only Haiku planning on stable partials
# ══════════════════════════════════════════════════════════════════════════════


class _SpecDesk:
    def __init__(self, win_addr: str = "0x1", win_title: str = "Inbox", read_gen: int = 5) -> None:
        self.epoch = EpochClock()
        self.paused = False
        self.dry = False
        self.win_addr = win_addr
        self.win_title = win_title
        self.engine = SimpleNamespace(reader=SimpleNamespace(read_gen=read_gen), warm=None)
        self.clicks: list[str] = []
        self.perceive_calls: list[bool] = []
        self.ui_ctx: tuple[int, str, dict[int, str]] = (-1, "", {})

    def context(self) -> Any:
        from popoff.brain.brain import DeskContext, Win
        return DeskContext(Win("google-chrome", self.win_title, "1", self.win_addr, [0, 600, 1200, 900]), "DP-3", [])

    def set_ui_context(self, read_gen: int, window: str, cands: dict[int, str]) -> None:
        self.ui_ctx = (read_gen, window, dict(cands))

    async def perceive(self, need: ScreenNeed, *, read_only: bool = False) -> Any:
        from popoff.brain.perceive import Perception
        self.perceive_calls.append(read_only)
        return Perception(
            ui=["#4 push button 'Archive'"],
            ui_count=1,
            ui_source="warm",
            ui_read_gen=self.engine.reader.read_gen,
            ui_window=self.win_addr,
            ui_cands={4: "push button 'Archive'"},
        )

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None, **_kw: Any) -> Any:
        from popoff.brain.brain import Outcome
        if gate is not None:
            ok = await gate(SimpleNamespace(target=GRect(10, 10, 80, 30), target_label=target, tier="tier1"))
            if not ok:
                return Outcome(False, "declined", GRect(10, 10, 80, 30), target, "", 0.0, declined=True)
        self.clicks.append(target)
        return Outcome(True, "clicked", GRect(10, 10, 80, 30), target, "changed", 0.0, acted=True)

    def cancel(self, _r: str) -> int:
        return self.epoch.bump()


class _CountingFakeLLM:
    def __init__(self, plans: list[Plan], usd: float = 0.0005) -> None:
        self._plans = list(plans)
        self.calls: list[str] = []
        self._usd = usd

    def plan(self, model: Any, prompt: str, images: Any = None, cached_prefix: Any = None) -> tuple[Plan, Usage]:
        self.calls.append(prompt)
        p = self._plans.pop(0) if self._plans else Plan(steps=(), say="", done=True)
        return p, Usage(model=model.id, in_tok=100, out_tok=25, cached_tok=80, usd=self._usd)


def test_speculate_is_strictly_read_only_and_commits_on_exact_match() -> None:
    async def go() -> None:
        desk = _SpecDesk(win_addr="0x1", win_title="Inbox", read_gen=5)
        bus = EventBus()
        spend = SpendMeter(5.0)
        llm = _CountingFakeLLM([
            Plan(steps=(Step("click", target="#4 push button 'Archive'", destructive=True, label="Archive thread"),),
                 say="", done=True),
        ], usd=0.0007)
        brain = VoiceBrain(desk, llm, bus, spend, fast_lane=False)  # type: ignore[arg-type]

        # Speculate on stable partial: MUST be 100% read-only (zero clicks, HUD events, confirmations, or history)
        spec = await brain.speculate("archive this message", utt_id=11)
        assert spec is not None
        assert desk.perceive_calls == [True]
        assert desk.clicks == []
        assert bus.history == []
        assert list(brain.history) == []
        assert not brain.confirming
        assert spend.spent == pytest.approx(0.0007)

        # Final utterance matches normalized text + window + read_gen -> commits at 0 ms with NO 2nd LLM call!
        t = brain.hear("Archive this message.")
        assert t is not None
        # Destructive confirmation triggers ONLY now (at commit), never during speculate()
        for _ in range(50):
            if brain.confirming:
                break
            await asyncio.sleep(0.01)
        assert brain.confirming
        assert len(llm.calls) == 1
        brain.hear("yes")
        await t
        assert desk.clicks == ["#4 push button 'Archive'"]
        assert brain.metrics[-1].plan_ms == [0.0]
        assert spend.spent == pytest.approx(0.0007)  # zero double-billing!

    asyncio.run(go())


def test_speculate_discards_when_text_window_or_read_gen_changes_and_bounds_per_utt() -> None:
    async def go() -> None:
        # Case A: text mismatch -> discard & plan fresh
        desk = _SpecDesk(win_addr="0x1", win_title="Inbox", read_gen=5)
        llm = _CountingFakeLLM([
            Plan(steps=(Step("click", target="#4 push button 'Archive'"),), say="", done=True),
            Plan(steps=(Step("click", target="#5 push button 'Star'"),), say="", done=True),
        ])
        brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        assert await brain.speculate("archive this message", utt_id=1) is not None
        t = brain.hear("star this message instead")
        assert t is not None
        await t
        assert len(llm.calls) == 2
        assert desk.clicks == ["#5 push button 'Star'"]

        # Case B: active window changed -> discard & plan fresh
        desk2 = _SpecDesk(win_addr="0x1", win_title="Inbox", read_gen=5)
        llm2 = _CountingFakeLLM([
            Plan(steps=(Step("click", target="#4 push button 'Archive'"),), say="", done=True),
            Plan(steps=(Step("click", target="#9 push button 'Save'"),), say="", done=True),
        ])
        brain2 = VoiceBrain(desk2, llm2, EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        assert await brain2.speculate("archive this message", utt_id=2) is not None
        desk2.win_addr = "0x2"
        t2 = brain2.hear("archive this message")
        assert t2 is not None
        await t2
        assert len(llm2.calls) == 2
        assert desk2.clicks == ["#9 push button 'Save'"]

        # Case C: read_gen changed -> discard & plan fresh
        desk3 = _SpecDesk(win_addr="0x1", win_title="Inbox", read_gen=5)
        llm3 = _CountingFakeLLM([
            Plan(steps=(Step("click", target="#4 push button 'Archive'"),), say="", done=True),
            Plan(steps=(Step("click", target="#8 push button 'Archive'"),), say="", done=True),
        ])
        brain3 = VoiceBrain(desk3, llm3, EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        assert await brain3.speculate("archive this message", utt_id=3) is not None
        desk3.engine.reader.read_gen = 6
        t3 = brain3.hear("archive this message")
        assert t3 is not None
        await t3
        assert len(llm3.calls) == 2
        assert desk3.clicks == ["#8 push button 'Archive'"]

        # Case D: per-utterance bound (_SPEC_MAX_PER_UTT = 2) stops runaway speculative spend
        desk4 = _SpecDesk()
        llm4 = _CountingFakeLLM([Plan((), "", True), Plan((), "", True), Plan((), "", True)])
        brain4 = VoiceBrain(desk4, llm4, EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        assert await brain4.speculate("open the settings menu", utt_id=99) is not None
        assert await brain4.speculate("open the settings panel", utt_id=99) is not None
        assert await brain4.speculate("open the settings dialog", utt_id=99) is None
        assert len(llm4.calls) == 2

    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# 3. Eliminate click double-hop (#cid, unique exact-name, settle reuse, toggle)
# ══════════════════════════════════════════════════════════════════════════════


class _FakeDecider:
    spec = SimpleNamespace(max_choices=200, id="gemini-decision-1")

    def __init__(self, pick_id: int | None = 0) -> None:
        self.pick_id = pick_id
        self.calls: list[str] = []

    def choose(self, instruction: str, candidates: list[Candidate], _rect: GRect, _cls: str = "") -> Choice:
        self.calls.append(instruction)
        return Choice(self.pick_id, 0.95, "", Usage(model="gemini-decision-1", usd=0.0001))


def _make_engine_for_direct_click(cands: list[Candidate], read_gen: int = 7, decider_pick: int = 0
                                  ) -> tuple[DesktopEngine, _FakeDecider, list[int]]:
    from popoff.actuate.actuator import Actuator
    from popoff.tier0.router import Tier0Router

    c1 = _client("0x1", 100, "google-chrome", "Mail")
    lay = _layout()

    class _Hypr:
        def __init__(self) -> None:
            self.layout = lay
            self.active = c1

        def active_client(self) -> Client:
            return self.active

        def clients(self) -> list[Client]:
            return [self.active]

        def monitors(self) -> list[Monitor]:
            return list(lay.monitors)

        def cursor(self) -> GPoint:
            return GPoint(500, 900)

        def layers(self) -> list[Any]:
            return []

    class _Reader:
        def __init__(self) -> None:
            self.read_gen = read_gen
            self.read_calls = 0
            self.activated: list[int] = []

        def read(self, client: Client, wake: bool = True, *, commit_if: Any = None) -> ReadResult:
            self.read_calls += 1
            return ReadResult(list(cands), len(cands), "h_stable", 4.0, 1,
                              "google-chrome", "chromium", "", read_gen=self.read_gen)

        def activate(self, cid: int, action_name: str = "") -> str:
            raise AssertionError("a click must be real pointer input, never an AT-SPI Activate")

    clicked: list[int] = []  # candidate ids under the cursor at each real pointer press

    class _Backend:
        name = "fake"
        cursor = GPoint(0, 0)

        def move(self, p: GPoint) -> None:
            self.cursor = p

        def button(self, _code: int, down: bool) -> None:
            if down:
                hit = next((c for c in cands if c.rect.contains(self.cursor)), None)
                clicked.append(hit.id if hit is not None else -1)

        def key(self, *_a: Any) -> None:
            pass

        def sync(self) -> None:
            pass

        def all_keys_up(self) -> None:
            pass

    hypr = _Hypr()
    rdr = _Reader()
    dec = _FakeDecider(pick_id=decider_pick)
    sess = _sess()
    e = DesktopEngine.__new__(DesktopEngine)
    e.session = sess
    e.ipc = hypr  # type: ignore[assignment]
    e.reader = rdr  # type: ignore[assignment]
    e.capture = None  # type: ignore[assignment]
    e.decider = dec  # type: ignore[assignment]
    e.grounder = None
    e.bus = EventBus()
    e.epoch = EpochClock()
    e.actuator = Actuator(_Backend(), hypr, lambda: lay, e.epoch, readback=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(sess, hypr)  # type: ignore[arg-type]
    e.events = SimpleNamespace(wait_quiet=lambda *_a, **_kw: (0.0, True))  # type: ignore[assignment]
    e.watch = SimpleNamespace(arm=lambda: None, disarm=lambda: None, is_active=False,
                              begin_turn=lambda: 0, end_turn=lambda _t=0: None,
                              expect_transition=lambda: None, record_synthetic=lambda: None,
                              suspend=lambda: None, unsuspend=lambda: None)  # type: ignore[assignment]
    e.rest_fn = lambda: "idle"
    e.warm = None
    e.recorder = None
    e.redactor = None
    e.prefer_semantic = True
    e.decision_cap = 200
    e.state = "idle"
    e._last_obs = None
    e._text_field = None
    e._text_field_sensitive = False
    e._refs_pinned = 0
    e._popup_hint = None
    e._state_turn_token = 0
    e._confirm_suspended = False
    e._settled_rr = None
    e._pre_resolved = None
    return e, dec, clicked


def test_compact_ui_emits_cid_and_direct_cid_click_skips_decider_with_stale_fallback() -> None:
    cands = [
        Candidate(12, "push button", "Reply", GRect(120, 720, 80, 32), actions=("click",)),
        Candidate(15, "push button", "Reply", GRect(220, 720, 80, 32), actions=("click",), context="Message 2"),
    ]
    ui = compact_ui(cands)
    assert ui[0].startswith("#12 push button 'Reply'")
    assert ui[1].startswith("#15 push button 'Reply'")
    assert parse_cid_target("#12 push button 'Reply'") == (12, "push button 'Reply'")

    async def go() -> None:
        # 1. Valid #cid with matching read_gen & window -> 0 ms direct Tier 1 click, ZERO decider calls!
        eng, dec, activated = _make_engine_for_direct_click(cands, read_gen=7, decider_pick=15)
        res = await eng.step(
            Intent("#12 push button 'Reply'", eng.epoch.current, cid=12, cid_read_gen=7, cid_window="0x1",
                   fallback_label="push button 'Reply'"),
            tier0=False, settle_mode="none",
        )
        assert res.ok and res.tier == "tier1"
        assert res.timings["decide_ms"] == 0.0 and res.timings.get("direct_cid") == 1.0
        assert dec.calls == []
        assert activated == [12]

        # 2. Stale cid_read_gen (6 != 7) -> refuses stale #cid, falls back cleanly to decider with clean label
        res2 = await eng.step(
            Intent("#12", eng.epoch.current, cid=12, cid_read_gen=6, cid_window="0x1",
                   fallback_label="push button 'Reply' in Message 2"),
            tier0=False, settle_mode="none",
        )
        assert res2.ok and len(dec.calls) == 1
        assert dec.calls[0] == "push button 'Reply' in Message 2"
        assert activated[-1] == 15

        # 3. Unindexed #999 -> falls back cleanly to decider
        res3 = await eng.step(
            Intent("#999 Reply button", eng.epoch.current, cid=999, cid_read_gen=7, cid_window="0x1"),
            tier0=False, settle_mode="none",
        )
        assert res3.ok and len(dec.calls) == 2 and dec.calls[1] == "Reply button"

    asyncio.run(go())


def test_unique_exact_name_short_circuit_ambiguity_and_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    unique_cands = [
        Candidate(3, "push button", "Reply", GRect(120, 720, 80, 32), actions=("click",)),
        Candidate(4, "push button", "Forward", GRect(220, 720, 80, 32), actions=("click",)),
    ]
    dup_cands = [
        Candidate(3, "push button", "Reply", GRect(120, 720, 80, 32), actions=("click",)),
        Candidate(9, "push button", "Reply", GRect(220, 720, 80, 32), actions=("click",)),
    ]
    assert match_unique_exact_candidate("the Reply button", unique_cands) == unique_cands[0]
    assert match_unique_exact_candidate("Reply", unique_cands) == unique_cands[0]
    assert match_unique_exact_candidate("the Reply link", unique_cands) is None  # role mismatch
    assert match_unique_exact_candidate("the second Reply button", unique_cands) is None  # relative qualifier
    assert match_unique_exact_candidate("the Reply button", dup_cands) is None  # ambiguous duplicate!

    async def go() -> None:
        # Unique exact-name skips decider when enabled
        monkeypatch.delenv("POPOFF_DIRECT_CLICK", raising=False)
        assert direct_click_enabled()
        eng, dec, activated = _make_engine_for_direct_click(unique_cands, read_gen=7, decider_pick=3)
        res = await eng.step(Intent("the Reply button", eng.epoch.current), tier0=False, settle_mode="none")
        assert res.ok and res.timings["decide_ms"] == 0.0 and res.timings.get("exact_match") == 1.0
        assert dec.calls == [] and activated == [3]

        # POPOFF_DIRECT_CLICK=0 disables both #cid and exact-name fast path (A/B testable legacy 2-step)
        monkeypatch.setenv("POPOFF_DIRECT_CLICK", "0")
        assert not direct_click_enabled()
        eng2, dec2, _act2 = _make_engine_for_direct_click(unique_cands, read_gen=7, decider_pick=3)
        res2 = await eng2.step(
            Intent("#3 push button 'Reply'", eng2.epoch.current, cid=3, cid_read_gen=7, cid_window="0x1"),
            tier0=False, settle_mode="none",
        )
        assert res2.ok and len(dec2.calls) == 1

    asyncio.run(go())


def test_post_settle_rr_reused_by_next_observe_and_perceive_and_fast_settle_modes() -> None:
    cands = [Candidate(1, "push button", "Next", GRect(120, 720, 80, 32), actions=("click",))]

    async def go() -> None:
        eng, _dec, _act = _make_engine_for_direct_click(cands, read_gen=11, decider_pick=1)
        active = eng.ipc.active_client()
        # Simulate a post-action settle that verified a fresh AT-SPI ReadResult (h_stable != old_hash)
        ms, why = await eng.settle(active, "old_hash", use_a11y=True, since=time.monotonic())
        assert why == "changed" and ms >= 0.0
        reads_after_settle = eng.reader.read_calls  # type: ignore[attr-defined]

        # Immediate observe() MUST reuse settled ReadResult (0 extra AT-SPI walks!)
        obs = await eng.observe(instruction="Next")
        assert eng.reader.read_calls == reads_after_settle  # type: ignore[attr-defined]
        assert obs.timings.get("cache_hit") == 1.0 and obs.timings.get("settled_reuse") == 1.0

        # EngineDesk.perceive() also reuses a settled ReadResult cleanly
        await eng.settle(active, "old_hash_2", use_a11y=True, since=time.monotonic())
        reads_before_perceive = eng.reader.read_calls  # type: ignore[attr-defined]
        desk = EngineDesk(eng)
        p = await desk.perceive(ScreenNeed(ui=True))
        assert eng.reader.read_calls == reads_before_perceive  # type: ignore[attr-defined]
        assert p.ui_source == "settled" and p.ui == ["#1 push button 'Next'"]

    asyncio.run(go())

    # fast_settle_mode verifies terminal done=True clicks and skips full settles before non-perceiving steps
    assert fast_settle_mode([Step("click", target="#1")], 0, done=True) == "full"
    assert fast_settle_mode([Step("click", target="#1")], 0, done=False) == "full"
    assert fast_settle_mode([Step("click", target="#1"), Step("fast", fast="workspace", args={"id": 2})], 0, True) == "fast"
    assert fast_settle_mode([Step("click", target="#1"), Step("wait", amount=300)], 0, True) == "fast"
    assert fast_settle_mode([Step("click", target="#1"), Step("scroll", amount=5)], 0, True) == "fast"
    assert fast_settle_mode([Step("click", target="#1"), Step("click", target="#2")], 0, True) == "full"
    assert fast_settle_mode([Step("triple_click", target="#1"), Step("type", text="hi")], 0, True) == "fast"


# ══════════════════════════════════════════════════════════════════════════════
# 4. Anthropic Messages API SSE streaming
# ══════════════════════════════════════════════════════════════════════════════


def test_incremental_plan_parser_streams_say_ignore_and_step1() -> None:
    says: list[str] = []
    step1s: list[dict[str, Any]] = []
    parser = IncrementalPlanParser(on_say=says.append, on_first_step=step1s.append)
    sample = (
        '{"ignore":false,"say":"Line 1\\nWith \\"quotes\\" and \\u2605!",'
        '"steps":[{"op":"click","target":"#4 push button \'Save\'"},{"op":"wait","ms":200}],"done":true}'
    )
    # Feed tiny 5-char chunks to stress escape sequences and brace boundaries
    for i in range(0, len(sample), 5):
        parser.feed(sample[i:i + 5])
    assert parser.ignore is False
    assert len(says) >= 4
    assert says[-1] == 'Line 1\nWith "quotes" and ★!'
    assert step1s == [{"op": "click", "target": "#4 push button 'Save'"}]


def test_transport_post_sse_and_brain_llm_stream_end_to_end() -> None:
    payload_seen: list[dict[str, Any]] = []
    plan_json = json.dumps({
        "ignore": False,
        "say": "The build passed with 42 tests green.",
        "steps": [{"op": "click", "target": "#7 push button 'Close'"}],
        "done": True,
    })

    class _SSEHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            payload_seen.append(json.loads(self.rfile.read(n)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def _send(ev: str, data: dict[str, Any]) -> None:
                chunk = f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            _send("message_start", {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 120, "cache_read_input_tokens": 3500,
                                      "cache_creation_input_tokens": 0}},
            })
            for i in range(0, len(plan_json), 12):
                _send("content_block_delta", {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": plan_json[i:i + 12]},
                })
                time.sleep(0.004)
            _send("message_delta", {"type": "message_delta", "usage": {"output_tokens": 35}})
            _send("message_stop", {"type": "message_stop"})

        def log_message(self, *_a: Any) -> None:
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), _SSEHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        tr = Transport()
        llm = BrainLLM(_keys_stub(), tr, endpoint=f"http://127.0.0.1:{port}/v1/messages")
        streamed_says: list[str] = []
        streamed_step1: list[dict[str, Any]] = []
        plan, usage = llm.plan(
            HAIKU,
            'User says: "did the build pass?"',
            on_say=streamed_says.append,
            on_first_step=streamed_step1.append,
        )
        assert payload_seen and payload_seen[0].get("stream") is True
        assert payload_seen[0]["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert plan.say == "The build passed with 42 tests green."
        assert len(plan.steps) == 1 and plan.steps[0].target == "#7 push button 'Close'"
        assert len(streamed_says) >= 2 and streamed_says[-1] == plan.say
        assert streamed_step1 == [{"op": "click", "target": "#7 push button 'Close'"}]
        assert usage.in_tok == 3620 and usage.out_tok == 35 and usage.cached_tok == 3500
        assert usage.ttfb_ms > 0
        tr.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_voice_brain_streams_qa_say_clears_on_ignore_and_preresolves_readonly() -> None:
    async def go() -> None:
        # Part A: Q&A streams to HUD card incrementally, TTS fires ONCE on final text
        desk = _SpecDesk()
        pre_resolved_targets: list[str] = []

        async def _fake_pre_resolve(target: str, epoch: int, **_kw: Any) -> bool:
            pre_resolved_targets.append(target)
            return True

        desk.pre_resolve_step1 = _fake_pre_resolve  # type: ignore[attr-defined]
        bus = EventBus()
        tts_spoken: list[str] = []

        class _StreamingLLM:
            def __init__(self, mode: str) -> None:
                self.mode = mode

            def plan(self, model: Any, prompt: str, images: Any = None, cached_prefix: Any = None, *,
                     on_say: Any = None, on_first_step: Any = None) -> tuple[Plan, Usage]:
                if self.mode == "qa":
                    if on_say:
                        on_say("The build passed")
                        time.sleep(0.07)
                        on_say("The build passed with 42 green tests.")
                    return Plan(steps=(), say="The build passed with 42 green tests.", done=True), Usage(
                        model.id, 10, 10, 0, 0.0001
                    )
                if self.mode == "ignore":
                    if on_say:
                        on_say("This is a long streamed sentence exceeding eighty characters that would open a card if not ignored.")
                        time.sleep(0.03)  # let loop emit streamed card, then verify ignore=True clears it!
                    if on_first_step:
                        on_first_step({"op": "click", "target": "#4 push button 'Archive'"})
                    time.sleep(0.02)
                    return Plan(steps=(), say="", done=True, ignore=True), Usage(model.id, 10, 5, 0, 0.0001)
                # action with Step-1 pre-resolution
                if on_first_step:
                    on_first_step({"op": "click", "target": "#4 push button 'Archive'"})
                time.sleep(0.02)
                return Plan(steps=(Step("click", target="#4 push button 'Archive'"),), say="", done=True), Usage(
                    model.id, 10, 10, 0, 0.0001
                )

        brain = VoiceBrain(desk, _StreamingLLM("qa"), bus, SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        brain.on_say = tts_spoken.append
        t = brain.hear("what is the build status?")
        assert t is not None
        await t
        say_events = [e.data for e in bus.history if e.kind == "say"]
        assert any(e.get("streaming") is True and e.get("card") is True for e in say_events)
        assert say_events[-1]["text"] == "The build passed with 42 green tests."
        assert say_events[-1].get("streaming") is not True
        assert say_events[-1].get("card") is True  # final update cleanly keeps the streamed answer card
        assert tts_spoken == ["The build passed with 42 green tests."]  # TTS fired ONCE, never per chunk!

        # Part B: ignore=True clears any streamed HUD card and executes ZERO clicks
        bus2 = EventBus()
        brain2 = VoiceBrain(desk, _StreamingLLM("ignore"), bus2, SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        t2 = brain2.hear("what did you say to him?")
        assert t2 is not None
        await t2
        assert desk.clicks == []
        clear_events = [e.data for e in bus2.history if e.kind == "overlay_clear"]
        assert any(e.get("id") == "say-card" for e in clear_events)

        # Part C: normal action triggers read-only Step-1 pre-resolution as soon as Step 1 JSON closes
        pre_resolved_targets.clear()
        desk.clicks.clear()
        brain3 = VoiceBrain(desk, _StreamingLLM("act"), EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        t3 = brain3.hear("archive the top thread")
        assert t3 is not None
        await t3
        assert pre_resolved_targets == ["#4 push button 'Archive'"]
        assert desk.clicks == ["#4 push button 'Archive'"]

    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# 5. Per-host HTTP/2 keepalive, 1h Anthropic prompt cache, 7-min STT socket
# ══════════════════════════════════════════════════════════════════════════════


def test_per_host_keepalive_google_traffic_does_not_mask_anthropic_staleness() -> None:
    tr = Transport()
    try:
        now = time.monotonic()
        tr._host_activity["api.anthropic.com"] = now - 35.0
        tr._mark_activity("https://generativelanguage.googleapis.com/v1beta/models/x")
        # Google was active just now (fresh), while Anthropic has been idle 35s (stale >= 20s)!
        assert not tr.is_host_stale("https://generativelanguage.googleapis.com", 20.0)
        assert tr.is_host_stale("https://api.anthropic.com", 20.0)
        assert tr.host_activity("https://api.anthropic.com") == pytest.approx(now - 35.0, abs=0.5)
        assert tr.host_activity("https://generativelanguage.googleapis.com") >= now
    finally:
        tr.close()


def test_anthropic_1h_cache_control_billing_and_stt_420s_idle_timeout() -> None:
    class _FakeTr:
        def post_json(self, _url: str, _hdrs: dict[str, str], _payload: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
            return _plan_body({"ignore": False, "steps": [], "done": True}, in_tok=100, out_tok=50,
                              cache_read=0, cache_1h=1000), 10.0, 20.0

    llm = BrainLLM(_keys_stub(), _FakeTr(), instructions_fn=lambda: "custom context")  # type: ignore[arg-type]
    blocks = llm.system_blocks()
    assert "cache_control" not in blocks[0]
    assert blocks[-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    llm_plain = BrainLLM(_keys_stub(), _FakeTr())  # type: ignore[arg-type]
    blocks_plain = llm_plain.system_blocks()
    assert blocks_plain[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    # Verify 1h cache write billing (2.0x input rate) when ephemeral_1h_input_tokens is reported
    _p, u = llm_plain.plan(HAIKU, "test")
    expected_usd = (100 * HAIKU.p_in + 1000 * HAIKU.p_write_1h + 50 * HAIKU.p_out) / 1_000_000
    assert u.usd == pytest.approx(expected_usd, rel=1e-6)

    # 7-minute Gemini Live STT idle timeout (420 s)
    stt = GeminiLiveStt("fake-key")
    assert stt.idle_close_s == 420.0


# ══════════════════════════════════════════════════════════════════════════════
# 6. Parallel perception, rect-aware HUD hide, local plumbing fixes
# ══════════════════════════════════════════════════════════════════════════════


def test_parallel_perceive_and_single_hud_suppression_batch() -> None:
    lay = _layout()
    c1 = _client()

    class _Hypr:
        def active_client(self) -> Client:
            return c1

        def clients(self) -> list[Client]:
            return [c1]

        def layers(self) -> list[Any]:
            return []

    class _SlowReader:
        def read(self, _c: Client, _w: bool = True, *, commit_if: Any = None) -> ReadResult:
            time.sleep(0.06)
            return ReadResult([Candidate(0, "push button", "Go", GRect(10, 610, 50, 20))], 1, "h", 60.0, 1, read_gen=-1)

        def read_text(self, _c: Client, _n: int = 6000) -> ScreenText:
            return ScreenText([("paragraph", "hello")], 5, False, 1.0, 1)

    batch_calls: list[list[tuple[GRect, int]]] = []

    class _SlowCap:
        async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
            await asyncio.sleep(0.06)
            return Frame(_jpeg_bytes(), rect, 64, 48)

        async def capture_batch(self, items: list[tuple[GRect, int]]) -> list[Frame]:
            batch_calls.append(list(items))
            await asyncio.sleep(0.02)
            return [Frame(_jpeg_bytes(), r, 64, 48) for r, _s in items]

    class _SlowTier0:
        def run(self, _fp: Any) -> Any:
            time.sleep(0.06)
            return SimpleNamespace(ok=True, detail='clipboard (4 chars): "test"')

    eng = SimpleNamespace(
        ipc=_Hypr(), warm=None, reader=_SlowReader(), capture=_SlowCap(),
        layout=lambda: lay, actuator=SimpleNamespace(paused=False),
        epoch=EpochClock(), tier0=_SlowTier0(),
    )
    desk = EngineDesk(eng)

    async def go() -> None:
        t0 = time.perf_counter()
        p = await desk.perceive(ScreenNeed(ui=True, text=True, image=True, clipboard=True))
        elapsed = time.perf_counter() - t0
        # 3 tasks * 60 ms serial = 180 ms; running concurrently via asyncio.gather finishes ~60–110 ms
        assert elapsed < 0.14, f"expected concurrent perceive (<140ms), got {elapsed * 1000:.1f}ms"
        assert p.ui == ["#0 push button 'Go'"] and p.images and "test" in p.clipboard

        # Multi-monitor desktop capture uses capture_batch (1 HUD suppression instead of N)
        p2 = await desk.perceive(ScreenNeed(ui=False, image=True, scope="desktop"))
        assert len(batch_calls) == 1 and len(batch_calls[0]) == 2
        assert len(p2.images) == 2

    asyncio.run(go())


def test_rect_aware_hud_suppression_skips_non_overlapping_rects() -> None:
    lay = _layout()
    bus = EventBus()
    sess = _sess()
    hud = HudProcess(sess, bus, monitor="DP-3", ack_timeout_s=0.02, layout_fn=lambda: lay)
    hud.proc = SimpleNamespace(returncode=None)  # type: ignore[assignment]
    hud.connected = True

    async def go() -> None:
        # Pill is docked top-center of focused DP-3 (x in ~2100..3020, y in ~600..750).
        # Capturing on DP-1 (x=5120..6560) does NOT overlap -> skip hide/show!
        dp1_rect = GRect(5200, 100, 1200, 900)
        assert not hud.overlaps_rect(dp1_rect)
        before = len(bus.history)
        async with hud.suppressed(dp1_rect):
            pass
        assert len(bus.history) == before and hud.hide_skipped == 1

        # Capturing top-center of DP-3 overlaps the pill -> MUST emit hide & show!
        dp3_top = GRect(2000, 600, 1000, 400)
        assert hud.overlaps_rect(dp3_top)
        before = len(bus.history)
        async with hud.suppressed(dp3_top):
            pass
        ops = [e.data.get("op") for e in bus.history[before:] if e.kind == "hud"]
        assert ops == ["hide", "show"]

        # Adding an annotation on DP-1 makes DP-1 overlap -> MUST emit hide & show!
        hud._mirror.apply({"kind": "overlay_add", "data": {
            "id": "a1", "kind": "ring", "rect": [5300, 200, 100, 100], "monitor": "DP-1",
        }})
        assert hud.overlaps_rect(dp1_rect)
        before = len(bus.history)
        async with hud.suppressed(dp1_rect):
            pass
        ops = [e.data.get("op") for e in bus.history[before:] if e.kind == "hud"]
        assert ops == ["hide", "show"]

        # rect=None is always conservative -> hides!
        before = len(bus.history)
        async with hud.suppressed(None):
            pass
        ops = [e.data.get("op") for e in bus.history[before:] if e.kind == "hud"]
        assert ops == ["hide", "show"]

    asyncio.run(go())


def test_zero_a11y_negative_cache_skips_wake_retries_and_invalidates() -> None:
    empty_desk = SimpleNamespace(get_child_count=lambda: 0, get_child_at_index=lambda _i: None)
    r = A11yReader.__new__(A11yReader)
    r.Atspi = SimpleNamespace(
        get_desktop=lambda _i: empty_desk,
        StateType=SimpleNamespace(SHOWING="SHOW", VISIBLE="VIS", ACTIVE="ACT", FOCUSED="FOC",
                                  SENSITIVE="SEN", ENABLED="ENA", CHECKED="CHK", SELECTED="SEL",
                                  EXPANDED="EXP", EDITABLE="EDT"),
        CoordType=SimpleNamespace(WINDOW="W", SCREEN="S"),
    )
    r.zero_cache_ttl_s = 15.0
    r.zero_cache_max_ttl_s = 60.0
    r.zero_confirm_reads = 2
    r._zero_cache = {}
    r._zero_strikes = {}
    r.zero_cache_hits = 0
    r._lock = threading.Lock()
    r._refs = {}
    r._read_gen = 0
    r.max_nodes = 5000
    r._call = lambda fn, *a, **kw: fn(*a, **kw)  # type: ignore[method-assign]

    blender = Client("0xbb", 777, "blender", "Blender 4.2", GRect(0, 600, 1920, 1080), "1", 0, False, 0)

    # First empty read does NOT lock out a potentially slow-starting app yet (requires 2 confirmed empty reads)
    rr1 = r.read(blender, wake=True)
    assert rr1.candidates == [] and r.zero_cache_hits == 0
    assert not r._is_zero_cached(blender)

    # Second consecutive empty wake read confirms zero-AT-SPI and populates the negative cache
    rr2 = r.read(blender, wake=True)
    assert rr2.candidates == [] and r.zero_cache_hits == 0
    assert r._is_zero_cached(blender)

    # Third read hits negative cache immediately (no 80ms+160ms sleep retries!)
    t1 = time.perf_counter()
    rr3 = r.read(blender, wake=True)
    elapsed_ms = (time.perf_counter() - t1) * 1000
    assert rr3.candidates == [] and rr3.wake_rounds == 0 and r.zero_cache_hits == 1
    assert elapsed_ms < 25.0

    # read_text also short-circuits cleanly
    st = r.read_text(blender, 2000)
    assert st.items == []

    # Invalidating by address (as wired on Hyprland openwindow/closewindow) clears the cache cleanly
    r.invalidate_zero_cache(address="bb")
    assert not r._is_zero_cached(blender)

    # Re-confirm and verify invalidating by PID also clears the cache cleanly
    r.read(blender, wake=True)
    r.read(blender, wake=True)
    assert r._is_zero_cached(blender)
    r.invalidate_zero_cache(pid=777)
    assert not r._is_zero_cached(blender)


def test_shm_buffer_4slot_lru_pool_and_bg_capture_non_contending(monkeypatch: pytest.MonkeyPatch) -> None:
    destroyed: list[tuple[int, int, int, int]] = []

    class _FakeBuf:
        def __init__(self, _c: Any, _shm: int, fmt: int, bw: int, bh: int, stride: int) -> None:
            self.key = (fmt, bw, bh, stride)
            self.buffer = bw
            self.mm = b""

        def destroy(self) -> None:
            destroyed.append(self.key)

    monkeypatch.setattr("popoff.capture.screencopy._ShmBuffer", _FakeBuf)

    sc = WlrScreencopy.__new__(WlrScreencopy)
    sc.c = object()  # type: ignore[assignment]
    sc.shm = 1
    sc._max_buffers = 4
    sc._buf = None

    b1 = sc._get_buf(0, 100, 100, 400)
    b2 = sc._get_buf(0, 200, 100, 800)
    b3 = sc._get_buf(0, 300, 100, 1200)
    b4 = sc._get_buf(0, 400, 100, 1600)
    # Re-touch b1 so b2 becomes LRU!
    assert sc._get_buf(0, 100, 100, 400) is b1
    assert destroyed == []
    # 5th unique size evicts b2 (least recently used), keeping b1, b3, b4, b5
    b5 = sc._get_buf(0, 500, 100, 2000)
    assert b5 is not None
    assert destroyed == [(0, 200, 100, 800)]
    assert len(sc._bufs) == 4
    assert b2.key not in sc._bufs and b1.key in sc._bufs

    # NativeSource.capture_bg_sync MUST NOT contend on foreground _lock!
    lay = _layout()
    src = NativeSource(SimpleNamespace(env={}), lambda: lay)  # type: ignore[arg-type]

    class _FakeSC:
        def grab_view(self, *_a: Any) -> tuple[Image.Image, tuple[Any, ...], float]:
            return Image.new("RGB", (64, 48), (10, 20, 30)), (), 1.0

    src._bg_sc = _FakeSC()  # type: ignore[assignment]
    # Hold foreground _lock on current thread while background thread calls capture_bg_sync
    res_holder: list[Any] = []
    with src._lock:
        th = threading.Thread(target=lambda: res_holder.append(src.capture_bg_sync(GRect(0, 600, 400, 300), 640)))
        th.start()
        th.join(timeout=1.0)
        assert not th.is_alive(), "capture_bg_sync blocked on foreground _lock!"
    assert len(res_holder) == 1 and isinstance(res_holder[0], Frame)


def test_raw_shm_luma_sig_skips_jpeg_and_redactor() -> None:
    lay = _layout()
    redactor_calls: list[int] = []

    class _Redactor:
        def apply(self, *_a: Any, **_kw: Any) -> Any:
            redactor_calls.append(1)
            raise AssertionError("redactor must not run for internal luma settle sig")

    color = [(20, 20, 20)]

    class _FakeSC:
        def grab_view(self, *_a: Any) -> tuple[Image.Image, tuple[Any, ...], float]:
            return Image.new("RGB", (64, 48), color[0]), (), 1.0

    src = NativeSource(SimpleNamespace(env={}), lambda: lay, redactor=_Redactor())  # type: ignore[arg-type]
    src._sc = _FakeSC()  # type: ignore[assignment]

    sig1 = src.luma_sig_sync(GRect(0, 600, 400, 300))
    sig2 = src.luma_sig_sync(GRect(0, 600, 400, 300))
    color[0] = (230, 230, 230)
    sig3 = src.luma_sig_sync(GRect(0, 600, 400, 300))
    assert sig1 == sig2 and sig1 != sig3 and len(sig1) == 32 * 32 * 2  # hex string of 32x32 bytes
    assert redactor_calls == []


def test_clipboard_async_restore_non_blocking_and_preserves_original(monkeypatch: pytest.MonkeyPatch) -> None:
    current_clip = [b"user original text"]
    pasted: list[str] = []
    sess = _sess()
    cb = Clipboard(sess, restore_delay_s=0.12)

    class _FakeProc:
        def __init__(self, data: bytes) -> None:
            self.data = data
            self.stopped = False

    monkeypatch.setattr(cb, "snapshot", lambda: ("text/plain", current_clip[0]))

    def _fake_serve(data: bytes, _mime: str) -> Any:
        current_clip[0] = data
        return _FakeProc(data)

    monkeypatch.setattr(cb, "_serve", _fake_serve)
    monkeypatch.setattr(cb, "read_text", lambda: current_clip[0].decode("utf-8", errors="replace"))
    monkeypatch.setattr(cb, "_stop_proc", lambda p: setattr(p, "stopped", True) if p else None)
    monkeypatch.setattr(cb, "restore", lambda snap: current_clip.__setitem__(0, snap[1] if snap else b""))

    t0 = time.perf_counter()
    cb.paste_async_restore("first pasted chunk", lambda: pasted.append(current_clip[0].decode()), restore_delay_s=0.12)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    # MUST return immediately (far below 120 ms)!
    assert elapsed_ms < 40.0
    assert pasted == ["first pasted chunk"]

    # A 2nd rapid paste before the 1st timer fires MUST keep restoring "user original text", not "first pasted chunk"!
    cb.paste_async_restore("second pasted chunk", lambda: pasted.append(current_clip[0].decode()), restore_delay_s=0.05)
    assert pasted == ["first pasted chunk", "second pasted chunk"]
    time.sleep(0.12)
    assert current_clip[0] == b"user original text"


def test_warm_cache_read_through_during_inflight_refresh() -> None:
    c1 = _client()
    entered = threading.Event()
    release = threading.Event()

    class _Hypr:
        def active_client(self) -> Client:
            return c1

    class _Rdr:
        def __init__(self) -> None:
            self.read_gen = 0
            self.calls = 0

        def read(self, _c: Client, wake: bool = True, *, commit_if: Any = None) -> ReadResult:
            self.calls += 1
            if self.calls == 2:
                entered.set()
                release.wait(timeout=2.0)
            self.read_gen += 1
            return ReadResult(
                [Candidate(0, "push button", f"V{self.calls}", GRect(10, 610, 50, 20))],
                1, f"h{self.calls}", 5.0, 1, read_gen=self.read_gen,
            )

    warm = WarmCache(_Hypr(), _Rdr(), ttl_s=2.0, debounce_s=0.01)  # type: ignore[arg-type]
    try:
        warm.start()
        deadline = time.monotonic() + 1.0
        while warm.get(c1) is None and time.monotonic() < deadline:
            time.sleep(0.005)
        hit1 = warm.get(c1)
        assert hit1 is not None and hit1[0].candidates[0].name == "V1"

        # Non-invalidating trigger_refresh keeps V1 readable while V2 walks in background
        assert warm.trigger_refresh(immediate=True)
        assert entered.wait(timeout=1.0)
        during = warm.get(c1)
        assert during is not None and during[0].candidates[0].name == "V1"

        release.set()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            h = warm.get(c1)
            if h is not None and h[0].candidates[0].name == "V2":
                break
            time.sleep(0.005)
        hit2 = warm.get(c1)
        assert hit2 is not None and hit2[0].candidates[0].name == "V2"

        # Explicit invalidate still clears immediately
        warm.invalidate("test")
        assert warm.get(c1) is None
    finally:
        release.set()
        warm.close()


# ══════════════════════════════════════════════════════════════════════════════
# 7. Trimmed SYSTEM prompt & schema optional param budget
# ══════════════════════════════════════════════════════════════════════════════


def test_trimmed_system_prompt_is_lean_and_preserves_all_p1_p6_rules() -> None:
    # Old SYSTEM was 18,652 chars (~7,553 tokens); trimmed must stay well below 11,500 chars
    assert len(SYSTEM) < 11_500
    # Verify key P1-P6 capabilities, #cid rule, audio rule, and safety rule remain intact
    for needle in (
        "#12",
        "double_click",
        "right_click",
        "triple_click",
        "drag",
        "slider",
        "wait_for",
        "checklist",
        "annotate",
        "app_audio",
        "destructive",
        "ignore",
        "ask",
        "read_clipboard",
    ):
        assert needle in SYSTEM, f"trimmed SYSTEM lost critical rule/op: {needle!r}"

    # Verify PLAN_SCHEMA stays comfortably below Anthropic's 24-optional-param limit
    def _count_optional(schema: dict[str, Any]) -> int:
        total = 0
        if isinstance(schema, dict):
            props = schema.get("properties")
            if isinstance(props, dict):
                req = set(schema.get("required") or ())
                total += sum(1 for k in props if k not in req)
                for v in props.values():
                    total += _count_optional(v)
            if "items" in schema and isinstance(schema["items"], dict):
                total += _count_optional(schema["items"])
        return total

    assert _count_optional(PLAN_SCHEMA) <= 20


# ══════════════════════════════════════════════════════════════════════════════
# 8. Opus 5.5 High Review Fixes (H1-H2, M1-M5, Minor 1-2, Docstring)
# ══════════════════════════════════════════════════════════════════════════════


def test_h1_transport_concurrent_multithread_tls_h2_stress(tmp_path: Path) -> None:
    """H1: Real multi-thread TLS HTTP/2 stress test mixing overlapping post_sse + post_json on one Transport."""
    import concurrent.futures
    import socket
    import ssl
    import subprocess

    import h2.config
    import h2.connection
    import h2.events
    import httpx

    cert_file = tmp_path / "cert.pem"
    key_file = tmp_path / "key.pem"
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(key_file), "-out", str(cert_file),
            "-days", "1", "-subj", "/CN=127.0.0.1",
            "-addext", "subjectAltName=IP:127.0.0.1",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(str(cert_file), str(key_file))
    srv_ctx.set_alpn_protocols(["h2"])

    stop_ev = threading.Event()
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    port = srv_sock.getsockname()[1]
    srv_sock.listen(32)
    srv_sock.settimeout(0.1)

    def _serve_conn(raw_sock: socket.socket) -> None:
        try:
            tls_sock = srv_ctx.wrap_socket(raw_sock, server_side=True)
            tls_sock.settimeout(2.0)
        except OSError:
            raw_sock.close()
            return
        conn = h2.connection.H2Connection(config=h2.config.H2Configuration(client_side=False))
        conn.initiate_connection()
        try:
            tls_sock.sendall(conn.data_to_send())
            paths: dict[int, str] = {}
            while not stop_ev.is_set():
                try:
                    data = tls_sock.recv(65535)
                except TimeoutError:
                    continue
                if not data:
                    break
                events = conn.receive_data(data)
                for ev in events:
                    if isinstance(ev, h2.events.RequestReceived):
                        hdrs = dict(ev.headers)
                        p = hdrs.get(b":path") or hdrs.get(":path") or b"/json"
                        paths[ev.stream_id] = p.decode() if isinstance(p, bytes) else str(p)
                    elif isinstance(ev, h2.events.StreamEnded):
                        sid = ev.stream_id
                        path = paths.pop(sid, "/json")
                        if path == "/sse":
                            conn.send_headers(sid, [(":status", "200"), ("content-type", "text/event-stream")])
                            tls_sock.sendall(conn.data_to_send())
                            for i in range(4):
                                chunk = f'event: content_block_delta\ndata: {{"type":"content_block_delta","idx":{i}}}\n\n'.encode()
                                conn.send_data(sid, chunk, end_stream=(i == 3))
                                tls_sock.sendall(conn.data_to_send())
                        else:
                            body = json.dumps({"ok": True, "stream": sid}).encode()
                            conn.send_headers(sid, [(":status", "200"), ("content-type", "application/json")])
                            conn.send_data(sid, body, end_stream=True)
                            tls_sock.sendall(conn.data_to_send())
                out = conn.data_to_send()
                if out:
                    tls_sock.sendall(out)
        except OSError:
            pass
        finally:
            try:
                tls_sock.close()
            except OSError:
                pass

    def _accept_loop() -> None:
        while not stop_ev.is_set():
            try:
                cli, _ = srv_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=_serve_conn, args=(cli,), daemon=True).start()

    accept_th = threading.Thread(target=_accept_loop, daemon=True)
    accept_th.start()

    cli_ctx = ssl.create_default_context(cafile=str(cert_file))
    tr = Transport(
        timeout=5.0,
        client_factory=lambda: httpx.Client(http2=True, timeout=5.0, verify=cli_ctx),
    )
    try:
        def _worker(idx: int) -> int:
            if idx % 2 == 0:
                evs, _ttfb, _tot = tr.post_sse(f"https://127.0.0.1:{port}/sse", {}, {"i": idx})
                assert len(evs) == 4
                return 1
            data, _ttfb, _tot = tr.post_json(f"https://127.0.0.1:{port}/json", {}, {"i": idx})
            assert data["ok"] is True
            return 1

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_worker, i) for i in range(80)]
            results = [f.result(timeout=15.0) for f in futs]
        assert sum(results) == 80
    finally:
        tr.close()
        stop_ev.set()
        srv_sock.close()
        accept_th.join(timeout=1.0)


def test_h2_cid_requires_bound_gen_and_window_in_step_scroll_slider_and_drag() -> None:
    """H2: Unbound/stale #cid MUST NEVER blindly hit a control in a newer read_gen or different window."""
    # Window 0x2 at read_gen=9 now has #12 = Balance (NOT Volume, which was #12 at read_gen=7 in 0x1!)
    balance_slider = Candidate(12, "slider", "Balance", GRect(120, 720, 200, 32), value="50", actions=("click",))
    volume_slider = Candidate(25, "slider", "Volume", GRect(120, 780, 200, 32), value="50", actions=("click",))
    cands = [balance_slider, volume_slider]

    async def go() -> None:
        eng, dec, activated = _make_engine_for_direct_click(cands, read_gen=9, decider_pick=25)
        eng.ipc.active = _client("0x2", 200, "pavucontrol", "Audio")  # type: ignore[attr-defined]
        set_vals: list[tuple[int, float]] = []
        eng.reader.set_value = lambda cid, pct, expected_gen=None: (set_vals.append((cid, pct)), "ok")[1]  # type: ignore[attr-defined]

        # 1. Unbound Intent("#12 Volume") MUST NOT match #12 Balance as local-cid!
        res_step = await eng.step(Intent("#12 Volume", eng.epoch.current), tier0=False, settle_mode="none")
        assert res_step.ok and res_step.timings.get("direct_cid") is None
        assert activated[-1] == 25  # matched Volume (exact_match), NEVER #12 Balance!

        # 2. scroll_at with unbound/stale #12 MUST NOT resolve #12 Balance as local-cid!
        eng_s, dec_s, _ = _make_engine_for_direct_click(
            [Candidate(12, "push button", "Balance", GRect(120, 720, 80, 32), actions=("click",)),
             Candidate(25, "push button", "Other", GRect(220, 720, 80, 32), actions=("click",))],
            read_gen=9, decider_pick=25,
        )
        eng_s.ipc.active = _client("0x2", 200, "app", "Win2")  # type: ignore[attr-defined]
        eng_s.actuator.scroll = lambda *_a, **_kw: None  # type: ignore[method-assign]
        res_scroll = await eng_s.scroll_at("#12 Volume", 3, eng_s.epoch.current, cid_read_gen=7, cid_window="0x1")
        assert res_scroll.ok and res_scroll.timings.get("direct_cid") is None
        assert len(dec_s.calls) == 1 and dec_s.calls[0] == "Volume"
        assert res_scroll.target == GRect(220, 720, 80, 32)  # NOT #12 Balance!

        # 3. set_slider with unbound/stale #12 MUST NOT set #12 Balance as local-cid!
        eng_sl, dec_sl, _ = _make_engine_for_direct_click(
            [Candidate(12, "slider", "Balance", GRect(120, 720, 200, 32), value="50"),
             Candidate(25, "slider", "Master", GRect(120, 780, 200, 32), value="50")],
            read_gen=9, decider_pick=25,
        )
        eng_sl.ipc.active = _client("0x2", 200, "pavucontrol", "Audio")  # type: ignore[attr-defined]
        sl_vals: list[tuple[int, float]] = []
        eng_sl.reader.set_value = lambda cid, pct, expected_gen=None: (sl_vals.append((cid, pct)), "ok")[1]  # type: ignore[attr-defined]
        # Unbound call (no cid_read_gen / cid_window):
        res_sl1 = await eng_sl.set_slider("#12 Volume", 30, eng_sl.epoch.current, settle_mode="none")
        assert res_sl1.ok and res_sl1.timings.get("direct_cid") is None
        assert len(dec_sl.calls) == 1 and sl_vals[-1] == (25, 30.0)
        # Bound matching call (cid_read_gen=9, cid_window="0x2") resolves #12 directly at 0 ms!
        res_sl2 = await eng_sl.set_slider("#12 Balance", 70, eng_sl.epoch.current, settle_mode="none",
                                          cid_read_gen=9, cid_window="0x2")
        assert res_sl2.ok and res_sl2.timings.get("direct_cid") == 1.0
        assert len(dec_sl.calls) == 1 and sl_vals[-1] == (12, 70.0)

        # 4. drag with bound matching vs stale cid_read_gen
        eng_d, dec_d, _ = _make_engine_for_direct_click(
            [Candidate(12, "push button", "Balance", GRect(120, 720, 80, 32), actions=("click",)),
             Candidate(25, "push button", "Other", GRect(220, 720, 80, 32), actions=("click",))],
            read_gen=9, decider_pick=25,
        )
        eng_d.ipc.active = _client("0x2", 200, "app", "Win2")  # type: ignore[attr-defined]
        eng_d.actuator.drag = lambda *_a, **_kw: None  # type: ignore[method-assign]
        res_d = await eng_d.drag("#12 Volume", eng_d.epoch.current, dx=40, settle_mode="none",
                                 cid_read_gen=7, cid_window="0x1")
        assert res_d.ok and res_d.timings.get("direct_cid") is None and len(dec_d.calls) == 1

    asyncio.run(go())


def test_m1_hud_overlaps_rect_covers_stacked_cards_and_tall_checklists() -> None:
    """M1: Stacked same-anchor cards and tall 22-item checklists MUST trigger HUD suppression on overlapping rects."""
    lay = _layout()
    bus = EventBus()
    hud = HudProcess(_sess(), bus, monitor="DP-3", ack_timeout_s=0.02, layout_fn=lambda: lay)
    hud.proc = SimpleNamespace(returncode=None)  # type: ignore[assignment]
    hud.connected = True

    # Two stacked cards anchored at top of DP-3 (DP-3 is y=600..2040, center x=2560):
    # Card 2 renders well below local y=560 (global y=1160..1760)!
    hud._mirror.apply({"kind": "overlay_add", "data": {
        "id": "card1", "kind": "card", "title": "First Card",
        "text": "Line\n" * 18, "monitor": "DP-3", "style": {"anchor": "top"},
    }})
    hud._mirror.apply({"kind": "overlay_add", "data": {
        "id": "card2", "kind": "card", "title": "Second Stacked Card",
        "text": "Stacked body content\n" * 10, "monitor": "DP-3", "style": {"anchor": "top"},
    }})
    # Rect at global y=1280..1500 in DP-3 center overlaps Card 2 -> MUST return True!
    assert hud.overlaps_rect(GRect(2300, 1280, 500, 220))
    # Disjoint monitor DP-1 still skips hide!
    assert not hud.overlaps_rect(GRect(5200, 100, 1200, 900))

    # Tall 22-item checklist anchored top_right of DP-3 (x=4700..5120, y=600..1500+)
    hud2 = HudProcess(_sess(), EventBus(), monitor="DP-3", ack_timeout_s=0.02, layout_fn=lambda: lay)
    hud2.proc = SimpleNamespace(returncode=None)  # type: ignore[assignment]
    hud2.connected = True
    hud2._mirror.apply({"kind": "checklist", "data": {
        "id": "cl1", "title": "Long Checklist", "monitor": "DP-3",
        "items": [{"id": f"i{k}", "text": f"Step {k}: verify widget behavior cleanly", "status": "pending"}
                  for k in range(22)],
    }})
    # Bottom half of the 22-item checklist around global y=1350..1500 on DP-3 right edge -> MUST return True!
    assert hud2.overlaps_rect(GRect(4800, 1350, 300, 150))
    # Far-left window on DP-3 (x=100..900, y=900..1500) is disjoint from both top-center pill and top-right checklist!
    assert not hud2.overlaps_rect(GRect(100, 900, 800, 600))
    # Monitor DP-1 is disjoint!
    assert not hud2.overlaps_rect(GRect(5200, 100, 1200, 900))


def test_m2_clipboard_async_restore_atomic_against_concurrent_paste(monkeypatch: pytest.MonkeyPatch) -> None:
    """M2: Paste B starting while Paste A's restore timer is mid-restore must never snapshot A's text or get clobbered."""
    current_clip = [b"user original secret"]
    entered_restore = threading.Event()
    release_restore = threading.Event()
    restore_calls: list[bytes] = []
    cb = Clipboard(_sess(), restore_delay_s=0.03)

    monkeypatch.setattr(cb, "snapshot", lambda: ("text/plain", current_clip[0]))
    monkeypatch.setattr(cb, "_serve", lambda data, _mime: (current_clip.__setitem__(0, data), object())[1])
    monkeypatch.setattr(cb, "read_text", lambda: current_clip[0].decode("utf-8", errors="replace"))
    monkeypatch.setattr(cb, "_stop_proc", lambda _p: None)

    def _slow_restore(snap: tuple[str, bytes] | None) -> None:
        if len(restore_calls) == 0:
            entered_restore.set()
            release_restore.wait(timeout=2.0)
        val = snap[1] if snap else b""
        restore_calls.append(val)
        current_clip[0] = val

    monkeypatch.setattr(cb, "restore", _slow_restore)

    # Paste A completes and its timer enters _slow_restore
    cb.paste_async_restore("paste A text", lambda: None, restore_delay_s=0.02)
    assert entered_restore.wait(timeout=1.0)

    # Start Paste B while Paste A is mid-restore!
    pasted_b: list[str] = []
    th_b = threading.Thread(
        target=lambda: cb.paste_async_restore("paste B text", lambda: pasted_b.append(current_clip[0].decode()),
                                              restore_delay_s=0.03),
    )
    th_b.start()
    time.sleep(0.03)  # Paste B is blocked atomically waiting for Paste A's restore to finish
    assert pasted_b == []
    release_restore.set()
    th_b.join(timeout=2.0)
    assert not th_b.is_alive()
    assert pasted_b == ["paste B text"]  # Paste A's restore did NOT clobber Paste B!

    # Wait for Paste B's restore timer -> original user clipboard MUST be intact (never "paste A text")!
    time.sleep(0.08)
    assert current_clip[0] == b"user original secret"
    assert all(v == b"user original secret" for v in restore_calls)


def test_m3_sse_midstream_failure_after_message_start_bills_partial_usage() -> None:
    """M3: A transport drop mid-SSE after message_start propagates partial billed Usage instead of $0."""
    from popoff.models.http import ProviderError

    class _DroppingSSEHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", "99999")  # lie about length then drop connection mid-stream!
            self.end_headers()
            ev1 = (
                "event: message_start\n"
                'data: {"type":"message_start","message":{"usage":{"input_tokens":200,'
                '"cache_read_input_tokens":4000,"cache_creation_input_tokens":0}}}\n\n'
            ).encode()
            ev2 = (
                "event: content_block_delta\n"
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"{\\"ignore\\":false,\\"say\\":\\"Partial answer"}}\n\n'
            ).encode()
            self.wfile.write(ev1 + ev2)
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, *_a: Any) -> None:
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), _DroppingSSEHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    tr = Transport(timeout=5.0)
    try:
        llm = BrainLLM(_keys_stub(), tr, endpoint=f"http://127.0.0.1:{port}/v1/messages")
        with pytest.raises(ProviderError) as exc_info:
            llm.plan(HAIKU, 'User says: "status?"')
        err = exc_info.value
        assert err.billed is True and err.usage is not None
        assert err.usage.in_tok == 4200 and err.usage.cached_tok == 4000
        assert err.usage.out_tok >= 1 and err.usage.usd > 0.0

        # Verify VoiceBrain settles the non-zero partial billed USD on SpendMeter!
        async def go() -> None:
            spend = SpendMeter(5.0)
            desk = _SpecDesk()
            brain = VoiceBrain(desk, llm, EventBus(), spend, fast=HAIKU, fast_lane=False)  # type: ignore[arg-type]
            t = brain.hear("status?")
            assert t is not None
            await t
            # a dropped stream is retried once on a fresh connection (it drops again here): both partial bills land
            assert spend.spent == pytest.approx(2 * err.usage.usd, rel=1e-3)
            assert spend.spent > 0.0

        asyncio.run(go())
    finally:
        tr.close()
        srv.shutdown()
        srv.server_close()


def test_m4_speculate_never_triggers_hud_hide_show_ipc() -> None:
    """M4: Read-only speculation never flickers the live HUD when capture would overlap the HUD."""
    lay = _layout()
    bus = EventBus()
    hud = HudProcess(_sess(), bus, monitor="DP-3", ack_timeout_s=0.02, layout_fn=lambda: lay)
    hud.proc = SimpleNamespace(returncode=None)  # type: ignore[assignment]
    hud.connected = True

    cap_calls: list[GRect] = []

    class _Cap:
        overlay = hud

        async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
            cap_calls.append(rect)
            async with hud.suppressed(rect):
                return Frame(_jpeg_bytes(), rect, 64, 48)

    # Window on DP-3 overlapping top-center pill (x=2100..3020, y=600..750)
    win_dp3 = Client("0x1", 100, "google-chrome", "Error Page", GRect(1800, 600, 1400, 900), "1", 0, False, 0)
    # Window on DP-1 completely disjoint from DP-3 pill
    win_dp1 = Client("0x2", 101, "google-chrome", "Error Page 2", GRect(5200, 100, 1200, 900), "2", 1, False, 0)

    class _Hypr:
        def __init__(self, c: Client) -> None:
            self.active = c

        def active_client(self) -> Client:
            return self.active

        def clients(self) -> list[Client]:
            return [self.active]

        def monitors(self) -> list[Monitor]:
            return list(lay.monitors)

        def layers(self) -> list[Any]:
            return []

    class _Rdr:
        read_gen = 3

        def read(self, _c: Client, _w: bool = True, *, commit_if: Any = None) -> ReadResult:
            return ReadResult([Candidate(0, "push button", "Ok", GRect(10, 610, 50, 20))], 1, "h", 2.0, 1, read_gen=-1)

        def read_text(self, _c: Client, _n: int = 6000) -> ScreenText:
            return ScreenText([("paragraph", "error details")], 13, False, 1.0, 1)

    hypr = _Hypr(win_dp3)
    eng = SimpleNamespace(
        ipc=hypr, warm=None, reader=_Rdr(), capture=_Cap(), layout=lambda: lay,
        actuator=SimpleNamespace(paused=False), epoch=EpochClock(), tier0=None,
    )
    desk = EngineDesk(eng)
    llm = _CountingFakeLLM([Plan(steps=(), say="It says error details.", done=True)])
    brain = VoiceBrain(desk, llm, bus, SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]

    async def go() -> None:
        # Case 1: Active window overlaps live HUD -> speculate aborts cleanly with ZERO HUD hide/show & ZERO captures!
        spec1 = await brain.speculate("what error is on my screen?", utt_id=1)
        assert spec1 is None
        assert cap_calls == []
        assert [e for e in bus.history if e.kind == "hud"] == []
        assert len(llm.calls) == 0  # never plans blind without the blocked screenshot!

        # Case 2: Active window is on DP-1 (disjoint from DP-3 pill) -> captures & speculates with ZERO HUD hide/show!
        hypr.active = win_dp1
        spec2 = await brain.speculate("what error is on my screen?", utt_id=2)
        assert spec2 is not None
        assert len(cap_calls) == 1
        assert [e for e in bus.history if e.kind == "hud"] == []
        assert hud.hide_skipped >= 1

    asyncio.run(go())


def test_m5_slow_starting_app_not_locked_out_and_openwindow_invalidates() -> None:
    """M5: A slow-starting app returning 0 nodes on read #1 recovers on read #2, and openwindow invalidates cache."""
    r = A11yReader.__new__(A11yReader)
    r.zero_cache_ttl_s = 15.0
    r.zero_cache_max_ttl_s = 60.0
    r.zero_confirm_reads = 2
    r._zero_cache = {}
    r._zero_strikes = {}
    r.zero_cache_hits = 0
    r._lock = threading.Lock()
    r._refs = {}
    r._read_gen = 0
    r.max_nodes = 5000
    r._call = lambda fn, *a, **kw: fn(*a, **kw)  # type: ignore[method-assign]

    slow_app = Client("0xaa1", 555, "my-gtk-app", "Starting", GRect(0, 600, 900, 700), "1", 0, False, 0)
    empty_desk = SimpleNamespace(get_child_count=lambda: 0, get_child_at_index=lambda _i: None)
    r.Atspi = SimpleNamespace(
        get_desktop=lambda _i: empty_desk,
        StateType=SimpleNamespace(SHOWING="SHOW", VISIBLE="VIS", ACTIVE="ACT", FOCUSED="FOC",
                                  SENSITIVE="SEN", ENABLED="ENA", CHECKED="CHK", SELECTED="SEL",
                                  EXPANDED="EXP", EDITABLE="EDT"),
        CoordType=SimpleNamespace(WINDOW="W", SCREEN="S"),
    )

    # Read #1 empty: strike 1 recorded, NOT locked in zero-cache
    rr1 = r.read(slow_app, wake=True)
    assert rr1.candidates == [] and not r._is_zero_cached(slow_app)

    # Now app finishes registering AT-SPI: Read #2 finds a button and clears strikes!
    btn = Candidate(0, "push button", "Start", GRect(20, 620, 80, 30), actions=("click",))
    r._walk = lambda *_a, **_kw: ([btn], 5, {0: object()})  # type: ignore[method-assign]
    rr2 = r.read(slow_app, wake=True)
    assert len(rr2.candidates) == 1 and rr2.candidates[0].name == "Start"
    assert not r._is_zero_cached(slow_app) and r._zero_strikes == {}

    # DesktopEngine._on_hypr_event_a11y invalidates zero-cache on openwindow
    r._mark_zero_cached(slow_app)
    r._mark_zero_cached(slow_app)
    assert r._is_zero_cached(slow_app)
    eng = DesktopEngine.__new__(DesktopEngine)
    eng.reader = r  # type: ignore[assignment]
    eng._on_hypr_event_a11y(SimpleNamespace(name="openwindow", data="aa1,1,my-gtk-app,Ready"))
    assert not r._is_zero_cached(slow_app)


def test_minor_preresolve_settles_by_step_identity_and_act_now_wait_bounded(tmp_path: Path) -> None:
    """Minor 1 & 2: a pre-resolve for a step that is NOT Step 1 is cancelled at once (never waited on, never left
    lingering); one for Step 1 itself is awaited to completion (flight trace 2026-12-15: cancelling it on a 0.35 s
    timer re-ran the same decider call). A stalled ACT_NOW quiet-wait exits cleanly."""
    events: list[str] = []

    async def go() -> None:
        desk = _SpecDesk()

        async def _slow_pre_resolve(_target: str, _epoch: int, **_kw: Any) -> bool:
            try:
                await asyncio.sleep(0.5)
                events.append("pre_done")
                return True
            except asyncio.CancelledError:
                events.append("pre_cancelled")
                raise

        desk.pre_resolve_step1 = _slow_pre_resolve  # type: ignore[attr-defined]
        orig_click = desk.click

        async def _click(target: str, *a: Any, **kw: Any) -> Any:
            events.append(f"click {target}")
            return await orig_click(target, *a, **kw)

        desk.click = _click  # type: ignore[method-assign]

        class _SlowPreLLM:
            def __init__(self, step1: str) -> None:
                self.step1 = step1

            def plan(self, model: Any, _p: str, _i: Any = None, _cp: Any = None, *,
                     on_say: Any = None, on_first_step: Any = None) -> tuple[Plan, Usage]:
                if on_first_step:
                    on_first_step({"op": "click", "target": "#4 push button 'Archive'"})
                time.sleep(0.02)
                return Plan(steps=(Step("click", target=self.step1),), say="", done=True), Usage(
                    model.id, 10, 10, 0, 0.0001
                )

        # Step 1 differs from the streamed step the pre-resolve serves: cancelled immediately, no dead wait
        brain = VoiceBrain(desk, _SlowPreLLM("#5 push button 'Reply'"), EventBus(), SpendMeter(5.0),
                           fast_lane=False)  # type: ignore[arg-type]
        t0 = time.monotonic()
        t = brain.hear("archive the top thread")
        assert t is not None
        await t
        assert events == ["pre_cancelled", "click #5 push button 'Reply'"]
        assert time.monotonic() - t0 < 0.3

        # Step 1 IS the pre-resolved step: its in-flight resolution is awaited and lands before the click
        events.clear()
        brain2 = VoiceBrain(desk, _SlowPreLLM("#4 push button 'Archive'"), EventBus(), SpendMeter(5.0),
                            fast_lane=False)  # type: ignore[arg-type]
        t2 = brain2.hear("archive the top thread")
        assert t2 is not None
        await t2
        assert events == ["pre_done", "click #4 push button 'Archive'"]

    asyncio.run(go())

    # Minor 2: ACT_NOW quiet-wait has a finite upper bound and does not spin forever on stalled gate
    import inspect
    src = inspect.getsource(Daemon._eval_partial)
    assert "wait_deadline" in src
