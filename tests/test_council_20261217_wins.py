"""Behavior-guarding regression tests for runtime safety, latency, and
unit-test host-input isolation fixes.

Every test guards real runtime behavior with fakes only at external boundaries (libatspi,
model APIs, compositor IPC, STT WebSocket, PCM source) and fails if its fix is reverted.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.a11y.reader import A11yReader, ReadResult, ScreenText
from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.takeover import TakeoverWatch
from popoff.brain.brain import DeskContext, EngineDesk, Outcome, SpeculativePlan, Turn, VoiceBrain, Win
from popoff.brain.fastlane import match_direct_click
from popoff.brain.llm import HAIKU, SYSTEM, TERRA, BrainLLM
from popoff.brain.perceive import Perception, ScreenNeed, screen_need
from popoff.brain.plan import Plan, Step, needs_confirm
from popoff.brain.spend import SpendMeter
from popoff.brain.target_window import NOT_OPEN, TargetWindowRouter
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, Frame, GRect, Intent, Usage
from popoff.daemon import Daemon
from popoff.hypr.events import EventStream, HyprEvent
from popoff.hypr.layers import parse_layers
from popoff.models.creds import Secret
from popoff.voice.audio import PcmSource
from popoff.voice.gate import GateConfig, LoudnessGate
from popoff.voice.pipeline import VoicePipeline
from popoff.voice.stt import GeminiLiveStt, Utterance
from popoff.voice.turn_decider import (
    TurnDecider,
    compact_turn_text,
    is_prefix_extended,
    is_same_or_prefix_final,
)

from .conftest import WIN, FakeHypr
from .test_council_speed_pass import _CountingFakeLLM, _SpecDesk
from .test_daemon_hud import FakeEngine
from .test_daemon_hud import FakeStt as _DaemonFakeStt
from .test_flight_trace_fixes import _feed
from .test_p1b_p2_parity import LAYERS_JSON, _LayerHypr
from .test_review_fixes import NESTED, engine as review_engine
from .test_voice import FakeWS, Keys, quiet, tone


class _RecSpy:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._turn = 0

    def next_turn(self) -> int:
        self._turn += 1
        return self._turn

    def record(self, kind: str, **data: Any) -> None:
        self.events.append((kind, data))

    def capture_async(self, *_a: Any, **_kw: Any) -> None:
        pass

    def clear_turn(self, _tid: Any) -> None:
        pass

    def record_exception(self, kind: str, exc: BaseException, **data: Any) -> None:
        self.events.append((kind, {"error": str(exc), **data}))

    def flush(self, timeout: float = 1.0) -> None:
        pass


# ── Item 1: Speculative planning leak, read_gen, telemetry & prompt cache ordering ──


def test_speculate_gated_on_acoustic_quiet_ms_and_skips_open_ended_dictation(tmp_path: Path) -> None:
    """When live audio is active in LoudnessGate, mid-sentence partials (quiet_ms=0) must NOT fire speculation;
    speculation fires once acoustic pause reaches speculate_min_quiet_ms, and open-ended dictation is skipped."""
    async def go() -> None:
        eng = FakeEngine(EpochClock())
        gate = LoudnessGate(GateConfig(threshold_db=-48.0, attack_frames=2, hangover_ms=700, adaptive=False))
        voice = VoicePipeline(PcmSource(b""), gate, _DaemonFakeStt())  # type: ignore[arg-type]
        started: list[str] = []

        class _SpyBrain:
            phase = "idle"
            busy = False
            confirming = False
            speculative_planning = True
            desk = _SpecDesk()
            on_phase = on_budget = on_resume_takeover = hold_fn = side_chatter_fn = on_say = None

            def start_speculate(self, text: str, *, utt_id: int | None = None) -> None:
                started.append(text)

            def cancel(self, _r: str = "") -> None:
                pass

            def cancel_speculative(self, _r: str = "") -> None:
                pass

            def clear_speculative_utt(self, _uid: int) -> None:
                pass

        d = Daemon(eng, voice, _SpyBrain(), SpendMeter(5.0), tmp_path)  # type: ignore[arg-type]
        d.muted = False
        d.speculate_debounce_ms = 20
        d.speculate_min_quiet_ms = 140
        voice.open_utts.add(1)

        # Open gate with active speech (quiet_ms == 0)
        gate.push(tone(100, -20.0))
        assert gate.active and gate.quiet_ms == 0.0

        # Open-ended dictation/message partial is never scheduled even when quiet
        u_dict = Utterance(1)
        u_dict.interim = "Tell Sam to check the router config"
        d._partial(u_dict)
        assert 1 not in d._spec_sched_tasks

        # Mid-sentence non-dictation partial while actively speaking (quiet_ms == 0): MUST NOT fire!
        u = Utterance(1)
        u.interim = "Open settings panel"
        d._partial(u)
        await asyncio.sleep(0.08)
        assert started == []

        # New mid-sentence partial updates text while still speaking: still MUST NOT fire!
        u.interim = "Open settings panel in Chrome"
        d._partial(u)
        await asyncio.sleep(0.08)
        assert started == []

        # Acoustic pause onset reaches 140 ms (7 quiet 20 ms frames) -> fires ONCE on finished utterance!
        gate.push(quiet(140))
        assert gate.active and gate.quiet_ms >= 140.0
        for _ in range(30):
            if started:
                break
            await asyncio.sleep(0.01)
        assert started == ["Open settings panel in Chrome"]

    asyncio.run(go())


def test_idle_speculative_perceive_commits_read_gen_and_keeps_cid_valid(layout: Any) -> None:
    """An idle read-only speculative AT-SPI read commits read_gen and seeds WarmCache so speculative #cid
    targeting hits at 0 ms instead of rejecting #cid or discarding with changed_inflight."""
    async def go() -> None:
        hypr = FakeHypr(layout, [WIN])
        seeded: list[tuple[Client, ReadResult]] = []

        class _Warm:
            def __init__(self) -> None:
                self.hit: tuple[ReadResult, float] | None = None

            async def get_async(self, _c: Client) -> Any:
                return self.hit

            def seed(self, c: Client, rr: ReadResult) -> None:
                seeded.append((c, rr))
                self.hit = (rr, time.monotonic())

        class _Rdr:
            def __init__(self) -> None:
                self.read_gen = 5

            def read(self, _c: Client, _w: bool = True, *, commit_if: Any = None) -> ReadResult:
                if commit_if is None or commit_if():
                    self.read_gen += 1
                    rg = self.read_gen
                else:
                    rg = -1
                return ReadResult([Candidate(3, "push button", "Reply", GRect(10, 610, 80, 30))], 12, "h1", 2.0, 1,
                                  read_gen=rg)

        rdr = _Rdr()
        warm = _Warm()
        eng = SimpleNamespace(
            ipc=hypr, warm=warm, reader=rdr, capture=SimpleNamespace(overlay=None),
            layout=lambda: layout, actuator=SimpleNamespace(paused=False), epoch=EpochClock(),
            tier0=None, _refs_pinned=0, state="listening",
        )
        desk = EngineDesk(eng)
        llm = _CountingFakeLLM([Plan(steps=(Step("click", target="#3 Reply"),), say="", done=True)], usd=0.0002)
        brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]

        spec = await brain.speculate("Reply to the thread", utt_id=1)
        assert spec is not None
        assert rdr.read_gen == 6
        assert spec.read_gen == 6
        assert spec.percept is not None and spec.percept.ui_read_gen == 6
        assert len(seeded) == 1 and seeded[0][1].read_gen == 6

        # Consuming the speculative plan matches the exact committed read_gen
        hit, reason = brain._take_speculative("Reply to the thread.", desk.context(), rdr.read_gen, HAIKU.id)
        assert hit is spec and reason == "hit"

    asyncio.run(go())


def test_cancelled_speculate_and_ordinary_plan_settle_actual_usd_and_record_telemetry(tmp_path: Path) -> None:
    """Cancelled in-flight speculate() and ordinary _plan() both settle actual usage.usd (never worst_usd),
    log brain.speculate_cancelled / brain.plan_cancelled, and include by_source in turn.end and daemon.stop."""
    async def go() -> None:
        entered = threading.Event()
        release = threading.Event()
        actual_usd = 0.00042

        class _SlowLLM:
            def plan(self, model: Any, _prompt: str, _imgs: Any = None) -> tuple[Plan, Usage]:
                entered.set()
                release.wait(timeout=3.0)
                return (
                    Plan(steps=(Step("scroll", amount=5),), say="", done=True),
                    Usage(model.id, in_tok=1000, out_tok=40, cached_tok=600, usd=actual_usd,
                          ttfb_ms=80.0, total_ms=420.0, first_tok_ms=310.0, reasoning_tok=25),
                )

        # 1) Cancelled in-flight speculate logs brain.speculate_cancelled
        rec1 = _RecSpy()
        spend1 = SpendMeter(5.0)
        b1 = VoiceBrain(_SpecDesk(), _SlowLLM(), EventBus(), spend1, recorder=rec1, fast_lane=False)  # type: ignore[arg-type]
        stask = b1.start_speculate("Scroll down slowly", utt_id=7)
        assert stask is not None
        while not entered.is_set():
            await asyncio.sleep(0.01)
        b1.cancel_speculative("changed")
        with pytest.raises(asyncio.CancelledError):
            await stask
        release.set()
        for _ in range(100):
            if spend1._reserved == 0.0:
                break
            await asyncio.sleep(0.01)
        assert spend1.spent == pytest.approx(actual_usd)
        sc_evs = [d for k, d in rec1.events if k == "brain.speculate_cancelled"]
        assert len(sc_evs) == 1
        assert sc_evs[0]["usd"] == pytest.approx(actual_usd)
        assert sc_evs[0]["first_tok_ms"] == 310.0 and sc_evs[0]["reasoning_tok"] == 25

        # 2) Cancelled in-flight ordinary _plan settles ACTUAL usd (not worst_usd!) and logs brain.plan_cancelled
        entered.clear()
        release.clear()
        rec2 = _RecSpy()
        spend2 = SpendMeter(5.0)
        b2 = VoiceBrain(_SpecDesk(), _SlowLLM(), EventBus(), spend2, recorder=rec2, fast_lane=False,  # type: ignore[arg-type]
                        speculative_planning=False)
        t = b2.hear("Scroll down slowly")
        assert t is not None
        while not entered.is_set():
            await asyncio.sleep(0.01)
        b2.cancel("stop")
        await b2.drain()
        # While worker thread is still running, spent is NOT inflated to worst_usd (~$0.002+)
        assert spend2.spent == 0.0 and spend2._reserved > 0.0
        release.set()
        for _ in range(100):
            if spend2._reserved == 0.0:
                break
            await asyncio.sleep(0.01)
        assert spend2.spent == pytest.approx(actual_usd)
        pc_evs = [d for k, d in rec2.events if k == "brain.plan_cancelled"]
        assert len(pc_evs) == 1
        assert pc_evs[0]["usd"] == pytest.approx(actual_usd)
        assert pc_evs[0]["first_tok_ms"] == 310.0 and pc_evs[0]["reasoning_tok"] == 25
        te_evs = [d for k, d in rec2.events if k == "turn.end"]
        assert len(te_evs) == 1 and "by_source" in te_evs[0]

        # 3) Daemon shutdown logs by_source breakdown
        rec3 = _RecSpy()
        spend3 = SpendMeter(5.0)
        spend3.charge(0.0012, "stt")
        spend3.charge(0.0034, "gpt-6.1-terra")
        eng = FakeEngine(EpochClock())
        voice = VoicePipeline(PcmSource(b""), LoudnessGate(), _DaemonFakeStt())  # type: ignore[arg-type]
        d = Daemon(eng, voice, b2, spend3, tmp_path, recorder=rec3)  # type: ignore[arg-type]
        await d.shutdown()
        stop_ev = next(d for k, d in rec3.events if k == "daemon.stop")
        assert stop_ev["by_source"] == {"stt": 0.0012, "gpt-6.1-terra": 0.0034}

    asyncio.run(go())


def test_openai_ws_and_anthropic_sse_record_first_tok_ms_and_reasoning_tok() -> None:
    """OpenAI WS and Anthropic SSE record true first_tok_ms (first output text delta, distinct from WS/HTTP
    ttfb_ms) and OpenAI output_tokens_details.reasoning_tokens."""
    class _Keys:
        def get(self, p: str) -> Secret:
            return Secret(f"sk-fake-{p}-key-1234567890", "test")

    # 1) OpenAI WS: response.created arrives immediately, output_text.delta arrives 45 ms later
    class _FakeWSConn:
        def __init__(self) -> None:
            self._events = [
                (0.0, {"type": "response.created", "response": {"service_tier": "default"}}),
                (0.045, {"type": "response.output_text.delta", "delta": '{"steps":[],"done":true}'}),
                (0.005, {
                    "type": "response.completed",
                    "response": {
                        "service_tier": "default",
                        "usage": {
                            "input_tokens": 2000,
                            "input_tokens_details": {"cached_tokens": 1500},
                            "output_tokens": 160,
                            "output_tokens_details": {"reasoning_tokens": 128},
                        },
                    },
                }),
            ]
            self._idx = 0

        def send(self, _raw: str) -> None:
            pass

        def recv(self, timeout: float = 5.0) -> str:
            delay, obj = self._events[self._idx]
            self._idx += 1
            if delay > 0:
                time.sleep(delay)
            return json.dumps(obj)

        def close(self) -> None:
            pass

    llm = BrainLLM(_Keys(), SimpleNamespace(), ws_connect=lambda _u, _h, _t: _FakeWSConn())  # type: ignore[arg-type]
    plan, usage = llm.plan(TERRA, "test prompt")
    assert plan.done is True
    assert usage.reasoning_tok == 128
    assert usage.first_tok_ms >= usage.ttfb_ms + 30.0
    assert usage.total_ms >= usage.first_tok_ms

    # 2) Anthropic SSE: message_start arrives immediately, text_delta arrives 35 ms later
    class _FakeSSETransport:
        def post_sse(self, _url: str, _hdrs: dict[str, str], _body: dict[str, Any], *,
                     on_event: Any, timeout: Any = None) -> tuple[list[Any], float, float]:
            t0 = time.perf_counter()
            on_event("message_start", {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 100, "cache_read_input_tokens": 500}},
            })
            ttfb = (time.perf_counter() - t0) * 1000
            time.sleep(0.035)
            on_event("content_block_delta", {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": '{"steps":[],"done":true}'},
            })
            on_event("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                                       "usage": {"output_tokens": 12}})
            total = (time.perf_counter() - t0) * 1000
            return [], ttfb, total

    llm_ant = BrainLLM(_Keys(), _FakeSSETransport())  # type: ignore[arg-type]
    plan_a, usage_a = llm_ant.plan(HAIKU, "test prompt")
    assert plan_a.done is True
    assert usage_a.first_tok_ms >= usage_a.ttfb_ms + 25.0
    assert usage_a.reasoning_tok == 0


def test_prompt_orders_monitors_and_recent_before_volatile_now() -> None:
    """Slowly-changing session lines (Monitors:, Recent:) precede volatile Now: for better prompt caching."""
    b = VoiceBrain(_SpecDesk(), SimpleNamespace(), EventBus(), SpendMeter(5.0))  # type: ignore[arg-type]
    b.clock = lambda: datetime(2026, 12, 17, 3, 15).astimezone()
    b.history.append(Turn("open firefox", ["launch_app firefox: ok"]))
    b.history.append(Turn("click save"))
    ctx = DeskContext(
        active=Win("google-chrome", "Docs", "1", "0x1"),
        monitor="DP-3",
        windows=[Win("google-chrome", "Docs", "1", "0x1")],
        monitors=["DP-3 (center/ultrawide 5120x1440)"],
    )
    p = b.prompt(ctx, "click save", 1, [])
    idx_mon = p.index("Monitors:")
    idx_rec = p.index("Recent:")
    idx_now = p.index("Now:")
    idx_act = p.index("Active window:")
    assert idx_mon < idx_rec < idx_now < idx_act


# ── Item 2: Polite phrasing / ? perception cliff, layers bloat & focus_window relaxation ──


@pytest.mark.parametrize("cmd", [
    "Can you open Pinta?",
    "Could you close Wireshark?",
    "Would you switch to workspace 2?",
    "Will you mute Spotify?",
    "Do you mind opening Firefox?",
    "Would you please click Save?",
    "Can you tell Sam I'll be right there?",
    "Hey, can you open Pinta?",
    "Would you mind closing that tab?",
])
def test_polite_imperatives_with_question_mark_stay_light(cmd: str) -> None:
    n = screen_need(cmd)
    assert not n.image and not n.text and not n.layers, f"{cmd!r} unexpectedly heavy: {n}"


@pytest.mark.parametrize("q", [
    "Can you see the error?",
    "Could you read that dialog?",
    "Can you tell me what this says?",
    "Could you check if the build passed?",
    "Would you explain this config?",
    "What's wrong with this config?",
    "Did the test pass?",
    "Is Wireshark still capturing?",
])
def test_genuine_visual_and_status_questions_still_attach_image_and_text(q: str) -> None:
    n = screen_need(q)
    assert n.image and n.text, f"{q!r} should attach image+text: {n}"


@pytest.mark.parametrize("q", [
    "Can you tell if the download finished?",
    "Could you tell whether Steam is still updating?",
    "Can you tell what song is playing?",
    "Can you tell which tab has the invoice?",
    "Would you mind checking if the build passed?",
    "Can you find out if my build passed?",
    "Do you mind telling me what this says?",
    "Would you mind finding out if Steam is done?",
    "Hey can you check if the build passed?",
    "Can you go ahead and check if the download finished?",
    "Can you let me know if the build passed?",
])
def test_polite_inspection_questions_preserve_image_and_text_perception(q: str) -> None:
    n = screen_need(q)
    assert n.image and n.text and "question" in n.reasons, f"{q!r} lost inspection perception: {n}"


def test_layers_attached_only_when_relevant_not_on_every_round2(layout: Any) -> None:
    # Plain Round 2 and normal Round 1 visual questions do NOT request layers
    assert not screen_need("click Next", rnd=2).layers
    assert not screen_need("what error is on my screen?", rnd=1).layers
    # Relevant cases DO request layers
    assert screen_need("click the top bar", rnd=1).layers
    assert screen_need("click OK", rnd=2, results=["click 'OK': ok (settle=no_change: screen unchanged)"]).layers
    assert screen_need("what's there?", rnd=2, look="window").layers
    assert screen_need("click notifications", rnd=1).layers

    # Verify EngineDesk.perceive skips ipc.layers() on plain Round 2
    h = _LayerHypr(layout, [WIN], parse_layers(LAYERS_JSON))
    layer_calls = 0
    orig_layers = h.layers

    def _spy_layers() -> Any:
        nonlocal layer_calls
        layer_calls += 1
        return orig_layers()

    h.layers = _spy_layers  # type: ignore[method-assign]
    rdr = SimpleNamespace(
        read=lambda _c, _w=True, commit_if=None: ReadResult([Candidate(0, "push button", "Next", GRect(10, 610, 50, 20))],
                                                            2, "h", 1.0, 1),
    )
    eng = SimpleNamespace(ipc=h, warm=None, reader=rdr, capture=SimpleNamespace(), layout=lambda: layout,
                          actuator=SimpleNamespace(paused=False), epoch=EpochClock(), tier0=None)
    desk = EngineDesk(eng)
    p_r2 = asyncio.run(desk.perceive(screen_need("click Next", rnd=2)))
    assert p_r2.layers == [] and layer_calls == 0

    p_layer = asyncio.run(desk.perceive(screen_need("click the top bar", rnd=1)))
    assert len(p_layer.layers) > 0 and layer_calls == 1


def test_prefocus_not_open_skips_unrelated_zero_atspi_screenshot() -> None:
    """When active window has zero AT-SPI controls and TargetWindowRouter confidently returns NOT_OPEN
    (e.g. 'Can you open Pinta?' while foot is focused), Round 1 does not capture a screenshot of foot."""
    async def go() -> None:
        needs_seen: list[ScreenNeed] = []

        class _ZeroDesk(_SpecDesk):
            def context(self) -> DeskContext:
                return DeskContext(
                    active=Win("foot", "~", "1", "0x1"),
                    monitor="DP-3",
                    windows=[Win("foot", "~", "1", "0x1"), Win("google-chrome", "Inbox", "1", "0x2")],
                )

            async def perceive(self, need: ScreenNeed, *, read_only: bool = False) -> Perception:
                needs_seen.append(need)
                return Perception(ui=[], ui_count=0, ui_total_nodes=0, ui_source="fresh")

        router = TargetWindowRouter(
            decide_fn=lambda _i, _c: ([(NOT_OPEN, 0.96)], Usage("gemini-decision-2", 50, 0, 0, 0.00001))
        )
        llm = _CountingFakeLLM([Plan(steps=(Step("fast", fast="launch_app", args={"app": "pinta"}),), say="", done=True)])
        b = VoiceBrain(_ZeroDesk(), llm, EventBus(), SpendMeter(5.0), fast_lane=False,  # type: ignore[arg-type]
                       speculative_planning=False, target_router=router)
        t = b.hear("Can you open Pinta?")
        assert t is not None
        await t
        assert all(not n.image and not n.text for n in needs_seen)

    asyncio.run(go())


def test_system_prompt_allows_perception_free_chain_after_focus_window() -> None:
    assert "perception-free keyboard shortcuts/typing" in SYSTEM
    assert "ctrl+t" in SYSTEM and "done=true" in SYSTEM


# ── Item 3: LoudnessGate ghost triggers & STT empty-burst socket reuse ──


def test_loudness_gate_rejects_short_ambient_bursts_and_preserves_soft_speech() -> None:
    cfg = GateConfig()
    assert cfg.threshold_db == -48.0
    assert 6 <= cfg.attack_frames <= 8  # 120-160 ms at 20 ms frames

    # Post-PipeWire-NS room floor at -70 dBFS with repeated 60-120 ms ambient bursts at -40 dBFS -> ZERO triggers!
    g = LoudnessGate(cfg)
    assert _feed(g, [-70.0] * 50) == []
    for burst_frames in (3, 4, 5, 6):  # 60, 80, 100, 120 ms bursts
        assert _feed(g, [-40.0] * burst_frames + [-70.0] * 20) == []

    # Sustained soft speech at -39.5 dBFS over a -52 dBFS room floor still opens cleanly with full 400 ms pre-roll
    g2 = LoudnessGate(GateConfig(threshold_db=-48.0))
    assert _feed(g2, [-52.0] * 60) == []
    assert g2.threshold <= -39.9
    kinds = _feed(g2, [-39.5] * 25 + [-60.0] * 40)
    assert kinds.count("start") == 1 and kinds.count("end") == 1
    assert g2.last_onset["preroll_ms"] == 400


def test_stt_grace_keeps_socket_warm_on_truly_empty_burst_but_retires_on_unfinalized_interim() -> None:
    async def go() -> None:
        sockets: list[FakeWS] = []
        turn_num = 0

        async def server(ws: FakeWS, m: dict[str, Any]) -> None:
            nonlocal turn_num
            if "setup" in m:
                ws.push({"setupComplete": {}})
                return
            ri = m.get("realtimeInput") or {}
            if "activityStart" in ri:
                turn_num += 1
                ws.push({"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": f"{turn_num}.0s"}})
            elif "activityEnd" in ri:
                if turn_num == 1:
                    # Truly empty ambient burst: ACTIVITY_END only, zero interim/finals!
                    ws.push({"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "1.5s"}})
                elif turn_num == 2:
                    # Normal speech reuses the SAME warm socket
                    ws.push({"serverContent": {"inputTranscription": {"text": "open chrome"}}})
                    ws.push({"serverContent": {"generationComplete": True}})
                    ws.push({"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "3.0s"}})
                elif turn_num == 3:
                    # Unfinalized interim without generationComplete -> MUST retire socket!
                    ws.push({"serverContent": {"interimInputTranscription": {"text": "stop"}}})
                    ws.push({"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "4.0s"}})

        async def connect(_url: str, _headers: dict[str, str]) -> FakeWS:
            ws = FakeWS(server)
            sockets.append(ws)
            return ws

        stt = GeminiLiveStt(Keys(), connect=connect, end_grace_s=0.04)  # type: ignore[arg-type]
        finals: list[Utterance] = []
        stt.on_final = finals.append

        # 1) Truly empty burst -> finishes after grace, keeps socket 0 warm (no teardown/reconnect!)
        stt.begin()
        stt.send(tone(200, -40.0))
        stt.end()
        for _ in range(100):
            if len(finals) >= 1:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert len(finals) == 1 and finals[0].no_final and finals[0].text == ""
        assert len(sockets) == 1 and stt._sess is not None and not stt._sess.draining

        # 2) Next utterance reuses that exact warm socket (still len(sockets) == 1!)
        stt.begin()
        stt.send(tone(300, -20.0))
        stt.end()
        for _ in range(100):
            if len(finals) >= 2:
                break
            await asyncio.sleep(0.01)
        assert finals[1].text == "open chrome"
        assert len(sockets) == 1

        # 3) Unfinalized interim ("stop") STILL retires the socket and pre-warms a replacement
        stt.begin()
        stt.send(tone(200, -20.0))
        stt.end()
        for _ in range(100):
            if len(finals) >= 3 and len(sockets) >= 2:
                break
            await asyncio.sleep(0.01)
        assert finals[2].text == "stop" and finals[2].no_final
        assert len(sockets) == 2
        await stt.close()

    asyncio.run(go())


# ── Item 4: Split Email vs Instant-Chat in needs_confirm() ──


@pytest.mark.parametrize("app,title", [
    ("google-chrome", "Compose - Gmail - Google Chrome"),
    ("google-chrome", "Mail - Outlook - Google Chrome"),
    ("google-chrome", "Inbox - Proton Mail - Google Chrome"),
    ("thunderbird", "Write: Quarterly Report - Mozilla Thunderbird"),
    ("geary", "New Message - Geary"),
    ("evolution", "Compose Message - Evolution"),
])
def test_email_clients_allow_enter_and_multiline_paste_but_gate_ctrl_enter_and_send(app: str, title: str) -> None:
    # Bare Enter (e.g. confirming To: recipient or newline in body) and multiline body paste do NOT confirm
    assert needs_confirm(Step("key", keys=["enter"]), app, title, typed_before="sam@example.com") is None
    assert needs_confirm(Step("type", text="Hi Sam,\n\nSee attached.\nThanks"), app, title) is None
    # Ctrl+Enter and clicking Send STILL confirm
    assert needs_confirm(Step("key", keys=["ctrl", "enter"]), app, title) is not None
    assert needs_confirm(Step("click", target="Send"), app, title) is not None
    assert match_direct_click("click Send", app, title) is None


@pytest.mark.parametrize("app,title", [
    ("discord", "#general - Discord"),
    ("slack", "Slack - engineering"),
    ("signal", "Signal"),
    ("google-chrome", "Telegram Web - Google Chrome"),
    ("google-chrome", "WhatsApp - Google Chrome"),
])
def test_instant_chat_apps_still_gate_bare_enter_and_multiline_paste(app: str, title: str) -> None:
    assert needs_confirm(Step("key", keys=["enter"]), app, title, typed_before="sounds good") is not None
    assert needs_confirm(Step("type", text="hello\nworld"), app, title) is not None
    assert needs_confirm(Step("key", keys=["ctrl", "enter"]), app, title) is not None


# ── Item 5: Early-commit double-click & literal-argument normalization ──


def test_early_commit_trailing_filler_and_fast_click_never_double_click(tmp_path: Path) -> None:
    """Trailing 'please' on an early-committed click AND 'Click Fleet' -> 'Click Fleet Tools.' after
    fast-click already clicked Fleet Tools must never double-click."""
    async def go() -> None:
        class _ClickDesk(_SpecDesk):
            async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None,
                            **_kw: Any) -> Outcome:
                self.clicks.append(target)
                label = "button 'Fleet Tools'" if "fleet" in target.lower() else f"button '{target}'"
                return Outcome(True, "clicked", GRect(10, 10, 80, 30), label, "changed", 0.0, acted=True)

        eng = FakeEngine(EpochClock())
        voice = VoicePipeline(PcmSource(b""), LoudnessGate(), _DaemonFakeStt())  # type: ignore[arg-type]
        desk = _ClickDesk()
        llm = _CountingFakeLLM([Plan(steps=(Step("click", target="Fleet Tools"),), say="", done=True)])
        brain = VoiceBrain(desk, llm, eng.bus, SpendMeter(5.0), fast_lane=True,  # type: ignore[arg-type]
                           speculative_planning=False)
        recs: list[str] = []
        td = TurnDecider(decide_fn=lambda _p, _a: ("ACT_NOW", 0.97, Usage("fake", 10, 0, 0, 0.0)))
        d = Daemon(eng, voice, brain, SpendMeter(5.0), tmp_path, turn_decider=td)  # type: ignore[arg-type]
        d._rec = lambda kind, **_kw: recs.append(kind)  # type: ignore[method-assign]
        d.muted = False
        d.turn_debounce_ms = 5

        # Case A: "Click Save" -> "Click Save please." -> deduped BEFORE extension check -> 1 click!
        voice.open_utts.add(10)
        u1 = Utterance(10)
        u1.interim = "Click Save"
        d._partial(u1)
        for _ in range(100):
            if desk.clicks == ["Save"]:
                break
            await asyncio.sleep(0.01)
        assert desk.clicks == ["Save"]
        await brain.drain()
        u1.finals, u1.interim = ["Click Save please."], ""
        voice.open_utts.discard(10)
        d._final(u1)
        await asyncio.sleep(0.05)
        await brain.drain()
        assert desk.clicks == ["Save"]
        assert "voice.early_dedup" in recs

        # Case B: "Click Fleet" -> "Click Fleet Tools." after fast-click already clicked button 'Fleet Tools' -> 1 click!
        desk.clicks.clear()
        recs.clear()
        voice.open_utts.add(11)
        u2 = Utterance(11)
        u2.interim = "Click Fleet"
        d._partial(u2)
        for _ in range(100):
            if desk.clicks == ["Fleet"]:
                break
            await asyncio.sleep(0.01)
        assert desk.clicks == ["Fleet"]
        assert 11 in d._early_steps and d._early_steps[11][0].op == "click"
        await brain.drain()
        u2.finals, u2.interim = ["Click Fleet Tools."], ""
        voice.open_utts.discard(11)
        d._final(u2)
        await asyncio.sleep(0.08)
        await brain.drain()
        assert desk.clicks == ["Fleet"]  # NEVER double-clicked!
        assert len(llm.calls) == 0  # already satisfied by the early fast-click

    asyncio.run(go())


def test_compact_turn_text_preserves_literal_punctuation_and_spec_matching() -> None:
    # Literal punctuation is preserved so distinct numbers/domains/paths/times never collide
    assert compact_turn_text("1.5") != compact_turn_text("15")
    assert compact_turn_text("example.org") != compact_turn_text("example-org")
    assert compact_turn_text("-5") != compact_turn_text("5")
    assert compact_turn_text("10:30") != compact_turn_text("1030")
    assert compact_turn_text("foo/bar") != compact_turn_text("foo bar")
    assert not is_same_or_prefix_final("set scale to 1.5", "set scale to 15")
    assert not is_same_or_prefix_final("open example.org", "open example-org")
    # Sentence punctuation and English compounds still match
    assert is_same_or_prefix_final("Open example.org.", "open example.org")
    assert is_same_or_prefix_final("Toggle full-screen", "Toggle fullscreen.")
    assert is_same_or_prefix_final("Switch to PopOff", "switch to pop-off")
    assert not is_prefix_extended("Click Save", "Click Save please")
    assert is_prefix_extended("Click Fleet", "Click Fleet Tools")

    # SpeculativePlan.matches rejects mismatched literal punctuation
    ctx = DeskContext(Win("google-chrome", "Docs", "1", "0x1"))
    sp = SpeculativePlan(
        norm_text="set scale to 1.5", raw_text="set scale to 1.5", model_id=HAIKU.id,
        plan=Plan("", [], True), usage=Usage(HAIKU.id), percept=None, ctx=ctx,
        window_address="0x1", window_title="Docs", read_gen=1, created_at=time.monotonic(),
    )
    assert sp.matches("set scale to 1.5", "0x1", "Docs", 1, HAIKU.id)
    assert not sp.matches("set scale to 15", "0x1", "Docs", 1, HAIKU.id)


# ── Item 6: Zero-AT-SPI double-stall & heavy-tree settle optimization ──


def test_zero_atspi_skips_read_text_and_non_chromium_empty_pid_wake_sleep(layout: Any) -> None:
    # 1) A11yReader._read skips 80+160 ms Chromium lazy-wake sleep for non-Chromium apps with no AT-SPI PID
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
    empty_desk = SimpleNamespace(get_child_count=lambda: 0, get_child_at_index=lambda _i: None)
    r.Atspi = SimpleNamespace(
        get_desktop=lambda _i: empty_desk,
        StateType=SimpleNamespace(SHOWING="S", VISIBLE="V", ACTIVE="A", FOCUSED="F"),
        CoordType=SimpleNamespace(WINDOW="W", SCREEN="SC"),
    )

    foot = Client("0xft", 999, "foot", "~", GRect(0, 600, 800, 600), "1", 0, False, 0)
    t0 = time.perf_counter()
    rr_foot = r.read(foot, wake=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert rr_foot.total_nodes == 0 and rr_foot.wake_rounds == 1
    assert elapsed_ms < 80.0  # no 240 ms sleep!

    # 2) EngineDesk.perceive skips read_text(act) when reader.read(act) returned total_nodes == 0
    read_text_calls: list[str] = []

    class _EmptyReader:
        read_gen = 1

        def read(self, _c: Client, _w: bool = True, *, commit_if: Any = None) -> ReadResult:
            return ReadResult([], 0, "empty", 1.0, 1, read_gen=1)

        def read_text(self, c: Client, _n: int = 6000) -> ScreenText:
            read_text_calls.append(c.address)
            return ScreenText([], 0, False, 1.0, 0)

    hypr = FakeHypr(layout, [foot])
    eng = SimpleNamespace(ipc=hypr, warm=None, reader=_EmptyReader(), capture=SimpleNamespace(), layout=lambda: layout,
                          actuator=SimpleNamespace(paused=False), epoch=EpochClock(), tier0=None)
    desk = EngineDesk(eng)
    p = asyncio.run(desk.perceive(ScreenNeed(ui=True, text=True)))
    assert p.ui_total_nodes == 0 and read_text_calls == []

    # 3) VoiceBrain._perceive no_atspi follow-up skips text=True when ui_total_nodes == 0,
    #    but keeps text=True when ui_count == 0 and ui_total_nodes > 0 (e.g. static text dialog).
    async def check_brain_perceive() -> None:
        seen_needs: list[ScreenNeed] = []
        tot_nodes = [0]

        class _Desk(_SpecDesk):
            async def perceive(self, need: ScreenNeed, *, read_only: bool = False) -> Perception:
                seen_needs.append(need)
                return Perception(ui=[], ui_count=0, ui_total_nodes=tot_nodes[0], ui_source="fresh")

        b = VoiceBrain(_Desk(), SimpleNamespace(), EventBus(), SpendMeter(5.0))  # type: ignore[arg-type]
        await b._perceive("click play", 1, [], 1)
        assert len(seen_needs) == 2 and seen_needs[1].image is True and seen_needs[1].text is False

        seen_needs.clear()
        tot_nodes[0] = 42  # non-interactive text nodes exist, just 0 interactive buttons
        await b._perceive("click play", 1, [], 2)
        assert len(seen_needs) == 2 and seen_needs[1].image is True and seen_needs[1].text is True

    asyncio.run(check_brain_perceive())


def test_wait_quiet_filters_irrelevant_and_other_window_events() -> None:
    """HUD openlayer/closelayer noise and unrelated windowtitlev2 chatter must not stall EventStream.wait_quiet."""
    es = EventStream.__new__(EventStream)
    from collections import deque
    es.events = deque(maxlen=512)
    es._cond = threading.Condition()
    es.last_t = es.last_relevant_t = time.monotonic()

    stop = threading.Event()

    def _spam_noise() -> None:
        while not stop.is_set():
            now = time.monotonic()
            with es._cond:
                es.events.append(HyprEvent("openlayer", "popoff-hud", now))
                es.events.append(HyprEvent("closelayer", "popoff-hud", now))
                es.events.append(HyprEvent("windowtitlev2", "deadbeef,Background App Ticker", now))
                es.last_t = now
                es._cond.notify_all()
            time.sleep(0.01)

    thr = threading.Thread(target=_spam_noise, daemon=True)
    thr.start()
    try:
        since = time.monotonic()
        elapsed_ms, quiet_ok = es.wait_quiet(quiet_ms=40, max_ms=400, since=since, target="0xabc")
        assert quiet_ok is True
        assert elapsed_ms < 180.0  # returned right after 40 ms quiet, NOT stalled to 400 ms!
    finally:
        stop.set()
        thr.join(timeout=1.0)


def test_terminal_settle_skips_sync_atspi_rewalk_on_desktop_events_and_triggers_warm(hypr: FakeHypr) -> None:
    """On a terminal done=True step with positive desktop event evidence, settle() returns changed immediately
    without a synchronous AT-SPI re-walk and triggers WarmCache refresh asynchronously."""
    async def go() -> None:
        e = review_engine(hypr)
        try:
            reads: list[Client] = []
            warm_refreshes: list[bool] = []
            since = time.monotonic()
            evs = [HyprEvent("windowtitlev2", f"{WIN.address[2:]},Capture stopped - Wireshark", since + 0.005)]
            e.events = SimpleNamespace(  # type: ignore[assignment]
                wait_quiet=lambda *a, **kw: (0.0, True),
                since=lambda t: [ev for ev in evs if ev.t >= t],
            )
            e.reader = SimpleNamespace(  # type: ignore[assignment]
                read=lambda c, wake=False: (reads.append(c), ReadResult([], 2101, "h_after", 500.0, 1))[1]
            )
            e.warm = SimpleNamespace(  # type: ignore[assignment]
                seed=lambda *_a: None,
                trigger_refresh=lambda *, immediate=False: warm_refreshes.append(immediate),
            )

            # Terminal step with positive desktop event -> 0 synchronous AT-SPI walks, async warm refresh triggered!
            _ms, why = await e.settle(WIN, "h_before", True, since, skip_a11y_on_events=True)
            assert why == "changed"
            assert reads == []
            assert warm_refreshes == [False]

            # Non-terminal step with the same event -> still reads AT-SPI once so Round 2 has fresh refs!
            _ms2, why2 = await e.settle(WIN, "h_before", True, since, skip_a11y_on_events=False)
            assert why2 == "changed"
            assert len(reads) == 1

            # Terminal step with NO desktop events -> still runs AT-SPI verification!
            reads.clear()
            evs.clear()
            _ms3, why3 = await e.settle(WIN, "h_before", True, since, max_ms=120, min_ms=60,
                                        skip_a11y_on_events=True)
            assert why3 == "changed" and len(reads) >= 2
        finally:
            e.watch.close()

    asyncio.run(go())


# ── Item 7b: Unit-test & nested-session host-input isolation ──


def test_takeover_watch_nested_session_and_unit_engine_never_open_host_evdev(hypr: FakeHypr) -> None:
    """Isolated/nested sessions and unit-test engines must never open host /dev/input/event* keyboards."""
    act = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, EpochClock())  # type: ignore[arg-type]
    w = TakeoverWatch(hypr, act, lambda _r: None, poll_ms=10, session=NESTED)  # type: ignore[arg-type]
    try:
        assert w._evdev is None
        assert "evdev_keyboard" not in w.active_detectors
    finally:
        w.close()

    e = review_engine(hypr)
    try:
        assert e.watch._evdev is None
        assert "evdev_keyboard" not in e.watch.active_detectors
    finally:
        e.watch.close()
