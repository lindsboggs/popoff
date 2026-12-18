"""Offline tests for the clickable HUD planner toggle, persistent config/CLI control,
and persistent OpenAI Platform WebSocket ``gpt-6.1-terra`` fast planner.

Strictly offline and isolated: faked WebSocket connections, faked HTTP transport, faked desktop/STT,
and temporary config/runtime dirs. Never touches live Hyprland, live Chrome, live audio, or live keys.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from popoff.brain.brain import DeskContext, SpeculativePlan, VoiceBrain, Win
from popoff.brain.commands import match_local
from popoff.brain.llm import (
    HAIKU,
    INSTRUCTIONS_HEADER,
    OPENAI_RESPONSES_WSS,
    OPENAI_WS_MAX_AGE_S,
    SONNET,
    SYSTEM,
    TERRA,
    TERRA_PRIORITY,
    TERRA_PRIORITY_MED,
    BrainLLM,
    BrainModel,
    OpenAIResponsesWS,
    check_openai_tier,
    default_escalation_model,
    planner_model,
)
from popoff.brain.plan import PLAN_SCHEMA, Plan, Step
from popoff.brain.spend import SpendMeter
from popoff.cli import ctl_value, parser as cli_parser
from popoff.config import (
    DEFAULT_PLANNER,
    PLANNER_LABELS,
    PLANNERS,
    SettingsStore,
    next_planner,
    normalize_planner,
)
from popoff.core.bus import EventBus
from popoff.core.control import send
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Frame, GRect, Usage
from popoff.daemon import Daemon, DaemonConfig
from popoff.hud.model import HudModel, next_hud_planner
from popoff.hud.process import HudProcess
from popoff.hypr.geometry import Layout, Monitor
from popoff.models.creds import Secret
from popoff.models.http import ProviderError
from popoff.models.registry import DEFAULT_DECIDER
from popoff.voice.audio import PcmSource
from popoff.voice.gate import LoudnessGate
from popoff.voice.pipeline import VoicePipeline

from .test_brain import FakeDesk, FakeTransport, Keys, kinds, plan, step, until
from .test_daemon_hud import EngineBackedDesk, FakeEngine, _utt
from .test_voice import FakeStt, quiet


class DualKeys(Keys):
    """Fake KeyStore returning Anthropic and (optionally) OpenAI test secrets."""

    def __init__(self, *, anthropic: bool = True, openai: bool = True) -> None:
        self._anthropic = anthropic
        self._openai = openai

    def get(self, provider: str) -> Secret | None:
        if provider == "anthropic" and self._anthropic:
            return Secret("sk-ant-test-1234567890", "test")
        if provider == "openai" and self._openai:
            return Secret("sk-openai-test-1234567890", "test")
        return None


class FakeWS:
    """Scriptable sync WebSocket double matching ``websockets.sync.client.ClientConnection``."""

    def __init__(
        self,
        responses: list[list[Any] | Exception],
        *,
        on_send: Any = None,
    ) -> None:
        self._responses = list(responses)
        self._cur: list[Any] = []
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self.recv_timeouts: list[float | None] = []
        self._on_send = on_send

    def send(self, data: str) -> None:
        if self.closed:
            raise ConnectionResetError("socket closed")
        obj = json.loads(data)
        self.sent.append(obj)
        if self._on_send is not None:
            self._on_send(obj)
        if not self._responses:
            raise EOFError("no scripted response")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        self._cur = list(nxt)

    def recv(self, timeout: float | None = None) -> str:
        self.recv_timeouts.append(timeout)
        if self.closed:
            raise ConnectionResetError("socket closed")
        if not self._cur:
            raise EOFError("unexpected EOF")
        item = self._cur.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item()
            if isinstance(item, Exception):
                raise item
        return item if isinstance(item, str) else json.dumps(item)

    def close(self) -> None:
        self.closed = True


def _openai_events(
    plan_obj: dict[str, Any],
    *,
    chunks: list[str] | None = None,
    service_tier: str = "default",
    in_tok: int = 3150,
    cached_tok: int = 3000,
    out_tok: int = 40,
    reasoning_tok: int = 0,
) -> list[dict[str, Any]]:
    raw = json.dumps(plan_obj)
    parts = chunks if chunks is not None else [raw]
    evs: list[dict[str, Any]] = [
        {"type": "response.created", "response": {"status": "in_progress", "service_tier": service_tier}},
    ]
    for p in parts:
        evs.append({"type": "response.output_text.delta", "delta": p})
    evs.append({
        "type": "response.completed",
        "response": {
            "status": "completed",
            "service_tier": service_tier,
            "usage": {
                "input_tokens": in_tok,
                "input_tokens_details": {"cached_tokens": cached_tok},
                "output_tokens": out_tok,
                "output_tokens_details": {"reasoning_tokens": reasoning_tok},
            },
        },
    })
    return evs


class FakeRecorder:
    def __init__(self) -> None:
        self.enabled = True
        self.session_dir = Path("/tmp/fake-rec")
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._turn = 0

    def next_turn(self) -> int:
        self._turn += 1
        return self._turn

    def capture_async(self, *_a: Any, **_kw: Any) -> None:
        pass

    def save_frame(self, *_a: Any, **_kw: Any) -> None:
        pass

    def clear_turn(self, *_a: Any, **_kw: Any) -> None:
        pass

    def start(self) -> None:
        pass

    def install_loop_handler(self, _loop: Any) -> None:
        pass

    def flush(self, timeout: float = 1.0) -> None:
        pass

    def record(self, kind: str, **data: Any) -> None:
        self.events.append((kind, data))

    def record_exception(self, kind: str, exc: BaseException, **data: Any) -> None:
        self.events.append((kind, {"error": str(exc), **data}))


class FakeHud:
    """In-memory HUD double recording set_planner calls and able to fire upward UI events."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.alive_and_connected = True
        self.monitor = "DP-3"
        self.planners: list[str] = []
        self._cbs: list[Any] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def on_ack(self, _msg: dict[str, Any]) -> None:
        pass

    def on_event(self, cb: Any) -> None:
        self._cbs.append(cb)

    def emit_upward(self, ev: dict[str, Any]) -> None:
        for cb in list(self._cbs):
            cb(ev)

    def set_planner(self, planner: str) -> None:
        self.planners.append(planner)
        self.bus.emit("hud", op="set_planner", planner=planner)


def _make_daemon(
    tmp_path: Path,
    *,
    openai_key: bool = True,
    plans: list[dict[str, Any]] | None = None,
    ws_connect: Any = None,
    settings: SettingsStore | None = None,
    with_hud: bool = True,
) -> tuple[Daemon, FakeEngine, EngineBackedDesk, FakeHud | None, FakeRecorder, BrainLLM]:
    eng = FakeEngine(EpochClock())
    desk = EngineBackedDesk(eng)
    llm = BrainLLM(
        DualKeys(anthropic=True, openai=openai_key),
        FakeTransport(plans or []),  # type: ignore[arg-type]
        ws_connect=ws_connect,
    )
    rec = FakeRecorder()
    brain = VoiceBrain(desk, llm, eng.bus, SpendMeter(2.0), confirm_timeout_s=3, recorder=rec)
    stt = FakeStt()
    src = PcmSource(quiet(60_000), speed=1.0)
    voice = VoicePipeline(src, LoudnessGate(), stt)  # type: ignore[arg-type]
    hud = FakeHud(eng.bus) if with_hud else None
    d = Daemon(eng, voice, brain, brain.spend, tmp_path, hud=hud, recorder=rec, settings=settings)
    return d, eng, desk, hud, rec, llm


# ── 1. Settings persistence & normalization ──

def test_settings_planner_persistence_and_rejection(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    store = SettingsStore(cfg)
    assert store.load().planner == DEFAULT_PLANNER == "terra-priority"

    # Preserves unknown keys and action_speed across atomic saves
    cfg.write_text(json.dumps({"action_speed": "fast", "future_key": 42}))
    s = store.set_planner("terra")
    assert s.planner == "terra" and s.action_speed == "fast"
    raw = json.loads(cfg.read_text())
    assert raw == {"action_speed": "fast", "future_key": 42, "planner": "terra"}
    assert store.load().planner == "terra"

    s2 = store.set_planner("haiku")
    assert s2.planner == "haiku"
    assert store.load().planner == "haiku"

    s3 = store.set_planner("terra-priority")
    assert s3.planner == "terra-priority"
    assert store.load().planner == "terra-priority"

    # Cycle helper matches exact order
    assert next_planner("haiku") == "terra"
    assert next_planner("terra") == "terra-priority"
    assert next_planner("terra-priority") == "haiku"

    # Rejects ultra-fast and invalid planners cleanly
    for bad in ("ultra", "ultra-fast", "terra-ultra", "fast", "flex", "sonnet", "", None, 123):
        assert normalize_planner(bad) is None
    for bad in ("ultra", "ultra-fast", "terra-ultra", "flex", ""):
        with pytest.raises(ValueError):
            store.set_planner(bad)

    # Corrupt/forbidden planner in config.json degrades safely to default terra-priority
    cfg.write_text(json.dumps({"planner": "ultra-fast"}))
    assert store.load().planner == DEFAULT_PLANNER == "terra-priority"


# ── 2. Ultra-fast & unauthorized tier hard-rejection ──

def test_openai_tier_guard_forbids_ultra_fast() -> None:
    assert check_openai_tier("default") == "default"
    assert check_openai_tier("priority") == "priority"
    for bad in ("ultra", "ultra-fast", "fast", "flex", "auto", "", None):
        with pytest.raises(ValueError, match="forbidden"):
            check_openai_tier(bad)  # type: ignore[arg-type]

    # BrainModel itself refuses unauthorized OpenAI WS tiers
    with pytest.raises(ValueError, match="forbidden"):
        BrainModel("bad", "gpt-6.1-terra", {}, provider="openai_responses_ws", service_tier="ultra-fast")

    # OpenAIResponsesWS refuses to even connect if an event carries a forbidden tier
    connect_calls = 0

    def _never_connect(*_a: Any) -> Any:
        nonlocal connect_calls
        connect_calls += 1
        raise AssertionError("must not open WS for forbidden tier")

    pool = OpenAIResponsesWS(ws_connect=_never_connect)
    with pytest.raises(ValueError, match="forbidden"):
        pool.request(
            {"type": "response.create", "model": "gpt-6.1-terra", "service_tier": "ultra-fast"},
            {"Authorization": "Bearer sk-test"},
            stall_s=5.0,
            on_event=lambda _t, _o: None,
        )
    assert connect_calls == 0


# ── 3. OpenAI Responses WebSocket wire format, streaming (on_say + on_first_step), sticky cache key ──

def test_terra_ws_wire_format_streaming_and_persistent_reuse() -> None:
    sockets: list[FakeWS] = []
    connect_meta: list[tuple[str, dict[str, str]]] = []
    instr_text = ["Always prefer dark theme."]

    p1_obj = {
        "say": "Opening your settings now with a full answer.",
        "steps": [
            {"op": "click", "target": "#12 Settings"},
            {"op": "type", "text": "dark"},
        ],
        "done": True,
    }
    raw1 = json.dumps(p1_obj)
    # Split mid-say and right after step 1 to verify incremental streaming callbacks
    step1_end = raw1.index('{"op": "type"')
    chunks1 = [raw1[:24], raw1[24:55], raw1[55:step1_end], raw1[step1_end:]]

    p2_obj = {"steps": [{"op": "scroll", "amount": 5}], "done": True}

    def _connect(url: str, headers: dict[str, str], _timeout: float) -> FakeWS:
        connect_meta.append((url, dict(headers)))
        ws = FakeWS([
            _openai_events(p1_obj, chunks=chunks1, service_tier="default", in_tok=3150, cached_tok=3000, out_tok=40),
            _openai_events(p2_obj, service_tier="fast", in_tok=3200, cached_tok=3100, out_tok=20),
        ])
        sockets.append(ws)
        return ws

    llm = BrainLLM(
        DualKeys(anthropic=True, openai=True),
        FakeTransport([]),  # type: ignore[arg-type]
        instructions_fn=lambda: instr_text[0],
        ws_connect=_connect,
    )

    say_updates: list[str] = []
    first_steps: list[dict[str, Any]] = []
    frame = Frame(b"\xff\xd8\xff\xe0testjpeg", 1280, 720, GRect(0, 0, 1920, 1080))

    p1, u1 = llm.plan(
        TERRA,
        "open settings",
        images=[frame],
        on_say=say_updates.append,
        on_first_step=first_steps.append,
    )

    assert len(connect_meta) == 1
    assert connect_meta[0][0] == OPENAI_RESPONSES_WSS
    assert connect_meta[0][1]["Authorization"] == "Bearer sk-openai-test-1234567890"
    assert p1.steps[0].op == "click" and p1.steps[0].target == "#12 Settings"
    assert len(say_updates) >= 2 and say_updates[-1] == p1_obj["say"]
    assert first_steps == [{"op": "click", "target": "#12 Settings"}]

    # Verify exact wire payload
    sent1 = sockets[0].sent[0]
    assert sent1["type"] == "response.create"
    assert sent1["model"] == "gpt-6.1-terra"
    assert sent1["store"] is False
    assert "stream" not in sent1
    assert sent1["reasoning"] == {"effort": "low"}
    assert sent1["service_tier"] == "default"
    assert SYSTEM in sent1["instructions"]
    assert INSTRUCTIONS_HEADER + "Always prefer dark theme." in sent1["instructions"]
    assert sent1["text"]["format"]["type"] == "json_schema"
    assert sent1["text"]["format"]["schema"] == PLAN_SCHEMA
    assert sent1["text"]["format"]["strict"] is False
    img_item = sent1["input"][0]["content"][0]
    assert img_item["type"] == "input_image"
    assert img_item["detail"] == "original"
    assert img_item["image_url"].startswith("data:image/jpeg;base64,")
    key1 = sent1["prompt_cache_key"]
    assert isinstance(key1, str) and key1.startswith("popoff-planner-")

    # Second call reuses the exact same persistent warm WebSocket + sticky prompt_cache_key
    p2, u2 = llm.plan(TERRA_PRIORITY, "scroll down")
    assert len(sockets) == 1  # persistent warm WS reused!
    assert p2.steps[0].op == "scroll"
    sent2 = sockets[0].sent[1]
    assert sent2["service_tier"] == "priority"
    assert sent2["prompt_cache_key"] == key1  # sticky across turns!

    # Changing custom instructions rotates prompt_cache_key cleanly
    instr_text[0] = "Use vim bindings."
    assert llm.openai_ws_event(TERRA, "hi")["prompt_cache_key"] != key1

    # Spend math: normal vs echoed "fast" (2x)
    # u1: uncached=150 ($1/1M) + cached=3000 ($0.05/1M) + out=40 ($5/1M) = (150 + 150 + 200)/1e6 = 0.000500
    assert u1.model == "gpt-6.1-terra"
    assert u1.in_tok == 3150 and u1.cached_tok == 3000 and u1.out_tok == 40
    assert u1.usd == pytest.approx(0.000500, abs=1e-9)

    # u2: echoed "fast" -> 2x: (100*1 + 3100*0.05 + 20*5)/1e6 * 2 = 355/1e6 * 2 = 0.000710
    assert u2.model == "gpt-6.1-terra-priority"
    assert u2.usd == pytest.approx(0.000710, abs=1e-9)

    # Closing WS cleanly closes the pooled socket
    assert llm.ws.idle_count == 1
    llm.close_ws()
    assert llm.ws.idle_count == 0
    assert sockets[0].closed is True


def test_terra_spend_billing_normal_priority_and_downgraded_echo() -> None:
    def _make_llm(tier_echo: str) -> BrainLLM:
        evs = _openai_events(
            {"steps": [{"op": "scroll", "amount": 3}], "done": True},
            service_tier=tier_echo,
            in_tok=1_000_000,
            cached_tok=400_000,
            out_tok=100_000,
        )
        return BrainLLM(
            DualKeys(),
            FakeTransport([]),  # type: ignore[arg-type]
            ws_connect=lambda _u, _h, _t: FakeWS([evs]),
        )

    # Base: 600k * $1.00 + 400k * $0.05 + 100k * $5.00 = $0.60 + $0.02 + $0.50 = $1.12
    _, u_def = _make_llm("default").plan(TERRA, "scroll")
    assert u_def.usd == pytest.approx(1.12, abs=1e-9)

    _, u_fast = _make_llm("fast").plan(TERRA_PRIORITY, "scroll")
    assert u_fast.usd == pytest.approx(2.24, abs=1e-9)

    _, u_prio = _make_llm("priority").plan(TERRA_PRIORITY, "scroll")
    assert u_prio.usd == pytest.approx(2.24, abs=1e-9)

    # If priority request is echoed as "default", bill at 1x (follows echoed tier)
    _, u_down = _make_llm("default").plan(TERRA_PRIORITY, "scroll")
    assert u_down.usd == pytest.approx(1.12, abs=1e-9)

    # Reservation is 2x for TERRA_PRIORITY
    assert TERRA_PRIORITY.worst_usd(4000, 1600) == pytest.approx(2.0 * TERRA.worst_usd(4000, 1600), abs=1e-9)


# ── 4. Concurrent speculative + real-turn socket isolation ──

def test_terra_ws_concurrent_calls_isolate_sockets() -> None:
    gate = threading.Event()
    entered = threading.Event()
    sockets: list[FakeWS] = []

    def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
        idx = len(sockets)
        if idx == 0:
            def _block() -> dict[str, Any]:
                entered.set()
                gate.wait(timeout=3.0)
                return {"type": "response.output_text.delta", "delta": '{"steps":[{"op":"scroll","amount":1}],"done":true}'}
            ws = FakeWS([[
                {"type": "response.created", "response": {"status": "in_progress", "service_tier": "default"}},
                _block,
                {"type": "response.completed", "response": {"status": "completed", "service_tier": "default", "usage": {}}},
            ]])
        else:
            ws = FakeWS([_openai_events({"steps": [{"op": "scroll", "amount": 9}], "done": True})])
        sockets.append(ws)
        return ws

    llm = BrainLLM(DualKeys(), FakeTransport([]), ws_connect=_connect)  # type: ignore[arg-type]
    out: dict[str, Plan] = {}

    def _spec() -> None:
        out["spec"] = llm.plan(TERRA, "speculative")[0]

    t = threading.Thread(target=_spec)
    t.start()
    assert entered.wait(timeout=2.0)
    # Real turn starts while speculative call holds socket 0 -> leases isolated socket 1 cleanly!
    out["real"] = llm.plan(TERRA, "real turn")[0]
    gate.set()
    t.join(timeout=2.0)

    assert len(sockets) == 2
    assert out["spec"].steps[0].amount == 1
    assert out["real"].steps[0].amount == 9
    assert llm.ws.idle_count == 2
    llm.close_ws()
    assert all(s.closed for s in sockets)


# ── 5. Auto-reconnect on idle drop/EOF & stall/5xx retryable ProviderError ──

def test_terra_ws_auto_reconnects_on_idle_drop() -> None:
    sockets: list[FakeWS] = []

    def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
        if not sockets:
            # Socket 1 succeeds on call 1, then drops with EOF when reused for call 2
            ws = FakeWS([
                _openai_events({"steps": [{"op": "scroll", "amount": 2}], "done": True}),
                EOFError("server closed idle ws"),
            ])
        else:
            ws = FakeWS([_openai_events({"steps": [{"op": "scroll", "amount": 7}], "done": True})])
        sockets.append(ws)
        return ws

    llm = BrainLLM(DualKeys(), FakeTransport([]), ws_connect=_connect)  # type: ignore[arg-type]
    p1, _ = llm.plan(TERRA, "first")
    assert p1.steps[0].amount == 2 and len(sockets) == 1

    # Call 2 hits EOF on idle socket 1 -> auto-reconnects transparently to socket 2 and succeeds!
    p2, _ = llm.plan(TERRA, "second")
    assert p2.steps[0].amount == 7 and len(sockets) == 2
    assert sockets[0].closed is True and sockets[1].closed is False


def test_terra_ws_stall_and_5xx_retry_in_voice_brain() -> None:
    async def go() -> None:
        attempts = 0

        def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return FakeWS([[TimeoutError("recv stalled")]])
            return FakeWS([_openai_events({"steps": [{"op": "scroll", "amount": 4}], "done": True},
                                          service_tier="fast", in_tok=1000, cached_tok=500, out_tok=50)])

        llm = BrainLLM(DualKeys(), FakeTransport([]), ws_connect=_connect)  # type: ignore[arg-type]
        desk = FakeDesk()
        bus = EventBus()
        spend = SpendMeter(2.0)
        rec = FakeRecorder()
        b = VoiceBrain(desk, llm, bus, spend, fast=TERRA_PRIORITY, recorder=rec, fast_lane=False)
        task = b.hear("scroll down a bit")
        assert task is not None
        await task
        assert attempts == 2
        assert ("scroll", 4) in desk.calls
        assert any("Slow response" in ev["text"] for ev in kinds(bus, "say"))
        assert any(k == "brain.plan_retry" and d.get("model") == "gpt-6.1-terra-priority" for k, d in rec.events)
        assert spend.by_source["gpt-6.1-terra-priority"] > 0

    asyncio.run(go())

    # 5xx server_error event on WS maps to retryable ProviderError
    ws_5xx = FakeWS([[{
        "type": "response.failed",
        "response": {
            "status": "failed",
            "error": {"code": "server_error", "message": "upstream overloaded"},
        },
    }]])
    llm2 = BrainLLM(DualKeys(), FakeTransport([]), ws_connect=lambda _u, _h, _t: ws_5xx)  # type: ignore[arg-type]
    with pytest.raises(ProviderError) as exc:
        llm2.plan(TERRA, "test")
    assert exc.value.retryable is True and exc.value.status == 500

    # Handshake 503 status maps to retryable ProviderError
    class _FakeResp:
        status_code = 503

    class _FakeHandshakeErr(Exception):
        response = _FakeResp()

    llm3 = BrainLLM(
        DualKeys(),
        FakeTransport([]),  # type: ignore[arg-type]
        ws_connect=lambda _u, _h, _t: (_ for _ in ()).throw(_FakeHandshakeErr("503")),
    )
    with pytest.raises(ProviderError) as exc3:
        llm3.plan(TERRA, "test")
    assert exc3.value.retryable is True and exc3.value.status == 503


# ── 6. Missing OpenAI key handling ──

def test_missing_openai_key_handled_gracefully(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    store = SettingsStore(cfg)

    async def go() -> None:
        # Direct BrainLLM.plan with TERRA raises clean auth ProviderError (not retryable)
        llm_no_key = BrainLLM(DualKeys(anthropic=True, openai=False), FakeTransport([]))  # type: ignore[arg-type]
        with pytest.raises(ProviderError) as exc:
            llm_no_key.plan(TERRA, "scroll down")
        assert exc.value.kind == "auth" and not exc.value.retryable

        # VoiceBrain surfaces a clear HUD notice instead of crashing
        bus = EventBus()
        b = VoiceBrain(FakeDesk(), llm_no_key, bus, SpendMeter(1.0), fast=TERRA, fast_lane=False)
        t = b.hear("scroll down a bit")
        assert t is not None
        await t
        assert any("no OpenAI key" in ev["text"] for ev in kinds(bus, "say"))

        # Daemon with missing OpenAI key falls back cleanly to haiku on startup, rejects HUD/CLI Terra switches,
        # reverts HUD, and never overwrites config.json with an unconfigured planner
        d, eng, _desk, hud, rec, _llm = _make_daemon(tmp_path, openai_key=False, settings=store)
        await d.start()
        try:
            assert hud is not None
            assert d.planner == "haiku" and d.brain.fast_model.id == HAIKU.id
            assert d.brain.escalation_model == SONNET
            assert hud.planners[-1] == "haiku"

            hud.emit_upward({"type": "planner_changed", "planner": "terra"})
            assert d.planner == "haiku" and d.brain.fast_model.id == HAIKU.id
            assert hud.planners[-1] == "haiku"  # reverted HUD toggle cleanly
            assert any("no OpenAI key" in ev["text"] for ev in kinds(eng.bus, "say"))
            assert not cfg.exists()  # failed switch never wrote config.json

            r = await send(tmp_path, "planner-terra-priority")
            assert r["ok"] is False and r["planner"] == "haiku" and "OpenAI key" in r["error"]
            assert any(k == "daemon.planner" and d_ev.get("reason") == "no_openai_key" for k, d_ev in rec.events)
        finally:
            await d.shutdown()

        # Startup with saved "terra" in config.json + missing key degrades cleanly to haiku (and SONNET escalation)
        store.set_planner("terra")
        d2, eng2, _desk2, _hud2, _rec2, _llm2 = _make_daemon(tmp_path / "run2", openai_key=False, settings=store)
        assert d2.planner == "haiku" and d2.brain.fast_model.id == HAIKU.id
        assert d2.brain.escalation_model == SONNET
        assert any("no OpenAI key" in ev["text"] for ev in kinds(eng2.bus, "say"))

    asyncio.run(go())


# ── 7. Live switching, speculative invalidation, WS close on Haiku, CLI, and Tier-2/escalation isolation ──

def test_daemon_live_switch_speculative_invalidation_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "config.json"
    store = SettingsStore(cfg)
    ws_sockets: list[FakeWS] = []

    def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
        ws = FakeWS([
            _openai_events({"steps": [{"op": "scroll", "amount": 5}], "done": True}, service_tier="default"),
            _openai_events({"steps": [{"op": "scroll", "amount": 6}], "done": True}, service_tier="fast"),
        ])
        ws_sockets.append(ws)
        return ws

    async def go() -> None:
        d, eng, _desk, hud, rec, llm = _make_daemon(tmp_path, openai_key=True, ws_connect=_connect, settings=store)
        await d.start()
        try:
            assert d.planner == "terra-priority" and d.brain.fast_model == TERRA_PRIORITY
            assert d.brain.escalation_model == TERRA_PRIORITY_MED

            # Plant a cached speculative plan + in-flight speculative task from Terra Fast
            d.brain._spec_plan = SpeculativePlan(
                norm_text="scroll down", raw_text="scroll down", model_id=TERRA_PRIORITY.id,
                plan=plan(step("scroll", amount=1)), usage=Usage(), percept=None,
                ctx=DeskContext(Win("chrome", "Docs", "1", "0x1"), "DP-3"),
                window_address="0x1", window_title="Docs", read_gen=1, created_at=time.monotonic(),
            )
            stale_task = asyncio.create_task(asyncio.sleep(10))
            d.brain._spec_task = stale_task

            # Switch via clickable HUD event -> terra
            assert hud is not None
            hud.emit_upward({"type": "planner_changed", "planner": "terra"})
            await asyncio.sleep(0)
            assert d.planner == "terra" and d.brain.fast_model == TERRA
            assert d.brain.escalation_model == TERRA_PRIORITY_MED
            assert d.brain._spec_plan is None
            assert stale_task.cancelled()
            assert store.load().planner == "terra"
            assert hud.planners[-1] == "terra"
            assert any(k == "daemon.planner" and ev.get("planner") == "terra" and ev.get("ok") for k, ev in rec.events)

            # Warm WS on Terra, then switch to terra-priority via control.sock
            llm.warm(TERRA)
            assert len(ws_sockets) == 1 and not ws_sockets[0].closed
            r = await send(tmp_path, "planner-terra-priority")
            assert r["ok"] is True and r["planner"] == "terra-priority" and r["model"] == TERRA_PRIORITY.id

            st = await send(tmp_path, "status")
            assert st["planner"] == "terra-priority" and st["planner_model"] == "gpt-6.1-terra-priority"
            assert st["escalation_model"] == TERRA_PRIORITY_MED.id

            # Run a real turn on terra-priority -> billed to SpendMeter by_source["gpt-6.1-terra-priority"]
            turn = d.brain.hear("scroll down a bit")
            assert turn is not None
            await turn
            st2 = await send(tmp_path, "status")
            assert st2["by_source"].get("gpt-6.1-terra-priority", 0.0) > 0.0

            # Switch back to haiku -> closes persistent OpenAI WS cleanly and sets escalation to TERRA_PRIORITY!
            r_back = await send(tmp_path, "planner-haiku")
            assert r_back["ok"] is True and r_back["planner"] == "haiku" and d.brain.fast_model == HAIKU
            assert d.brain.escalation_model == TERRA_PRIORITY
            assert all(ws.closed for ws in ws_sockets)
            assert llm.ws.idle_count == 0
            assert store.load().planner == "haiku"
        finally:
            await d.shutdown()

    asyncio.run(go())

    # Offline CLI: popoff ctl planner (get / set / reject) with no daemon running
    offline_rt = tmp_path / "no-daemon"
    offline_cfg = tmp_path / "offline-config.json"
    assert ctl_value("planner", None, runtime_dir=offline_rt, settings_path=offline_cfg) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "planner": "terra-priority", "daemon": False}

    assert ctl_value("planner", "terra", runtime_dir=offline_rt, settings_path=offline_cfg) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "planner": "terra", "daemon": False}
    assert SettingsStore(offline_cfg).load().planner == "terra"

    assert ctl_value("planner", "terra-priority", runtime_dir=offline_rt, settings_path=offline_cfg) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "planner": "terra-priority", "daemon": False}
    assert SettingsStore(offline_cfg).load().planner == "terra-priority"

    assert ctl_value("planner", "ultra-fast", runtime_dir=offline_rt, settings_path=offline_cfg) == 2
    assert "planner must be one of" in capsys.readouterr().err

    # Argparse accepts `ctl planner` with or without value
    ns1 = cli_parser().parse_args(["ctl", "planner"])
    assert ns1.command == "planner" and ns1.value is None
    ns2 = cli_parser().parse_args(["ctl", "planner", "terra-priority"])
    assert ns2.command == "planner" and ns2.value == "terra-priority"


def test_tier2_grounder_and_tier1_decider_stay_pinned() -> None:
    cfg = DaemonConfig()
    assert cfg.grounder == "claude-haiku-5-5"
    assert cfg.decider == DEFAULT_DECIDER == "gemini-decision-2"
    # Switching fast planner models never alters SONNET escalation or Tier-2/Tier-1 defaults
    assert planner_model("haiku") == HAIKU
    assert planner_model("terra") == TERRA
    assert planner_model("terra-priority") == TERRA_PRIORITY
    assert SONNET.provider == "anthropic" and SONNET.id == "claude-sonnet-5-5"


# ── 8. NO voice switcher ──

def test_voice_utterances_never_switch_planner(tmp_path: Path) -> None:
    phrases = (
        "switch planner to terra",
        "use terra",
        "use terra planner",
        "switch to terra priority",
        "switch to terra fast",
        "use haiku planner",
        "switch planner to haiku",
        "planner terra",
        "enable terra priority",
        "hey pop off switch to terra",
    )
    for text in phrases:
        assert match_local(text) is None, f"voice phrase must never match local command: {text!r}"

    async def go() -> None:
        cfg = tmp_path / "config.json"
        store = SettingsStore(cfg)
        # Stub planner replies with ignore so the brain completes fast without doing anything
        ws_turns = [_openai_events({"ignore": True, "steps": [], "done": True}, service_tier="fast") for _ in phrases]
        d, _eng, _desk, _hud, _rec, _llm = _make_daemon(
            tmp_path,
            ws_connect=lambda _u, _h, _t: FakeWS(list(ws_turns)),
            settings=store,
        )
        await d.start(start_unmuted=True)
        try:
            for text in phrases:
                d._final(_utt(text))
                await d.brain.drain()
                assert d.planner == "terra-priority"
                assert d.brain.fast_model == TERRA_PRIORITY
                assert store.load().planner == "terra-priority"
        finally:
            await d.shutdown()

    asyncio.run(go())


# ── 9. HUD model, IPC, crash recovery replay, and overlaps_rect geometry ──

def test_hud_model_process_planner_ipc_and_geometry(tmp_path: Path) -> None:
    m = HudModel()
    assert m.view(0).planner == "terra-priority"
    assert m.view(0).planner_label == "Terra Fast"

    m.apply({"kind": "hud", "data": {"op": "set_planner", "planner": "haiku"}}, 0)
    assert m.view(0).planner == "haiku" and m.view(0).planner_label == "Haiku"

    m.apply({"kind": "hud", "data": {"op": "set_planner", "planner": "terra"}}, 0)
    assert m.view(0).planner == "terra" and m.view(0).planner_label == "Terra"

    m.apply({"kind": "hud", "data": {"op": "set_planner", "planner": "terra-priority"}}, 0)
    assert m.view(0).planner == "terra-priority" and m.view(0).planner_label == "Terra Fast"

    # Invalid / forbidden values are ignored cleanly
    m.apply({"kind": "hud", "data": {"op": "set_planner", "planner": "ultra-fast"}}, 0)
    assert m.view(0).planner == "terra-priority"

    # Crash-recovery snapshot preserves planner
    snap = m.export_snapshot(0)
    assert snap["planner"] == "terra-priority"
    m2 = HudModel()
    m2.import_snapshot(snap, 0)
    assert m2.view(0).planner == "terra-priority" and m2.view(0).planner_label == "Terra Fast"

    # Next cycle helper
    assert next_hud_planner("haiku") == "terra"
    assert next_hud_planner("terra") == "terra-priority"
    assert next_hud_planner("terra-priority") == "haiku"

    # HudProcess upward event + hello initial sync + conservative _pill_rect geometry
    bus = EventBus()
    mon_dp3 = Monitor("DP-3", GRect(0, 0, 2560, 1440), 0, 1.0, focused=True, active_workspace="1")
    session = Session({}, False, "test")
    hp = HudProcess(session, bus, monitor="DP-3", layout_fn=lambda: Layout((mon_dp3,)))

    seen_upward: list[dict[str, Any]] = []
    hp.on_event(seen_upward.append)
    hp._handle_stdout_line(b'{"type":"planner_changed","planner":"terra"}\n')
    assert hp._mirror.planner == "terra"
    assert seen_upward == [{"type": "planner_changed", "planner": "terra"}]

    # On initial HUD hello, HudProcess replays non-default planner onto the bus
    before_len = len(bus.history)
    hp.on_ack({"op": "hello", "pid": 1234, "monitor": "DP-3"})
    new_evs = [e.to_json() for e in list(bus.history)[before_len:]]
    assert any(
        ev["kind"] == "hud" and ev["data"].get("op") == "set_planner" and ev["data"].get("planner") == "terra"
        for ev in new_evs
    )

    # before any geometry ack, _pill_rect covers the whole fixed-size HUD surface (bar + planner toggle + caption)
    from popoff.hud.layout import SURFACE_W

    pr = hp._pill_rect(mon_dp3.rect, "top-center", False)
    assert pr.w >= SURFACE_W
    assert hp.overlaps_rect(GRect(pr.x2 - 20, 10, 40, 40))
    assert not hp.overlaps_rect(GRect(0, 600, 400, 400))


def test_terra_ws_prewarm_shutdown_and_midstream_partial_billing(tmp_path: Path) -> None:
    sockets: list[FakeWS] = []

    def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
        idx = len(sockets)
        if idx == 0:
            ws = FakeWS([
                _openai_events({"steps": [], "done": True}, service_tier="default", in_tok=3100, cached_tok=0, out_tok=5),
            ])
        else:
            ws = FakeWS([[
                {"type": "response.created", "response": {"status": "in_progress", "service_tier": "fast"}},
                {"type": "response.output_text.delta", "delta": '{"say":"halfway'},
                ConnectionResetError("mid-stream reset"),
            ]])
        sockets.append(ws)
        return ws

    llm = BrainLLM(DualKeys(), FakeTransport([]), ws_connect=_connect)  # type: ignore[arg-type]
    u_warm = llm.prewarm_cache(TERRA)
    assert u_warm.model == "gpt-6.1-terra" and u_warm.in_tok == 3100 and u_warm.usd > 0
    assert llm.ws.idle_count == 1
    assert sockets[0].sent[0]["max_output_tokens"] == 64

    # Force a fresh socket that drops mid-stream -> billed=True, retryable=True, partial Usage populated
    llm.close_ws()
    assert sockets[0].closed is True
    with pytest.raises(ProviderError) as exc:
        llm.plan(TERRA_PRIORITY, "explain this")
    assert exc.value.retryable is True
    assert exc.value.billed is True
    assert exc.value.usage is not None and exc.value.usage.out_tok >= 1 and exc.value.usage.usd > 0

    # Daemon shutdown cleanly closes warm OpenAI WS
    async def go() -> None:
        shut_sockets: list[FakeWS] = []

        def _shut_connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
            ws = FakeWS([])
            shut_sockets.append(ws)
            return ws

        d, _eng, _desk, _hud, _rec, d_llm = _make_daemon(tmp_path, ws_connect=_shut_connect)
        await d.start()
        ok, active, _ = d.set_planner("terra", persist=False)
        assert ok and active == "terra"
        d_llm.warm(TERRA)
        assert len(shut_sockets) == 1 and not shut_sockets[0].closed
        await d.shutdown()
        assert shut_sockets[0].closed is True and d_llm.ws.idle_count == 0

    asyncio.run(go())


def test_terra_ws_voice_brain_streaming_say_and_step1_preresolve() -> None:
    async def go() -> None:
        raw_plan = json.dumps({
            "say": "Checking that setting for you right now on screen.",
            "steps": [
                {"op": "click", "target": "#12 Settings"},
                {"op": "scroll", "amount": 3},
            ],
            "done": True,
        })
        split1 = raw_plan.index("right now")
        split2 = raw_plan.index('{"op": "scroll"')
        chunks = [raw_plan[:split1], raw_plan[split1:split2], raw_plan[split2:]]

        ws = FakeWS([_openai_events({}, chunks=chunks, service_tier="default", in_tok=2000, cached_tok=1500, out_tok=40)])
        llm = BrainLLM(DualKeys(), FakeTransport([]), ws_connect=lambda _u, _h, _t: ws)  # type: ignore[arg-type]

        pre_resolved: list[str] = []

        class PreDesk(FakeDesk):
            async def pre_resolve_step1(self, target: str, _epoch: int, **_kw: Any) -> None:
                pre_resolved.append(target)

        desk = PreDesk()
        bus = EventBus()
        spend = SpendMeter(2.0)
        b = VoiceBrain(desk, llm, bus, spend, fast=TERRA, fast_lane=False)
        task = b.hear("what is in settings?")
        assert task is not None
        await task
        assert pre_resolved == ["#12 Settings"]
        assert any(ev.get("streaming") is True for ev in kinds(bus, "say"))
        assert spend.by_source["gpt-6.1-terra"] > 0

    asyncio.run(go())


# ── 10. Review regression tests (prewarm usage, force-close race, 60-min WS lifetime, auth message) ──

def test_prewarm_cache_captures_usage_on_incomplete_and_failed() -> None:
    # 1. response.incomplete (e.g. max_output_tokens=64 hit by reasoning tokens) still bills real usage
    incomplete_evs = [
        {"type": "response.created", "response": {"status": "in_progress", "service_tier": "fast"}},
        {
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "service_tier": "fast",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {
                    "input_tokens": 3100,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 64,
                    "output_tokens_details": {"reasoning_tokens": 64},
                },
            },
        },
    ]
    llm_inc = BrainLLM(
        DualKeys(),
        FakeTransport([]),  # type: ignore[arg-type]
        ws_connect=lambda _u, _h, _t: FakeWS([incomplete_evs]),
    )
    u = llm_inc.prewarm_cache(TERRA_PRIORITY)
    # (3100 * $1.00 + 64 * $5.00) / 1e6 * 2 = 3420 / 1e6 * 2 = $0.00684
    assert u.in_tok == 3100 and u.out_tok == 64
    assert u.usd == pytest.approx(0.00684, abs=1e-9)

    # 2. response.failed raises ProviderError carrying the billed usage instead of returning $0
    failed_evs = [
        {"type": "response.created", "response": {"status": "in_progress", "service_tier": "default"}},
        {
            "type": "response.failed",
            "response": {
                "status": "failed",
                "service_tier": "default",
                "error": {"code": "server_error", "message": "boom"},
                "usage": {
                    "input_tokens": 2000,
                    "input_tokens_details": {"cached_tokens": 1000},
                    "output_tokens": 10,
                },
            },
        },
    ]
    llm_fail = BrainLLM(
        DualKeys(),
        FakeTransport([]),  # type: ignore[arg-type]
        ws_connect=lambda _u, _h, _t: FakeWS([failed_evs]),
    )
    with pytest.raises(ProviderError) as exc:
        llm_fail.prewarm_cache(TERRA)
    assert exc.value.billed is True and exc.value.usage is not None
    # (1000 * $1.00 + 1000 * $0.05 + 10 * $5.00) / 1e6 = 1100 / 1e6 = $0.0011
    assert exc.value.usage.usd == pytest.approx(0.0011, abs=1e-9)


def test_force_close_during_inflight_reused_ws_does_not_reconnect_or_leak() -> None:
    in_recv = threading.Event()
    unblock = threading.Event()
    sockets: list[FakeWS] = []

    class _BlockingWS(FakeWS):
        def recv(self, timeout: float | None = None) -> str:
            in_recv.set()
            unblock.wait(timeout=3.0)
            raise ConnectionResetError("closed by shutdown")

        def close(self) -> None:
            super().close()
            unblock.set()

    def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
        ws = _BlockingWS([[]])
        sockets.append(ws)
        return ws

    pool = OpenAIResponsesWS(ws_connect=_connect)
    # Warm socket 1 so the next request() leases a *reused* socket
    pool.warm({"Authorization": "Bearer sk-test"})
    assert len(sockets) == 1 and pool.idle_count == 1

    caught: list[BaseException] = []

    def _run_req() -> None:
        try:
            pool.request(
                {"type": "response.create", "model": "gpt-6.1-terra", "service_tier": "default"},
                {"Authorization": "Bearer sk-test"},
                stall_s=5.0,
                on_event=lambda _t, _o: None,
            )
        except BaseException as e:  # noqa: BLE001
            caught.append(e)

    t = threading.Thread(target=_run_req)
    t.start()
    assert in_recv.wait(timeout=2.0)

    # Shutdown while blocked in recv() on reused socket 1
    pool.close_all(force=True)
    t.join(timeout=2.0)

    assert len(caught) == 1 and isinstance(caught[0], ProviderError)
    assert not caught[0].retryable
    assert len(sockets) == 1  # NEVER opened a 2nd socket
    assert len(sockets[0].sent) == 1  # NEVER resent response.create
    assert sockets[0].closed is True
    assert pool.idle_count == 0 and pool.active_count == 0

    # Pool stays closed for any subsequent warm/request
    assert pool.warm({"Authorization": "Bearer sk-test"}) == 0.0
    assert len(sockets) == 1 and pool.idle_count == 0


def test_ws_60min_lifetime_proactive_retire_and_limit_reached_retry() -> None:
    # Part A: proactive max-age retirement before 60-minute ceiling
    now_t = [1000.0]
    sockets: list[FakeWS] = []

    def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
        ws = FakeWS([
            _openai_events({"steps": [{"op": "scroll", "amount": 1}], "done": True}),
            _openai_events({"steps": [{"op": "scroll", "amount": 2}], "done": True}),
        ])
        sockets.append(ws)
        return ws

    llm = BrainLLM(DualKeys(), FakeTransport([]), ws_connect=_connect)  # type: ignore[arg-type]
    llm.ws = OpenAIResponsesWS(max_age_s=OPENAI_WS_MAX_AGE_S, clock=lambda: now_t[0], ws_connect=_connect)

    llm.plan(TERRA, "turn 1")
    assert len(sockets) == 1 and not sockets[0].closed

    # At +49 min (< 50 min), same warm socket is reused
    now_t[0] += 49 * 60.0
    llm.plan(TERRA, "turn 2")
    assert len(sockets) == 1 and not sockets[0].closed

    # At +51 min (>= 50 min), socket 1 is proactively retired and socket 2 is opened cleanly
    now_t[0] += 2 * 60.0
    llm.plan(TERRA, "turn 3")
    assert len(sockets) == 2 and sockets[0].closed is True and not sockets[1].closed

    # Part B: reactive websocket_connection_limit_reached (status 400) discards socket + retries cleanly in VoiceBrain
    async def go() -> None:
        limit_sockets: list[FakeWS] = []

        def _limit_connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
            if not limit_sockets:
                ws = FakeWS([[{
                    "type": "error",
                    "status": 400,
                    "error": {
                        "type": "invalid_request_error",
                        "code": "websocket_connection_limit_reached",
                        "message": "WebSocket connection limit of 60 minutes reached.",
                    },
                }]])
            else:
                ws = FakeWS([_openai_events({"steps": [{"op": "scroll", "amount": 8}], "done": True})])
            limit_sockets.append(ws)
            return ws

        llm2 = BrainLLM(DualKeys(), FakeTransport([]), ws_connect=_limit_connect)  # type: ignore[arg-type]
        desk = FakeDesk()
        bus = EventBus()
        b = VoiceBrain(desk, llm2, bus, SpendMeter(2.0), fast=TERRA, fast_lane=False)
        task = b.hear("scroll down a bit")
        assert task is not None
        await task
        assert len(limit_sockets) == 2
        assert limit_sockets[0].closed is True
        assert ("scroll", 8) in desk.calls
        assert not any("Brain error" in ev["text"] for ev in kinds(bus, "say"))

    asyncio.run(go())


def test_openai_auth_rejection_says_auth_failed_not_no_key() -> None:
    async def go() -> None:
        # 1. HTTP 401 WS handshake rejection with a present OpenAI key
        class _Resp401:
            status_code = 401

        class _Err401(Exception):
            response = _Resp401()

        llm_401 = BrainLLM(
            DualKeys(anthropic=True, openai=True),
            FakeTransport([]),  # type: ignore[arg-type]
            ws_connect=lambda _u, _h, _t: (_ for _ in ()).throw(_Err401("Unauthorized")),
        )
        bus1 = EventBus()
        b1 = VoiceBrain(FakeDesk(), llm_401, bus1, SpendMeter(1.0), fast=TERRA, fast_lane=False)
        t1 = b1.hear("scroll down a bit")
        assert t1 is not None
        await t1
        says1 = [ev["text"] for ev in kinds(bus1, "say")]
        assert any("OpenAI auth failed" in s for s in says1)
        assert not any("no OpenAI key" in s for s in says1)

        # 2. WS error event with invalid_api_key / status 403
        ws_403 = FakeWS([[{
            "type": "error",
            "status": 403,
            "error": {"code": "invalid_api_key", "message": "Incorrect API key provided"},
        }]])
        llm_403 = BrainLLM(
            DualKeys(anthropic=True, openai=True),
            FakeTransport([]),  # type: ignore[arg-type]
            ws_connect=lambda _u, _h, _t: ws_403,
        )
        bus2 = EventBus()
        b2 = VoiceBrain(FakeDesk(), llm_403, bus2, SpendMeter(1.0), fast=TERRA, fast_lane=False)
        t2 = b2.hear("scroll down a bit")
        assert t2 is not None
        await t2
        says2 = [ev["text"] for ev in kinds(bus2, "say")]
        assert any("OpenAI auth failed" in s for s in says2)
        assert not any("no OpenAI key" in s for s in says2)

    asyncio.run(go())



