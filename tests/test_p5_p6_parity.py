"""Comprehensive behavioral tests for Milestone P5 (P5.1–P5.4) and remaining Milestone P6 (P6.2, P6.4).

Zero live desktop/screen/mouse/keyboard/Chrome/audio/systemd side effects: every test runs headlessly against fakes
or synthetic Pillow images and fails if the underlying feature is reverted.
"""
from __future__ import annotations

import asyncio
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from popoff.actuate.actuator import Paused
from popoff.brain.brain import DeskContext, EngineDesk, Outcome, VoiceBrain, Win
from popoff.brain.llm import HAIKU, SONNET, BrainLLM
from popoff.brain.perceive import Perception
from popoff.brain.plan import PLAN_SCHEMA, PlanError, Step, needs_confirm, parse_plan
from popoff.brain.router import is_complex_workflow, route_initial_model
from popoff.brain.spend import SpendMeter
from popoff.capture.grim import encode_frame
from popoff.capture.redact import PrivacyPolicy, redact_image
from popoff.capture.screencopy import NativeSource
from popoff.cli import main as cli_main
from popoff.core.bus import EventBus
from popoff.core.epoch import EpochClock, StaleEpoch
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, FastPath, Frame, GPoint, GRect, Monitor, Usage
from popoff.daemon import Daemon
from popoff.doctor import format_doctor_table, install_service, render_systemd_unit, run_doctor
from popoff.hypr.geometry import Layout
from popoff.hypr.ipc import _monitor
from popoff.models.creds import Secret
from popoff.voice.gate import GateConfig, LoudnessGate
from popoff.voice.pipeline import VoicePipeline, stop_word
from popoff.voice.stt import Utterance
from popoff.voice.tts import CloudTts
from popoff.voice.turn_decider import (SAFE_SPECULATIVE_FAST, TurnDecider, extract_safe_lead_clause,
                                       is_same_or_prefix_final)


# ── Shared minimal fakes (pure in-memory, zero host side effects) ──

class _FakeKeys:
    def __init__(self, providers: dict[str, str] | None = None) -> None:
        self._p = providers if providers is not None else {
            "anthropic": "sk-ant-test-key-1234567890",
            "google": "AIzaTestKey123456789012345",
            "openai": "sk-proj-test-key-1234567890",
        }

    def get(self, p: str) -> Secret | None:
        v = self._p.get(p)
        return Secret(v, f"fake:{p}") if v else None

    def status(self) -> list[Any]:
        from popoff.models.creds import KeyStatus
        return [KeyStatus(p, bool(v), f"fake:{p}" if v else "") for p, v in self._p.items()]


def _anthropic_keys() -> _FakeKeys:
    return _FakeKeys({"anthropic": "sk-ant-test-key-1234567890"})


class _FakeTransport:
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.payloads: list[dict[str, Any]] = []
        self.urls: list[str] = []

    def warm(self, url: str, headers: dict[str, str]) -> float:
        return 1.0

    def post_json(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
        self.urls.append(url)
        self.payloads.append(body)
        if not self.replies:
            raise AssertionError(f"unexpected extra HTTP call #{len(self.payloads)} to {url}")
        r = self.replies.pop(0)
        if "usage" in r or "answers" in r:
            return r, 40.0, 55.0
        return {
            "content": [{"type": "text", "text": json.dumps(r)}],
            "usage": {"input_tokens": 50, "cache_read_input_tokens": 2000, "output_tokens": 25},
        }, 40.0, 55.0


class _FakeDesk:
    def __init__(self, ctx: DeskContext | None = None, *, fail: set[str] | None = None,
                 no_change: set[str] | None = None, paused: bool = False,
                 percept: Perception | None = None, fast_map: dict[str, FastPath] | None = None) -> None:
        self.epoch = EpochClock()
        self.dry = False
        self.ctx = ctx or DeskContext(
            Win("google-chrome", "Docs - Google Chrome", "1", "0x1", [0, 0, 1200, 800]),
            "DP-3",
            [Win("google-chrome", "Docs - Google Chrome", "1", "0x1", [0, 0, 1200, 800]),
             Win("discord", "Discord", "2", "0x2", [0, 0, 1200, 800])],
        )
        self.fail = set(fail or ())
        self.no_change = set(no_change or ())
        self.paused = paused
        self.resumed = 0
        self.percept = percept
        self.fast_map = dict(fast_map or {})
        self.calls: list[tuple[Any, ...]] = []
        self.wait_for_calls: list[tuple[str, int, str]] = []
        self.wait_for_ticks = 0
        self.wait_for_succeed_at: int | None = None

    def resume(self) -> None:
        self.paused = False
        self.resumed += 1

    def context(self) -> DeskContext:
        return self.ctx

    def cancel(self, reason: str) -> int:
        return self.epoch.bump(reason)

    def match_fast(self, text: str, epoch: int) -> FastPath | None:
        low = " ".join(text.strip().lower().split())
        if low in self.fast_map:
            fp = self.fast_map[low]
            return FastPath(fp.name, dict(fp.args), epoch)
        return None

    async def perceive(self, need: Any) -> Perception:
        if self.percept is not None:
            return self.percept
        return Perception(ui=["button 'Save'"], ui_count=1, ui_source="warm")

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None,
                    **kw: Any) -> Outcome:
        self.epoch.check(epoch)
        if self.paused:
            raise Paused("paused")
        if gate is not None:
            from popoff.core.types import StepResult
            sr = StepResult(epoch, True, "tier1", target=GRect(10, 10, 80, 30), target_label=f"button '{target}'")
            if not await gate(sr):
                return Outcome(False, "declined", declined=True)
        self.calls.append(("click", target))
        if target in self.fail:
            return Outcome(False, "target not found")
        settle = "no_change" if target in self.no_change else "changed"
        return Outcome(True, "ok", GRect(10, 10, 80, 30), f"button '{target}'", settle, acted=not highlight_only)

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
        self.epoch.check(epoch)
        if self.paused:
            raise Paused("paused")
        self.calls.append(("fast", name, dict(args)))
        return Outcome(True, f"{name} ok", acted=True)

    async def type_text(self, text: str, epoch: int, mode: str = "insert") -> Outcome:
        self.epoch.check(epoch)
        if self.paused:
            raise Paused("paused")
        self.calls.append(("type", text))
        return Outcome(True, "typed", acted=True)

    async def key(self, keys: list[str], epoch: int, **kw: Any) -> Outcome:
        self.epoch.check(epoch)
        if self.paused:
            raise Paused("paused")
        self.calls.append(("key", "+".join(keys)))
        return Outcome(True, "keyed", acted=True)

    async def scroll(self, amount: int, epoch: int, target: str = "", bill: Any = None, **kw: Any) -> Outcome:
        self.epoch.check(epoch)
        if self.paused:
            raise Paused("paused")
        self.calls.append(("scroll", amount, target))
        return Outcome(True, "scrolled", acted=True)

    async def wait_for(self, target: str, timeout_ms: int, epoch: int, *, kind: str = "",
                       hold_fn: Any = None, poll_s: float = 0.02) -> Outcome:
        self.wait_for_calls.append((target, timeout_ms, kind))
        deadline = time.monotonic() + timeout_ms / 1000.0
        while True:
            self.epoch.check(epoch)
            if self.paused:
                raise Paused("paused")
            if hold_fn is not None:
                await hold_fn()
            self.wait_for_ticks += 1
            if self.wait_for_succeed_at is not None and self.wait_for_ticks >= self.wait_for_succeed_at:
                return Outcome(True, f"appeared after tick {self.wait_for_ticks}: {target}")
            rem = deadline - time.monotonic()
            if rem <= 0:
                return Outcome(False, f"Timed out waiting for {target!r}")
            await asyncio.sleep(min(poll_s, rem))


class _FakeActuator:
    def __init__(self, paused: bool = False) -> None:
        self.paused = paused


class _FakeEngine:
    def __init__(self, desk: _FakeDesk) -> None:
        self.desk = desk
        self.epoch = desk.epoch
        self.bus = EventBus()
        self.actuator = _FakeActuator(paused=desk.paused)
        self.state = "paused_by_human" if desk.paused else "muted"
        self.rest_fn: Any = None
        self.events = None
        self.warm = None
        self.ipc = None
        self.capture = None

    def set_state(self, st: str) -> None:
        self.state = st

    def resume(self) -> None:
        self.actuator.paused = False
        self.desk.resume()
        if self.rest_fn is not None:
            self.set_state(self.rest_fn())

    def cancel(self, reason: str) -> int:
        return self.epoch.bump(reason)

    def panic(self) -> None:
        self.actuator.paused = True
        self.epoch.bump("panic")


class _FakeSource:
    running = False

    async def start(self) -> None:
        self.running = True

    async def stop(self) -> None:
        self.running = False

    async def frames(self):
        if False:
            yield b""


class _FakeStt:
    connected = False
    on_partial: Any = None
    on_final: Any = None

    def __init__(self) -> None:
        self._seq = 0

    async def warm(self) -> None:
        self.connected = True

    async def close(self) -> None:
        self.connected = False

    def begin(self) -> int:
        self._seq += 1
        return self._seq

    def send(self, data: bytes) -> None:
        pass

    def end(self) -> None:
        pass

    def abort(self) -> None:
        pass


def _make_frame(w: int = 640, h: int = 360, crop: GRect | None = None, color: tuple[int, int, int] = (30, 40, 50)) -> Frame:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return Frame(buf.getvalue(), crop or GRect(0, 0, w, h), w, h, 5.0, 2.0)


def _utt(uid: int, text: str, *, began: float | None = None, ended: float | None = None,
         final: bool = False) -> Utterance:
    b = time.monotonic() if began is None else began
    return Utterance(id=uid, began=b, ended=ended, finals=[text] if final else [], interim="" if final else text)


def _plan(*steps: dict[str, Any], say: str = "", done: bool = True, ignore: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"steps": list(steps), "done": done}
    if say:
        out["say"] = say
    if ignore:
        out["ignore"] = True
    return out


# ── 0. Live Anthropic Schema Limit Guard ──

def test_plan_schema_respects_anthropic_optional_param_limit_and_parses_both_forms() -> None:
    def count_optional(schema: dict[str, Any]) -> int:
        total = 0
        if schema.get("type") == "object":
            req = set(schema.get("required") or ())
            props = schema.get("properties") or {}
            for k, v in props.items():
                if k not in req:
                    total += 1
                total += count_optional(v)
        elif schema.get("type") == "array" and isinstance(schema.get("items"), dict):
            total += count_optional(schema["items"])
        return total

    # Anthropic rejects > 24 optional parameters with HTTP 400.
    assert count_optional(PLAN_SCHEMA) <= 20

    # Both args-packed (compact schema) and flat (legacy/backwards compat) forms parse identically.
    p_args = parse_plan({
        "done": True,
        "steps": [
            {"op": "click", "target": "Open link", "args": json.dumps({"modifiers": ["ctrl"]})},
            {"op": "key", "keys": ["space"], "args": json.dumps({"hold_ms": 500})},
            {"op": "annotate", "target": "Dark mode", "text": "Step 1",
             "args": json.dumps({"kind": "step", "number": 1, "color": "red", "id": "s1"})},
            {"op": "checklist", "text": "Guide", "args": json.dumps({"items": ["One", "Two"]})},
            {"op": "overlay_style", "args": json.dumps({"color": "red", "size": "bigger"})},
            {"op": "wait_for", "target": "Upload complete", "amount": 9000,
             "args": json.dumps({"kind": "text"})},
        ],
    })
    assert p_args.steps[0].modifiers == ["ctrl"]
    assert p_args.steps[1].hold_ms == 500
    assert p_args.steps[2].kind == "step" and p_args.steps[2].number == 1 and p_args.steps[2].color == "red"
    assert p_args.steps[3].items == ["One", "Two"]
    assert p_args.steps[4].color == "red" and p_args.steps[4].size == "bigger"
    assert p_args.steps[5].op == "wait_for" and p_args.steps[5].amount == 9000

    # Timeout clamping for wait_for (max 15 s)
    p_cap = parse_plan({"done": True, "steps": [{"op": "wait_for", "target": "Done", "amount": 60_000}]})
    assert p_cap.steps[0].amount == 15_000
    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "wait_for", "target": ""}]})


# ── P5.1 Live Streaming-Partial Decision Model ──

def test_p5_1_turn_decider_deterministic_and_safe_clause_guards() -> None:
    def fake_match(clause: str) -> FastPath | None:
        low = clause.lower().strip()
        if low == "switch to workspace 2":
            return FastPath("workspace", {"id": 2}, 1)
        if low == "open chrome":
            return FastPath("launch_app", {"app": "chrome"}, 1)
        if low == "switch to the twitch tab":
            return FastPath("switch_tab", {"query": "Twitch"}, 1)
        if low == "close chrome":
            return FastPath("window_action", {"action": "close", "app": "chrome"}, 1)
        if low == "mute discord":
            return FastPath("app_audio", {"app": "discord", "mute": True}, 1)
        return None

    td = TurnDecider(decide_fn=lambda _p, _a: ("WAIT", 0.9, Usage("fake", 10, 0, 0, 0.0)))

    # Complete Tier 0 command -> ACT_NOW at 0 ms (deterministic)
    d1 = td.evaluate("switch to workspace 2", match_fast=fake_match)
    assert d1.action == "ACT_NOW" and d1.source == "deterministic" and d1.fast is not None and d1.fast.name == "workspace"

    # Safe reversible lead clause -> START_CLAUSE
    d2 = td.evaluate("open Chrome and", match_fast=fake_match)
    assert d2.action == "START_CLAUSE" and d2.fast is not None and d2.fast.name == "launch_app"
    d3 = td.evaluate("switch to the Twitch tab and click mute", match_fast=fake_match)
    assert d3.action == "START_CLAUSE" and d3.fast is not None and d3.fast.name == "switch_tab"

    # Non-safe / mutating / destructive lead clause must NEVER trigger START_CLAUSE!
    assert extract_safe_lead_clause("close Chrome and open Firefox", fake_match) is None
    assert extract_safe_lead_clause("mute Discord and scroll down", fake_match) is None
    d_mut = td.evaluate("close Chrome and", match_fast=fake_match)
    assert d_mut.action == "WAIT"

    # Hesitation / incomplete -> WAIT
    assert td.evaluate("click... uh...", match_fast=fake_match).action == "WAIT"
    assert td.evaluate("set the volume on", match_fast=fake_match).action == "WAIT"
    assert td.evaluate("send an email to", match_fast=fake_match).action == "WAIT"


def test_p5_1_turn_decider_model_wire_and_budget_fallback() -> None:
    # Gemini Decisions API wire parsing
    t_gem = _FakeTransport([{"answers": {"turn": {"probabilities": {"ACT_NOW": 0.94, "WAIT": 0.06}}},
                             "usage": {"total_input_tokens": 120}}])
    spend = SpendMeter(1.0)
    td = TurnDecider(_FakeKeys(), t_gem, model_id="gemini-decision-1", spend=spend)
    dec = td.evaluate("click Save changes")
    assert dec.action == "ACT_NOW" and dec.source == "model" and dec.confidence == pytest.approx(0.94)
    assert spend.spent > 0

    # OpenAI Decisions API wire parsing
    t_oai = _FakeTransport([{"answers": [{"name": "turn", "probabilities": [{"value": "IGNORE", "probability": 0.91}]}],
                             "usage": {"input_tokens": 90, "output_tokens": 0}}])
    td_oai = TurnDecider(_FakeKeys(), t_oai, model_id="openai-luna-decisions")
    dec2 = td_oai.evaluate("yeah I'll be down for dinner in five minutes")
    assert dec2.action == "IGNORE" and dec2.source == "model"

    # Direct imperative is never dropped as IGNORE even if model says IGNORE
    td_bad = TurnDecider(decide_fn=lambda _p, _a: ("IGNORE", 0.99, Usage("fake", 10, 0, 0, 0.0)))
    assert td_bad.evaluate("click the Submit button").action == "WAIT"

    # Budget exhaustion degrades cleanly to WAIT (falls back to normal 700 ms end-of-speech)
    dry_spend = SpendMeter(0.00001)
    dry_spend.charge(0.00001, "used")
    td_cap = TurnDecider(decide_fn=lambda _p, _a: ("ACT_NOW", 0.99, Usage("fake", 10, 0, 0, 0.0)), spend=dry_spend)
    dec_cap = td_cap.evaluate("click Save changes")
    assert dec_cap.action == "WAIT" and dec_cap.source == "fallback"


def test_p5_1_daemon_act_now_dedup_and_start_clause_speculative_execution(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk(fast_map={
            "switch to workspace 2": FastPath("workspace", {"id": 2}, 1),
            "focus discord": FastPath("focus_window", {"app": "discord"}, 1),
        })
        eng = _FakeEngine(desk)
        t = _FakeTransport([_plan({"op": "click", "target": "the mute button"})])
        llm = BrainLLM(_anthropic_keys(), t)  # type: ignore[arg-type]
        spend = SpendMeter(2.0)
        brain = VoiceBrain(desk, llm, eng.bus, spend)
        voice = VoicePipeline(_FakeSource(), LoudnessGate(), _FakeStt())
        td = TurnDecider(decide_fn=lambda _p, _a: ("WAIT", 0.9, Usage("fake", 10, 0, 0, 0.0)))
        d = Daemon(eng, voice, brain, spend, tmp_path, turn_decider=td)
        d.turn_debounce_ms = 10
        await d.start(start_unmuted=True)
        try:
            # 1) ACT_NOW fires on live partial BEFORE final, and final is deduplicated!
            voice.open_utts.add(1)
            u1 = _utt(1, "switch to workspace 2")
            voice._partial(u1)
            await asyncio.sleep(0.05)
            await brain.drain()
            assert desk.calls == [("fast", "workspace", {"id": 2})]

            # Matching final arrives 500 ms later -> MUST NOT re-execute!
            u1_final = _utt(1, "Switch to workspace 2.", began=u1.began, ended=time.monotonic(), final=True)
            voice._final(u1_final)
            await asyncio.sleep(0.03)
            await brain.drain()
            assert desk.calls == [("fast", "workspace", {"id": 2})]

            # 2) START_CLAUSE executes ONLY safe focus_window speculatively, and final passes pre_executed to planner!
            desk.calls.clear()
            voice.open_utts.add(2)
            u2 = _utt(2, "focus Discord and")
            voice._partial(u2)
            await asyncio.sleep(0.05)
            assert desk.calls == [("fast", "focus_window", {"app": "discord"})]

            # Final finishes the sentence -> planner sees focus_window ALREADY ran and runs only the remaining click!
            u2_final = _utt(2, "focus Discord and click the mute button",
                            began=u2.began, ended=time.monotonic(), final=True)
            voice._final(u2_final)
            await asyncio.sleep(0.05)
            await brain.drain()
            assert len(t.payloads) == 1
            user_prompt = t.payloads[0]["messages"][0]["content"]
            assert "ALREADY ran speculatively" in user_prompt and "focus_window" in user_prompt
            # focus_window ran once (speculatively), click ran once (on final) — no duplicate focus!
            assert desk.calls == [("fast", "focus_window", {"app": "discord"}), ("click", "the mute button")]
        finally:
            await d.shutdown()

    asyncio.run(go())


# ── P5.2 Upfront Smart Model Routing ──

def test_p5_2_upfront_frontier_routing_keeps_simple_fast_and_routes_complex_to_sonnet() -> None:
    ctx = DeskContext(
        Win("code", "app.py - VS Code", "1", "0x1"),
        "DP-3",
        [Win("code", "app.py - VS Code", "1", "0x1"),
         Win("firefox", "Docs - Firefox", "1", "0x2"),
         Win("discord", "Discord", "2", "0x3")],
    )
    # Simple commands stay on Haiku (fast)
    for simple in ("click Save", "scroll down", "open Chrome and click Settings", "new tab and search for weather"):
        rd = route_initial_model(simple, ctx, fast=HAIKU, frontier=SONNET)
        assert not rd.use_frontier and rd.model.id == HAIKU.id, f"expected Haiku for {simple!r}, got {rd}"

    # Complex diagnosis / visual analysis / walkthrough / multi-app chains route directly to Sonnet on Round 1
    for complex_req in (
        "what's wrong with this traceback in the terminal?",
        "summarize this article for me",
        "walk me through setting up a new firewall rule here",
        "copy the error from Firefox and paste it into Discord then send a summary",
        "rewrite this paragraph to sound more concise",
    ):
        rd = route_initial_model(complex_req, ctx, fast=HAIKU, frontier=SONNET)
        assert rd.use_frontier and rd.model.id == SONNET.id, f"expected Sonnet for {complex_req!r}, got {rd}"

    # End-to-end VoiceBrain verification: Round 1 hits claude-sonnet-5-5 directly with zero wasted Haiku round!
    async def go() -> None:
        desk = _FakeDesk(ctx=ctx, percept=Perception(ui=[], ui_count=0, text="TypeError: NoneType", images=[("win", _make_frame())]))
        t = _FakeTransport([_plan(say="Line 42 dereferences None.")])
        llm = BrainLLM(_anthropic_keys(), t)  # type: ignore[arg-type]
        brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(2.0), fast_lane=False)
        await brain.hear("what's wrong with this error?")  # type: ignore[misc]
        assert len(t.payloads) == 1
        assert t.payloads[0]["model"] == SONNET.id
        # Vision screenshot attached on Round 1 for frontier diagnosis
        content = t.payloads[0]["messages"][0]["content"]
        assert isinstance(content, list) and content[0]["type"] == "image"

    asyncio.run(go())


# ── P5.3 Dynamic Round Budget, wait_for, Stuck-Loop Detection & Richer Memory ──

def test_p5_3_dynamic_rounds_and_wait_for_polling_and_cancel() -> None:
    async def go() -> None:
        # 1) Complex workflow dynamically scales beyond 4 rounds (runs 6 rounds cleanly)
        desk = _FakeDesk()
        desk.wait_for_succeed_at = 3
        replies = [
            _plan({"op": "click", "target": f"step {i}"}, done=False) for i in range(1, 6)
        ] + [_plan({"op": "wait_for", "target": "Upload complete", "amount": 2000}, done=True)]
        t = _FakeTransport(replies)
        llm = BrainLLM(_anthropic_keys(), t)  # type: ignore[arg-type]
        brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(2.0), max_rounds=4, complex_max_rounds=10, fast_lane=False)
        brain.wait_for_poll_s = 0.01
        await brain.hear("copy the report from Chrome and paste it into Discord then wait until Upload complete")  # type: ignore[misc]
        assert brain.metrics[-1].outcome == "done"
        assert brain.metrics[-1].rounds == 6
        assert desk.wait_for_ticks == 3 and desk.wait_for_calls[0][0] == "Upload complete"

        # 2) wait_for aborts immediately on epoch cancel (barge-in) instead of sleeping through timeout
        desk2 = _FakeDesk()
        desk2.wait_for_succeed_at = 999  # never appears on its own
        t2 = _FakeTransport([_plan({"op": "wait_for", "target": "Never Appears", "amount": 10_000})])
        brain2 = VoiceBrain(desk2, BrainLLM(_anthropic_keys(), t2), EventBus(), SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        brain2.wait_for_poll_s = 0.01
        task = brain2.hear("wait for Never Appears")
        assert task is not None
        await asyncio.sleep(0.05)
        t_cancel = time.monotonic()
        brain2.cancel("voice: stop")
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (time.monotonic() - t_cancel) < 0.5

    asyncio.run(go())


def test_p5_3_stuck_loop_detection_escalates_once_then_stops_cleanly() -> None:
    async def go() -> None:
        # Haiku repeats exact same failing step twice -> stuck-loop detected -> escalates ONCE to Sonnet ->
        # if Sonnet ALSO repeats the exact same failing step, stops cleanly with outcome="stuck" (doesn't spin 10 rounds!)
        desk = _FakeDesk(fail={"the Save button"})
        same_plan = _plan({"op": "click", "target": "the Save button"}, done=False)
        t = _FakeTransport([same_plan, same_plan, same_plan, same_plan, same_plan])
        bus = EventBus()
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), bus, SpendMeter(2.0),  # type: ignore[arg-type]
                           max_rounds=8, complex_max_rounds=10, fast_lane=False)
        await brain.hear("click the Save button")  # type: ignore[misc]
        models = [p["model"] for p in t.payloads]
        assert models == [HAIKU.id, HAIKU.id, SONNET.id]
        # Round 3 Sonnet received explicit STUCK LOOP feedback
        r3_prompt = t.payloads[2]["messages"][0]["content"]
        assert "STUCK LOOP DETECTED" in r3_prompt
        assert brain.metrics[-1].outcome == "stuck"
        says = [ev.data["text"] for ev in bus.history if ev.kind == "say"]
        assert says  # surfaced clear plain-English error card

    asyncio.run(go())


def test_p5_3_richer_session_memory_12_turns_bounded_and_secret_scrubbed() -> None:
    async def go() -> None:
        desk = _FakeDesk()
        t = _FakeTransport([_plan({"op": "scroll", "amount": 1})] * 14)
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), EventBus(), SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        assert brain.history.maxlen == 12
        # Turn with secret value and password-like text must be scrubbed before entering memory prompt
        await brain.hear("my password is SuperSecret99 and key sk-ant-secretvalue1234567890")  # type: ignore[misc]
        for i in range(12):
            await brain.hear(f"scroll step number {i} with some extra context words to test budget")  # type: ignore[misc]
        assert len(brain.history) == 12
        last_prompt = t.payloads[-1]["messages"][0]["content"]
        assert "SuperSecret99" not in last_prompt
        assert "sk-ant-secretvalue1234567890" not in last_prompt
        # App context included in Recent memory
        assert "[google-chrome" in last_prompt
        # Check bounded char budget for Recent: section
        recent_idx = last_prompt.index("Recent:")
        recent_block = last_prompt[recent_idx:last_prompt.index("User says:")]
        assert len(recent_block) <= 2700

    asyncio.run(go())


# ── P5.4 Smarter Side-Chatter, Takeover & Speaker Echo Hygiene ──

def test_p5_4_side_chatter_never_unpauses_human_takeover_and_real_command_does(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk(paused=True)
        eng = _FakeEngine(desk)
        t = _FakeTransport([
            _plan(ignore=True),  # 1) side chatter -> MUST keep actuator.paused == True!
            _plan({"op": "scroll", "amount": 3}),  # 2) real command -> resumes & executes!
        ])
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), eng.bus, SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        voice = VoicePipeline(_FakeSource(), LoudnessGate(), _FakeStt())
        d = Daemon(eng, voice, brain, SpendMeter(2.0), tmp_path)
        await d.start(start_unmuted=True)
        # Simulate human takeover pause
        eng.actuator.paused = True
        desk.paused = True
        d.refresh()
        assert eng.state == "paused_by_human"
        try:
            voice._final(_utt(1, "yeah I'll be down for dinner in five minutes", final=True))
            await asyncio.sleep(0.03)
            await brain.drain()
            assert eng.actuator.paused is True, "side-chatter MUST NOT unpause human takeover!"
            assert eng.state == "paused_by_human"
            assert desk.calls == []

            # Now a real command arrives -> resumes takeover cleanly and executes
            voice._final(_utt(2, "scroll down a little", final=True))
            await asyncio.sleep(0.03)
            await brain.drain()
            assert eng.actuator.paused is False
            assert desk.calls == [("scroll", 3, "")]
        finally:
            await d.shutdown()

    asyncio.run(go())


def test_p5_4_confirm_during_takeover_resumes_and_confirms_without_deadlock(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk()
        eng = _FakeEngine(desk)
        t = _FakeTransport([_plan({"op": "click", "target": "the Delete account button", "destructive": True})])
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), eng.bus, SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        voice = VoicePipeline(_FakeSource(), LoudnessGate(), _FakeStt())
        d = Daemon(eng, voice, brain, SpendMeter(2.0), tmp_path)
        await d.start(start_unmuted=True)
        try:
            voice._final(_utt(1, "delete my account", final=True))
            for _ in range(50):
                if brain.confirming:
                    break
                await asyncio.sleep(0.01)
            assert brain.confirming

            # Human grabbed the mouse/keyboard while confirm dialog is up
            eng.actuator.paused = True
            desk.paused = True
            d.refresh()

            # Saying "go ahead" during simultaneous takeover + confirm cleanly resumes & confirms!
            voice._final(_utt(2, "go ahead", began=time.monotonic(), final=True))
            await asyncio.sleep(0.05)
            await brain.drain()
            assert eng.actuator.paused is False
            assert ("click", "the Delete account button") in desk.calls
            assert brain.metrics[-1].outcome == "done"
        finally:
            await d.shutdown()

    asyncio.run(go())


def test_p5_4_long_side_conversation_does_not_kill_held_task() -> None:
    async def go() -> None:
        desk = _FakeDesk()
        t = _FakeTransport([_plan({"op": "scroll", "amount": 1}, {"op": "scroll", "amount": 2})])
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), EventBus(), SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        # Default max_hold_s exceeds LoudnessGate.max_utterance_ms (30s) so 15s side-chatter never kills at 12s
        assert brain.max_hold_s > 30.0

        # Simulate a short timeout (0.06s) where live TurnDecider marks active speech as IGNORE side-chatter:
        # even if speech stays open > max_hold_s, side_chatter_fn=True prevents killing the task!
        brain.max_hold_s = 0.06
        speaking = [False]
        is_chatter = [False]
        orig_scroll = desk.scroll

        async def slow_first_scroll(amount: int, epoch: int, target: str = "", bill: Any = None, **kw: Any) -> Outcome:
            out = await orig_scroll(amount, epoch, target, bill, **kw)
            if amount == 1:
                speaking[0] = True
                is_chatter[0] = True  # classified IGNORE side-chatter while speaking
            return out

        desk.scroll = slow_first_scroll  # type: ignore[method-assign]
        brain.hold_fn = lambda: speaking[0]
        brain.side_chatter_fn = lambda: is_chatter[0]

        task = brain.hear("scroll twice")
        assert task is not None
        await asyncio.sleep(0.12)
        await task
        assert brain.metrics[-1].outcome == "done"
        assert desk.calls == [("scroll", 1, ""), ("scroll", 2, "")]

    asyncio.run(go())


def test_p5_4_speaker_echo_hygiene_tightens_gate_drops_echo_allows_stop_word(tmp_path: Path) -> None:
    async def go() -> None:
        async def fake_fetch(text: str):
            yield b"\x00\x01" * 100
            await asyncio.sleep(0.3)

        class _FakeProc:
            class _Stdin:
                def write(self, b: bytes) -> None: pass
                async def drain(self) -> None: pass
                def close(self) -> None: pass

            stdin = _Stdin()
            killed = False

            def kill(self) -> None:
                self.killed = True

            async def wait(self) -> int:
                return 0

        proc = _FakeProc()
        tts = CloudTts(_FakeKeys(), fetch=fake_fetch, spawn=lambda _argv: asyncio.sleep(0, result=proc))
        tts.set_enabled(True)

        desk = _FakeDesk()
        eng = _FakeEngine(desk)
        t = _FakeTransport([])  # planner MUST NOT be called for speaker echo!
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), eng.bus, SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        gate = LoudnessGate(GateConfig(threshold_db=-48.0))
        voice = VoicePipeline(_FakeSource(), gate, _FakeStt())
        d = Daemon(eng, voice, brain, SpendMeter(2.0), tmp_path, tts=tts)
        await d.start(start_unmuted=True)
        try:
            assert gate.threshold == pytest.approx(-48.0)
            tts.speak("The build succeeded with zero errors on branch main.")
            await asyncio.sleep(0.02)
            assert tts.speaking
            # 1) Gate threshold tightens while TTS plays (+10 dB)
            assert gate.threshold >= -38.0

            # 2) Speaker echo partial & final matching TTS output are dropped without cancelling TTS or waking planner
            voice._partial(_utt(1, "build succeeded with zero errors"))
            voice._final(_utt(1, "the build succeeded with zero errors", final=True))
            await asyncio.sleep(0.02)
            assert tts.speaking is True
            assert len(t.payloads) == 0

            # 3) Explicit stop word STILL barges in immediately and kills TTS!
            voice._partial(_utt(2, "stop"))
            await asyncio.sleep(0.02)
            assert tts.speaking is False and proc.killed is True
        finally:
            await d.shutdown()

    asyncio.run(go())


# ── P6.2 Close ALL Remaining Destructive-Action Confirmation Gaps ──

@pytest.mark.parametrize("title,dialog_text,should_gate", [
    ("Confirm Delete", "", True),
    ("Delete file permanently?", "", True),
    ("Are you sure you want to erase disk?", "", True),
    ("Format Drive", "", True),
    ("Overwrite existing file", "", True),
    ("Discard unsaved changes", "", True),
    ("Reset settings", "", True),
    ("Dialog", "Are you sure you want to permanently remove this item?", True),
    ("Google Chrome", "button 'Cancel'; button 'Delete permanently'", True),
    ("Settings", "button 'Apply'; toggle 'Dark mode'", False),
    ("Find in page", "entry 'Search'", False),
])
def test_p6_2_enter_guarded_on_destructive_dialogs(title: str, dialog_text: str, should_gate: bool) -> None:
    res = needs_confirm(Step("key", keys=["enter"]), "app", title, dialog_text=dialog_text)
    assert (res is not None) is should_gate


@pytest.mark.parametrize("keys,app", [
    (["ctrl", "w"], "org.gnome.TextEditor"),  # outside a browser Ctrl+W closes the document / window
    (["control", "w"], "org.gnome.TextEditor"),
    (["ctrl", "w"], "chrome-abcdefghijklmnop-Default"),  # a Chrome PWA window
    (["ctrl", "q"], "google-chrome"),
    (["ctrl", "shift", "w"], "google-chrome"),
    (["super", "w"], "google-chrome"),
    (["meta", "w"], "google-chrome"),
    (["alt", "f4"], "google-chrome"),
])
def test_window_close_chords_run_without_confirm_but_repeated_ones_ask(keys: list[str], app: str) -> None:
    """A close chord acts on the active window (never
    ambiguous), even when the planner flagged it destructive. Held / repeated close chords still ask."""
    assert needs_confirm(Step("key", keys=keys), app, "Docs - Google Chrome") is None
    assert needs_confirm(Step("key", keys=keys, destructive=True, label="Close window"), app, "") is None
    assert needs_confirm(Step("key", keys=keys, amount=3), app, "Docs - Google Chrome") is not None


def test_shift_delete_and_genuinely_destructive_steps_stay_gated() -> None:
    assert "delete" in (needs_confirm(Step("key", keys=["shift", "delete"]), "google-chrome", "Docs") or "").lower()
    assert needs_confirm(Step("click", target="Delete account"), "google-chrome", "Settings") is not None
    assert needs_confirm(Step("click", target="Close account"), "google-chrome", "Settings") is not None
    assert needs_confirm(Step("key", keys=["enter"]), "foot", "bash", "sudo rm -rf /tmp/x") is not None
    assert needs_confirm(Step("key", keys=["enter"]), "discord", "#general") is not None  # sends a message
    assert needs_confirm(Step("click", target="Place order"), "google-chrome", "Checkout") is not None
    # clicking a window's own close control is a plain close, even when flagged destructive
    assert needs_confirm(Step("click", target="the close button", destructive=True), "org.gnome.TextEditor") is None
    assert needs_confirm(Step("click", target="#12 Close", destructive=True), "org.wireshark.Wireshark") is None


@pytest.mark.parametrize("app", ["google-chrome", "chromium", "brave-browser", "firefox", "org.mozilla.firefox",
                                 "chromium-debug"])
def test_single_browser_tab_and_window_close_never_ask(app: str) -> None:
    """Single browser tab and window closes run at once (even if the planner flagged them destructive).
    Several tabs at once still ask."""
    assert needs_confirm(Step("key", keys=["ctrl", "w"]), app, "AI Coding - YouTube") is None
    assert needs_confirm(Step("key", keys=["ctrl", "w"], destructive=True, label="Close tab"), app, "") is None
    assert needs_confirm(Step("key", keys=["ctrl", "w"], amount=3), app, "") is not None  # several tabs: ask
    for keys in (["ctrl", "shift", "w"], ["alt", "f4"], ["ctrl", "q"], ["super", "w"]):
        assert needs_confirm(Step("key", keys=keys), app, "") is None
    close = Step("fast", fast="window_action", args={"action": "close"}, destructive=True)
    assert needs_confirm(close, app, "") is None


@pytest.mark.parametrize("fm_app,fm_title", [
    ("dolphin", "Home - Dolphin"),
    ("org.gnome.Nautilus", "Downloads"),
    ("thunar", "Files - Thunar"),
    ("pcmanfm", "Documents"),
    ("nemo", "Desktop"),
    ("alacritty", "yazi ~/Downloads"),
    ("foot", "ranger /tmp"),
    ("files", "Files"),
])
def test_p6_2_delete_guarded_in_file_managers_only(fm_app: str, fm_title: str) -> None:
    assert needs_confirm(Step("key", keys=["delete"]), fm_app, fm_title) is not None
    assert needs_confirm(Step("key", keys=["shift", "delete"]), fm_app, fm_title) is not None
    # Non-file-manager plain Delete is NOT falsely gated
    assert needs_confirm(Step("key", keys=["delete"]), "code", "notes.md - VS Code") is None


@pytest.mark.parametrize("term_app,term_title", [
    ("foot", "bash"),
    ("kitty", "zsh"),
    ("alacritty", "alacritty"),
    ("ghostty", "ghostty"),
    ("com.mitchellh.ghostty", "fish"),
    ("wezterm", "wezterm"),
    ("konsole", "Konsole"),
    ("foot", "tmux: main"),
])
def test_p6_2_ctrl_c_guarded_in_terminals_only_and_ctrl_d_closes_freely(term_app: str, term_title: str) -> None:
    assert needs_confirm(Step("key", keys=["ctrl", "c"]), term_app, term_title) is not None
    assert needs_confirm(Step("key", keys=["ctrl", "d"]), term_app, term_title) is None  # closes the terminal
    # Ctrl+C in browser / editor is Copy, NOT destructive!
    assert needs_confirm(Step("key", keys=["ctrl", "c"]), "google-chrome", "Docs - Google Chrome") is None
    assert needs_confirm(Step("key", keys=["ctrl", "d"]), "code", "app.py - VS Code") is None


@pytest.mark.parametrize("app,title,direct_enter", [
    ("google-chrome", "Inbox - Gmail", False),
    ("google-chrome", "Mail - Outlook", False),
    ("google-chrome", "ProtonMail - Inbox", False),
    ("thunderbird", "Write: Project Update - Mozilla Thunderbird", False),
    ("geary", "Geary", False),
    ("evolution", "Evolution", False),
    ("google-chrome", "Telegram Web", True),
    ("google-chrome", "WhatsApp", True),
    ("google-chrome", "r/archlinux - Reddit", True),
    ("google-chrome", "Home / X - Google Chrome", True),
    ("google-chrome", "Twitter", True),
    ("google-chrome", "Pull Request #42 - GitHub", False),
    ("google-chrome", "Merge Request - GitLab", False),
    ("google-chrome", "POP-12 - Linear", False),
    ("google-chrome", "OPS-99 - Jira", False),
    ("slack", "Slack", True),
    ("discord", "Discord", True),
    ("google-chrome", "Microsoft Teams", True),
    ("element", "Element", True),
    ("signal", "Signal", True),
])
def test_p6_2_broadened_chat_mail_publish_apps_gated(app: str, title: str, direct_enter: bool) -> None:
    # Ctrl+Enter always confirms across all chat, mail, and publish/issue/PR apps
    assert needs_confirm(Step("key", keys=["ctrl", "enter"]), app, title) is not None
    # Direct Enter confirms on chat/mail apps, NOT on generic GitHub/GitLab/Linear/Jira browsing/address bar (M2)
    assert (needs_confirm(Step("key", keys=["enter"]), app, title, typed_before="looks good") is not None) is direct_enter
    # Send / Post / Publish / Merge clicks confirm
    for btn in ("Send", "Post comment", "Publish", "Merge pull request"):
        assert needs_confirm(Step("click", target=btn), app, title) is not None

    # Sanity checks (M2): non-chat pages must NOT be falsely flagged by substring matches
    for safe_app, safe_title in (
        ("firefox", "Mozilla Firefox"),
        ("xterm", "xterm"),
        ("google-chrome", "HTMLElement - Web APIs | MDN - Google Chrome"),
        ("google-chrome", "The Matrix (1999) - IMDb - Google Chrome"),
        ("google-chrome", "Pull Request #42 - GitHub"),
    ):
        assert needs_confirm(Step("key", keys=["enter"]), safe_app, safe_title) is None


def test_p6_2_brain_dialog_hint_gates_enter_even_with_generic_window_title() -> None:
    async def go() -> None:
        desk = _FakeDesk(
            ctx=DeskContext(Win("google-chrome", "Confirm", "1", "0x1"), "DP-3", []),
            percept=Perception(ui=["button 'Cancel'", "button 'Delete permanently'"], ui_count=2,
                               text="Are you sure you want to permanently delete this project?"),
        )
        t = _FakeTransport([_plan({"op": "key", "keys": ["enter"]})])
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), EventBus(), SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        task = brain.hear("press enter")
        assert task is not None
        for _ in range(50):
            if brain.confirming:
                break
            await asyncio.sleep(0.01)
        assert brain.confirming
        assert ("key", "enter") not in desk.calls
        brain.answer(False)
        await task
        assert brain.metrics[-1].outcome == "declined"

    asyncio.run(go())


def test_p6_2_stop_hotkeys_never_rely_on_escape() -> None:
    # Stop words are verbal ("stop", "cancel", etc.), control commands are ctl stop/cancel/panic, never Escape.
    assert stop_word("stop") == "stop"
    assert stop_word("escape") is None


# ── P6.4 Fractional DPI Scaling, Comprehensive Doctor & Install-Service ──

@pytest.mark.parametrize("scale,transform,phys_w,phys_h", [
    (1.25, 0, 2560, 1440),  # 2048x1152 logical
    (1.5, 0, 3840, 2160),   # 2560x1440 logical
    (2.0, 0, 3840, 2160),   # 1920x1080 logical
    (1.25, 1, 2560, 1440),  # rotated portrait -> 1152x2048 logical
    (1.5, 3, 2560, 1440),   # rotated 270 -> 960x1707 logical
    (2.0, 1, 3840, 2160),   # rotated 90 HiDPI -> 1080x1920 logical
])
def test_p6_4_fractional_scaling_and_rotation_coordinates_and_redaction(
    scale: float, transform: int, phys_w: int, phys_h: int
) -> None:
    mon = _monitor({
        "name": "DP-SCALE", "x": 100, "y": 50, "width": phys_w, "height": phys_h,
        "transform": transform, "scale": scale, "focused": True, "activeWorkspace": {"name": "1"},
    })
    exp_w = int(round((phys_h if transform % 2 == 1 else phys_w) / scale))
    exp_h = int(round((phys_w if transform % 2 == 1 else phys_h) / scale))
    assert mon.rect == GRect(100, 50, exp_w, exp_h)

    # NativeSource._region clamps cleanly inside logical monitor bounds
    lay = Layout((mon,))
    ns = NativeSource(Session.host(), lambda: lay)
    win_rect = GRect(mon.rect.x + 80, mon.rect.y + 60, 400, 300)
    name, crop, local, _ = ns._region(win_rect)
    assert name == "DP-SCALE"
    assert crop == win_rect
    assert local == GRect(80, 60, 400, 300)
    assert 0 <= local.x and 0 <= local.y and local.x2 <= mon.rect.w and local.y2 <= mon.rect.h

    # Simulated physical upright capture at fractional scale -> encode_frame -> Frame.to_global exact round-trip!
    buf_w = int(round(crop.w * scale))
    buf_h = int(round(crop.h * scale))
    im = Image.new("RGB", (buf_w, buf_h), (240, 20, 20))
    priv = GRect(crop.x + 101, crop.y + 77, 123, 89)  # odd logical coords so fractional pixel edges aren't integers!
    frame = encode_frame(im, crop, max_side=1280, quality=85, captured_ms=6.0, redact_rects=[priv])

    # Round-trip mapping across crop corners and center stays within <= 1 logical px
    for gx, gy in (
        (crop.x, crop.y),
        (crop.center.x, crop.center.y),
        (crop.x + 101, crop.y + 77),
        (crop.x2 - 1, crop.y2 - 1),
    ):
        ix, iy = frame.to_image(GPoint(gx, gy))
        back = frame.to_global(ix, iy)
        assert abs(back.x - gx) <= 1 and abs(back.y - gy) <= 1

    # Redaction at fractional scale leaves zero unmasked bright red pixel bleed inside private region
    redacted_full = redact_image(im.copy(), crop, [priv], draw_label=False)
    sx, sy = buf_w / crop.w, buf_h / crop.h
    px0 = int(math.floor((priv.x - crop.x) * sx))
    py0 = int(math.floor((priv.y - crop.y) * sy))
    px1 = int(math.ceil((priv.x2 - crop.x) * sx))
    py1 = int(math.ceil((priv.y2 - crop.y) * sy))
    for x in (px0, (px0 + px1) // 2, px1 - 1):
        for y in (py0, (py0 + py1) // 2, py1 - 1):
            r, g, b = redacted_full.getpixel((x, y))
            assert r < 30 and g < 30 and b < 30, f"private pixel leaked at ({x},{y}) scale={scale}"


def test_p6_4_doctor_full_parity_self_check_read_only(tmp_path: Path) -> None:
    rt = tmp_path / "run"
    hypr_dir = rt / "hypr" / "sig123"
    hypr_dir.mkdir(parents=True)
    (hypr_dir / ".socket.sock").write_text("")
    (hypr_dir / ".socket2.sock").write_text("")
    cfg_dir = tmp_path / "cfg" / "popoff"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.json").write_text('{"action_speed": "fast"}\n')
    (cfg_dir / "instructions.md").write_text("Be concise.\n")

    sess = Session(
        env={
            "XDG_RUNTIME_DIR": str(rt),
            "HYPRLAND_INSTANCE_SIGNATURE": "sig123",
            "QT_LINUX_ACCESSIBILITY_ALWAYS_ON": "1",
            "GNOME_ACCESSIBILITY": "1",
        },
        is_host=False,
    )

    class _FakeIPC:
        lua_mode = True
        def json(self, what: str) -> Any:
            return {"tag": "v0.56.2"}
        def option(self, name: str) -> Any:
            return {"int": 1}
        def monitors(self) -> list[Monitor]:
            return [Monitor("DP-3", GRect(0, 0, 2560, 1440), 0, 1.5, True, "1")]
        def cursor(self) -> GPoint:
            return GPoint(100, 200)
        def clients(self) -> list[Client]:
            return []

    rep = run_doctor(
        sess,
        config_root=cfg_dir,
        home=tmp_path,
        probe_wayland=lambda _e: ({"zwlr_screencopy_manager_v1", "ext_idle_notifier_v1"}, ""),
        probe_gtk=lambda: (True, True, "Gtk 4.0 + Gtk4LayerShell 1.0 importable"),
        probe_cmd=lambda argv, _e, _t: (True, "ok"),
        which_fn=lambda tool: f"/usr/bin/{tool}",
        access_fn=lambda path, mode: True,
        key_store=_FakeKeys(),
        ipc_factory=lambda _s: _FakeIPC(),
        a11y_enabled_fn=lambda _s: True,
        discover_keyboards_fn=lambda: [],
    )
    names = {c["name"] for c in rep["checks"]}
    for expected in (
        "hyprland_ipc", "wayland_screencopy", "at_spi", "uinput_and_takeover",
        "pipewire", "quickshell", "clipboard", "gtk4_layer_shell",
        "config_files", "api_credentials", "runtime_status",
    ):
        assert expected in names
    assert rep["summary"]["fail"] == 0
    assert rep["takeover_detectors"] == ["cursor", "focus"]
    assert rep["takeover_evdev_keyboards"] == []
    assert rep["takeover_cursor_tolerance_px"] == 20
    tk_check = next(c for c in rep["checks"] if c["name"] == "uinput_and_takeover")
    assert tk_check["status"] == "pass"
    assert "ext_idle_notifier_v1" not in tk_check["detail"]
    assert "cursor (20px) + focus" in tk_check["detail"]
    assert "evdev keyboard unavailable" in tk_check["detail"]
    table = format_doctor_table(rep)
    assert "[PASS]" in table and "Summary:" in table
    # Secret values MUST NEVER appear in doctor output!
    assert "sk-ant-test-key" not in table and "AIzaTestKey" not in table

    # When readable physical evdev keyboards exist, doctor reports evdev_keyboard accurately
    rep_evdev = run_doctor(
        sess,
        config_root=cfg_dir,
        home=tmp_path,
        probe_wayland=lambda _e: ({"zwlr_screencopy_manager_v1", "ext_idle_notifier_v1"}, ""),
        probe_gtk=lambda: (True, True, "Gtk 4.0 + Gtk4LayerShell 1.0 importable"),
        probe_cmd=lambda argv, _e, _t: (True, "ok"),
        which_fn=lambda tool: f"/usr/bin/{tool}",
        access_fn=lambda path, mode: True,
        key_store=_FakeKeys(),
        ipc_factory=lambda _s: _FakeIPC(),
        a11y_enabled_fn=lambda _s: True,
        discover_keyboards_fn=lambda: [("USB Mechanical Keyboard", "/dev/input/event2")],
    )
    assert rep_evdev["takeover_detectors"] == ["cursor", "focus", "evdev_keyboard"]
    assert rep_evdev["takeover_evdev_keyboards"] == ["USB Mechanical Keyboard"]
    tk_evdev = next(c for c in rep_evdev["checks"] if c["name"] == "uinput_and_takeover")
    assert tk_evdev["status"] == "pass"
    assert "evdev keyboard (1: USB Mechanical Keyboard)" in tk_evdev["detail"]


def test_p6_4_install_service_dry_run_and_custom_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1) --dry-run prints valid unit without writing any file
    out_file = tmp_path / "popoff.service"
    rc = cli_main(["install-service", "--dry-run", "--output", str(out_file), "--exec", "/opt/popoff/bin/popoff"])
    assert rc == 0
    assert not out_file.exists()
    printed = capsys.readouterr().out
    assert "PartOf=graphical-session.target" in printed
    assert "WantedBy=graphical-session.target" in printed
    assert "Restart=on-failure" in printed
    assert "ExecStart=/opt/popoff/bin/popoff daemon --live-host" in printed
    assert "QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1" in printed
    assert "GNOME_ACCESSIBILITY=1" in printed

    # 2) Writing to --output writes the unit cleanly (never touching ~/.config/systemd/user/)
    rc2 = cli_main(["install-service", "--output", str(out_file), "--exec", "/opt/popoff/bin/popoff", "--start-unmuted"])
    assert rc2 == 0
    assert out_file.is_file()
    body = out_file.read_text(encoding="utf-8")
    assert "ExecStart=/opt/popoff/bin/popoff daemon --live-host --start-unmuted" in body
    assert "Restart=on-failure" in body


def test_p5_3_engine_desk_wait_for_atspi_element_text_change_and_pause_abort() -> None:
    async def go() -> None:
        from popoff.a11y.reader import ReadResult, ScreenText

        epoch = EpochClock()
        act = Client("0x1", 10, "google-chrome", "Loading...", GRect(0, 0, 1200, 800), "1", 0, False, 0)
        tick = [0]
        text_tick = [0]

        class _IPC:
            def active_client(self) -> Client:
                return act
            def clients(self) -> list[Client]:
                return [act]

        class _Reader:
            def read(self, c: Client, wake: bool = True, *, commit_if: Any = None) -> ReadResult:
                tick[0] += 1
                if tick[0] >= 2:
                    cands = [Candidate(1, "push button", "Save changes", GRect(10, 10, 100, 30))]
                    return ReadResult(cands, 5, "hash-2", 2.0, 0)
                return ReadResult([], 2, "hash-1", 2.0, 0)

            def read_text(self, c: Client, budget: int = 4000) -> ScreenText:
                text_tick[0] += 1
                txt = "Upload complete!" if text_tick[0] >= 2 else "Uploading..."
                return ScreenText([("label", txt)], len(txt), False, 1.0, 1)

        fake_eng = type("Eng", (), {
            "epoch": epoch,
            "ipc": _IPC(),
            "reader": _Reader(),
            "actuator": _FakeActuator(paused=False),
        })()
        ed = EngineDesk(fake_eng)

        # Element appears on tick 2 -> succeeds immediately with target rect
        out_el = await ed.wait_for("Save changes", 2000, epoch.current, kind="element", poll_s=0.01)
        assert out_el.ok and out_el.rect == GRect(10, 10, 100, 30)

        # Text appears on tick 3 -> succeeds
        out_txt = await ed.wait_for("Upload complete", 2000, epoch.current, kind="text", poll_s=0.01)
        assert out_txt.ok

        # Screen hash change detection
        tick[0] = 0
        out_chg = await ed.wait_for("change", 2000, epoch.current, kind="change", poll_s=0.01)
        assert out_chg.ok and "changed" in out_chg.detail

        # Paused (human takeover) aborts wait_for immediately
        fake_eng.actuator.paused = True
        with pytest.raises(Paused):
            await ed.wait_for("Never", 2000, epoch.current, poll_s=0.01)

    asyncio.run(go())


def test_p5_4_early_ignore_and_confirm_decline_keep_takeover_paused(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk(paused=True)
        eng = _FakeEngine(desk)
        t = _FakeTransport([])  # Haiku MUST NOT be called when TurnDecider early-ignores!
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), eng.bus, SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        voice = VoicePipeline(_FakeSource(), LoudnessGate(), _FakeStt())
        td = TurnDecider(decide_fn=lambda _p, _a: ("IGNORE", 0.95, Usage("fake", 10, 0, 0, 0.0)))
        d = Daemon(eng, voice, brain, SpendMeter(2.0), tmp_path, turn_decider=td)
        d.turn_debounce_ms = 10
        await d.start(start_unmuted=True)
        eng.actuator.paused = True
        desk.paused = True
        d.refresh()
        try:
            voice.open_utts.add(1)
            voice._partial(_utt(1, "yeah I'll grab coffee in a second"))
            await asyncio.sleep(0.05)
            voice._final(_utt(1, "yeah I'll grab coffee in a second", final=True))
            await asyncio.sleep(0.03)
            assert eng.actuator.paused is True
            assert len(t.payloads) == 0  # dropped early without waking Haiku!
        finally:
            await d.shutdown()

    asyncio.run(go())


# ── Review Fixes Regression Tests (H1–H3, M1–M5) ──

def test_review_h1_act_now_never_fires_bare_single_word_or_while_speech_active(tmp_path: Path) -> None:
    def fake_match(clause: str) -> FastPath | None:
        low = clause.lower().strip()
        if low == "mute":
            return FastPath("mute", {"mute": True}, 1)
        if low == "maximize":
            return FastPath("window_action", {"action": "maximize"}, 1)
        if low == "mute discord":
            return FastPath("app_audio", {"app": "discord", "mute": True}, 1)
        if low == "switch to workspace 2":
            return FastPath("workspace", {"id": 2}, 1)
        return None

    td = TurnDecider(decide_fn=lambda _p, _a: ("ACT_NOW", 0.99, Usage("fake", 10, 0, 0, 0.0)))

    # 1) Bare 1-word prefixable commands ("mute", "maximize") MUST WAIT on partials so "mute... Discord" never misfires!
    assert td.evaluate("mute", match_fast=fake_match).action == "WAIT"
    assert td.evaluate("maximize", match_fast=fake_match).action == "WAIT"

    # 2) Multi-word command while vocal energy is still active (quiet_ms < 250 ms) MUST WAIT!
    assert td.evaluate("switch to workspace 2", match_fast=fake_match, quiet_ms=60.0).action == "WAIT"
    assert td.evaluate("click Save changes", match_fast=fake_match, quiet_ms=100.0).action == "WAIT"

    # 3) Once silence onset reaches >= 250 ms, multi-word command fires ACT_NOW (beating 700 ms hangover)!
    assert td.evaluate("switch to workspace 2", match_fast=fake_match, quiet_ms=260.0).action == "ACT_NOW"
    assert td.evaluate("click Save changes", match_fast=fake_match, quiet_ms=260.0).action == "ACT_NOW"

    # 4) Prefix-extended final after an ACT_NOW dedups the already-executed step in VoiceBrain!
    async def go() -> None:
        desk = _FakeDesk(fast_map={"switch to workspace 2": FastPath("workspace", {"id": 2}, 1)})
        eng = _FakeEngine(desk)
        # Planner naively returns BOTH workspace 2 AND click Save -> workspace 2 must be deduped in code!
        t = _FakeTransport([_plan(
            {"op": "fast", "fast": "workspace", "args": json.dumps({"id": 2})},
            {"op": "click", "target": "Save"},
        )])
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), eng.bus, SpendMeter(2.0))  # type: ignore[arg-type]
        voice = VoicePipeline(_FakeSource(), LoudnessGate(), _FakeStt())
        d = Daemon(eng, voice, brain, SpendMeter(2.0), tmp_path, turn_decider=td)
        d.turn_debounce_ms = 10
        await d.start(start_unmuted=True)
        try:
            voice.open_utts.add(1)
            voice._partial(_utt(1, "switch to workspace 2"))
            await asyncio.sleep(0.04)
            await brain.drain()
            assert desk.calls == [("fast", "workspace", {"id": 2})]

            # User continued talking: "... and click Save" -> workspace 2 MUST NOT run twice!
            voice._final(_utt(1, "switch to workspace 2 and click Save", final=True))
            await asyncio.sleep(0.05)
            await brain.drain()
            assert desk.calls == [("fast", "workspace", {"id": 2}), ("click", "Save")]
        finally:
            await d.shutdown()

    asyncio.run(go())


def test_review_h2_enter_not_spuriously_gated_on_normal_window_menus_or_prose() -> None:
    async def go() -> None:
        cases = [
            # Google Docs with "Format" menu item
            (Win("google-chrome", "Project Notes - Google Docs", "1", "0x1"),
             Perception(ui=["menu 'File'", "menu 'Edit'", "menu 'Format'", "entry 'Document'"], ui_count=40,
                        text="Format text with bold or italic")),
            # File manager with "Delete" menu item in toolbar/menu
            (Win("dolphin", "Home - Dolphin", "1", "0x1"),
             Perception(ui=["menu item 'Delete'", "button 'New Folder'"], ui_count=30,
                        text="Select a file to rename or delete")),
            # Chrome Settings with "Reset settings" link in sidebar
            (Win("google-chrome", "Settings - Google Chrome", "1", "0x1"),
             Perception(ui=["button 'Reset settings'", "entry 'Search settings'"], ui_count=25,
                        text="Appearance Privacy Reset settings")),
        ]
        for win, percept in cases:
            desk = _FakeDesk(ctx=DeskContext(win, "DP-3", [win]), percept=percept)
            t = _FakeTransport([_plan({"op": "type", "text": "hello"}, {"op": "key", "keys": ["enter"]})])
            brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), EventBus(), SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
            await brain.hear("type hello and press enter")  # type: ignore[misc]
            assert not brain.confirming
            assert ("key", "enter") in desk.calls, f"spurious Enter gate on {win.title!r}"
            assert brain.metrics[-1].outcome == "done"

    asyncio.run(go())


def test_review_h3_real_commands_during_tts_barge_in_and_gate_freezes_noise_floor(tmp_path: Path) -> None:
    # 1) Unit check on looks_like_echo against the exact reproduced H3 reply
    tts = CloudTts(_FakeKeys())
    tts.last_text = "Found three PDFs in Downloads. Want me to open the folder or move them to your documents?"
    tts.last_ended_at = time.monotonic()  # inside 0.6 s post-TTS echo tail
    for real_cmd in ("open the folder", "move them to documents", "open the downloads folder"):
        assert tts.looks_like_echo(real_cmd) is False, f"falsely dropped real command {real_cmd!r} as echo!"
    # True verbatim speaker bleed (>=4 contiguous words, >=70% verbatim, non-imperative) IS still dropped!
    assert tts.looks_like_echo("found three pdfs in downloads") is True

    # 2) LoudnessGate MUST freeze adaptive noise_floor while TTS boost is active!
    boost_on = [True]
    gate = LoudnessGate(GateConfig(threshold_db=-48.0, adaptive=True), threshold_boost_fn=lambda: 10.0 if boost_on[0] else 0.0)
    gate.noise_floor = -64.0
    # Feed loud-ish speaker bleed (~-42 dBFS, below boosted -38 dBFS threshold) for 100 frames (2 s)
    import struct
    amp = int(32768 * (10 ** (-42.0 / 20.0)))  # ~ -42 dBFS
    bleed_frame = struct.pack("<320h", *([amp] * 320))
    for _ in range(100):
        gate.push(bleed_frame)
    # Adaptive noise floor MUST remain frozen at -64.0 dBFS!
    assert gate.noise_floor == pytest.approx(-64.0)
    # Once TTS ends (boost=0), floor adapts normally again
    boost_on[0] = False
    quiet_frame = struct.pack("<320h", *([10] * 320))
    gate.push(quiet_frame)
    assert gate.noise_floor != -64.0


def test_review_m1_start_clause_cancelled_mid_settle_never_launches_twice(tmp_path: Path) -> None:
    async def go() -> None:
        launched: list[str] = []

        class _SlowLaunchDesk(_FakeDesk):
            async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
                if name == "launch_app":
                    launched.append(str(args.get("app")))
                    await asyncio.sleep(0.08)  # simulates settle wait after process spawned
                return await super().fast(name, args, epoch)

        desk = _SlowLaunchDesk(fast_map={"open chrome": FastPath("launch_app", {"app": "chrome"}, 1)})
        eng = _FakeEngine(desk)
        # Planner ALSO outputs launch_app chrome + click Search -> code-level Round 1 dedup MUST drop launch_app!
        t = _FakeTransport([_plan(
            {"op": "fast", "fast": "launch_app", "args": json.dumps({"app": "chrome"})},
            {"op": "click", "target": "Search"},
        )])
        brain = VoiceBrain(desk, BrainLLM(_anthropic_keys(), t), eng.bus, SpendMeter(2.0))  # type: ignore[arg-type]
        voice = VoicePipeline(_FakeSource(), LoudnessGate(), _FakeStt())
        td = TurnDecider(decide_fn=lambda _p, _a: ("WAIT", 0.9, Usage("fake", 10, 0, 0, 0.0)))
        d = Daemon(eng, voice, brain, SpendMeter(2.0), tmp_path, turn_decider=td)
        d.turn_debounce_ms = 10
        await d.start(start_unmuted=True)
        try:
            voice.open_utts.add(1)
            voice._partial(_utt(1, "open Chrome and"))
            await asyncio.sleep(0.03)  # launch_app started, STILL mid-settle!
            assert launched == ["chrome"]

            # Final arrives mid-settle -> MUST NOT lose tracking or launch Chrome a second time!
            voice._final(_utt(1, "open Chrome and click Search", final=True))
            await asyncio.sleep(0.12)
            await brain.drain()
            assert launched == ["chrome"], f"Chrome launched twice: {launched}"
            assert ("click", "Search") in desk.calls
        finally:
            await d.shutdown()

    asyncio.run(go())


def test_review_m2_ctrl_w_exempt_in_terminals_and_m3_fast_enum_restored() -> None:
    # M2: Ctrl+W in terminals is delete-word (NOT close window), while non-terminals STILL gate Ctrl+W
    for term_app, term_title in (("foot", "bash"), ("kitty", "vim"), ("alacritty", "zsh"),
                                 ("ghostty", "fish"), ("wezterm", "nvim"), ("konsole", "bash"), ("foot", "tmux")):
        assert needs_confirm(Step("key", keys=["ctrl", "w"]), term_app, term_title) is None
        # Ctrl+Shift+W / Ctrl+Q close the terminal window (2026-12-16: closes run at once); Ctrl+C still asks
        assert needs_confirm(Step("key", keys=["ctrl", "shift", "w"]), term_app, term_title) is None
        assert needs_confirm(Step("key", keys=["ctrl", "q"]), term_app, term_title) is None
        assert needs_confirm(Step("key", keys=["ctrl", "c"]), term_app, term_title) is not None
    assert needs_confirm(Step("key", keys=["ctrl", "w"]), "org.gnome.TextEditor", "notes.txt") is None

    # M3: STEP_SCHEMA["properties"]["fast"] carries the full FAST enum
    from popoff.brain.plan import FAST, STEP_SCHEMA
    assert STEP_SCHEMA["properties"]["fast"]["enum"] == list(FAST)


def test_review_m4_wait_for_contiguous_phrase_and_kind_validation() -> None:
    # M4: Unknown wait_for kind rejected by parse_plan
    with pytest.raises(PlanError, match="unknown wait_for kind"):
        parse_plan({"done": True, "steps": [{"op": "wait_for", "target": "Done", "args": json.dumps({"kind": "bogus"})}]})

    # M4: Scattered words across screen text ("upload" on line 1, "complete" on line 3) MUST NOT match "Upload complete"!
    async def go() -> None:
        from popoff.a11y.reader import ScreenText

        epoch = EpochClock()
        act = Client("0x1", 10, "google-chrome", "App", GRect(0, 0, 1200, 800), "1", 0, False, 0)

        class _IPC:
            def active_client(self) -> Client: return act
            def clients(self) -> list[Client]: return [act]

        class _Reader:
            def read_text(self, c: Client, budget: int = 4000) -> ScreenText:
                return ScreenText([
                    ("heading", "Upload manager"),
                    ("label", "Progress: 42%"),
                    ("label", "Profile is complete"),
                ], 60, False, 1.0, 3)

        ed = EngineDesk(type("E", (), {"epoch": epoch, "ipc": _IPC(), "reader": _Reader(),
                                       "actuator": _FakeActuator(paused=False)})())
        out = await ed.wait_for("Upload complete", 250, epoch.current, kind="text", poll_s=0.02)
        assert out.ok is False

    asyncio.run(go())


