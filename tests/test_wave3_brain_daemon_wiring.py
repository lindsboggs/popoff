"""Wave 3 end-to-end regression tests for Brain & Daemon orchestration wiring.

Covers all 7 Wave 3 integration groups without touching the live desktop, Hyprland, Chrome, or audio:
1. Blueprint #1: Live mid-turn steering vs A-then-B queuing + synchronous hold + engine.hold_check.
2. HUD self-takeover exemption wiring + queued-turn takeover stuck-loop fix.
3. Blueprint #3: Persistent multi-step walkthrough orchestration (enter, advance, highlight, exit, other, cleanup).
4. Precision targeting wiring (`quote`, `nth`, `to_quote`, `to_nth`, `STEP_RESERVE_USD`).
5. Typing `insert` / `append` / `replace` wiring + Round 2+ busy-app `ui_count > 60` screenshots.
6. Pixel-aware `wait_for`, >30 s stuck-loop exemption, and balanced multi-window / multi-monitor comparisons.
7. Quickshell `READ_FAST`, planner session chaining, short-reply `overlay_style` promotion/TTL, confirm `"continue"`
   & correction dispatch, private window title + clipboard password-manager redaction, sticky Round 4+ escalation,
   and schema/silence guardrails.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.actuate.clipboard import Clipboard
from popoff.brain.brain import (
    READ_FAST,
    STEP_RESERVE_USD,
    _TEACH_ALLOWED_FAST,
    DeskContext,
    EngineDesk,
    Outcome,
    VoiceBrain,
    Win,
)
from popoff.brain.llm import HAIKU, SONNET, BrainLLM
from popoff.brain.perceive import Perception, ScreenNeed
from popoff.brain.plan import PLAN_SCHEMA, STEP_SCHEMA, Step, parse_plan
from popoff.brain.spend import SpendMeter
from popoff.brain.target_window import PRIVATE_TITLE_PLACEHOLDER
from popoff.core.bus import EventBus
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Client, Frame, GPoint, GRect, Monitor, StepResult, Usage
from popoff.daemon import Daemon
from popoff.hud.model import HudModel
from popoff.hud.process import HudProcess
from popoff.hypr.geometry import Layout
from popoff.models.creds import Secret
from popoff.voice.stt import Utterance
from popoff.voice.turn_decider import RunningTurnBrief, TurnDecider


# ── shared lightweight fakes (strictly offline, zero live desktop / audio / network) ──


class _AnthropicKeys:
    def get(self, p: str) -> Secret | None:
        return Secret("sk-ant-test", p) if p == "anthropic" else None


def _plan_body(*steps: dict[str, Any], say: str = "", done: bool = True, ignore: bool = False,
               walk: str = "") -> dict[str, Any]:
    obj: dict[str, Any] = {"steps": list(steps), "done": done}
    if say:
        obj["say"] = say
    if ignore:
        obj["ignore"] = True
    if walk:
        obj["walk"] = walk
    return {
        "content": [{"type": "text", "text": json.dumps(obj)}],
        "usage": {"input_tokens": 200, "cache_read_input_tokens": 0, "output_tokens": 50},
    }


class _FakeTransport:
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.payloads: list[dict[str, Any]] = []

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: Any) -> tuple[dict[str, Any], float, float]:
        self.payloads.append(payload)
        return (self.replies.pop(0) if self.replies else _plan_body()), 5.0, 10.0

    def post_sse(self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: Any = None,
                 on_event: Any = None) -> tuple[list[tuple[str, dict[str, Any]]], float, float]:
        self.payloads.append(payload)
        body = self.replies.pop(0) if self.replies else _plan_body()
        txt = body["content"][0]["text"]
        u = body["usage"]
        events: list[tuple[str, dict[str, Any]]] = [
            ("message_start", {"message": {"usage": {"input_tokens": u["input_tokens"],
                                                     "cache_read_input_tokens": u.get("cache_read_input_tokens", 0)}}}),
            ("content_block_delta", {"delta": {"type": "text_delta", "text": txt}}),
            ("message_delta", {"usage": {"output_tokens": u["output_tokens"]}}),
            ("message_stop", {}),
        ]
        if on_event is not None:
            for ev_t, ev_d in events:
                on_event(ev_t, ev_d)
        return events, 5.0, 10.0

    def prompts(self) -> list[str]:
        out: list[str] = []
        for p in self.payloads:
            content = p["messages"][0]["content"]
            if isinstance(content, list):
                out.append("\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"))
            else:
                out.append(str(content))
        return out


class _FakeDesk:
    def __init__(
        self,
        *,
        ctx: DeskContext | None = None,
        fail: set[str] | None = None,
        percepts: list[Perception] | None = None,
        rects: dict[str, GRect] | None = None,
        monitor_for: str = "DP-3",
    ) -> None:
        self.epoch = EpochClock()
        self.dry = False
        self.paused = False
        self.pause_gen = 0
        self._ctx = ctx or DeskContext(
            Win("google-chrome", "Settings - Google Chrome", "1", "0xwin1", [100, 100, 1200, 800]),
            "DP-3",
            [Win("google-chrome", "Settings - Google Chrome", "1", "0xwin1", [100, 100, 1200, 800])],
        )
        self.fail = set(fail or ())
        self.percepts = list(percepts or ())
        self.perceive_needs: list[ScreenNeed] = []
        self.rects = dict(rects or {})
        self.monitor_for = monitor_for
        self.calls: list[tuple[Any, ...]] = []
        self.click_kwargs: list[dict[str, Any]] = []
        self.type_calls: list[tuple[str, str]] = []
        self.fast_results: dict[str, Outcome] = {}
        self.wait_for_outcomes: list[Outcome] = []
        self.step_gate: asyncio.Event | None = None
        self.step_entered: asyncio.Event | None = None
        self.block_on_target: str | None = None

    def context(self) -> DeskContext:
        return self._ctx

    def cancel(self, reason: str) -> int:
        return self.epoch.bump()

    def resume(self) -> None:
        self.paused = False

    def monitor_name(self, _p: Any) -> str:
        return self.monitor_for

    def monitor_rect(self, _p: Any) -> GRect:
        return GRect(0, 0, 2560, 1440)

    async def perceive(self, need: ScreenNeed) -> Perception:
        self.perceive_needs.append(need)
        if self.percepts:
            return self.percepts.pop(0)
        return Perception(ui=["#1 push button 'Appearance'"], ui_count=1, ui_total_nodes=5, ui_source="fresh")

    async def click(
        self,
        target: str,
        epoch: int,
        highlight_only: bool,
        gate: Any,
        bill: Any = None,
        *,
        button: str = "left",
        count: int = 1,
        modifiers: tuple[str, ...] = (),
        at: tuple[float, float] | None = None,
        quote: str = "",
        nth: int = 1,
        announce: bool = True,
    ) -> Outcome:
        self.epoch.check(epoch)
        self.calls.append(("click", target, highlight_only))
        self.click_kwargs.append({"target": target, "highlight_only": highlight_only, "quote": quote, "nth": nth,
                                  "announce": announce, "button": button, "count": count, "at": at})
        if self.block_on_target is not None and target == self.block_on_target:
            if self.step_entered is not None:
                self.step_entered.set()
            if self.step_gate is not None:
                await self.step_gate.wait()
            self.epoch.check(epoch)
            if self.paused:
                from popoff.actuate.actuator import Paused
                raise Paused("paused")
        if target in self.fail:
            return Outcome(False, "target not found")
        rect = self.rects.get(target, GRect(300, 400, 120, 40))
        res = StepResult(epoch, True, "tier1", target=rect, target_label=f"push button {target!r}")
        if not highlight_only and gate is not None:
            if not await gate(res):
                return Outcome(False, "declined", rect, res.target_label, declined=True)
        return Outcome(True, "ok", rect, res.target_label, acted=not highlight_only)

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
        self.epoch.check(epoch)
        self.calls.append(("fast", name, dict(args)))
        if name in self.fast_results:
            return self.fast_results[name]
        return Outcome(True, f"{name} ok", acted=True)

    async def type_text(self, text: str, epoch: int, mode: str = "insert") -> Outcome:
        self.epoch.check(epoch)
        self.calls.append(("type", text, mode))
        self.type_calls.append((text, mode))
        return Outcome(True, "typed", acted=True)

    async def key(self, keys: list[str], epoch: int, repeat: int = 1, hold_ms: int = 0) -> Outcome:
        self.epoch.check(epoch)
        self.calls.append(("key", "+".join(keys)))
        return Outcome(True, "keyed", acted=True)

    async def scroll(self, amount: int, epoch: int, target: str = "", bill: Any = None, dx: int = 0) -> Outcome:
        self.epoch.check(epoch)
        self.calls.append(("scroll", amount, target))
        return Outcome(True, "scrolled", acted=True)

    async def wait_for(self, target: str, timeout_ms: int, epoch: int, *, kind: str = "",
                       hold_fn: Any = None, poll_s: float = 0.25) -> Outcome:
        self.epoch.check(epoch)
        self.calls.append(("wait_for", target, timeout_ms, kind))
        if self.wait_for_outcomes:
            return self.wait_for_outcomes.pop(0)
        return Outcome(True, f"appeared: {target}")


class _FakeVoice:
    def __init__(self) -> None:
        self.on_final: Any = None
        self.on_partial: Any = None
        self.on_interrupt: Any = None
        self.on_gate_start: Any = None
        self.on_gate_end: Any = None
        self.is_active: Any = None
        self.interrupts: Any = None
        self.allow_partial_interrupt: Any = None
        self.open_utts: set[int] = set()
        self.gate = SimpleNamespace(active=False, quiet_ms=500.0, last_voiced_at=None, threshold_boost_fn=None)
        self.stt = SimpleNamespace(connected=True, on_event=None, on_error=None)
        self.source = SimpleNamespace(running=True)
        self.stats = SimpleNamespace(utterances=0, frames_in=0, frames_sent=0, interrupts=0)
        self.muted_calls = 0
        self.unmuted_calls = 0

    async def mute(self) -> None:
        self.muted_calls += 1
        self.source.running = False

    async def unmute(self) -> None:
        self.unmuted_calls += 1
        self.source.running = True


class _FakeWatch:
    def __init__(self) -> None:
        self.pointer_exempt: Any = None
        self.key_exempt: Any = None
        self.set_calls: list[tuple[Any, Any]] = []

    def set_exempt_fn(self, pointer_exempt: Any = None, key_exempt: Any = None) -> None:
        self.pointer_exempt = pointer_exempt
        self.key_exempt = key_exempt
        self.set_calls.append((pointer_exempt, key_exempt))


class _FakeEngine:
    def __init__(self, desk: _FakeDesk) -> None:
        self.bus = EventBus()
        self.epoch = desk.epoch
        self.desk = desk
        self.state = "muted"
        self.rest_fn: Any = None
        self.hold_check: Any = None
        self.watch = _FakeWatch()
        self.actuator = SimpleNamespace(paused=False, set_speed=lambda _m: None)
        self.events = SimpleNamespace(on_event=lambda fn: self._event_cbs.append(fn))
        self._event_cbs: list[Any] = []
        self._pause_cbs: list[Any] = []
        self.pause_gen = 0

    def add_pause_listener(self, fn: Any) -> None:
        self._pause_cbs.append(fn)

    def trigger_takeover(self, reason: str = "human takeover") -> None:
        self.actuator.paused = True
        self.desk.paused = True
        self.pause_gen += 1
        self.desk.pause_gen = self.pause_gen
        self.epoch.bump()
        for cb in list(self._pause_cbs):
            cb(reason)

    def set_state(self, s: str) -> None:
        self.state = s

    def cancel(self, reason: str) -> int:
        return self.epoch.bump()

    def resume(self) -> None:
        self.actuator.paused = False
        self.desk.paused = False

    def panic(self) -> None:
        self.trigger_takeover("panic")


def _mk_brain(replies: list[dict[str, Any]], desk: _FakeDesk | None = None, *,
              fast_lane: bool = True, max_rounds: int = 4) -> tuple[VoiceBrain, _FakeDesk, _FakeTransport, EventBus]:
    d = desk or _FakeDesk()
    t = _FakeTransport(replies)
    bus = EventBus()
    b = VoiceBrain(
        d, BrainLLM(_AnthropicKeys(), t), bus, SpendMeter(5.0),  # type: ignore[arg-type]
        fast=HAIKU, escalation=SONNET, fast_lane=fast_lane,
        speculative_planning=False, max_rounds=max_rounds, confirm_timeout_s=5.0,
    )
    return b, d, t, bus


def _utt(uid: int, text: str, *, partial: bool = False) -> Utterance:
    if partial:
        return Utterance(id=uid, interim=text)
    return Utterance(id=uid, finals=[text])


def _hud_of(bus: EventBus) -> HudModel:
    m = HudModel()
    for ev in bus.history:
        m.apply({"kind": ev.kind, "data": ev.data}, now=1.0)
    return m


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 1 — Blueprint #1: Live Mid-Turn Steering vs A-then-B Queuing
# ══════════════════════════════════════════════════════════════════════════════


def test_group1_midturn_steer_redirects_running_turn_and_preserves_queued_behind(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk()
        desk.block_on_target = "Second item"
        desk.step_entered = asyncio.Event()
        desk.step_gate = asyncio.Event()

        # Task A: step 1 succeeds ("First item"), step 2 blocks on "Second item".
        # Steer S: redirects to "Third item" (receives recovery + original goal + verified step 1).
        # Task B (queued behind A): runs AFTER Steer S completes!
        replies = [
            _plan_body(
                {"op": "click", "target": "First item"},
                {"op": "click", "target": "Second item"},
                done=True,
            ),
            _plan_body({"op": "click", "target": "Third item"}, done=True),
            _plan_body({"op": "fast", "fast": "launch_app", "args": json.dumps({"app": "slack"})}, done=True),
        ]
        b, desk, tr, bus = _mk_brain(replies, desk, fast_lane=True)
        eng = _FakeEngine(desk)
        eng.bus = bus
        voice = _FakeVoice()

        relate_calls: list[tuple[str, RunningTurnBrief]] = []

        def _relate(utt: str, brief: RunningTurnBrief):
            relate_calls.append((utt, brief))
            if "below" in utt:
                return "STEER", 0.92, Usage("gemini-decision-2", 80, 0, 0, 0.00001)
            return "QUEUE", 0.90, Usage("gemini-decision-2", 80, 0, 0, 0.00001)

        td = TurnDecider(relate_fn=_relate)
        d = Daemon(eng, voice, b, SpendMeter(5.0), tmp_path, turn_decider=td)  # type: ignore[arg-type]
        d.muted = False
        d.turn_debounce_ms = 0

        # Start Task A
        task_a = b.hear("click the first two items")
        assert task_a is not None
        await asyncio.wait_for(desk.step_entered.wait(), 2.0)

        # Queue independent Task B behind Task A
        task_b = b.hear("open Slack")
        assert task_b is not None

        # Partial arrives for mid-turn correction -> populates (uid, norm, active_turn_id) cache
        u_partial = _utt(42, "no, the one below it", partial=True)
        voice.open_utts.add(42)
        d._partial(u_partial)
        await asyncio.sleep(0.05)
        assert len(relate_calls) == 1
        assert relate_calls[0][1].request == "click the first two items"
        assert any("First item" in a for a in relate_calls[0][1].recent_actions)

        # Final arrives -> hits relation cache (no second relate call!), steers A while keeping B behind S!
        voice.open_utts.discard(42)
        d._final(_utt(42, "no, the one below it"))
        await asyncio.sleep(0.08)
        assert len(relate_calls) == 1  # cached by (uid, norm, active_turn_id), popped in _final_dispatch

        # Wait for Steer S and queued Task B to complete
        await asyncio.wait_for(b.drain(), 2.0)

        # Order: First item (A), Third item (Steer S), launch_app slack (B) — Second item NEVER finished!
        acted_targets = [c[1] for c in desk.calls if c[0] in ("click", "fast")]
        assert acted_targets == ["First item", "Second item", "Third item", "launch_app"]
        # Steer prompt was seeded with original goal + verified actions + MID-TURN STEER guidance
        steer_prompt = tr.prompts()[1]
        assert "MID-TURN STEER" in steer_prompt
        assert "click the first two items" in steer_prompt
        assert "First item" in steer_prompt
        # Steer turn requested recovery perception with fresh screenshot
        assert any(n.fresh and n.image for n in desk.perceive_needs[1:])

    asyncio.run(go())


def test_group1_midturn_ignore_and_fallback_and_hold_check(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk()
        desk.block_on_target = "Step one"
        desk.step_entered = asyncio.Event()
        desk.step_gate = asyncio.Event()
        b, desk, _tr, bus = _mk_brain([
            _plan_body({"op": "click", "target": "Step one"}, {"op": "click", "target": "Step two"}, done=True),
            _plan_body({"op": "click", "target": "After queue"}, done=True),
        ], desk, fast_lane=False)
        eng = _FakeEngine(desk)
        eng.bus = bus
        voice = _FakeVoice()

        mode = {"rel": "IGNORE", "conf": 0.95, "delay": 0.0}

        def _relate(utt: str, _brief: RunningTurnBrief):
            if mode["delay"] > 0:
                time.sleep(mode["delay"])
            return mode["rel"], mode["conf"], Usage("gemini-decision-2", 60, 0, 0, 0.00001)  # type: ignore[return-value]

        td = TurnDecider(relate_fn=_relate)
        d = Daemon(eng, voice, b, SpendMeter(5.0), tmp_path, turn_decider=td)  # type: ignore[arg-type]
        d.muted = False
        d.turn_debounce_ms = 0
        d.relation_wait_s = 0.08

        # 1) engine.hold_check is wired and holds while _arbitrating is active
        assert eng.hold_check is not None
        task_a = b.hear("do two steps")
        assert task_a is not None
        await asyncio.wait_for(desk.step_entered.wait(), 2.0)

        tok = d._begin_arbitrating(99)
        assert d._should_hold_for_speech() is True
        assert d._active_is_side_chatter() is False
        hold_done = asyncio.Event()

        async def _probe_hold() -> None:
            await eng.hold_check()
            hold_done.set()

        probe = asyncio.create_task(_probe_hold())
        await asyncio.sleep(0.04)
        assert not hold_done.is_set()
        d._end_arbitrating(99, tok)
        await asyncio.wait_for(hold_done.wait(), 1.0)
        await probe

        # 2) IGNORE releases hold without modifying Task A
        mode.update(rel="IGNORE", conf=0.95, delay=0.0)
        d._final(_utt(50, "hey did you feed the dog"))
        await asyncio.sleep(0.05)
        assert not task_a.cancelled()
        assert len(b._queue) == 0

        # 3) Timeout (> relation_wait_s) falls back safely to QUEUE (plain hear)
        mode.update(rel="STEER", conf=0.95, delay=0.25)
        d._final(_utt(51, "click After queue"))
        await asyncio.sleep(0.14)
        assert not task_a.cancelled()
        assert len(b._queue) == 1

        # Let Task A and queued Task B finish
        desk.step_gate.set()
        await asyncio.wait_for(b.drain(), 2.0)
        assert [c[1] for c in desk.calls if c[0] == "click"] == ["Step one", "Step two", "After queue"]

        # 4) steer() when A already finished falls back cleanly to plain hear()
        b2, desk2, _tr2, _bus2 = _mk_brain([_plan_body({"op": "click", "target": "Solo"}, done=True)], fast_lane=False)
        t_solo = b2.steer("click Solo", expect=task_a)
        assert t_solo is not None
        await asyncio.wait_for(t_solo, 2.0)
        assert ("click", "Solo", False) in desk2.calls

    asyncio.run(go())


def test_group1_act_now_holds_arbitrating_before_early_commit_and_dedups_final(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk()
        desk.block_on_target = "Slow target"
        desk.step_entered = asyncio.Event()
        desk.step_gate = asyncio.Event()
        b, desk, _tr, bus = _mk_brain([
            _plan_body({"op": "click", "target": "Slow target"}, done=True),
            _plan_body({"op": "click", "target": "Steered target"}, done=True),
        ], desk, fast_lane=False)
        eng = _FakeEngine(desk)
        eng.bus = bus
        voice = _FakeVoice()

        saw_arbitrating_before_commit = {"ok": False}
        saw_arbitrating_during_steer = {"ok": False}

        def _decide(partial: str, _app: str):
            return "ACT_NOW", 0.95, Usage("gemini-decision-2", 50, 0, 0, 0.00001)

        def _relate(utt: str, _brief: RunningTurnBrief):
            # Sleep briefly so ACT_NOW reaches _dispatch_midturn and adds 77 to _arbitrating while relate is in flight
            time.sleep(0.03)
            if 77 in d._arbitrating and 77 not in d._early_committed:
                saw_arbitrating_before_commit["ok"] = True
            return "STEER", 0.94, Usage("gemini-decision-2", 50, 0, 0, 0.00001)

        orig_steer = b.steer

        def _spy_steer(*args: Any, **kwargs: Any) -> Any:
            if 77 in d._arbitrating:
                saw_arbitrating_during_steer["ok"] = True
            return orig_steer(*args, **kwargs)

        b.steer = _spy_steer  # type: ignore[method-assign]

        td = TurnDecider(decide_fn=_decide, relate_fn=_relate)
        d = Daemon(eng, voice, b, SpendMeter(5.0), tmp_path, turn_decider=td)  # type: ignore[arg-type]
        d.muted = False
        d.turn_debounce_ms = 0

        task_a = b.hear("click Slow target")
        assert task_a is not None
        await asyncio.wait_for(desk.step_entered.wait(), 2.0)

        # Partial triggers ACT_NOW -> enters _dispatch_midturn holding _arbitrating before _early_committed!
        voice.open_utts.add(77)
        d._partial(_utt(77, "click Steered target", partial=True))
        await asyncio.sleep(0.10)
        assert saw_arbitrating_before_commit["ok"] is True
        assert saw_arbitrating_during_steer["ok"] is True
        assert 77 in d._early_committed
        assert 77 not in d._arbitrating

        # Matching final arrives -> cleanly deduped (does NOT double-steer)
        voice.open_utts.discard(77)
        d._final(_utt(77, "click Steered target."))
        await asyncio.wait_for(b.drain(), 2.0)
        assert [c[1] for c in desk.calls if c[0] == "click"] == ["Slow target", "Steered target"]

    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 2 — HUD Self-Takeover Exemption + Queued-Turn Takeover Stuck Loop
# ══════════════════════════════════════════════════════════════════════════════


def test_group2_daemon_wires_hud_takeover_exempt_and_fixes_queued_takeover_stuck_loop(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk()
        desk.block_on_target = "Slow button"
        desk.step_entered = asyncio.Event()
        desk.step_gate = asyncio.Event()
        b, desk, _tr, bus = _mk_brain([
            _plan_body({"op": "click", "target": "Slow button"}, done=True),
            _plan_body({"op": "click", "target": "Queued button"}, done=True),
        ], desk, fast_lane=False)
        eng = _FakeEngine(desk)
        eng.bus = bus
        voice = _FakeVoice()

        class _FakeHud:
            def __init__(self) -> None:
                self.drawer_open = False
                self.on_ack = lambda _m: None
                self.monitor = "DP-3"

            def owns_interactive_point(self, pt: GPoint) -> bool:
                return 100 <= pt.x <= 200 and 0 <= pt.y <= 50

            def on_event(self, _cb: Any) -> None:
                pass

            async def stop(self) -> None:
                pass

        hud = _FakeHud()
        d = Daemon(eng, voice, b, SpendMeter(5.0), tmp_path, hud=hud)  # type: ignore[arg-type]
        d.muted = False

        # 1) HUD takeover exemption wired on engine.watch
        assert eng.watch.pointer_exempt == hud.owns_interactive_point
        assert eng.watch.pointer_exempt(GPoint(150, 20)) is True
        assert eng.watch.pointer_exempt(GPoint(900, 900)) is False
        assert eng.watch.key_exempt() is False
        hud.drawer_open = True
        assert eng.watch.key_exempt() is True

        # 2) Reproduced Parity #2: Task A running, Task B queued -> human takeover fires -> resume must NOT stick in "acting"!
        task_a = b.hear("click Slow button")
        assert task_a is not None
        await asyncio.wait_for(desk.step_entered.wait(), 2.0)
        task_b = b.hear("click Queued button")
        assert task_b is not None
        assert b._task is task_b

        # Fire human takeover while Task B is queued behind Task A
        eng.trigger_takeover("human mouse moved")
        desk.step_gate.set()
        await asyncio.sleep(0.05)

        assert b.phase == "idle"
        assert b.busy is False
        assert b._task is None

        # Resume after takeover -> state must be "listening", NEVER stuck in "acting"!
        resp = await d.resume()
        assert resp["state"] == "listening"
        assert eng.state == "listening"
        assert ("click", "Queued button", False) not in desk.calls

        await d.shutdown()
        assert eng.watch.pointer_exempt is None and eng.watch.key_exempt is None

    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 3 — Blueprint #3: Persistent Multi-Step Walkthrough Orchestration
# ══════════════════════════════════════════════════════════════════════════════


def test_group3_walkthrough_lifecycle_hands_off_exit_other_and_cleanup(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk(
            fail={"Hidden Submenu Option"},
            rects={
                "Appearance": GRect(200, 300, 100, 30),
                "Dark style": GRect(400, 300, 120, 30),
                "Unrelated Button": GRect(900, 900, 100, 30),
            },
            monitor_for="DP-2",
        )
        replies = [
            # Turn 1: guidance-only turn creating a 2-step checklist + Step 1 annotation (plus blocked focus_window!)
            _plan_body(
                {"op": "fast", "fast": "focus_window", "args": json.dumps({"app": "firefox"})},
                {"op": "annotate", "target": "Appearance", "text": "Appearance",
                 "args": json.dumps({"kind": "step", "number": 1})},
                {"op": "checklist", "text": "Dark mode",
                 "args": json.dumps({"items": ["Open Appearance", "Dark style"]})},
                say="Open Appearance, then pick Dark style.",
                walk="teach",
            ),
            # Turn 2: "okay next" -> checks off step 1 without emitting an annotate -> brain synthesizes step 2 highlight!
            _plan_body(
                {"op": "check", "target": "1", "args": json.dumps({"status": "done"})},
                say="Now choose Dark style.",
                walk="teach",
            ),
            # Turn 3: walk="other" trying to click the active walkthrough highlight ("Dark style") -> refused by backstop!
            _plan_body(
                {"op": "click", "target": "Dark style"},
                done=True,
                walk="other",
            ),
            # Turn 3 Round 2: planner recovers after refusal
            _plan_body(say="Keeping walkthrough active.", done=True, walk="other"),
            # Turn 4: walk="other" unrelated command -> succeeds and keeps walkthrough alive!
            _plan_body(
                {"op": "fast", "fast": "app_audio", "args": json.dumps({"app": "discord", "delta": -10})},
                done=True,
                walk="other",
            ),
            # Turn 5: walk="exit" ("just do it for me") -> clears walkthrough and clicks Dark style in SAME turn!
            _plan_body(
                {"op": "click", "target": "Dark style"},
                done=True,
                walk="exit",
            ),
        ]
        b, desk, tr, bus = _mk_brain(replies, desk, fast_lane=True)

        # Verify mutating fast ops stripped from _TEACH_ALLOWED_FAST
        for mut in ("focus_window", "focus_monitor", "workspace", "switch_tab"):
            assert mut not in _TEACH_ALLOWED_FAST

        # Turn 1: enters walkthrough with Step 1 active, focus_window skipped, announce=False, monitor="DP-2" stamped!
        await b.hear("where do I turn on dark mode?")
        assert b.walkthrough_active is True
        assert b._walkthrough is not None
        assert b._walkthrough.items[0].status == "active"
        assert b._walkthrough.items[1].status == "pending"
        assert ("fast", "focus_window", {"app": "firefox"}) not in desk.calls
        assert desk.click_kwargs[0]["announce"] is False
        ov_adds = [ev.data for ev in bus.history if ev.kind == "overlay_add"]
        assert ov_adds[-1]["monitor"] == "DP-2"
        assert not [ev for ev in bus.history if ev.kind == "target"]  # zero duplicate target ring!

        # Speculate is disabled while walkthrough_active
        b.speculative_planning = True
        assert b.start_speculate("okay next") is None
        b.speculative_planning = False

        # Turn 2: forces fresh 1280px vision, injects Walkthrough context_line, clears old highlight, synthesizes Step 2!
        first_hl_id = b._walkthrough.highlight_id
        await b.hear("okay next")
        assert b.walkthrough_active is True
        assert "Walkthrough (" in tr.prompts()[1]
        assert desk.perceive_needs[-1].image is True and desk.perceive_needs[-1].fresh is True
        assert "walkthrough" in desk.perceive_needs[-1].reasons
        # Previous highlight cleared, new Step 2 highlight drawn
        cleared_ids = [ev.data.get("id") for ev in bus.history if ev.kind == "overlay_clear"]
        assert first_hl_id in cleared_ids
        assert b._walkthrough.highlight_id != first_hl_id and b._walkthrough.highlight_id != ""
        assert b._walkthrough.cursor == 1

        # Turn 3: walk="other" click landing on active walkthrough highlight is refused!
        await b.hear("click that button")
        assert b.walkthrough_active is True
        assert any("refused: click lands on active walkthrough highlight" in d for d in b.history[-1].did)

        # Turn 4: walk="other" unrelated side command runs and keeps walkthrough alive!
        await b.hear("turn down discord")
        assert b.walkthrough_active is True
        assert ("fast", "app_audio", {"app": "discord", "delta": -10}) in desk.calls

        # Turn 5: walk="exit" clears walkthrough + overlays and clicks Dark style in same turn!
        await b.hear("just do it for me")
        assert b.walkthrough_active is False
        assert ("click", "Dark style", False) in desk.calls

    asyncio.run(go())


def test_group3_walkthrough_not_visible_guidance_completion_timeout_dismiss_and_closewindow(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk(fail={"Hidden Submenu Option"})
        b, desk, tr, bus = _mk_brain([
            _plan_body(
                {"op": "checklist", "text": "Guide", "args": json.dumps({"items": ["Open menu", "Hidden Submenu Option"]})},
                {"op": "annotate", "target": "Hidden Submenu Option", "text": "Hidden Submenu Option",
                 "args": json.dumps({"kind": "step", "number": 2})},
                say="Open menu first, then pick Hidden Submenu Option.",
                walk="teach",
            ),
            # Complete both steps -> finite expiry + walkthrough clears
            _plan_body(
                {"op": "check", "target": "1", "args": json.dumps({"status": "done"})},
                {"op": "check", "target": "2", "args": json.dumps({"status": "done"})},
                say="All done!",
                walk="teach",
            ),
        ], desk, fast_lane=False)

        # Not-yet-visible target treated as valid guidance (1 round, no replan loop)
        await b.hear("walk me through this")
        assert b.walkthrough_active is True
        assert b.metrics[-1].rounds == 1 and b.metrics[-1].outcome == "done"

        # Cancel / manual user click does NOT wipe walkthrough
        b.cancel("manual_click")
        assert b.walkthrough_active is True

        # Completing all steps clears walkthrough and emits finite-expiry checklist
        await b.hear("finished both steps")
        assert b.walkthrough_active is False
        cl_events = [ev.data for ev in bus.history if ev.kind == "checklist"]
        assert cl_events[-1]["duration_ms"] > 0

        # Anchor window close (Hyprland closewindow event via Daemon) + idle timeout + overlay_dismissed
        b2, desk2, _tr2, bus2 = _mk_brain([
            _plan_body(
                {"op": "checklist", "text": "Steps", "args": json.dumps({"items": ["Step A", "Step B"]})},
                walk="teach",
            ),
            _plan_body(
                {"op": "checklist", "text": "Steps 2", "args": json.dumps({"items": ["Step C", "Step D"]})},
                walk="teach",
            ),
            _plan_body(
                {"op": "checklist", "text": "Steps 3", "args": json.dumps({"items": ["Step E", "Step F"]})},
                walk="teach",
            ),
        ], _FakeDesk(), fast_lane=False)
        eng = _FakeEngine(desk2)
        eng.bus = bus2
        d = Daemon(eng, _FakeVoice(), b2, SpendMeter(5.0), tmp_path)  # type: ignore[arg-type]
        d._loop = asyncio.get_running_loop()

        # 1) closewindow matching anchor clears walkthrough
        await b2.hear("show me how to configure it")
        assert b2.walkthrough_active is True
        d._hypr_event(SimpleNamespace(name="closewindow", data="win1"))  # matches 0xwin1
        await asyncio.sleep(0.02)
        assert b2.walkthrough_active is False

        # 2) overlay_dismissed clears walkthrough
        await b2.hear("show me how to configure it again")
        assert b2.walkthrough_active is True
        cid = b2._walkthrough.checklist_id  # type: ignore[union-attr]
        b2.overlay_dismissed(cid)
        assert b2.walkthrough_active is False

        # 3) 5-min idle timeout clears walkthrough
        await b2.hear("show me how to configure it third time")
        assert b2.walkthrough_active is True
        b2._walkthrough_idle_timeout_s = 0.01
        await asyncio.sleep(0.02)
        assert b2.walkthrough_active is False

    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 4 — Precision Targeting Wiring (`quote`, `nth`, `to_quote`, `STEP_RESERVE_USD`)
# ══════════════════════════════════════════════════════════════════════════════


def test_group4_precision_targeting_forwarding_and_schema_cap() -> None:
    assert STEP_RESERVE_USD >= 0.02
    # Guardrail: PLAN_SCHEMA optional params must remain <= 24 (currently 19)
    top_opt = len(PLAN_SCHEMA["properties"]) - len(PLAN_SCHEMA["required"])
    step_opt = len(STEP_SCHEMA["properties"]) - len(STEP_SCHEMA["required"])
    assert top_opt + step_opt <= 24

    # parse_plan parses quote/nth/to_quote/to_nth via args JSON without new schema params
    p = parse_plan({
        "done": True,
        "steps": [
            {"op": "click", "target": "the paragraph", "args": json.dumps({"quote": "hello", "nth": 2})},
            {"op": "hover", "target": "the editor", "args": json.dumps({"quote": "world", "nth": 3})},
            {"op": "drag", "target": "the editor", "args": json.dumps({"quote": "foo", "nth": 2, "to_quote": "bar", "to_nth": 4})},
            {"op": "annotate", "target": "the editor", "text": "Here", "args": json.dumps({"quote": "baz", "nth": 2})},
        ],
    })
    assert p.steps[0].quote == "hello" and p.steps[0].nth == 2
    assert p.steps[2].to_quote == "bar" and p.steps[2].to_nth == 4

    async def go() -> None:
        recorded_steps: list[tuple[Any, dict[str, Any]]] = []
        recorded_drags: list[dict[str, Any]] = []

        class _StubEngine:
            def __init__(self) -> None:
                self.epoch = EpochClock()
                self.ipc = SimpleNamespace(
                    active_client=lambda: Client("0x1", 1, "code", "editor", GRect(0, 0, 800, 600), "1", 0, False, 0),
                    clients=lambda: [],
                    monitors=lambda: [Monitor("DP-3", GRect(0, 0, 1920, 1080), 0, 1.0, True, "1")],
                )
                self.actuator = SimpleNamespace(paused=False)

            def layout(self) -> Layout:
                return Layout([Monitor("DP-3", GRect(0, 0, 1920, 1080), 0, 1.0, True, "1")])

            async def step(self, intent: Any, mode: str = "act", gate: Any = None, tier0: bool = True,
                           bill: Any = None, settle_mode: str = "full", button: str = "left", count: int = 1,
                           hover_only: bool = False, modifiers: tuple[str, ...] = (), terminal: bool = False,
                           at: Any = None, announce: bool = True) -> StepResult:
                recorded_steps.append((intent, {"mode": mode, "hover_only": hover_only, "announce": announce}))
                return StepResult(intent.epoch, True, "tier1", target=GRect(10, 20, 50, 20), target_label="word")

            async def drag(self, target: str, epoch: int, **kwargs: Any) -> StepResult:
                recorded_drags.append({"target": target, **kwargs})
                return StepResult(epoch, True, "tier1", target=GRect(10, 20, 50, 20), target_label="word")

        eng = _StubEngine()
        ed = EngineDesk(eng, dry=False)
        tr = _FakeTransport([_plan_body(
            {"op": "click", "target": "the paragraph", "args": json.dumps({"quote": "hello", "nth": 2})},
            {"op": "hover", "target": "the editor", "args": json.dumps({"quote": "world", "nth": 3})},
            {"op": "drag", "target": "the editor", "args": json.dumps({"quote": "foo", "nth": 2, "to_quote": "bar", "to_nth": 4})},
            {"op": "annotate", "target": "the editor", "text": "Here", "args": json.dumps({"quote": "baz", "nth": 2})},
        )])
        b = VoiceBrain(ed, BrainLLM(_AnthropicKeys(), tr), EventBus(), SpendMeter(5.0),  # type: ignore[arg-type]
                       fast=HAIKU, fast_lane=False, speculative_planning=False)
        await b.hear("select words")

        assert len(recorded_steps) == 3  # click, hover, annotate
        assert recorded_steps[0][0].quote == "hello" and recorded_steps[0][0].nth == 2 and recorded_steps[0][1]["announce"] is True
        assert recorded_steps[1][0].quote == "world" and recorded_steps[1][0].nth == 3 and recorded_steps[1][1]["hover_only"] is True
        assert recorded_steps[2][0].quote == "baz" and recorded_steps[2][0].nth == 2 and recorded_steps[2][1]["announce"] is False
        assert len(recorded_drags) == 1
        assert recorded_drags[0]["quote"] == "foo" and recorded_drags[0]["nth"] == 2
        assert recorded_drags[0]["to_quote"] == "bar" and recorded_drags[0]["to_nth"] == 4

    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 5 — Typing Insert-at-Caret & Round 2+ Busy-App Screenshots
# ══════════════════════════════════════════════════════════════════════════════


def test_group5_type_insert_append_replace_and_round2_busy_app_screenshot() -> None:
    async def go() -> None:
        desk = _FakeDesk(percepts=[
            Perception(ui=[f"#{i} button 'B{i}'" for i in range(60)], ui_count=85, ui_total_nodes=120, ui_source="fresh"),
            Perception(ui=["#1 entry 'Subject'"], ui_count=85, ui_total_nodes=120, ui_source="fresh"),
        ])
        b, desk, _tr, _bus = _mk_brain([
            # Round 1: click Compose (done=False) -> Round 2 sees prev_ui_count=85 (>60) -> attaches screenshot!
            _plan_body({"op": "click", "target": "Compose"}, done=False),
            # Round 2: type with explicit mode="insert", then append, then replace
            _plan_body(
                {"op": "type", "text": ": hello", "args": json.dumps({"mode": "insert"})},
                {"op": "type", "text": " world", "append": True},
                {"op": "type", "text": "fresh", "args": json.dumps({"mode": "replace"})},
                done=True,
            ),
        ], desk, fast_lane=False)

        await b.hear("open compose and edit")
        assert len(desk.perceive_needs) >= 2
        assert desk.perceive_needs[0].image is False
        assert desk.perceive_needs[1].image is True and "ui_truncated" in desk.perceive_needs[1].reasons
        assert desk.type_calls == [(": hello", "insert"), (" world", "append"), ("fresh", "replace")]

        # Utterance-inferred insert ("insert a colon right here")
        b2, desk2, _tr2, _bus2 = _mk_brain([
            _plan_body({"op": "type", "text": ":"}, done=True),
        ], _FakeDesk(), fast_lane=False)
        await b2.hear("insert a colon right here")
        assert desk2.type_calls == [(":", "insert")]

    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 6 — Pixel-Aware wait_for, >30 s Stuck-Loop Exemption, Balanced Comparisons
# ══════════════════════════════════════════════════════════════════════════════


def test_group6_wait_for_zero_atspi_pixel_change_and_long_wait_stuck_loop_exemption() -> None:
    async def go() -> None:
        # 1) EngineDesk.wait_for detects pixel changes on a zero-AT-SPI terminal via capture_content_sig/content_changed
        foot = Client("0xfoot", 99, "foot", "foot", GRect(0, 0, 800, 600), "1", 0, False, 0)
        sigs = ["00" * 16, "00" * 16, "ff" * 16]

        class _ZeroAtspiEngine:
            def __init__(self) -> None:
                self.epoch = EpochClock()
                self.actuator = SimpleNamespace(paused=False)
                self.ipc = SimpleNamespace(active_client=lambda: foot, clients=lambda: [foot])
                self.reader = SimpleNamespace(
                    read=lambda _c, _w=True, commit_if=None: SimpleNamespace(candidates=[], screen_hash="", total_nodes=0),
                    read_text=lambda _c, _b=4000: SimpleNamespace(render=lambda _n=4000: ""),
                )

            async def capture_content_sig(self, client: Any = None) -> tuple[str, GRect]:
                val = sigs.pop(0) if len(sigs) > 1 else sigs[0]
                return val, foot.rect

            @staticmethod
            def content_changed(a: str, b: str, _rect: Any = None) -> bool:
                return bool(a and b and a != b)

        ed = EngineDesk(_ZeroAtspiEngine(), dry=False)
        out_chg = await ed.wait_for("change", 2000, ed.epoch.current, kind="change", poll_s=0.01)
        assert out_chg.ok and "visual change" in out_chg.detail

        # Also works for kind="text" on zero-AT-SPI window when pixels update
        sigs[:] = ["11" * 16, "ee" * 16]
        out_txt = await ed.wait_for("tests passed", 2000, ed.epoch.current, kind="text", poll_s=0.01)
        assert out_txt.ok and "zero-AT-SPI" in out_txt.detail

        # 2) >30 s wait across 3 consecutive wait_for timeouts MUST NOT trip stuck_loop abort or escalate!
        desk = _FakeDesk()
        desk.wait_for_outcomes = [
            Outcome(False, "Timed out waiting for 'build done'"),
            Outcome(False, "Timed out waiting for 'build done'"),
            Outcome(False, "Timed out waiting for 'build done'"),
            Outcome(True, "appeared: build done"),
        ]
        wf_step = {"op": "wait_for", "target": "build done", "amount": 15000, "args": json.dumps({"kind": "change"})}
        b, desk, tr, _bus = _mk_brain([
            _plan_body(wf_step, done=False),
            _plan_body(wf_step, done=False),
            _plan_body(wf_step, done=False),
            _plan_body(wf_step, done=True),
        ], desk, fast_lane=False, max_rounds=4)
        await b.hear("wait for the build to finish")
        assert b.metrics[-1].outcome == "done"
        assert b.metrics[-1].rounds == 4
        assert [p["model"] for p in tr.payloads] == [HAIKU.id] * 4  # never falsely escalated or stuck-aborted!

    asyncio.run(go())


def test_group6_balanced_multi_window_text_budget_and_multi_monitor_targets() -> None:
    async def go() -> None:
        m_left = Monitor("DP-2", GRect(0, 0, 1440, 2560), 1, 1.0, False, "2")
        m_mid = Monitor("DP-3", GRect(1440, 600, 5120, 1440), 0, 1.0, True, "1")
        m_right = Monitor("DP-1", GRect(6560, 0, 1440, 2560), 3, 1.0, False, "3")
        w1 = Client("0x1", 1, "code", "FileA.py", GRect(1440, 600, 2560, 1440), "1", 1, False, 0)
        w2 = Client("0x2", 2, "foot", "Terminal", GRect(4000, 600, 2560, 1440), "1", 1, False, 1)
        w3 = Client("0x3", 3, "chrome", "Docs", GRect(0, 0, 1440, 2560), "2", 0, False, 2)
        w4 = Client("0x4", 4, "discord", "Chat", GRect(6560, 0, 1440, 2560), "3", 2, False, 3)

        captured_rects: list[GRect] = []

        class _MultiEngine:
            def __init__(self) -> None:
                self.epoch = EpochClock()
                self.ipc = SimpleNamespace(
                    active_client=lambda: w1,
                    clients=lambda: [w1, w2, w3, w4],
                    monitors=lambda: [m_left, m_mid, m_right],
                    layers=lambda: [],
                )
                self.redactor = None
                self.warm = None
                self.reader = SimpleNamespace(
                    read=lambda _c, _w=True, commit_if=None: SimpleNamespace(candidates=[], total_nodes=10, read_gen=1),
                    read_text=lambda c, budget: SimpleNamespace(render=lambda b: (f"{c.cls}_" * 2000)[:b]),
                )
                self.capture = SimpleNamespace(
                    capture=self._cap,
                    capture_batch=self._cap_batch,
                )

            def layout(self) -> Layout:
                return Layout([m_left, m_mid, m_right])

            async def _cap(self, rect: GRect, side: int) -> Frame:
                captured_rects.append(rect)
                return Frame(b"jpg", rect, side, side)

            async def _cap_batch(self, items: list[tuple[GRect, int]]) -> list[Frame]:
                return [await self._cap(r, s) for r, s in items]

        ed = EngineDesk(_MultiEngine(), dry=False)

        # 1) Fair text budget across 4 verbose windows: Window 1 must NOT starve Windows 2-4!
        p_all = await ed.perceive(ScreenNeed(ui=False, text=True, image=False, scope="desktop"))
        for cls_name in ("code", "foot", "chrome", "discord"):
            assert f"[{cls_name} " in p_all.text
            assert f"{cls_name}_{cls_name}" in p_all.text

        # 2) Explicit multi-monitor pair ("Compare left and right monitor") captures ONLY DP-2 and DP-1!
        captured_rects.clear()
        p_pair = await ed.perceive(ScreenNeed(ui=False, text=False, image=True, scope="desktop",
                                              monitors=["left", "right"], reasons=["multi_target"]))
        assert [cap for cap, _f in p_pair.images] == ["monitor DP-2 (whole screen)", "monitor DP-1 (whole screen)"]

        # 3) Multi-window comparison ("Compare these two windows") captures balanced per-window 1280px frames!
        captured_rects.clear()
        p_wins = await ed.perceive(ScreenNeed(ui=False, text=False, image=True, scope="desktop",
                                              reasons=["multi_target"]))
        assert len(p_wins.images) == 4
        assert p_wins.images[0][0].startswith("window code ")
        assert p_wins.images[1][0].startswith("window foot ")
        assert captured_rects[0] == w1.rect and captured_rects[1] == w2.rect

    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# GROUP 7 — Quickshell READ_FAST, Session Chaining, Short-Reply Restyle, Confirm
#           Correction/"continue", Privacy Redaction, Sticky Round 4+ Escalation
# ══════════════════════════════════════════════════════════════════════════════


def test_group7_quickshell_read_fast_and_session_chaining_and_muted_silence(tmp_path: Path) -> None:
    async def go() -> None:
        # 1) Quickshell READ_FAST flows count back to planner on Round 2
        assert "qs_ipc" in READ_FAST
        desk = _FakeDesk()
        desk.fast_results["qs_ipc"] = Outcome(True, "7")
        b, desk, tr, bus = _mk_brain([
            _plan_body({"op": "fast", "fast": "qs_ipc",
                        "args": json.dumps({"target": "notifications", "function": "count"})}, done=False),
            _plan_body(say="You have 7 notifications.", done=True),
        ], desk, fast_lane=False)
        await b.hear("how many notifications do I have?")
        assert "ok -> 7" in tr.prompts()[1]
        assert any(ev.data.get("text") == "You have 7 notifications." for ev in bus.history if ev.kind == "say")

        # 2) Planner session chaining: "Close this window and go to sleep" runs close + sleep without self-cancelling
        desk2 = _FakeDesk()
        b2, desk2, _tr2, bus2 = _mk_brain([
            _plan_body(
                {"op": "fast", "fast": "window_action", "args": json.dumps({"action": "close"})},
                {"op": "fast", "fast": "session", "args": json.dumps({"action": "sleep"})},
                done=True,
            ),
        ], desk2, fast_lane=False)
        eng = _FakeEngine(desk2)
        eng.bus = bus2
        voice = _FakeVoice()
        tts_spoken: list[str] = []
        tts = SimpleNamespace(enabled=True, speaking=False, cancel=lambda _r="": None,
                              estimate_usd=lambda _t: 0.001, speak=lambda t: tts_spoken.append(t),
                              set_enabled=lambda on: setattr(tts, "enabled", on))
        d = Daemon(eng, voice, b2, SpendMeter(5.0), tmp_path, tts=tts)  # type: ignore[arg-type]
        d.muted = False

        t_chain = d._command("Close this window and go to sleep")
        assert t_chain is not None
        await asyncio.wait_for(t_chain, 2.0)
        assert ("fast", "window_action", {"action": "close"}) in desk2.calls
        assert d.muted is True
        assert voice.muted_calls >= 1
        assert b2.metrics[-1].outcome == "done"

        # 3) Guardrail: muted typed HUD command MUST stay completely silent (zero TTS!)
        tts_spoken.clear()
        b3, _d3, _tr3, bus3 = _mk_brain([_plan_body(say="Battery is at 90%.", done=True)], fast_lane=False)
        eng3 = _FakeEngine(_d3)
        eng3.bus = bus3
        d3 = Daemon(eng3, _FakeVoice(), b3, SpendMeter(5.0), tmp_path, tts=tts)  # type: ignore[arg-type]
        d3.muted = True
        t_muted = d3._command("what is my battery", typed=True)
        assert t_muted is not None
        await asyncio.wait_for(t_muted, 2.0)
        assert tts_spoken == []

    asyncio.run(go())


def test_group7_short_reply_overlay_style_via_hud_process_and_ttl_refresh(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk()
        b, desk, _tr, bus = _mk_brain([
            _plan_body(say="42", done=True),
            _plan_body({"op": "overlay_style", "args": json.dumps({"color": "red"})}, done=True),
            _plan_body({"op": "overlay_style", "args": json.dumps({"size": "bigger"})}, done=True),
        ], desk, fast_lane=False)
        eng = _FakeEngine(desk)
        eng.bus = bus
        hp = HudProcess(Session({"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False), bus, "DP-3")
        update_calls: list[tuple[Any, bool, dict[str, Any]]] = []
        orig_update = hp.update_annotation

        def _spy_update(ann_id: str | None = None, *, promote_say: bool = False, **kwargs: Any) -> None:
            update_calls.append((ann_id, promote_say, dict(kwargs)))
            orig_update(ann_id, promote_say=promote_say, **kwargs)

        hp.update_annotation = _spy_update  # type: ignore[method-assign]
        _d = Daemon(eng, _FakeVoice(), b, SpendMeter(5.0), tmp_path, hud=hp)  # type: ignore[arg-type]

        await b.hear("what is six times seven")
        await b.hear("write that in red")
        ttl1 = b._say_card_until
        await asyncio.sleep(0.02)
        await b.hear("make it bigger")
        ttl2 = b._say_card_until

        assert len(update_calls) == 2
        assert update_calls[0][1] is True and update_calls[0][2]["color"] == "red"
        assert update_calls[1][1] is True and update_calls[1][2]["size"] == "bigger"
        assert ttl2 > ttl1

        m = _hud_of(bus)
        card = m.annotations["say-card"]
        assert card.text == "42" and card.style.fg == "red" and card.style.font_scale == pytest.approx(1.25)

    asyncio.run(go())


def test_group7_confirm_continue_and_correction_dispatch() -> None:
    async def go() -> None:
        # 1) "continue" approves pending confirmation
        b1, desk1, _tr1, _bus1 = _mk_brain([
            _plan_body({"op": "click", "target": "Send", "destructive": True, "label": "Send message"}, done=True),
        ], fast_lane=False)
        t1 = b1.hear("send the message")
        assert t1 is not None
        for _ in range(40):
            if b1.confirming:
                break
            await asyncio.sleep(0.01)
        assert b1.confirming
        b1.hear("continue")
        await asyncio.wait_for(t1, 2.0)
        assert b1.metrics[-1].outcome == "done"

        # 2) "No, send it to Bob instead" declines pending step and dispatches extracted correction!
        b2, desk2, tr2, _bus2 = _mk_brain([
            _plan_body({"op": "click", "target": "Send", "destructive": True, "label": "Send email"}, done=True),
            _plan_body({"op": "click", "target": "Bob"}, done=True),
        ], fast_lane=False)
        t2 = b2.hear("send email to Alice")
        assert t2 is not None
        for _ in range(40):
            if b2.confirming:
                break
            await asyncio.sleep(0.01)
        assert b2.confirming
        t_corr = b2.hear("No, send it to Bob instead")
        assert t_corr is not None
        await asyncio.wait_for(t_corr, 2.0)
        assert 'User says: "send it to Bob instead"' in tr2.prompts()[-1]
        assert ("click", "Bob", False) in desk2.calls

    asyncio.run(go())


def test_group7_private_title_redaction_and_password_manager_clipboard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def go() -> None:
        priv_act = Win("google-chrome", "Secret Banking - Google Chrome (Incognito)", "1", "0xpriv", [0, 0, 1000, 800])
        priv_bg = Win("bitwarden", "Bitwarden - My Vault", "2", "0xbw", [0, 0, 800, 600])
        desk = _FakeDesk(ctx=DeskContext(priv_act, "DP-3", [priv_act, priv_bg]))
        rec_events: list[tuple[str, dict[str, Any]]] = []
        recorder = SimpleNamespace(
            next_turn=lambda: 1,
            record=lambda kind, **data: rec_events.append((kind, data)),
            capture_async=lambda *a, **kw: None,
            clear_turn=lambda _tid: None,
        )
        t = _FakeTransport([_plan_body(say="Done.", done=True)])
        b = VoiceBrain(desk, BrainLLM(_AnthropicKeys(), t), EventBus(), SpendMeter(5.0),  # type: ignore[arg-type]
                       fast=HAIKU, fast_lane=False, speculative_planning=False, recorder=recorder)
        await b.hear("check status")

        prompt = t.prompts()[0]
        assert "Secret Banking" not in prompt
        assert "My Vault" not in prompt
        assert PRIVATE_TITLE_PLACEHOLDER in prompt

        turn_starts = [data for kind, data in rec_events if kind == "turn.start"]
        assert turn_starts
        assert turn_starts[0]["active_window"]["title"] == PRIVATE_TITLE_PLACEHOLDER
        assert all(w["title"] == PRIVATE_TITLE_PLACEHOLDER for w in turn_starts[0]["open_windows"])

    asyncio.run(go())

    # Clipboard x-kde-passwordManagerHint redaction
    cb = Clipboard(Session({"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False))

    def _fake_run(args: list[str], **_kw: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args, 0, stdout=b"x-kde-passwordManagerHint\ntext/plain;charset=utf-8\n", stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    clip = cb.read_selection(primary=False)
    assert clip.text == ""
    assert "password manager" in clip.note.lower()


def test_group7_post_escalation_round4_stays_on_escalation_model_and_recovers() -> None:
    async def go() -> None:
        desk = _FakeDesk(fail={"Wrong A", "Wrong B", "Minor Miss C"})
        b, desk, tr, _bus = _mk_brain([
            _plan_body({"op": "click", "target": "Wrong A"}, done=True),       # Round 1 (Haiku, fail 1)
            _plan_body({"op": "click", "target": "Wrong B"}, done=True),       # Round 2 (Haiku, fail 2 -> escalate!)
            _plan_body({"op": "click", "target": "Minor Miss C"}, done=True),  # Round 3 (Sonnet, 1st post-esc miss -> retry!)
            _plan_body({"op": "click", "target": "Real Target"}, done=True),   # Round 4 (MUST stay Sonnet, succeeds!)
        ], desk, fast_lane=False, max_rounds=5)

        await b.hear("click the real target")
        models = [p["model"] for p in tr.payloads]
        assert models == [HAIKU.id, HAIKU.id, SONNET.id, SONNET.id]
        assert b.metrics[-1].outcome == "done"
        assert ("click", "Real Target", False) in desk.calls

    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# REVIEW FIXES (on top of 65f7203)
# ══════════════════════════════════════════════════════════════════════════════


def test_review_fix1_daemon_start_preserves_hud_takeover_exemption(tmp_path: Path) -> None:
    """Bug #1: Daemon.start() must NOT clear the HUD takeover exemption wired in __init__; only shutdown() clears it."""
    async def go() -> None:
        desk = _FakeDesk()
        b, desk, _tr, bus = _mk_brain([], desk, fast_lane=False)
        eng = _FakeEngine(desk)
        eng.bus = bus
        voice = _FakeVoice()

        class _FakeHud:
            on_ack = None

            def __init__(self) -> None:
                self.drawer_open = False
                self.started = False
                self.stopped = False

            def owns_interactive_point(self, pt: GPoint) -> bool:
                return 100 <= pt.x <= 200 and 0 <= pt.y <= 40

            def set_state(self, *_a: Any, **_kw: Any) -> None:
                pass

            def on_mic_toggle(self, *_a: Any, **_kw: Any) -> None:
                pass

            def on_text_submit(self, *_a: Any, **_kw: Any) -> None:
                pass

            def on_dismiss(self, *_a: Any, **_kw: Any) -> None:
                pass

            def on_checklist_item_click(self, *_a: Any, **_kw: Any) -> None:
                pass

            def on_settings_action(self, *_a: Any, **_kw: Any) -> None:
                pass

            def set_tts(self, *_a: Any, **_kw: Any) -> None:
                pass

            def set_speed(self, *_a: Any, **_kw: Any) -> None:
                pass

            def set_planner(self, *_a: Any, **_kw: Any) -> None:
                pass

            async def start(self) -> None:
                self.started = True

            async def stop(self) -> None:
                self.stopped = True

        hud = _FakeHud()
        d = Daemon(eng, voice, b, SpendMeter(5.0), tmp_path, hud=hud)  # type: ignore[arg-type]
        await d.start(False)
        try:
            assert hud.started is True
            assert eng.watch.pointer_exempt == hud.owns_interactive_point
            assert eng.watch.pointer_exempt(GPoint(150, 20)) is True
            assert eng.watch.pointer_exempt(GPoint(500, 500)) is False
            assert eng.watch.key_exempt is not None
            assert eng.watch.key_exempt() is False
            hud.drawer_open = True
            assert eng.watch.key_exempt() is True
        finally:
            await d.shutdown()
        assert hud.stopped is True
        assert eng.watch.pointer_exempt is None
        assert eng.watch.key_exempt is None

    asyncio.run(go())


def test_review_fix2_walkthrough_single_highlight_no_orphan_overlays() -> None:
    """Bug #2: Walkthrough teach rounds must draw at most ONE active-step highlight and leave zero orphan overlays."""
    async def go() -> None:
        rects = {
            "Appearance": GRect(200, 300, 100, 30),
            "Dark style": GRect(400, 300, 120, 30),
            "Accent color": GRect(600, 300, 120, 30),
        }
        # Scenario A: 2 explicit annotate steps in one walkthrough teach round -> only Step 1 drawn, zero orphans on exit
        desk_a = _FakeDesk(rects=rects, monitor_for="DP-2")
        b_a, desk_a, _tr_a, bus_a = _mk_brain([
            _plan_body(
                {"op": "checklist", "text": "Dark mode", "args": json.dumps({"items": ["Open Appearance", "Dark style"]})},
                {"op": "annotate", "target": "Appearance", "text": "Appearance",
                 "args": json.dumps({"kind": "step", "number": 1})},
                {"op": "annotate", "target": "Dark style", "text": "Dark style",
                 "args": json.dumps({"kind": "step", "number": 2})},
                say="Start by opening Appearance.",
                walk="teach",
            ),
            _plan_body(say="Exiting.", done=True, walk="exit"),
        ], desk_a, fast_lane=False)

        await b_a.hear("walk me through turning on dark mode")
        assert b_a.walkthrough_active is True
        assert b_a._walkthrough is not None
        ov_adds = [ev.data for ev in bus_a.history if ev.kind == "overlay_add"]
        assert len(ov_adds) == 1
        assert ov_adds[0]["label"] == "Appearance"
        assert b_a._walkthrough.highlight_id == ov_adds[0]["id"]
        assert {k for k in b_a.overlays if k.startswith("popoff-")} == {ov_adds[0]["id"]}
        assert ("click", "Appearance", True) in desk_a.calls
        assert ("click", "Dark style", True) not in desk_a.calls

        # Exit clears the single highlight and leaves zero orphan overlays
        await b_a.hear("never mind")
        assert b_a.walkthrough_active is False
        assert not {k for k in b_a.overlays if k.startswith("popoff-") or k == "checklist"}
        cleared = {ev.data.get("id") for ev in bus_a.history if ev.kind == "overlay_clear"}
        assert ov_adds[0]["id"] in cleared

        # Scenario B: _teach_step converts 2 planned clicks alongside a checklist, then follow-up emits 2 annotates
        desk_b = _FakeDesk(rects=rects, monitor_for="DP-2")
        b_b, desk_b, _tr_b, bus_b = _mk_brain([
            _plan_body(
                {"op": "checklist", "text": "Theme", "args": json.dumps({"items": ["Appearance", "Dark style", "Accent color"]})},
                {"op": "click", "target": "Appearance"},
                {"op": "click", "target": "Dark style"},
                say="Click Appearance first.",
                walk="teach",
            ),
            _plan_body(
                {"op": "check", "target": "1", "args": json.dumps({"status": "done"})},
                {"op": "annotate", "target": "Dark style", "text": "Dark style"},
                {"op": "annotate", "target": "Accent color", "text": "Accent color"},
                say="Now choose Dark style.",
                walk="teach",
            ),
            _plan_body({"op": "click", "target": "Dark style"}, done=True, walk="exit"),
        ], desk_b, fast_lane=False)

        await b_b.hear("how do I change theme?")
        ov_adds_b = [ev.data for ev in bus_b.history if ev.kind == "overlay_add"]
        assert len(ov_adds_b) == 1
        assert ov_adds_b[0]["label"] == "Appearance"
        first_hl = ov_adds_b[0]["id"]
        assert b_b._walkthrough is not None and b_b._walkthrough.highlight_id == first_hl

        await b_b.hear("okay next")
        ov_adds_b = [ev.data for ev in bus_b.history if ev.kind == "overlay_add"]
        assert len(ov_adds_b) == 2
        assert ov_adds_b[1]["label"] == "Dark style"
        second_hl = ov_adds_b[1]["id"]
        assert b_b._walkthrough is not None and b_b._walkthrough.highlight_id == second_hl
        assert {k for k in b_b.overlays if k.startswith("popoff-")} == {second_hl}

        await b_b.hear("just do it for me")
        assert b_b.walkthrough_active is False
        assert not {k for k in b_b.overlays if k.startswith("popoff-") or k == "checklist"}
        cleared_b = {ev.data.get("id") for ev in bus_b.history if ev.kind == "overlay_clear"}
        assert {first_hl, second_hl}.issubset(cleared_b)

    asyncio.run(go())


def test_review_fix3_walkthrough_idle_expiry_fires_via_background_timer(tmp_path: Path) -> None:
    """Bug #3: Idle walkthrough overlays must auto-clear via background timer without waiting for another read/turn."""
    async def go() -> None:
        desk = _FakeDesk(rects={"Appearance": GRect(200, 300, 100, 30)}, monitor_for="DP-2")
        b, desk, _tr, bus = _mk_brain([
            _plan_body(
                {"op": "checklist", "text": "Guide", "args": json.dumps({"items": ["Open Appearance", "Pick Dark"]})},
                {"op": "annotate", "target": "Appearance", "text": "Appearance"},
                say="Start with Appearance.",
                walk="teach",
            ),
            # Second walkthrough to test timer reset + clean cancellation on Daemon.shutdown()
            _plan_body(
                {"op": "checklist", "text": "Guide 2", "args": json.dumps({"items": ["Step 1", "Step 2"]})},
                {"op": "annotate", "target": "Appearance", "text": "Appearance"},
                say="Start again.",
                walk="teach",
            ),
            _plan_body(
                {"op": "annotate", "target": "Appearance", "text": "Appearance"},
                say="Still here.",
                walk="teach",
            ),
        ], desk, fast_lane=False)
        b._walkthrough_idle_timeout_s = 0.04

        await b.hear("walk me through dark mode")
        assert b._walkthrough is not None
        cid = b._walkthrough.checklist_id
        hl_id = b._walkthrough.highlight_id
        assert cid and hl_id

        # Wait past idle timeout WITHOUT reading b.walkthrough_active first!
        await asyncio.sleep(0.09)
        assert b._walkthrough is None
        assert not {k for k in b.overlays if k.startswith("popoff-") or k == "checklist"}
        assert b.checklist is None
        cleared = {ev.data.get("id") for ev in bus.history if ev.kind == "overlay_clear"}
        assert cid in cleared and hl_id in cleared
        assert b._walkthrough_timer is None

        # Activity resets the timer so walkthrough survives past the original deadline, and shutdown cancels timer cleanly
        b._walkthrough_idle_timeout_s = 0.08
        await b.hear("walk me through again")
        assert b._walkthrough is not None and b._walkthrough_timer is not None
        await asyncio.sleep(0.05)
        await b.hear("still on step one")  # resets timer for another 0.08s
        await asyncio.sleep(0.05)
        assert b._walkthrough is not None  # survived 0.10s total because timer reset at 0.05s!

        eng = _FakeEngine(desk)
        eng.bus = bus
        d = Daemon(eng, _FakeVoice(), b, SpendMeter(5.0), tmp_path)  # type: ignore[arg-type]
        await d.shutdown()
        assert b._walkthrough_timer is None

    asyncio.run(go())


def test_review_fix4_teach_step_preserves_quote_and_nth() -> None:
    """Bug #4: _teach_step must preserve quote and nth when converting pointer ops to annotate."""
    async def go() -> None:
        desk = _FakeDesk(rects={"the paragraph": GRect(100, 200, 300, 80)}, monitor_for="DP-2")
        b, desk, _tr, _bus = _mk_brain([
            _plan_body(
                {"op": "click", "target": "the paragraph", "args": json.dumps({"quote": "hello", "nth": 2})},
                say="Click the second hello right here.",
                walk="teach",
            ),
        ], desk, fast_lane=False)

        # Direct unit check across pointer ops converted by _teach_step
        for op in ("click", "hover", "drag"):
            converted = b._teach_step(Step(op, target="the paragraph", quote="hello", nth=2))
            assert converted is not None
            assert converted.op == "annotate"
            assert converted.quote == "hello"
            assert converted.nth == 2

        # End-to-end teaching turn forwards quote + nth into desk.click(..., announce=False)
        await b.hear("where do I click the second hello?")
        assert len(desk.click_kwargs) == 1
        assert desk.click_kwargs[0]["quote"] == "hello"
        assert desk.click_kwargs[0]["nth"] == 2
        assert desk.click_kwargs[0]["announce"] is False

    asyncio.run(go())
