"""VoiceBrain: multi-step plans, steering, the destructive confirmation gate, escalation and the spend cap.

The desktop (``Desk``) and the Anthropic HTTP transport are the faked boundaries; the brain itself runs for real.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from popoff.brain.brain import DeskContext, Outcome, VoiceBrain, Win
from popoff.brain.llm import BrainLLM
from popoff.brain.spend import SpendMeter
from popoff.core.bus import EventBus
from popoff.core.epoch import EpochClock
from popoff.core.types import GRect, StepResult
from popoff.models.creds import Secret

DISCORD = DeskContext(Win("discord", "Discord | #general", "2", "0x1"), "DP-3",
                      [Win("discord", "Discord | #general", "2", "0x1"), Win("google-chrome", "GitHub", "1", "0x2")])


def step(op: str, **kw: Any) -> dict[str, Any]:
    s = {"op": op, "label": "", "target": "", "text": "", "keys": [], "fast": "", "args": "", "amount": 0,
         "destructive": False}
    s.update(kw)
    return s


def plan(*steps: dict[str, Any], say: str = "", done: bool = True) -> dict[str, Any]:
    return {"say": say, "steps": list(steps), "done": done}


class Keys:
    def get(self, provider: str) -> Secret | None:
        if provider in ("anthropic", "google"):
            return Secret("sk-ant-test-0000000000000000", "test")
        return None


class FakeTransport:
    """The Anthropic Messages endpoint: returns queued plans, records each request payload."""

    def __init__(self, plans: list[dict[str, Any]], delay: float = 0.0) -> None:
        self.plans = list(plans)
        self.payloads: list[dict[str, Any]] = []
        self.delay = delay

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]):  # noqa: ANN201
        self.payloads.append(payload)
        if self.delay:
            time.sleep(self.delay)
        p = self.plans.pop(0) if self.plans else plan()
        data = {"content": [{"type": "text", "text": json.dumps(p)}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 300, "cache_read_input_tokens": 1500, "cache_creation_input_tokens": 0,
                          "output_tokens": 80}}
        return data, 5.0, 6.0

    def warm(self, url: str, headers: dict[str, str]) -> float:
        return 0.0

    def prompts(self) -> list[str]:
        return [p["messages"][0]["content"] for p in self.payloads]


class FakeDesk:
    """The desktop boundary: records what would have been emitted."""

    dry = False

    def __init__(self, ctx: DeskContext = DISCORD, labels: dict[str, str] | None = None, fail: set[str] | None = None,
                 delay: float = 0.0) -> None:
        self.epoch = EpochClock()
        self.ctx = ctx
        self.labels = labels or {}
        self.fail = fail or set()
        self.delay = delay
        self.calls: list[tuple[str, Any]] = []
        self.cancels: list[str] = []
        self.type_modes: list[str] = []
        self.rects: dict[str, GRect] = {}

    def context(self) -> DeskContext:
        return self.ctx

    def cancel(self, reason: str) -> int:
        self.cancels.append(reason)
        return self.epoch.bump(reason)

    async def _emit(self, epoch: int, what: tuple[str, Any]) -> Outcome:
        if self.delay:
            await asyncio.sleep(self.delay)
        self.epoch.check(epoch)
        if what[1] in self.fail:
            return Outcome(False, "target not found")
        self.calls.append(what)
        return Outcome(True, what[0], acted=True, settle="changed")

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None) -> Outcome:
        self.epoch.check(epoch)
        if target in self.fail:
            return Outcome(False, "target not found")
        res = StepResult(epoch, True, "tier1", target=self.rects.get(target, GRect(100, 200, 80, 30)),
                         target_label=self.labels.get(target, f"push button '{target}'"))
        if gate is not None and not highlight_only and not await gate(res):
            return Outcome(False, "declined", declined=True)
        out = await self._emit(epoch, ("click", target))
        out.rect, out.label = res.target, res.target_label
        return out

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
        return await self._emit(epoch, ("fast", f"{name} {json.dumps(args, sort_keys=True)}"))

    async def type_text(self, text: str, epoch: int, mode: str = "insert") -> Outcome:
        self.type_modes.append(mode)
        return await self._emit(epoch, ("type", text))

    async def key(self, keys: list[str], epoch: int) -> Outcome:
        return await self._emit(epoch, ("key", "+".join(keys)))

    async def scroll(self, amount: int, epoch: int) -> Outcome:
        return await self._emit(epoch, ("scroll", amount))


def make(plans: list[dict[str, Any]], desk: FakeDesk | None = None, cap: float = 1.0,
         llm_delay: float = 0.0) -> tuple[VoiceBrain, FakeDesk, FakeTransport, EventBus]:
    desk = desk or FakeDesk()
    t = FakeTransport(plans, llm_delay)
    bus = EventBus()
    b = VoiceBrain(desk, BrainLLM(Keys(), t), bus, SpendMeter(cap), confirm_timeout_s=3)  # type: ignore[arg-type]
    return b, desk, t, bus


def kinds(bus: EventBus, kind: str) -> list[dict[str, Any]]:
    return [e.data for e in bus.history if e.kind == kind]


async def until(pred, timeout: float = 2.0) -> None:  # noqa: ANN001
    end = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.005)


REPLY = plan(step("click", target="the message from Sam"), step("click", target="the Reply button"),
             step("type", text="sounds good"), step("key", keys=["enter"], label="Send reply", destructive=True))


def test_multi_step_plan_pauses_for_confirm_then_sends_on_yes() -> None:
    async def go() -> None:
        b, desk, t, bus = make([REPLY])
        task = b.hear("reply sounds good to Sam")
        await until(lambda: b.confirming)
        assert desk.calls == [("click", "the message from Sam"), ("click", "the Reply button"),
                              ("type", "sounds good")]
        assert b.phase == "confirm" and kinds(bus, "confirm")[0]["action"] == "Send reply"
        b.hear("yes")
        await task
        assert desk.calls[-1] == ("key", "enter")
        assert kinds(bus, "confirm_done")[0]["ok"] is True
        assert [a["phrase"] for a in kinds(bus, "action")][:2] == ["Clicking Message from Sam", "Clicking Reply"]
        p = t.payloads[0]  # the fast model, its wire settings, and the cached system prompt
        assert p["model"] == "claude-haiku-5-5" and p["thinking"] == {"type": "disabled"}
        assert p["output_config"]["effort"] == "low" and p["output_config"]["format"]["type"] == "json_schema"
        assert p["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        m = kinds(bus, "metrics")[-1]
        assert m["outcome"] == "done" and m["steps"] == 4 and m["first_action_ms"] is not None
    asyncio.run(go())


def test_no_declines_the_destructive_step() -> None:
    async def go() -> None:
        b, desk, _, bus = make([REPLY])
        task = b.hear("reply sounds good to Sam")
        await until(lambda: b.confirming)
        b.hear("no")
        await task
        assert ("key", "enter") not in desk.calls
        assert kinds(bus, "metrics")[-1]["outcome"] == "declined"
    asyncio.run(go())


def test_local_backstop_gates_enter_in_chat_even_if_model_forgot() -> None:
    async def go() -> None:
        b, desk, _, bus = make([plan(step("type", text="hi"), step("key", keys=["enter"]))])
        task = b.hear("say hi")
        await until(lambda: b.confirming)
        assert kinds(bus, "confirm")[0]["action"] == "Send message in Discord"
        assert desk.calls == [("type", "hi")]
        b.answer(False)  # Super+KP_Enter / ctl toggle path
        await task
        assert ("key", "enter") not in desk.calls
    asyncio.run(go())


def test_click_gate_checks_the_resolved_element() -> None:
    async def go() -> None:
        desk = FakeDesk(labels={"the blue arrow": "push button 'Send'"})
        b, desk, _, bus = make([plan(step("click", target="the blue arrow"))], desk)
        task = b.hear("click the blue arrow")
        await until(lambda: b.confirming)
        c = kinds(bus, "confirm")[0]
        assert c["rect"] == [100, 200, 80, 30] and desk.calls == []  # ring on the exact target, nothing clicked
        b.hear("confirm")
        await task
        assert desk.calls == [("click", "the blue arrow")]
    asyncio.run(go())


def test_new_command_during_confirm_declines_and_runs() -> None:
    async def go() -> None:
        b, desk, t, _ = make([REPLY, plan(step("fast", fast="focus_window", args='{"app": "google-chrome"}'))])
        b.hear("reply sounds good to Sam")
        await until(lambda: b.confirming)
        task2 = b.hear("actually switch to chrome")
        assert task2 is not None
        await task2
        assert ("key", "enter") not in desk.calls
        assert desk.calls[-1] == ("fast", 'focus_window {"app": "google-chrome"}')
    asyncio.run(go())


def test_follow_up_mid_turn_queues_behind_running_turn_and_carries_history() -> None:
    """A-then-B: a new command heard while a turn is still running never cancels it or runs on top of it; it waits,
    then runs right after it with that turn in its history."""
    async def go() -> None:
        desk = FakeDesk(delay=0.3)
        b, desk, t, bus = make([plan(step("scroll", amount=5), step("scroll", amount=5)),
                                plan(step("fast", fast="focus_window", args='{"app": "discord"}'))], desk)
        first = b.hear("scroll down a lot")
        await asyncio.sleep(0.1)  # mid-step
        second = b.hear("then switch to Discord")
        assert second is not None and first is not None and second is not first
        assert len(t.payloads) == 1  # B is not planned on top of A's half-finished screen
        assert kinds(bus, "queued")[0]["text"] == "then switch to Discord"
        await second
        assert first.done() and not first.cancelled()
        assert desk.cancels == []
        assert desk.calls == [("scroll", 5), ("scroll", 5), ("fast", 'focus_window {"app": "discord"}')]
        assert '"scroll down a lot"' in t.prompts()[1]  # B sees what A did
        assert [m.outcome for m in b.metrics] == ["done", "done"]
    asyncio.run(go())


def test_iterative_rounds_replan_with_results() -> None:
    async def go() -> None:
        b, desk, t, _ = make([plan(step("fast", fast="open_url", args='{"url": "https://github.com"}'), done=False),
                              plan(step("click", target="the Sign in button"))])
        await b.hear("open github and sign in")  # type: ignore[misc]
        assert len(t.payloads) == 2
        assert "round 2" in t.prompts()[1] and "open_url" in t.prompts()[1]
        assert desk.calls[-1] == ("click", "the Sign in button")
    asyncio.run(go())


def test_two_failures_escalate_one_round_to_sonnet() -> None:
    async def go() -> None:
        desk = FakeDesk(fail={"the Settings gear"})
        b, desk, t, _ = make([plan(step("click", target="the Settings gear")),
                              plan(step("click", target="the Settings gear")),
                              plan(step("key", keys=["ctrl", "comma"]))], desk)
        await b.hear("open settings")  # type: ignore[misc]
        models = [p["model"] for p in t.payloads]
        assert models == ["claude-haiku-5-5", "claude-haiku-5-5", "claude-sonnet-5-5"]
        assert t.payloads[2]["thinking"] == {"type": "between_tools"}
        assert desk.calls == [("key", "ctrl+comma")]
    asyncio.run(go())


def test_spend_cap_blocks_the_model_call() -> None:
    async def go() -> None:
        b, desk, t, bus = make([plan(step("scroll", amount=3))], cap=0.00001)
        hit: list[bool] = []
        b.on_budget = lambda: hit.append(True)
        await b.hear("scroll down")  # type: ignore[misc]
        assert t.payloads == [] and desk.calls == [] and hit == [True]
        assert any("Spend cap" in s["text"] for s in kinds(bus, "say"))
    asyncio.run(go())


def test_spend_is_metered_per_call() -> None:
    async def go() -> None:
        b, _, _, bus = make([plan(step("scroll", amount=3))])
        await b.hear("scroll down")  # type: ignore[misc]
        expect = (300 * 0.10 + 1500 * 0.01 + 80 * 0.50) / 1e6
        assert abs(b.spend.spent - expect) < 1e-12
        assert abs(kinds(bus, "metrics")[-1]["usd"] - expect) < 1e-12
    asyncio.run(go())


def test_cancel_mid_turn_bumps_epoch_and_stops() -> None:
    async def go() -> None:
        desk = FakeDesk(delay=0.3)
        b, desk, _, _ = make([plan(step("scroll", amount=5), step("scroll", amount=5))], desk)
        task = b.hear("scroll down")
        await asyncio.sleep(0.1)
        e0 = desk.epoch.current
        b.cancel("voice: stop")
        await asyncio.sleep(0.4)
        assert task is not None and task.done()
        assert desk.epoch.current == e0 + 1 and desk.calls == [] and b.phase == "idle"
    asyncio.run(go())


def test_repeatable_steps_run_across_rounds_while_no_change_repeats_stop() -> None:
    async def go() -> None:
        # Legitimate repeated step across rounds (e.g., clicking "Next" across pages) executes each round.
        nxt = plan(step("click", target="Next"), done=False)
        done = plan(done=True)
        b, desk, t, bus = make([nxt, nxt, done])
        await b.hear("go two pages forward")  # type: ignore[misc]
        assert desk.calls == [("click", "Next"), ("click", "Next")] and len(t.payloads) == 3
        assert kinds(bus, "metrics")[-1]["outcome"] == "done"
    asyncio.run(go())


def test_confirm_phrase_for_unlabeled_destructive_key() -> None:
    from popoff.brain.plan import Step, needs_confirm
    assert needs_confirm(Step("key", keys=["enter"], destructive=True), "discord", "") == "Send message in Discord"
    assert needs_confirm(Step("key", keys=["delete"], destructive=True), "org.gnome.Nautilus", "") == "Delete file"
    assert needs_confirm(Step("key", keys=["delete"], destructive=True), "libreoffice", "") == "Press Delete"
    assert needs_confirm(Step("key", keys=["enter"]), "com.mitchellh.ghostty", "", "rm -rf build") == "Run command"
    assert needs_confirm(Step("key", keys=["enter"]), "com.mitchellh.ghostty", "", "ls -la") is None


def test_confirm_phrase_reads_as_the_action() -> None:
    from popoff.brain.plan import Step, needs_confirm
    assert needs_confirm(Step("click", target="the Delete account button"), "google-chrome", "") == "Delete account"
    assert needs_confirm(Step("click", target="the Send button"), "google-chrome", "") == "Send"
    assert needs_confirm(Step("click", target="Move to trash"), "google-chrome", "") == "Move to trash"


CHROME = DeskContext(Win("google-chrome", "GitHub", "1", "0x2"), "DP-3",
                     [Win("google-chrome", "GitHub", "1", "0x2"), Win("discord", "Discord | #general", "2", "0x1")])


class FocusingDesk(FakeDesk):
    """focus_window really moves focus (what the compositor reports afterwards), unless ``lag`` keeps it stale."""

    def __init__(self, lag: bool = False) -> None:
        super().__init__(ctx=CHROME)
        self.lag = lag

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
        out = await super().fast(name, args, epoch)
        if name == "focus_window" and not self.lag:
            self.ctx = DISCORD
        return out


import pytest  # noqa: E402


@pytest.mark.parametrize("lag", [False, True])
def test_plan_that_switches_to_a_chat_then_presses_enter_still_confirms(lag: bool) -> None:
    async def go() -> None:
        b, desk, _, bus = make([plan(step("fast", fast="focus_window", args='{"app": "discord"}'),
                                     step("type", text="on my way"), step("key", keys=["enter"]))],
                               desk=FocusingDesk(lag))
        task = b.hear("tell discord on my way")
        assert task is not None
        await until(lambda: b.confirming)
        assert kinds(bus, "confirm")[-1]["action"] == "Send message in Discord"
        assert ("key", "enter") not in desk.calls
        b.answer(False)
        await task
    asyncio.run(go())


@pytest.mark.parametrize("text,want", [
    ("yes", True), ("yeah do it", True), ("ok go ahead", True), ("Sure.", None),
    ("yeah, do not do that", False), ("yes actually cancel", False), ("correct, don't send it", False),
    ("no", False), ("sure, switch to Chrome instead", None), ("switch to chrome", None), ("I said yes to that", None)])
def test_confirm_reply_needs_a_standalone_affirmation(text: str, want: bool | None) -> None:
    from popoff.brain.plan import confirm_reply
    assert confirm_reply(text) is want


def test_yes_spoken_before_the_prompt_appeared_cannot_approve() -> None:
    async def go() -> None:
        b, desk, _, _ = make([plan(step("click", target="the Delete account button"))])
        early = time.monotonic()
        task = b.hear("delete my account")
        assert task is not None
        await until(lambda: b.confirming)
        assert b.hear("yes", began=early) is None and b.confirming  # started before the prompt: ignored
        assert ("click", "the Delete account button") not in desk.calls
        b.hear("yes", began=time.monotonic())
        await task
        assert ("click", "the Delete account button") in desk.calls
    asyncio.run(go())


def test_spend_cap_hit_by_an_engine_step_stops_the_turn_and_mutes() -> None:
    async def go() -> None:
        b, desk, t, bus = make([plan(step("click", target="the Save button"), done=False)] * 4, cap=0.005)
        muted: list[bool] = []
        b.on_budget = lambda: muted.append(True)
        task = b.hear("save the form")
        assert task is not None
        await task
        assert muted == [True] and len(t.payloads) == 1 and desk.calls == []
        assert kinds(bus, "metrics")[-1]["outcome"] == "budget"
    asyncio.run(go())


def test_side_conversation_is_ignored_silently() -> None:
    async def go() -> None:
        b, desk, _, bus = make([{"steps": [], "done": True, "ignore": True, "say": "ok"}])
        task = b.hear("yeah I'll be down in five minutes")
        assert task is not None
        await task
        assert kinds(bus, "metrics")[-1]["outcome"] == "ignored"
        assert kinds(bus, "say") == [] and desk.calls == [] and list(b.history) == []
    asyncio.run(go())
