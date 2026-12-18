"""Pre-focus target-window routing (``gemini-decision-2``) before the Round-1 planner call.

Replays multi-window routing scenarios: "On Chrome, go to espn.com in a new tab" while
Wireshark was focused, and "Stop the Wireshark capture" while Chrome was focused, each cost two planner rounds (Round 1
only emitted ``focus_window``). The faked boundaries are the desktop (Hyprland / AT-SPI), the planner model and the
Decisions API model call; the brain and the router logic run for real. The fake planner behaves like the real one: on
the wrong window it spends a round emitting ``focus_window``; on the right window it plans the actual steps.
"""
from __future__ import annotations

import asyncio
import re
import time
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.brain.brain import DeskContext, Outcome, VoiceBrain, Win
from popoff.brain.perceive import Perception
from popoff.brain.plan import Plan, Step
from popoff.brain.spend import SpendMeter
from popoff.brain.target_window import (CURRENT, DESKTOP, NOT_OPEN, UNCLEAR, TargetWindowRouter, app_groups,
                                        build_question, prefocus_enabled)
from popoff.core.bus import EventBus
from popoff.core.epoch import EpochClock
from popoff.core.types import GRect, Usage

WIRESHARK = Win("org.wireshark.Wireshark", "Capturing from eth0", "21", "0xa", [2560, 600, 2560, 1440])
CHROME = Win("google-chrome", "3 Minutes of Aviation - YouTube - Google Chrome", "21", "0xb", [0, 600, 2560, 1440])
DISCORD = Win("discord", "@alex - Discord", "11", "0xc", [5120, 0, 1440, 2560])
DBG_CHROME_1 = Win("chromium-debug", "Project Board - Google Chrome", "1", "0xd", [6560, 0, 1440, 2560])
DBG_CHROME_2 = Win("chromium-debug", "Docs Preview - Google Chrome", "1", "0xe", [6560, 0, 1440, 2560])
LIVE_WINDOWS = [WIRESHARK, CHROME, DISCORD, DBG_CHROME_1, DBG_CHROME_2]

UI = {
    "0xa": ["#9 menu item 'Capture'", "#17 push button 'Stop'", "#18 push button 'Restart'"],
    "0xb": ["#3 page tab '3 Minutes of Aviation - YouTube'", "#7 entry 'Address and search bar'"],
    "0xc": ["#2 entry 'Message @alex'"],
}


class Desk:
    """Hyprland + AT-SPI boundary: focus_window really changes the active window; perceive reads the active one."""

    dry = False

    def __init__(self, active: str, windows: list[Win] | None = None) -> None:
        self.epoch = EpochClock()
        self.paused = False
        self.windows = list(windows or LIVE_WINDOWS)
        self.active = active
        self.calls: list[tuple[str, str]] = []
        self.perceived: list[tuple[str, bool]] = []  # (active window address, read_only)
        self.perceive_delay: dict[str, float] = {}  # per window address: a slow AT-SPI read / capture
        self.perceive_done: list[str] = []  # reads that ran to completion
        self.captures: list[str] = []  # screenshot / screen-text reads (they blink the HUD), by window address
        self.focus_settle = "verified"

    def _win(self, addr: str) -> Win | None:
        return next((w for w in self.windows if w.address == addr), None)

    def context(self) -> DeskContext:
        return DeskContext(self._win(self.active), "DP-3", list(self.windows))

    def cancel(self, reason: str) -> int:
        return self.epoch.bump(reason)

    async def perceive(self, need: Any, *, read_only: bool = False) -> Perception:
        addr = self.active
        self.perceived.append((addr, read_only))
        if need.image or need.text:
            self.captures.append(addr)
        if self.perceive_delay.get(addr):
            await asyncio.sleep(self.perceive_delay[addr])
        self.perceive_done.append(addr)
        ui = UI.get(addr, ["#1 push button 'OK'"])
        return Perception(ui=list(ui), ui_count=len(ui), ui_source="warm", ui_window=addr)

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
        self.epoch.check(epoch)
        if name == "focus_window":
            addr = str(args.get("address") or "")
            if not addr:
                who = str(args.get("app") or args.get("label") or "").lower()
                addr = next((w.address for w in self.windows if who and who in w.cls.lower()), "")
            w = self._win(addr)
            if w is None:
                return Outcome(False, "Couldn't find that window")
            if self.focus_settle == "no_change":  # Hyprland refused / verification saw nothing change
                return Outcome(True, f"focused {w.cls}", acted=True, settle="no_change")
            self.active = addr
            self.calls.append(("focus", w.cls))
            return Outcome(True, f"focused {w.cls}", acted=True, settle="verified")
        if name == "window_action":
            self.calls.append(("window_action", f"{args.get('action')} {args.get('address') or args.get('app')}"))
            return Outcome(True, "ok", acted=True, settle="changed")
        self.calls.append(("fast", name))
        return Outcome(True, name, acted=True, settle="changed")

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None,
                    **_kw: Any) -> Outcome:
        self.epoch.check(epoch)
        label = target.split(" ", 1)[1] if target.startswith("#") else target
        res = SimpleNamespace(target=GRect(2597, 623, 32, 31), target_label=label, tier="tier1")
        if gate is not None and not await gate(res):
            return Outcome(False, "declined", declined=True)
        self.calls.append(("click", target))
        return Outcome(True, "click", GRect(2597, 623, 32, 31), label, "changed", acted=True)

    async def key(self, keys: list[str], epoch: int, **_kw: Any) -> Outcome:
        self.epoch.check(epoch)
        self.calls.append(("key", "+".join(keys)))
        return Outcome(True, "key", acted=True, settle="changed")

    async def type_text(self, text: str, epoch: int, mode: str = "insert") -> Outcome:
        self.epoch.check(epoch)
        self.calls.append(("type", text))
        return Outcome(True, "keys", acted=True, settle="changed")

    async def scroll(self, amount: int, epoch: int, **_kw: Any) -> Outcome:
        self.calls.append(("scroll", str(amount)))
        return Outcome(True, "scroll", acted=True, settle="changed")

    # close-confirmation helpers (EngineDesk's real API surface)
    def resolve_window(self, app: str = "", *, address: str = "", strict: bool = False) -> Win | None:
        if address:
            return self._win(address)
        hits = self.window_matches(app)
        return hits[0] if hits else None

    def window_matches(self, app: str, *, strict: bool = False) -> list[Win]:
        a = app.lower().strip()
        return [w for w in self.windows if a and (w.cls.lower() == a or w.cls.lower().endswith(a))]


def _active_cls(prompt: str) -> str:
    m = re.search(r"^Active window: (\S+)", prompt, re.M)
    return m.group(1) if m else ""


class Planner:
    """The planner model boundary. ``plans`` maps the active window class to its plan; on any other window it does
    what gpt-6.1-terra did live: one round that only focuses the window the request starts in."""

    def __init__(self, plans: dict[str, Plan], focus_first: Win | None = None, delay: float = 0.0) -> None:
        self.plans = plans
        self.focus_first = focus_first
        self.delay = delay
        self.prompts: list[str] = []

    def plan(self, model: Any, prompt: str, images: Any = None, cached_prefix: Any = None) -> tuple[Plan, Usage]:
        self.prompts.append(prompt)
        if self.delay:
            time.sleep(self.delay)
        cls = _active_cls(prompt)
        if cls in self.plans:
            p = self.plans[cls]
        elif self.focus_first is not None:
            w = self.focus_first
            p = Plan("", [Step("fast", fast="focus_window", args={"address": w.address, "label": w.cls})], False)
        else:
            p = Plan("", [], True)
        return p, Usage(model=model.id, in_tok=900, out_tok=60, cached_tok=600, usd=0.0015)


class Decisions:
    """The Decisions API boundary: picks the option whose description names ``cls`` (or a fixed key)."""

    def __init__(self, pick: str, conf: float = 0.95, delay: float = 0.0, error: bool = False) -> None:
        self.pick = pick
        self.conf = conf
        self.delay = delay
        self.error = error
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, instr: str, criteria: dict[str, str]) -> tuple[list[tuple[str, float]], Usage]:
        self.calls.append((instr, criteria))
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise ConnectionError("decisions endpoint unreachable")
        if self.pick in criteria:
            key = self.pick
        else:
            key = next(k for k, v in criteria.items() if k.startswith("W") and v.startswith(self.pick + " "))
        rest = next(k for k in criteria if k != key)
        return [(key, self.conf), (rest, 1.0 - self.conf)], Usage("gemini-decision-2", 320, 0, 0, 0.000032, 120, 140)


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._tid = 0

    def record(self, kind: str, **data: Any) -> bool:
        self.events.append((kind, data))
        return True

    def next_turn(self) -> int:
        self._tid += 1
        return self._tid

    def capture_async(self, *_a: Any, **_k: Any) -> None:
        return None

    def clear_turn(self, *_a: Any) -> None:
        return None

    def record_exception(self, *_a: Any, **_k: Any) -> None:
        return None

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [d for k, d in self.events if k == kind]


def make(desk: Desk, planner: Planner, decisions: Decisions | None, *, timeout_s: float = 0.8,
         speculative: bool = False, spend: SpendMeter | None = None) -> tuple[VoiceBrain, Recorder, SpendMeter]:
    spend = spend or SpendMeter(5.0)
    router = (TargetWindowRouter(decide_fn=decisions, spend=spend, timeout_s=timeout_s)
              if decisions is not None else None)
    rec = Recorder()
    b = VoiceBrain(desk, planner, EventBus(), spend, recorder=rec, fast_lane=False,  # type: ignore[arg-type]
                   speculative_planning=speculative, target_router=router, confirm_timeout_s=2)
    return b, rec, spend


ESPN_PLAN = Plan("", [Step("key", keys=["ctrl", "t"]), Step("type", text="https://espn.com")], True)
STOP_PLAN = Plan("", [Step("click", target="#17 push button 'Stop'")], True)


# ── the two live-trace turns: one planner round each ──


def test_on_chrome_from_wireshark_prefocuses_chrome_and_plans_once() -> None:
    async def go() -> None:
        desk = Desk(active="0xa")
        planner = Planner({"google-chrome": ESPN_PLAN}, focus_first=CHROME)
        decisions = Decisions("google-chrome", 0.93)
        brain, rec, spend = make(desk, planner, decisions)
        t = brain.hear("On Chrome, go to espn.com in a new tab.")
        assert t is not None
        await t
        assert len(planner.prompts) == 1  # the focus-only Round 1 (~1.9 s live) is gone
        assert _active_cls(planner.prompts[0]) == "google-chrome"
        assert "focused before planning" in planner.prompts[0]
        assert desk.calls == [("focus", "google-chrome"), ("key", "ctrl+t"), ("type", "https://espn.com")]
        assert desk.perceived[-1] == ("0xb", False)  # Round 1 read Chrome's fresh UI, not Wireshark's
        m = brain.metrics[-1]
        assert (m.rounds, m.prefocus, m.outcome) == (1, "google-chrome", "done")
        pf = rec.of("brain.prefocus")
        assert len(pf) == 1 and pf[0]["outcome"] == "focused" and pf[0]["window"]["cls"] == "google-chrome"
        tw = rec.of("brain.target_window")
        assert len(tw) == 1 and tw[0]["prefocus"] is True and tw[0]["confidence"] == 0.93
        assert tw[0]["latency_ms"] >= 0 and tw[0]["usd"] == pytest.approx(0.000032)
        assert rec.of("turn.end")[-1]["prefocus"] == "google-chrome"
        assert spend.by_source.get("prefocus-gemini-decision-2") == pytest.approx(0.000032)

    asyncio.run(go())


def test_stop_the_wireshark_capture_from_chrome_with_speculation_plans_once_on_wireshark() -> None:
    """Live turn 4: speculation fired on Chrome while the user was speaking and committed a focus-only plan. Now the
    speculative call is skipped (same verdict, one decision call) and Round 1 plans on Wireshark's own UI."""
    async def go() -> None:
        desk = Desk(active="0xb")
        planner = Planner({"org.wireshark.Wireshark": STOP_PLAN}, focus_first=WIRESHARK)
        decisions = Decisions("org.wireshark.Wireshark", 0.96)
        brain, rec, spend = make(desk, planner, decisions, speculative=True)
        spec = await brain.speculate("Stop the Wireshark capture.", utt_id=4)
        assert spec is None  # never plan the Wireshark command on Chrome's UI
        assert planner.prompts == [] and desk.calls == []  # strictly read-only, no wasted planner spend
        assert rec.of("brain.speculate_skip")[0]["reason"] == "prefocus_target"
        t = brain.hear("Stop the Wireshark capture.")
        assert t is not None
        await t
        assert len(decisions.calls) == 1  # the speculation's verdict is reused by the turn
        assert len(planner.prompts) == 1 and _active_cls(planner.prompts[0]) == "org.wireshark.Wireshark"
        assert desk.calls == [("focus", "org.wireshark.Wireshark"), ("click", "#17 push button 'Stop'")]
        assert brain.metrics[-1].rounds == 1
        assert not rec.of("brain.speculate_commit")
        assert rec.of("brain.prefocus")[0]["waited_ms"] < 50  # verdict already in hand at turn start

    asyncio.run(go())


def test_planner_repeating_the_focus_step_is_deduped() -> None:
    async def go() -> None:
        desk = Desk(active="0xa")
        refocus = Plan("", [Step("fast", fast="focus_window", args={"address": "0xb", "label": "google-chrome"}),
                            Step("key", keys=["ctrl", "t"])], True)
        planner = Planner({"google-chrome": refocus})
        brain, rec, _ = make(desk, planner, Decisions("google-chrome"))
        t = brain.hear("open a new tab in chrome")
        assert t is not None
        await t
        assert desk.calls == [("focus", "google-chrome"), ("key", "ctrl+t")]  # focused once, not twice

    asyncio.run(go())


def test_focus_alone_satisfying_the_request_is_done_not_a_failure() -> None:
    async def go() -> None:
        desk = Desk(active="0xa")
        planner = Planner({"google-chrome": Plan("", [], True)})
        brain, _rec, _ = make(desk, planner, Decisions("google-chrome"))
        t = brain.hear("let me see my YouTube video in Chrome")
        assert t is not None
        await t
        assert brain.metrics[-1].outcome == "done"
        assert brain.history[-1].note == ""  # no "Couldn't do that" card

    asyncio.run(go())


# ── staying put / abstaining ──


def test_command_for_the_focused_window_stays_and_overlaps_the_round1_read() -> None:
    async def go() -> None:
        desk = Desk(active="0xa")
        planner = Planner({"org.wireshark.Wireshark": STOP_PLAN})
        brain, rec, _ = make(desk, planner, Decisions(CURRENT, 0.97, delay=0.05))
        t = brain.hear("stop the capture")
        assert t is not None
        await t
        assert desk.calls == [("click", "#17 push button 'Stop'")]
        assert desk.perceived == [("0xa", False)]  # one read, run alongside the routing call
        assert "focused before planning" not in planner.prompts[0]
        pf = rec.of("brain.prefocus")[0]
        assert pf["outcome"] == "stay" and pf["reason"] == "current" and pf["overlapped_perceive"] is True

    asyncio.run(go())


@pytest.mark.parametrize(("decisions", "reason"), [
    (Decisions("chromium-debug", 0.97), "ambiguous_multi_window"),  # 2 windows of that app
    (Decisions("google-chrome", 0.62), "low_confidence"),
    (Decisions(NOT_OPEN, 0.95), "not_open"),  # needs launching: the planner does that
    (Decisions(DESKTOP, 0.95), "desktop"),  # "move Chrome to the left monitor", "what's on my screens?"
    (Decisions(UNCLEAR, 0.9), "unclear"),
])
def test_abstains_and_the_planner_decides_on_the_focused_window(decisions: Decisions, reason: str) -> None:
    async def go() -> None:
        desk = Desk(active="0xa")
        planner = Planner({"org.wireshark.Wireshark": Plan("", [Step("key", keys=["ctrl", "e"])], True)})
        brain, rec, _ = make(desk, planner, decisions)
        t = brain.hear("do the thing in chrome")
        assert t is not None
        await t
        assert ("focus", "google-chrome") not in desk.calls and desk.active == "0xa"
        assert _active_cls(planner.prompts[0]) == "org.wireshark.Wireshark"
        pf = rec.of("brain.prefocus")[0]
        assert pf["outcome"] == "stay" and pf["reason"] == reason

    asyncio.run(go())


def test_router_error_or_timeout_never_stalls_or_redirects_the_turn() -> None:
    async def go() -> None:
        for decisions, outcome in ((Decisions("google-chrome", error=True), "stay"),
                                   (Decisions("google-chrome", 0.99, delay=0.6), "timeout")):
            desk = Desk(active="0xa")
            planner = Planner({"org.wireshark.Wireshark": STOP_PLAN})
            brain, rec, _ = make(desk, planner, decisions, timeout_s=0.1)
            t0 = time.monotonic()
            t = brain.hear("On Chrome, go to espn.com")
            assert t is not None
            await t
            assert time.monotonic() - t0 < 0.45  # bounded by the router timeout, not the slow call
            assert desk.active == "0xa" and ("focus", "google-chrome") not in desk.calls
            pf = rec.of("brain.prefocus")[0]
            assert pf["outcome"] == outcome
            if outcome == "stay":
                assert pf["reason"] == "error"

    asyncio.run(go())


def test_router_logic_picks_only_one_unambiguous_other_window() -> None:
    ctx = DeskContext(WIRESHARK, "DP-3", LIVE_WINDOWS + [Win("org.wireshark.Wireshark", "second", "3", "0xf")])
    groups = app_groups(ctx)
    assert [g.cls for g in groups] == ["google-chrome", "discord", "chromium-debug", "org.wireshark.Wireshark"]
    same = groups[-1]
    assert same.same_as_active  # another Wireshark window: "the capture" is ambiguous with the focused one
    r = TargetWindowRouter(decide_fn=Decisions("org.wireshark.Wireshark", 0.99))
    assert r.decide("stop the capture in the other wireshark", ctx).reason == "same_app_as_active"
    d = TargetWindowRouter(decide_fn=Decisions("discord", 0.9)).decide("reply hi on discord", ctx)
    assert d.prefocus and d.window is not None and d.window.address == "0xc"
    # nothing to route when the focused window is the only one (no model call at all)
    calls = Decisions("discord")
    lonely = TargetWindowRouter(decide_fn=calls).decide("hi", DeskContext(WIRESHARK, "DP-3", [WIRESHARK]))
    assert lonely.reason == "no_other_windows" and not calls.calls
    assert prefocus_enabled({}) and not prefocus_enabled({"POPOFF_PREFOCUS": "0"})


def test_multi_app_chain_asks_for_the_first_window_and_focuses_it() -> None:
    """"Copy the URL from Chrome and paste it in Discord": the question is about the window the command STARTS in,
    and the brain focuses that one (Chrome), never the later one (Discord)."""
    instr, criteria = build_question("Copy the URL from Chrome and paste it in Discord",
                                     DeskContext(WIRESHARK, "DP-3", LIVE_WINDOWS), app_groups(
                                         DeskContext(WIRESHARK, "DP-3", LIVE_WINDOWS)))
    assert "FIRST action" in instr and "STARTS" in instr and "never a later one" in instr
    assert any(v.startswith("google-chrome window") for v in criteria.values())
    assert any(v.startswith("discord window") for v in criteria.values())

    async def go() -> None:
        desk = Desk(active="0xa")
        chain = Plan("", [Step("key", keys=["ctrl", "l"]), Step("key", keys=["ctrl", "c"]),
                          Step("fast", fast="focus_window", args={"address": "0xc", "label": "discord"}),
                          Step("key", keys=["ctrl", "v"])], True)
        planner = Planner({"google-chrome": chain}, focus_first=DISCORD)
        brain, _rec, _ = make(desk, planner, Decisions("google-chrome"))
        t = brain.hear("Copy the URL from Chrome and paste it in Discord")
        assert t is not None
        await t
        assert len(planner.prompts) == 1
        # Chrome first (copy), then the planner itself moves on to Discord for the paste
        assert desk.calls == [("focus", "google-chrome"), ("key", "ctrl+l"), ("key", "ctrl+c"),
                              ("focus", "discord"), ("key", "ctrl+v")]

    asyncio.run(go())


# ── guardrails that must survive pre-focus ──


def test_ambiguous_close_still_asks_which_window() -> None:
    """Two Chrome windows: routing abstains (several windows of that app), and the existing close-by-name guard still
    names the window it picked and waits for a yes."""
    async def go() -> None:
        chrome2 = Win("google-chrome", "Gmail - Google Chrome", "2", "0x9", [0, 600, 2560, 1440])
        desk = Desk(active="0xa", windows=LIVE_WINDOWS + [chrome2])
        close = Plan("", [Step("fast", fast="window_action", args={"action": "close", "app": "google-chrome"},
                               destructive=True)], True)
        planner = Planner({"org.wireshark.Wireshark": close})
        brain, rec, _ = make(desk, planner, Decisions("google-chrome", 0.97))
        t = brain.hear("close Chrome")
        assert t is not None
        for _ in range(200):
            if brain.confirming:
                break
            await asyncio.sleep(0.005)
        assert brain.confirming and not desk.calls  # asked first, nothing closed or focused
        assert rec.of("brain.prefocus")[0]["reason"] == "ambiguous_multi_window"
        brain.answer(False)
        await t
        assert desk.calls == []

    asyncio.run(go())


def test_never_prefocuses_after_a_fast_lane_or_spoken_lead_clause_or_while_paused() -> None:
    async def go() -> None:
        # a speculative "switch to Chrome and ..." lead clause already ran: no second routing / focus
        desk = Desk(active="0xb")
        decisions = Decisions("discord")
        planner = Planner({"google-chrome": ESPN_PLAN})
        brain, rec, _ = make(desk, planner, decisions)
        st = Step("fast", fast="focus_window", args={"app": "chrome"})
        t = brain.hear("switch to chrome and open espn", pre_executed=["focus_window chrome: ok"],
                       pre_executed_steps=[st])
        assert t is not None
        await t
        # human takeover pause: this might be side chatter, so it must never move focus before the planner says so
        desk2 = Desk(active="0xa")
        desk2.paused = True
        brain2, rec2, _ = make(desk2, Planner({"org.wireshark.Wireshark": Plan("", [], True, ignore=True)}),
                               decisions)
        t2 = brain2.hear("chrome is so slow today", resume_on_command=True)
        assert t2 is not None
        await t2
        assert decisions.calls == [] and desk2.calls == []
        assert not rec.of("brain.prefocus") and not rec2.of("brain.prefocus")

    asyncio.run(go())


def test_fast_lane_hit_skips_routing() -> None:
    async def go() -> None:
        desk = Desk(active="0xa")
        desk.match_fast = lambda text, epoch: SimpleNamespace(name="workspace", args={"id": 2})  # type: ignore[attr-defined]
        decisions = Decisions("google-chrome")
        rec = Recorder()
        brain = VoiceBrain(desk, Planner({}), EventBus(), SpendMeter(5.0), recorder=rec,  # type: ignore[arg-type]
                           speculative_planning=False, target_router=TargetWindowRouter(decide_fn=decisions))
        t = brain.hear("switch to workspace 2")
        assert t is not None
        await t
        assert desk.calls == [("fast", "workspace")] and decisions.calls == []

    asyncio.run(go())


def test_prefocused_turn_can_still_be_replaced_by_a_revised_final() -> None:
    """Focusing a window emits no input into any app: a revised final of the same utterance may still replace the
    turn while it plans (it never runs a step twice)."""
    async def go() -> None:
        desk = Desk(active="0xa")
        planner = Planner({"google-chrome": ESPN_PLAN}, delay=0.3)
        brain, _rec, _ = make(desk, planner, Decisions("google-chrome"))
        t = brain.hear("On Chrome go to ESPN")
        assert t is not None
        for _ in range(200):
            if desk.calls:
                break
            await asyncio.sleep(0.005)
        assert desk.calls == [("focus", "google-chrome")]
        assert brain.revisable_turn(t) == "running"
        assert brain.cancel_revised(t)
        with pytest.raises(asyncio.CancelledError):
            await t
        assert ("key", "ctrl+t") not in desk.calls

    asyncio.run(go())


# ── review follow-ups on b96ac71 ──


def test_cancelled_turn_never_leaves_its_round1_read_running() -> None:
    """The UI read overlapped with routing belongs to its turn: a cancel / steer while the verdict is pending stops
    it, so it never records a stray Round-1 ``brain.perceive`` after ``turn.end`` or races the next turn's read."""
    async def go() -> None:
        desk = Desk(active="0xa")
        desk.perceive_delay["0xa"] = 0.3
        planner = Planner({"org.wireshark.Wireshark": STOP_PLAN})
        brain, rec, _ = make(desk, planner, Decisions(CURRENT, 0.97, delay=0.5))
        t = brain.hear("stop the capture")
        assert t is not None
        for _ in range(200):
            if desk.perceived:
                break
            await asyncio.sleep(0.005)
        assert desk.perceived == [("0xa", False)]
        brain.cancel("voice: stop")
        with pytest.raises(asyncio.CancelledError):
            await t
        await asyncio.sleep(0.45)  # past when the read and the verdict would have finished
        assert desk.perceive_done == [] and planner.prompts == [] and desk.calls == []
        kinds = [k for k, _d in rec.events]
        assert "brain.perceive" not in kinds[kinds.index("turn.end"):]

    asyncio.run(go())


def test_cross_window_question_never_reads_or_captures_the_window_being_left() -> None:
    """"What is the error in Chrome?" from Wireshark needs a screenshot: that capture (it blinks the HUD) and the
    screen-text read happen once, on Chrome, never speculatively on Wireshark first."""
    async def go() -> None:
        desk = Desk(active="0xa")
        planner = Planner({"google-chrome": Plan("The page says 404 Not Found.", [], True)})
        brain, rec, _ = make(desk, planner, Decisions("google-chrome", 0.95, delay=0.05))
        t = brain.hear("What is the error in Chrome?")
        assert t is not None
        await t
        assert desk.captures == ["0xb"] and all(addr == "0xb" for addr, _ro in desk.perceived)
        assert len(rec.of("brain.perceive")) == 1 and len(planner.prompts) == 1
        assert brain.metrics[-1].outcome == "answered"

    asyncio.run(go())


def test_prefocus_does_not_wait_behind_the_old_window_read() -> None:
    async def go() -> None:
        desk = Desk(active="0xa")
        desk.perceive_delay["0xa"] = 0.5  # a slow AT-SPI walk of the window we are leaving
        planner = Planner({"google-chrome": ESPN_PLAN})
        brain, rec, _ = make(desk, planner, Decisions("google-chrome", 0.95, delay=0.05))
        t0 = time.monotonic()
        t = brain.hear("On Chrome, go to espn.com in a new tab.")
        assert t is not None
        await t
        assert time.monotonic() - t0 < 0.35
        assert "0xa" not in desk.perceive_done
        assert [d["overlapped"] if "overlapped" in d else False for d in rec.of("brain.perceive")] == [False]
        assert desk.calls[0] == ("focus", "google-chrome")

    asyncio.run(go())


def test_unverified_prefocus_leaves_no_focus_hint_and_no_false_confirm() -> None:
    """Hyprland didn't switch (focus_window ok but settle=no_change): the turn plans on Chrome as before, and Ctrl+C
    there is a plain copy, not "Interrupt terminal process" for the terminal that never came to the front."""
    async def go() -> None:
        ghostty = Win("com.mitchellh.ghostty", "alex@linux-pc:~", "3", "0x7", [0, 600, 2560, 1440])
        desk = Desk(active="0xb", windows=LIVE_WINDOWS + [ghostty])
        desk.focus_settle = "no_change"
        planner = Planner({"google-chrome": Plan("", [Step("key", keys=["ctrl", "c"])], True)})
        brain, rec, _ = make(desk, planner, Decisions("com.mitchellh.ghostty", 0.95))
        t = brain.hear("copy that and run it in the terminal")
        assert t is not None
        await t
        assert rec.of("brain.prefocus")[0]["outcome"] == "focus_failed"
        assert brain._focus_hint == ""
        assert not rec.of("brain.confirm") and desk.calls == [("key", "ctrl+c")]

    asyncio.run(go())


def test_planner_focus_alias_of_the_prefocused_window_is_deduped_only_when_leading() -> None:
    async def go() -> None:
        desk = Desk(active="0xa")
        alias = Plan("", [Step("fast", fast="focus_window", args={"app": "chrome"}),
                          Step("key", keys=["ctrl", "t"])], True)
        brain, rec, _ = make(desk, Planner({"google-chrome": alias}), Decisions("google-chrome"))
        t = brain.hear("open a new tab in chrome")
        assert t is not None
        await t
        assert desk.calls == [("focus", "google-chrome"), ("key", "ctrl+t")]
        assert rec.of("brain.decision")[0]["decision"] == "dedup_prefocus"

        # a later return to the same window after working elsewhere is real work, never dropped
        desk2 = Desk(active="0xa")
        back = Plan("", [Step("key", keys=["ctrl", "l"]), Step("key", keys=["ctrl", "c"]),
                         Step("fast", fast="focus_window", args={"app": "discord"}),
                         Step("key", keys=["ctrl", "v"]),
                         Step("fast", fast="focus_window", args={"app": "chrome"})], True)
        brain2, _rec2, _ = make(desk2, Planner({"google-chrome": back}), Decisions("google-chrome"))
        t2 = brain2.hear("copy the chrome URL into discord and come back")
        assert t2 is not None
        await t2
        assert desk2.calls == [("focus", "google-chrome"), ("key", "ctrl+l"), ("key", "ctrl+c"),
                               ("focus", "discord"), ("key", "ctrl+v"), ("focus", "google-chrome")]

    asyncio.run(go())
