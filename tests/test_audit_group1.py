"""Regressions for closed-loop verification and A-then-B queue handling (Group 1).

Same rig as ``test_closed_loop_verify_queue``: the real ``VoiceBrain`` -> ``EngineDesk`` -> ``DesktopEngine`` ->
``Tier0Router`` stack, with only the compositor (``FakeHypr`` + a test-owned socket2), the app's pixels / AT-SPI tree,
the OS launchers (real subprocesses on a private ``PATH``), the Chrome bridge and the model APIs faked. Nothing can
reach the host desktop."""
from __future__ import annotations

import asyncio
import dataclasses
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.actuate import keys as K
from popoff.brain.brain import VoiceBrain
from popoff.brain.llm import BrainLLM
from popoff.brain.plan import Plan, Step
from popoff.brain.spend import SpendMeter
from popoff.core import engine as engine_mod
from popoff.core.bus import EventBus
from popoff.core.types import Candidate, FastPath, GRect, Key, Usage
from popoff.core.verify import EFFECT_NONE, EFFECT_UI, step_effect
from popoff.daemon import Daemon
from popoff.debug.inspect import format_timeline, summarize_timeline
from popoff.hud.model import HudModel
from popoff.hypr.geometry import Layout
from popoff.tier0.chrome import ChromeTab
from popoff.tier0.router import Tier0Router
from popoff.voice.audio import PcmSource
from popoff.voice.gate import LoudnessGate
from popoff.voice.pipeline import VoicePipeline
from popoff.voice.turn_decider import TurnDecider

from .test_brain import FakeDesk, FakeTransport, Keys, plan, step, until
from .test_closed_loop_verify_queue import (CHROME, FOCUS_CHROME, FOLIO, KITTY, NATIVE_UI, OPEN_EXT, Browser, Rig,
                                            _script)
from .test_p5_p6_parity import _FakeDesk, _FakeEngine, _FakeSource, _FakeStt, _plan, _utt
from .test_voice import FakeStt

FOCUS_KITTY = plan(step("fast", fast="focus_window", args='{"address": "0xkit", "label": "kitty"}'))


def _has_image(payload: dict[str, Any]) -> bool:
    content = payload["messages"][0]["content"]
    return isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "image" for b in content)


class TreeReader:
    """AT-SPI boundary of an app with a real accessibility tree whose hash never changes (AT-SPI clips text values at
    40 chars, skips secret fields and ignores formatting / canvas / prose scroll)."""

    read_gen = 0

    def __init__(self) -> None:
        self.cands = [Candidate(0, "push button", "Save changes", GRect(100, 700, 120, 30), actions=("press",)),
                      Candidate(1, "entry", "Message", GRect(100, 760, 600, 30), value="a" * 40)]

    def read(self, client: Any, wake: bool = True, *, commit_if: Any = None) -> Any:
        return SimpleNamespace(candidates=list(self.cands), walk_ms=0.0, wake_rounds=0, screen_hash="tree-const",
                               total_nodes=12, geom_ok=True)

    def node(self, cid: int) -> Any:
        return None


# ── G1.1: a human takeover / pause drops what was queued before it, and never unpauses for it ──

def test_takeover_never_lets_a_follow_up_queued_before_it_run_or_unpause(tmp_path: Path, layout: Layout,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "OPEN_EXIT_GRACE_MS", 800)
    rig = Rig(tmp_path, layout, [plan(FOCUS_CHROME, OPEN_EXT), NATIVE_UI, FOCUS_KITTY])

    async def go() -> None:
        a = rig.brain.hear("Open the Chrome extensions page.")
        while not rig.xdg_calls():  # A is verifying its open_url
            await asyncio.sleep(0.01)
        b = rig.brain.hear("then switch to the terminal")  # queued behind A, before any takeover
        await asyncio.to_thread(rig.engine._on_takeover, "pointer moved")  # TakeoverWatch's own thread
        assert a is not None and b is not None
        await asyncio.wait({a, b}, timeout=3)
        assert a.done() and b.done()

    try:
        asyncio.run(go())
        assert len(rig.t.payloads) == 1  # neither A's recovery nor B was planned after the user grabbed the mouse
        assert rig.engine.actuator.paused  # still his: the stale follow-up never resumed PopOff
        assert rig.hypr.active_client().address == CHROME.address  # type: ignore[union-attr]
    finally:
        rig.close()


def test_ctl_pause_drains_the_queue_at_once_with_a_visible_notice(tmp_path: Path, layout: Layout,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "OPEN_EXIT_GRACE_MS", 1200)
    rig = Rig(tmp_path, layout, [plan(FOCUS_CHROME, OPEN_EXT), NATIVE_UI, FOCUS_KITTY])
    (tmp_path / "rt").mkdir()
    voice = VoicePipeline(PcmSource(b""), LoudnessGate(), FakeStt())  # type: ignore[arg-type]
    d = Daemon(rig.engine, voice, rig.brain, rig.brain.spend, tmp_path / "rt")  # type: ignore[arg-type]

    async def go() -> None:
        d._loop = asyncio.get_running_loop()  # what Daemon.start() sets
        a = rig.brain.hear("Open the Chrome extensions page.")
        while not rig.xdg_calls():
            await asyncio.sleep(0.01)
        b = rig.brain.hear("then switch to the terminal")
        assert a is not None and b is not None
        rig.engine.pause("control: pause")  # ``popoff ctl pause`` (no epoch bump: A only stops at its next input)
        await asyncio.sleep(0.05)
        assert b.cancelled() and not a.done()  # dropped immediately, not whenever A happens to end
        await asyncio.wait({a}, timeout=3)

    try:
        asyncio.run(go())
        assert "Paused — dropped “then switch to the terminal”" in rig.says()
        assert rig.engine.actuator.paused and rig.hypr.active_client().address == CHROME.address  # type: ignore[union-attr]
    finally:
        rig.close()


# ── G1.2: a fast lane that missed / did nothing hands the planner a real recovery round 1 ──

def test_fast_lane_no_op_recovery_round_sees_fresh_controls_and_a_screenshot(tmp_path: Path, layout: Layout,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "OPEN_EXIT_GRACE_MS", 250)
    rig = Rig(tmp_path, layout, [NATIVE_UI], fast_lane=True, clients=[CHROME, FOLIO, KITTY])
    rig.engine.reader = TreeReader()  # type: ignore[assignment]

    async def go() -> None:
        await rig.brain.hear("open github.com")  # type: ignore[misc]

    try:
        asyncio.run(go())
        assert rig.brain.metrics[-1].models == ["tier0-fast", "claude-haiku-5-5"]
        first_plan = rig.t.payloads[0]
        assert "Save changes" in rig.prompts()[0]  # the app's controls, read fresh (the warm cache was invalidated)
        assert _has_image(first_plan)  # and a screenshot: this round is recovering from a verified no-op
    finally:
        rig.close()


def test_fast_lane_no_op_then_planner_sees_it_is_already_done_is_not_a_failure(tmp_path: Path, layout: Layout,
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "OPEN_EXIT_GRACE_MS", 250)
    rig = Rig(tmp_path, layout, [plan(say="", done=True)], fast_lane=True, clients=[CHROME, FOLIO, KITTY])

    async def go() -> None:
        await rig.brain.hear("open github.com")  # type: ignore[misc]

    try:
        asyncio.run(go())
        assert rig.brain.metrics[-1].outcome == "done"
        assert not any(s.startswith("Tried, but") for s in rig.says())
    finally:
        rig.close()


# ── G1.3a: window helpers that emit no socket2 event are verified from the window layout ──

def test_window_resize_with_no_socket2_event_is_verified_not_replanned(tmp_path: Path, layout: Layout) -> None:
    rig = Rig(tmp_path, layout, [plan(step("fast", fast="window_action",
                                           args='{"action": "resize", "direction": "wider"}'))],
              clients=[CHROME, FOLIO])

    async def go() -> None:
        await rig.brain.hear("make this window wider")  # type: ignore[misc]

    try:
        asyncio.run(go())
        m = rig.brain.metrics[-1]
        assert m.outcome == "done" and m.rounds == 1 and len(rig.t.payloads) == 1  # no false no_change replan
        assert rig.hypr.active_client().rect.w == CHROME.rect.w + 100  # type: ignore[union-attr]  # resized once
        assert "no_change" not in rig.brain.history[-1].did[0]
    finally:
        rig.close()


# ── G1.3b: AT-SPI blind spots are confirmed on pixels before anything is called a no-op ──

class Editor(Browser):
    """A text field whose pixels show every typed character (its AT-SPI value is clipped, so the tree hash doesn't)."""

    def __init__(self, *a: Any) -> None:
        super().__init__(*a)
        self.typed = 0

    def sig(self) -> str:
        return f"luma-editor-{self.typed}"

    def on_key(self, code: int, down: bool) -> None:
        if down and code not in (K.code("ctrl"), K.code("shift")):
            self.typed += 1


def test_typing_past_what_atspi_shows_is_confirmed_on_pixels_not_retyped(tmp_path: Path, layout: Layout) -> None:
    text = "and see you at nine"  # lands past the 40 chars of value AT-SPI reports: its tree hash can't change
    rig = Rig(tmp_path, layout, [plan(step("type", text=text))], clients=[CHROME, FOLIO])
    rig.app = Editor(rig.hypr, rig.s2)
    rig.engine.actuator.backend.app = rig.app  # type: ignore[attr-defined]
    rig.engine.capture.app = rig.app  # type: ignore[attr-defined]
    rig.engine.reader = TreeReader()  # type: ignore[assignment]

    async def go() -> None:
        await rig.brain.hear("type " + text)  # type: ignore[misc]

    try:
        asyncio.run(go())
        assert len(rig.t.payloads) == 1 and rig.brain.metrics[-1].rounds == 1  # no false "nothing changed" replan
        assert rig.app.typed == len(text)  # typed exactly once
    finally:
        rig.close()


@pytest.mark.parametrize("chord", [["shift", "ctrl", "c"], ["control", "insert"], ["ctrl", "ins"], ["c", "ctrl"]])
def test_copy_chords_are_non_visual_whatever_the_modifier_order_or_alias(chord: list[str]) -> None:
    assert step_effect(Step("key", keys=chord)) == EFFECT_NONE
    assert step_effect(Step("key", keys=["ctrl", "v"])) == EFFECT_UI


# ── G1.4: detached launchers never leak a growing /tmp file or block on stderr ──

def test_long_lived_launcher_stderr_is_a_drained_pipe_not_a_growing_tmp_file(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # a launcher that becomes a chatty long-lived GUI process: 2 MB of stderr (far past a 64 KB pipe buffer), alive
    _script(bin_dir, "xdg-open", f'exec "{sys.executable}" -c "import sys, time; '
                                 f"sys.stderr.write('boom: no handler\\n' + 'x' * 2000000); sys.stderr.flush(); "
                                 f'time.sleep(0.6); sys.exit(3)"')
    from popoff.core.session import Session
    from popoff.tier0.router import StderrDrain
    session = Session({"PATH": str(bin_dir), "HOME": str(tmp_path), "XDG_RUNTIME_DIR": str(tmp_path)}, True, "test")
    router = Tier0Router(session, None, allow_external=True)  # type: ignore[arg-type]
    drain = StderrDrain.shared()
    r = router.run(FastPath("open_url", {"url": "https://example.com"}, 0))
    assert r.ok and len(r.spawned) == 1
    sp = r.spawned[0]
    pid = sp.proc.pid
    deadline = time.monotonic() + 3
    while sp.poll() is None and not sp.stderr_head():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    # while it runs, its stderr is a pipe (never an unlinked /tmp inode that grows for the app's lifetime)
    if sp.poll() is None:
        assert os.readlink(f"/proc/{pid}/fd/2").startswith("pipe:")
    while sp.poll() is None:  # it was never blocked on a full stderr pipe: it gets to exit on its own
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert sp.poll() == 3 and sp.stderr_head().startswith("boom: no handler")
    assert len(sp.err or b"") <= 2048  # only the head is kept in memory
    while drain.open_fds:  # PopOff's read end closes by itself once the child is gone
        assert time.monotonic() < deadline
        time.sleep(0.02)
    sp.close()


# ── G1.5: verification accuracy ──

class RetitlingBrowser(Browser):
    """A bare Enter does nothing, but another window (a chat / music app) happens to retitle itself right then."""

    def on_key(self, code: int, down: bool) -> None:
        super().on_key(code, down)
        if down and code == K.code("enter") and self.page == "newtab":
            self.s2.emit(f"windowtitlev2>>{FOLIO.address[2:]},Downloads (1 new)")


def test_background_window_retitle_never_masks_a_no_op(tmp_path: Path, layout: Layout) -> None:
    rig = Rig(tmp_path, layout, [plan(step("key", keys=["enter"])), NATIVE_UI], clients=[CHROME, FOLIO])
    rig.app = RetitlingBrowser(rig.hypr, rig.s2)
    rig.engine.actuator.backend.app = rig.app  # type: ignore[attr-defined]
    rig.engine.capture.app = rig.app  # type: ignore[attr-defined]

    async def go() -> None:
        await rig.brain.hear("go to the extensions page")  # type: ignore[misc]

    try:
        asyncio.run(go())
        assert len(rig.t.payloads) == 2 and "key enter: ok (settle=no_change" in rig.prompts()[1]
        assert rig.app.page == "extensions"
    finally:
        rig.close()


def test_baseline_from_before_a_takeover_never_masks_a_no_op(tmp_path: Path, layout: Layout) -> None:
    rig = Rig(tmp_path, layout, [plan(step("key", keys=["enter"])), NATIVE_UI], clients=[CHROME, FOLIO])

    async def go() -> None:
        await rig.engine.prime_baseline()  # PopOff's baseline of the new-tab page
        rig.engine._on_takeover("pointer moved")
        rig.app.page = "docs"  # user's own clicks changed the page meanwhile
        rig.engine.resume()
        await rig.brain.hear("press enter")  # type: ignore[misc]  # a bare Enter: does nothing on this page

    try:
        asyncio.run(go())
        assert len(rig.t.payloads) == 2 and "key enter: ok (settle=no_change" in rig.prompts()[1]
    finally:
        rig.close()


class SlowCapture:
    def __init__(self, inner: Any) -> None:
        self.inner, self.delay = inner, 0.0

    def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
        time.sleep(self.delay)
        return self.inner.luma_sig_sync(rect, size)

    def capture_sync(self, rect: GRect, max_side: int = 1280) -> Any:
        return self.inner.capture_sync(rect, max_side)

    async def capture(self, rect: GRect, max_side: int = 1280) -> Any:
        return await self.inner.capture(rect, max_side)


def test_a_settle_that_never_saw_anything_different_is_unverified_not_changed(tmp_path: Path,
                                                                              layout: Layout) -> None:
    rig = Rig(tmp_path, layout, [], clients=[CHROME, FOLIO])
    slow = SlowCapture(rig.engine.capture)
    rig.engine.capture = slow  # type: ignore[assignment]

    async def go() -> str:
        client = rig.hypr.active_client()
        base = await rig.engine.capture_baseline(client)
        slow.delay = 0.9  # one screencopy now outlasts the whole settle budget
        action = Key(("enter",), rig.engine.epoch.current)
        since = time.monotonic()
        await rig.engine.act(action)  # a bare Enter: the page doesn't change
        _ms, why, _f = await rig.engine.verify_effect(action, EFFECT_UI, since, base, client)
        return why

    try:
        assert asyncio.run(go()) == "unverified"
    finally:
        rig.close()


def test_launch_on_a_monitor_is_not_verified_by_its_own_monitor_focus(tmp_path: Path, layout: Layout,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "LAUNCH_EXIT_NO_WINDOW_MS", 400)
    rig = Rig(tmp_path, layout, [plan(step("fast", fast="launch_app", args='{"app": "Notes", "monitor": "DP-2"}')),
                                 plan(say="Notes didn't start", done=True)], clients=[CHROME, FOLIO])
    _script(rig.bin, "notes", "exit 0")  # forks off and does nothing: no window ever appears
    (tmp_path / "apps" / "notes.desktop").write_text("[Desktop Entry]\nType=Application\nName=Notes\nExec=notes\n")
    real = rig.hypr.on_dispatch

    def dispatched(arg: str) -> None:
        if "monitor =" in arg:  # Hyprland announces the monitor focus PopOff itself asked for
            rig.s2.emit("focusedmonv2>>DP-2,3")
        if real is not None:
            real(arg)
    rig.hypr.on_dispatch = dispatched

    async def go() -> None:
        await rig.brain.hear("open notes on the middle monitor")  # type: ignore[misc]

    try:
        asyncio.run(go())
        assert len(rig.t.payloads) == 2 and "VERIFIED NOTHING HAPPENED" in rig.prompts()[1]
    finally:
        rig.close()


class NoOpChrome:
    """The chrome-control bridge boundary: it accepts the tab switch, but nothing changes in the browser."""

    def __init__(self) -> None:
        self.switched: list[int] = []

    def cached_tabs(self) -> None:
        return None

    def list_tabs(self, use_cache: bool = True) -> tuple[list[ChromeTab], int]:
        return [ChromeTab(1, 1, 0, True, "New Tab", "chrome://newtab"),
                ChromeTab(2, 1, 1, False, "Inbox (3) - Gmail", "https://mail.google.com/")], 1

    def switch_tab(self, tab_id: int) -> None:
        self.switched.append(tab_id)


def test_switch_tab_is_verified_on_the_active_window_not_any_window(tmp_path: Path, layout: Layout) -> None:
    # a background window already shows a title containing the tab's title: that proves nothing
    inbox_elsewhere = dataclasses.replace(FOLIO, title="Inbox (3) - Gmail - saved page")
    rig = Rig(tmp_path, layout, [plan(step("fast", fast="switch_tab", args='{"query": "Inbox"}')),
                                 plan(say="The tab didn't switch", done=True)], clients=[CHROME, inbox_elsewhere])
    chrome = NoOpChrome()
    rig.engine.tier0.chrome = chrome  # type: ignore[assignment]

    async def go() -> None:
        await rig.brain.hear("switch to the inbox tab")  # type: ignore[misc]

    try:
        asyncio.run(go())
        assert chrome.switched == [2]
        assert len(rig.t.payloads) == 2 and "VERIFIED NOTHING HAPPENED" in rig.prompts()[1]
    finally:
        rig.close()


# ── G1.6: status / error alerts stay visible over the next request's heard text ──

def test_hud_shows_a_retry_notice_while_thinking() -> None:
    h = HudModel()
    h.apply({"kind": "state", "data": {"state": "thinking"}}, now=1.0)
    h.apply({"kind": "heard", "data": {"text": "click reply"}}, now=1.0)
    h.apply({"kind": "say", "data": {"text": "Slow response — retrying"}}, now=7.0)
    assert h.view(now=7.1).subtitle == "Slow response — retrying"


def test_hud_keeps_task_a_failure_visible_when_queued_task_b_starts() -> None:
    h = HudModel()
    h.apply({"kind": "state", "data": {"state": "acting"}}, now=1.0)
    h.apply({"kind": "say", "data": {"text": "Tried, but clicking Save changed nothing"}}, now=2.0)
    h.apply({"kind": "heard", "data": {"text": "then switch to the terminal"}}, now=2.01)  # B dequeues at once
    h.apply({"kind": "state", "data": {"state": "thinking"}}, now=2.01)
    assert h.view(now=2.5).subtitle == "Tried, but clicking Save changed nothing"
    assert h.view(now=4.5).subtitle == "then switch to the terminal"  # then B's own status takes over


# ── G1.7: speculative clauses and early commits only ever claim what verifiably ran ──

class SlowNoOpFastDesk(_FakeDesk):
    """A focus that is accepted but verifiably changes nothing (its closed-loop verification takes a moment)."""

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Any:
        from popoff.brain.brain import Outcome
        self.calls.append(("fast", name, dict(args)))
        await asyncio.sleep(0.25)  # post-action verification
        self.epoch.check(epoch)
        return Outcome(True, f"{name} ok", acted=True, settle="no_change")


def test_single_clause_utterance_whose_speculative_clause_did_nothing_still_runs(tmp_path: Path) -> None:
    async def go() -> None:
        desk = SlowNoOpFastDesk(fast_map={"focus discord": FastPath("focus_window", {"app": "discord"}, 1)})
        eng = _FakeEngine(desk)
        t = FakeTransport([_plan({"op": "click", "target": "Discord in the taskbar"})])
        brain = VoiceBrain(desk, BrainLLM(Keys(), t), eng.bus, SpendMeter(2.0))  # type: ignore[arg-type]
        voice = VoicePipeline(_FakeSource(), LoudnessGate(), _FakeStt())
        td = TurnDecider(decide_fn=lambda _p, _a: ("WAIT", 0.9, Usage("fake", 10, 0, 0, 0.0)))
        d = Daemon(eng, voice, brain, brain.spend, tmp_path, turn_decider=td)  # type: ignore[arg-type]
        d.turn_debounce_ms = 10
        await d.start(start_unmuted=True)
        try:
            voice.open_utts.add(2)
            u2 = _utt(2, "focus Discord and")
            voice._partial(u2)
            await until(lambda: bool(desk.calls))  # the lead clause runs speculatively...
            assert d.active()  # ...and counts as work in progress (a stop word interrupts it) while verifying
            voice._final(_utt(2, "focus Discord", began=u2.began, ended=time.monotonic(), final=True))
            await asyncio.sleep(0.5)
            await brain.drain()
            # it verifiably did nothing, so the final was not swallowed as "already done": the request ran
            assert [m.text for m in brain.metrics] == ["focus Discord"]
            assert len(t.payloads) >= 1
        finally:
            await d.shutdown()

    asyncio.run(go())


class SlowOkFastDesk(_FakeDesk):
    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Any:
        from popoff.brain.brain import Outcome
        self.calls.append(("fast", name, dict(args)))
        await asyncio.sleep(0.25)
        self.epoch.check(epoch)
        return Outcome(True, f"{name} ok", acted=True, settle="verified")


def test_final_arriving_mid_verification_waits_for_the_clause_instead_of_repeating_it(tmp_path: Path) -> None:
    async def go() -> None:
        desk = SlowOkFastDesk(fast_map={"focus discord": FastPath("focus_window", {"app": "discord"}, 1)})
        eng = _FakeEngine(desk)
        t = FakeTransport([])
        brain = VoiceBrain(desk, BrainLLM(Keys(), t), eng.bus, SpendMeter(2.0))  # type: ignore[arg-type]
        voice = VoicePipeline(_FakeSource(), LoudnessGate(), _FakeStt())
        td = TurnDecider(decide_fn=lambda _p, _a: ("WAIT", 0.9, Usage("fake", 10, 0, 0, 0.0)))
        d = Daemon(eng, voice, brain, brain.spend, tmp_path, turn_decider=td)  # type: ignore[arg-type]
        d.turn_debounce_ms = 10
        await d.start(start_unmuted=True)
        try:
            voice.open_utts.add(2)
            u2 = _utt(2, "focus Discord and")
            voice._partial(u2)
            await until(lambda: bool(desk.calls))
            voice._final(_utt(2, "focus Discord", began=u2.began, ended=time.monotonic(), final=True))
            await asyncio.sleep(0.5)
            await brain.drain()
            assert desk.calls == [("fast", "focus_window", {"app": "discord"})]  # verified once, never repeated
            assert brain.metrics == [] and len(t.payloads) == 0
        finally:
            await d.shutdown()

    asyncio.run(go())


def test_repeated_identical_commands_from_different_utterances_both_run() -> None:
    desk = FakeDesk(delay=0.05)
    b = VoiceBrain(desk, BrainLLM(Keys(), FakeTransport([plan(step("click", target="Reply")),
                                                        plan(step("scroll", amount=-5)),
                                                        plan(step("scroll", amount=-5))])),
                   EventBus(), SpendMeter(1.0), fast_lane=False)  # type: ignore[arg-type]

    async def go() -> None:
        b.hear("click reply", utt_id=1)
        b.hear("scroll down", utt_id=2)
        last = b.hear("scroll down", utt_id=3)  # said twice on purpose: two separate utterances
        assert last is not None
        await last

    asyncio.run(go())
    assert [c for c in desk.calls if c[0] == "scroll"] == [("scroll", -5), ("scroll", -5)]


def test_act_now_final_with_a_minor_stt_rewrite_does_not_run_twice(tmp_path: Path) -> None:
    async def go() -> None:
        desk = _FakeDesk(fast_map={"switch to workspace 3": FastPath("workspace", {"id": 3}, 1)})
        eng = _FakeEngine(desk)
        t = FakeTransport([])
        brain = VoiceBrain(desk, BrainLLM(Keys(), t), eng.bus, SpendMeter(2.0))  # type: ignore[arg-type]
        voice = VoicePipeline(_FakeSource(), LoudnessGate(), _FakeStt())
        td = TurnDecider(decide_fn=lambda _p, _a: ("WAIT", 0.9, Usage("fake", 10, 0, 0, 0.0)))
        d = Daemon(eng, voice, brain, brain.spend, tmp_path, turn_decider=td)  # type: ignore[arg-type]
        d.turn_debounce_ms = 10
        await d.start(start_unmuted=True)
        try:
            voice.open_utts.add(1)
            u1 = _utt(1, "switch to workspace 3")
            voice._partial(u1)  # ACT_NOW commits on the stable partial
            await asyncio.sleep(0.05)
            await brain.drain()
            assert desk.calls == [("fast", "workspace", {"id": 3})]
            voice._final(_utt(1, "Switch to workspace three.", began=u1.began, ended=time.monotonic(), final=True))
            await asyncio.sleep(0.05)
            await brain.drain()
            assert desk.calls == [("fast", "workspace", {"id": 3})] and len(t.payloads) == 0
        finally:
            await d.shutdown()

    asyncio.run(go())


# ── G1.8: reservations are always released; the debug timeline shows the new events ──

class FirstStepThenStopLLM:
    """The planner API boundary: streams step 1 (the brain starts pre-resolving it), and the user says "stop" in the
    very same loop tick, before that pre-resolution ever got to run."""

    def __init__(self, brain_ref: list[Any], loop_ref: list[Any]) -> None:
        self.brain_ref, self.loop_ref = brain_ref, loop_ref

    def plan(self, model: Any, prompt: Any, images: Any = None, cached_prefix: Any = None, *,
             on_say: Any = None, on_first_step: Any = None) -> tuple[Plan, Usage]:
        loop = self.loop_ref[0]

        def first_step_then_stop() -> None:  # one loop tick: the brain queues step 1's pre-resolve, then the stop
            on_first_step({"op": "click", "target": "Reply", "label": "", "text": "", "keys": [], "fast": "",
                           "args": "", "amount": 0, "destructive": False})
            loop.call_soon(self.brain_ref[0].cancel, "voice: stop")
        loop.call_soon_threadsafe(first_step_then_stop)
        time.sleep(0.05)
        return Plan(steps=[Step("click", target="Reply")], done=True), Usage(model.id, 100, 0, 0, 0.0001)


def test_pre_resolve_reservation_is_released_even_if_cancelled_before_it_starts() -> None:
    class PreDesk(FakeDesk):
        async def pre_resolve_step1(self, *a: Any, **kw: Any) -> bool:
            await asyncio.sleep(0)
            return True

    brain_ref: list[Any] = [None]
    loop_ref: list[Any] = [None]
    desk = PreDesk()
    spend = SpendMeter(1.0)
    b = VoiceBrain(desk, FirstStepThenStopLLM(brain_ref, loop_ref), EventBus(), spend,  # type: ignore[arg-type]
                   fast_lane=False)
    brain_ref[0] = b

    async def go() -> None:
        loop_ref[0] = asyncio.get_running_loop()
        task = b.hear("click reply")
        assert task is not None
        await asyncio.wait({task}, timeout=2)
        await asyncio.sleep(0.05)

    asyncio.run(go())
    assert desk.calls == []
    assert spend._reserved == pytest.approx(0.0, abs=1e-9)  # nothing stays reserved against the session cap


def test_debug_last_shows_verification_queue_and_retry_events(tmp_path: Path) -> None:
    def ev(kind: str, **data: Any) -> dict[str, Any]:
        return {"ts": "2026-12-16T13:54:22.000-05:00", "mono_ms": 1.0, "epoch": 1, "turn_id": 1, "kind": kind,
                "data": data}
    events = [
        ev("turn.start", text="Open the Chrome extensions page."),
        ev("brain.plan_retry", round=1, model="claude-haiku-5-5", error_kind="timeout", error="read timed out"),
        ev("engine.tier0", fast_path="open_url", args={"url": "chrome://extensions"}, ok=True, ms=3.0),
        ev("engine.verify", effect="desktop", action="open_url", reason="no_change", verify_ms=1530.0,
           failure="Open chrome://extensions didn't change anything on screen"),
        ev("brain.decision", round=1, decision="silent_noop", step='open_url {"url": "chrome://extensions"}',
           effect="desktop", where="round"),
        ev("brain.queue", text="then switch to the terminal", position=1, replaced=False),
        ev("turn.end", outcome="done", total_ms=4200.0, first_action_ms=140.0, usd=0.002),
    ]
    out = format_timeline(tmp_path, events, summarize_timeline(events))
    assert "verify=no_change(1530ms): Open chrome://extensions didn't change anything on screen" in out
    assert "planner retry r1 after timeout" in out
    assert "VERIFIED NO-OP: open_url" in out
    assert "queued 'then switch to the terminal'" in out
