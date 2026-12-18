"""Regression tests for the 4 trace rough edges + first_action_ms origin from recorded voice sessions.

1. Keep ACT_NOW_MIN_QUIET_MS = 250 fast on navigation/UI commands; block mid-sentence ACT_NOW only
   on free-form text-entry / message-sending commands.
2. Strip gemini-transcribe-live-1 previous-utterance bleed from reused-session interim partials
   without stripping legitimate repeated commands.
3. Hyphen/compound-insensitive dedup and speculative plan matching ("PopOff" == "Pop-off",
   "full-screen" == "fullscreen").
4. Skip scheduling speculation on trivially incomplete partials and settle cancelled speculative
   spend at actual usage.usd (or $0 before llm.plan), never worst_usd, with zero leaked reservations.
5. Keep Utterance.last_voiced_at advancing through partials to the true final voiced frame so
   first_action_ms honestly measures post-speech latency.
"""
from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from popoff.brain.brain import Outcome, VoiceBrain
from popoff.brain.plan import Plan, Step
from popoff.brain.spend import SpendMeter
from popoff.core.bus import EventBus
from popoff.core.epoch import EpochClock
from popoff.core.types import FastPath, Usage
from popoff.daemon import Daemon
from popoff.models.http import ProviderError
from popoff.voice.audio import PcmSource
from popoff.voice.gate import GateConfig, LoudnessGate
from popoff.voice.pipeline import VoicePipeline
from popoff.voice.stt import GeminiLiveStt, Utterance, _strip_prev_bleed
from popoff.voice.turn_decider import (
    ACT_NOW_MIN_QUIET_MS,
    TurnDecider,
    is_open_ended_text_command,
    is_prefix_extended,
    is_same_or_prefix_final,
)

from .test_council_speed_pass import _CountingFakeLLM, _SpecDesk
from .test_daemon_hud import FakeEngine, FakeStt as _DaemonFakeStt
from .test_voice import FakeStt, FakeWS, Keys, quiet, tone


# ── 1. Fast ACT_NOW preserved; blocked only on free-form text/message commands ──


def test_act_now_stays_250ms_for_navigation_but_blocks_freeform_text_commands() -> None:
    assert ACT_NOW_MIN_QUIET_MS == 250

    model_calls: list[str] = []

    def always_act(partial: str, _app: str) -> tuple[str, float, Usage]:
        model_calls.append(partial)
        return "ACT_NOW", 0.94, Usage("gemini-decision-1", 10, 0, 0, 0.00003)

    def match_fast(text: str) -> FastPath | None:
        low = text.lower().strip(" .!?")
        if low == "switch to t3 code":
            return FastPath("focus_window", {"app": "T3 Code"}, epoch=1)
        if low == "switch to workspace 2":
            return FastPath("workspace", {"id": 2}, epoch=1)
        return None

    td = TurnDecider(decide_fn=always_act)  # type: ignore[arg-type]

    # Navigation / UI commands MUST stay fast at 250 ms quiet
    nav_cmds = [
        "Switch to the YouTube tab on the left",
        "Switch to workspace 2",
        "Click Save changes",
        "Click the reply button",
        "Click Send",
        "Scroll up to the top of the YouTube page",
    ]
    for cmd in nav_cmds:
        assert not is_open_ended_text_command(cmd), f"false positive on nav command: {cmd!r}"
        dec = td.evaluate(cmd, match_fast=match_fast, quiet_ms=260.0)
        assert dec.action == "ACT_NOW", f"expected ACT_NOW for {cmd!r}, got {dec}"

    # Free-form text-entry / message-sending commands MUST NOT early-commit mid-sentence (0 ms deterministic WAIT)
    model_calls.clear()
    text_cmds = [
        "Tell the PopOff channel that PopOff is now working",  # exact trace u7 partial
        "Tell PopOff channel to check the logs.",  # exact trace u9 partial
        "Type hello world",
        "Reply thanks looks good",
        "Write a quick note about the release",
        "Message Sarah that I'll be five minutes late",
        "Send John a message saying it is working",
        "Ask the channel to check the logs",
        "Click the reply box and type hello world",
        "Hey Pop-off, tell the channel it works",
    ]
    for cmd in text_cmds:
        assert is_open_ended_text_command(cmd), f"missed open-ended text command: {cmd!r}"
        dec = td.evaluate(cmd, match_fast=match_fast, quiet_ms=300.0)
        assert dec.action == "WAIT" and dec.source == "deterministic", f"expected deterministic WAIT for {cmd!r}, got {dec}"
    assert model_calls == []  # zero wasted decision-model calls on open-ended text commands

    # Safe lead navigation clause before a text command STILL fires START_CLAUSE immediately!
    dec_clause = td.evaluate(
        "Switch to T3 Code and tell the PopOff channel that PopOff is working",
        match_fast=match_fast,
        quiet_ms=60.0,
    )
    assert dec_clause.action == "START_CLAUSE" and dec_clause.fast is not None and dec_clause.fast.name == "focus_window"


def test_daemon_waits_for_final_on_trace_u7_tell_command(tmp_path: Path) -> None:
    """Reproduces trace u7: 'Tell the PopOff channel that PopOff is now working' must NOT fire
    ACT_NOW mid-sentence; only the final '...working great.' dispatches to the brain."""
    async def go() -> None:
        eng = FakeEngine(EpochClock())
        stt = _DaemonFakeStt()
        voice = VoicePipeline(PcmSource(b""), LoudnessGate(), stt)  # type: ignore[arg-type]
        heard: list[str] = []

        class _RecBrain:
            phase = "idle"
            busy = False
            confirming = False
            speculative_planning = False
            desk = _SpecDesk()
            on_phase = None
            on_budget = None
            on_resume_takeover = None
            hold_fn = None
            side_chatter_fn = None
            on_say = None

            def hear(self, text: str, **_kw: Any) -> None:
                heard.append(text)

            def cancel(self, _r: str = "") -> None:
                pass

            def cancel_speculative(self, _r: str = "") -> None:
                pass

            def clear_speculative_utt(self, _uid: int) -> None:
                pass

        td = TurnDecider(decide_fn=lambda _p, _a: ("ACT_NOW", 0.99, Usage("fake", 10, 0, 0, 0.0)))
        d = Daemon(eng, voice, _RecBrain(), SpendMeter(5.0), tmp_path, turn_decider=td)  # type: ignore[arg-type]
        d.muted = False
        d.turn_debounce_ms = 5
        voice.open_utts.add(7)

        u = Utterance(7)
        u.interim = "Tell the PopOff channel that PopOff is now working"
        d._partial(u)
        await asyncio.sleep(0.05)
        assert heard == []  # did NOT early-commit half the message

        u.finals = ["Tell the PopOff channel that PopOff is now working great."]
        u.interim = ""
        voice.open_utts.discard(7)
        d._final(u)
        assert heard == ["Tell the PopOff channel that PopOff is now working great."]

    asyncio.run(go())


# ── 2. Strip previous-utterance tail bleed from reused-session interim partials ──


@pytest.mark.parametrize(
    "prev_final,interim,expected",
    [
        # Trace u3 -> u4 (real new command follows bleed prefix -> stripped; standalone prefix -> preserved)
        ("Switch to the YouTube tab on the left Chrome.", "YouTube tab on the", "YouTube tab on the"),
        ("Switch to the YouTube tab on the left Chrome.", "YouTube tab Scroll up", "Scroll up"),
        ("Switch to the YouTube tab on the left Chrome.", "YouTube tab on the Scroll up to the", "Scroll up to the"),
        (
            "Switch to the YouTube tab on the left Chrome.",
            "YouTube tab on the left. Scroll up to the top of the",
            "Scroll up to the top of the",
        ),
        (
            "Switch to the YouTube tab on the left Chrome.",
            "YouTube tab on the Scroll up to the top of the YouTube page.",
            "Scroll up to the top of the YouTube page.",
        ),
        # Trace u4 -> u5
        ("Scroll up to the top of the YouTube page.", "top of the YouTube page.", "top of the YouTube page."),
        ("Scroll up to the top of the YouTube page.", "top of the YouTube", "top of the YouTube"),
        (
            "Scroll up to the top of the YouTube page.",
            "top of the YouTube page. Switch to the Docs tab in this Chrome.",
            "Switch to the Docs tab in this Chrome.",
        ),
        # Trace u7 -> u8 (never strip a partial down to empty)
        ("Tell the PopOff channel that PopOff is now working great.", "great.", "great."),
        # Trace u9 -> u10 (single internal bleed word followed by a real command)
        ("Tell Pop-off channel to check the logs.", "channel", "channel"),
        ("Tell Pop-off channel to check the logs.", "channel switch to", "switch to"),
        ("Tell Pop-off channel to check the logs.", "channel switch to Discord.", "switch to Discord."),
        # Review fix #1 (High): NEVER strip a prefix that itself begins with a command starter/verb
        (
            "Open Chrome and scroll down.",
            "Scroll down. Switch to workspace 2.",
            "Scroll down. Switch to workspace 2.",
        ),
        (
            "Open Chrome and scroll down.",
            "Scroll down. Click Like.",
            "Scroll down. Click Like.",
        ),
        (
            "Switch to T3 Code and open the PopOff workspace.",
            "open the PopOff workspace. Switch to Discord.",
            "open the PopOff workspace. Switch to Discord.",
        ),
        # Review fix #2 (Medium): NEVER strip real short commands, follow-ups, or stop-word interrupts
        ("Scroll down.", "down", "down"),
        ("Turn the volume up.", "up", "up"),
        ("Open YouTube in a new tab.", "New tab.", "New tab."),
        ("Scroll down a bit.", "a bit more", "a bit more"),
        ("Click the Save button.", "Save button", "Save button"),
        ("Move this window to workspace 3.", "Workspace 3.", "Workspace 3."),
        ("Open Spotify, oh wait.", "oh wait", "oh wait"),
        ("Open Spotify, nevermind.", "nevermind", "nevermind"),
        ("Click the close button.", "the close button", "the close button"),
        ("Click the save button on the right.", "save button right here", "save button right here"),
        ("Scroll to the bottom of the page.", "bottom of the page please", "bottom of the page please"),
        # Legitimate repeated commands MUST NOT be stripped!
        ("Scroll down.", "Scroll down", "Scroll down"),
        ("Scroll down.", "Scroll down.", "Scroll down."),
        ("Scroll down.", "Scroll down more", "Scroll down more"),
        ("Switch to Discord.", "Switch to Discord.", "Switch to Discord."),
        ("Switch to the YouTube tab.", "Switch to the Docs tab.", "Switch to the Docs tab."),
        ("Open Chrome and scroll down.", "Scroll down", "Scroll down"),
        ("Switch to Chrome and click Save.", "Click Save changes", "Click Save changes"),
        ("Wait for it to stop.", "stop", "stop"),
        ("Click the mute button.", "mute", "mute"),
        ("Tell me about Python.", "Python is cool", "Python is cool"),
    ],
)
def test_strip_prev_bleed_trace_and_repeat_cases(prev_final: str, interim: str, expected: str) -> None:
    from popoff.voice.stt import _bleed_words

    assert _strip_prev_bleed(interim, _bleed_words(prev_final)) == expected


def test_gemini_live_stt_strips_bleed_on_reused_session_and_resets_on_reconnect() -> None:
    async def go() -> None:
        turn_idx = 0
        # Script 4 utterances across 2 sessions:
        # Session 1, utt 1: u3 final
        # Session 1, utt 2: u4 bled interims -> clean final
        # Session 1, utt 3: repeated "Scroll down" twice? Test exact repeat right after "Scroll down."
        # Session 2 (after reconnect), utt 5: fresh session must NOT strip previous session's words
        scripts = [
            # utt 1 (session 1)
            (
                ["Switch to the YouTube tab"],
                "Switch to the YouTube tab on the left Chrome.",
            ),
            # utt 2 (session 1 — reused socket bleeds u1 tail)
            (
                [
                    "YouTube tab on the",
                    "YouTube tab Scroll up",
                    "YouTube tab on the Scroll up to the top of the YouTube page.",
                ],
                "Scroll up to the top of the YouTube page.",
            ),
            # utt 3 (session 1 — reused socket bleeds u2 tail)
            (
                [
                    "top of the YouTube page.",
                    "top of the YouTube page. Switch to the Docs tab in this Chrome.",
                ],
                "Switch to the Docs tab in this Chrome.",
            ),
            # utt 4 (session 1 — "Scroll down.")
            (
                ["Scroll down"],
                "Scroll down.",
            ),
            # utt 5 (session 1 — exact repeat "Scroll down." MUST NOT be stripped!)
            (
                ["Scroll down"],
                "Scroll down.",
            ),
        ]

        sockets: list[FakeWS] = []

        async def server_script(ws: FakeWS, m: dict[str, Any]) -> None:
            nonlocal turn_idx
            if "setup" in m:
                ws.push({"setupComplete": {}})
                return
            ri = m.get("realtimeInput") or {}
            if "activityStart" in ri:
                ws.push({"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "0.0s"}})
            elif "audio" in ri and turn_idx < len(scripts):
                interims, _fin = scripts[turn_idx]
                for txt in interims:
                    ws.push({"serverContent": {"interimInputTranscription": {"text": txt}}})
            elif "activityEnd" in ri and turn_idx < len(scripts):
                _interims, fin = scripts[turn_idx]
                turn_idx += 1
                ws.push({"serverContent": {"inputTranscription": {"text": fin}}})
                ws.push({"serverContent": {"generationComplete": True}})
                ws.push({"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "1.0s"}})

        async def connect(_url: str, _headers: dict[str, str]) -> FakeWS:
            ws = FakeWS(server_script)
            sockets.append(ws)
            return ws

        stt = GeminiLiveStt(Keys(), connect=connect)  # type: ignore[arg-type]
        partials_by_utt: dict[int, list[str]] = {}
        finals: list[Utterance] = []
        stt.on_partial = lambda u: partials_by_utt.setdefault(u.id, []).append(u.text)
        stt.on_final = finals.append

        async def run_one() -> Utterance:
            before = len(finals)
            stt.begin()
            stt.send(tone(100, -20.0))
            stt.end()
            for _ in range(200):
                if len(finals) > before:
                    return finals[-1]
                await asyncio.sleep(0.01)
            raise AssertionError("utterance timed out")

        u1 = await run_one()
        assert u1.text == "Switch to the YouTube tab on the left Chrome."

        u2 = await run_one()
        # Standalone prefix is never stripped to empty; once real command follows, bleed is cleanly stripped!
        assert partials_by_utt[u2.id][:-1] == [
            "YouTube tab on the",
            "Scroll up",
            "Scroll up to the top of the YouTube page.",
        ]
        assert u2.text == "Scroll up to the top of the YouTube page."

        u3 = await run_one()
        # a partial that is *only* u2's bled tail is never surfaced (nothing could act on it); the real one is
        assert partials_by_utt[u3.id][:-1] == [
            "Switch to the Docs tab in this Chrome.",
        ]
        assert u3.text == "Switch to the Docs tab in this Chrome."

        u4 = await run_one()
        assert u4.text == "Scroll down."

        u5 = await run_one()
        # Legitimate repeated command "Scroll down" was NOT stripped!
        assert partials_by_utt[u5.id][0] == "Scroll down"
        assert u5.text == "Scroll down."
        assert len(sockets) == 1

        # Reconnect resets session bleed memory
        assert stt._sess is not None and stt._sess.last_final_words != ()
        await stt._close_session("rotate")
        scripts.append((["down Switch to Chrome"], "down Switch to Chrome"))
        u6 = await run_one()
        assert len(sockets) == 2
        # On a brand new socket, "down" from the old socket is NOT stripped
        assert partials_by_utt[u6.id][0] == "down Switch to Chrome"
        assert u6.text == "down Switch to Chrome"

        await stt.close()

    asyncio.run(go())


def test_reused_session_preserves_stop_interrupts_and_short_no_final_commands() -> None:
    """Reproduces review defect #2 end-to-end: stop-word interrupts ('oh wait', 'nevermind') and
    short no_final turns ('New tab.') MUST NOT be stripped to empty on a reused STT session."""
    async def go() -> None:
        turn_idx = 0
        # 1) "Open Spotify, oh wait." -> 2) partial "oh wait" triggers instant stop_word interrupt
        # 3) "Open Spotify, nevermind." -> 4) partial "nevermind" triggers instant stop_word interrupt
        # 5) "Open YouTube in a new tab." -> 6) short no_final turn "New tab." survives intact!
        scripts: list[tuple[list[str], str | None]] = [
            (["Open Spotify, oh wait."], "Open Spotify, oh wait."),
            (["oh wait"], "Oh wait."),
            (["Open Spotify, nevermind."], "Open Spotify, nevermind."),
            (["nevermind"], "Nevermind."),
            (["Open YouTube in a new tab."], "Open YouTube in a new tab."),
            (["New tab."], None),  # no_final short turn (finalized from interim after ACTIVITY_END grace)
        ]

        async def server_script(ws: FakeWS, m: dict[str, Any]) -> None:
            nonlocal turn_idx
            if "setup" in m:
                ws.push({"setupComplete": {}})
                return
            ri = m.get("realtimeInput") or {}
            if "activityStart" in ri:
                ws.push({"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "0.0s"}})
            elif "audio" in ri and turn_idx < len(scripts):
                interims, _fin = scripts[turn_idx]
                for txt in interims:
                    ws.push({"serverContent": {"interimInputTranscription": {"text": txt}}})
            elif "activityEnd" in ri and turn_idx < len(scripts):
                _interims, fin = scripts[turn_idx]
                turn_idx += 1
                if fin is not None:
                    ws.push({"serverContent": {"inputTranscription": {"text": fin}}})
                    ws.push({"serverContent": {"generationComplete": True}})
                ws.push({"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "1.0s"}})

        async def connect(_url: str, _headers: dict[str, str]) -> FakeWS:
            return FakeWS(server_script)

        stt = GeminiLiveStt(Keys(), connect=connect, end_grace_s=0.05)  # type: ignore[arg-type]
        interrupts: list[tuple[str, str]] = []
        finals: list[str] = []
        active = False
        VoicePipeline(
            PcmSource(b""),
            LoudnessGate(),
            stt,  # type: ignore[arg-type]
            on_final=lambda u: finals.append(u.text),
            on_interrupt=lambda w, u: interrupts.append((w, u.text)),
            is_active=lambda: active,
        )

        async def utter_and_wait_done(expected_done_count: int) -> None:
            stt.begin()
            stt.send(tone(100, -20.0))
            stt.end()
            for _ in range(200):
                if len(finals) + len(interrupts) >= expected_done_count and not stt._pending:
                    return
                await asyncio.sleep(0.01)
            raise AssertionError("utterance did not finish")

        active = False
        await utter_and_wait_done(1)
        active = True
        await utter_and_wait_done(2)
        assert interrupts == [("wait", "oh wait")]

        active = False
        await utter_and_wait_done(3)
        active = True
        await utter_and_wait_done(4)
        assert interrupts == [("wait", "oh wait"), ("nevermind", "nevermind")]

        active = False
        await utter_and_wait_done(5)
        await utter_and_wait_done(6)
        assert finals[-1] == "New tab."

        await stt.close()

    asyncio.run(go())


# ── 3. Hyphen / compound-insensitive dedup and speculative plan matching ──


def test_compound_insensitive_dedup_and_prefix_extension() -> None:
    # Exact trace u9 case: ACT_NOW vs voice.final 6.5 ms later
    assert is_same_or_prefix_final(
        "Tell PopOff channel to check the logs.",
        "Tell Pop-off channel to check the logs.",
    )
    assert is_same_or_prefix_final(
        "Tell PopOff channel to check the logs.",
        "Tell Pop off channel to check the logs.",
    )
    assert is_same_or_prefix_final("Toggle full-screen", "Toggle fullscreen")
    assert is_same_or_prefix_final("Toggle full screen", "Toggle full-screen please")
    assert not is_same_or_prefix_final("Switch to workspace 2", "Switch to workspace 3")
    assert not is_same_or_prefix_final(
        "Tell PopOff channel",
        "Tell Pop-off channel to check the logs.",
    )

    assert is_prefix_extended("Switch to PopOff", "Switch to Pop-off and check logs")
    assert is_prefix_extended("Toggle full-screen", "Toggle fullscreen and mute")
    assert not is_prefix_extended("Switch to Pop", "Switch to PopOff")
    assert not is_prefix_extended("Switch to PopOff", "Switch to Pop-off")


def test_speculative_plan_matches_hyphen_and_compound_variants() -> None:
    async def go() -> None:
        desk = _SpecDesk(win_addr="0x1", win_title="PopOff / Workspace", read_gen=5)
        llm = _CountingFakeLLM(
            [
                Plan(steps=(Step("click", target="#63 entry 'Message PopOff Workspace'"),), say="", done=True),
            ],
            usd=0.0002,
        )
        brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]

        # Partial had "PopOff", final arrives as "Pop-off" -> MUST hit speculative cache (0 ms, 1 Haiku call!)
        spec = await brain.speculate("Tell PopOff channel to check the logs.", utt_id=9)
        assert spec is not None
        t = brain.hear("Tell Pop-off channel to check the logs.")
        assert t is not None
        await t
        assert len(llm.calls) == 1
        assert brain.metrics[-1].plan_ms == [0.0]
        assert desk.clicks == ["#63 entry 'Message PopOff Workspace'"]

    asyncio.run(go())


def test_inflight_speculative_task_awaited_across_compound_variation() -> None:
    async def go() -> None:
        started = threading.Event()
        release = threading.Event()

        class _BlockingLLM:
            def __init__(self) -> None:
                self.calls = 0

            def plan(self, model: Any, _prompt: str, _imgs: Any = None) -> tuple[Plan, Usage]:
                self.calls += 1
                started.set()
                release.wait(timeout=3.0)
                return (
                    Plan(steps=(Step("click", target="#1 button 'Fullscreen'"),), say="", done=True),
                    Usage(model=model.id, in_tok=100, out_tok=20, cached_tok=80, usd=0.00015),
                )

        desk = _SpecDesk(win_addr="0x1", win_title="YouTube", read_gen=3)
        llm = _BlockingLLM()
        brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]

        stask = brain.start_speculate("Toggle full-screen", utt_id=4)
        assert stask is not None
        while not started.is_set():
            await asyncio.sleep(0.01)

        # Final arrives with "fullscreen" while "full-screen" speculation is still in flight -> awaits it!
        turn = brain.hear("Toggle fullscreen.")
        assert turn is not None
        await asyncio.sleep(0.02)
        release.set()
        await turn
        assert llm.calls == 1
        assert brain.metrics[-1].plan_ms == [0.0]

    asyncio.run(go())


def test_daemon_dedups_act_now_across_hyphen_compound_final(tmp_path: Path) -> None:
    """ACT_NOW on 'Toggle full-screen' + final 'Toggle fullscreen.' MUST deduplicate (no interrupt/replan)."""
    async def go() -> None:
        eng = FakeEngine(EpochClock())
        stt = _DaemonFakeStt()
        voice = VoicePipeline(PcmSource(b""), LoudnessGate(), stt)  # type: ignore[arg-type]
        heard: list[str] = []

        class _RecBrain:
            phase = "idle"
            busy = False
            confirming = False
            speculative_planning = False
            desk = _SpecDesk()
            on_phase = None
            on_budget = None
            on_resume_takeover = None
            hold_fn = None
            side_chatter_fn = None
            on_say = None

            def hear(self, text: str, **_kw: Any) -> None:
                heard.append(text)

            def cancel(self, _r: str = "") -> None:
                pass

            def cancel_speculative(self, _r: str = "") -> None:
                pass

            def clear_speculative_utt(self, _uid: int) -> None:
                pass

        td = TurnDecider(decide_fn=lambda _p, _a: ("ACT_NOW", 0.96, Usage("fake", 10, 0, 0, 0.0)))
        d = Daemon(eng, voice, _RecBrain(), SpendMeter(5.0), tmp_path, turn_decider=td)  # type: ignore[arg-type]
        d.muted = False
        d.turn_debounce_ms = 5
        voice.open_utts.add(9)

        u = Utterance(9)
        u.interim = "Toggle full-screen"
        d._partial(u)
        for _ in range(50):
            if heard:
                break
            await asyncio.sleep(0.01)
        assert heard == ["Toggle full-screen"]

        u.finals = ["Toggle fullscreen."]
        u.interim = ""
        voice.open_utts.discard(9)
        d._final(u)
        assert heard == ["Toggle full-screen"]  # deduplicated cleanly; no second dispatch

    asyncio.run(go())


def test_tab_try_begin_returns_false_after_close_with_zero_leak() -> None:
    from popoff.brain.spend import open_tab

    spend = SpendMeter(5.0)
    tab = open_tab(spend, 0.002, "spec-claude-haiku-5-5")
    assert spend._reserved == pytest.approx(0.002)
    tab.close()
    assert spend._reserved == 0.0
    assert spend.spent == 0.0
    # Worker thread arriving after cancel/close MUST NOT begin or leak reservations
    assert tab.try_begin() is False
    assert spend._reserved == 0.0
    assert spend.spent == 0.0


# ── 4. Incomplete-partial speculation skip + accurate cancelled spend settlement ──


def test_daemon_skips_speculation_on_incomplete_partials_and_cancels_stale_timer(tmp_path: Path) -> None:
    async def go() -> None:
        eng = FakeEngine(EpochClock())
        stt = _DaemonFakeStt()
        voice = VoicePipeline(PcmSource(b""), LoudnessGate(), stt)  # type: ignore[arg-type]
        started_specs: list[str] = []

        class _SpyBrain:
            phase = "idle"
            busy = False
            confirming = False
            speculative_planning = True
            desk = _SpecDesk()
            on_phase = None
            on_budget = None
            on_resume_takeover = None
            hold_fn = None
            side_chatter_fn = None
            on_say = None

            def start_speculate(self, text: str, *, utt_id: int | None = None) -> None:
                started_specs.append(text)

            def cancel(self, _r: str = "") -> None:
                pass

            def cancel_speculative(self, _r: str = "") -> None:
                pass

            def clear_speculative_utt(self, _uid: int) -> None:
                pass

        d = Daemon(eng, voice, _SpyBrain(), SpendMeter(5.0), tmp_path)  # type: ignore[arg-type]
        d.muted = False
        d.speculate_debounce_ms = 25
        voice.open_utts.add(1)

        # Trivially incomplete partials ("on my", "to the", "and") MUST NOT schedule speculation
        for incomplete in (
            "Open a second Chrome window on",
            "Open a second Chrome window on my",
            "Switch to the",
            "Click Save and",
        ):
            u = Utterance(1)
            u.interim = incomplete
            d._partial(u)
            assert 1 not in d._spec_sched_tasks
        await asyncio.sleep(0.05)
        assert started_specs == []

        # A complete partial schedules a timer, then an incomplete continuation cancels that stale timer
        u1 = Utterance(1)
        u1.interim = "Open a second Chrome window"
        d._partial(u1)
        assert 1 in d._spec_sched_tasks
        u2 = Utterance(1)
        u2.interim = "Open a second Chrome window on"
        d._partial(u2)
        assert 1 not in d._spec_sched_tasks
        await asyncio.sleep(0.05)
        assert started_specs == []

        # Complete final partial schedules and runs normally with ZERO added latency
        u3 = Utterance(1)
        u3.interim = "Open a second Chrome window on my big monitor."
        d._partial(u3)
        await asyncio.sleep(0.06)
        assert started_specs == ["Open a second Chrome window on my big monitor."]

    asyncio.run(go())


def test_cancelled_speculation_settles_zero_before_llm_and_actual_usd_inflight() -> None:
    async def go() -> None:
        # Case A: cancelled BEFORE llm.plan starts (e.g. during perceive) -> $0.0 spent, 0 leaked reservation
        perceive_started = asyncio.Event()
        perceive_gate = asyncio.Event()

        class _SlowPerceiveDesk(_SpecDesk):
            async def perceive(self, _need: Any, *, read_only: bool = False) -> Any:
                perceive_started.set()
                await perceive_gate.wait()
                return await super().perceive(_need, read_only=read_only)

        spend_a = SpendMeter(5.0)
        llm_a = _CountingFakeLLM([Plan(steps=(), say="", done=True)], usd=0.00015)
        brain_a = VoiceBrain(_SlowPerceiveDesk(), llm_a, EventBus(), spend_a, fast_lane=False)  # type: ignore[arg-type]
        task_a = brain_a.start_speculate("Open Chrome on my big monitor", utt_id=1)
        assert task_a is not None
        await perceive_started.wait()
        brain_a.cancel_speculative("new_partial")
        with pytest.raises(asyncio.CancelledError):
            await task_a
        assert llm_a.calls == []
        assert spend_a.spent == 0.0
        assert spend_a._reserved == 0.0
        assert spend_a.remaining == pytest.approx(5.0)

        # Case B: cancelled WHILE llm.plan is in flight -> settles ACTUAL usage.usd (not worst_usd!), 0 leaked reservation
        llm_entered = threading.Event()
        llm_release = threading.Event()
        actual_usd = 0.00015

        class _InflightLLM:
            def __init__(self) -> None:
                self.calls = 0

            def plan(self, model: Any, _prompt: str, _imgs: Any = None) -> tuple[Plan, Usage]:
                self.calls += 1
                llm_entered.set()
                llm_release.wait(timeout=3.0)
                return (
                    Plan(steps=(Step("scroll", amount=5),), say="", done=True),
                    Usage(model=model.id, in_tok=500, out_tok=30, cached_tok=400, usd=actual_usd),
                )

        spend_b = SpendMeter(5.0)
        llm_b = _InflightLLM()
        brain_b = VoiceBrain(_SpecDesk(), llm_b, EventBus(), spend_b, fast_lane=False)  # type: ignore[arg-type]
        task_b = brain_b.start_speculate("Scroll up to the top of the page", utt_id=2)
        assert task_b is not None
        while not llm_entered.is_set():
            await asyncio.sleep(0.01)

        # Cancel while llm.plan is mid-flight!
        brain_b.cancel_speculative("text_changed")
        with pytest.raises(asyncio.CancelledError):
            await task_b
        # While worker thread is still running, spent is NOT inflated to worst_usd and cap remains protected
        assert spend_b.spent == 0.0
        assert spend_b._reserved > 0.0

        # Let worker thread complete: settles exact actual_usd and releases reservation!
        llm_release.set()
        for _ in range(100):
            if spend_b._reserved == 0.0:
                break
            await asyncio.sleep(0.01)
        assert spend_b.spent == pytest.approx(actual_usd)
        assert spend_b._reserved == 0.0
        assert spend_b.remaining == pytest.approx(5.0 - actual_usd)

        # Case C: cancelled while in-flight and llm.plan raises unbilled ProviderError -> $0.0, 0 leaked reservation
        err_entered = threading.Event()
        err_release = threading.Event()

        class _ErrLLM:
            def plan(self, _model: Any, _prompt: str, _imgs: Any = None) -> tuple[Plan, Usage]:
                err_entered.set()
                err_release.wait(timeout=3.0)
                raise ProviderError("connection reset", billed=False)

        spend_c = SpendMeter(5.0)
        brain_c = VoiceBrain(_SpecDesk(), _ErrLLM(), EventBus(), spend_c, fast_lane=False)  # type: ignore[arg-type]
        task_c = brain_c.start_speculate("Scroll up to the top of the page", utt_id=3)
        assert task_c is not None
        while not err_entered.is_set():
            await asyncio.sleep(0.01)
        brain_c.cancel_speculative("mute")
        with pytest.raises(asyncio.CancelledError):
            await task_c
        err_release.set()
        for _ in range(100):
            if spend_c._reserved == 0.0:
                break
            await asyncio.sleep(0.01)
        assert spend_c.spent == 0.0
        assert spend_c._reserved == 0.0

    asyncio.run(go())


# ── 5. Honest first_action_ms origin (u.last_voiced_at advances past first partial) ──


def test_pipeline_updates_last_voiced_at_past_first_partial_for_honest_first_action_ms(tmp_path: Path) -> None:
    """Reproduces trace Turn 1: VoicePipeline._partial previously froze u.last_voiced_at on the
    very first partial (~789 ms after onset), causing Turn 1 to report 3005.5 ms instead of ~1400 ms."""
    async def go() -> None:
        stt = FakeStt()
        gate = LoudnessGate(GateConfig(threshold_db=-48.0, hangover_ms=100, attack_frames=2, adaptive=False))
        finals: list[Utterance] = []
        vp = VoicePipeline(PcmSource(b""), gate, stt, on_final=finals.append)  # type: ignore[arg-type]

        # 1) Speech starts (first loud burst)
        vp.feed(tone(80, -20.0))
        u = Utterance(1)
        u.interim = "Open"
        stt.on_partial(u)  # type: ignore[misc]
        first_partial_lv = u.last_voiced_at
        assert first_partial_lv is not None

        # 2) User keeps speaking for ~200 ms -> gate.last_voiced_at advances!
        await asyncio.sleep(0.20)
        vp.feed(tone(60, -20.0))
        u.interim = "Open a second Chrome window on my big monitor."
        stt.on_partial(u)  # type: ignore[misc]
        assert u.last_voiced_at is not None
        assert (u.last_voiced_at - first_partial_lv) >= 0.15

        # 3) Speech ends (silence hangover closes gate)
        await asyncio.sleep(0.05)
        vp.feed(quiet(140))
        true_last_voiced = gate.last_summary["last_voiced_at"]
        assert true_last_voiced is not None
        assert (true_last_voiced - first_partial_lv) >= 0.15

        # 4) Final transcript lands: u.last_voiced_at MUST equal true_last_voiced, NOT first_partial_lv!
        u.finals = ["Open a second Chrome window on my big monitor."]
        u.interim = ""
        u.ended = time.monotonic()
        stt.on_final(u)  # type: ignore[misc]
        assert len(finals) == 1
        assert finals[0].last_voiced_at == true_last_voiced

        # 5) End-to-end with Daemon + VoiceBrain: first_action_ms measures from true_last_voiced!
        eng = FakeEngine(EpochClock())

        class _FastActionDesk(_SpecDesk):
            async def scroll(self, amount: int, epoch: int, target: str = "", bill: Any = None) -> Outcome:
                return Outcome(True, "scrolled", acted=True)

        llm = _CountingFakeLLM([Plan(steps=(Step("scroll", amount=-30),), say="", done=True)], usd=0.0002)
        brain = VoiceBrain(_FastActionDesk(), llm, eng.bus, SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        d = Daemon(eng, vp, brain, SpendMeter(5.0), tmp_path)
        d.muted = False
        d._final(finals[0])
        await brain.drain()
        assert len(brain.metrics) == 1
        fa_ms = brain.metrics[0].first_action_ms
        assert fa_ms is not None
        # Should be measured from true_last_voiced (~50-120 ms ago), NOT first_partial_lv (>250 ms ago)!
        elapsed_from_first = (time.monotonic() - first_partial_lv) * 1000
        assert fa_ms < elapsed_from_first - 100.0

    asyncio.run(go())
