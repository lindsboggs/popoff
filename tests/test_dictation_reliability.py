"""Wave 1A / Parity Audit #6: Continuous Dictation Mode reliability regressions.

Covers all five required fixes:
1. Safe "new line" / "new paragraph" in instant-chat apps (Shift+Enter) and terminals (never bare Enter),
   while keeping normal editors intact.
2. No mid-sentence partial "stop" / "cancel" hijack while dictating, while standalone stop-dictation phrases
   still exit cleanly.
3. HUD Stop button armed/clickable while dictating + explicit "dictating" badge, accent, and CSS styling.
4. Spoken punctuation deduplication against Gemini Live auto-punctuation (intra- and cross-chunk) +
   standalone "scratch that" / "undo that" / "delete that".
5. 30 s+ continuous speech never poisons LoudnessGate.noise_floor (while stationary ambient hum still adapts).
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate import keys as K
from popoff.brain.brain import DeskContext, Outcome, Win
from popoff.brain.commands import Dictation, dictation_newline_mode, is_dictation_scratch
from popoff.core.epoch import EpochClock
from popoff.core.types import Key, TypeText
from popoff.hud.model import BADGES, HudModel
from popoff.voice.gate import GateConfig, LoudnessGate
from popoff.voice.stt import Utterance

from .test_brain import FakeDesk, kinds, plan, until
from .test_daemon_hud import _utt, make_daemon
from .test_voice import tone

DOCS = DeskContext(Win("google-chrome", "Docs - Report", "1", "0x2"), "DP-3")
DISCORD = DeskContext(Win("discord", "#general - Discord", "1", "0x3"), "DP-3")
SLACK = DeskContext(Win("slack", "Slack | #ops", "1", "0x4"), "DP-3")
T3_CODE = DeskContext(Win("com.t3tools.T3Code", "PopOff / Workspace", "1", "0x5"), "DP-2")
FOOT = DeskContext(Win("foot", "~/projects", "1", "0x6"), "DP-3")
GHOSTTY = DeskContext(Win("com.mitchellh.ghostty", "~/projects", "1", "0x7"), "DP-3")
OBSIDIAN = DeskContext(Win("obsidian", "Claude notes - Obsidian", "1", "0x8"), "DP-3")


def _feed_dbs(g: LoudnessGate, dbs: list[float]) -> list[tuple[str, Any]]:
    cache: dict[float, bytes] = {}
    out: list[tuple[str, Any]] = []
    for db in dbs:
        f = cache.get(db)
        if f is None:
            f = cache[db] = tone(20, db)
        out.extend(g.push(f))
    return out


class RepeatDesk(FakeDesk):
    """FakeDesk subclass exposing ``repeat`` on ``key()`` like real ``EngineDesk``."""

    async def key(self, keys: list[str], epoch: int, repeat: int = 1, hold_ms: int = 0) -> Outcome:
        return await self._emit(epoch, ("key", "+".join(keys), repeat))


# ── 1. Safe "new line" / "new paragraph" in dictation ──

def test_dictation_newline_mode_classification() -> None:
    # Instant-chat / Enter-to-send composers -> shift_enter
    for app, title in (
        ("discord", "#general - Discord"),
        ("vesktop", "#dev - Vesktop"),
        ("legcord", "Discord"),
        ("slack", "Slack | #ops"),
        ("com.t3tools.T3Code", "PopOff / Workspace"),
        ("T3 Code", "PopOff"),
        ("com.anthropic.Claude", "Claude"),
        ("google-chrome", "Discord | #general - Google Chrome"),
        ("google-chrome", "Slack - Acme - Google Chrome"),
        ("google-chrome", "ChatGPT - Google Chrome"),
        ("google-chrome", "Claude - Google Chrome"),
        ("google-chrome", "New chat - Claude"),
        ("google-chrome", "New chat - Claude - Google Chrome"),
        ("google-chrome", "Google Gemini"),
        ("google-chrome", "Google Gemini - Google Chrome"),
        ("google-chrome", "Rust async - Perplexity - Google Chrome"),
        ("google-chrome", "Chat - Google Chat"),
        ("google-chrome", "Messages for web - Google Chrome"),
        ("google-chrome", "Chats • Instagram"),
        ("google-chrome", "Instagram • Chats - Google Chrome"),
        ("google-chrome", "T3 Code - Google Chrome"),
        ("chrome-claude.ai__-Default", "New chat - Claude"),
    ):
        assert dictation_newline_mode(app, title) == "shift_enter", (app, title)

    # Terminals -> block (never fire bare Enter or Shift+Enter)
    for app, title in (
        ("foot", "~/projects"),
        ("com.mitchellh.ghostty", "~/projects"),
        ("kitty", "bash"),
        ("alacritty", "zsh"),
        ("org.wezfurlong.wezterm", "tmux"),
    ):
        assert dictation_newline_mode(app, title) == "block", (app, title)

    # Normal editors / documents / email -> enter
    for app, title in (
        ("google-chrome", "Docs - Report"),
        ("google-chrome", "Claude notes - Google Docs - Google Chrome"),
        ("chrome-docs.google.com__-Default", "Claude notes - Google Docs"),
        ("libreoffice-writer", "Untitled 1 - LibreOffice Writer"),
        ("code", "t3code.py - Visual Studio Code"),
        ("obsidian", "Claude notes - Obsidian"),
        ("thunderbird", "Write: Project update"),
        ("google-chrome", "Inbox - Gmail - Google Chrome"),
        ("", ""),
    ):
        assert dictation_newline_mode(app, title) == "enter", (app, title)


@pytest.mark.parametrize("ctx", [DISCORD, SLACK, T3_CODE], ids=["discord", "slack", "t3code"])
def test_dictation_newlines_in_chat_apps_use_shift_enter_never_raw_enter(tmp_path: Path, ctx: DeskContext) -> None:
    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [])
        desk.ctx = ctx
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            d._final(_utt("hello new line world"))
            await until(lambda: len(desk.calls) == 3)
            assert desk.calls == [("type", "Hello"), ("key", "shift+enter"), ("type", "World")]
            d._final(_utt("new paragraph next item period"))
            await until(lambda: len(desk.calls) == 6)
            assert desk.calls[3:] == [("key", "shift+enter"), ("key", "shift+enter"), ("type", "Next item.")]
            assert not any(kind == "type" and "\n" in str(val) for kind, val in desk.calls)
            assert not any(kind == "key" and val == "enter" for kind, val in desk.calls)
        finally:
            await d.shutdown()
    asyncio.run(go())


@pytest.mark.parametrize("ctx", [FOOT, GHOSTTY], ids=["foot", "ghostty"])
def test_dictation_newlines_in_terminal_never_fire_enter(tmp_path: Path, ctx: DeskContext) -> None:
    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [])
        desk.ctx = ctx
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            # Standalone "new line" must never fire Enter/Shift+Enter
            d._final(_utt("new line"))
            await until(lambda: any("terminal" in e.get("text", "").lower() for e in kinds(eng.bus, "say")))
            assert desk.calls == []
            # Inline "new line" strips the newline safely without executing the first part
            d._final(_utt("echo hi new line echo bye"))
            await until(lambda: len(desk.calls) == 1)
            assert desk.calls == [("type", "Echo hi Echo bye")]
            assert not any(kind == "type" and "\n" in str(val) for kind, val in desk.calls)
            assert not any(kind == "key" for kind, _ in desk.calls)
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_dictation_newlines_in_normal_editor_insert_literal_newline(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [])
        desk.ctx = OBSIDIAN
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            d._final(_utt("hello new line world"))
            await until(lambda: len(desk.calls) == 1)
            assert desk.calls == [("type", "Hello\nWorld")]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_dictate_skips_desk_context_when_chunk_has_no_newline(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [])
        desk.ctx = DISCORD
        ctx_calls = 0
        orig_ctx = desk.context

        def _counting_ctx() -> DeskContext:
            nonlocal ctx_calls
            ctx_calls += 1
            return orig_ctx()

        desk.context = _counting_ctx  # type: ignore[method-assign]
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            d._final(_utt("hello there"))
            await until(lambda: len(desk.calls) == 1)
            d._final(_utt("just plain prose"))
            await until(lambda: len(desk.calls) == 2)
            assert ctx_calls == 0  # no Hyprland IPC when chunk contains no newline
            d._final(_utt("new line second line"))
            await until(lambda: len(desk.calls) == 4)
            assert ctx_calls == 1  # queried once when a newline actually needs routing
            assert desk.calls[2:] == [("key", "shift+enter"), ("type", "Second line")]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_shift_enter_actuator_holds_shift_around_enter(hypr: Any) -> None:
    rec = RecordingBackend(hypr)  # type: ignore[arg-type]
    ep = EpochClock()
    act = Actuator(rec, hypr, lambda: hypr.layout, ep)  # type: ignore[arg-type]
    act.type_text(TypeText("Hi", ep.current))
    act.key(Key(("shift", "enter"), ep.current))
    key_events = [(code, pressed) for kind, code, pressed in rec.log if kind == "key"]
    enter_idx = key_events.index((K.code("enter"), True))
    # Shift must be held down immediately before KEY_ENTER is pressed and released after it
    assert key_events[enter_idx - 1] == (K.KEY_LEFTSHIFT, True)
    assert key_events[enter_idx + 1] == (K.code("enter"), False)
    assert key_events[enter_idx + 2] == (K.KEY_LEFTSHIFT, False)


# ── 2. No mid-sentence partial "stop" / "cancel" hijack ──

def test_partial_stop_and_cancel_inside_sentences_are_dictated_not_hijacked(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [])
        desk.ctx = DOCS
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)

            # 1) "cancel the subscription" streams partial "cancel" first -> must NOT abort or dispatch to brain!
            u1 = Utterance(101)
            u1.interim = "cancel"
            d.voice._partial(u1)
            assert d.dictating
            u1.interim = "cancel the"
            d.voice._partial(u1)
            assert d.dictating
            u1.finals, u1.interim = ["cancel the subscription"], ""
            d.voice._final(u1)
            await until(lambda: len(desk.calls) == 1)
            assert d.dictating and desk.calls[-1] == ("type", "Cancel the subscription")

            # 2) "stop by the store" streams partial "stop" first -> must NOT abort or dispatch to brain!
            u2 = Utterance(102)
            u2.interim = "stop"
            d.voice._partial(u2)
            assert d.dictating
            u2.finals, u2.interim = ["stop by the store"], ""
            d.voice._final(u2)
            await until(lambda: len(desk.calls) == 2)
            assert d.dictating and desk.calls[-1] == ("type", " stop by the store")

            # 3) "we should stop by the store" -> dictated cleanly
            u3 = Utterance(103)
            u3.interim = "we should stop"
            d.voice._partial(u3)
            u3.finals, u3.interim = ["we should stop by the store"], ""
            d.voice._final(u3)
            await until(lambda: len(desk.calls) == 3)
            assert d.dictating and desk.calls[-1] == ("type", " we should stop by the store")

            # Zero planner calls throughout
            assert d.brain.llm.t.payloads == []  # type: ignore[attr-defined]

            # 4) Standalone "stop" final still exits dictation cleanly without typing or planning
            u4 = Utterance(104)
            u4.interim = "stop"
            d.voice._partial(u4)
            assert d.dictating
            u4.finals, u4.interim = ["Stop."], ""
            d.voice._final(u4)
            assert not d.dictating
            await asyncio.sleep(0.05)
            assert len(desk.calls) == 3 and d.brain.llm.t.payloads == []  # type: ignore[attr-defined]

            # 5) Re-enter dictation; standalone "stop dictating" exits cleanly on final
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            u5 = Utterance(105)
            u5.interim = "stop"
            d.voice._partial(u5)
            assert d.dictating
            u5.interim = "stop dictating"
            d.voice._partial(u5)
            assert d.dictating
            u5.finals, u5.interim = ["stop dictating"], ""
            d.voice._final(u5)
            await until(lambda: not d.dictating)
            assert len(desk.calls) == 3 and d.brain.llm.t.payloads == []  # type: ignore[attr-defined]

            # 6) Re-enter dictation; standalone "cancel" exits cleanly on final
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            u6 = Utterance(106)
            u6.interim = "cancel"
            d.voice._partial(u6)
            assert d.dictating
            u6.finals, u6.interim = ["Cancel."], ""
            d.voice._final(u6)
            assert not d.dictating
            await asyncio.sleep(0.05)
            assert len(desk.calls) == 3 and d.brain.llm.t.payloads == []  # type: ignore[attr-defined]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_brain_turn_outside_dictation_still_interrupts_on_live_partial(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [plan(say="Working...")], desk_delay=0.2)
        await d.start()
        try:
            await d.unmute()
            d.brain.phase = "acting"
            d.brain._task = asyncio.create_task(asyncio.sleep(1.0))  # simulates active brain turn
            u = Utterance(201)
            u.interim = "stop"
            d.voice._partial(u)
            assert d.voice.stats.interrupts == 1
        finally:
            await d.shutdown()
    asyncio.run(go())


# ── 3. HUD Stop button & "dictating" state styling ──

def test_hud_model_dictating_badge_stop_button_and_action_clear() -> None:
    assert BADGES["dictating"] == "Dictating"
    m = HudModel()
    m.apply({"kind": "state", "data": {"state": "acting"}}, now=1.0)
    m.apply({"kind": "action", "data": {"phrase": "Clicking Save"}}, now=1.0)
    m.apply({"kind": "state", "data": {"state": "dictating"}}, now=2.0)
    v = m.view(2.0)
    assert v.state == "dictating"
    assert v.badge == "Dictating"
    assert v.show_stop is True
    assert v.is_muted is False
    assert m.action == ""
    m.apply({"kind": "state", "data": {"state": "listening"}}, now=3.0)
    v2 = m.view(3.0)
    assert v2.show_stop is False and v2.badge == "Listening"


def test_hud_app_dictating_accent_and_state_css() -> None:
    pytest.importorskip("gi")
    from popoff.hud.app import ACCENT, state_css

    assert "dictating" in ACCENT
    assert ACCENT["dictating"] != ACCENT["muted"]
    assert ACCENT["dictating"] != ACCENT["listening"]
    css = state_css()
    assert ".hud-shell.st-dictating {" in css
    assert ".hud-shell.st-dictating .badge {" in css


def test_hud_stop_click_exits_dictation_cleanly(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [])
        m = HudModel()
        seen = 0

        def _sync() -> None:
            nonlocal seen
            for ev in eng.bus.history[seen:]:
                m.apply({"kind": ev.kind, "data": ev.data}, now=1.0)
            seen = len(eng.bus.history)

        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating and eng.state == "dictating")
            _sync()
            assert m.view(1.0).state == "dictating"
            assert m.view(1.0).show_stop is True

            d._hud_event({"type": "stop_clicked"})
            assert not d.dictating
            assert eng.state == "listening"
            _sync()
            v = m.view(1.0)
            assert v.state == "listening" and v.show_stop is False
            assert v.subtitle == "Dictation off"
            assert any(e.get("id") == "dictation-card" for e in kinds(eng.bus, "overlay_clear"))
        finally:
            await d.shutdown()
    asyncio.run(go())


# ── 4. Spoken punctuation dedup & "scratch that" ──

@pytest.mark.parametrize("raw,expected", [
    ("Hello. Period.", "Hello."),
    ("Hello, period.", "Hello."),
    ("hello period", "Hello."),
    ("Hello, comma, world.", "Hello, world."),
    ("Hello, comma world", "Hello, world"),
    ("How are you? Question mark.", "How are you?"),
    ("How are you, question mark?", "How are you?"),
    ("Wow! Exclamation mark.", "Wow!"),
    ("Wow, exclamation point!", "Wow!"),
    ("Note: colon, first item.", "Note: first item."),
    ("First; semicolon, second.", "First; second."),
    ("Wait... ellipsis", "Wait…"),
    ("Wait, ellipsis...", "Wait…"),
    ("Hello — dash world", "Hello — world"),
    ("Hello - dash - world", "Hello — world"),
    ("Hello, open paren (test) close paren.", "Hello, (test)"),
    ('He said, open quote "hi" close quote.', "He said, “hi”"),
])
def test_spoken_punctuation_dedup_single_chunk(raw: str, expected: str) -> None:
    d = Dictation()
    assert d.format(raw) == expected


def test_spoken_punctuation_dedup_cross_chunk_and_spacing() -> None:
    d = Dictation()
    c1 = d.format("Hello.")
    assert c1 == "Hello."
    d.commit(c1)
    # Gemini auto-ended chunk 1 with ".", then user said "period" -> no ".."
    assert d.format("period") == ""
    assert d.format("Period.") == ""
    # "period next sentence" -> drops duplicate ".", spaces & capitalizes cleanly
    c2 = d.format("period next sentence")
    assert c2 == " Next sentence"
    d.commit(c2)
    # "dash world" -> single leading space, never "  — world"
    c3 = d.format("dash world")
    assert c3 == " — world"
    d.commit(c3)
    # Cross-chunk comma dedup
    d2 = Dictation()
    d2.commit(d2.format("Hello,"))
    assert d2.format("comma") == ""
    assert d2.format("comma how are you") == " how are you"
    # Newline after period is preserved (not treated as duplicate punctuation)
    d3 = Dictation()
    d3.commit(d3.format("Hello."))
    assert d3.format("new line next") == "\nNext"

    # Cross-chunk replacement for DIFFERENT marks ("Hello." + "Question mark." -> backspace "." + "?")
    for first, second, want_text, want_tail in (
        ("Hello.", "Question mark.", "?", "Hello?"),
        ("Hello.", "Comma.", ",", "Hello,"),
        ("Hello.", "Exclamation point.", "!", "Hello!"),
        ("How are you.", "Question mark.", "?", "How are you?"),
        ("Hello.", "Comma and more", ", and more", "Hello, and more"),
        ("Hello.", "Dash wait", " — wait", "Hello — wait"),
    ):
        dx = Dictation()
        dx.commit(dx.format(first))
        edit = dx.plan(second)
        assert edit.backspaces == 1 and edit.replaced == "." and edit.text == want_text, (first, second, edit)
        dx.commit(edit.text, replaced=edit.replaced)
        assert dx.tail == want_tail
    # After replacing "." with ",", the next word stays lowercase (not sentence-capitalized)
    dc = Dictation()
    dc.commit(dc.format("Hello."))
    e_comma = dc.plan("Comma.")
    dc.commit(e_comma.text, replaced=e_comma.replaced)
    assert dc.format("world") == " world"


def test_cross_chunk_punctuation_replace_and_scratch_that_keep_exact_buffer(tmp_path: Path) -> None:
    def _replay(calls: list[tuple[str, Any]]) -> str:
        buf = ""
        for kind, val in calls:
            if kind == "type":
                buf += str(val)
            elif kind == "key" and val == "backspace":
                buf = buf[:-1]
        return buf

    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [])
        desk.ctx = DOCS
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)

            # 1) "How are you." then "Question mark." -> replaces "." with "?" (never ".?")
            d._final(_utt("How are you."))
            await until(lambda: _replay(desk.calls) == "How are you.")
            d._final(_utt("Question mark."))
            await until(lambda: _replay(desk.calls) == "How are you?")

            # 2) "scratch that" undoes the "?" and restores ".", then a 2nd "scratch that" erases "How are you."
            d._final(_utt("scratch that"))
            await until(lambda: _replay(desk.calls) == "How are you.")
            d._final(_utt("scratch that"))
            await until(lambda: _replay(desk.calls) == "")

            # 3) "Hello." then "Comma and then some" -> "Hello, and then some", then two scratches -> ""
            d._final(_utt("Hello."))
            await until(lambda: _replay(desk.calls) == "Hello.")
            d._final(_utt("Comma and then some"))
            await until(lambda: _replay(desk.calls) == "Hello, and then some")
            d._final(_utt("scratch that"))
            await until(lambda: _replay(desk.calls) == "Hello.")
            d._final(_utt("scratch that"))
            await until(lambda: _replay(desk.calls) == "")
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_scratch_that_matcher_is_standalone_only() -> None:
    for hit in ("scratch that", "Scratch that.", "undo that", "delete that", "erase that",
                "please scratch that", "okay pop off undo that", "scratch the last sentence"):
        assert is_dictation_scratch(hit), hit
    for miss in ("we should scratch that idea", "don't delete that file", "undo that change later", "scratch"):
        assert not is_dictation_scratch(miss), miss


def test_scratch_that_erases_last_chunk_restores_tail_and_batches_long_chunks(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [])
        desk.ctx = DOCS
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)

            d._final(_utt("hello"))
            await until(lambda: len(desk.calls) == 1)
            d._final(_utt("wrong words"))
            await until(lambda: len(desk.calls) == 2)
            assert desk.calls == [("type", "Hello"), ("type", " wrong words")]

            # "scratch that" erases " wrong words" (12 chars) and restores tail to "Hello"
            d._final(_utt("scratch that"))
            await until(lambda: len(desk.calls) == 2 + 12)
            assert desk.calls[2:] == [("key", "backspace")] * 12

            # Next chunk formats cleanly against restored tail "Hello"
            d._final(_utt("there"))
            await until(lambda: len(desk.calls) == 15)
            assert desk.calls[-1] == ("type", " there")

            # "undo that" erases " there" (6 chars), then "delete that" erases "Hello" (5 chars)
            d._final(_utt("undo that"))
            await until(lambda: len(desk.calls) == 15 + 6)
            d._final(_utt("delete that"))
            await until(lambda: len(desk.calls) == 21 + 5)

            # Empty stack: no backspaces, friendly notice
            n_before = len(desk.calls)
            d._final(_utt("scratch that"))
            await until(lambda: any("Nothing to scratch" in e.get("text", "") for e in kinds(eng.bus, "say")))
            assert len(desk.calls) == n_before

            # Fresh chunk after empty stack capitalizes like start of sentence
            d._final(_utt("fresh start"))
            await until(lambda: len(desk.calls) == n_before + 1)
            assert desk.calls[-1] == ("type", "Fresh start")

            # Mid-sentence "scratch that" is dictated normally, not executed as undo
            d._final(_utt("we should scratch that off the list"))
            await until(lambda: len(desk.calls) == n_before + 2)
            assert desk.calls[-1] == ("type", " we should scratch that off the list")
            assert d.brain.llm.t.payloads == []  # type: ignore[attr-defined]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_scratch_that_batches_repeat_calls_for_long_chunk(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, _, _, _ = make_daemon(tmp_path, [])
        rdesk = RepeatDesk(ctx=DOCS)
        rdesk.epoch = eng.epoch
        d.brain.desk = rdesk
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            long_text = "this is a long dictated sentence that definitely exceeds fifty characters total"
            assert len(long_text) > 50
            d._final(_utt(long_text))
            await until(lambda: len(rdesk.calls) == 1)
            d._final(_utt("scratch that"))
            await until(lambda: len(rdesk.calls) == 3)
            assert rdesk.calls[1:] == [
                ("key", "backspace", 50),
                ("key", "backspace", len(long_text) - 50),
            ]
        finally:
            await d.shutdown()
    asyncio.run(go())


# ── 5. Prevent 30 s+ continuous speech from poisoning LoudnessGate.noise_floor ──

def test_gate_30s_continuous_modulated_speech_never_poisons_noise_floor() -> None:
    g = LoudnessGate(GateConfig(threshold_db=-48.0))
    assert _feed_dbs(g, [-64.0] * 100) == []
    assert g.noise_floor == pytest.approx(-64.0, abs=0.5)

    # 35 s of continuous speech: 600 ms voiced (-28 dBFS) + 300 ms brief inter-word pauses (-58 dBFS, < 700 ms hangover)
    cycle = [-28.0] * 30 + [-58.0] * 15  # 900 ms per cycle
    speech = cycle * 40  # 36 s total -> crosses 30 s max_utterance_ms
    evs = _feed_dbs(g, speech)
    assert ("end", "max_len") in evs
    assert g.noise_floor < -60.0
    assert g.threshold == pytest.approx(-48.0)

    # Settle to silence, then verify soft speech (-40 dBFS) still opens the gate cleanly
    _feed_dbs(g, [-64.0] * 50)
    soft_evs = _feed_dbs(g, [-40.0] * 30 + [-64.0] * 50)
    assert any(k == "start" for k, _ in soft_evs)


def test_gate_30s_continuous_loud_speech_never_poisons_noise_floor() -> None:
    g = LoudnessGate(GateConfig(threshold_db=-48.0))
    assert _feed_dbs(g, [-64.0] * 100) == []
    evs = _feed_dbs(g, [-25.0] * 1750)  # 35 s continuous loud speech above max_threshold_db
    assert ("end", "max_len") in evs
    assert g.noise_floor < -60.0
    assert g.threshold == pytest.approx(-48.0)
    _feed_dbs(g, [-64.0] * 50)
    soft_evs = _feed_dbs(g, [-40.0] * 30 + [-64.0] * 50)
    assert any(k == "start" for k, _ in soft_evs)


def test_steady_hum_during_dictation_adapts_while_modulated_speech_never_poisons(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, _, _, _ = make_daemon(tmp_path, [])
        await d.start()
        try:
            g = d.voice.gate
            _feed_dbs(g, [-64.0] * 100)
            assert g.noise_floor == pytest.approx(-64.0, abs=0.5)

            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)

            # 1) 36 s of continuous modulated speech while dictating MUST NOT poison noise_floor
            cycle = [-28.0] * 30 + [-58.0] * 15
            speech_evs = _feed_dbs(g, cycle * 40)
            assert ("end", "max_len") in speech_evs
            assert g.noise_floor < -60.0

            # Settle back to quiet room, then a steady -46 dBFS hum runs for 95 s while still dictating:
            # gate must learn the hum after ONE max_len cut instead of cycling at 30 / 60 / 90 s forever!
            _feed_dbs(g, [-64.0] * 50)
            hum_evs = _feed_dbs(g, [-46.0] * 4750)  # 95 s
            assert sum(1 for k, _ in hum_evs if k == "start") == 1
            assert sum(1 for k, _ in hum_evs if k == "end") == 1
            assert g.noise_floor == pytest.approx(-46.0, abs=0.5)
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_gate_steady_hum_with_occasional_transients_still_adapts() -> None:
    g = LoudnessGate(GateConfig(threshold_db=-48.0))
    _feed_dbs(g, [-64.0] * 100)

    # 95 s of steady -46 dBFS hum with a single -30 dBFS transient (keyboard click / door knock) every 20 s
    dbs = [-46.0] * 4750
    for idx in range(500, len(dbs), 1000):  # every 20 s (1000 frames)
        dbs[idx] = -30.0
    evs = _feed_dbs(g, dbs)
    assert sum(1 for k, _ in evs if k == "start") == 1
    assert sum(1 for k, _ in evs if k == "end") == 1
    assert g.noise_floor == pytest.approx(-46.0, abs=0.5)  # median p50, unskewed by -30 dBFS clicks

    # Speech at -30 dBFS over the hum still opens the gate cleanly
    speech_evs = _feed_dbs(g, [-30.0] * 50 + [-46.0] * 50)
    assert sum(1 for k, _ in speech_evs if k == "start") == 1
