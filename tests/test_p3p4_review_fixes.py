"""Regressions for the independent review of 962a0c1: stop words vs dictation / a playing spoken reply, dictation
after a human takeover pause, detached screen-recording stop (covered in test_p4), "go up" / bare "resume" not
hijacked by Tier 0, monitor-local arrow tails, and TTS billed only for audio that actually arrived.

Faked boundaries only (desktop, Anthropic transport, STT socket, OpenAI speech stream, pw-play); the real
VoicePipeline routes the stop words."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from popoff.actuate.actuator import Paused
from popoff.brain.spend import SpendMeter
from popoff.core.types import GPoint, GRect
from popoff.tier0.router import Tier0Router
from popoff.voice.stt import Utterance
from popoff.voice.tts import CloudTts

from .test_brain import Keys, kinds, plan, until
from .test_daemon_hud import EngineBackedDesk, _utt, make_daemon
from .test_omarchy_controls import HOST
from .test_p3_brain_hud_tts import FakeSpeech, HighlightDesk, daemon_with_hud, make_tts, mk, s

DP3 = GRect(0, 600, 5120, 1440)  # main monitor starts at y=600
DP2 = GRect(5120, 0, 1440, 2560)  # portrait, starts at x=5120


def utt(text: str, uid: int = 7) -> Utterance:
    u = Utterance(uid)
    u.finals = [text]
    return u


# ── 1. stop words: dictation and a playing reply ──
def test_stop_ends_dictation_through_the_real_pipeline_and_is_never_typed(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, stt = make_daemon(tmp_path, [])
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            d._final(_utt("dear Sam"))
            await until(lambda: len(desk.calls) == 1)
            u = utt("stop", 11)
            d.voice._partial(u)  # live partial "stop" waits for final so "stop by the store" isn't hijacked mid-sentence
            assert d.dictating
            d.voice._final(u)  # standalone final "stop" exits dictation and is swallowed (neither typed nor planned)
            assert not d.dictating
            await asyncio.sleep(0.05)
            assert desk.calls == [("type", "Dear Sam")]
            assert d.brain.llm.t.payloads == []  # type: ignore[attr-defined]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_soft_stop_words_are_dictated_like_any_other_word(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, stt = make_daemon(tmp_path, [])
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            for i, word in enumerate(("Wait.", "No.")):
                u = utt(word, 20 + i)
                d.voice._partial(u)
                d.voice._final(u)
                await until(lambda n=i: len(desk.calls) == n + 1)
            assert d.dictating and desk.calls == [("type", "Wait."), ("type", " No.")]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_stop_over_a_playing_reply_cancels_it_and_never_reaches_the_planner(tmp_path: Path) -> None:
    async def go() -> None:
        speech = FakeSpeech(hold=True)
        tts = make_tts(speech)
        d, eng, desk, src, hud = daemon_with_hud(tmp_path, [plan(say="Here is a long answer.")], tts=tts)
        await d.start()
        try:
            await d.unmute()
            tts.set_enabled(True)
            d._final(_utt("explain it"))
            await d.brain.drain()
            await until(lambda: tts.speaking and speech.procs and speech.procs[-1].data)
            assert d.active()  # a reply still playing is interruptible activity
            d.voice._final(utt("stop", 31))  # endpointed straight to a final (no partial seen)
            await asyncio.sleep(0.05)
            assert not tts.speaking and speech.procs[-1].killed
            assert len(d.brain.llm.t.payloads) == 1  # type: ignore[attr-defined]  # "stop" was not a new turn
        finally:
            await d.shutdown()
    asyncio.run(go())


# ── 2. dictation after a human takeover pause ──
class PausableDesk(EngineBackedDesk):
    """Typing refuses while the engine's actuator is paused, like the real Actuator (Paused)."""

    async def type_text(self, text: str, epoch: int, mode: str = "insert") -> Any:
        if self.engine.actuator.paused:
            raise Paused("paused: resume required")
        return await super().type_text(text, epoch, mode)


def _pausable(tmp: Path):  # noqa: ANN202
    d, eng, desk, src, stt = make_daemon(tmp, [plan(say="Sure.")])
    pd = PausableDesk(eng)
    d.brain.desk = pd
    return d, eng, pd


def test_dictation_resumes_from_a_takeover_pause_instead_of_dropping_text(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk = _pausable(tmp_path)
        await d.start()
        try:
            await d.unmute()
            eng.pause("human clicked into the field")
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            assert not eng.actuator.paused
            eng.pause("clicked again to move the caret")
            d._final(_utt("hello there"))
            await until(lambda: len(desk.calls) == 1)
            assert desk.calls == [("type", "Hello there")] and not eng.actuator.paused
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_a_chunk_cut_by_a_takeover_is_reported_not_silently_dropped(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk = _pausable(tmp_path)
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating)
            eng.pause("grab")
            await d._dictate("lost words")  # paused between the resume and the type (a race)
            assert desk.calls == []
            assert any("say that again" in e["text"] for e in kinds(eng.bus, "say"))
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_bare_resume_unpauses_without_media_or_planner_but_continue_unpaused_is_a_command(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk = _pausable(tmp_path)
        await d.start()
        try:
            await d.unmute()
            eng.pause("takeover")
            d._final(_utt("resume"))
            await until(lambda: not eng.actuator.paused)
            await asyncio.sleep(0.05)
            assert desk.calls == [] and d.brain.llm.t.payloads == []  # type: ignore[attr-defined]
            d._final(_utt("continue"))  # nothing paused: an ordinary command for the planner
            await d.brain.drain()
            assert len(d.brain.llm.t.payloads) == 1  # type: ignore[attr-defined]
        finally:
            await d.shutdown()
    asyncio.run(go())


# ── 4. Tier 0 must not hijack in-app navigation / bare "resume" ──
def test_go_direction_and_bare_resume_are_not_tier0_os_commands() -> None:
    r = Tier0Router(HOST, None, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    for phrase in ("go up", "go down", "go left", "go right", "focus left", "resume"):
        fp = r.match_direct(phrase, 1)
        assert fp is None or fp.name not in ("window_action", "media"), (phrase, fp)
    for phrase, d in (("focus the window on the left", "left"), ("go to the right window", "right"),
                      ("switch to the pane above", "up")):
        fp = r.match_direct(phrase, 1)
        assert fp is not None and fp.args == {"action": "focus", "direction": d}, phrase
    for phrase in ("resume the music", "resume playback", "play"):
        fp = r.match_direct(phrase, 1)
        assert fp is not None and fp.name == "media" and fp.args["action"] == "play", phrase


# ── 5. monitor-local arrow tails ──
def test_arrow_tail_stays_on_the_targets_monitor() -> None:
    from popoff.brain.brain import arrow_tail

    fx, fy = arrow_tail(1000, 640, DP3)  # near the top edge of DP-3 (global y=600)
    assert DP3.contains(GPoint(fx, fy)) and fy > 640
    fx, fy = arrow_tail(5160, 900, DP2)  # near the left edge of DP-2 (global x=5120)
    assert DP2.contains(GPoint(fx, fy)) and fx > 5160
    assert arrow_tail(2500, 1200, DP3) == (2280, 1040)  # room up-left: the usual tail


class MonitorDesk(HighlightDesk):
    def monitor_rect(self, p: GPoint) -> GRect | None:
        return next((m for m in (DP3, DP2) if m.contains(p)), None)


def test_brain_arrow_annotation_uses_the_monitor_bounds() -> None:
    async def go() -> None:
        desk = MonitorDesk()
        desk.rects["the Save button"] = GRect(960, 610, 80, 30)  # top strip of DP-3
        b, desk, t, bus = mk([plan(s("annotate", kind="arrow", target="the Save button", text="Save"))], desk=desk)
        await b.hear("point an arrow at save")
        add = kinds(bus, "overlay_add")[0]
        assert add["kind"] == "arrow" and add["to_pt"] == [1000, 625]
        assert DP3.contains(GPoint(*add["from_pt"])) and add["from_pt"][1] > 625
    asyncio.run(go())


# ── 6. TTS billing ──
def test_tts_bills_only_audio_that_arrived() -> None:
    async def go() -> None:
        spend = SpendMeter(1.0)

        async def http_error(text: str):  # noqa: ANN202
            raise RuntimeError("HTTP 401 from OpenAI TTS")
            yield b""  # pragma: no cover

        spawned: list[Any] = []

        async def spawn(argv: Any) -> Any:
            spawned.append(argv)
            raise AssertionError("no player for a failed request")

        class _OpenAIKeys:
            def get(self, provider: str) -> Any:
                from popoff.models.creds import Secret
                return Secret("sk-proj-test-0000000000000000", "test") if provider == "openai" else None

        tts = CloudTts(_OpenAIKeys(), fetch=http_error, spawn=spawn, on_usage=lambda usd: spend.charge(usd, "tts"))  # type: ignore[arg-type]
        tts.set_enabled(True)
        await tts.speak("hello there")  # type: ignore[misc]
        assert "401" in tts.last_error and spend.spent == 0 and spawned == []

        gate = asyncio.Event()

        async def slow(text: str):  # noqa: ANN202
            await gate.wait()
            yield b"\x00\x01" * 10

        tts2 = CloudTts(_OpenAIKeys(), fetch=slow, spawn=spawn, on_usage=lambda usd: spend.charge(usd, "tts"))  # type: ignore[arg-type]
        tts2.set_enabled(True)
        tts2.speak("cut off before any audio")
        await asyncio.sleep(0.01)
        assert tts2.cancel("barge-in") and spend.spent == 0 and spawned == []
    asyncio.run(go())


def test_verbal_sleep_neither_speaks_nor_bills(tmp_path: Path) -> None:
    async def go() -> None:
        speech = FakeSpeech()
        tts = make_tts(speech)
        d, eng, desk, src, hud = daemon_with_hud(tmp_path, [], tts=tts)
        tts.on_usage = d._tts_usage
        await d.start()
        try:
            await d.unmute()
            tts.set_enabled(True)
            d._final(_utt("go to sleep"))
            await until(lambda: d.muted)
            await asyncio.sleep(0.02)
            assert "Going to sleep" not in speech.texts and "tts" not in d.spend.by_source
            assert any(e["text"] == "Going to sleep" for e in kinds(eng.bus, "say"))  # still shown on the HUD
        finally:
            await d.shutdown()
    asyncio.run(go())

