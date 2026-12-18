"""Confirm chime: a soft cue when a Confirm prompt opens; silent in tests / nested sessions.

``pw-play`` is the process boundary: it is replaced by a recording ``spawn`` so no test ever plays audio.
"""
from __future__ import annotations

import array
import asyncio
import math
import wave
from pathlib import Path
from typing import Any

from popoff.core.control import send
from popoff.core.session import Session
from popoff.daemon import TTS_ECHO_BOOST_DB
from popoff.voice.chime import ASSET, ConfirmChime

from .test_brain import REPLY, until
from .test_daemon_hud import _utt, make_daemon


class _Spawned:
    def __init__(self) -> None:
        self.argv: list[tuple[str, ...]] = []

    async def __call__(self, argv: tuple[str, ...], _env: Any) -> Any:
        self.argv.append(argv)

        class _P:
            async def wait(self) -> int:
                return 0
        return _P()


def _chime(spawned: _Spawned, player: str | None = "/usr/bin/pw-play") -> ConfirmChime:
    return ConfirmChime(spawn=spawned, which=lambda _name: player)


def test_confirm_prompt_plays_the_chime_once_and_boosts_the_gate(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, _desk, _src, _stt = make_daemon(tmp_path, [REPLY])
        spawned = _Spawned()
        d.chime = _chime(spawned)
        await d.start()
        try:
            assert d._tts_threshold_boost() == 0.0
            await send(tmp_path, "toggle")  # unmute: finals are only heard while listening
            d._final(_utt("reply sounds good to Sam"))  # plans a destructive Send -> Confirm prompt
            await until(lambda: eng.state == "confirm")
            await until(lambda: bool(spawned.argv))
            assert spawned.argv == [("/usr/bin/pw-play", "--media-role", "Notification", "--volume", "0.8",
                                     str(ASSET))]
            assert d._tts_threshold_boost() == TTS_ECHO_BOOST_DB  # its own cue never opens an STT turn
            assert d.brain.answer(False)
            await d.brain.drain()
            assert len(spawned.argv) == 1  # one cue per prompt, none for thinking/acting/idle
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_chime_only_for_the_real_desktop_and_ignored_without_pw_play(tmp_path: Path) -> None:
    assert make_daemon(tmp_path)[0].chime is None  # unit-test daemons never get one
    nested = Session({"WAYLAND_DISPLAY": "wayland-9", "XDG_RUNTIME_DIR": "/tmp/nested"}, False, "nested")
    assert ConfirmChime.for_session(nested) is None
    host = Session({"WAYLAND_DISPLAY": "wayland-1", "XDG_RUNTIME_DIR": "/run/user/1000",
                    "HYPRLAND_INSTANCE_SIGNATURE": "sig"}, True, "host")
    assert isinstance(ConfirmChime.for_session(host), ConfirmChime)

    async def go() -> None:
        spawned = _Spawned()
        assert _chime(spawned, player=None).play() is False  # no pw-play: quietly skipped
        await asyncio.sleep(0)
        assert spawned.argv == []

    asyncio.run(go())


def test_confirm_wav_is_short_soft_and_click_free() -> None:
    with wave.open(str(ASSET), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth()) == (1, 2)
        secs = w.getnframes() / w.getframerate()
        pcm = array.array("h", w.readframes(w.getnframes()))
    assert 0.18 <= secs <= 0.25
    peak_db = 20 * math.log10(max(abs(s) for s in pcm) / 32768)
    assert -18.0 <= peak_db <= -10.0  # audible, never startling or clipping
    assert abs(pcm[0]) < 50 and abs(pcm[-1]) < 50  # smooth attack / release


class _StuckProc:
    def __init__(self) -> None:
        self.killed = False
        self._done = asyncio.Event()

    def kill(self) -> None:
        self.killed = True
        self._done.set()

    async def wait(self) -> int:
        await self._done.wait()
        return -9


def test_a_stuck_or_shutdown_pw_play_is_killed_and_reaped(tmp_path: Path) -> None:
    async def go() -> None:
        procs: list[_StuckProc] = []

        async def spawn(_argv: tuple[str, ...], _env: Any) -> Any:
            procs.append(_StuckProc())
            return procs[-1]

        chime = ConfirmChime(spawn=spawn, which=lambda _n: "/usr/bin/pw-play")
        chime.max_play_s = 0.05
        assert chime.play()
        await until(lambda: bool(procs) and procs[0].killed)  # timed out: killed, not orphaned
        await until(lambda: not chime._tasks)

        # daemon shutdown stops a cue that is still playing
        d, *_ = make_daemon(tmp_path)
        chime.max_play_s = 30.0
        d.chime = chime
        await d.start()
        assert chime.play()
        await until(lambda: len(procs) == 2)
        await d.shutdown()
        assert procs[1].killed and not chime._tasks

    asyncio.run(go())
