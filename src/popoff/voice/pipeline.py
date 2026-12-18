"""VoicePipeline: audio source -> loudness gate -> streaming STT, plus the instant local interrupt.

* Muted: the mic process is not running, the gate is reset, the STT socket is closed. Nothing is captured or sent.
* Listening: frames go through the gate; only gated utterances reach the STT (silence sends nothing).
* **Speech in progress** (``speaking``): from the gate's onset until that utterance's final (or a mute), the
  utterance is *open*. The brain holds a running multi-step plan between steps while any utterance is open, so
  the user speaking up mid-chain stops the clicks at once; the final then cancels, steers, or (chatter / noise)
  resumes it.
* Interrupt phrases (``stop`` / ``cancel`` / ``wait`` / ``pause`` / ``abort`` / ``hold on`` / ``hang on`` /
  ``never mind`` / ``whoa`` / ``no no``) act on *live partials*: while PopOff is doing something (``is_active()``),
  the moment an utterance's first words are one ``on_interrupt`` fires (the daemon bumps the epoch and cancels) — no
  waiting for the end-of-speech window or the final transcript. A final that is itself an interrupt is swallowed
  only while PopOff is active (or after its partial already interrupted): when idle, "Pause it." is a command and
  reaches ``on_final``. "stop the music in Spotify" always reaches ``on_final`` as a command.
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .audio import AudioSource
from .gate import LoudnessGate
from .stt import StreamingStt, Utterance

# interrupt phrases, as word tuples (multi-word first so "hold on" never reads as a lone "hold")
STOP_PHRASES: tuple[tuple[str, ...], ...] = (
    ("hold", "on"), ("hang", "on"), ("hold", "it"), ("never", "mind"), ("hold", "up"),
    ("stop",), ("cancel",), ("wait",), ("pause",), ("abort",), ("nevermind",), ("whoa",), ("halt",))
STOP_WORDS = tuple(" ".join(p) for p in STOP_PHRASES)
_WORD = re.compile(r"[a-z']+")
# filler that may precede the interrupt in a partial ("oh stop", "no no wait")
_LEAD = {"oh", "no", "nope", "hey", "okay", "ok", "uh", "um", "popoff", "pop", "off", "whoa", "wo", "woah"}
_NOS = {"no", "nope"}
# what may follow it ("pause it", "hold on a sec", "cancel that please")
_TAIL = {"that", "it", "this", "now", "please", "everything", "there", "a", "sec", "second", "minute", "moment",
         "bit", "up", "then", "no", "nope", "oh", "okay", "ok"}


def _phrase_at(words: list[str], i: int) -> tuple[str, ...] | None:
    for p in STOP_PHRASES:
        if tuple(words[i:i + len(p)]) == p:
            return p
    return None


def stop_word(text: str, final: bool = False) -> str | None:
    """The interrupt phrase if ``text`` (a partial or final transcript) *is* an interrupt, else None.

    It must lead the utterance (after optional filler) and the utterance must stay short (<= 2 words besides
    repeats), so "wait for the page to load", "pause the video" or "stop the music in Spotify" are commands, not
    interrupts — but "stop", "hold on... hold on", "wait wait wait", "no, cancel that", "never mind" and "pause it"
    are. Only no's ("no, no, no, no!") interrupt from two of them on — a lone "no" only as a whole final, since a
    partial "no" may still grow into "no, the one below it" (a steer)."""
    words = _WORD.findall(text.lower())
    i = 0
    while i < len(words) and words[i] in _LEAD and _phrase_at(words, i) is None:
        i += 1
    if i >= len(words):  # nothing but filler
        nos = sum(w in _NOS for w in words)
        return "no" if nos >= 2 or (final and nos >= 1) else None
    p = _phrase_at(words, i)
    if p is None:
        return None
    rest: list[str] = []
    j = i + len(p)
    while j < len(words):
        q = _phrase_at(words, j)
        if q is not None:
            j += len(q)
            continue
        rest.append(words[j])
        j += 1
    rest = [w for w in rest if w not in _NOS]
    if len(rest) > 2 or any(w not in _TAIL for w in rest):
        return None
    return " ".join(p)


@dataclass
class VoiceStats:
    utterances: int = 0
    frames_in: int = 0
    frames_sent: int = 0
    interrupts: int = 0


class VoicePipeline:
    def __init__(self, source: AudioSource, gate: LoudnessGate, stt: StreamingStt,
                 on_final: Callable[[Utterance], None] | None = None,
                 on_partial: Callable[[Utterance], None] | None = None,
                 on_interrupt: Callable[[str, Utterance], None] | None = None,
                 on_level: Callable[[float, bool], None] | None = None,
                 is_active: Callable[[], bool] | None = None,
                 on_gate_start: Callable[[int | None, dict[str, Any]], None] | None = None,
                 on_gate_end: Callable[[int | None, dict[str, Any]], None] | None = None,
                 on_source_error: Callable[[str], None] | None = None,
                 max_restarts: int = 2,
                 restart_delay_s: float = 0.25) -> None:
        self.source = source
        self.gate = gate
        self.stt = stt
        self.on_final = on_final
        self.on_partial = on_partial
        self.on_interrupt = on_interrupt
        self.on_level = on_level
        self.is_active = is_active  # None: always interruptible (tests, smoke)
        # optional per-phrase veto while active: False = this stop phrase is plain speech right now (dictating
        # "wait" or a lone "no" types it; only a real stop phrase ends dictation)
        self.interrupts: Callable[[str], bool] | None = None
        # optional partial-stage veto: False = wait for the finalized utterance before firing on_interrupt (while
        # dictating, a live partial "stop" / "cancel" may grow into "cancel the subscription" / "stop by the store")
        self.allow_partial_interrupt: Callable[[str, str], bool] | None = None
        self.on_gate_start = on_gate_start
        self.on_gate_end = on_gate_end
        self.on_source_error = on_source_error
        self.max_restarts = max(0, int(max_restarts))
        self.restart_delay_s = max(0.0, float(restart_delay_s))
        self._ctl = asyncio.Lock()  # mute/unmute never interleave: no orphan mic process, no open mic while muted
        self.stats = VoiceStats()
        self._task: asyncio.Task[None] | None = None
        self._interrupted: set[int] = set()
        self.open_utts: set[int] = set()  # begun (gate onset), not yet final: speech in progress
        self._cur_utt_id: int | None = None
        self._utt_last_voiced: dict[int, float] = {}
        self.listening = False
        stt.on_partial = self._partial
        stt.on_final = self._final

    # ── control ──
    async def unmute(self) -> None:
        async with self._ctl:
            if self.listening:
                return
            self.gate.reset()
            await self.source.start()
            self.listening = True
            with contextlib.suppress(Exception):
                await self.stt.warm()  # queues the handshake: overlaps it with the user drawing breath
            self._task = asyncio.get_running_loop().create_task(self._run(), name="voice-loop")

    async def mute(self) -> None:
        """Close the mic first (nothing more can be captured), then drop any open utterance and the socket."""
        async with self._ctl:
            await self._mute()

    async def _mute(self) -> None:
        self.listening = False
        await self.source.stop()
        if self._task is not None and self._task is not asyncio.current_task():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        self.gate.reset()
        self.stt.abort()  # no finals will come for the open utterances
        self.open_utts.clear()
        self._cur_utt_id = None
        self._utt_last_voiced.clear()
        with contextlib.suppress(Exception):
            await self.stt.close()

    def _abort_recording_utterance(self) -> None:
        """Drop only the utterance actively recording from the dead mic; keep already-ended utterances
        that are only waiting on STT's final transcript."""
        self.gate.reset()
        cur, self._cur_utt_id = self._cur_utt_id, None
        if cur is not None:
            abort_cur = getattr(self.stt, "abort_current", None)
            if callable(abort_cur):
                abort_cur()
            else:
                self.stt.abort()
            self.open_utts.discard(cur)
            self._utt_last_voiced.pop(cur, None)
            self._interrupted.discard(cur)

    # ── loop ──
    async def _run(self) -> None:
        restarts = 0
        while self.listening:
            started_at = time.monotonic()
            got_frame = False
            try:
                async for frame in self.source.frames():
                    if not self.listening:
                        break
                    got_frame = True
                    if restarts and (time.monotonic() - started_at) >= 5.0:
                        restarts = 0
                    self.feed(frame)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - pw-record died unexpectedly: recover or surface loudly
                if not self.listening:
                    break
                self._abort_recording_utterance()
                if restarts < self.max_restarts:
                    restarts += 1
                    if self.restart_delay_s > 0:
                        await asyncio.sleep(self.restart_delay_s)
                    try:
                        async with self._ctl:
                            if not self.listening:
                                break
                            await self.source.start()
                            if not self.listening:
                                await self.source.stop()
                                break
                        continue
                    except asyncio.CancelledError:
                        if not self.listening and self.source.running:
                            with contextlib.suppress(Exception):
                                await self.source.stop()
                        raise
                    except Exception as start_err:  # noqa: BLE001
                        e = start_err
                self.listening = False
                if self.on_source_error is not None:
                    self.on_source_error(str(e))
                return
            # Finite source (e.g. PcmSource in tests) finished cleanly.
            if not got_frame and not self.source.running:
                break
            break
        self.listening = self.listening and self.source.running

    def feed(self, frame: bytes) -> None:
        self.stats.frames_in += 1
        for kind, val in self.gate.push(frame):
            if kind == "start":
                self.stats.utterances += 1
                uid = self.stt.begin()
                self._cur_utt_id = uid
                if uid is not None:
                    self.open_utts.add(uid)
                    lv = getattr(self.gate, "last_voiced_at", None)
                    if lv is not None:
                        self._utt_last_voiced[uid] = lv
                if self.on_gate_start is not None:
                    self.on_gate_start(uid, dict(self.gate.last_onset))
                self.stt.send(val)  # type: ignore[arg-type]
                self.stats.frames_sent += len(val) // 640  # type: ignore[arg-type]
            elif kind == "audio":
                if self._cur_utt_id is not None:
                    lv = getattr(self.gate, "last_voiced_at", None)
                    if lv is not None:
                        self._utt_last_voiced[self._cur_utt_id] = lv
                self.stt.send(val)  # type: ignore[arg-type]
                self.stats.frames_sent += 1
            elif kind == "end":
                uid, self._cur_utt_id = self._cur_utt_id, None
                if uid is not None:
                    lv = self.gate.last_summary.get("last_voiced_at") or getattr(self.gate, "last_voiced_at", None)
                    if lv is not None:
                        self._utt_last_voiced[uid] = lv
                if self.on_gate_end is not None:
                    self.on_gate_end(uid, dict(self.gate.last_summary))
                self.stt.end()
        if self.on_level is not None:
            self.on_level(self.gate.last_db, self.gate.active)

    @property
    def speaking(self) -> bool:
        """An utterance has begun and not resolved yet (its final is still to come)."""
        return bool(self.open_utts)

    def _active(self, word: str = "") -> bool:
        if self.is_active is not None and not self.is_active():
            return False
        return self.interrupts is None or self.interrupts(word)

    def last_voiced_for(self, uid: int) -> float | None:
        return self._utt_last_voiced.get(uid)

    def _partial(self, u: Utterance) -> None:
        lv = self._utt_last_voiced.get(u.id)
        if lv is not None:
            u.last_voiced_at = lv
        w = stop_word(u.text)
        if (w is not None and u.id not in self._interrupted and self._active(w)
                and (self.allow_partial_interrupt is None or self.allow_partial_interrupt(w, u.text))):
            self._interrupted.add(u.id)
            self.stats.interrupts += 1
            if self.on_interrupt is not None:
                self.on_interrupt(w, u)
        if self.on_partial is not None:
            self.on_partial(u)

    def _final(self, u: Utterance) -> None:
        lv = self._utt_last_voiced.pop(u.id, None)
        if lv is not None:
            u.last_voiced_at = lv
        self.open_utts.discard(u.id)  # resolved before anyone acts on it: a held plan sees speech has ended
        interrupted = u.id in self._interrupted
        self._interrupted.discard(u.id)
        w = stop_word(u.text, final=True)
        if w is not None and (interrupted or self._active(w)):  # an interrupt of real activity: never a brain turn
            if not interrupted and self.on_interrupt is not None:
                self.stats.interrupts += 1
                self.on_interrupt(w, u)  # interrupt only seen in the final
            return
        # idle "Pause it." / "Stop the timer." is a command for the brain, not something to swallow
        if self.on_final is not None:
            self.on_final(u)
