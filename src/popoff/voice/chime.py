"""The confirmation chime: a short, soft two-tone cue when PopOff opens a Confirm prompt, so a
pending destructive action is noticed even while the user looks at another monitor.

* The cue is ``assets/confirm.wav`` (rebuild it with ``python -m popoff.voice.chime``): a rising perfect fourth
  (G5 -> C6) of near-pure sines with a faint 2nd harmonic, 6 ms attack, exponential decays, a smooth tail, ~0.22 s,
  peaking at -14 dBFS: audible across the room without startling, never clipping.
* ``play()`` never blocks: it spawns ``pw-play`` (PipeWire) detached and returns; a missing ``pw-play``, a missing
  asset or a spawn error is silently ignored (the visual Confirm card is the primary signal).
* Only the real desktop session gets a chime (``for_session``); tests and nested/headless sessions get ``None``.
* ``in_echo_window()`` lets the daemon boost the loudness gate while the cue plays (same hygiene as TTS speaker
  echo), so PopOff's own chime never opens an STT turn.
"""
from __future__ import annotations

import array
import asyncio
import contextlib
import io
import math
import shutil
import sys
import time
import wave
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

ASSET = Path(__file__).resolve().parent.parent / "assets" / "confirm.wav"
RATE = 48_000
PLAYER = "pw-play"
PLAYER_VOLUME = "0.8"

Spawn = Callable[[tuple[str, ...], dict[str, str] | None], Awaitable[Any]]


def synthesize(rate: int = RATE, peak_dbfs: float = -14.0) -> bytes:
    """16-bit mono WAV of the confirm cue."""
    notes = ((0.000, 783.99, 0.110), (0.075, 1046.50, 0.145))  # (start s, Hz, length s): G5 then C6, overlapping
    total = 0.225
    n = int(total * rate)
    buf = [0.0] * n
    for start, hz, length in notes:
        i0, m = int(start * rate), int(length * rate)
        attack = int(0.006 * rate)
        for k in range(m):
            if i0 + k >= n:
                break
            t = k / rate
            env = (k / attack if k < attack else 1.0) * math.exp(-t / (length * 0.38))
            env *= min(1.0, (m - k) / (0.012 * rate))  # 12 ms fade at each note's end: no click
            buf[i0 + k] += env * (math.sin(2 * math.pi * hz * t) + 0.12 * math.sin(4 * math.pi * hz * t))
    tail = int(0.020 * rate)
    for k in range(tail):  # whole-cue fade-out
        buf[n - tail + k] *= 1.0 - k / tail
    peak = max(abs(v) for v in buf) or 1.0
    scale = 32767 * 10 ** (peak_dbfs / 20) / peak
    pcm = array.array("h", (int(round(v * scale)) for v in buf))
    if sys.byteorder != "little":
        pcm.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return out.getvalue()


def duration_s(path: Path = ASSET) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


async def _spawn(argv: tuple[str, ...], env: dict[str, str] | None) -> Any:
    return await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.DEVNULL,
                                                stdout=asyncio.subprocess.DEVNULL,
                                                stderr=asyncio.subprocess.DEVNULL, env=env)


class ConfirmChime:
    def __init__(self, path: Path = ASSET, *, env: dict[str, str] | None = None, spawn: Spawn | None = None,
                 which: Callable[[str], str | None] = shutil.which) -> None:
        self.path = path
        self.env = env
        self._spawn = spawn or _spawn
        self._which = which
        self.length_s = duration_s(path) if path.is_file() else 0.0
        self.started_at = -1e9
        self.plays = 0
        self.max_play_s = 5.0  # a player still running after this is stuck: killed and reaped
        self._tasks: set[asyncio.Task[None]] = set()

    @classmethod
    def for_session(cls, session: Any) -> ConfirmChime | None:
        """A chime for the real desktop session only: nested / headless sessions (and unit tests) stay silent."""
        if not getattr(session, "is_host", False):
            return None
        return cls(env=session.child_env())

    def in_echo_window(self, tail_s: float = 0.3) -> bool:
        return time.monotonic() - self.started_at <= self.length_s + tail_s

    def play(self) -> bool:
        """Start the cue without waiting for it. False when it can't play (no player / asset / event loop)."""
        player = self._which(PLAYER)
        if player is None or self.length_s <= 0:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        self.started_at = time.monotonic()
        self.plays += 1
        t = loop.create_task(self._run((player, "--media-role", "Notification", "--volume", PLAYER_VOLUME,
                                        str(self.path))))
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return True

    async def _run(self, argv: tuple[str, ...]) -> None:
        try:
            proc = await self._spawn(argv, self.env)
        except Exception:  # noqa: BLE001 - no player, no cue: the visual card still shows
            return
        try:
            await asyncio.wait_for(proc.wait(), self.max_play_s)
        except TimeoutError:  # a stuck PipeWire: never leave the player behind
            await self._kill(proc)
        except asyncio.CancelledError:  # aclose() / loop teardown
            await self._kill(proc)
            raise

    @staticmethod
    async def _kill(proc: Any) -> None:
        with contextlib.suppress(Exception):
            proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 1.0)

    async def aclose(self) -> None:
        """Stop any cue still playing (daemon shutdown): its ``pw-play`` is killed and reaped, never orphaned."""
        tasks, self._tasks = list(self._tasks), set()
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t


if __name__ == "__main__":
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_bytes(synthesize())
    print(f"{ASSET} ({duration_s():.3f} s)")
