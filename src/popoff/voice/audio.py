"""Audio sources: PipeWire mic capture (``pw-record``) and a WAV file source for smoke tests.

``MicCapture`` runs ``pw-record --raw`` (16 kHz mono s16le) only while unmuted: ``stop()`` kills the process (and its
scoped PipeWire echo-cancel / noise-suppression filter, if active), so a muted PopOff has the microphone *closed*
(no PipeWire capture node at all) and nothing can be streamed or billed.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import time
import wave
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Literal, Protocol

from .gate import FRAME_BYTES, RATE
from .pw_filter import (
    PipeWireAudioFilter,
    PipeWireFilterError,
    PipeWireFilterSupport,
    make_pdeathsig_preexec,
    parse_audio_filter_mode,
    pipewire_socket_path,
    probe_pipewire_filter_support,
)

log = logging.getLogger(__name__)

# What pw-record / scoped pipewire filter need to reach the user's PipeWire daemon; nothing else (no API keys, no LD_PRELOAD).
_PW_ENV = ("HOME", "USER", "PATH", "LANG", "XDG_RUNTIME_DIR", "PIPEWIRE_RUNTIME_DIR", "PIPEWIRE_REMOTE",
           "DBUS_SESSION_BUS_ADDRESS")


class MicDiedError(RuntimeError):
    """Raised by ``MicCapture.frames()`` when ``pw-record`` exits unexpectedly while unmuted."""


class AudioSource(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def frames(self) -> AsyncIterator[bytes]: ...
    @property
    def running(self) -> bool: ...


class MicCapture:
    def __init__(
        self,
        env: dict[str, str] | None = None,
        target: str | None = None,
        frame_bytes: int = FRAME_BYTES,
        audio_filter: bool | Literal["auto", "off"] | None = None,
        *,
        filter_factory: Callable[..., PipeWireAudioFilter] | None = None,
        support_probe: Callable[[dict[str, str]], PipeWireFilterSupport] | None = None,
    ) -> None:
        src = env if env is not None else dict(os.environ)
        self.env = {k: v for k, v in src.items() if k in _PW_ENV}
        self._filter_mode: Literal["auto", "off"] = parse_audio_filter_mode(src, override=audio_filter)
        self._probe_env = {
            k: v for k, v in src.items()
            if k in (*_PW_ENV, "PIPEWIRE_MODULE_DIR", "SPA_PLUGIN_DIR")
        }
        self._filter_factory = filter_factory or PipeWireAudioFilter
        self._support_probe = support_probe or probe_pipewire_filter_support
        self.target = target
        self.frame_bytes = frame_bytes
        self.proc: asyncio.subprocess.Process | None = None
        self.started_at = 0.0
        self._filter: PipeWireAudioFilter | None = None
        self._active_target: str | None = target
        self.filter_active: bool = False
        self.filter_fallback_reason: str | None = None
        self._filter_zero_frame_failures: int = 0

    @property
    def filter_mode(self) -> Literal["auto", "off"]:
        return self._filter_mode

    def argv(self) -> list[str]:
        props = '{ node.name = "popoff-mic" node.description = "PopOff voice"'
        if self.filter_active:
            props += " node.dont-fallback = true"
        props += " }"
        a = ["pw-record", "--raw", "--rate", str(RATE), "--channels", "1", "--format", "s16", "--latency", "20ms",
             "--media-category", "Capture", "--media-role", "Communication", "-P", props]
        target = self._active_target if self._active_target is not None else self.target
        if target is not None:
            a += ["--target", target]
        return [*a, "-"]

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def _is_pw_record_cmd(self) -> bool:
        cmd = self.argv()
        return bool(cmd) and os.path.basename(cmd[0]) == "pw-record"

    async def _stop_filter(self) -> None:
        flt, self._filter = self._filter, None
        self.filter_active = False
        self._active_target = self.target
        if flt is not None:
            await flt.stop()

    async def _maybe_start_filter(self) -> None:
        self.filter_active = False
        self.filter_fallback_reason = None
        self._active_target = self.target

        if self._filter_mode == "off":
            self.filter_fallback_reason = "disabled via POPOFF_AUDIO_FILTER=off"
            return
        if self._filter_zero_frame_failures > 0:
            self.filter_fallback_reason = "previous filtered capture exited before delivering audio"
            log.warning("PipeWire audio filter skipped (%s); falling back to raw pw-record", self.filter_fallback_reason)
            return
        if not self._is_pw_record_cmd():
            self.filter_fallback_reason = "custom non-pw-record capture command"
            return
        if pipewire_socket_path(self.env) is None:
            self.filter_fallback_reason = "PipeWire runtime socket unavailable in env"
            return

        support = self._support_probe(self._probe_env)
        if not support.available:
            self.filter_fallback_reason = support.reason
            log.warning("PipeWire audio filter unavailable (%s); falling back to raw pw-record", support.reason)
            return

        flt = self._filter_factory(
            self.env,
            capture_target=self.target,
            rate=RATE,
            pipewire_bin=support.pipewire_bin or "pipewire",
            pw_dump_bin=support.pw_dump_bin,
        )
        try:
            source_name = await flt.start()
        except (PipeWireFilterError, OSError) as exc:
            await flt.stop()
            self.filter_fallback_reason = str(exc)
            log.warning("PipeWire audio filter failed to start (%s); falling back to raw pw-record", exc)
            return

        self._filter = flt
        self.filter_active = True
        self._active_target = source_name
        log.info(
            "PipeWire echo-cancel/noise-suppression active (source=%s, capture_target=%s)",
            source_name,
            self.target or "default",
        )

    async def start(self) -> None:
        if self.running:
            return
        await self._stop_filter()
        await self._maybe_start_filter()
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv(), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                stdin=asyncio.subprocess.DEVNULL, env=self.env, start_new_session=True,
                preexec_fn=make_pdeathsig_preexec(signal.SIGTERM))
            self.started_at = time.monotonic()
        except BaseException:
            await self._stop_filter()
            raise

    async def stop(self) -> None:
        self._filter_zero_frame_failures = 0
        p, self.proc = self.proc, None
        try:
            if p is not None and p.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGTERM)
                try:
                    await asyncio.wait_for(p.wait(), 1.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(p.pid, signal.SIGKILL)
                    await p.wait()
        finally:
            await self._stop_filter()

    async def frames(self) -> AsyncIterator[bytes]:
        p = self.proc
        if p is None or p.stdout is None:
            return
        yielded = 0
        while True:
            try:
                chunk = await p.stdout.readexactly(self.frame_bytes)
            except (asyncio.IncompleteReadError, ConnectionError):
                if self.proc is p:
                    # stop() was NOT called: pw-record died unexpectedly (PipeWire restart / mic unplugged / filter died).
                    was_filtered = self.filter_active
                    self.proc = None
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(p.wait(), 0.2)
                    await self._stop_filter()
                    if was_filtered and yielded == 0:
                        self._filter_zero_frame_failures += 1
                    raise MicDiedError(f"pw-record exited unexpectedly (code={p.returncode})") from None
                return
            yielded += 1
            if self._filter_zero_frame_failures:
                self._filter_zero_frame_failures = 0
            yield chunk


def read_wav_16k(path: Path) -> bytes:
    """Mono s16le PCM at 16 kHz from a WAV (resampled linearly if needed)."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16-bit PCM")
        ch, rate = w.getnchannels(), w.getframerate()
        pcm = w.readframes(w.getnframes())
    if ch != 1:
        import array
        a = array.array("h")
        a.frombytes(pcm)
        pcm = array.array("h", a[::ch]).tobytes()
    if rate != RATE:
        pcm = resample_s16(pcm, rate, RATE)
    return pcm


def resample_s16(pcm: bytes, src: int, dst: int) -> bytes:
    import array
    a = array.array("h")
    a.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    n = max(1, int(len(a) * dst / src))
    step, last = src / dst, len(a) - 1
    out = array.array("h", bytes(2 * n))
    for i in range(n):
        pos = i * step
        j = int(pos)
        s0, s1 = a[min(j, last)], a[min(j + 1, last)]
        out[i] = int(s0 + (s1 - s0) * (pos - j))
    return out.tobytes()


class PcmSource:
    """Plays a PCM buffer as if it were the mic: 20 ms frames, paced in real time (``speed`` > 1 = faster)."""

    def __init__(self, pcm: bytes, speed: float = 1.0, frame_bytes: int = FRAME_BYTES) -> None:
        self.pcm = pcm
        self.speed = speed
        self.frame_bytes = frame_bytes
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    async def frames(self) -> AsyncIterator[bytes]:
        t0 = time.monotonic()
        fb = self.frame_bytes
        for i in range(0, len(self.pcm) - fb + 1, fb):
            if not self._running:
                return
            if self.speed > 0:
                due = t0 + (i / fb) * 0.02 / self.speed
                delay = due - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            yield self.pcm[i:i + fb]
        self._running = False
