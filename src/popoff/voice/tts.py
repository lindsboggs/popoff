"""Opt-in cloud spoken replies (P3.5). OFF by default: the silent visual overlay stays the default output.

* **Cloud only** (``design.md``: zero local voice models): OpenAI ``/v1/audio/speech`` (``gpt-4o-mini-tts``) with
  ``response_format: pcm`` (24 kHz, 16-bit signed LE, mono), streamed chunk by chunk straight into ``pw-play --raw``
  on PipeWire, so the first words play while the rest is still being synthesized.
* **Interruptible.** ``cancel()`` is synchronous: it SIGKILLs the player (the audio stops at once) and cancels the
  stream task. The daemon calls it on barge-in (a recognized partial / stop word / new final), mute, the HUD Stop
  button, a disabled toggle, and when a newer reply supersedes this one.
* The key comes from ``KeyStore`` (``~/.config/openai/api-key``), never ``os.environ``; the player gets the session's
  child env (no API keys). Network + playback are injectable (``fetch`` / ``spawn``) so tests never hit the API or
  play audio.
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from ..models.creds import redact

OPENAI_SPEECH = "https://api.openai.com/v1/audio/speech"
TTS_MODEL = "gpt-4o-mini-tts"
TTS_VOICE = "alloy"
TTS_INSTRUCTIONS = "Speak clearly and briskly, like a calm desktop assistant reading a short answer."
SAMPLE_RATE = 24_000
PLAYER_ARGV: tuple[str, ...] = ("pw-play", "--raw", "--rate", str(SAMPLE_RATE), "--channels", "1", "--format", "s16",
                                "--media-role", "Communication", "--volume", "0.85", "-")
MAX_CHARS = 1500  # same ceiling as a "say" card
# gpt-4o-mini-tts ~= $0.015 per minute of audio; ~900 spoken chars a minute -> ~$1.7e-5 a char (+ text tokens)
USD_PER_CHAR = 1.8e-5

Fetch = Callable[[str], AsyncIterator[bytes]]
Spawn = Callable[[tuple[str, ...]], Awaitable[Any]]


# Short imperatives starting with these verbs are almost always live user commands (e.g. "open the folder",
# "move them to documents") rather than speaker bleed — never drop them as echo unless >= 6 contiguous words
# verbatim match PopOff's own spoken reply.
_USER_COMMAND_LEAD = frozenset({
    "open", "click", "close", "move", "switch", "scroll", "go", "focus", "mute", "unmute",
    "pause", "play", "type", "press", "hit", "copy", "paste", "show", "find", "delete",
    "send", "save", "launch", "start", "turn", "set", "resize", "minimize", "maximize",
    "yes", "no", "yeah", "yep", "nope", "okay", "ok", "sure",
})


def _longest_contiguous_match(heard: list[str], spoken: list[str]) -> int:
    """Length of the longest contiguous word sequence of ``heard`` appearing verbatim in ``spoken``."""
    if not heard or not spoken:
        return 0
    best = 0
    n, m = len(heard), len(spoken)
    for i in range(n):
        if n - i <= best:
            break
        w = heard[i]
        for j in range(m):
            if spoken[j] != w:
                continue
            k = 1
            while i + k < n and j + k < m and heard[i + k] == spoken[j + k]:
                k += 1
            if k > best:
                best = k
    return best


class CloudTts:
    def __init__(self, keys: Any, *, model: str = TTS_MODEL, voice: str = TTS_VOICE, endpoint: str = OPENAI_SPEECH,
                 player_argv: tuple[str, ...] = PLAYER_ARGV, env: dict[str, str] | None = None,
                 fetch: Fetch | None = None, spawn: Spawn | None = None,
                 on_usage: Callable[[float], None] | None = None, max_chars: int = MAX_CHARS) -> None:
        self.keys = keys
        self.model = model
        self.voice = voice
        self.endpoint = endpoint
        self.player_argv = player_argv
        self.env = env
        self._fetch = fetch or self._openai_stream
        self._spawn = spawn or self._spawn_player
        self.on_usage = on_usage
        self.max_chars = max_chars
        self.enabled = False  # opt-in only
        self._task: asyncio.Task[None] | None = None
        self._proc: Any = None
        self._client: Any = None
        self.spoken = 0
        self.cancels = 0
        self.last_error = ""
        self.last_text = ""
        self.last_ended_at = -1e9  # monotonic timestamp when playback finished/stopped (P5.4 echo tail)

    # ── control ──
    @property
    def speaking(self) -> bool:
        return self._task is not None and not self._task.done()

    def in_echo_window(self, tail_s: float = 0.6) -> bool:
        """True while cloud TTS is speaking or within ``tail_s`` after it finished (speaker echo window)."""
        return self.speaking or (time.monotonic() - self.last_ended_at) <= tail_s

    def looks_like_echo(self, text: str, tail_s: float = 0.6) -> bool:
        """True only when ``text`` arrives during the TTS echo window AND is a strong contiguous verbatim slice of
        PopOff's own spoken reply (never drops short user commands via loose bag-of-words overlap)."""
        if not self.in_echo_window(tail_s) or not self.last_text:
            return False
        heard_words = re.findall(r"[a-z0-9']+", text.lower())
        tts_words = re.findall(r"[a-z0-9']+", self.last_text.lower())
        if not heard_words or not tts_words:
            return False
        n = len(heard_words)
        # Exact match against a very short system reply (e.g. "Voice replies on" / "Action speed: fast")
        if len(tts_words) <= 5 and n >= 2 and heard_words == tts_words:
            return True
        run = _longest_contiguous_match(heard_words, tts_words)
        # Short user imperatives ("open the folder", "move them to documents") must NOT be swallowed as echo
        # just because TTS ended with "Want me to open the folder or move them to your documents?"
        if heard_words[0] in _USER_COMMAND_LEAD and n <= 5:
            return False
        min_run = 6 if heard_words[0] in _USER_COMMAND_LEAD else 4
        if run < min_run:
            return False
        return (run / n) >= 0.70

    def set_enabled(self, on: bool) -> bool:
        self.enabled = bool(on)
        if not self.enabled:
            self.cancel("disabled")
        return self.enabled

    @staticmethod
    def estimate_usd(text: str) -> float:
        return len(text) * USD_PER_CHAR

    def speak(self, text: str) -> asyncio.Task[None] | None:
        """Read ``text`` aloud (only when enabled). A newer reply cuts off the one still playing."""
        text = " ".join(text.split())[: self.max_chars]
        if not self.enabled or not text:
            return None
        self.cancel("superseded")
        self.last_text = text
        self._task = asyncio.get_running_loop().create_task(self._play(text), name="tts-play")
        return self._task

    def cancel(self, reason: str = "cancel") -> bool:
        """Stop playback now (synchronous kill of the player). True if something was playing."""
        was = self.speaking or self._proc is not None
        p, self._proc = self._proc, None
        if p is not None:
            with contextlib.suppress(ProcessLookupError, OSError, AttributeError):
                p.kill()
        t, self._task = self._task, None
        if t is not None and not t.done():
            t.cancel()
        if was:
            self.cancels += 1
            self.last_ended_at = time.monotonic()
        return was

    async def aclose(self) -> None:
        self.cancel("close")
        c, self._client = self._client, None
        if c is not None:
            with contextlib.suppress(Exception):
                await c.aclose()

    # ── playback ──
    async def _play(self, text: str) -> None:
        """Stream the reply into the player. Spend is charged (and the player spawned) only once the API has
        answered 200 with audio: no key, an HTTP error or a cancel before the first chunk costs nothing."""
        proc: Any = None
        try:
            async for chunk in self._fetch(text):
                if not chunk:
                    continue
                if proc is None:
                    if self.on_usage is not None:
                        self.on_usage(self.estimate_usd(text))
                    proc = await self._spawn(self.player_argv)
                    self._proc = proc
                proc.stdin.write(chunk)
                await proc.stdin.drain()
            if proc is None:
                return  # an empty answer: nothing played, nothing billed
            proc.stdin.close()
            await proc.wait()
            self.spoken += 1
        except asyncio.CancelledError:
            if proc is not None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.kill()
            raise
        except Exception as e:  # noqa: BLE001 - a failed reply is silent, never a crash
            self.last_error = redact(f"{type(e).__name__}: {e}")[:200]
            if proc is not None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.kill()
        finally:
            if proc is not None and self._proc is proc:
                self._proc = None
            self.last_ended_at = time.monotonic()

    async def _spawn_player(self, argv: tuple[str, ...]) -> Any:
        return await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL, env=self.env, start_new_session=True)

    async def _openai_stream(self, text: str) -> AsyncIterator[bytes]:
        import httpx

        key = self.keys.get("openai") if self.keys is not None else None
        if key is None:
            raise RuntimeError("no openai key (~/.config/openai/api-key)")
        if self._client is None:
            self._client = httpx.AsyncClient(http2=True, timeout=20.0, follow_redirects=False)
        body = {"model": self.model, "voice": self.voice, "input": text, "response_format": "pcm",
                "instructions": TTS_INSTRUCTIONS}
        async with self._client.stream("POST", self.endpoint, json=body,
                                       headers={"authorization": f"Bearer {key.reveal()}"}) as r:
            if r.status_code >= 300:
                detail = (await r.aread()).decode(errors="replace")[:200]
                raise RuntimeError(f"HTTP {r.status_code} from OpenAI TTS: {detail}")
            async for chunk in r.aiter_bytes(4800):  # 100 ms of 24 kHz s16 mono
                yield chunk
