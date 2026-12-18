"""Streaming cloud STT behind one small interface (``StreamingStt``), so xAI / OpenAI realtime can plug in later.

``GeminiLiveStt`` drives ``gemini-transcribe-live-1`` over the Live ``BidiGenerateContent`` WebSocket:

* ``setup`` with server VAD **off** (the local loudness gate cuts utterances), ``responseModalities: ["TEXT"]``,
  ``inputAudioTranscription`` with ``languageCodes`` + ``customVocabulary`` (Hyprland / Omarchy / app words).
* per utterance: ``activityStart`` -> 100 ms ``realtimeInput.audio`` chunks (16 kHz s16le) -> ``activityEnd``.
* transcript: ``serverContent.interimInputTranscription`` (live partials) and ``serverContent.inputTranscription``
  (final segments); the utterance is final at ``generationComplete`` **or** ``turnComplete``, whichever comes first
  (annotation-overlay live finding: some transcribe models only ever send one of the two).
* **Zero idle packets:** the socket opens on unmute (``warm``) or the first speech onset, has no keepalive pings,
  and is closed again after ``idle_close_s`` without speech. Muted = no socket.
* **Rotation / reconnect:** a session older than ``rotate_s`` (or one the server sent ``goAway`` on) is replaced
  *between* utterances; a socket that dies mid-utterance is reopened and the utterance's buffered audio replayed
  (up to ``max_replays``), so a dropped connection never loses what was said.
* **Usage:** live 2026-12-14 this model sends **no** ``usageMetadata``; each turn's ``voiceActivity`` ACTIVITY_START /
  ACTIVITY_END ``audioOffset`` gives the audio seconds the server accepted, priced at the catalog $0.0064/min.
  ``usageMetadata`` token counts are still summed and priced per 1M if the server ever sends them.
* **Short turns:** a one-word turn ("stop") gets an interim + ACTIVITY_END but no final segment and no
  ``generationComplete``, and the socket then garbles the next turn. After ACTIVITY_END + ``end_grace_s`` the interim
  becomes the final and the socket is retired (a fresh one is pre-opened at once). Stop words don't wait for this
  anyway: they act on partials.

One writer task does every send (commands are queued, so the audio pipeline never blocks on the network) and one
reader task per socket routes server messages to the oldest unfinished utterance (turns are strictly sequential).
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..models.creds import KeyStore, redact
from .gate import RATE

GEMINI_LIVE_WSS = ("wss://generativelanguage.googleapis.com/ws/"
                   "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")
CHUNK_BYTES = RATE * 2 // 10  # 100 ms

# Words a general-purpose recognizer gets wrong on a Linux / Hyprland desktop.
VOCAB = ["PopOff", "Wayland", "PipeWire", "Hyprland", "Omarchy", "Waybar", "Quickshell", "workspace", "Discord",
         "Chrome", "Chromium", "Firefox", "Ghostty", "Alacritty", "Kitty", "Nautilus", "Obsidian", "Spotify", "Steam",
         "Blender", "Godot", "Neovim", "VS Code", "tmux", "T3 Code", "Docker", "Signal", "Telegram", "Slack", "Gmail",
         "YouTube", "GitHub", "Super", "fullscreen", "scroll down", "scroll up", "click", "never mind", "cancel",
         "confirm"]


def default_vocab() -> list[str]:
    """Default STT vocabulary plus optional comma-separated ``POPOFF_STT_VOCAB`` terms."""
    extra = [w.strip() for w in os.environ.get("POPOFF_STT_VOCAB", "").split(",") if w.strip()]
    if not extra:
        return list(VOCAB)
    seen = {w.lower() for w in VOCAB}
    out = list(VOCAB)
    for w in extra:
        if w.lower() not in seen:
            out.append(w)
            seen.add(w.lower())
    return out


@dataclass(frozen=True)
class SttPrice:
    """USD per 1M tokens; ``per_min`` is the fallback when the server reports no usage (catalog: $0.0064/min)."""

    audio_in: float = 2.50
    text_in: float = 2.50
    text_out: float = 15.00
    per_min: float = 0.0064

    def usd(self, audio_tok: int, text_tok: int, out_tok: int) -> float:
        return (audio_tok * self.audio_in + text_tok * self.text_in + out_tok * self.text_out) / 1e6


@dataclass
class Utterance:
    id: int
    began: float = field(default_factory=time.monotonic)
    buf: list[bytes] = field(default_factory=list)
    seconds: float = 0.0  # audio actually sent (incl. replays)
    ended: float | None = None
    last_voiced_at: float | None = None  # monotonic timestamp of the last voiced acoustic frame (honest latency origin)
    end_sent: bool = False
    finals: list[str] = field(default_factory=list)
    interim: str = ""
    first_partial: float | None = None
    final_at: float | None = None
    done: bool = False
    replays: int = 0
    server_start: float | None = None
    server_seconds: float | None = None  # audio the server confirmed (ACTIVITY_END - ACTIVITY_START audioOffset)
    no_final: bool = False  # finalized from the interim after ACTIVITY_END (no final segment arrived)
    bleed_dropped: str = ""  # a no-final interim dropped as the previous utterance's tail bleed (never a turn)
    meta_dropped: str = ""  # a no-final interim dropped as model meta / chain-of-thought text (never a turn)
    sess: Any = None  # the _Session this utterance's activityStart went out on
    sent: int = 0  # buf entries already sent on ``sess``
    end_on: Any = None  # the _Session its activityEnd went out on
    audio_tok: int = 0
    text_tok: int = 0
    out_tok: int = 0
    usd: float = 0.0
    error: str = ""

    @property
    def text(self) -> str:
        return " ".join(" ".join(self.finals + ([self.interim] if self.interim else [])).split())

    @property
    def final_ms(self) -> float:
        """End of speech (activityEnd queued) -> final transcript."""
        return (self.final_at - self.ended) * 1000 if self.final_at and self.ended else 0.0

    @property
    def partial_ms(self) -> float:
        """Speech onset -> first partial."""
        return (self.first_partial - self.began) * 1000 if self.first_partial else 0.0


PartialCb = Callable[[Utterance], None]
FinalCb = Callable[[Utterance], Awaitable[None] | None]


class StreamingStt(Protocol):
    name: str
    on_partial: PartialCb | None
    on_final: FinalCb | None

    async def warm(self) -> None: ...
    def begin(self) -> int: ...
    def send(self, pcm: bytes) -> None: ...
    def end(self) -> None: ...
    def abort(self) -> None: ...
    async def close(self) -> None: ...


Connect = Callable[[str, dict[str, str]], Awaitable[Any]]


async def _ws_connect(url: str, headers: dict[str, str]) -> Any:
    from websockets.asyncio.client import connect
    # no keepalive pings: an idle PopOff sends zero packets (the socket is closed after idle_close_s anyway)
    return await connect(url, additional_headers=headers, ping_interval=None, max_size=1 << 22, open_timeout=10,
                         close_timeout=2)


class _SendFailed(Exception):
    pass


# Unambiguous imperative desktop-command / interrupt verbs that signal a fresh command started
# after a bled previous-utterance prefix (e.g. "YouTube tab on the Scroll up...", "workspace switch to Discord.").
_BLEED_NEW_CMD_STARTERS: frozenset[str] = frozenset({
    "click", "scroll", "switch", "open", "launch", "close", "focus", "go", "move", "put",
    "type", "press", "hit", "select", "hover", "drag", "pause", "play", "mute", "unmute",
    "maximize", "maximise", "minimize", "minimise", "fullscreen", "float", "unfloat", "split",
    "toggle", "show", "find", "tell", "reply", "respond", "write", "message", "send", "ask",
    "email", "search", "google", "set", "turn", "undo", "redo", "copy", "paste", "cut",
    "refresh", "reload", "zoom", "stop", "cancel", "wait", "abort", "halt", "nevermind", "whoa",
})

# Any word that can legitimately start a command, question, wake phrase, or stop/confirm reply:
# if the interim itself begins with one of these, NEVER strip any leading prefix from it.
_BLEED_PROTECTED_STARTS: frozenset[str] = _BLEED_NEW_CMD_STARTERS | frozenset({
    "double", "right", "middle", "triple", "tap", "start", "check", "uncheck", "point",
    "where", "what", "how", "why", "can", "could", "dm", "text", "say", "mail", "volume",
    "back", "forward", "next", "previous", "never", "hold", "hang", "hey", "popoff",
    "please", "yes", "no", "confirm", "approve", "decline", "okay", "ok", "nope", "yeah", "yep",
})

# Single-word function words (articles/prepositions/determiners/pronouns) must never be stripped
# on a 1-word match (e.g. "the close button", "the search bar", "my mail").
_BLEED_FUNCTION_WORDS: frozenset[str] = frozenset({
    "the", "a", "an", "my", "your", "our", "this", "that", "these", "those",
    "to", "in", "on", "at", "of", "for", "from", "with", "by", "as",
    "and", "or", "but", "so", "if", "it", "is", "are", "be", "not", "all", "some", "any", "one",
})


def _bleed_word(tok: str) -> str:
    return re.sub(r"[^\w']+", "", tok.lower()).replace("_", "")


def _bleed_words(text: str) -> tuple[str, ...]:
    return tuple(w for t in text.split() if (w := _bleed_word(t)))


def _strip_prev_bleed(interim: str, prev_words: tuple[str, ...]) -> str:
    """Strip ``gemini-transcribe-live-1`` previous-utterance tail bleed from a reused session's ``interim`` partial.

    On reused WebSocket sessions, Gemini Live occasionally prepends non-initial words from the previous utterance's
    final onto the next utterance's ``interim`` partials (e.g. ``"YouTube tab on the Scroll up..."`` or
    ``"workspace switch to Discord."``) before stripping them in ``inputTranscription``.

    Conservative invariants (never drop real commands or stop-word interrupts):
    - Never strip an interim that matches a stop word / interrupt phrase (e.g. ``"oh wait"``, ``"nevermind"``).
    - Never strip a prefix when the interim itself begins with a command starter/verb (protects repeated command
      clauses like ``"Scroll down. Switch to workspace 2."`` after ``"Open Chrome and scroll down."``).
    - Never strip down to empty ``""``: only strip a non-initial bleed prefix when a real new command verb follows it.
    """
    raw = interim.strip()
    if len(prev_words) < 2 or not raw:
        return raw
    from .pipeline import stop_word

    if stop_word(raw, final=False) is not None or stop_word(raw, final=True) is not None:
        return raw
    if (stripped := _strip_punct_word_bleed(raw, prev_words)) != raw:
        return stripped
    toks = list(re.finditer(r"\S+", raw))
    norm = [_bleed_word(m.group(0)) for m in toks]
    if len(norm) < 2 or norm[0] in _BLEED_PROTECTED_STARTS:
        return raw

    max_k = min(len(norm) - 1, len(prev_words) - 1)
    for k in range(max_k, 0, -1):
        prefix = tuple(norm[:k])
        if any(not w for w in prefix):
            continue
        if k == 1 and prefix[0] in _BLEED_FUNCTION_WORDS:
            continue
        # Never strip a prefix that matches the *start* of the previous utterance (repeated leading phrase).
        if prev_words[:k] == prefix:
            continue
        # Only strip when the text immediately following the bleed prefix starts a real new command.
        if norm[k] not in _BLEED_NEW_CMD_STARTERS:
            continue
        for start in range(1, len(prev_words) - k + 1):
            if prev_words[start : start + k] == prefix:
                return raw[toks[k].start():].strip()
    return raw


# ``gemini-transcribe-live-1`` sometimes fills quiet noise with its own drafting / reasoning text instead of a
# transcript: ``* *Drafting the response:* "..."``, ``**Plan:**``, ``# Step 1``. Spoken words never transcribe as a
# markdown bullet + emphasized "Heading:" or as such meta headers.
_META_HEAD = re.compile(
    r"^\s*(?:(?:[*•-]|\d+\.)\s+)*(?:#{1,6}\s+\S|\*{1,2}\s*[^*\n]{1,60}?(?::\s*\*{1,2}|\*{1,2}\s*:|\*{2}(?!\*)))")
_META_WORDS = re.compile(
    r"\b(?:drafting\s+the\s+\w+|self[- ]correction|chain[- ]of[- ]thought|thinking\s+process|"
    r"(?:my|the)\s+reasoning|step\s+\d+\s*:)", re.I)


def is_model_meta(text: str) -> bool:
    """True when ``text`` is the STT model's own markdown meta / chain-of-thought output, not something said: a
    markdown-emphasized heading at the start, or meta wording ("Drafting the response", "Self-Correction") inside
    markdown emphasis or line breaks. Plain speech ("draft a response to Sam") never matches."""
    raw = text.strip()
    if not raw:
        return False
    if _META_HEAD.match(raw):
        return True
    return ("*" in raw or "\n" in raw) and bool(_META_WORDS.search(raw))


def _strip_punct_word_bleed(text: str, prev_words: tuple[str, ...]) -> str:
    """Strip a single bled word that closed the previous utterance and now opens this one as its own sentence:
    ``"capture. Filter the Wireshark capture"`` after ``"Stop the Wireshark capture."`` -> ``"Filter the ..."``.
    Only the previous final's *last* word, only with sentence punctuation after it, and never when that word can
    itself start a command / reply ("Stop. Stop the music" stays intact)."""
    raw = text.strip()
    if len(prev_words) < 2 or not raw:
        return raw
    m = re.match(r"(\S+?)[.!?…]+\s+(?=\S)", raw)
    if m is None:
        return raw
    word = _bleed_word(m.group(1))
    rest = raw[m.end():]
    if not word or word != prev_words[-1] or word in _BLEED_PROTECTED_STARTS or not _bleed_words(rest):
        return raw
    return rest.strip()


def is_tail_bleed_ghost(text: str, prev_words: tuple[str, ...], *, max_words: int = 0) -> bool:
    """True when ``text`` (an utterance that never got a final segment) is *only* a bled tail of the previous
    utterance's final on the same reused session: e.g. ``"tab."`` right after ``"Mute the YouTube tab."``.

    Such a turn is a quiet ambient blip that ``gemini-transcribe-live-1`` filled with the previous utterance's last
    word(s); it must never execute. Intentional short replies / commands stay intact: a stop word, or anything that
    starts like a command, question, wake phrase or confirm reply ("yes", "no", "stop", "mute", ...) is never a ghost,
    and neither is a repeat of the previous utterance's *start* (only a non-initial suffix counts as bleed).
    ``max_words`` (> 0) limits it to that many words."""
    raw = text.strip()
    words = _bleed_words(raw)
    if not words or len(prev_words) < 2 or len(words) >= len(prev_words):
        return False
    if max_words > 0 and len(words) > max_words:
        return False
    from .pipeline import stop_word

    if stop_word(raw, final=False) is not None or stop_word(raw, final=True) is not None:
        return False
    if words[0] in _BLEED_PROTECTED_STARTS:
        return False
    return prev_words[-len(words):] == words


class _Session:
    def __init__(self, ws: Any) -> None:
        self.ws = ws
        self.opened = time.monotonic()
        self.ready = asyncio.Event()
        self.dead = False
        self.draining = False  # goAway received: finish the current turn, then replace
        self.reader: asyncio.Task[None] | None = None
        self.setup_ms = 0.0
        self.last_final_words: tuple[str, ...] = ()


class GeminiLiveStt:
    name = "gemini-transcribe-live-1"

    def __init__(self, keys: KeyStore, model: str = "gemini-transcribe-live-1", vocab: list[str] | None = None,
                 connect: Connect | None = None, url: str = GEMINI_LIVE_WSS, price: SttPrice | None = None,
                 rotate_s: float = 480.0, idle_close_s: float = 420.0, final_timeout_s: float = 6.0,
                 max_replays: int = 2, end_grace_s: float = 0.25, on_usage: Callable[[float], None] | None = None) -> None:
        self.keys = keys
        self.model = model
        self.vocab = default_vocab() if vocab is None else vocab
        self.connect = connect or _ws_connect
        self.url = url
        self.price = price or SttPrice()
        self.rotate_s = rotate_s
        self.idle_close_s = idle_close_s
        self.final_timeout_s = final_timeout_s
        self.max_replays = max_replays
        self.end_grace_s = end_grace_s
        self.on_partial: PartialCb | None = None
        self.on_final: FinalCb | None = None
        self.on_usage = on_usage
        self.on_error: Callable[[str], None] | None = None
        self.on_event: Callable[[str, dict[str, Any]], None] | None = None
        self._q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._writer: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._sess: _Session | None = None
        self._pending: list[Utterance] = []  # begun, not yet final (oldest first)
        self._cur: Utterance | None = None  # the one audio is being appended to
        self._next_id = 0
        self._last_done: Utterance | None = None
        self._last_activity = time.monotonic()
        self.sessions_opened = 0
        self.total_usd = 0.0
        self.total_seconds = 0.0
        self.raw_usage: list[dict[str, Any]] = []  # for the smoke report
        self.setup_ms: list[float] = []
        self.trace: list[tuple[float, dict[str, Any]]] | None = None  # raw server messages (smoke/debug only)

    def _emit_ev(self, kind: str, **data: Any) -> None:
        if self.on_event is not None:
            with contextlib.suppress(Exception):
                self.on_event(kind, data)

    # ── public, non-blocking (called from the audio loop) ──
    def _ensure_writer(self) -> None:
        if self._writer is None or self._writer.done():
            self._writer = asyncio.get_running_loop().create_task(self._write_loop(), name="stt-writer")

    async def warm(self) -> None:
        self._ensure_writer()
        self._q.put_nowait(("warm", None))

    def begin(self) -> int:
        self._ensure_writer()
        self._next_id += 1
        u = Utterance(self._next_id)
        self._cur = u
        self._pending.append(u)
        self._q.put_nowait(("begin", u))
        return u.id

    def send(self, pcm: bytes) -> None:
        u = self._cur
        if u is None or not pcm:
            return
        u.buf.append(pcm)
        self._q.put_nowait(("audio", (u, pcm)))

    def end(self) -> None:
        u, self._cur = self._cur, None
        if u is None:
            return
        u.ended = time.monotonic()
        self._q.put_nowait(("end", u))

    def abort_current(self) -> int | None:
        """Drop only the utterance actively recording from the mic, keeping already-ended utterances waiting
        for their final transcript."""
        u, self._cur = self._cur, None
        if u is None:
            return None
        u.done = True
        with contextlib.suppress(ValueError):
            self._pending.remove(u)
        if u.sess is not None and not u.end_sent:
            # activityStart was already sent without activityEnd: retire this socket before the next utterance.
            u.sess.draining = True
        return u.id

    def abort(self) -> None:
        """Drop every unfinished utterance (mute / stop): no final callbacks fire for them."""
        for u in self._pending:
            u.done = True
        self._pending.clear()
        self._cur = None
        for t in list(self._bg_tasks):
            if not t.done():
                t.cancel()
        self._bg_tasks.clear()
        while not self._q.empty():
            self._q.get_nowait()

    async def close(self) -> None:
        self.abort()
        if self._writer is not None:
            self._writer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._writer
            self._writer = None
        await self._close_session()

    @property
    def connected(self) -> bool:
        return self._sess is not None and not self._sess.dead

    # ── wire ──
    def setup_msg(self) -> dict[str, Any]:
        return {"setup": {
            "model": f"models/{self.model}", "generationConfig": {"responseModalities": ["TEXT"]},
            "realtimeInputConfig": {"automaticActivityDetection": {"disabled": True}},
            "inputAudioTranscription": {"languageCodes": ["en-US"], "customVocabulary": self.vocab}}}

    @staticmethod
    def audio_msgs(pcm: bytes) -> list[str]:
        return [json.dumps({"realtimeInput": {"audio": {"data": base64.b64encode(pcm[i:i + CHUNK_BYTES]).decode(),
                                                        "mimeType": f"audio/pcm;rate={RATE}"}}})
                for i in range(0, len(pcm), CHUNK_BYTES)]

    async def _open(self) -> _Session:
        key = self.keys.get("google")
        if key is None:
            raise RuntimeError("no google key (set GEMINI_API_KEY, ~/.config/popoff/.env, or keyring gemini-api)")
        t0 = time.monotonic()
        try:
            ws = await self.connect(self.url, {"x-goog-api-key": key.reveal()})
        except Exception as e:  # noqa: BLE001 - never let a key-bearing message escape unredacted
            raise RuntimeError(redact(f"STT connect failed: {type(e).__name__}: {e}")) from None
        s = _Session(ws)
        self.sessions_opened += 1
        try:
            await ws.send(json.dumps(self.setup_msg()))
            s.reader = asyncio.get_running_loop().create_task(self._read_loop(s), name="stt-reader")
            await asyncio.wait_for(s.ready.wait(), 10)
        except BaseException as e:  # timeout, network error, or close() cancelling the writer mid-handshake
            await self._discard(s)
            if isinstance(e, asyncio.TimeoutError):
                raise RuntimeError("STT: no setupComplete within 10 s") from None
            raise
        s.setup_ms = (time.monotonic() - t0) * 1000
        self.setup_ms.append(s.setup_ms)
        self._emit_ev("stt.connect", model=self.model, setup_ms=round(s.setup_ms, 1),
                      sessions_opened=self.sessions_opened)
        return s

    async def _close_session(self, reason: str = "close") -> None:
        s, self._sess = self._sess, None
        if s is not None:
            self._emit_ev("stt.close", reason=reason, age_s=round(time.monotonic() - s.opened, 1))
            await self._discard(s)

    @staticmethod
    async def _discard(s: _Session) -> None:
        s.dead = True
        with contextlib.suppress(Exception):
            await s.ws.close()
        if s.reader is not None and s.reader is not asyncio.current_task():
            s.reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await s.reader

    async def _session(self, fresh_ok: bool) -> _Session:
        s = self._sess
        stale = s is not None and (s.dead or (fresh_ok and (s.draining or time.monotonic() - s.opened > self.rotate_s)))
        if s is None or stale:
            await self._close_session()
            self._sess = await self._open()
        return self._sess  # type: ignore[return-value]

    @staticmethod
    async def _tx(s: _Session, msg: str) -> None:
        try:
            await s.ws.send(msg)
        except Exception as e:  # noqa: BLE001 - ConnectionClosed & co: the utterance is replayed on a new socket
            s.dead = True
            raise _SendFailed(type(e).__name__) from None

    async def _send_utt_audio(self, s: _Session, u: Utterance, pcm: bytes) -> None:
        for m in self.audio_msgs(pcm):
            await self._tx(s, m)
        u.seconds += len(pcm) / (2 * RATE)
        self.total_seconds += len(pcm) / (2 * RATE)

    async def _sync(self, u: Utterance) -> None:
        while not u.done:
            try:
                await self._sync_once(u)
                return
            except _SendFailed:
                continue  # the session is marked dead: the next pass replays (bounded by max_replays)

    async def _sync_once(self, u: Utterance) -> None:
        """Bring the server up to date with utterance ``u``, idempotently: activityStart once per session, every
        buffered chunk exactly once per session, activityEnd once if requested. A dead session means a reconnect:
        the whole utterance goes again on the new one (at most ``max_replays`` times). Queued "audio" items that
        arrive after a replay already covered their bytes send nothing."""
        live = self._sess
        if u.sess is None or u.sess.dead or u.sess is not live:
            if u.sess is not None:  # it already started on a socket that died: this is a replay
                if u.replays >= self.max_replays:
                    u.error = "STT socket kept dropping"
                    self._emit_ev("stt.error", utt_id=u.id, error=u.error, replays=u.replays)
                    await self._finish(u, "error")
                    return
                u.replays += 1
                u.finals.clear()
                u.interim = ""
                self._emit_ev("stt.reconnect", utt_id=u.id, replay=u.replays, max_replays=self.max_replays)
            s = await self._session(fresh_ok=True)
            u.sess, u.sent, u.end_on = s, 0, None
            await self._tx(s, json.dumps({"realtimeInput": {"activityStart": {}}}))
        s = u.sess
        while u.sent < len(u.buf):
            pcm = u.buf[u.sent]
            u.sent += 1
            await self._send_utt_audio(s, u, pcm)
        if u.end_sent and u.end_on is not s:
            u.end_on = s
            await self._tx(s, json.dumps({"realtimeInput": {"activityEnd": {}}}))

    async def _wait_turn_free(self, u: Utterance) -> None:
        """Turns are sequential on one socket: hold this utterance's activityStart until the previous one is final."""
        t0 = time.monotonic()
        while self._pending and self._pending[0] is not u and time.monotonic() - t0 < self.final_timeout_s:
            await asyncio.sleep(0.02)
        if self._pending and self._pending[0] is not u:
            await self._finish(self._pending[0], "timeout")

    async def _write_loop(self) -> None:
        while True:
            try:
                kind, val = await asyncio.wait_for(self._q.get(), timeout=1.0)
            except asyncio.TimeoutError:
                await self._idle_tick()
                continue
            try:
                await self._handle(kind, val)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - a network failure must never kill the voice loop
                msg = redact(f"{type(e).__name__}: {e}")
                for u in list(self._pending):
                    u.error = msg
                    await self._finish(u, "error")
                await self._close_session("error")
                self._emit_ev("stt.error", error=msg)
                if self.on_error is not None:
                    self.on_error(msg)

    async def _idle_tick(self) -> None:
        if self._sess is not None and not self._pending and time.monotonic() - self._last_activity > self.idle_close_s:
            await self._close_session("idle")
        for u in list(self._pending):  # final never came: don't hang the turn forever
            if u.end_sent and u.ended and time.monotonic() - u.ended > self.final_timeout_s:
                await self._finish(u, "timeout")

    async def _handle(self, kind: str, val: Any) -> None:
        self._last_activity = time.monotonic()
        if kind == "warm":
            await self._session(fresh_ok=True)
        elif kind == "begin":
            u: Utterance = val
            if u.done:
                return
            await self._wait_turn_free(u)
            if not u.done:
                await self._sync(u)
        elif kind in ("audio", "end", "replay"):
            u = val[0] if kind == "audio" else val
            if u.done:
                return
            if kind == "end":
                u.end_sent = True
            if u.sess is None:
                return  # its "begin" has not been handled yet; that sync sends everything buffered so far
            await self._sync(u)

    async def _read_loop(self, s: _Session) -> None:
        try:
            async for raw in s.ws:
                msg = json.loads(raw)
                if self.trace is not None:
                    self.trace.append((time.monotonic(), msg))
                if "setupComplete" in msg:
                    s.ready.set()
                    continue
                if "goAway" in msg:
                    s.draining = True
                    self._emit_ev("stt.go_away", age_s=round(time.monotonic() - s.opened, 1))
                um = msg.get("usageMetadata")
                if um:
                    self._usage(um)
                va = msg.get("voiceActivity")
                if isinstance(va, dict):
                    self._activity(s, va)
                sc = msg.get("serverContent") or {}
                if sc:
                    await self._content(s, sc)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - ConnectionClosed & co: handled below
            pass
        finally:
            s.dead = True
            if self._sess is s:
                for u in list(self._pending):
                    if not u.done:  # died mid-utterance: reopen and replay its audio
                        self._q.put_nowait(("replay", u))
                        break

    def _receiving(self, s: _Session | None = None) -> Utterance | None:
        for u in self._pending:
            if u.done:
                continue
            if s is not None:
                if u.sess is not None and u.sess is not s:
                    continue
                if u.sess is None and s is not self._sess:
                    continue
            return u
        return None

    @staticmethod
    def _offset_s(v: Any) -> float | None:
        try:
            return float(str(v).rstrip("s"))
        except ValueError:
            return None

    def _activity(self, s: _Session, va: dict[str, Any]) -> None:
        """``voiceActivity`` ACTIVITY_START/END carry the server's running ``audioOffset``: their difference is the
        audio the server accepted for this turn (the billing basis; this model sends no ``usageMetadata``)."""
        off = self._offset_s(va.get("audioOffset"))
        u = self._receiving(s)
        if va.get("type") == "ACTIVITY_START":
            if u is not None:
                u.server_start = off
            return
        if va.get("type") != "ACTIVITY_END":
            return
        last = self._last_done
        if (u is None or u.server_start is None) and last is not None and last.server_seconds is None:
            # a normal turn's ACTIVITY_END lands right *after* generationComplete finished it: re-price it
            if off is not None and last.server_start is not None:
                last.server_seconds = max(0.0, off - last.server_start)
                if not (last.audio_tok or last.text_tok or last.out_tok):
                    new = last.server_seconds / 60 * self.price.per_min
                    delta, last.usd = new - last.usd, new
                    self.total_usd += delta
                    if self.on_usage is not None and delta:
                        self.on_usage(delta)  # spend meters see the server-confirmed figure, not the estimate
            return
        if u is not None:
            if off is not None and u.server_start is not None:
                u.server_seconds = max(0.0, off - u.server_start)
            if u.end_sent:
                # live 2026-12-14: very short turns ("stop") get an interim + ACTIVITY_END but never a final segment
                # or generationComplete, and the socket then garbles the next turn. Give the final a short grace,
                # then take the interim and retire this socket.
                t = asyncio.get_running_loop().create_task(self._grace(s, u))
                self._bg_tasks.add(t)
                t.add_done_callback(self._bg_tasks.discard)

    async def _grace(self, s: _Session, u: Utterance) -> None:
        await asyncio.sleep(self.end_grace_s)
        if not u.done:
            # Truly empty bursts (no finals and no interim received at all) never dirtied server turn state, so keep
            # the warm socket open instead of tearing down and cold-reconnecting on ambient blips. Unfinalized
            # interim/meta/bleed turns still retire the socket so the next turn cannot be garbled (2026-12-14).
            had_output = bool(u.finals or u.interim)
            if had_output:
                s.draining = True
            u.no_final = True
            await self._finish(u, "activity_end")
            if had_output:
                self._q.put_nowait(("warm", None))  # pre-open the replacement socket now, not at the next onset

    async def _content(self, s: _Session, sc: dict[str, Any]) -> None:
        u = self._receiving(s)
        if u is None:
            return
        final = str((sc.get("inputTranscription") or {}).get("text") or "")
        interim = str((sc.get("interimInputTranscription") or {}).get("text") or "")
        emitted = False
        if final.strip():
            seg = final.strip()
            if not u.finals:
                seg = _strip_punct_word_bleed(seg, s.last_final_words)
            u.finals.append(seg)
            u.interim = ""
            emitted = True
        elif interim.strip():
            cleaned = _strip_prev_bleed(interim.strip(), s.last_final_words) if not u.finals else interim.strip()
            u.interim = cleaned
            # nothing but the previous utterance's bled tail so far ("tab.", "extensions page."), or the model's own
            # meta / reasoning text: keep it (a later final / interim decides) but never surface it as a live
            # partial the turn decider could act on
            emitted = bool(cleaned) and (bool(u.finals) or not (
                is_tail_bleed_ghost(cleaned, s.last_final_words) or is_model_meta(cleaned)))
        if emitted:
            if u.first_partial is None:
                u.first_partial = time.monotonic()
            if self.on_partial is not None:
                self.on_partial(u)
        if u.end_sent and (sc.get("generationComplete") or sc.get("turnComplete")):
            await self._finish(u, "complete")

    def _usage(self, um: dict[str, Any]) -> None:
        self.raw_usage.append(um)
        u = self._receiving() or (self._pending[-1] if self._pending else None)
        audio = text = 0
        for d in um.get("promptTokensDetails") or []:
            if not isinstance(d, dict):
                continue
            if d.get("modality") == "AUDIO":
                audio += int(d.get("tokenCount") or 0)
            else:
                text += int(d.get("tokenCount") or 0)
        prompt = int(um.get("promptTokenCount") or 0)
        if not audio and not text:
            text = prompt
        out = int(um.get("responseTokenCount") or um.get("candidatesTokenCount") or 0)
        for d in um.get("responseTokensDetails") or []:
            if isinstance(d, dict) and not out:
                out += int(d.get("tokenCount") or 0)
        if u is not None:
            u.audio_tok += audio
            u.text_tok += text
            u.out_tok += out

    async def _finish(self, u: Utterance, why: str) -> None:
        if u.done:
            return
        if why in ("activity_end", "complete") and not u.finals and u.interim and u.sess is not None \
                and is_tail_bleed_ghost(u.interim, u.sess.last_final_words, max_words=1):
            # finished on nothing but an interim (after ACTIVITY_END's grace, or a generationComplete /
            # turnComplete with no final segment) that is only the previous utterance's last word ("tab." after
            # "... YouTube tab."): a quiet blip, finished empty so it never becomes a turn. Multi-word short turns
            # ("New tab." after "Open YouTube in a new tab.") stay real commands: they just never early-commit from a
            # partial (see ``_content``).
            u.bleed_dropped, u.interim = u.interim, ""
        if why in ("activity_end", "complete") and not u.finals and u.interim and is_model_meta(u.interim):
            # no transcript at all, just the model's drafting / chain-of-thought ("* *Drafting the response:* ..."
            # over 0.9 s of room noise): finished empty so it never runs as a command
            u.meta_dropped, u.interim = u.interim, ""
        u.done = True
        u.final_at = time.monotonic()
        self._last_done = u
        if why != "error" and u.sess is not None:
            final_text = u.text.strip()
            if final_text:
                u.sess.last_final_words = _bleed_words(final_text)
        with contextlib.suppress(ValueError):
            self._pending.remove(u)
        if u.audio_tok or u.text_tok or u.out_tok:
            u.usd = self.price.usd(u.audio_tok, u.text_tok, u.out_tok)
        else:  # server-confirmed seconds when known, else what we sent
            secs = u.server_seconds if u.server_seconds is not None else u.seconds
            u.usd = secs / 60 * self.price.per_min
        self.total_usd += u.usd
        if self.on_usage is not None:
            self.on_usage(u.usd)
        if why == "timeout":
            if not u.error:
                u.error = "final transcript timed out"
                self._emit_ev("stt.error", utt_id=u.id, error=u.error)
            # Close/retire the timed-out socket immediately so late server messages for this utterance
            # can never land on and hijack the next utterance.
            if u.sess is not None:
                u.sess.draining = True
                if self._sess is u.sess:
                    await self._close_session("timeout")
                else:
                    await self._discard(u.sess)
        if self.on_final is not None:
            r = self.on_final(u)
            if asyncio.iscoroutine(r):
                await r
        s = self._sess
        if s is not None and s.draining and not self._pending:
            await self._close_session()
