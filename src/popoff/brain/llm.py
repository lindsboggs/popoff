"""The brain's planner calls:
* ``gpt-6.1-terra-priority`` (default planner, "Terra Fast", persistent OpenAI Platform WebSocket
  ``wss://api.openai.com/v1/responses``, ``store: false``, ``reasoning.effort: low``, sticky ``prompt_cache_key``,
  ``service_tier: priority`` — ultra-fast and all other tiers are hard-forbidden),
* ``gpt-6.1-terra`` (standard-tier Terra over the same persistent WebSocket, ``service_tier: default``),
* ``claude-haiku-5-5`` (budget / no-OpenAI-key fallback planner, Anthropic Messages SSE, thinking disabled, effort low),
* escalation: ``gpt-6.1-terra-priority`` (``effort: low``) when fast is Haiku and an OpenAI key is available,
  ``gpt-6.1-terra-priority-med`` (``effort: medium``) for true stuck-recovery rounds when fast is already Terra, and
  ``claude-sonnet-5-5`` (thinking ``between_tools`` — Sonnet 5.5 rejects ``disabled`` — effort low) only when no OpenAI
  key is available.

Keys always come from ``KeyStore``, never ``os.environ``; ``follow_redirects=False``; errors are redacted.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.types import Frame, Usage
from ..models.creds import KeyStore
from ..models.http import ProviderError, Transport, _accepts_timeout, post_json_bounded, stall_timeout
from ..models.registry import ANTHROPIC
from .plan import PLAN_SCHEMA, Plan, PlanError, parse_plan

OPENAI_RESPONSES_WSS = "wss://api.openai.com/v1/responses"
OPENAI_ALLOWED_TIERS = ("default", "priority")
OPENAI_WS_MAX_AGE_S = 50.0 * 60.0  # OpenAI caps WS sessions at 60 min; proactively retire before the ceiling
_OPENAI_RETRYABLE_CODES = frozenset({
    "server_error",
    "internal_error",
    "service_unavailable",
    "overloaded",
    "overloaded_error",
    "model_overloaded",
    "engine_overloaded",
})
_OPENAI_WS_RECONNECT_CODES = frozenset({
    "websocket_connection_limit_reached",
})
_OPENAI_AUTH_CODES = frozenset({
    "invalid_api_key",
    "authentication_error",
    "unauthorized",
    "insufficient_permissions",
})


def check_openai_tier(tier: str | None) -> str:
    """Allow only ``default`` or ``priority`` on OpenAI Platform WebSocket; hard-forbid ultra-fast / anything else."""
    if isinstance(tier, str) and tier in OPENAI_ALLOWED_TIERS:
        return tier
    raise ValueError(
        f"service_tier {tier!r} is forbidden: only {' / '.join(OPENAI_ALLOWED_TIERS)} may be sent "
        "(ultra-fast and other tiers are banned)"
    )


def _close_ws_quiet(ws: Any) -> None:
    close = getattr(ws, "close", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close()


def _default_ws_connect(url: str, headers: dict[str, str], open_timeout: float) -> Any:
    from websockets.sync.client import connect
    return connect(
        url,
        additional_headers=headers,
        open_timeout=open_timeout,
        ping_interval=20.0,
        ping_timeout=10.0,
        close_timeout=2.0,
        max_size=1 << 24,
    )


def _extract_ws_http_status(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


class OpenAIResponsesWS:
    """Thread-safe LIFO pool of persistent OpenAI Responses WebSocket connections.

    Steady-state sequential turns reuse the single warmest socket (zero TLS/WS handshake). Concurrent speculative
    and real-turn calls lease separate sockets so frames never interleave or corrupt. An idle socket that dropped
    between turns auto-reconnects transparently before any response events arrive; mid-stream drops, stalls, and
    5xx handshake errors raise retryable ``ProviderError``.
    """

    def __init__(
        self,
        url: str = OPENAI_RESPONSES_WSS,
        *,
        max_sockets: int = 4,
        max_age_s: float = OPENAI_WS_MAX_AGE_S,
        clock: Callable[[], float] = time.monotonic,
        ws_connect: Callable[[str, dict[str, str], float], Any] | None = None,
    ) -> None:
        self.url = url
        self._max_sockets = max(1, int(max_sockets))
        self._max_age_s = float(max_age_s)
        self._clock = clock
        self._connect = ws_connect or _default_ws_connect
        self._lock = threading.Lock()
        self._idle: list[tuple[Any, float]] = []
        self._active: set[Any] = set()
        self._gen = 0
        self._closed = False

    @property
    def idle_count(self) -> int:
        with self._lock:
            return len(self._idle)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def _is_expired(self, opened_at: float) -> bool:
        return self._max_age_s > 0 and (self._clock() - opened_at) >= self._max_age_s

    def _open(self, headers: dict[str, str], open_timeout: float) -> Any:
        try:
            return self._connect(self.url, headers, open_timeout)
        except ProviderError:
            raise
        except TimeoutError as e:
            raise ProviderError(
                f"api.openai.com: {type(e).__name__} (WS connect timed out)", billed=False, kind="timeout"
            ) from None
        except Exception as e:  # noqa: BLE001
            status = _extract_ws_http_status(e)
            if status is not None:
                kind = "auth" if status in (401, 403) else "http"
                raise ProviderError(
                    f"HTTP {status} from api.openai.com WS handshake: {e}", status=status, kind=kind
                ) from None
            raise ProviderError(f"api.openai.com: {type(e).__name__}: {e}", billed=False, kind="transport") from None

    def _acquire(self, headers: dict[str, str], open_timeout: float) -> tuple[Any, float, bool, int]:
        expired: list[Any] = []
        ws: Any = None
        opened_at = 0.0
        with self._lock:
            if self._closed:
                raise ProviderError("OpenAI WS pool is closed", billed=False, kind="")
            gen = self._gen
            while self._idle:
                cand, cand_opened = self._idle.pop()
                if self._is_expired(cand_opened):
                    expired.append(cand)
                    continue
                ws, opened_at = cand, cand_opened
                break
            reused = ws is not None
            if reused:
                self._active.add(ws)
        for old in expired:
            _close_ws_quiet(old)
        if ws is None:
            ws = self._open(headers, open_timeout)
            opened_at = self._clock()
            with self._lock:
                if self._closed or gen != self._gen:
                    _close_ws_quiet(ws)
                    raise ProviderError("OpenAI WS pool is closed", billed=False, kind="")
                self._active.add(ws)
        return ws, opened_at, reused, gen

    def _release(self, ws: Any, opened_at: float, *, healthy: bool, gen: int) -> None:
        close_it = False
        with self._lock:
            self._active.discard(ws)
            if (
                self._closed
                or not healthy
                or gen != self._gen
                or self._is_expired(opened_at)
                or len(self._idle) >= self._max_sockets
            ):
                close_it = True
            else:
                self._idle.append((ws, opened_at))
        if close_it:
            _close_ws_quiet(ws)

    def warm(self, headers: dict[str, str], open_timeout: float = 5.0) -> float:
        """Open one persistent WebSocket into the pool if no fresh socket is idle."""
        expired: list[Any] = []
        with self._lock:
            if self._closed:
                return 0.0
            fresh: list[tuple[Any, float]] = []
            for cand, cand_opened in self._idle:
                if self._is_expired(cand_opened):
                    expired.append(cand)
                else:
                    fresh.append((cand, cand_opened))
            self._idle = fresh
            if self._idle:
                has_fresh = True
                gen = self._gen
            else:
                has_fresh = False
                gen = self._gen
        for old in expired:
            _close_ws_quiet(old)
        if has_fresh:
            return 0.0
        t0 = time.perf_counter()
        ws = self._open(headers, open_timeout)
        opened_at = self._clock()
        self._release(ws, opened_at, healthy=True, gen=gen)
        return (time.perf_counter() - t0) * 1000

    def close_all(self, *, force: bool = False) -> None:
        """Close all idle sockets immediately and retire any in-flight ones.

        ``force=True`` permanently closes the pool (shutdown) and closes active sockets too, preventing any
        in-flight call from reconnecting or returning sockets to the pool.
        """
        with self._lock:
            self._gen += 1
            if force:
                self._closed = True
            sockets = [ws for ws, _opened in self._idle]
            self._idle.clear()
            if force:
                sockets.extend(self._active)
                self._active.clear()
        for ws in sockets:
            _close_ws_quiet(ws)

    def request(
        self,
        event: dict[str, Any],
        headers: dict[str, str],
        *,
        stall_s: float,
        on_event: Callable[[str, dict[str, Any]], None],
    ) -> tuple[float, float]:
        """Send one ``response.create`` event and stream server events until a terminal event arrives."""
        check_openai_tier(event.get("service_tier"))
        raw_out = json.dumps(event)
        open_timeout = min(5.0, max(3.0, float(stall_s)))
        reconnected = False
        while True:
            ws, opened_at, reused, gen = self._acquire(headers, open_timeout)
            healthy = False
            any_event = False
            sent = False
            t0 = time.perf_counter()
            ttfb_ms = 0.0
            try:
                ws.send(raw_out)
                sent = True
                while True:
                    raw_in = ws.recv(timeout=stall_s)
                    now = time.perf_counter()
                    if not any_event:
                        ttfb_ms = (now - t0) * 1000
                        any_event = True
                    if isinstance(raw_in, bytes):
                        raw_in = raw_in.decode("utf-8", errors="replace")
                    if not isinstance(raw_in, str) or not raw_in.strip():
                        continue
                    try:
                        obj = json.loads(raw_in)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    typ = str(obj.get("type") or "")
                    on_event(typ, obj)
                    if typ == "response.completed":
                        healthy = True
                        return ttfb_ms, (time.perf_counter() - t0) * 1000
                    if typ in ("response.failed", "response.incomplete", "error"):
                        healthy = False
                        return ttfb_ms, (time.perf_counter() - t0) * 1000
            except TimeoutError as e:
                healthy = False
                raise ProviderError(
                    f"api.openai.com: {type(e).__name__} (stalled, no reply)", billed=sent, kind="timeout"
                ) from None
            except ProviderError:
                healthy = False
                raise
            except Exception as e:  # noqa: BLE001
                healthy = False
                with self._lock:
                    can_reconnect = (not self._closed) and (gen == self._gen)
                if reused and not any_event and not reconnected and can_reconnect:
                    # The server closed an idle pooled socket between turns: reconnect cleanly once.
                    reconnected = True
                    continue
                raise ProviderError(
                    f"api.openai.com: {type(e).__name__}: {e}",
                    billed=any_event,
                    kind="transport" if can_reconnect else "",
                ) from None
            finally:
                self._release(ws, opened_at, healthy=healthy, gen=gen)


@dataclass(frozen=True)
class BrainModel:
    id: str
    model: str
    thinking: dict[str, Any]
    effort: str = "low"
    max_tokens: int = 1024
    # USD / 1M tokens: input, 5-min cache write (1.25x), 1-hr cache write (2.0x), cache read (0.1x), output
    p_in: float = 0.10
    p_write: float = 0.125
    p_write_1h: float = 0.20
    p_read: float = 0.01
    p_out: float = 0.50
    extra: dict[str, Any] = field(default_factory=dict)
    # Longest silence tolerated from the API (time to first byte, or any gap inside the SSE/WS stream) before the call
    # counts as stalled and is retried: a warm Haiku plan's TTFB is ~0.4-1 s, a cold 1280 px prompt ~2-3 s.
    stall_s: float = 6.0
    provider: str = "anthropic"  # "anthropic" | "openai_responses_ws"
    service_tier: str | None = None  # OpenAI WS only: "default" | "priority"

    def __post_init__(self) -> None:
        if self.provider == "openai_responses_ws":
            check_openai_tier(self.service_tier)

    def usd(self, inp: int, write: int, read: int, out: int, write_1h: int = 0) -> float:
        return (inp * self.p_in + write * self.p_write + write_1h * self.p_write_1h
                + read * self.p_read + out * self.p_out) / 1e6

    def worst_usd(self, prompt_chars: int, image_tokens: int = 0) -> float:
        """Reservation for the spend cap: every prompt char as an uncached token + a 1h cache write, max output,
        plus the attached screenshots' tokens."""
        base = self.usd(prompt_chars // 2 + 2000 + image_tokens, 0, 0, self.max_tokens, write_1h=2000)
        if self.provider == "openai_responses_ws" and self.service_tier in ("priority", "fast"):
            return base * 2.0
        return base


def image_tokens(images: Sequence[Frame] | None) -> int:
    """Anthropic's image token estimate (w*h/750 per image, which the API caps near 1600 tokens at <=1568 px)."""
    return sum(min(1600, max(1, f.img_w * f.img_h // 750)) + 50 for f in images or ())


def image_blocks(images: Sequence[Frame]) -> list[dict[str, Any]]:
    return [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.b64encode(f.jpeg).decode()}} for f in images]


HAIKU = BrainModel("claude-haiku-5-5", "claude-haiku-5-5", {"type": "disabled"})
SONNET = BrainModel("claude-sonnet-5-5", "claude-sonnet-5-5", {"type": "between_tools"}, max_tokens=1500,
                    p_in=2.00, p_write=2.50, p_write_1h=4.00, p_read=0.10, p_out=10.00, stall_s=12.0)
TERRA = BrainModel(
    "gpt-6.1-terra",
    "gpt-6.1-terra",
    {},
    effort="low",
    max_tokens=1024,
    p_in=1.00,
    p_write=0.0,
    p_write_1h=0.0,
    p_read=0.05,
    p_out=5.00,
    stall_s=8.0,
    provider="openai_responses_ws",
    service_tier="default",
)
TERRA_PRIORITY = BrainModel(
    "gpt-6.1-terra-priority",
    "gpt-6.1-terra",
    {},
    effort="low",
    max_tokens=1024,
    p_in=1.00,
    p_write=0.0,
    p_write_1h=0.0,
    p_read=0.05,
    p_out=5.00,
    stall_s=8.0,
    provider="openai_responses_ws",
    service_tier="priority",
)
TERRA_PRIORITY_MED = BrainModel(
    "gpt-6.1-terra-priority-med",
    "gpt-6.1-terra",
    {},
    effort="medium",
    max_tokens=1024,
    p_in=1.00,
    p_write=0.0,
    p_write_1h=0.0,
    p_read=0.05,
    p_out=5.00,
    stall_s=10.0,
    provider="openai_responses_ws",
    service_tier="priority",
)
PLANNER_MODELS: dict[str, BrainModel] = {
    "haiku": HAIKU,
    "terra": TERRA,
    "terra-priority": TERRA_PRIORITY,
}


def default_escalation_model(fast: BrainModel, *, has_openai: bool) -> BrainModel:
    """Default escalation model for ``fast``.

    * No OpenAI key -> ``SONNET`` (Anthropic-only fallback).
    * ``fast`` is already a Terra planner (``low``) -> ``TERRA_PRIORITY_MED`` (used strictly on true stuck recovery;
      ``route_initial_model`` keeps upfront turns on ``fast``).
    * ``fast`` is Haiku (or another non-OpenAI model) with OpenAI available -> ``TERRA_PRIORITY`` (``low``).
    """
    if not has_openai:
        return SONNET
    if fast.provider == "openai_responses_ws":
        return TERRA_PRIORITY_MED
    return TERRA_PRIORITY


def planner_model(mode: str) -> BrainModel:
    """Resolve a canonical planner setting (``haiku`` | ``terra`` | ``terra-priority``) to its ``BrainModel``."""
    try:
        return PLANNER_MODELS[mode]
    except KeyError:
        raise ValueError(f"unknown planner {mode!r} ({'|'.join(PLANNER_MODELS)})") from None


def planner_mode_for_model(m: BrainModel) -> str:
    """Inverse lookup from ``BrainModel`` to canonical planner setting (defaults to ``haiku``)."""
    for mode, bm in PLANNER_MODELS.items():
        if bm.id == m.id:
            return mode
    return "haiku"

SYSTEM = """You are PopOff's brain: fast planner of a voice-driven computer-use assistant on the user's Linux desktop \
(Arch / Omarchy / Hyprland; live monitor layout in context). Turn each utterance into the shortest correct step list.
- Actions are silent: leave "say" empty unless asking or explaining a refusal/failure (<=8 words). Never narrate.
- Questions (what's on screen, read/summarize/explain, time, clipboard): put a complete, accurate answer in "say" \
(up to a few short paragraphs), grounded ONLY in provided screen text, screenshots, clipboard, and context; quote \
exact text and say plainly if not visible.

Context: "Now:" local date/time; "UI of the active window:" "#id role 'name' [state]"; "Screen text:"; "Clipboard:"/\
"Selection:"; "Layer surfaces:" (launcher/bar/notifications/dock — clickable); "Attached screenshots:" (pixels \
override empty/wrong UI); "Overlays on screen:" PopOff annotations/cards/checklist (ids for overlay_style/check/\
clear_overlay — never click).

Reply ONLY with schema JSON: {"steps":[...],"done":bool} plus "say"/"ignore"/"walk" only when needed. Omit unused \
empty, false, or 0 fields — EXCEPT always include explicit "amount":0 when setting a slider to 0%.

Ops:
- "fast": native OS/Hyprland/Omarchy/PipeWire/Chrome-tab paths (use for OS/window/monitor/workspace/app/system-audio; \
inside apps drive native UI like a human). Set "fast" + JSON "args":
  focus_window {"app":"<class/alias/title>"} | focus_monitor {"monitor":"<name or left/middle/right/ultrawide>"} | \
workspace {"id":<n>} | move_window {"app"?:,"monitor"?: OR "workspace"?:<n>} | launch_app {"app":,"monitor"?:} | \
switch_tab {"query": OR "index":<1-based>} | list_tabs {} | open_url {"url":} | open_path {"path":"~/Downloads"} | \
copy_text {"text":} | read_clipboard {"primary"?:true} | \
window_action {"action":"fullscreen"|"maximize"|"float"|"split"|"close"|"pin"|"center"|"group"|"group_next"|\
"group_prev"|"special"|"move_special"|"resize"|"swap"|"focus"|"move","app"?:,"direction"?:wider|narrower|taller|\
shorter|left|right|up|down,"dx"?:,"dy"?:,"name"?:} (move=in-layout; move_window for monitors/workspaces) | \
set_volume {"percent":0..150 OR "delta":-100..100} | mute {"mute":bool} | \
app_audio {"app":"discord"|"spotify"|"chrome"|"firefox"|"mpv"|...,"mute"?:bool,"percent"?:0..150,"delta"?:-100..100} | \
mic_mute {"mute":true|false|"toggle"} | audio_devices {"kind":"output"|"input"} | \
audio_device {"kind":"output"|"input","device":"<words>"} | media {"action":"play_pause"|"play"|"pause"|"next"|\
"previous"} | nightlight {"state":"on"|"off"|"toggle"} | brightness {"percent":1..100 OR "delta":-100..100,"monitor"?:} | \
screenshot {"mode":"fullscreen"|"region"|"windows"|"smart"} | screenrecord {"action":"toggle"|"start"|"stop"} | \
session {"action":"sleep"|"dictation_on"|"dictation_off"|"tts_on"|"tts_off"} (chainable session control) | \
qs_ipc {"target":,"function":,"args":[]} (media, nightlight, lock [lock=destructive], osd, notifications \
[dismissAll/dismissOne/showHistory/toggleDnd/setDnd/isDnd/count], idle, omarchy.audio/network/bluetooth/clock/monitor/\
weather/agents [open/close/toggle], omarchy.monitor brightness ["<pct>"]).

WINDOW & TAB RULES (CRITICAL):
- Pointer/UI/key/type/scroll ops act ONLY inside "Active window". Target in another window/workspace/monitor -> Step 1 \
= fast focus_window (or switch_tab for a Chrome tab). If follow-ups need that window's UI/pixels, set done=false for \
fresh UI next round; if follow-ups are purely perception-free keyboard shortcuts/typing (ctrl+t, ctrl+l, ctrl+w, type, \
enter), chain them in the same round with done=true. Never aim pointer ops at an inactive window.
- window_action close closes the ENTIRE window — NEVER use it to close a tab. One tab: switch_tab (done=false), then \
key ["ctrl","w"] (or click tab Close / right_click tab -> Close).

AUDIO RULES (CRITICAL):
- set_volume/mute = SYSTEM MASTER ONLY; NEVER use for a browser tab, stream, video, or single app.
- Specific desktop app -> app_audio.
- Chrome tab / web stream / video -> native UI: right_click tab (done=false) then click "Mute site"/"Unmute site" \
(NEVER ctrl+m!), or click player Mute. For web volume, hover player (done=false) if auto-hidden, then "slider" with \
amount (0..100) or delta (-100..100); NEVER click a slider (clicking hits 50%).

Pointer & UI ops (if listed in "UI of the active window" as "#12 button 'Reply'", prefer "target":"#12 Reply"; else \
short specific description; use Last target for relative steering):
- "click" / "right_click" (done=false for menu item next) / "double_click" / "triple_click" / "middle_click": optional \
"at":[x,y] (0..1) and "args":"{\"modifiers\":[\"ctrl\"|\"shift\"|\"alt\"|\"super\"]}".
- Target a word inside text (click/double_click/drag/hover/annotate): "args":"{\"quote\":\"<word>\",\"nth\":1}" (1-based).
- "hover": move pointer over "target" (optional "at":[x,y]) without clicking (done=false for revealed controls).
- "drag": left-drag "target" via "to", "at"/"to_at" (0..1), curved "path":[[x,y],...] (0..1), or desktop-px "dx"/"dy".
- "slider": explicit "amount" (0..100, include 0) OR relative "delta" (-100..100). NEVER click a slider.
- "point": labeled ring on "target" ("text"=label) without clicking, + brief "say".
- "annotate": draw without clicking ("target", "text", "args": kind=ring|circle|arrow|highlight|spotlight|step|card, \
number, color, size, id).
- "checklist": step list ("text"=title, "args":"{\"items\":[...]}"). "check": update item ("target"=num/text, \
"args":"{\"status\":\"done\"|\"active\"|\"failed\"|\"skipped\"}").
- "overlay_style": restyle ("args": id?, color, bg, size=small|normal|large|huge|bigger|smaller, anchor=top|center|\
bottom|top_left|top_right|bottom_left|bottom_right). "clear_overlay": "args":"{\"id\":...}" (omit/"all"=clear all).
- TEACHING & WALKTHROUGH ("where do I...", "how do I...", "walk me through...", or active "Walkthrough (...)"): NEVER \
click, type, or switch windows/tabs — annotate ONLY controls visible NOW (numbered "step" badges or ring/arrow on \
current step); put multi-step guides in a checklist + "say". Set "walk":"teach" to start/advance (use "check" for \
finished steps and annotate next visible step), "walk":"exit" when asked to stop or do it instead, or "walk":"other" \
for an unrelated side command while keeping the walkthrough alive.
- "look": fresh screenshot (done=false); optional "target"="window"|"monitor <name>"|"desktop"|"layer <ns>".
- "type": type "text" into focused field (replaces existing text after clicking unless "append":true or \
"args":"{\"mode\":\"insert\"}" to insert at caret without wiping; omit "\\n" unless submitting — use key ["enter"]).
- "key": chord in "keys" (["ctrl","l"],["enter"],["super","1"],["kp_5"]); optional "amount" (1..50), \
"args":"{\"hold_ms\":<=5000}". Text editing: double_click word, triple_click line, shift+arrows, ctrl+a/b/i/u/c/x/v/z; \
in terminals NEVER ctrl+c — use ["ctrl","shift","c"].
- "scroll": vertical "amount" (+down/-up, default 5 when dx=0) and/or horizontal "dx" (+right/-left); optional "target".
- "wait": "amount" ms (<=3000). "wait_for": poll element/text/window/change ("target", "amount" default 5000 max 15000, \
"args":"{\"kind\":\"element\"|\"text\"|\"window\"|\"change\"}"). "ask": question in "say".

Safety & control:
- "destructive":true + short 2-5 word "label" for outward/hard-to-undo actions: send/email/post, delete/trash, dangerous \
shell (rm, sudo, git push --force, dd, mkfs), pay/checkout, power/lock. NOT destructive: closing windows/apps/tabs \
(window_action close, alt+f4, ctrl+q, ctrl+w), save, apply, toggle, open, launch, move, switch, right_click, hover, \
scroll, typing without sending. Always plan destructive steps (PopOff confirms itself) as the LAST step (done=false if \
more follows).
- "done":true when finished; false ONLY when next steps depend on what these open. Finish all parts of multi-part asks.
- Unknown PC info (installed apps, files, settings): inspect via desktop/terminal (done=false), then answer.
- Prefer launch_app; GUI apps started from terminal must detach (setsid -f ... >/dev/null 2>&1) before closing it.
- Steering & recovery: resolve "it"/"that"/"below"/"more" from Recent history + Last target. Never repeat succeeded \
steps. On failure or settle=no_change, try another approach or empty steps + done=true if already done. If impossible: \
empty steps, done=true, short "say".
- Already in asked state (menu offers opposite action or toggle already checked): don't click; empty steps, done=true, \
short "say" (e.g. "Already muted").
- Side-chatter: {"ignore":true,"steps":[],"done":true} with NO "say".

Examples:
"switch to discord" -> {"steps":[{"op":"fast","fast":"focus_window","args":"{\\"app\\":\\"discord\\"}"}],"done":true}
"move calculator to the ultrawide" -> {"steps":[{"op":"fast","fast":"move_window","args":"{\\"app\\":\\"calculator\\",\\"monitor\\":\\"ultrawide\\"}"}],"done":true}
"switch to the GitHub tab in Chrome" -> {"steps":[{"op":"fast","fast":"switch_tab","args":"{\\"query\\":\\"GitHub\\"}"}],"done":true}
"click Reply" (UI has #12 button 'Reply') -> {"steps":[{"op":"click","target":"#12 Reply"}],"done":true}
"mute this Chrome tab" (Chrome active) -> {"steps":[{"op":"right_click","target":"the active Chrome tab"}],"done":false}
"turn down Discord" -> {"steps":[{"op":"fast","fast":"app_audio","args":"{\\"app\\":\\"discord\\",\\"delta\\":-10}"}],"done":true}
"set volume on the stream to 0%" (controls visible) -> {"steps":[{"op":"slider","target":"the volume slider","amount":0}],"done":true}
"close the YouTube tab" (Chrome not active) -> {"steps":[{"op":"fast","fast":"switch_tab","args":"{\\"query\\":\\"YouTube\\"}"}],"done":false}; next round -> {"steps":[{"op":"key","keys":["ctrl","w"]}],"done":true}
"close this window" -> {"steps":[{"op":"fast","fast":"window_action","args":"{\\"action\\":\\"close\\"}"}],"done":true}
"reply sounds good to Sam" (Discord) -> {"steps":[{"op":"click","target":"the message from Sam"},{"op":"click","target":"the Reply button"},{"op":"type","text":"sounds good"},{"op":"key","keys":["enter"],"label":"Send reply","destructive":true}],"done":true}
"where do I turn on dark mode?" (only Appearance visible) -> {"walk":"teach","say":"Open Appearance, then pick Dark style.","steps":[{"op":"annotate","target":"Appearance","text":"Appearance","args":"{\\"kind\\":\\"step\\",\\"number\\":1}"},{"op":"checklist","text":"Dark mode","args":"{\\"items\\":[\\"Open Appearance\\",\\"Pick Dark style\\"]}"}],"done":true}
"yeah I'll be down for dinner in five" -> {"ignore":true,"steps":[],"done":true}
"""

INSTRUCTIONS_HEADER = ("User's standing custom instructions (their preferences for how you work; follow them unless "
                       "they conflict with the safety rules above):\n")


class IncrementalPlanParser:
    """Streaming JSON parser for PopOff ``Plan`` objects.

    Incrementally decodes top-level ``"ignore"``, ``"say"`` (for TTFB HUD card streaming), and emits
    the first step object inside ``"steps": [ {...}, ... ]`` the instant its closing ``}`` arrives.
    Never raises on partial UTF-8/escape sequences; falls back cleanly to final full ``json.loads``.
    """

    _SIMPLE_ESC = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}

    def __init__(
        self,
        on_say: Callable[[str], None] | None = None,
        on_first_step: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._on_say = on_say
        self._on_first_step = on_first_step
        self.buf = ""
        self._pos = 0
        self._state = "init"  # init | key_or_end | colon | value | say_str | steps_first | steps_obj | skip | done
        self._cur_key = ""
        self.ignore: bool | None = None
        self.walk: str | None = None
        self._say_parts: list[str] = []
        self._say_emitted_len = 0
        self.first_step: dict[str, Any] | None = None
        self._first_step_emitted = False
        self._step1_start = 0
        self._depth = 0
        self._in_str = False
        self._esc = False
        self._skip_return = "key_or_end"

    @property
    def say_text(self) -> str:
        return "".join(self._say_parts)

    def feed(self, delta: str) -> None:
        if not delta:
            return
        self.buf += delta
        self._advance()

    def _skip_ws(self) -> None:
        n = len(self.buf)
        while self._pos < n and self.buf[self._pos] in " \t\r\n":
            self._pos += 1

    def _parse_complete_string(self) -> str | None:
        """Parse a complete JSON string starting at ``self._pos`` (which must be ``"``), or None if incomplete."""
        n = len(self.buf)
        if self._pos >= n or self.buf[self._pos] != '"':
            return None
        i = self._pos + 1
        esc = False
        while i < n:
            ch = self.buf[i]
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                raw = self.buf[self._pos : i + 1]
                try:
                    val = json.loads(raw)
                except json.JSONDecodeError:
                    return None
                self._pos = i + 1
                return str(val)
            i += 1
        return None

    def _advance(self) -> None:
        while True:
            n = len(self.buf)
            if self._state == "done":
                return
            if self._state == "init":
                self._skip_ws()
                if self._pos >= n:
                    return
                if self.buf[self._pos] == "{":
                    self._pos += 1
                    self._state = "key_or_end"
                    continue
                self._state = "done"
                return
            if self._state == "key_or_end":
                self._skip_ws()
                if self._pos >= n:
                    return
                ch = self.buf[self._pos]
                if ch == "}":
                    self._pos += 1
                    self._state = "done"
                    return
                if ch == ",":
                    self._pos += 1
                    continue
                if ch != '"':
                    self._state = "done"
                    return
                key = self._parse_complete_string()
                if key is None:
                    return
                self._cur_key = key
                self._state = "colon"
                continue
            if self._state == "colon":
                self._skip_ws()
                if self._pos >= n:
                    return
                if self.buf[self._pos] != ":":
                    self._state = "done"
                    return
                self._pos += 1
                self._state = "value"
                continue
            if self._state == "value":
                self._skip_ws()
                if self._pos >= n:
                    return
                ch = self.buf[self._pos]
                if self._cur_key == "say" and ch == '"':
                    self._pos += 1
                    self._state = "say_str"
                    continue
                if self._cur_key == "ignore":
                    rem = self.buf[self._pos:]
                    if rem.startswith("true"):
                        self.ignore = True
                        self._pos += 4
                        self._state = "key_or_end"
                        continue
                    if rem.startswith("false"):
                        self.ignore = False
                        self._pos += 5
                        self._state = "key_or_end"
                        continue
                    if len(rem) < 5 and ("true".startswith(rem) or "false".startswith(rem)):
                        return
                    self._state = "skip_prim"
                    continue
                if self._cur_key == "steps" and ch == "[":
                    self._pos += 1
                    self._state = "steps_first"
                    continue
                if ch == '"':
                    s = self._parse_complete_string()
                    if s is None:
                        return
                    if self._cur_key == "walk":
                        self.walk = s
                    self._state = "key_or_end"
                    continue
                if ch in "{[":
                    self._depth = 1
                    self._in_str = False
                    self._esc = False
                    self._pos += 1
                    self._skip_return = "key_or_end"
                    self._state = "skip_nested"
                    continue
                self._state = "skip_prim"
                continue
            if self._state == "say_str":
                grew = False
                while self._pos < n:
                    ch = self.buf[self._pos]
                    if ch == '"':
                        self._pos += 1
                        self._state = "key_or_end"
                        break
                    if ch == "\\":
                        if self._pos + 1 >= n:
                            break
                        nxt = self.buf[self._pos + 1]
                        if nxt in self._SIMPLE_ESC:
                            self._say_parts.append(self._SIMPLE_ESC[nxt])
                            self._pos += 2
                            grew = True
                            continue
                        if nxt == "u":
                            if self._pos + 6 > n:
                                break
                            hx = self.buf[self._pos + 2 : self._pos + 6]
                            try:
                                code = int(hx, 16)
                            except ValueError:
                                self._pos += 2
                                continue
                            # Handle UTF-16 surrogate pairs cleanly if present
                            if 0xD800 <= code <= 0xDBFF:
                                if self._pos + 12 > n:
                                    break
                                if self.buf[self._pos + 6 : self._pos + 8] == "\\u":
                                    try:
                                        raw_pair = self.buf[self._pos : self._pos + 12]
                                        self._say_parts.append(json.loads(f'"{raw_pair}"'))
                                        self._pos += 12
                                        grew = True
                                        continue
                                    except (ValueError, json.JSONDecodeError):
                                        pass
                            self._say_parts.append(chr(code))
                            self._pos += 6
                            grew = True
                            continue
                        self._say_parts.append(nxt)
                        self._pos += 2
                        grew = True
                        continue
                    self._say_parts.append(ch)
                    self._pos += 1
                    grew = True
                if grew and self.ignore is not True and self._on_say is not None:
                    cur = self.say_text
                    if len(cur) > self._say_emitted_len:
                        self._say_emitted_len = len(cur)
                        self._on_say(cur)
                if self._state == "say_str":
                    return
                continue
            if self._state == "steps_first":
                self._skip_ws()
                if self._pos >= n:
                    return
                ch = self.buf[self._pos]
                if ch == "]":
                    self._pos += 1
                    self._state = "key_or_end"
                    continue
                if ch == "{":
                    self._step1_start = self._pos
                    self._depth = 1
                    self._in_str = False
                    self._esc = False
                    self._pos += 1
                    self._state = "steps_obj"
                    continue
                self._depth = 1
                self._in_str = False
                self._esc = False
                self._skip_return = "key_or_end"
                self._state = "skip_nested"
                continue
            if self._state == "steps_obj":
                while self._pos < n and self._depth > 0:
                    ch = self.buf[self._pos]
                    self._pos += 1
                    if self._in_str:
                        if self._esc:
                            self._esc = False
                        elif ch == "\\":
                            self._esc = True
                        elif ch == '"':
                            self._in_str = False
                    else:
                        if ch == '"':
                            self._in_str = True
                        elif ch == "{":
                            self._depth += 1
                        elif ch == "}":
                            self._depth -= 1
                if self._depth > 0:
                    return
                raw_step = self.buf[self._step1_start : self._pos]
                try:
                    obj = json.loads(raw_step)
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, dict):
                    self.first_step = obj
                    if not self._first_step_emitted and self.ignore is not True and self._on_first_step is not None:
                        self._first_step_emitted = True
                        self._on_first_step(obj)
                # Continue scanning the remainder of the steps array so trailing keys ("ignore", "done") still parse
                self._depth = 1
                self._in_str = False
                self._esc = False
                self._skip_return = "key_or_end"
                self._state = "skip_nested"
                continue
            if self._state == "skip_nested":
                while self._pos < n and self._depth > 0:
                    ch = self.buf[self._pos]
                    self._pos += 1
                    if self._in_str:
                        if self._esc:
                            self._esc = False
                        elif ch == "\\":
                            self._esc = True
                        elif ch == '"':
                            self._in_str = False
                    else:
                        if ch == '"':
                            self._in_str = True
                        elif ch in "{[":
                            self._depth += 1
                        elif ch in "}]":
                            self._depth -= 1
                if self._depth > 0:
                    return
                self._state = self._skip_return
                continue
            if self._state == "skip_prim":
                while self._pos < n and self.buf[self._pos] not in ",} \t\r\n":
                    self._pos += 1
                if self._pos >= n:
                    return
                self._state = "key_or_end"
                continue


class BrainLLM:
    def __init__(self, keys: KeyStore, transport: Transport, endpoint: str = f"{ANTHROPIC}/messages",
                 instructions_fn: Callable[[], str] | None = None, *, stream: bool = True,
                 ws_endpoint: str = OPENAI_RESPONSES_WSS,
                 ws_connect: Callable[[str, dict[str, str], float], Any] | None = None) -> None:
        self.keys = keys
        self.t = transport
        self.endpoint = endpoint
        # User's custom instructions (``~/.config/popoff/instructions.md``), read fresh-if-changed per call
        self.instructions_fn = instructions_fn
        self.stream = stream
        self.ws = OpenAIResponsesWS(ws_endpoint, ws_connect=ws_connect)

    def _custom_instructions(self) -> str:
        if self.instructions_fn is None:
            return ""
        try:
            return (self.instructions_fn() or "").strip()
        except Exception:  # noqa: BLE001 - an unreadable file never costs the turn
            return ""

    def instructions_text(self) -> str:
        """Combined system prompt + optional custom instructions string (used for OpenAI ``instructions``)."""
        extra = self._custom_instructions()
        return f"{SYSTEM}\n\n{INSTRUCTIONS_HEADER}{extra}" if extra else SYSTEM

    def system_blocks(self) -> list[dict[str, Any]]:
        """The fixed prompt, then the user's custom instructions as their own block. The 1-hour ephemeral cache
        breakpoint sits on the last static block, keeping the system+schema prefix warm across sessions while
        leaving dynamic user blocks uncached."""
        blocks: list[dict[str, Any]] = [{"type": "text", "text": SYSTEM}]
        extra = self._custom_instructions()
        if extra:
            blocks.append({"type": "text", "text": INSTRUCTIONS_HEADER + extra})
        blocks[-1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
        return blocks

    def _headers(self) -> dict[str, str]:
        k = self.keys.get("anthropic")
        if k is None:
            raise ProviderError("no anthropic key", kind="auth")
        return {"x-api-key": k.reveal(), "anthropic-version": "2023-06-01"}

    def _openai_headers(self) -> dict[str, str]:
        k = self.keys.get("openai")
        if k is None:
            raise ProviderError("no openai key", kind="auth")
        return {"Authorization": f"Bearer {k.reveal()}"}

    def warm(self, m: BrainModel | None = None) -> float:
        if m is not None and m.provider == "openai_responses_ws":
            return self.ws.warm(self._openai_headers())
        return self.t.warm(self.endpoint, self._headers())

    def close_ws(self, *, force: bool = False) -> None:
        self.ws.close_all(force=force)

    def close(self) -> None:
        self.close_ws(force=True)

    def payload(self, m: BrainModel, user: str, max_tokens: int | None = None,
                images: Sequence[Frame] | None = None,
                *, stream: bool = False) -> dict[str, Any]:
        if m.provider == "openai_responses_ws":
            return self.openai_ws_event(m, user, max_tokens=max_tokens, images=images)
        content: str | list[dict[str, Any]] = user
        if images:  # screenshots first, then the request text (Anthropic's recommended order)
            content = [*image_blocks(images), {"type": "text", "text": user}]
        body: dict[str, Any] = {
            "model": m.model, "max_tokens": m.max_tokens if max_tokens is None else max_tokens,
            "system": self.system_blocks(),
            "thinking": m.thinking,
            "output_config": {"effort": m.effort, "format": {"type": "json_schema", "schema": PLAN_SCHEMA}},
            "messages": [{"role": "user", "content": content}], **m.extra,
        }
        if stream:
            body["stream"] = True
        return body

    def openai_ws_event(
        self,
        m: BrainModel,
        user: str,
        max_tokens: int | None = None,
        images: Sequence[Frame] | None = None,
    ) -> dict[str, Any]:
        """Build a ``response.create`` event for ``wss://api.openai.com/v1/responses``."""
        tier = check_openai_tier(m.service_tier)
        instructions = self.instructions_text()
        digest = hashlib.sha256(instructions.encode("utf-8")).hexdigest()[:16]
        content: list[dict[str, Any]] = [
            {
                "type": "input_image",
                "image_url": "data:image/jpeg;base64," + base64.b64encode(f.jpeg).decode(),
                "detail": "original",
            }
            for f in (images or ())
        ]
        content.append({"type": "input_text", "text": user})
        event: dict[str, Any] = {
            "type": "response.create",
            "model": m.model,
            "instructions": instructions,
            "input": [{"role": "user", "content": content}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "popoff_plan",
                    "schema": PLAN_SCHEMA,
                    "strict": False,
                }
            },
            "reasoning": {"effort": m.effort},
            "max_output_tokens": m.max_tokens if max_tokens is None else max_tokens,
            "store": False,
            "service_tier": tier,
            "prompt_cache_key": f"popoff-planner-{digest}",
            **m.extra,
        }
        check_openai_tier(event.get("service_tier"))
        return event

    def prewarm_cache(self, m: BrainModel = HAIKU) -> Usage:
        """Write the static system-prompt cache before the first utterance (a tiny reply)."""
        if m.provider == "openai_responses_ws":
            event = self.openai_ws_event(m, "(warm-up: no request)", max_tokens=64)
            usage_raw: dict[str, Any] = {}
            tier_echo = ""
            started = False
            first_ev_t: float | None = None
            err_code = ""
            err_msg = ""
            err_status: int | None = None
            t_req = time.perf_counter()

            def _on_ev(typ: str, obj: dict[str, Any]) -> None:
                nonlocal tier_echo, started, first_ev_t, err_code, err_msg, err_status
                if first_ev_t is None:
                    first_ev_t = time.perf_counter()
                resp = obj.get("response") if isinstance(obj.get("response"), dict) else None
                if resp is not None:
                    if resp.get("service_tier"):
                        tier_echo = str(resp["service_tier"])
                    if isinstance(resp.get("usage"), dict):
                        usage_raw.update(resp["usage"])
                if typ in ("response.created", "response.in_progress", "response.output_text.delta",
                           "response.output_text.done", "response.completed", "response.incomplete"):
                    started = True
                elif typ == "response.failed":
                    err = (resp or {}).get("error") or {}
                    if isinstance(err, dict):
                        err_code = str(err.get("code") or err.get("type") or "response_failed")
                        err_msg = str(err.get("message") or "")
                        if isinstance(err.get("status"), int):
                            err_status = err["status"]
                    else:
                        err_code = "response_failed"
                        err_msg = str(err)
                elif typ == "error":
                    err = obj.get("error") if isinstance(obj.get("error"), dict) else obj
                    if isinstance(err, dict):
                        err_code = str(err.get("code") or err.get("type") or "error")
                        err_msg = str(err.get("message") or "")
                        st = err.get("status") if err.get("status") is not None else obj.get("status")
                        if isinstance(st, int):
                            err_status = st
                    else:
                        err_code = "error"
                        err_msg = str(err)

            try:
                ttfb, total = self.ws.request(event, self._openai_headers(), stall_s=m.stall_s, on_event=_on_ev)
            except ProviderError as e:
                if started or usage_raw:
                    t_err = (time.perf_counter() - t_req) * 1000
                    ttfb_est = ((first_ev_t - t_req) * 1000) if first_ev_t is not None else t_err
                    usage = self._openai_usage(m, usage_raw, tier_echo, ttfb_est, t_err)
                    raise ProviderError(str(e), status=e.status, usage=usage, billed=True, kind=e.kind) from None
                raise
            usage = self._openai_usage(m, usage_raw, tier_echo, ttfb, total)
            if err_code:
                billed = bool(started or usage_raw)
                code_low = err_code.strip().lower()
                kind = ("transport" if code_low in _OPENAI_WS_RECONNECT_CODES
                        else ("auth" if (code_low in _OPENAI_AUTH_CODES or err_status in (401, 403))
                              else ("http" if err_status is not None else "")))
                raise ProviderError(
                    f"{m.id} warmup WS error ({err_code}): {err_msg}",
                    status=err_status,
                    usage=usage if billed else None,
                    billed=billed,
                    kind=kind,
                )
            return usage
        data, ttfb, total = self.t.post_json(self.endpoint, self._headers(), self.payload(m, "(warm-up: no request)", 16))
        return self._usage(m, data, ttfb, total)

    def _openai_usage(
        self,
        m: BrainModel,
        u: dict[str, Any] | None,
        tier_echo: str,
        ttfb: float,
        total: float,
        *,
        first_tok_ms: float = 0.0,
    ) -> Usage:
        u = u or {}
        in_tok = max(0, int(u.get("input_tokens") or 0))
        cached_tok = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        cached_tok = min(max(0, cached_tok), in_tok)
        uncached_in = max(0, in_tok - cached_tok)
        out_tok = max(0, int(u.get("output_tokens") or 0))
        reasoning_tok = max(0, int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0))
        base_usd = m.usd(uncached_in, 0, cached_tok, out_tok)
        eff_tier = (tier_echo or m.service_tier or "default").strip().lower()
        mult = 2.0 if eff_tier in ("fast", "priority") else 1.0
        return Usage(
            m.id, in_tok, out_tok, cached_tok, base_usd * mult, ttfb, total,
            first_tok_ms=first_tok_ms, reasoning_tok=reasoning_tok,
        )

    def _usage(
        self,
        m: BrainModel,
        data: dict[str, Any],
        ttfb: float,
        total: float,
        *,
        first_tok_ms: float = 0.0,
    ) -> Usage:
        u = data.get("usage") or {}
        inp, read = int(u.get("input_tokens") or 0), int(u.get("cache_read_input_tokens") or 0)
        write_total = int(u.get("cache_creation_input_tokens") or 0)
        out = int(u.get("output_tokens") or 0)
        cc = u.get("cache_creation")
        if isinstance(cc, dict) and ("ephemeral_1h_input_tokens" in cc or "ephemeral_5m_input_tokens" in cc):
            write_1h = int(cc.get("ephemeral_1h_input_tokens") or 0)
            write_5m = int(cc.get("ephemeral_5m_input_tokens") or 0)
            if write_total > write_1h + write_5m:
                write_5m += write_total - (write_1h + write_5m)
        else:
            write_1h = 0
            write_5m = write_total
        usd = m.usd(inp, write_5m, read, out, write_1h=write_1h)
        return Usage(m.id, inp + read + write_total, out, read, usd, ttfb, total, first_tok_ms=first_tok_ms)

    def _plan_openai_ws(
        self,
        m: BrainModel,
        user: str,
        images: Sequence[Frame] | None = None,
        *,
        on_say: Callable[[str], None] | None = None,
        on_first_step: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[Plan, Usage]:
        headers = self._openai_headers()
        event = self.openai_ws_event(m, user, images=images)
        parser = IncrementalPlanParser(on_say=on_say, on_first_step=on_first_step) if (on_say or on_first_step) else None
        text_parts: list[str] = []
        usage_raw: dict[str, Any] = {}
        tier_echo = ""
        started = False
        completed = False
        refused = False
        first_ev_t: float | None = None
        first_tok_t: float | None = None
        err_code = ""
        err_msg = ""
        err_status: int | None = None
        t_req = time.perf_counter()

        def _on_ev(typ: str, obj: dict[str, Any]) -> None:
            nonlocal tier_echo, started, completed, refused, first_ev_t, first_tok_t, err_code, err_msg, err_status
            now_ev = time.perf_counter()
            if first_ev_t is None:
                first_ev_t = now_ev
            resp = obj.get("response") if isinstance(obj.get("response"), dict) else None
            if resp is not None:
                if resp.get("service_tier"):
                    tier_echo = str(resp["service_tier"])
                if isinstance(resp.get("usage"), dict):
                    usage_raw.update(resp["usage"])
            if typ in ("response.created", "response.in_progress"):
                started = True
            elif typ == "response.output_text.delta":
                started = True
                chunk = obj.get("delta")
                if isinstance(chunk, str) and chunk:
                    if first_tok_t is None:
                        first_tok_t = now_ev
                    text_parts.append(chunk)
                    if parser is not None:
                        parser.feed(chunk)
            elif typ == "response.output_text.done":
                started = True
                full = obj.get("text")
                if not text_parts and isinstance(full, str) and full:
                    if first_tok_t is None:
                        first_tok_t = now_ev
                    text_parts.append(full)
                    if parser is not None:
                        parser.feed(full)
            elif typ in ("response.refusal.delta", "response.refusal.done"):
                started = True
                refused = True
            elif typ == "response.completed":
                started = True
                completed = True
                if resp is not None and not text_parts:
                    for item in resp.get("output") or ():
                        if not isinstance(item, dict):
                            continue
                        for part in item.get("content") or ():
                            if not isinstance(part, dict):
                                continue
                            if part.get("type") == "refusal":
                                refused = True
                            elif part.get("type") == "output_text" and isinstance(part.get("text"), str):
                                text_parts.append(part["text"])
            elif typ == "response.failed":
                err = (resp or {}).get("error") or {}
                if isinstance(err, dict):
                    err_code = str(err.get("code") or err.get("type") or "response_failed")
                    err_msg = str(err.get("message") or "")
                    if isinstance(err.get("status"), int):
                        err_status = err["status"]
                else:
                    err_code = "response_failed"
                    err_msg = str(err)
            elif typ == "response.incomplete":
                reason = str(((resp or {}).get("incomplete_details") or {}).get("reason") or "")
                err_code = f"incomplete:{reason}" if reason else "incomplete"
                err_msg = reason or "response incomplete"
            elif typ == "error":
                err = obj.get("error") if isinstance(obj.get("error"), dict) else obj
                if isinstance(err, dict):
                    err_code = str(err.get("code") or err.get("type") or "error")
                    err_msg = str(err.get("message") or "")
                    st = err.get("status") if err.get("status") is not None else obj.get("status")
                    if isinstance(st, int):
                        err_status = st
                else:
                    err_code = "error"
                    err_msg = str(err)

        try:
            ttfb, total = self.ws.request(event, headers, stall_s=m.stall_s, on_event=_on_ev)
        except ProviderError as e:
            if started:
                t_err = (time.perf_counter() - t_req) * 1000
                ttfb_est = ((first_ev_t - t_req) * 1000) if first_ev_t is not None else t_err
                ftok_est = ((first_tok_t - t_req) * 1000) if first_tok_t is not None else 0.0
                partial_u = dict(usage_raw)
                if not int(partial_u.get("output_tokens") or 0) and text_parts:
                    partial_u["output_tokens"] = max(1, sum(len(s) for s in text_parts) // 4)
                usage = self._openai_usage(m, partial_u, tier_echo, ttfb_est, t_err, first_tok_ms=ftok_est)
                raise ProviderError(str(e), status=e.status, usage=usage, billed=True, kind=e.kind) from None
            raise

        # Align first_tok_ms onto the same ws.send origin as ttfb/total (even across idle-socket reconnects).
        if first_tok_t is not None and first_ev_t is not None:
            first_tok_ms = max(ttfb, ttfb + (first_tok_t - first_ev_t) * 1000)
        elif first_tok_t is not None:
            first_tok_ms = max(0.0, (first_tok_t - t_req) * 1000)
        else:
            first_tok_ms = total if text_parts else 0.0
        usage = self._openai_usage(m, usage_raw, tier_echo, ttfb, total, first_tok_ms=first_tok_ms)
        billed = bool(started or usage_raw)
        if err_code:
            code_low = err_code.strip().lower()
            if code_low in _OPENAI_WS_RECONNECT_CODES:
                raise ProviderError(
                    f"{m.id} WS connection limit reached ({err_code}): {err_msg}",
                    status=err_status,
                    usage=usage if billed else None,
                    billed=billed,
                    kind="transport",
                )
            if code_low in ("timeout", "request_timeout"):
                raise ProviderError(
                    f"{m.id} WS error ({err_code}): {err_msg}",
                    usage=usage if billed else None,
                    billed=billed,
                    kind="timeout",
                )
            if code_low in _OPENAI_RETRYABLE_CODES or (err_status is not None and err_status in (500, 502, 503, 504, 529)):
                st = err_status if err_status is not None else (
                    503 if code_low in ("service_unavailable", "overloaded", "overloaded_error", "model_overloaded") else 500
                )
                raise ProviderError(
                    f"{m.id} WS error ({err_code}): {err_msg}",
                    status=st,
                    usage=usage if billed else None,
                    billed=billed,
                    kind="http",
                )
            if code_low in _OPENAI_AUTH_CODES or err_status in (401, 403):
                raise ProviderError(
                    f"{m.id} WS auth error ({err_code}): {err_msg}",
                    status=err_status or 401,
                    usage=usage if billed else None,
                    billed=billed,
                    kind="auth",
                )
            raise ProviderError(
                f"{m.id} WS error ({err_code}): {err_msg}",
                status=err_status,
                usage=usage if billed else None,
                billed=billed,
                kind="http" if err_status is not None else "",
            )
        if not completed:
            raise ProviderError(
                f"{m.id} WS stream ended without response.completed",
                usage=usage if billed else None,
                billed=billed,
                kind="transport",
            )
        try:
            if refused:
                raise ProviderError(f"{m.id} refused", usage=usage, billed=True)
            text = "".join(text_parts)
            return parse_plan(json.loads(text)), usage
        except ProviderError:
            raise
        except (json.JSONDecodeError, PlanError, TypeError, ValueError, AttributeError) as e:
            raise ProviderError(f"{m.id}: bad plan ({type(e).__name__}: {e})", usage=usage, billed=True) from None

    def plan(self, m: BrainModel, user: str, images: Sequence[Frame] | None = None, *,
             on_say: Callable[[str], None] | None = None,
             on_first_step: Callable[[dict[str, Any]], None] | None = None) -> tuple[Plan, Usage]:
        if m.provider == "openai_responses_ws":
            return self._plan_openai_ws(m, user, images=images, on_say=on_say, on_first_step=on_first_step)
        use_sse = self.stream and hasattr(self.t, "post_sse")
        bound = stall_timeout(m.stall_s)
        if not use_sse:
            body = self.payload(m, user, images=images)
            data, ttfb, total = post_json_bounded(self.t, self.endpoint, self._headers(), body, bound)
            usage = self._usage(m, data, ttfb, total, first_tok_ms=total)
            try:  # billed from here on: failures carry the usage
                if data.get("stop_reason") == "refusal":
                    raise ProviderError(f"{m.id} refused", usage=usage, billed=True)
                text = "".join(b.get("text", "") for b in data.get("content") or []
                               if isinstance(b, dict) and b.get("type") == "text")
                return parse_plan(json.loads(text)), usage
            except ProviderError:
                raise
            except (json.JSONDecodeError, PlanError, TypeError, ValueError, AttributeError) as e:
                raise ProviderError(f"{m.id}: bad plan ({type(e).__name__}: {e})", usage=usage, billed=True) from None

        body = self.payload(m, user, images=images, stream=True)
        parser = IncrementalPlanParser(on_say=on_say, on_first_step=on_first_step) if (on_say or on_first_step) else None
        text_parts: list[str] = []
        usage_acc: dict[str, Any] = {}
        stop_reason = ""
        started = False
        first_ev_t: float | None = None
        first_tok_t: float | None = None
        stream_err: str | None = None
        stream_err_type = ""
        t_req = time.perf_counter()

        def _on_ev(ev_name: str, obj: dict[str, Any]) -> None:
            nonlocal stop_reason, started, first_ev_t, first_tok_t, stream_err, stream_err_type
            now_ev = time.perf_counter()
            if first_ev_t is None:
                first_ev_t = now_ev
            etype = str(obj.get("type") or ev_name)
            if etype == "message_start":
                started = True
                msg = obj.get("message") or {}
                if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
                    usage_acc.update(msg["usage"])
            elif etype == "content_block_delta":
                delta = obj.get("delta") or {}
                if isinstance(delta, dict) and delta.get("type") == "text_delta":
                    chunk = str(delta.get("text") or "")
                    if chunk:
                        if first_tok_t is None:
                            first_tok_t = now_ev
                        text_parts.append(chunk)
                        if parser is not None:
                            parser.feed(chunk)
            elif etype == "message_delta":
                delta = obj.get("delta") or {}
                if isinstance(delta, dict) and delta.get("stop_reason"):
                    stop_reason = str(delta["stop_reason"])
                if isinstance(obj.get("usage"), dict):
                    for k, v in obj["usage"].items():
                        if v is not None:
                            usage_acc[k] = v
            elif etype == "error":
                err = obj.get("error") or {}
                if isinstance(err, dict):
                    stream_err_type = str(err.get("type") or "")
                    stream_err = f"{stream_err_type or 'error'}: {err.get('message', obj)}"
                else:
                    stream_err = str(err)

        try:
            if _accepts_timeout(self.t.post_sse):
                _events, ttfb, total = self.t.post_sse(self.endpoint, self._headers(), body, on_event=_on_ev,
                                                       timeout=bound)
            else:
                _events, ttfb, total = self.t.post_sse(self.endpoint, self._headers(), body, on_event=_on_ev)
        except ProviderError as e:
            if started:
                # Mid-stream transport failure after message_start: Anthropic already billed input/cache
                # (+ any streamed output tokens), so propagate partial Usage instead of settling $0.
                t_err = (time.perf_counter() - t_req) * 1000
                ttfb_est = ((first_ev_t - t_req) * 1000) if first_ev_t is not None else t_err
                ftok_est = ((first_tok_t - t_req) * 1000) if first_tok_t is not None else 0.0
                partial_u = dict(usage_acc)
                if not int(partial_u.get("output_tokens") or 0) and text_parts:
                    partial_u["output_tokens"] = max(1, sum(len(s) for s in text_parts) // 4)
                usage = self._usage(m, {"usage": partial_u}, ttfb_est, t_err, first_tok_ms=ftok_est)
                raise ProviderError(str(e), status=e.status, usage=usage, billed=True, kind=e.kind) from None
            raise
        if first_tok_t is not None and first_ev_t is not None:
            first_tok_ms = max(ttfb, ttfb + (first_tok_t - first_ev_t) * 1000)
        elif first_tok_t is not None:
            first_tok_ms = max(0.0, (first_tok_t - t_req) * 1000)
        else:
            first_tok_ms = total if text_parts else 0.0
        usage = self._usage(m, {"usage": usage_acc}, ttfb, total, first_tok_ms=first_tok_ms)
        if stream_err is not None:
            err_status = (529 if stream_err_type == "overloaded_error"
                          else (500 if stream_err_type == "api_error" else None))
            err_kind = "http" if err_status is not None else ""
            raise ProviderError(f"{m.id} stream error: {stream_err}", status=err_status,
                                usage=usage if started else None, billed=started, kind=err_kind)
        try:  # billed from here on: failures carry the usage
            if stop_reason == "refusal":
                raise ProviderError(f"{m.id} refused", usage=usage, billed=True)
            text = "".join(text_parts)
            return parse_plan(json.loads(text)), usage
        except ProviderError:
            raise
        except (json.JSONDecodeError, PlanError, TypeError, ValueError, AttributeError) as e:
            raise ProviderError(f"{m.id}: bad plan ({type(e).__name__}: {e})", usage=usage, billed=True) from None
