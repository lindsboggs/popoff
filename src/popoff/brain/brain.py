"""VoiceBrain: final transcript + desktop context + rolling history -> fast plans -> desktop actions.

* **One turn per utterance.** ``hear(text)`` starts a turn task. Each round: read the desk context (active window,
  open windows), ask ``claude-haiku-5-5`` for a plan, run its steps in order. ``done=false`` (or a failed step)
  re-plans with the results so far, up to ``max_rounds``.
* **Barge-in hold.** While the user is speaking (``hold_fn``: an utterance is open between gate onset and its final),
  a running plan starts no new step and fires no resolved click: it waits at the next step boundary (and inside the
  click gate, after the target is found and before any input). Interrupt phrases cancel it outright (the daemon).
* **A-then-B queue.** Listening never stops while a turn runs. A new utterance heard while a turn is still
  executing, verifying or recovering never cancels it or runs on top of it: it is queued and runs right after it
  (with that turn in its history, so "no, the one below it" still resolves). Side chatter planned as ``ignore``
  does nothing. Only stop words / mute / the kill switch / a human takeover (or a new command answering a pending
  confirmation) cut the running turn short.
* **Closed-loop verification.** Every step meant to visibly change the desktop or the app (clicks, drags, sliders,
  keys, scrolls, typing, and OS helpers that open / launch / focus / move / switch) is verified *after* its input
  is emitted (never delaying it): a step that silently did nothing (``settle=no_change``) or a detached launcher
  that exited non-zero is fed back into the replan loop with a "try another way (the app's own native UI)" hint,
  escalates to ``claude-sonnet-5-5`` if it happens again, and otherwise ends with a clear HUD message, never a
  silent "done". Non-visual steps (audio, clipboard, brightness, read tools, overlays) are never verified on screen.
* **Destructive gate.** A step the model marked ``destructive`` *or* that the local backstop flags
  (``plan.needs_confirm``: send / delete / pay / dangerous shell / Enter in a chat) waits in the ``confirm`` phase
  until the user says yes; "no" / "cancel" / a new command / ``Super+KP_Enter`` / 30 s timeout decline it. Clicks are
  gated *after* the target is resolved (so the HUD rings the exact button and its resolved label is checked too) and
  before any input (``DesktopEngine.step(gate=...)``).
* **Escalation.** Two failed steps or two unchanged screens in one turn buy exactly one ``claude-sonnet-5-5`` round.
* **Stalls.** Every planner call is bounded (``BrainModel.stall_s`` without a byte = stalled) and retried once on a
  fresh connection with an honest HUD note; a speculative plan still in flight is joined for at most
  ``SPEC_JOIN_MAX_AGE_S`` of its age before the turn plans fresh.
* **Money.** Every model call reserves its worst case on the ``SpendMeter`` first; a full meter stops the turn.
* **Telemetry.** ``metrics`` on the bus per turn: speech-end -> first action ms, plan ms, $ turn / session.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import inspect
import json
import os
import re
import threading
import time
import traceback
import weakref
from collections import deque
from datetime import datetime
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlsplit

from ..actuate.actuator import GuardFailed, Paused
from ..config import DEFAULT_PLANNER
from ..core.bus import EngineEvent, EventBus
from ..core.epoch import EpochClock, StaleEpoch
from ..core.types import GRect, StepResult, Usage
from ..core.verify import EFFECT_DESKTOP, expects_visible_change, step_effect
from ..hud.model import answer_card_ms
from ..hypr.geometry import describe_monitors
from ..models.creds import redact as redact_secrets
from ..models.http import ProviderError
from ..tier0.apps import matching_clients, resolve_client
from .commands import match_local
from .fastlane import fast_settle_mode, match_direct_click, match_edit_keys
from .llm import (HAIKU, SONNET, SYSTEM, BrainLLM, BrainModel, default_escalation_model, image_tokens,
                  planner_model)
from .perceive import Perception, ScreenNeed, clock_line, compact_ui, screen_need
from .plan import (ANNOTATION_LABEL_MAX, DESTRUCTIVE_TARGET, OVERLAY_OPS, SAY_MAX, WAIT_FOR_DEFAULT_MS,
                   WAIT_FOR_MAX_MS, Plan, Step, clip_words, confirm_reply, element_name, needs_confirm,
                   parse_cid_target, parse_confirm_reply, parse_plan, resolve_type_mode, wants_append, weak_yes)
from .region import parse_region_target, project_region_point
from .router import is_complex_workflow, route_initial_model
from .spend import BudgetExceeded, SpendMeter, Tab, open_tab
from .target_window import NOT_OPEN, TargetDecision, TargetWindowRouter, is_private_window, safe_window_title
from .walkthrough import (WALKTHROUGH_IDLE_TIMEOUT_S, Walkthrough, _find_item_index, apply_checks,
                          checklist_items_payload, context_line, is_expired, normalize, overlay_ids,
                          start_walkthrough, touch, with_highlight)
from ..voice.turn_decider import RunningTurnBrief

Phase = str  # "idle" | "thinking" | "acting" | "confirm"
Gate = Callable[[StepResult], Awaitable[bool]]
STEP_RESERVE_USD = 0.02  # worst case of one engine step (decider + up to 2 vision grounder calls on 2A crop-and-zoom)
ASK_FALLBACK = "Not sure how — say it another way?"
# an imperative aimed at the screen: never dropped as side chatter on the model's first say-so
DIRECT_COMMAND = re.compile(
    r"^\W*(?:(?:hey\s+)?pop\s*off\W+)?(?:please\s+|now\s+|okay\s+|ok\s+)?(click|double[- ]click|right[- ]click|"
    r"middle[- ]click|hover|drag|tap|press|hit|select|scroll|type|open|launch|start|close|move|put|send|"
    r"switch to|go to|focus|pause|play|mute|unmute|minimi[sz]e|maximi[sz]e|full\s*screen|float|unfloat|split|"
    r"toggle|check|uncheck|show me|point (?:at|to)|where'?s|where is|find)\b", re.I)

MAX_NO_CHANGE_REPLANS = 2  # silent no-op recovery: replan once, then once more on the frontier model, then explain
# a turn whose round 1 waits on an in-flight speculative plan never waits past this age of that request: a stalled
# speculative call must not hold the real turn hostage (live 2026-12-16: a cold Haiku stalled 13.7 s)
SPEC_JOIN_MAX_AGE_S = 3.5
ROUTE_CACHE_TTL_S = 10.0  # a target-window verdict is reused (speculation -> turn) for this long
ROUTE_CACHE_MAX = 8
MAX_QUEUED_TURNS = 3
_POINTER_LABEL_OPS = frozenset({"click", "right_click", "double_click", "triple_click", "middle_click", "hover", "drag",
                                "point", "annotate", "slider"})
_CLICK_STEP_OPS = ("click", "right_click", "double_click", "triple_click", "middle_click")
_MOD_WORD = {"shift": "Shift", "ctrl": "Ctrl", "alt": "Alt", "super": "Super"}
# Teaching / guidance requests ("where do I turn on dark mode?", "show me how to ..."): PopOff points, never acts
TEACHING = re.compile(
    r"^\W*(?:(?:hey\s+)?pop\s*off\W+)?(?:(?:please|can you|could you)\s+)?(?:"
    r"where\s+(?:is|are|do|does|can|could|would|should|did)\b|where'?s\b|"
    r"how\s+(?:do|can|could|would|should)\s+(?:i|you|we|one)\b|"
    r"show\s+me\s+(?:how|where)\b|teach\s+me\b|walk\s+me\s+through\b|guide\s+me\b|"
    r"point\s+(?:out|at|to)\b|what'?s\s+the\s+way\s+to\b)", re.I)
# in a teaching turn only strictly read-only fast paths run; pointer ops become annotations, desktop-mutating ops are skipped
_TEACH_ALLOWED_FAST = frozenset({"list_tabs", "read_clipboard", "audio_devices"})
_TEACH_TO_RING = frozenset({"click", "right_click", "double_click", "triple_click", "middle_click", "hover", "drag",
                            "slider"})
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)")
_SAY_CARD_ID = "say-card"
_STREAM_SAY_THROTTLE_S = 0.06  # >= 60 ms between HUD IPC streaming answer updates
_STREAM_SAY_MIN_CHARS = 12
_SPEC_MAX_PER_UTT = 2  # hard per-utterance cap on speculative read-only Haiku calls


def speculative_planning_enabled(env: dict[str, str] | None = None) -> bool:
    """Enabled by default; set ``POPOFF_SPECULATIVE_PLAN=0`` to disable speculative partial planning."""
    src = os.environ if env is None else env
    raw = str(src.get("POPOFF_SPECULATIVE_PLAN", "1")).strip().lower()
    return raw not in ("0", "false", "no", "off")


@dataclass
class SpeculativePlan:
    """Read-only Haiku plan pre-computed on a stable partial; committed ONLY on exact text + window + read_gen match."""

    norm_text: str
    raw_text: str
    model_id: str
    plan: Plan
    usage: Usage
    percept: Perception | None
    ctx: DeskContext
    window_address: str
    window_title: str
    read_gen: int
    created_at: float
    ttl_s: float = 10.0

    def matches(self, norm_text: str, win_addr: str, win_title: str, read_gen: int, model_id: str,
                now: float | None = None) -> bool:
        from ..voice.turn_decider import compact_turn_text
        t = time.monotonic() if now is None else now
        if (t - self.created_at) > self.ttl_s:
            return False
        if compact_turn_text(self.norm_text) != compact_turn_text(norm_text) or self.model_id != model_id:
            return False
        if self.window_address != win_addr or self.window_title != win_title:
            return False
        if self.read_gen >= 0 and read_gen >= 0 and self.read_gen != read_gen:
            return False
        if (self.read_gen >= 0) != (read_gen >= 0):
            return False
        return True


@dataclass
class Win:
    cls: str
    title: str
    workspace: str = ""
    address: str = ""
    rect: list[int] | None = None


@dataclass
class DeskContext:
    active: Win | None
    monitor: str = ""
    windows: list[Win] = field(default_factory=list)
    cursor: list[int] | None = None
    monitors: list[str] = field(default_factory=list)


@dataclass
class Outcome:
    ok: bool
    detail: str = ""
    rect: GRect | None = None
    label: str = ""
    settle: str = ""
    usd: float = 0.0
    declined: bool = False
    acted: bool = False  # input was emitted (for the first-action latency)
    duplicate: bool = False  # resolved to the element the user already approved this turn: skipped, not re-asked
    acted_at: float | None = None  # monotonic time the input was emitted (verification runs after it)


class Desk(Protocol):
    """What the brain needs from the desktop. ``EngineDesk`` drives the real ``DesktopEngine``."""

    epoch: EpochClock
    dry: bool

    def context(self) -> DeskContext: ...
    def cancel(self, reason: str) -> int: ...
    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Gate | None,
                    bill: Tab | None = None) -> Outcome: ...
    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome: ...
    async def type_text(self, text: str, epoch: int, mode: str = "insert") -> Outcome: ...
    async def key(self, keys: list[str], epoch: int) -> Outcome: ...
    async def scroll(self, amount: int, epoch: int, target: str = "", bill: Tab | None = None) -> Outcome: ...


@dataclass(frozen=True)
class ActiveTurnBrief(RunningTurnBrief):
    """Running-turn snapshot returned by ``VoiceBrain.running_brief()``, carrying the live task handle for steering."""

    task: asyncio.Task[None] | None = field(default=None, repr=False, compare=False)


@dataclass
class _ActiveTurn:
    """Explicit active-turn record kept separate from ``_queue`` (Blueprint #1)."""

    task: asyncio.Task[None] | None
    turn_id: int
    request: str
    turn: Turn | None = None
    current_action: str = ""
    active_app: str = ""


@dataclass
class _Queued:
    """A follow-up utterance that arrived while an earlier request was still running / verifying / recovering: it
    runs right after that one finishes (A-then-B), never on top of it."""

    text: str
    spoken_at: float | None
    pre_executed: list[str]
    pre_executed_steps: list[Any]
    resume_on_command: bool
    prev: asyncio.Task[None] | None
    pause_gen: int = 0  # the desk's pause generation when it was heard: a takeover / pause since then drops it
    utt_id: int | None = None  # the utterance it came from (only a newer transcript of the same one replaces it)
    queued_at: float = field(default_factory=time.monotonic)
    started: bool = False
    task: asyncio.Task[None] | None = None
    steered: bool = False
    steer_origin: str = ""
    steer_did: list[str] = field(default_factory=list)


@dataclass
class Turn:
    said: str
    did: list[str] = field(default_factory=list)
    note: str = ""
    app: str = ""  # concise active window label (cls + clipped title)
    screen: str = ""  # concise scrubbed screen/task summary for cross-turn coherence


MEMORY_CHAR_BUDGET = 2400  # hard cap for rendered Recent: session memory across up to 12 turns
_SECRET_KV_RE = re.compile(
    r"(?i)\b(password|passwd|passphrase|passcode|pin|secret|token|api[-_ ]?key|cvv|ssn|master[-_ ]?key)"
    r"(\s*(?:is|=|:|to)\s*)(\S+)",
)
_SENSITIVE_WINDOW_RE = re.compile(
    r"(?i)\b(1password|bitwarden|keepass|vault|password|pinentry|polkit|keyring|passphrase|sign[- ]?in|log[- ]?in)\b"
)


def _scrub_memory(text: str) -> str:
    """Scrub API keys, bearer tokens, and password-like values before storing/injecting cross-turn memory."""
    if not text:
        return ""
    s = redact_secrets(text)
    s = _SECRET_KV_RE.sub(r"\1\2[REDACTED]", s)
    return s


def _step_sig(st: Step) -> tuple[Any, ...]:
    """Normalized structural signature for repeated-plan stuck-loop detection (P5.3)."""
    return (
        st.op,
        st.fast,
        " ".join(st.target.lower().split()),
        " ".join(st.to.lower().split()),
        tuple(round(v, 3) for v in st.at) if st.at is not None else None,
        tuple(round(v, 3) for v in st.to_at) if st.to_at is not None else None,
        tuple((round(p[0], 3), round(p[1], 3)) for p in st.path) if st.path else (),
        tuple(k.lower() for k in st.keys),
        st.text[:60],
        st.amount,
        st.delta,
        st.dx,
        st.dy,
        json.dumps(st.args, sort_keys=True) if st.args else "",
    )


def _fast_dedup_key(st: Step) -> tuple[str, str, str] | None:
    """Canonical key for code-level dedup of speculatively executed safe navigation steps (M1)."""
    if st.op != "fast" or not st.fast:
        return None
    if st.fast == "workspace":
        return ("fast", "workspace", str(st.args.get("id", "")).strip().lower())
    if st.fast == "focus_monitor":
        return ("fast", "focus_monitor", str(st.args.get("monitor") or st.args.get("target") or "").strip().lower())
    if st.fast == "switch_tab":
        q = str(st.args.get("query") or st.args.get("title") or st.args.get("index") or "").strip().lower()
        return ("fast", "switch_tab", q)
    if st.fast in ("focus_window", "launch_app"):
        who = str(st.args.get("app") or st.args.get("label") or st.args.get("address") or "").strip().lower()
        return ("fast", st.fast, who)
    return None


_MODAL_PROMPT_LINE_RE = re.compile(
    r"\b(are you sure|permanently\s+(?:delete|remove|erase)|delete\s+permanently|cannot\s+be\s+undone|"
    r"confirm\s+(?:delete|deletion|remove|removal|erase|format|overwrite|discard|reset)|"
    r"overwrite\s+(?:existing|this|the)\s+file|discard\s+(?:unsaved|all)\s+changes|"
    r"erase\s+(?:disk|drive|all)|format\s+(?:disk|drive|partition))\b",
    re.I,
)
_MODAL_CANCEL_BTN_RE = re.compile(r"\b(?:push )?button\s+'cancel'", re.I)


def _extract_dialog_hint(percept: Perception) -> str:
    """Extract ONLY genuine modal/confirm/alert dialog evidence from ``percept`` (H2).

    Never feeds main-window menu bars (Google Docs' Format menu, Dolphin's Delete menu item) or ordinary
    page prose into the Enter-on-destructive-dialog backstop.
    """
    bits: list[str] = []
    if percept.text:
        for line in percept.text.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith(("[dialog]", "[alert]")) or _MODAL_PROMPT_LINE_RE.search(s):
                bits.append(s[:200])
    # A small modal dialog (<= 12 controls) with a Cancel button and a destructive confirm button
    if percept.ui and (percept.ui_count is None or percept.ui_count <= 12):
        joined = "; ".join(percept.ui)
        if _MODAL_CANCEL_BTN_RE.search(joined) and _MODAL_PROMPT_LINE_RE.search(joined):
            bits.append(joined[:300])
    return "\n".join(bits)


@dataclass
class TurnMetrics:
    text: str
    plan_ms: list[float] = field(default_factory=list)
    first_action_ms: float | None = None
    total_ms: float = 0.0
    usd: float = 0.0
    models: list[str] = field(default_factory=list)
    cache_read: int = 0
    rounds: int = 0
    steps: int = 0
    outcome: str = ""
    prefocus: str = ""  # the window class focused before Round 1 by target-window routing ("" = none)


def _prefocus_ok(out: Outcome) -> bool:
    """A pre-focus counts only when the switch was verified (``ok`` with ``settle=no_change`` did nothing)."""
    return out.ok and out.settle not in ("no_change", "failed")


def _retrieve(t: asyncio.Task[Any]) -> None:
    """Done-callback for a task nobody may await (its turn ended first): never log 'exception never retrieved'."""
    if not t.cancelled():
        with contextlib.suppress(BaseException):
            t.exception()


def _cap(s: str) -> str:
    s = s.strip()
    for art in ("the ", "a ", "an "):
        if s.lower().startswith(art):
            s = s[len(art):]
            break
    return s[:1].upper() + s[1:] if s else s


def phrase(step: Step) -> str:
    """HUD verb phrase for the Acting subtitle (``Clicking Reply``, ``Switching to Discord``)."""
    _, raw_target = parse_cid_target(step.target)
    t = _cap(raw_target or step.label).removesuffix(" button").removesuffix(" Button")
    mods = "+".join(_MOD_WORD.get(m, m) for m in step.modifiers)
    if mods and step.op in ("click", "right_click", "double_click", "triple_click", "middle_click"):
        verb = {"click": "click", "right_click": "right-click", "double_click": "double-click",
                "triple_click": "triple-click", "middle_click": "middle-click"}[step.op]
        return f"{mods}+{verb}ing {t}".strip() if t else f"{mods}+{verb}ing"
    if step.op == "click":
        return f"Clicking {t}" if t else "Clicking"
    if step.op == "triple_click":
        return f"Triple-clicking {t}" if t else "Triple-clicking"
    if step.op == "look":
        return f"Looking at {t}" if t else "Looking at the screen"
    if step.op == "right_click":
        return f"Right-clicking {t}" if t else "Right-clicking"
    if step.op == "double_click":
        return f"Double-clicking {t}" if t else "Double-clicking"
    if step.op == "middle_click":
        return f"Middle-clicking {t}" if t else "Middle-clicking"
    if step.op == "hover":
        return f"Hovering over {t}" if t else "Hovering"
    if step.op == "drag":
        dst = _cap(step.to) if step.to else ""
        btn_verb = f"{step.button.capitalize()}-dragging" if step.button and step.button != "left" else "Dragging"
        verb = f"{mods}+{btn_verb.lower()}" if mods else btn_verb
        if t and dst:
            return f"{verb} {t} to {dst}"
        return f"{verb} {t}" if t else verb
    if step.op == "point":
        return f"Pointing at {t}" if t else "Pointing"
    if step.op == "annotate":
        return f"Marking {t}" if t else "Showing a note"
    if step.op == "checklist":
        return "Showing the steps"
    if step.op == "check":
        return f"Checking off {t}" if t else "Checking off a step"
    if step.op == "overlay_style":
        return "Restyling the overlay"
    if step.op == "clear_overlay":
        return "Clearing the overlay"
    if step.op == "type":
        return "Typing"
    if step.op == "key":
        base = ("Holding " if step.hold_ms > 0 else "Pressing ") + "+".join(k[:1].upper() + k[1:] for k in step.keys)
        return f"{base} ×{step.amount}" if step.amount > 1 else base
    if step.op == "scroll":
        if step.dx and not step.amount:
            base = "Scrolling left" if step.dx < 0 else "Scrolling right"
        else:
            base = "Scrolling up" if step.amount < 0 else "Scrolling down"
        return f"{base} in {t}" if t else base
    if step.op == "slider":
        if step.delta is not None:
            dir_w = "up" if step.delta > 0 else "down"
            return f"Turning {t} {dir_w}" if t else f"Turning slider {dir_w}"
        return f"Setting {t} to {step.amount}%" if t else f"Setting slider to {step.amount}%"
    if step.op == "wait":
        return "Waiting"
    if step.op == "wait_for":
        return f"Waiting for {_cap(step.target)}" if step.target else "Waiting for screen change"
    a = step.args
    if step.fast == "focus_window":
        return f"Switching to {_cap(str(a.get('app') or a.get('label') or ''))}"
    if step.fast == "focus_monitor":
        return f"Focusing {_cap(str(a.get('monitor', '') or 'monitor'))}"
    if step.fast == "workspace":
        return f"Switching to workspace {a.get('id', '')}"
    if step.fast == "move_window":
        who = _cap(str(a.get("app") or a.get("window") or "window"))
        if a.get("monitor"):
            return f"Moving {who} to {a['monitor']}"
        if a.get("workspace") is not None:
            return f"Moving {who} to workspace {a['workspace']}"
        return f"Moving {who}"
    if step.fast == "launch_app":
        app = _cap(str(a.get("app", "")))
        mon = str(a.get("monitor") or "").strip()
        return f"Opening {app} on {mon}" if mon else f"Opening {app}"
    if step.fast == "window_action":
        act = str(a.get("action") or "").lower()
        d = str(a.get("direction") or "").lower()
        if act in ("swap", "focus", "move") and d:
            return {"swap": "Swapping window", "focus": "Focusing window", "move": "Moving window"}[act] + f" {d}"
        if act == "resize" and d:
            return f"Making window {d}"
        return {"close": "Closing window", "fullscreen": "Toggling fullscreen", "maximize": "Maximizing window",
                "float": "Toggling float", "split": "Toggling split", "resize": "Resizing window",
                "pin": "Pinning window", "center": "Centering window", "group": "Toggling window group",
                "group_next": "Next window in group", "group_prev": "Previous window in group",
                "special": "Toggling scratchpad", "move_special": "Moving window to scratchpad"}.get(act, "Updating window")
    if step.fast == "media":
        act = str(a.get("action") or "play_pause").lower()
        return {"play": "Playing media", "pause": "Pausing media", "next": "Next track",
                "previous": "Previous track"}.get(act, "Toggling playback")
    if step.fast == "nightlight":
        st = str(a.get("state") or "toggle").lower()
        return {"on": "Turning night light on", "off": "Turning night light off"}.get(st, "Toggling night light")
    if step.fast == "open_path":
        raw = str(a.get("path") or "").rstrip("/")
        return f"Opening {raw.rsplit('/', 1)[-1] or raw or 'folder'}"
    if step.fast == "mic_mute":
        m = a.get("mute", True)
        return "Toggling microphone" if m == "toggle" else ("Muting microphone" if m else "Unmuting microphone")
    if step.fast == "audio_devices":
        return "Listing audio devices"
    if step.fast == "audio_device":
        kind = "input" if str(a.get("kind") or "").lower() == "input" else "output"
        return f"Switching {kind} to {_cap(str(a.get('device') or ''))}".strip()
    if step.fast == "brightness":
        if a.get("delta") is not None:
            return "Turning brightness up" if int(a["delta"]) > 0 else "Turning brightness down"
        return f"Setting brightness to {a.get('percent', '')}%"
    if step.fast == "screenshot":
        return "Taking a screenshot"
    if step.fast == "screenrecord":
        act = str(a.get("action") or "toggle").lower()
        return {"start": "Starting screen recording", "stop": "Stopping screen recording"}.get(
            act, "Toggling screen recording")
    if step.fast == "switch_tab":
        q = str(a.get("query") or a.get("title") or "").strip()
        idx = a.get("index")
        if q:
            return f"Switching to {_cap(q)} tab"
        if idx is not None:
            return f"Switching to tab {idx}"
        return "Switching Chrome tab"
    if step.fast == "list_tabs":
        return "Checking Chrome tabs"
    if step.fast == "read_clipboard":
        return "Reading the selection" if step.args.get("primary") else "Reading the clipboard"
    if step.fast == "app_audio":
        who = _cap(str(a.get("app") or a.get("window") or "app"))
        if a.get("percent") is not None:
            return f"Setting {who} volume to {a['percent']}%"
        if a.get("delta") is not None:
            d = int(a["delta"])
            return f"Turning {who} {'up' if d > 0 else 'down'}"
        return f"{'Muting' if a.get('mute', True) else 'Unmuting'} {who}"
    if step.fast == "open_url":
        host = urlsplit(str(a.get("url", ""))).netloc or str(a.get("url", ""))
        return f"Opening {host.removeprefix('www.')}"
    if step.fast == "set_volume":
        if a.get("delta") is not None:
            d = int(a["delta"])
            return "Turning volume up" if d > 0 else "Turning volume down"
        return f"Setting volume to {a.get('percent', '')}%"
    if step.fast == "mute":
        return "Muting audio" if a.get("mute", True) else "Unmuting audio"
    if step.fast == "copy_text":
        return "Copying text"
    if step.fast == "qs_ipc":
        return f"Running {a.get('target', '')} {a.get('function', '')}".strip()
    if step.fast == "session":
        act = str(a.get("action") or "").strip().lower()
        return {
            "sleep": "Going to sleep",
            "dictation_on": "Starting dictation",
            "dictation_off": "Stopping dictation",
            "tts_on": "Turning voice replies on",
            "tts_off": "Turning voice replies off",
        }.get(act, "Updating session")
    return step.label or step.op.capitalize()


_EXC_PREFIX = re.compile(r"^(?:(?:[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Refused|Failed))|tier0 failed|guard):\s*")
_NO_WIN_RE = re.compile(r"^no open window matches ['\"]?(.+?)['\"]?$", re.I)
_ACTIVE_WIN_WORDS = frozenset({"", "this", "this window", "current", "current window", "active", "active window",
                               "it", "window"})
_ALREADY_FOCUS_RE = re.compile(r"^\W*(?:focus|switch to|go to|show|bring up)\s+(?:the\s+)?(.+?)\s*(?:window)?\s*[.!?]*$", re.I)
_ALREADY_WS_RE = re.compile(r"^\W*(?:go to|switch to|show)\s+workspace\s+(\d+)\s*[.!?]*$", re.I)
_EXPLICIT_SYS_AUDIO = re.compile(r"\b(system|pc|computer|master|desktop|overall)\b", re.I)
_AUDIO_WORD_RE = re.compile(r"\b(volume|mute|unmute|louder|quieter|softer|sound|audio)\b", re.I)
_NON_SYS_AUDIO_TARGET = re.compile(
    r"\b(tab|stream|video|player|twitch|youtube|spotify|discord|chrome|firefox|vlc|mpv|steam|slider)\b",
    re.I,
)


def _close_label(win: Win) -> str:
    """Confirmation label naming the actual resolved window (never the unverified spoken alias)."""
    cls_leaf = win.cls.strip().rsplit(".", 1)[-1] if win.cls.strip() else ""
    title_seg = re.split(r"\s+[-–—|·]\s+", win.title.strip())[0].strip() if win.title.strip() else ""
    if title_seg and cls_leaf and title_seg.lower() != cls_leaf.lower() and cls_leaf.lower() not in title_seg.lower():
        name = f"{cls_leaf} ({title_seg})"
    else:
        name = title_seg or cls_leaf or "window"
    return clip_words(f"Close {name}")


def _already_satisfied_note(text: str, ctx: DeskContext) -> str | None:
    """When round 1 returns done=True with empty steps because the target is already focused/active, avoid a false
    'Couldn't do that' error."""
    if ctx.active is None:
        return None
    if m := _ALREADY_WS_RE.match(text):
        if ctx.active.workspace == m.group(1):
            return f"Already on workspace {m.group(1)}"
    if m := _ALREADY_FOCUS_RE.match(text):
        q = m.group(1).strip().lower()
        cls_low = ctx.active.cls.lower()
        leaf = cls_low.rsplit(".", 1)[-1]
        if q and (q == cls_low or q == leaf or q.replace(" ", "") == leaf or q in ctx.active.title.lower()):
            return f"Already on {leaf or ctx.active.cls}"
    return None


def _friendly_failure(step: Step | None, detail: str) -> str:
    """Turn a raw step failure detail into a concise, plain-English HUD pill message (zero jargon or stack traces)."""
    msg = " ".join((detail or "").strip().splitlines()[:1]).strip()
    for _ in range(4):
        stripped = _EXC_PREFIX.sub("", msg).strip()
        if stripped == msg:
            break
        msg = stripped
    low = msg.lower()
    if not msg:
        return "Couldn't finish that"
    if "escape the isolated session" in low:
        return "Blocked in isolated mode"
    if "input disabled" in low:
        return "Live input is off"
    if low.startswith("target not found (low confidence"):
        if step is not None and step.target:
            name = element_name(step.target) or step.target
            return clip_words(f"Not sure where {name} is", 60)
        return "Not sure where that is"
    if low == "target not found":
        if step is not None and step.target:
            name = element_name(step.target) or step.target
            return clip_words(f"Couldn't find {name}", 60)
        return "Couldn't find that on screen"
    if m := _NO_WIN_RE.match(msg):
        return clip_words(f"Couldn't find {m.group(1)}", 60)
    if low == "no active window":
        return "No active window"
    # Keep already-clean plain-English messages produced by Tier 0 / engine
    if any(low.startswith(p) for p in ("couldn't ", "no chrome tab", "no active window", "no audio", "no media",
                                       "no active audio", "chrome ", "need a", "unknown window action")):
        return clip_words(msg, 60)
    return "Couldn't finish that"


def _no_change_failure(step: Step | None) -> str:
    """HUD pill for a request PopOff gave up on because its actions verifiably changed nothing on screen."""
    if step is None:
        return "Tried, but nothing changed on screen"
    ph = phrase(step)
    ph = ph[:1].lower() + ph[1:] if ph else "that"
    return clip_words(f"Tried, but {ph} changed nothing", 60)


_NO_CHANGE_HINT = ("(VERIFY FAILED: that step finished but verifiably changed nothing — it silently did nothing. Do NOT "
                   "repeat it. Try a different approach: operate the app's own visible native UI (its address bar, "
                   "menus, buttons, keyboard shortcuts, context menus), hover or right-click first, or return no steps "
                   "and a short say explaining why it can't be done. If the request is already satisfied on screen, "
                   "return empty steps with done=true.)")


def _same_rect(a: GRect, b: GRect) -> bool:
    """Same on-screen element: each centre lies inside the other (a re-ground of one button jitters a few px)."""
    return a.contains(b.center) and b.contains(a.center)


_RESOLVED_NAME = re.compile(r"""^[a-z ]+ (['"])(.+?)\1""")


def _resolved_phrase(st: Step, res: StepResult, why: str) -> str:
    """A confirm phrase for a click names the element it really resolved to ("Reset all preferences"), unless the
    model gave its own short action label."""
    if st.op not in ("click", "double_click", "triple_click", "middle_click") or (st.label and len(st.label.split()) <= 5):
        return why
    m = _RESOLVED_NAME.match(res.target_label or "")
    if m is None or not m.group(2).strip():
        return why
    name = element_name(m.group(2))
    verb = {"double_click": "Double-click", "triple_click": "Triple-click",
            "middle_click": "Middle-click"}.get(st.op, "Click")
    return clip_words(name[:1].upper() + name[1:] if DESTRUCTIVE_TARGET.search(name) else f"{verb} {name}")


READ_FAST = frozenset({"list_tabs", "read_clipboard", "audio_devices", "qs_ipc"})  # fast paths whose *output* is the point
READ_DETAIL_MAX = 1500


def summary(step: Step, out: Outcome) -> str:
    what = step.describe()
    if out.duplicate:
        return f"{what}: already done (it is the element the user just approved)"
    if out.declined:
        return f"{what}: DECLINED by user"
    if not out.ok:
        return f"{what}: FAILED ({out.detail[:160]})"
    if (step.op == "fast" and step.fast in READ_FAST) or step.op == "look":
        # a read tool's result is what the next round plans from (open tabs, clipboard text): never drop it
        detail = " ".join(out.detail.split()) if step.op == "fast" and step.fast == "list_tabs" else out.detail
        return f"{what}: ok -> {detail[:READ_DETAIL_MAX]}"
    tail = f" -> {out.label}" if out.label and step.op in _POINTER_LABEL_OPS else ""
    if out.settle == "no_change" and expects_visible_change(step):
        if step_effect(step) == EFFECT_DESKTOP:
            tail += " (settle=no_change: VERIFIED NOTHING HAPPENED — no window opened, focused, retitled or changed; " \
                    "it silently did nothing)"
        else:
            tail += " (settle=no_change: screen unchanged)"
    elif out.settle == "pending":
        tail += " (still starting: no window yet)"
    return f"{what}: ok{tail}"


def _serialize_plan(plan: Plan) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    for s in plan.steps:
        d: dict[str, Any] = {"op": s.op}
        if s.label:
            d["label"] = s.label
        if s.target:
            d["target"] = s.target
        if s.to:
            d["to"] = s.to
        if s.at is not None:
            d["at"] = [s.at[0], s.at[1]]
        if s.to_at is not None:
            d["to_at"] = [s.to_at[0], s.to_at[1]]
        if s.path:
            d["path"] = [[p[0], p[1]] for p in s.path]
        if s.text:
            d["text"] = s.text
        if s.keys:
            d["keys"] = list(s.keys)
        if s.fast:
            d["fast"] = s.fast
        if s.args:
            d["args"] = dict(s.args)
        if (s.amount and not (s.op == "key" and s.amount == 1)) or (s.op == "slider" and s.delta is None):
            d["amount"] = s.amount
        if s.modifiers:
            d["modifiers"] = list(s.modifiers)
        if s.button and s.button != "left":
            d["button"] = s.button
        if s.hold_ms:
            d["hold_ms"] = s.hold_ms
        if s.delta is not None:
            d["delta"] = s.delta
        if s.dx:
            d["dx"] = s.dx
        if s.dy:
            d["dy"] = s.dy
        if s.destructive:
            d["destructive"] = True
        if s.append:
            d["append"] = True
        if s.mode:
            d["mode"] = s.mode
        if s.quote:
            d["quote"] = s.quote
        if s.nth != 1:
            d["nth"] = s.nth
        if s.to_quote:
            d["to_quote"] = s.to_quote
        if s.to_nth != 1:
            d["to_nth"] = s.to_nth
        for k in ("kind", "status", "color", "bg", "size", "anchor"):
            if getattr(s, k):
                d[k] = getattr(s, k)
        if s.ann_id:
            d["id"] = s.ann_id
        if s.number is not None:
            d["number"] = s.number
        if s.items:
            d["items"] = list(s.items)
        steps.append(d)
    out_p: dict[str, Any] = {"say": plan.say, "done": plan.done, "ignore": plan.ignore, "steps": steps}
    if plan.walk:
        out_p["walk"] = plan.walk
    return out_p


class VoiceBrain:
    recorder: Any = None

    def __init__(self, desk: Desk, llm: BrainLLM, bus: EventBus, spend: SpendMeter,
                 on_phase: Callable[[Phase], None] | None = None, max_rounds: int = 4,
                 confirm_timeout_s: float = 30.0, history: int = 12, fast: BrainModel | None = None,
                 escalation: BrainModel | None = None, recorder: Any = None, fast_lane: bool = True,
                 complex_max_rounds: int = 10,
                 speculative_planning: bool | None = None,
                 target_router: TargetWindowRouter | None = None) -> None:
        self.desk = desk
        self.llm = llm
        self.bus = bus
        self.spend = spend
        self.on_phase = on_phase
        self.max_rounds = max_rounds
        self.complex_max_rounds = max(max_rounds, complex_max_rounds)
        self.confirm_timeout_s = confirm_timeout_s
        has_openai = self._has_openai_key()
        if fast is None:
            default_m = planner_model(DEFAULT_PLANNER)
            fast = HAIKU if (default_m.provider == "openai_responses_ws" and not has_openai) else default_m
        self.fast_model = fast
        self._custom_escalation = escalation is not None
        self.escalation_model = (
            escalation if escalation is not None else default_escalation_model(self.fast_model, has_openai=has_openai)
        )
        self.recorder = recorder
        self.fast_lane = fast_lane
        self.speculative_planning = (
            speculative_planning_enabled() if speculative_planning is None else bool(speculative_planning)
        )
        self.wait_for_poll_s = 0.25  # poll interval for wait_for op (configurable for fast unit tests)
        self.clock: Callable[[], datetime] = lambda: datetime.now().astimezone()
        self.perceive_timeout_s = 4.0
        # a ``look`` step's (turn task, scope): that turn's next round attaches the screenshot; owned by the task so a
        # held / steered / cancelled turn's look never leaks into another turn
        self._look: tuple[asyncio.Task[Any] | None, str] | None = None
        self.phase: Phase = "idle"
        self.history: deque[Turn] = deque(maxlen=history)
        self.last_target: tuple[str, GRect] | None = None
        self.typed_before = ""
        self.metrics: list[TurnMetrics] = []
        self._task: asyncio.Task[None] | None = None
        self._active: _ActiveTurn | None = None
        self._active_turn_seq = 0
        self._pending: asyncio.Future[bool] | None = None
        self._confirm_opened_at: float | None = None  # monotonic: when the confirm prompt appeared
        self._confirm_action = ""  # the pending prompt's action phrase ("Delete account")
        self._focus_hint: str = ""  # the app a focus_window step just switched to (the IPC view may lag)
        self._dialog_hint: str = ""  # visible active UI/dialog text for P6.2 Enter-on-destructive-dialog guard
        self._said = ""  # the running turn's utterance
        self._field_target = ""  # target of the most recent click in this turn (scopes multi-field wants_append)
        # (step target, resolved label, rect) of every click the user approved in the running turn
        self._approved: list[tuple[str, str, GRect | None]] = []
        self._dup = False
        self._confirmations = 0  # approved confirmations so far (the turn compares it before/after each step)
        self._ui_ctx: tuple[int, str, dict[int, str]] = (-1, "", {})  # (read_gen, window_addr, cid -> describe)
        # Speculative read-only Haiku planning state (strictly read-only; committed only on verified match)
        self._spec_plan: SpeculativePlan | None = None
        self._spec_task: asyncio.Task[SpeculativePlan | None] | None = None
        self._spec_norm: str = ""
        self._spec_utt_counts: dict[int, int] = {}
        # Pre-focus target-window routing (``target_window``): one shared verdict task per (utterance, window set),
        # started by speculation or the turn, whichever comes first, and reused by the other
        self.target_router = target_router
        self._route_tasks: dict[tuple[Any, ...], tuple[float, asyncio.Task[TargetDecision]]] = {}
        self._pre_resolve_task: asyncio.Task[Any] | None = None
        self._pre_resolve_sig: tuple[str, str] | None = None  # (op, target) of the step ``_pre_resolve_task`` serves
        self.on_budget: Callable[[], None] | None = None  # the daemon mutes when the spend cap is hit
        self.hold_fn: Callable[[], bool] | None = None  # the daemon: user is speaking (an utterance is open)
        # P5.4: daemon tells us when the active open utterance was already classified as pure side-chatter (IGNORE)
        self.side_chatter_fn: Callable[[], bool] | None = None
        # P5.4: 35 s exceeds LoudnessGate.max_utterance_ms (30 s) so a 15–25 s side conversation finishes and is
        # classified as ignore rather than silently killing the held task at 12 s.
        self.max_hold_s = 35.0
        # A-then-B turn queue: follow-up commands heard while a turn runs wait behind it (FIFO). ``_task`` is always
        # the newest (tail) turn task; ``_chain`` holds every turn task not finished yet (so cancel stops them all).
        self._queue: deque[_Queued] = deque()
        self._chain: set[asyncio.Task[None]] = set()
        # turn tasks that have started running at least one step (``_run``): those may already have emitted input, so
        # a revised transcript of their utterance must never replace them (it would run the command twice)
        self._acted_turns: weakref.WeakSet[asyncio.Task[Any]] = weakref.WeakSet()
        # turn tasks cancelled because a revised final of the same utterance replaced them (never ran a step): their
        # stale transcript is dropped from the planner's memory instead of lingering as an "(interrupted)" request
        self._revised_turns: weakref.WeakSet[asyncio.Task[Any]] = weakref.WeakSet()
        self._turn_of: weakref.WeakKeyDictionary[asyncio.Task[Any], Turn] = weakref.WeakKeyDictionary()
        self._spec_started_at = 0.0
        # P3 overlay canvas: what PopOff has drawn (id -> short description, for the planner's context), the live
        # checklist (id, [(item id, text, status)]), and the last answer (so "write that in red" can restyle it)
        self.overlays: dict[str, str] = {}
        self.checklist: tuple[str, list[list[str]]] | None = None
        self._walkthrough: Walkthrough | None = None
        self._walkthrough_highlight_rect: GRect | None = None
        self._walkthrough_extra_overlays: set[str] = set()
        self._wt_idle_timeout_s: float = WALKTHROUGH_IDLE_TIMEOUT_S
        self._walkthrough_timer: asyncio.TimerHandle | None = None
        self._wt_click_refused: bool = False
        self._wt_other_guard: bool = False
        self._last_ann_id: str = ""
        self._checklist_title: str = "Steps"
        self._ann_seq = 0
        self._last_say = ""
        self._streamed_say_card = False
        self._say_card_until = 0.0  # the answer card auto-dismisses on the HUD (``answer_card_ms``) at this time
        self.on_say: Callable[[str], None] | None = None  # the daemon: opt-in spoken replies (TTS)
        self.on_resume_takeover: Callable[[], None] | None = None  # optional daemon callback when a real command resumes takeover
        self.on_session: Callable[[str], Any] | None = None  # daemon callback for planner-chained session actions
        self.on_overlay_style: Callable[..., None] | None = None  # optional HudProcess.update_annotation(..., promote_say=True) hook

    def _rec(self, kind: str, **data: Any) -> None:
        if self.recorder is not None:
            self.recorder.record(kind, **data)

    # ── input ──
    @property
    def busy(self) -> bool:
        if self._active is not None and self._active.task is not None and not self._active.task.done():
            return True
        return self._task is not None and not self._task.done()

    @property
    def confirming(self) -> bool:
        return self._pending is not None and not self._pending.done()

    def _next_active_turn_id(self) -> int:
        self._active_turn_seq += 1
        return self._active_turn_seq

    def running_brief(self) -> ActiveTurnBrief | None:
        """Compact scrubbed snapshot of the actively running turn (or None if idle / already finished)."""
        act = self._active
        if act is None or act.task is None or act.task.done():
            return None
        recent = tuple(act.turn.did[-2:]) if act.turn is not None else ()
        queued_tail = tuple(q.text for q in list(self._queue)[:2] if not q.started)
        return ActiveTurnBrief(
            request=act.request,
            recent_actions=recent,
            current_action=act.current_action,
            queued_tail=queued_tail,
            turn_id=act.turn_id,
            active_app=act.active_app,
            task=act.task,
        )

    @staticmethod
    def _norm_addr(addr: str) -> str:
        s = str(addr or "").strip().lower()
        return s[2:] if s.startswith("0x") else s

    def _privacy_policy(self) -> Any:
        eng = getattr(self.desk, "engine", None)
        red = getattr(eng, "redactor", None) if eng is not None else None
        return getattr(red, "policy", None) if red is not None else None

    def _safe_title(self, win: Win, limit: int = 90) -> str:
        """Redact private/incognito window titles via ``safe_window_title``; preserve clipping for normal titles."""
        pol = self._privacy_policy()
        if is_private_window(win, pol):
            return safe_window_title(win, pol)
        return (win.title or "")[:limit]

    @property
    def _walkthrough_idle_timeout_s(self) -> float:
        return self._wt_idle_timeout_s

    @_walkthrough_idle_timeout_s.setter
    def _walkthrough_idle_timeout_s(self, value: float) -> None:
        self._wt_idle_timeout_s = float(value)
        if self._walkthrough is not None:
            self._arm_walkthrough_timer()

    def _cancel_walkthrough_timer(self) -> None:
        handle, self._walkthrough_timer = self._walkthrough_timer, None
        if handle is not None:
            handle.cancel()

    def _arm_walkthrough_timer(self) -> None:
        """Schedule (or reset) a lightweight asyncio timer to auto-clear idle walkthrough overlays after 5 min."""
        self._cancel_walkthrough_timer()
        wt = self._walkthrough
        if wt is None or wt.completed:
            return
        timeout_s = self._wt_idle_timeout_s
        if timeout_s <= 0:
            self.clear_walkthrough("idle_timeout")
            return
        remaining = max(0.0, timeout_s - (time.monotonic() - wt.last_touch))
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._walkthrough_timer = loop.call_later(
            remaining, self._on_walkthrough_idle_timeout, wt.id, wt.revision, wt.last_touch,
        )

    def _on_walkthrough_idle_timeout(self, wt_id: str, rev: int, last_touch: float) -> None:
        self._walkthrough_timer = None
        wt = self._walkthrough
        if wt is None or wt.id != wt_id:
            return
        if wt.revision != rev or wt.last_touch != last_touch:
            self._arm_walkthrough_timer()
            return
        if is_expired(wt, timeout_s=self._wt_idle_timeout_s):
            self.clear_walkthrough("idle_timeout")
        else:
            self._arm_walkthrough_timer()

    @property
    def walkthrough_active(self) -> bool:
        """True while a persistent multi-step guided walkthrough is active and not expired."""
        wt = self._walkthrough
        if wt is None:
            return False
        if is_expired(wt, timeout_s=self._wt_idle_timeout_s):
            self.clear_walkthrough("idle_timeout")
            return False
        return not wt.completed

    def clear_walkthrough(self, reason: str = "", *, clear_overlays: bool = True) -> None:
        """End any active persistent walkthrough and optionally clear its HUD overlays."""
        self._cancel_walkthrough_timer()
        wt = self._walkthrough
        extra_ids = set(self._walkthrough_extra_overlays)
        self._walkthrough_extra_overlays.clear()
        if wt is None:
            self._walkthrough_highlight_rect = None
            return
        self._walkthrough = None
        self._walkthrough_highlight_rect = None
        if clear_overlays:
            for oid in dict.fromkeys((*overlay_ids(wt), *extra_ids)):
                self.bus.emit("overlay_clear", id=oid)
                self.overlays.pop(oid, None)
            if self.checklist is not None and self.checklist[0] == wt.checklist_id:
                self.checklist = None
        self._rec("brain.walkthrough_clear", id=wt.id, reason=reason, clear_overlays=clear_overlays)

    def on_window_closed(self, address: str) -> None:
        """Hyprland ``closewindow`` hook: clear any walkthrough anchored to the closed window."""
        wt = self._walkthrough
        if wt is None or not wt.anchor_window:
            return
        if self._norm_addr(address) == self._norm_addr(wt.anchor_window):
            self.clear_walkthrough("anchor_window_closed")

    def _clear_walkthrough_highlight(self) -> None:
        wt = self._walkthrough
        extra_ids = set(self._walkthrough_extra_overlays)
        self._walkthrough_extra_overlays.clear()
        if wt is None:
            self._walkthrough_highlight_rect = None
            return
        to_clear = list(dict.fromkeys(([wt.highlight_id] if wt.highlight_id else []) + list(extra_ids)))
        for oid in to_clear:
            self.bus.emit("overlay_clear", id=oid)
            self.overlays.pop(oid, None)
        if wt.highlight_id:
            self._walkthrough = with_highlight(wt, "")
            self._arm_walkthrough_timer()
        self._walkthrough_highlight_rect = None

    def _resume_desk(self) -> None:
        """Resume from a human takeover pause ONLY once an utterance is confirmed to be a real command/approval."""
        fn = getattr(self.desk, "resume", None)
        if callable(fn):
            fn()
        if self.on_resume_takeover is not None:
            self.on_resume_takeover()

    def steer(
        self,
        text: str,
        *,
        expect: asyncio.Task[None] | None = None,
        spoken_at: float | None = None,
        began: float | None = None,
        resume_on_command: bool = False,
        utt_id: int | None = None,
    ) -> asyncio.Task[None] | None:
        """Blueprint #1: redirect ONLY the actively running turn while preserving independent queued turns behind it.

        Validates ``running_brief.task is expect`` before steering; if A already finished or changed during
        classification, falls back cleanly to plain ``hear()``.
        """
        text = " ".join(text.split())
        if not text:
            return None
        act = self._active
        if (
            self.confirming
            or act is None
            or act.task is None
            or act.task.done()
            or (expect is not None and act.task is not expect)
        ):
            return self.hear(
                text,
                spoken_at=spoken_at,
                began=began,
                resume_on_command=resume_on_command,
                utt_id=utt_id,
            )
        run_task = act.task
        orig_goal = act.request
        verified_did = [
            d for d in (act.turn.did if act.turn is not None else ())
            if ": ok" in d and "settle=no_change" not in d
        ]
        # Cancel speculative / pre-resolve helpers for A, bump epoch + keys up, and cancel ONLY run_task.
        self.cancel_speculative("steer")
        pt, self._pre_resolve_task = self._pre_resolve_task, None
        if pt is not None and not pt.done():
            pt.cancel()
        self._look = None
        entry = _Queued(
            text,
            spoken_at,
            [],
            [],
            resume_on_command,
            prev=run_task,
            pause_gen=self._pause_gen(),
            utt_id=utt_id,
            steered=True,
            steer_origin=orig_goal,
            steer_did=verified_did,
        )
        task_s = asyncio.get_running_loop().create_task(self._run_queued(entry), name="brain-turn-steer")
        entry.task = task_s
        if self._queue:
            self._queue[0].prev = task_s
        else:
            self._task = task_s
        self._queue.appendleft(entry)
        self._track(task_s)
        self.desk.cancel("steer")
        if not run_task.done():
            run_task.cancel()
        self._rec(
            "brain.steer",
            text=text,
            replaced=orig_goal,
            verified_did=verified_did,
            queued_behind=max(0, len(self._queue) - 1),
        )
        self.bus.emit("log", msg=f"steering running task: {text!r}")
        return task_s

    def hear(self, text: str, spoken_at: float | None = None,
             began: float | None = None, *,
             pre_executed: list[str] | None = None,
             pre_executed_steps: list[Step] | None = None,
             resume_on_command: bool = False, utt_id: int | None = None) -> asyncio.Task[None] | None:
        """A final transcript. Answers a pending confirmation, starts a new turn, or queues behind the running one.

        ``began`` (monotonic speech onset): a "yes" that started before the confirm prompt appeared was not an
        answer to it, so it can never approve; it is ignored and the prompt stays up.
        ``pre_executed``: safe speculative steps already executed during speech (P5.1 START_CLAUSE) so the planner
        does not repeat them.
        ``resume_on_command``: True when human takeover pause is active — takeover is ONLY resumed once this
        utterance is confirmed to be a real command or approval, never on side-chatter (P5.4).
        ``utt_id``: the voice utterance this transcript belongs to (None: typed). Only a newer transcript of the
        *same* utterance may replace a still-waiting queued one; two utterances that say the same thing both run."""
        text = " ".join(text.split())
        if not text:
            return None
        declined = False
        if self.confirming:
            parsed = parse_confirm_reply(text, self._confirm_action)
            self.bus.emit("heard", text=text)
            if parsed.kind == "approve":
                if began is not None and self._confirm_opened_at is not None and began < self._confirm_opened_at:
                    self.bus.emit("log", msg="confirm: ignored a yes spoken before the prompt appeared")
                    self._rec("brain.confirm_reply", text=text, action=self._confirm_action,
                              parsed=True, status="pre_prompt_ignored")
                    return None
                self._rec("brain.confirm_reply", text=text, action=self._confirm_action,
                          parsed=True, status="approved")
                if resume_on_command or bool(getattr(self.desk, "paused", False)):
                    # P5.4: confirming "yes"/"continue"/"go ahead" during simultaneous takeover + confirm cleanly resumes
                    self._resume_desk()
                self.answer(True)
                return None
            if parsed.kind == "decline":
                self._rec("brain.confirm_reply", text=text, action=self._confirm_action,
                          parsed=False, status="declined")
                self.answer(False)
                return None
            if parsed.kind == "weak":
                self.bus.emit("log", msg=f"confirm: {text!r} is too ambiguous to approve; still waiting for a yes")
                self._rec("brain.confirm_reply", text=text, action=self._confirm_action,
                          parsed=None, status="weak_yes_ignored")
                return None
            if parsed.kind == "correct" and parsed.correction:
                self._rec("brain.confirm_reply", text=text, action=self._confirm_action,
                          parsed=False, status="correction_declined", correction=parsed.correction)
                self.answer(False)
                text = parsed.correction
                declined = True
            else:
                self._rec("brain.confirm_reply", text=text, action=self._confirm_action,
                          parsed=False, status="new_command_declined")
                self.answer(False)  # a new command is a "no" to the pending action, then runs
                declined = True
        if self.busy:
            if declined:
                self.cancel("steer: new command")
            else:
                # the running request keeps executing / verifying / recovering; this one runs right behind it
                return self._enqueue(text, spoken_at, list(pre_executed or ()), list(pre_executed_steps or ()),
                                     resume_on_command, utt_id)
        is_paused = bool(getattr(self.desk, "paused", False))
        allow_fast = self.fast_lane and not declined and (not is_paused or resume_on_command)
        aid = self._next_active_turn_id()
        task = asyncio.get_running_loop().create_task(
            self._turn(text, spoken_at, allow_fast=allow_fast, pre_executed=list(pre_executed or ()),
                       pre_executed_steps=list(pre_executed_steps or ()),
                       resume_on_command=resume_on_command or is_paused),
            name="brain-turn",
        )
        self._active = _ActiveTurn(task=task, turn_id=aid, request=text)
        self._track(task)
        self._task = task
        return task

    def _track(self, task: asyncio.Task[None]) -> None:
        self._chain.add(task)
        task.add_done_callback(self._chain.discard)

    def _pause_gen(self) -> int:
        return int(getattr(self.desk, "pause_gen", 0) or 0)

    def drop_queued(self, reason: str) -> int:
        """Drop every follow-up still waiting in the queue (a human takeover / pause: what the user asked for before
        grabbing the mouse must never run, or unpause them, afterwards). The running turn is stopped by the pause
        itself. Returns how many were dropped."""
        queued, self._queue = list(self._queue), deque()
        dropped_tasks = {q.task for q in queued if q.task is not None}
        for q in queued:
            if q.task is not None and not q.task.done():
                q.task.cancel()
        # Parity #2: detach self._task from cancelled queued tasks so the active turn (or idle transition)
        # never leaves phase stuck in "acting" after human takeover!
        active_task = (
            self._active.task
            if (self._active is not None and self._active.task is not None and not self._active.task.done())
            else None
        )
        if self._task in dropped_tasks or (self._task is not None and self._task.done()):
            self._task = active_task
        if active_task is None and not self._queue:
            self._task = None
            self._set_phase("idle")
        if queued:
            self._rec("brain.queue_cancel", reason=reason, dropped=[q.text for q in queued])
            self.bus.emit("log", msg=f"dropped {len(queued)} queued request(s): {reason}")
            self.say("Paused — dropped what was queued" if len(queued) > 1
                     else f"Paused — dropped “{clip_words(queued[0].text, 40)}”")
        return len(queued)

    def _enqueue(self, text: str, spoken_at: float | None, pre_executed: list[str], pre_executed_steps: list[Any],
                 resume_on_command: bool, utt_id: int | None = None) -> asyncio.Task[None]:
        """Queue a follow-up behind the running turn (A-then-B). A newer transcript of the *same* utterance
        (an early commit's final, "open Gmail" -> "open Gmail and search invoices") replaces its still-waiting
        entry; a different utterance never does, even with the same words ("scroll down", "scroll down")."""
        replaced = False
        prev = self._task
        if self._queue and not self._queue[-1].started:
            last = self._queue[-1]
            if utt_id is not None and last.utt_id == utt_id:
                self._queue.pop()
                prev = last.prev
                if last.task is not None and not last.task.done():
                    last.task.cancel()
                # whatever an early commit claimed already ran for the replaced entry never did: it never started
                pre_executed, pre_executed_steps = [], []
                replaced = True
        while len(self._queue) >= MAX_QUEUED_TURNS:
            drop = self._queue.popleft()  # the oldest still-waiting follow-up gives way to the newest
            if drop.task is not None and not drop.task.done():
                drop.task.cancel()
            self._rec("brain.queue_drop", text=drop.text, reason="queue_full")
            if self._queue:
                self._queue[0].prev = drop.prev
        entry = _Queued(text, spoken_at, pre_executed, pre_executed_steps, resume_on_command, prev,
                        pause_gen=self._pause_gen(), utt_id=utt_id)
        task = asyncio.get_running_loop().create_task(self._run_queued(entry), name="brain-turn-queued")
        entry.task = task
        self._queue.append(entry)
        self._track(task)
        self._task = task
        self.bus.emit("queued", text=text, position=len(self._queue))
        self.bus.emit("log", msg=f"queued: {text!r} runs right after the current request")
        self._rec("brain.queue", text=text, position=len(self._queue), replaced=replaced)
        return task

    async def _run_queued(self, entry: _Queued) -> None:
        """Wait for everything queued ahead of ``entry`` to finish (never on top of it), then run it as a turn."""
        try:
            while True:
                prev = entry.prev
                if prev is None or prev.done():
                    break
                await asyncio.wait({prev})  # never raises for prev's own outcome; our own cancellation propagates
                # prev may have been replaced / dropped meanwhile (entry.prev re-pointed): wait for the real predecessor
            entry.started = True
            with contextlib.suppress(ValueError):
                self._queue.remove(entry)
            if self.confirming:  # never answer someone else's confirm by starting a new request over it
                await self._wait_confirm_done()
            is_paused = bool(getattr(self.desk, "paused", False))
            if self._pause_gen() != entry.pause_gen or (is_paused and not entry.resume_on_command):
                # The user took over (or paused PopOff) after this was said: it never runs, and never unpauses them
                self._rec("brain.queue_drop", text=entry.text, reason="paused_since_queued")
                self.bus.emit("log", msg=f"queued {entry.text!r} dropped: paused since it was said")
                return
            self._rec("brain.dequeue", text=entry.text, waited_ms=round((time.monotonic() - entry.queued_at) * 1000, 1))
            if entry.steered:
                await self._turn(
                    entry.text, entry.spoken_at,
                    allow_fast=False,
                    pre_executed=[],
                    pre_executed_steps=[],
                    resume_on_command=entry.resume_on_command,
                    steered=True,
                    steer_origin=entry.steer_origin,
                    steer_did=entry.steer_did,
                )
            else:
                await self._turn(entry.text, entry.spoken_at,
                                 allow_fast=self.fast_lane and (not is_paused or entry.resume_on_command),
                                 pre_executed=entry.pre_executed, pre_executed_steps=entry.pre_executed_steps,
                                 resume_on_command=entry.resume_on_command)
        finally:
            with contextlib.suppress(ValueError):
                self._queue.remove(entry)
            cur = asyncio.current_task()
            active_task = (
                self._active.task
                if (self._active is not None and self._active.task is not None and not self._active.task.done())
                else None
            )
            if cur is self._task:
                self._task = active_task
            if not self._queue and active_task is None and (self._task is None or self._task.done()):
                self._set_phase("idle")

    async def _wait_confirm_done(self) -> None:
        fut = self._pending
        if fut is not None and not fut.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.shield(fut)

    def answer(self, yes: bool) -> bool:
        """Resolve a pending confirmation (voice "yes"/"no", ``ctl``, the hotkey). False if none was pending."""
        if not self.confirming:
            return False
        assert self._pending is not None
        self._pending.set_result(yes)
        return True

    def revisable_turn(self, task: asyncio.Task[Any] | None) -> str | None:
        """How an early-committed turn ``task`` can be replaced by a revised final transcript of its own utterance:
        ``"running"`` (it is the only live turn and has not started a single step yet: it is still perceiving /
        planning), ``"queued"`` (it waits, not started, at the tail of the A-then-B queue, where ``hear`` with the same
        ``utt_id`` replaces it), or None (it already started a step, a confirmation is open, or replacing it would
        reorder / disturb other turns): then the early transcript stands."""
        if task is None or task.done() or task in self._acted_turns or self.confirming:
            return None
        if self._queue:
            last = self._queue[-1]
            return "queued" if last.task is task and not last.started else None
        if task is self._task and all(t is task or t.done() for t in self._chain):
            return "running"
        return None

    def cancel_revised(self, task: asyncio.Task[Any], reason: str = "revised final") -> bool:
        """Drop the early-committed turn ``task`` that a revised final replaces, while ``revisable_turn`` allows it.
        Running (still perceiving / planning, no step started): stopped like a steer (epoch bump, nothing to undo).
        Queued (not started, at the tail): taken out of the queue, the turn ahead untouched. Its stale transcript never
        reaches the planner's memory. False (nothing touched) if it is no longer revisable."""
        how = self.revisable_turn(task)
        if how is None:
            return False
        self._revised_turns.add(task)
        self._rec("brain.turn_revised", reason=reason, how=how)
        stale = self._turn_of.pop(task, None)
        if stale is not None:  # now, not when the task unwinds: the replacement turn may start before that
            self._forget_turn(stale)
        if how == "running":
            self.cancel(reason)
        else:
            entry = self._queue.pop()  # revisable_turn: it is the not-started tail entry
            self._task = entry.prev  # the newest remaining turn is the tail again
            task.cancel()
        return True

    def _forget_turn(self, turn: Turn) -> None:
        """Drop exactly this ``turn`` object from history (by identity: an earlier identical request stays)."""
        for i, t in enumerate(self.history):
            if t is turn:
                del self.history[i]
                return

    def cancel(self, reason: str = "cancel") -> None:
        """Stop the running turn now (and a held one): decline any confirmation, cancel, bump the epoch (keys up)."""
        self.cancel_speculative(reason)
        pt, self._pre_resolve_task = self._pre_resolve_task, None
        if pt is not None and not pt.done():
            pt.cancel()
        self.answer(False)
        self._look = None
        t, self._task = self._task, None
        self._active = None
        queued, self._queue = list(self._queue), deque()
        if queued:
            self._rec("brain.queue_cancel", reason=reason, dropped=[q.text for q in queued])
        self._set_phase("idle")
        self.desk.cancel(reason)
        for x in (t, *(q.task for q in queued), *list(self._chain)):
            if x is not None and not x.done():
                x.cancel()

    async def _hold_point(self, epoch: int) -> None:
        """Before a step / a resolved click: wait while the user is speaking (an utterance is open and not yet known to
        be an early-committed command or side chatter), so a "no, wait" lands before the next input. Listening never
        stops meanwhile; a finished follow-up command is queued behind this turn (A-then-B), and stop words still
        interrupt immediately via the epoch.

        P5.4: Pure side-chatter (classified ``IGNORE`` by the live turn decider) never holds or kills the turn."""
        t0: float | None = None
        while True:
            speaking = bool(self.hold_fn is not None and self.hold_fn())
            is_side_chatter = bool(self.side_chatter_fn is not None and self.side_chatter_fn())
            if not speaking or is_side_chatter:
                if t0 is not None:  # make a speech hold visible in traces (a gap between ground/decide and act)
                    self._rec("brain.hold", held_ms=round((time.monotonic() - t0) * 1000, 1),
                              released="side_chatter" if speaking else "speech_resolved")
                break
            if t0 is None:
                t0 = time.monotonic()
                self.bus.emit("log", msg="hold: user is speaking; the next step waits")
            elif time.monotonic() - t0 > self.max_hold_s:
                raise StaleEpoch("held too long waiting for speech to resolve")
            await asyncio.sleep(0.02)
            self.desk.epoch.check(epoch)
        self.desk.epoch.check(epoch)

    async def settle(self, timeout: float = 0.25) -> None:
        """Give the running turn a moment to react (e.g. to a declined confirmation) without cancelling it."""
        t = self._task
        if t is not None and not t.done():
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(t), timeout)

    async def drain(self) -> None:
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task

    # ── internals ──
    def _set_phase(self, p: Phase) -> None:
        if p != self.phase:
            self.phase = p
            if self.on_phase is not None:
                self.on_phase(p)

    def say(self, text: str) -> None:
        """Show a reply. A multi-sentence answer goes to the HUD's rich answer card (persistent, never truncated
        below ``SAY_MAX``); a short acknowledgement stays a brief pill subtitle. Spoken too when TTS is on."""
        text = text.strip()[:SAY_MAX]
        if not text:
            return
        self._last_say = text
        force_card, self._streamed_say_card = self._streamed_say_card, False
        if force_card or len(_SENTENCE_END.findall(text)) >= 2 or "\n" in text or len(text) > 80:
            self.bus.emit("say", text=text, card=True, id=_SAY_CARD_ID)
            self._show_say_card(text)
        else:
            self.bus.emit("say", text=text)
        if self.on_say is not None:
            try:
                self.on_say(text)
            except Exception as e:  # noqa: BLE001 - a TTS failure never costs the turn
                self.bus.emit("log", msg=f"spoken reply failed: {type(e).__name__}: {e}")

    def _show_say_card(self, text: str) -> None:
        self.overlays[_SAY_CARD_ID] = f"answer card {clip_words(text, 60)!r}"
        self._say_card_until = time.monotonic() + answer_card_ms(text) / 1000.0

    def overlay_dismissed(self, ann_id: str) -> None:
        """The user closed an overlay with its X on the HUD (or PopOff cleared it): forget it (no longer on screen)."""
        self.overlays.pop(ann_id, None)
        if self.checklist is not None and self.checklist[0] == ann_id:
            self.checklist = None
        wt = self._walkthrough
        if wt is not None:
            if ann_id == wt.checklist_id:
                self.clear_walkthrough("overlay_dismissed", clear_overlays=True)
            elif ann_id == wt.highlight_id:
                self._walkthrough = with_highlight(wt, "")
                self._walkthrough_highlight_rect = None

    def _overlay_line(self) -> str | None:
        if _SAY_CARD_ID in self.overlays and time.monotonic() >= self._say_card_until:
            self.overlays.pop(_SAY_CARD_ID, None)  # the answer card has faded on its own
        parts = [f"{k}: {v}" for k, v in list(self.overlays.items())[-10:]]
        if self.checklist is not None:
            cid, items = self.checklist
            parts.append(f"{cid} items: " + "; ".join(f"{i + 1}) {it[1]} [{it[2]}]" for i, it in enumerate(items)))
        return "Overlays on screen: " + " | ".join(parts) if parts else None

    def _format_recent_memory(self, *, include_latest: bool = False) -> list[str]:
        """Render up to 12 prior turns within ``MEMORY_CHAR_BUDGET`` chars, scrubbed for passwords/secrets (P5.3)."""
        prior = list(self.history) if include_latest else list(self.history)[:-1]
        if not prior:
            return []
        entries: list[str] = []
        used = 0
        for t in reversed(prior):
            said = _scrub_memory(t.said)
            did = "; ".join(_scrub_memory(d)[:300] for d in t.did[-4:]) or "nothing"
            app_tag = f" [{_scrub_memory(t.app)[:40]}]" if t.app else ""
            scr_tag = f" (screen: {_scrub_memory(t.screen)[:120]})" if t.screen else ""
            note = f' (you said: "{clip_words(_scrub_memory(t.note), 240)}")' if t.note else ""
            line = f'-{app_tag} "{said}" -> {did}{scr_tag}{note}'
            if entries and used + len(line) + 1 > MEMORY_CHAR_BUDGET:
                break
            entries.append(line)
            used += len(line) + 1
        entries.reverse()
        return ["Recent:", *entries] if entries else []

    def prompt(self, ctx: DeskContext, text: str, rnd: int, results: list[str],
               perception: Perception | None = None, *,
               include_latest_history: bool = False) -> str:
        # Place slowly-changing session context (Monitors:, Recent:) ahead of volatile per-minute Now: / active window
        # so multi-round and multi-turn prompt prefixes maximize provider prompt-cache hits.
        lines: list[str] = []
        if ctx.monitors:
            lines.append("Monitors: " + "; ".join(ctx.monitors))
        lines.extend(self._format_recent_memory(include_latest=include_latest_history))
        lines.append(clock_line(self.clock()))
        if ctx.active is not None:
            a = ctx.active
            mon = f", {ctx.monitor}" if ctx.monitor else ""
            lines.append(f'Active window: {a.cls} "{self._safe_title(a, 90)}" (workspace {a.workspace}{mon})')
        else:
            lines.append("Active window: none")
        if ctx.windows:
            lines.append("Open windows: " + "; ".join(f'{w.cls} "{self._safe_title(w, 40)}" (ws {w.workspace})'
                                                      for w in ctx.windows[:16]))
        if perception is not None:
            lines.extend(self._perception_lines(perception))
        if self.last_target is not None:
            lbl, r = self.last_target
            lines.append(f"Last target: {lbl} at x={r.x} y={r.y} w={r.w} h={r.h}")
        if self.walkthrough_active and self._walkthrough is not None:
            lines.append(context_line(self._walkthrough))
        if (ov := self._overlay_line()) is not None:
            lines.append(ov)
        if rnd > 1 or results:
            lines.append(f"This request so far (round {rnd}): " + "; ".join(results[-8:]))
        lines.append(f'User says: "{text}"')
        return "\n".join(lines)

    @staticmethod
    def _perception_lines(p: Perception) -> list[str]:
        out: list[str] = []
        if p.layers:
            out.append("Layer surfaces (launcher / bar / notifications; click targets can name them): "
                       + "; ".join(p.layers))
        if p.ui:
            out.append(f"UI of the active window ({p.ui_count} controls): " + "; ".join(p.ui))
        elif p.ui_count == 0:
            out.append("UI of the active window: no accessibility tree (canvas / game / unfamiliar UI): use the "
                       "screenshot")
        if p.text:
            out.append("Screen text (read from the screen; quote it, never invent):\n<<<\n" + p.text + "\n>>>")
        if p.clipboard:
            out.append("Clipboard: " + p.clipboard)
        if p.selection:
            out.append("Selection (highlighted text): " + p.selection)
        if p.images:
            img_parts: list[str] = []
            for i, (cap, f) in enumerate(p.images):
                size_note = ""
                if f is not None and f.crop.w > 0 and f.crop.h > 0 and f.img_w > 0 and f.img_h > 0:
                    if f.crop.w != f.img_w or f.crop.h != f.img_h:
                        size_note = f" ({f.img_w}x{f.img_h} image of {f.crop.w}x{f.crop.h} desktop px)"
                    else:
                        size_note = f" ({f.crop.w}x{f.crop.h} px)"
                img_parts.append(f"{i + 1}) {cap}{size_note}")
            out.append("Attached screenshots: " + "; ".join(img_parts))
        for n in p.notes:
            out.append(f"(note: {n})")
        return out

    def _take_look(self) -> str | None:
        lk = self._look
        if lk is None or lk[0] is not asyncio.current_task():
            return None
        self._look = None
        return lk[1]

    async def _call_perceive(self, need: ScreenNeed, *, read_only: bool = False) -> Perception:
        fn = getattr(self.desk, "perceive", None)
        assert fn is not None
        if read_only:
            try:
                sig = inspect.signature(fn)
                if "read_only" in sig.parameters:
                    return await asyncio.wait_for(fn(need, read_only=True), self.perceive_timeout_s)
            except (TypeError, ValueError):
                pass
        return await asyncio.wait_for(fn(need), self.perceive_timeout_s)

    async def _perceive(self, text: str, rnd: int, results: list[str], turn_id: int | None, *,
                        force_visual: bool = False, read_only: bool = False,
                        recovery: bool = False, overlap: bool = False,
                        skip_no_atspi_visual: bool = False,
                        ui_count: int | None = None,
                        walkthrough_active: bool = False) -> Perception | None:
        """What this round sees (``perceive.screen_need``): never blocks a plain command on a fresh read or a capture.

        ``overlap``: a speculative UI-only read of the focused window that runs alongside target-window routing and
        may be cancelled / discarded: it never captures or reads screen text (None if this round needs either),
        never escalates to a capture on zero AT-SPI controls, consumes no ``look`` and records nothing (the turn
        records it if it keeps it)."""
        fn = getattr(self.desk, "perceive", None)
        if fn is None:
            return None
        look = None if (read_only or overlap) else self._take_look()
        need = screen_need(
            text, rnd, results,
            ui_count=ui_count, look=look, recovery=recovery, walkthrough_active=walkthrough_active,
        )
        if force_visual and not need.image:
            need.image = True
            need.text = True
            need.reasons.append("frontier_visual")
        if overlap and (need.image or need.text):
            return None
        quiet = read_only or overlap
        t0 = time.monotonic()
        try:
            p: Perception = await self._call_perceive(need, read_only=read_only)
            if p.ui_count == 0 and not need.image and not overlap and not skip_no_atspi_visual:
                # Zero AT-SPI interactive controls: attach pixels; only walk read_text if the window actually has
                # non-interactive AT-SPI nodes (skip read_text when total_nodes == 0 to avoid a double-stall!).
                want_text = p.ui_total_nodes != 0
                need.image = True
                if want_text:
                    need.text = True
                need.reasons.append("no_atspi")
                p2: Perception = await self._call_perceive(
                    ScreenNeed(ui=False, text=want_text, image=True, scope=need.scope,
                               monitor=need.monitor, monitors=list(need.monitors), layer=need.layer,
                               layers=need.layers, reasons=list(need.reasons)),
                    read_only=read_only,
                )
                p.images, p.text = p2.images, p2.text or p.text
                p.hud_blocked_image = p.hud_blocked_image or p2.hud_blocked_image
                p.timings.update({f"no_atspi_{k}": v for k, v in p2.timings.items()})
        except (TimeoutError, asyncio.TimeoutError):
            if not quiet:
                self.bus.emit("log", msg="perceive: timed out; planning without screen context")
                self._rec("brain.perceive", turn_id=turn_id, round=rnd, error="timeout", reasons=need.reasons)
            return None
        except (StaleEpoch, Paused, asyncio.CancelledError):
            raise
        except Exception as e:  # noqa: BLE001 - perception is best-effort: never cost the turn
            if not quiet:
                self.bus.emit("log", msg=f"perceive failed: {type(e).__name__}: {e}")
                self._rec("brain.perceive", turn_id=turn_id, round=rnd, error=f"{type(e).__name__}: {e}",
                          reasons=need.reasons)
            return None
        if not quiet:
            self._rec("brain.perceive", turn_id=turn_id, round=rnd, reasons=need.reasons, scope=need.scope,
                      ms=round((time.monotonic() - t0) * 1000, 1), **p.to_record())
        return p

    # ── Speculative read-only Haiku planning on stable live partials ──
    def _current_read_gen(self) -> int:
        eng = getattr(self.desk, "engine", None)
        if eng is not None:
            rdr = getattr(eng, "reader", None)
            if rdr is not None and hasattr(rdr, "read_gen"):
                with contextlib.suppress(Exception):
                    return int(rdr.read_gen)
        if hasattr(self.desk, "read_gen"):
            with contextlib.suppress(Exception):
                return int(getattr(self.desk, "read_gen"))
        return -1

    def _has_openai_key(self) -> bool:
        keys = getattr(self.llm, "keys", None)
        if keys is None:
            return False
        with contextlib.suppress(Exception):
            return keys.get("openai") is not None
        return False

    def set_fast_model(self, model: BrainModel) -> None:
        """Switch the fast planner model live and invalidate any speculative plan from the prior model."""
        self.fast_model = model
        if not self._custom_escalation:
            self.escalation_model = default_escalation_model(model, has_openai=self._has_openai_key())
        self.cancel_speculative("planner_switched")
        self._spec_utt_counts.clear()

    def cancel_speculative(self, _reason: str = "") -> None:
        """Cancel any in-flight speculative planning task and discard cached speculative plans."""
        t, self._spec_task = self._spec_task, None
        self._spec_plan = None
        self._spec_norm = ""
        if t is not None and not t.done():
            t.cancel()

    def clear_speculative_utt(self, utt_id: int) -> None:
        self._spec_utt_counts.pop(utt_id, None)

    # ── Pre-focus target-window routing (skip the Round-1 planner call that only emits focus_window) ──
    @staticmethod
    def _route_key(text: str, ctx: DeskContext) -> tuple[Any, ...]:
        from ..voice.turn_decider import compact_turn_text
        act = ctx.active
        return (compact_turn_text(text), act.address if act else "", act.title if act else "",
                tuple((w.address, w.cls) for w in ctx.windows))

    def _target_route_task(self, text: str, ctx: DeskContext, *, origin: str,
                           turn_id: int | None = None) -> asyncio.Task[TargetDecision] | None:
        """The shared target-window verdict task for this utterance on this window set (None: nothing to route —
        no router, no focused window, or no other open window). Never cancelled once started (it runs in a worker
        thread; a waiter that gives up just stops waiting), so speculation and the turn can both wait on it."""
        r = self.target_router
        if r is None or not r.enabled or ctx.active is None:
            return None
        if not any(w.address != ctx.active.address for w in ctx.windows):
            return None
        key = self._route_key(text, ctx)
        now = time.monotonic()
        hit = self._route_tasks.get(key)
        if hit is not None and now - hit[0] <= ROUTE_CACHE_TTL_S and not hit[1].cancelled():
            return hit[1]
        for k in [k for k, (t0, _t) in self._route_tasks.items() if now - t0 > ROUTE_CACHE_TTL_S]:
            del self._route_tasks[k]
        while len(self._route_tasks) >= ROUTE_CACHE_MAX:
            del self._route_tasks[next(iter(self._route_tasks))]
        task = asyncio.get_running_loop().create_task(asyncio.to_thread(r.decide, text, ctx), name="brain-route")

        def _done(t: asyncio.Task[TargetDecision]) -> None:
            if t.cancelled():
                return
            if (exc := t.exception()) is not None:
                self._rec("brain.target_window", turn_id=turn_id, origin=origin, text=text, choice="",
                          reason="error", prefocus=False, error=f"{type(exc).__name__}: {exc}"[:160])
                return
            dec = t.result()
            if dec.model:  # a real classification call was made (skips are recorded with the turn's outcome)
                self._rec("brain.target_window", turn_id=turn_id, origin=origin, text=text, **dec.to_record())

        task.add_done_callback(_done)
        self._route_tasks[key] = (now, task)
        return task

    async def _await_route(self, task: asyncio.Task[TargetDecision]) -> tuple[TargetDecision | None, float]:
        """Wait for a verdict, never past the router's timeout counted from when the call started (a verdict
        speculation already fetched is instant). Returns (decision or None on timeout / error, waited ms)."""
        t0 = time.monotonic()
        started = next((s for s, t in self._route_tasks.values() if t is task), t0)
        limit = self.target_router.timeout_s if self.target_router is not None else 0.0
        if not task.done():
            await asyncio.wait({task}, timeout=max(0.0, limit - (t0 - started)))
        waited = round((time.monotonic() - t0) * 1000, 1)
        if not task.done() or task.cancelled() or task.exception() is not None:
            return None, waited
        return task.result(), waited

    async def _prefocus(self, dec: TargetDecision, epoch: int) -> tuple[Step, Outcome]:
        """Focus the routed window (by address) exactly like a plan's own focus_window step, minus the planner."""
        w = dec.window
        assert w is not None
        st = Step("fast", fast="focus_window", args={"address": w.address, "label": w.cls})
        # deliberately NOT ``_run`` (which marks the turn as acted): a focus switch is reversible and emits no input
        # into any app, so a revised final transcript of this utterance may still replace the turn
        await self._hold_point(epoch)
        self._set_phase("acting")
        self.bus.emit("action", phrase=phrase(st))
        if hasattr(self.desk, "set_settle_mode"):
            self.desk.set_settle_mode("full")
        try:
            out = await self.desk.fast("focus_window", dict(st.args), epoch)
        finally:
            if hasattr(self.desk, "set_settle_mode"):
                self.desk.set_settle_mode(None)
        if _prefocus_ok(out):  # a focus that verifiably did nothing must not leave a hint about the other app
            self.typed_before = ""
            self._focus_hint = w.cls
        return st, out

    def _drop_prefocus_repeat(self, steps: list[Step], prefocused: Step, turn_id: int | None,
                              rnd: int) -> list[Step]:
        """Skip the planner's own ``focus_window`` of the window pre-focus just focused, however it names it (address,
        class, an alias like "chrome" / "terminal", a title): resolved to a window like the step itself would be.
        Only leading repeats (before any other step): once the plan has done something ("... paste in Discord, then
        back to Chrome"), a later focus of the same window is real work."""
        addr = str(prefocused.args.get("address") or "")
        resolve = getattr(self.desk, "resolve_window", None)

        def _repeat(st: Step) -> bool:
            if st.op != "fast" or st.fast != "focus_window":
                return False
            a = st.args
            if str(a.get("address") or "").strip():
                return str(a.get("address")).strip() == addr
            who = str(a.get("app") or a.get("label") or a.get("window") or a.get("title") or "").strip()
            if not who:
                return False
            if who.lower() == str(prefocused.args.get("label") or "").lower():
                return True
            if callable(resolve):
                with contextlib.suppress(Exception):
                    w = resolve(who)
                    return w is not None and w.address == addr
            return False

        out: list[Step] = []
        skipped: list[str] = []
        leading = True
        for st in steps:
            if leading and _repeat(st):
                skipped.append(st.describe())
                continue
            leading = False
            out.append(st)
        if skipped:
            self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="dedup_prefocus", skipped=skipped)
        return out

    def start_speculate(self, text: str, *, utt_id: int | None = None) -> asyncio.Task[SpeculativePlan | None] | None:
        """Launch read-only speculative planning in the background (coalesced per compound-normalized text)."""
        from ..voice.turn_decider import _ends_incomplete, compact_turn_text, normalize_turn_text
        if not self.speculative_planning or self.busy or self.confirming or self.walkthrough_active:
            return None
        raw = " ".join(text.split())
        norm = normalize_turn_text(raw)
        key = compact_turn_text(norm)
        if not key or len(norm.split()) < 2 or _ends_incomplete(raw):
            return None
        if self._spec_task is not None and not self._spec_task.done():
            if self._spec_norm == key:
                return self._spec_task
            self._spec_task.cancel()
        if self._spec_plan is not None and compact_turn_text(self._spec_plan.norm_text) == key:
            return None
        self._spec_norm = key
        task = asyncio.get_running_loop().create_task(self.speculate(raw, utt_id=utt_id), name="brain-speculate")
        self._spec_task = task
        self._spec_started_at = time.monotonic()

        def _done(t: asyncio.Task[SpeculativePlan | None]) -> None:
            if self._spec_task is t:
                self._spec_task = None
            if not t.cancelled():
                with contextlib.suppress(Exception):
                    t.exception()

        task.add_done_callback(_done)
        return task

    async def speculate(self, text: str, *, utt_id: int | None = None) -> SpeculativePlan | None:
        """Strictly read-only ``claude-haiku-5-5`` planning on a stable live partial.

        NEVER executes steps, clicks, types, mutates HUD/state, touches history, or triggers confirmations.
        """
        from ..voice.pipeline import stop_word
        from ..voice.turn_decider import _ends_incomplete, compact_turn_text, normalize_turn_text

        if not self.speculative_planning or self.busy or self.confirming or self.walkthrough_active:
            return None
        if bool(getattr(self.desk, "paused", False)) or self.spend.exhausted:
            return None
        raw = " ".join(text.split())
        norm = normalize_turn_text(raw)
        key = compact_turn_text(norm)
        if not key or len(norm.split()) < 2:
            return None
        if _ends_incomplete(raw) or stop_word(raw) is not None or match_local(raw) is not None:
            return None
        if utt_id is not None and self._spec_utt_counts.get(utt_id, 0) >= _SPEC_MAX_PER_UTT:
            return None

        ctx = self.desk.context()
        win_addr = ctx.active.address if ctx.active is not None else ""
        win_title = ctx.active.title if ctx.active is not None else ""
        rgen = self._current_read_gen()

        # Skip fast-lane single-shot utterances (0 ms local execution doesn't need Haiku)
        if self.fast_lane and not TEACHING.match(raw):
            if hasattr(self.desk, "match_fast"):
                with contextlib.suppress(Exception):
                    if self.desk.match_fast(raw, self.desk.epoch.current) is not None:
                        return None
            act_cls = ctx.active.cls if ctx.active else ""
            act_title = ctx.active.title if ctx.active else ""
            if match_edit_keys(raw, act_cls) is not None or match_direct_click(raw, act_cls, act_title) is not None:
                return None

        # Skip speculative planning when upfront routing switches models OR requires a Round-1 screenshot
        # (speculation runs read-only without forced visual capture, so committing it would plan blind).
        route = route_initial_model(raw, ctx, fast=self.fast_model, frontier=self.escalation_model)
        if route.use_frontier or route.prefer_vision:
            return None

        # Already cached for exact same text + window + read_gen?
        if (self._spec_plan is not None
                and self._spec_plan.matches(norm, win_addr, win_title, rgen, self.fast_model.id)):
            return self._spec_plan

        # Target-window routing runs alongside this read: a command whose first action needs another open window
        # ("stop the Wireshark capture" while Chrome is focused) must not be planned on this window's UI. The turn
        # reuses the same verdict to pre-focus that window and plan Round 1 there (no wasted speculative call).
        route_task = self._target_route_task(raw, ctx, origin="speculate")
        percept = await self._perceive(raw, 1, [], None, read_only=True)
        if route_task is not None:
            dec, _waited = await self._await_route(route_task)
            if dec is not None and dec.prefocus:
                self._rec("brain.speculate_skip", utt_id=utt_id, text=raw, reason="prefocus_target",
                          window=dec.window.cls if dec.window else "")
                return None
        if percept is not None and getattr(percept, "hud_blocked_image", False):
            return None  # never flicker the live HUD or plan blind during read-only speculation
        if self.confirming or (self.busy and compact_turn_text(self._said) != key):
            return None
        # Re-check frontier / visual routing if zero AT-SPI controls discovered
        if percept is not None and percept.ui_count == 0:
            route2 = route_initial_model(raw, ctx, fast=self.fast_model, frontier=self.escalation_model, ui_count=0)
            if route2.use_frontier or route2.prefer_vision:
                return None

        # Snapshot read_gen AFTER perception so an idle fresh speculative read that committed refs keeps #cid valid
        # instead of tripping a false changed_inflight discard.
        if percept is not None and percept.ui_read_gen > 0:
            rgen = percept.ui_read_gen
        else:
            rgen = self._current_read_gen()

        model = self.fast_model
        plan_images = [f for _c, f in percept.images] if percept else None
        prompt_text = self.prompt(ctx, raw, 1, [], percept, include_latest_history=True)
        try:
            tab = open_tab(
                self.spend,
                model.worst_usd(len(prompt_text) + len(SYSTEM), image_tokens(plan_images)),
                f"spec-{model.id}",
            )
        except BudgetExceeded:
            return None

        if utt_id is not None:
            self._spec_utt_counts[utt_id] = self._spec_utt_counts.get(utt_id, 0) + 1
        t0 = time.monotonic()
        abandoned = threading.Event()

        def _run_spec_plan() -> tuple[Plan, Usage] | None:
            if not tab.try_begin():
                return None
            try:
                if plan_images:
                    res = self.llm.plan(model, prompt_text, plan_images)
                else:
                    res = self.llm.plan(model, prompt_text)
            except ProviderError as e:
                u = e.usage
                billed_usd = u.usd if u is not None else (None if e.billed else 0.0)
                tab.done(billed_usd)
                if abandoned.is_set() and (u is not None or e.billed):
                    self._rec(
                        "brain.speculate_cancelled", utt_id=utt_id, text=raw, model=model.id,
                        latency_ms=round((time.monotonic() - t0) * 1000, 1),
                        usd=u.usd if u is not None else tab.reserved,
                        in_tok=u.in_tok if u is not None else 0,
                        out_tok=u.out_tok if u is not None else 0,
                        cached_tok=u.cached_tok if u is not None else 0,
                        reasoning_tok=u.reasoning_tok if u is not None else 0,
                        ttfb_ms=round(u.ttfb_ms, 1) if u is not None else 0.0,
                        first_tok_ms=round(u.first_tok_ms, 1) if u is not None else 0.0,
                        error=str(e),
                    )
                raise
            except BaseException:
                tab.done(0.0)
                raise
            tab.done(res[1].usd)
            if abandoned.is_set():
                u = res[1]
                self._rec(
                    "brain.speculate_cancelled", utt_id=utt_id, text=raw, model=model.id,
                    latency_ms=round((time.monotonic() - t0) * 1000, 1),
                    usd=u.usd, in_tok=u.in_tok, out_tok=u.out_tok, cached_tok=u.cached_tok,
                    reasoning_tok=u.reasoning_tok, ttfb_ms=round(u.ttfb_ms, 1),
                    first_tok_ms=round(u.first_tok_ms, 1),
                )
            return res

        try:
            result = await asyncio.to_thread(_run_spec_plan)
        except ProviderError:
            return None
        except BaseException:
            abandoned.set()
            raise
        finally:
            tab.close()
        if result is None:
            return None
        spec_plan, usage = result

        # Verify window + read_gen remained stable during the speculative Haiku call
        ctx_after = self.desk.context()
        addr_after = ctx_after.active.address if ctx_after.active is not None else ""
        title_after = ctx_after.active.title if ctx_after.active is not None else ""
        rgen_after = self._current_read_gen()
        if addr_after != win_addr or title_after != win_title or rgen_after != rgen:
            self._rec(
                "brain.speculate_discard", reason="changed_inflight", text=raw, model=model.id,
                usd=usage.usd, in_tok=usage.in_tok, out_tok=usage.out_tok, cached_tok=usage.cached_tok,
                reasoning_tok=usage.reasoning_tok, ttfb_ms=round(usage.ttfb_ms, 1),
                first_tok_ms=round(usage.first_tok_ms, 1),
            )
            return None

        entry = SpeculativePlan(
            norm_text=norm, raw_text=raw, model_id=model.id, plan=spec_plan, usage=usage,
            percept=percept, ctx=ctx, window_address=win_addr, window_title=win_title,
            read_gen=rgen, created_at=time.monotonic(),
        )
        self._spec_plan = entry
        self._rec(
            "brain.speculate", utt_id=utt_id, text=raw, model=model.id,
            latency_ms=round((time.monotonic() - t0) * 1000, 1),
            ttfb_ms=round(usage.ttfb_ms, 1), first_tok_ms=round(usage.first_tok_ms, 1),
            in_tok=usage.in_tok, out_tok=usage.out_tok, cached_tok=usage.cached_tok,
            reasoning_tok=usage.reasoning_tok, usd=usage.usd,
            steps=len(spec_plan.steps), ignore=spec_plan.ignore,
        )
        return entry

    def _take_speculative(self, text: str, ctx: DeskContext, read_gen: int,
                          model_id: str) -> tuple[SpeculativePlan | None, str]:
        """Consume ``self._spec_plan`` ONLY when normalized text + window + read_gen + model match."""
        from ..voice.turn_decider import compact_turn_text, normalize_turn_text

        entry, self._spec_plan = self._spec_plan, None
        if entry is None:
            return None, ""
        norm = normalize_turn_text(text)
        win_addr = ctx.active.address if ctx.active is not None else ""
        win_title = ctx.active.title if ctx.active is not None else ""
        if entry.matches(norm, win_addr, win_title, read_gen, model_id):
            return entry, "hit"
        reason = ("text_mismatch" if compact_turn_text(entry.norm_text) != compact_turn_text(norm) else
                  "window_changed" if (entry.window_address != win_addr or entry.window_title != win_title) else
                  "read_gen_changed" if entry.read_gen != read_gen else
                  "model_mismatch" if entry.model_id != model_id else "expired")
        return None, reason

    def _budget_hit(self, e: BudgetExceeded, m: TurnMetrics) -> None:
        self.say("Spend cap reached — muting")
        self.bus.emit("log", msg=str(e), budget_exceeded=True)
        m.outcome = "budget"
        if self.on_budget is not None:
            self.on_budget()

    def _llm_accepts_stream_cbs(self) -> bool:
        try:
            sig = inspect.signature(self.llm.plan)
            return "on_say" in sig.parameters and "on_first_step" in sig.parameters
        except (TypeError, ValueError):
            return False

    async def _settle_pre_resolve(self, st: Step) -> None:
        """Hand Step 1 the streamed-plan pre-resolution, or drop it, before Step 1 observes.

        If ``st`` is the very step it was launched for, its read-only decider call is exactly what ``engine.step``
        would run next, so wait for it to land and let the step consume the cached choice: never cancel it on a
        timer only to repeat the same call (live 2026-12-15: a 0.35 s cap threw away a 330 ms
        ``gemini-decision-1`` call, then re-ran it: +350 ms dead wait and a double bill). Any other step 1 (the
        plan changed, the step was deduped) cancels it at once, so it can never linger into Step 1."""
        pt, self._pre_resolve_task = self._pre_resolve_task, None
        sig, self._pre_resolve_sig = self._pre_resolve_sig, None
        if pt is None:
            return
        if not pt.done() and sig == (st.op, st.target):
            try:
                await asyncio.wait({pt})  # never raises for pt's own outcome; our own cancellation still propagates
            finally:
                if not pt.done():
                    pt.cancel()  # the turn was cancelled while waiting: the pre-resolve dies with it
        if not pt.done():
            pt.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await pt
        elif not pt.cancelled():
            pt.exception()  # mark retrieved (pre_resolve_step1 already swallows its own errors)

    async def _plan(self, model: BrainModel, prompt: str, m: TurnMetrics, *,
                    rnd: int = 1, escalated: bool = False, turn_id: int | None = None,
                    images: list[Any] | None = None,
                    epoch: int | None = None, is_question: bool = False,
                    can_pre_resolve: bool = False, percept: Perception | None = None) -> Plan | None:
        worst = model.worst_usd(len(prompt) + len(SYSTEM), image_tokens(images))
        try:
            tab = open_tab(self.spend, worst, model.id)
        except BudgetExceeded as e:
            self._budget_hit(e, m)
            self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="budget", error=str(e))
            return None

        loop = asyncio.get_running_loop()
        streamed_card = False
        plan_done = False
        last_say_emit_t = 0.0
        last_say_emit_len = 0

        def _clear_streamed_card() -> None:
            nonlocal streamed_card
            if streamed_card:
                streamed_card = False
                self._streamed_say_card = False
                self.bus.emit("overlay_clear", id=_SAY_CARD_ID)
                self.overlays.pop(_SAY_CARD_ID, None)

        def _emit_stream_say(txt: str) -> None:
            nonlocal streamed_card
            if plan_done or (epoch is not None and self.desk.epoch.current != epoch):
                return
            self.bus.emit("say", text=txt, card=True, id=_SAY_CARD_ID, streaming=True)
            self._show_say_card(txt)
            streamed_card = True
            self._streamed_say_card = True

        def _on_say_thread(say_so_far: str) -> None:
            nonlocal last_say_emit_t, last_say_emit_len
            if epoch is not None and self.desk.epoch.current != epoch:
                return
            txt = say_so_far.strip()[:SAY_MAX]
            if not txt:
                return
            # Stream Q&A answers immediately at TTFB; only stream non-question cards once clearly multi-line/long
            if not (is_question or len(txt) > 80 or "\n" in txt):
                return
            now = time.monotonic()
            first = last_say_emit_len == 0
            if not first and (now - last_say_emit_t) < _STREAM_SAY_THROTTLE_S:
                return
            if not first and (len(txt) - last_say_emit_len) < _STREAM_SAY_MIN_CHARS and "\n" not in txt[last_say_emit_len:]:
                return
            last_say_emit_t = now
            last_say_emit_len = len(txt)
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_emit_stream_say, txt)

        def _launch_pre_resolve(step_dict: dict[str, Any]) -> None:
            if plan_done or not can_pre_resolve or epoch is None or self.desk.epoch.current != epoch:
                return
            if bool(getattr(self.desk, "paused", False)):
                return
            fn = getattr(self.desk, "pre_resolve_step1", None)
            if not callable(fn):
                return
            try:
                p_one = parse_plan({"steps": [step_dict], "done": True})
            except Exception:  # noqa: BLE001
                return
            if not p_one.steps:
                return
            st1 = p_one.steps[0]
            if st1.op not in (*_CLICK_STEP_OPS, "hover", "slider") or not st1.target or st1.quote:
                return
            if st1.at is not None or parse_region_target(st1.target)[1] is not None:
                return
            # Skip pre-resolution if we can't afford reserving the decider step
            try:
                # this launch's own reservation (a retried plan launches again: each closes exactly its own tab)
                pre_tab = open_tab(self.spend, STEP_RESERVE_USD, "engine step")
            except BudgetExceeded:
                return
            ui_rgen = percept.ui_read_gen if percept is not None else -1
            ui_win = percept.ui_window if percept is not None else ""
            raw_cid, _ = parse_cid_target(st1.target)
            fb_lbl = percept.ui_cands.get(raw_cid, "") if (percept is not None and raw_cid is not None) else ""

            async def _run_pre() -> None:
                await fn(st1.target, epoch, cid_read_gen=ui_rgen, cid_window=ui_win,
                         fallback_label=fb_lbl, bill=pre_tab, value_only=(st1.op == "slider"))

            old = self._pre_resolve_task  # a leftover from an earlier round never outlives its replacement
            if old is not None and not old.done():
                old.cancel()
            pt = loop.create_task(_run_pre(), name="step1-preresolve")
            # closed when the task ends however it ends, even cancelled before its first tick (when a coroutine's own
            # ``finally`` never runs)
            pt.add_done_callback(lambda _t: pre_tab.close())
            self._pre_resolve_task = pt
            self._pre_resolve_sig = (st1.op, st1.target)

        def _on_first_step_thread(step_dict: dict[str, Any]) -> None:
            if not can_pre_resolve or epoch is not None and self.desk.epoch.current != epoch:
                return
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_launch_pre_resolve, step_dict)

        use_cbs = self._llm_accepts_stream_cbs()

        def _call() -> tuple[Plan, Usage]:
            if use_cbs:
                cbs = {"on_say": _on_say_thread, "on_first_step": _on_first_step_thread}
                if images:
                    return self.llm.plan(model, prompt, images, **cbs)
                return self.llm.plan(model, prompt, **cbs)
            if images:
                return self.llm.plan(model, prompt, images)
            return self.llm.plan(model, prompt)

        attempt = 0
        while True:
            t = time.monotonic()
            cur_tab = tab
            abandoned = threading.Event()

            def _call_with_tab(
                _tab: Tab = cur_tab, _abandoned: threading.Event = abandoned, _t0: float = t,
            ) -> tuple[Plan, Usage] | None:
                if not _tab.try_begin():
                    return None
                try:
                    res = _call()
                except ProviderError as e:
                    u = e.usage
                    _tab.done(u.usd if u is not None else (None if e.billed else 0.0))
                    if _abandoned.is_set() and (u is not None or e.billed):
                        self._rec(
                            "brain.plan_cancelled", turn_id=turn_id, round=rnd, model=model.id,
                            escalated=escalated, latency_ms=round((time.monotonic() - _t0) * 1000, 1),
                            usd=u.usd if u is not None else _tab.reserved,
                            in_tok=u.in_tok if u is not None else 0,
                            out_tok=u.out_tok if u is not None else 0,
                            cached_tok=u.cached_tok if u is not None else 0,
                            reasoning_tok=u.reasoning_tok if u is not None else 0,
                            ttfb_ms=round(u.ttfb_ms, 1) if u is not None else 0.0,
                            first_tok_ms=round(u.first_tok_ms, 1) if u is not None else 0.0,
                            error=str(e),
                        )
                    raise
                except BaseException:
                    _tab.done(0.0)
                    raise
                _tab.done(res[1].usd)
                if _abandoned.is_set():
                    u = res[1]
                    self._rec(
                        "brain.plan_cancelled", turn_id=turn_id, round=rnd, model=model.id,
                        escalated=escalated, latency_ms=round((time.monotonic() - _t0) * 1000, 1),
                        usd=u.usd, in_tok=u.in_tok, out_tok=u.out_tok, cached_tok=u.cached_tok,
                        reasoning_tok=u.reasoning_tok, ttfb_ms=round(u.ttfb_ms, 1),
                        first_tok_ms=round(u.first_tok_ms, 1),
                    )
                return res

            try:
                res_pair = await asyncio.to_thread(_call_with_tab)
                cur_tab.close()
                if res_pair is None:
                    plan_done = True
                    return None
                plan, usage = res_pair
                break
            except ProviderError as e:
                cur_tab.close()
                _clear_streamed_card()
                u = e.usage
                m.usd += u.usd if u is not None else 0.0
                lat = round((time.monotonic() - t) * 1000, 1)
                kind = getattr(e, "kind", "")
                same_epoch = epoch is None or self.desk.epoch.current == epoch
                if attempt == 0 and getattr(e, "retryable", False) and same_epoch:
                    # one clean retry on a fresh connection: a single hung / dropped request never ends the turn
                    attempt += 1
                    pt, self._pre_resolve_task = self._pre_resolve_task, None
                    if pt is not None and not pt.done():
                        pt.cancel()
                    last_say_emit_t, last_say_emit_len = 0.0, 0
                    self._rec("brain.plan_retry", turn_id=turn_id, round=rnd, model=model.id, error_kind=kind,
                              error=str(e), latency_ms=lat)
                    self.bus.emit("log", msg=f"plan {kind or 'error'} after {lat:.0f} ms; retrying once")
                    if kind == "timeout":
                        self.say("Slow response — retrying")
                    try:
                        tab = open_tab(self.spend, worst, model.id)
                    except BudgetExceeded as be:
                        plan_done = True
                        self._budget_hit(be, m)
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="budget", error=str(be))
                        return None
                    continue
                plan_done = True
                if kind == "timeout":
                    self.say("Planner timed out — try again")
                elif kind == "auth":
                    msg_low = str(e).lower()
                    if "no openai key" in msg_low:
                        self.say("Terra unavailable (no OpenAI key)")
                    elif model.provider == "openai_responses_ws" or "openai" in msg_low:
                        self.say("OpenAI auth failed")
                    else:
                        self.say("Brain error — try again")
                else:
                    self.say("Brain error — try again")
                self.bus.emit("log", msg=f"plan failed: {e}")
                self._rec("brain.error", turn_id=turn_id, where="plan", round=rnd, model=model.id,
                          escalated=escalated, error=str(e), traceback=traceback.format_exc(),
                          latency_ms=lat, usd=u.usd if u is not None else 0.0, error_kind=kind or None,
                          attempts=attempt + 1)
                m.outcome = "error"
                return None
            except BaseException as e:
                abandoned.set()
                cur_tab.close()
                plan_done = True
                _clear_streamed_card()
                if isinstance(e, Exception):
                    self._rec("brain.error", turn_id=turn_id, where="plan", round=rnd, model=model.id,
                              exc_type=type(e).__name__, error=str(e), traceback=traceback.format_exc())
                raise
        plan_done = True
        if plan.ignore:
            _clear_streamed_card()
            pt, self._pre_resolve_task = self._pre_resolve_task, None
            if pt is not None and not pt.done():
                pt.cancel()
        elif not plan.say:
            _clear_streamed_card()
        lat_ms = (time.monotonic() - t) * 1000
        m.plan_ms.append(lat_ms)
        m.usd += usage.usd
        m.models.append(model.id)
        m.cache_read += usage.cached_tok
        self._rec(
            "brain.plan", turn_id=turn_id, round=rnd, model=model.id, escalated=escalated,
            prompt=prompt, plan=_serialize_plan(plan), latency_ms=round(lat_ms, 1), images=len(images or ()),
            ttfb_ms=round(usage.ttfb_ms, 1), first_tok_ms=round(usage.first_tok_ms, 1),
            in_tok=usage.in_tok, out_tok=usage.out_tok, cached_tok=usage.cached_tok,
            reasoning_tok=usage.reasoning_tok, usd=usage.usd,
        )
        return plan

    def _start_prime(self, teaching: bool) -> None:
        """Closed-loop verification: let the desk take the pre-action baseline while the planner thinks (never on
        the action's critical path, never concurrently with perception's own screenshot)."""
        start_prime = getattr(self.desk, "start_prime", None)
        if callable(start_prime) and not teaching:
            start_prime()

    @staticmethod
    def _note_action(m: TurnMetrics, out: Outcome, origin: float) -> None:
        """First-action latency from the moment the input was really emitted (verification runs after it)."""
        if out.acted and m.first_action_ms is None:
            at = out.acted_at if out.acted_at is not None else time.monotonic()
            m.first_action_ms = max(0.0, (at - origin) * 1000)

    @staticmethod
    def _silent_noop(st: Step, out: Outcome) -> bool:
        """The step reported success but closed-loop verification saw nothing change where it must have."""
        return out.ok and not out.duplicate and out.settle == "no_change" and expects_visible_change(st)

    def _record_no_change(self, st: Step, results: list[str], turn_id: int | None, rnd: int, where: str) -> None:
        results.append(_NO_CHANGE_HINT)
        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="silent_noop", step=st.describe(),
                  effect=step_effect(st), where=where)

    def _recent_non_system_audio(self) -> bool:
        """True if the immediately preceding turn adjusted a browser tab, stream, app, or slider audio control.

        Prevents bare follow-ups like 'Set the volume to 0%' right after 'Turn down this Twitch stream'
        from being hijacked by the Direct Tier 0 system-volume fast-lane, without suppressing system volume
        after ordinary non-audio Chrome/tab turns (like 'switch to Chrome').
        """
        prior = list(self.history)[:-1]
        if not prior:
            return False
        last = prior[-1]
        did_blob = " ".join(last.did)
        if re.search(r"\b(app_audio|mute site|unmute site)\b", did_blob, re.I):
            return True
        if re.search(r"\bslider\b", did_blob) and _AUDIO_WORD_RE.search(did_blob):
            return True
        if re.search(r"\b(set_volume|mute)\b", did_blob):
            return False
        return bool(_AUDIO_WORD_RE.search(last.said) and _NON_SYS_AUDIO_TARGET.search(last.said))

    async def _turn(self, text: str, spoken_at: float | None, *, allow_fast: bool = False,
                    pre_executed: list[str] | None = None,
                    pre_executed_steps: list[Step] | None = None,
                    resume_on_command: bool = False,
                    steered: bool = False,
                    steer_origin: str = "",
                    steer_did: list[str] | None = None) -> None:
        epoch = self.desk.epoch.current
        if callable(clr := getattr(self.desk, "clear_region_cache", None)):
            clr()
        t0 = time.monotonic()
        origin = spoken_at if spoken_at is not None else t0
        turn_id = self.recorder.next_turn() if self.recorder is not None else None
        turn = Turn(text)
        self.history.append(turn)
        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._turn_of[cur_task] = turn
        if self._active is not None and cur_task is not None and self._active.task is cur_task:
            active_rec = self._active
            active_rec.turn = turn
            active_rec.request = text
        else:
            aid = self._next_active_turn_id()
            active_rec = _ActiveTurn(task=cur_task, turn_id=aid, request=text, turn=turn)
            self._active = active_rec
        self.bus.emit("heard", text=text)
        m = TurnMetrics(text)
        self.metrics.append(m)
        results: list[str] = []
        pre_done_ok: set[str] = set()
        pre_done_sigs: set[tuple[Any, ...]] = set()
        pre_done_fast_keys: set[tuple[str, str, str]] = set()
        if pre_executed_steps:
            for ps in pre_executed_steps:
                pre_done_sigs.add(_step_sig(ps))
                pre_done_ok.add(f"{ps.describe()}: ok")
                if (fk := _fast_dedup_key(ps)) is not None:
                    pre_done_fast_keys.add(fk)
                    # Also match label vs app alias for focus_window/launch_app
                    lbl = str(ps.args.get("label") or "").strip().lower()
                    if ps.fast in ("focus_window", "launch_app") and lbl:
                        pre_done_fast_keys.add(("fast", ps.fast, lbl))
                        pre_done_fast_keys.add(("fast", ps.fast, lbl.rsplit(".", 1)[-1]))
        if pre_executed:
            for item in pre_executed:
                results.append(item)
                turn.did.append(item)
                if item.endswith(": ok") or ": ok " in item:
                    pre_done_ok.add(item.split(" -> ", 1)[0])
            results.append("(the safe navigation/focus clause above ALREADY ran speculatively while the user was "
                           "speaking — do NOT repeat it; plan only the remaining actions, or empty steps with "
                           "done=true if nothing else is needed)")
        if steered:
            allow_fast = False
            did_s = "; ".join((steer_did or ())[-6:]) if steer_did else "none yet"
            results.append(
                f'(MID-TURN STEER: The user redirected the running task "{_scrub_memory(steer_origin)}" with this '
                f"correction. Verified actions already completed before steering: {did_s}. "
                f"Do NOT automatically undo prior actions unless asked; adapt from the current screen state, "
                f"and mark any newly proposed destructive step destructive=true for fresh confirmation.)"
            )
        self._focus_hint = ""
        self._dialog_hint = ""
        self._field_target = ""
        self._said, self._approved = text, []
        first_ctx = self.desk.context()
        if first_ctx.active is not None:
            safe_act_40 = self._safe_title(first_ctx.active, 40)
            turn.app = _scrub_memory(f"{first_ctx.active.cls} {safe_act_40}".strip())
            active_rec.active_app = turn.app
        if self.recorder is not None:
            aw = ({
                "cls": first_ctx.active.cls, "title": self._safe_title(first_ctx.active, 90),
                "workspace": first_ctx.active.workspace, "address": first_ctx.active.address,
                "rect": first_ctx.active.rect,
            } if first_ctx.active else None)
            self._rec(
                "turn.start", epoch=epoch, turn_id=turn_id, text=text, active_window=aw,
                monitor=first_ctx.monitor, monitors=first_ctx.monitors, cursor=first_ctx.cursor,
                open_windows=[{"cls": w.cls, "title": self._safe_title(w, 40), "workspace": w.workspace}
                              for w in first_ctx.windows[:16]],
            )
            rect = GRect(*first_ctx.active.rect) if (first_ctx.active and first_ctx.active.rect) else None
            self.recorder.capture_async("turn_start", rect, turn_id=turn_id, epoch=epoch)
        pending_resume = resume_on_command

        def _ensure_resumed() -> None:
            nonlocal pending_resume
            if pending_resume:
                pending_resume = False
                self._resume_desk()

        escalate = escalated = False
        fails = unchanged = no_change_replans = escalated_fails = 0
        prev_ui_count: int | None = None
        last_noop_step: Step | None = None
        fell_back = False  # a fast lane already acted (and missed / did nothing): round 1 is a recovery round
        any_succeeded = bool(pre_executed)
        last_error = ""
        seen_stuck: dict[tuple[tuple[tuple[Any, ...], str], ...], int] = {}
        wt_active = self.walkthrough_active
        if wt_active:
            allow_fast = False
        teaching = bool(TEACHING.match(text))  # point, never act: no fast lane either
        if teaching:
            self._rec("brain.decision", turn_id=turn_id, round=0, decision="teaching_mode")
        # P5.2 upfront smart model routing & P5.3 dynamic round budget
        route = route_initial_model(text, first_ctx, fast=self.fast_model, frontier=self.escalation_model)
        turn_max_rounds = self.complex_max_rounds if (route.complex_workflow or is_complex_workflow(text, first_ctx)) \
            else self.max_rounds
        # Round 1's UI read started alongside target-window routing (cancelled in ``finally`` if never consumed)
        early_percept: asyncio.Task[tuple[Perception | None, float]] | None = None
        try:
            # ── Speedup 1: Direct Tier 0 & Direct Tier 1 Click Fast-Lanes (skip Haiku planning hop) ──
            if allow_fast and not teaching and not wt_active and not pre_executed and not steered:
                fp = self.desk.match_fast(text, epoch) if hasattr(self.desk, "match_fast") else None
                if fp is not None and fp.name in ("set_volume", "mute") and not _EXPLICIT_SYS_AUDIO.search(text) \
                        and self._recent_non_system_audio():
                    fp = None  # let planner resolve anaphora ("the volume") against the recent tab/stream/app turn
                if fp is not None:
                    st_t0 = Step("fast", fast=fp.name, args=dict(fp.args))
                    where_t0 = [(first_ctx.active.cls, first_ctx.active.title)] if first_ctx.active else [("", "")]
                    if self._why(st_t0, where_t0) is None:
                        _ensure_resumed()
                        self._rec("brain.decision", turn_id=turn_id, round=0, decision="fast_lane_tier0",
                                  fast=fp.name, args=fp.args)
                        await self._hold_point(epoch)
                        out = await self._run(st_t0, epoch, settle_mode="full", terminal=True)
                        m.steps += 1
                        m.models.append("tier0-fast")
                        self._note_action(m, out, origin)
                        s_t0 = summary(st_t0, out)
                        turn.did.append(s_t0)
                        if out.ok and not self._silent_noop(st_t0, out):
                            m.outcome = "done"
                            return
                        if out.declined:
                            m.outcome = "declined"
                            return
                        low_detail = (out.detail or "").lower()
                        if "escape the isolated session" in low_detail or "input disabled" in low_detail:
                            msg = _friendly_failure(st_t0, out.detail)
                            turn.note = msg
                            self.say(msg)
                            m.outcome = "failed"
                            return
                        # Tier 0 fast-lane missed (Chrome tab not found, a launcher that exited non-zero) or verifiably
                        # did nothing: fall back cleanly to the planner with that recorded, so it tries another way
                        results.append(s_t0)
                        fell_back = True
                        if out.ok:
                            self._record_no_change(st_t0, results, turn_id, 0, "fast_lane_tier0")
                            unchanged += 1
                            last_noop_step = st_t0
                            last_error = _no_change_failure(st_t0)
                        else:
                            fails += 1
                            last_error = _friendly_failure(st_t0, out.detail)
                        self.bus.emit("log", msg=f"tier0-fast {'did nothing' if out.ok else 'failed'} "
                                                 f"({out.detail}); falling back to planner")
                else:
                    act_cls = first_ctx.active.cls if first_ctx.active else ""
                    act_title = first_ctx.active.title if first_ctx.active else ""
                    edit_keys = match_edit_keys(text, act_cls)
                    click_target = None if edit_keys is not None else match_direct_click(text, act_cls, act_title)
                    if edit_keys is not None:
                        st_key = Step("key", keys=edit_keys)
                        where_k = [(act_cls, act_title)]
                        if self._why(st_key, where_k) is None:
                            _ensure_resumed()
                            self._rec("brain.decision", turn_id=turn_id, round=0, decision="fast_lane_edit_keys",
                                      keys=edit_keys)
                            await self._hold_point(epoch)
                            out = await self._run(st_key, epoch, settle_mode="full", terminal=True)
                            m.steps += 1
                            m.models.append("edit-keys")
                            self._note_action(m, out, origin)
                            s_key = summary(st_key, out)
                            turn.did.append(s_key)
                            if (out.ok and not self._silent_noop(st_key, out)) or out.declined:
                                m.outcome = "done" if out.ok else "declined"
                                return
                            results.append(s_key)
                            fell_back = True
                            if out.ok:
                                self._record_no_change(st_key, results, turn_id, 0, "fast_lane_edit_keys")
                                unchanged += 1
                                last_noop_step = st_key
                                last_error = _no_change_failure(st_key)
                            else:
                                fails += 1
                                last_error = _friendly_failure(st_key, out.detail)
                    if click_target is not None:
                        st_clk = Step("click", target=click_target)
                        _ensure_resumed()
                        self._rec("brain.decision", turn_id=turn_id, round=0, decision="fast_lane_click",
                                  target=click_target)
                        await self._hold_point(epoch)
                        try:
                            out = await self._run(st_clk, epoch, settle_mode="full", terminal=True)
                        except BudgetExceeded as e:
                            self._budget_hit(e, m)
                            return
                        except ProviderError as e:
                            self.say("Model error — try again")
                            self.bus.emit("log", msg=f"step failed: {e}")
                            self._rec("brain.error", turn_id=turn_id, where="step", round=0,
                                      step=st_clk.describe(), error=str(e), traceback=traceback.format_exc())
                            turn.did.append(f"{st_clk.describe()}: FAILED (model error)")
                            m.outcome = "error"
                            return
                        m.steps += 1
                        m.models.append("fast-click")
                        self._note_action(m, out, origin)
                        s_clk = summary(st_clk, out)
                        turn.did.append(s_clk)
                        if out.ok and not self._silent_noop(st_clk, out):
                            m.outcome = "done"
                            return
                        if out.declined:
                            m.outcome = "declined"
                            return
                        # Fast-click missed or verifiably did nothing: fall back cleanly to the planner with that
                        # recorded in context
                        results.append(s_clk)
                        fell_back = True
                        if out.ok:
                            self._record_no_change(st_clk, results, turn_id, 0, "fast_lane_click")
                            unchanged += 1
                            last_noop_step = st_clk
                            last_error = _no_change_failure(st_clk)
                        else:
                            fails += 1
                            last_error = _friendly_failure(st_clk, out.detail)
                        self.bus.emit("log", msg=f"fast-click {'did nothing' if out.ok else 'missed'} "
                                                 f"({out.detail}); falling back to planner")
            frontier_routed = route.use_frontier
            if frontier_routed:
                self._rec("brain.decision", turn_id=turn_id, round=1, decision="route_frontier",
                          reason=route.reason, model=route.model.id)
            # Pre-focus target-window routing for Round 1: only a fresh planner turn (no fast lane already acted, no
            # speculative lead clause already ran, not steered, not in walkthrough) and never while paused
            route_task: asyncio.Task[TargetDecision] | None = None
            if not fell_back and not pre_executed and not steered and not wt_active and not teaching \
                    and not pending_resume and not bool(getattr(self.desk, "paused", False)):
                route_task = self._target_route_task(text, first_ctx, origin="turn", turn_id=turn_id)
            prefocused: Step | None = None
            rnd = 0
            while rnd < turn_max_rounds:
                rnd += 1
                m.rounds = rnd
                self._set_phase("thinking")
                ctx = first_ctx if rnd == 1 and not fell_back else self.desk.context()
                use_esc = frontier_routed or escalated or escalate
                was_escalated = escalated or escalate
                model = self.escalation_model if use_esc else self.fast_model

                early_percept = None
                route_not_open = False
                if rnd == 1 and route_task is not None:
                    need_r1 = screen_need(text, rnd, results, recovery=fell_back or steered,
                                          walkthrough_active=wt_active)
                    if not route_task.done() and self._spec_task is None and self._spec_plan is None \
                            and not need_r1.image and not need_r1.text \
                            and not route.prefer_vision:
                        # overlap this window's UI-only Round-1 read (never a capture or screen-text read, which
                        # would blink the HUD over a window we may be about to leave) with the ~150 ms routing call,
                        # so the common case (the command is for the focused window) pays no added latency
                        async def _overlap_read() -> tuple[Perception | None, float]:
                            t_r = time.monotonic()
                            p_r = await self._perceive(text, 1, results, turn_id, overlap=True)
                            return p_r, round((time.monotonic() - t_r) * 1000, 1)

                        early_percept = asyncio.get_running_loop().create_task(_overlap_read(),
                                                                               name="brain-perceive-r1")
                        early_percept.add_done_callback(_retrieve)
                    dec, waited_ms = await self._await_route(route_task)
                    self.desk.epoch.check(epoch)
                    pf_rec: dict[str, Any] = {"waited_ms": waited_ms, "overlapped_perceive": early_percept is not None}
                    if dec is None:
                        pf_rec.update(outcome="timeout" if not route_task.done() else "error")
                    elif not dec.prefocus:
                        pf_rec.update(outcome="stay", reason=dec.reason, choice=dec.choice,
                                      confidence=round(dec.confidence, 3), usd=dec.usd)
                        m.usd += dec.usd
                        min_conf = self.target_router.min_conf if self.target_router is not None else 0.80
                        if dec.choice == NOT_OPEN and dec.confidence >= min_conf:
                            route_not_open = True
                    else:
                        m.usd += dec.usd
                        if early_percept is not None:  # it reads the window we are leaving: drop it, don't wait
                            early_percept.cancel()
                            early_percept = None
                        t_pf = time.monotonic()
                        st_pf, out_pf = await self._prefocus(dec, epoch)
                        self.desk.epoch.check(epoch)
                        w_pf = dec.window
                        assert w_pf is not None
                        pf_rec.update(window={"cls": w_pf.cls, "title": self._safe_title(w_pf, 60),
                                              "address": w_pf.address},
                                      confidence=round(dec.confidence, 3), usd=dec.usd,
                                      focus_ms=round((time.monotonic() - t_pf) * 1000, 1), settle=out_pf.settle or None)
                        m.steps += 1
                        if _prefocus_ok(out_pf):
                            self._note_action(m, out_pf, origin)
                            prefocused = st_pf
                            m.prefocus = w_pf.cls
                            any_succeeded = True
                            s_pf = summary(st_pf, out_pf)
                            turn.did.append(s_pf)
                            results.append(f"{s_pf} (focused before planning because the request starts in this "
                                           "window: it is the active window now, so plan the rest of the request "
                                           "here and do not focus it again)")
                            self.cancel_speculative("prefocus")  # any speculative plan was made on the old window
                            ctx = self.desk.context()
                            pf_rec.update(outcome="focused")
                        else:
                            pf_rec.update(outcome="focus_failed", detail=out_pf.detail[:120])
                        self._set_phase("thinking")
                    self._rec("brain.prefocus", turn_id=turn_id, round=rnd, **pf_rec)

                # Check speculative read-only plan before running Round 1 perception + planning!
                # Never commit a text-only speculative plan when upfront routing requires a Round-1 screenshot,
                # or during a steered turn or active walkthrough.
                spec_hit: SpeculativePlan | None = None
                if (rnd == 1 and not pre_executed and not results and not steered and not wt_active
                        and not frontier_routed and not route.prefer_vision
                        and model.id == self.fast_model.id):
                    from ..voice.turn_decider import compact_turn_text
                    key_now = compact_turn_text(text)
                    stask = self._spec_task
                    if stask is not None and not stask.done():
                        if self._spec_norm == key_now:
                            # join the in-flight speculative plan, but never past SPEC_JOIN_MAX_AGE_S of its age: a
                            # stalled speculative request must not hold the real turn hostage
                            age = time.monotonic() - self._spec_started_at
                            joined, _ = await asyncio.wait({stask}, timeout=max(0.0, SPEC_JOIN_MAX_AGE_S - age))
                            if not joined:
                                self._rec("brain.speculate_abandon", turn_id=turn_id, text=text,
                                          age_ms=round((time.monotonic() - self._spec_started_at) * 1000, 1))
                                self.bus.emit("log", msg="speculative plan stalled; planning fresh")
                                self.cancel_speculative("stalled")
                            elif not stask.cancelled():
                                stask.exception()  # retrieved (speculate() swallows its own provider errors)
                            self.desk.epoch.check(epoch)
                        else:
                            stask.cancel()
                    cur_rgen = self._current_read_gen()
                    spec_hit, spec_reason = self._take_speculative(text, ctx, cur_rgen, model.id)
                    if spec_reason and spec_reason != "hit":
                        self._rec("brain.speculate_discard", turn_id=turn_id, reason=spec_reason, text=text)
                elif rnd == 1:
                    self.cancel_speculative("non_spec_round1")

                if spec_hit is not None:
                    self._start_prime(teaching)
                    percept = spec_hit.percept
                    escalated, escalate = escalated or escalate, False
                    plan = spec_hit.plan
                    m.plan_ms.append(0.0)
                    m.usd += spec_hit.usage.usd  # already settled on self.spend during speculate()
                    m.models.append(model.id)
                    m.cache_read += spec_hit.usage.cached_tok
                    self._rec(
                        "brain.speculate_commit", turn_id=turn_id, round=rnd, model=model.id,
                        text=text, age_ms=round((time.monotonic() - spec_hit.created_at) * 1000, 1),
                        steps=len(plan.steps), ignore=plan.ignore, usd=spec_hit.usage.usd,
                    )
                    if percept is not None:
                        self._ui_ctx = (percept.ui_read_gen, percept.ui_window, dict(percept.ui_cands))
                        if hasattr(self.desk, "set_ui_context"):
                            self.desk.set_ui_context(percept.ui_read_gen, percept.ui_window, percept.ui_cands)
                        self._dialog_hint = _extract_dialog_hint(percept)
                        if not turn.screen:
                            is_sens = bool(ctx.active and _SENSITIVE_WINDOW_RE.search(
                                f"{ctx.active.cls} {ctx.active.title}"
                            ))
                            if not is_sens:
                                scr = (percept.text[:120].replace("\n", " ") if percept.text
                                       else ("; ".join(percept.ui[:5]) if percept.ui else ""))
                                turn.screen = _scrub_memory(scr)[:140]
                    else:
                        self._ui_ctx = (-1, "", {})
                        self._dialog_hint = ""
                else:
                    percept = None
                    if early_percept is not None:  # Round 1's UI read, already started alongside target routing
                        ep, early_percept = early_percept, None
                        percept, ep_ms = await ep
                        if percept is not None and (percept.ui_count != 0 or route_not_open):
                            self._rec("brain.perceive", turn_id=turn_id, round=rnd, reasons=need_r1.reasons,
                                      scope=need_r1.scope,
                                      ms=ep_ms, overlapped=True, **percept.to_record())
                        else:
                            percept = None  # no UI (needs pixels) or it failed: the normal read below decides
                    if percept is None:
                        percept = await self._perceive(
                            text, rnd, results, turn_id,
                            force_visual=(rnd == 1 and (route.prefer_vision or steered)),
                            recovery=(fell_back or steered),
                            skip_no_atspi_visual=(rnd == 1 and route_not_open),
                            ui_count=(prev_ui_count if rnd > 1 else None),
                            walkthrough_active=wt_active,
                        )
                    self.desk.epoch.check(epoch)
                    if percept is not None and percept.ui_count is not None:
                        prev_ui_count = percept.ui_count
                    # Re-check upfront frontier routing if Round 1 discovered zero AT-SPI controls on a complex request
                    if rnd == 1 and not frontier_routed and percept is not None and percept.ui_count == 0:
                        route2 = route_initial_model(text, ctx, fast=self.fast_model, frontier=self.escalation_model,
                                                     ui_count=0)
                        if route2.use_frontier:
                            frontier_routed = True
                            route = route2
                            turn_max_rounds = max(turn_max_rounds, self.complex_max_rounds)
                            self._rec("brain.decision", turn_id=turn_id, round=1, decision="route_frontier",
                                      reason=route.reason, model=route.model.id)
                        elif route2.complex_workflow:
                            route = route2
                            turn_max_rounds = max(turn_max_rounds, self.complex_max_rounds)
                    use_esc = frontier_routed or escalated or escalate
                    was_escalated = escalated or escalate
                    model = self.escalation_model if use_esc else self.fast_model
                    escalated, escalate = escalated or escalate, False
                    # Capture ONLY genuine modal/dialog/alert evidence for P6.2 Enter guard (H2) and P5.3 memory
                    if percept is not None:
                        self._ui_ctx = (percept.ui_read_gen, percept.ui_window, dict(percept.ui_cands))
                        if hasattr(self.desk, "set_ui_context"):
                            self.desk.set_ui_context(percept.ui_read_gen, percept.ui_window, percept.ui_cands)
                        self._dialog_hint = _extract_dialog_hint(percept)
                        if not turn.screen:
                            is_sens = bool(ctx.active and (
                                _SENSITIVE_WINDOW_RE.search(f"{ctx.active.cls} {ctx.active.title}")
                                or is_private_window(ctx.active, self._privacy_policy())
                            ))
                            if not is_sens:
                                scr = (percept.text[:120].replace("\n", " ") if percept.text
                                       else ("; ".join(percept.ui[:5]) if percept.ui else ""))
                                turn.screen = _scrub_memory(scr)[:140]
                    else:
                        self._ui_ctx = (-1, "", {})
                        self._dialog_hint = ""
                    plan_images = [f for _c, f in percept.images] if percept else None
                    prompt_text = self.prompt(ctx, text, rnd, results, percept)
                    need_now = screen_need(
                        text, rnd, results,
                        ui_count=(prev_ui_count if rnd > 1 else None),
                        recovery=(fell_back or steered),
                        walkthrough_active=wt_active,
                    )
                    self._start_prime(teaching or wt_active)  # after perception's own capture, while the planner thinks
                    plan = await self._plan(
                        model, prompt_text, m,
                        rnd=rnd, escalated=was_escalated, turn_id=turn_id,
                        images=plan_images,
                        epoch=epoch, is_question=("question" in need_now.reasons),
                        can_pre_resolve=not (teaching or wt_active),
                        percept=percept,
                    )
                    self.desk.epoch.check(epoch)
                    if plan is None:
                        return
                if plan.ignore and rnd == 1 and DIRECT_COMMAND.match(text):
                    # an explicit "click the purple Launch button" is never silently dropped as chatter
                    self.bus.emit("log", msg="ignore overridden: the utterance is a direct command")
                    self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="ignore_overridden")
                    results.append("(you returned ignore, but this is a direct command to the computer: plan it, or "
                                   "no steps and a short say if it can't be done / isn't on screen; ignore again only "
                                   "if it really isn't for you)")
                    continue
                if plan.ignore:  # chatter not meant for PopOff: no action, no card, no history entry, NEVER unpause!
                    self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="ignore")
                    m.outcome = "ignored"
                    with contextlib.suppress(ValueError):
                        self.history.remove(turn)
                    return
                # Confirmed real command/answer (not side-chatter): safe to resume human takeover if paused (P5.4)
                if plan.steps or plan.say:
                    _ensure_resumed()
                # Blueprint #3: Persistent multi-step walkthrough routing (plan.walk: "teach" | "exit" | "other")
                round_teaching = teaching
                wt_mode = ""
                if self._walkthrough is not None:
                    if plan.walk == "exit":
                        self.clear_walkthrough("walk_exit", clear_overlays=True)
                        wt_active = False
                        round_teaching = False
                        wt_mode = "exit"
                    elif plan.walk == "other":
                        round_teaching = False
                        wt_mode = "other"
                    elif plan.walk == "teach" or (
                        not plan.walk and (
                            not plan.steps
                            or all(s.op in OVERLAY_OPS or s.op in ("look", "wait", "ask") for s in plan.steps)
                            or wt_active
                        )
                    ):
                        round_teaching = True
                        wt_mode = "teach"
                        self._walkthrough = touch(self._walkthrough)
                        self._arm_walkthrough_timer()
                elif plan.walk == "teach":
                    round_teaching = True
                    wt_mode = "teach"
                if any(s.op in ("checklist", "wait_for") for s in plan.steps):
                    turn_max_rounds = max(turn_max_rounds, self.complex_max_rounds)
                if plan.say:
                    turn.note = plan.say
                    self.say(plan.say)
                if not plan.steps:
                    if wt_mode == "exit":
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="walkthrough_exit",
                                  say=plan.say)
                        m.outcome = "done"
                        return
                    if rnd == 1 and plan.done and fails == 0 and last_noop_step is not None:
                        # a fast lane verifiably changed nothing and the planner, from a fresh look at the screen,
                        # confirms the request is already satisfied (or explains in ``say``): that is done, not failed
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="done", say=plan.say,
                                  after="fast_lane_no_change")
                        m.outcome = m.outcome or "done"
                        return
                    if rnd == 1:
                        # Non-ignored no-op: distinguish already-focused targets from real inability to act.
                        if prefocused is not None and plan.done and not plan.say:
                            # bringing that window to the front was the whole request: done, not "couldn't"
                            self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="done",
                                      after="prefocus")
                            m.outcome = m.outcome or "done"
                            return
                        if not plan.say:
                            already = _already_satisfied_note(text, ctx) if plan.done else None
                            if already is not None:
                                turn.note = already
                                self.say(turn.note)
                                self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="already_done",
                                          say=turn.note)
                                m.outcome = m.outcome or "done"
                                return
                            if pre_executed and plan.done:
                                m.outcome = "done"
                                return
                            turn.note = last_error or "Couldn't do that"
                            self.say(turn.note)
                        answered = bool(plan.say) and not last_error
                        self._rec("brain.decision", turn_id=turn_id, round=rnd,
                                  decision="failed" if last_error else ("answered" if answered else "noop"),
                                  say=turn.note)
                        m.outcome = "failed" if last_error else (m.outcome or ("answered" if answered else "no-op"))
                        return
                    if any_succeeded or (plan.done and fails == 0 and last_noop_step is not None):
                        # (after a verified no-op, empty steps + done=true is the planner confirming, from a fresh
                        # look at the screen, that the request is already satisfied / explaining in ``say``)
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="done", say=plan.say)
                        m.outcome = m.outcome or "done"
                        return
                    # Earlier round(s) failed and planner gave up with no steps: surface the real failure reason!
                    if not plan.say:
                        turn.note = last_error or "Couldn't finish that"
                        self.say(turn.note)
                    self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="failed", say=turn.note)
                    m.outcome = "failed"
                    return
                def _already_speculative(st: Step) -> bool:
                    if f"{st.describe()}: ok" in pre_done_ok:
                        return True
                    if _step_sig(st) in pre_done_sigs:
                        return True
                    fk = _fast_dedup_key(st)
                    return fk is not None and fk in pre_done_fast_keys

                # M1: Code-level dedup of speculatively executed steps on Round 1 (never rely solely on the prompt).
                steps_to_run = list(plan.steps)
                if rnd == 1 and prefocused is not None:
                    steps_to_run = self._drop_prefocus_repeat(steps_to_run, prefocused, turn_id, rnd)
                    if not steps_to_run:
                        if plan.done:
                            self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="done")
                            m.outcome = "done"
                            return
                        continue
                if rnd == 1 and (pre_done_sigs or pre_done_fast_keys or pre_executed):
                    skipped = [st for st in steps_to_run if _already_speculative(st)]
                    steps_to_run = [st for st in steps_to_run if not _already_speculative(st)]
                    if skipped:
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="dedup_pre_executed",
                                  skipped=[st.describe() for st in skipped])
                    if not steps_to_run:
                        if plan.done:
                            self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="done")
                            m.outcome = "done"
                            return
                        continue
                self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="plan",
                          steps_count=len(steps_to_run), done=plan.done, say=plan.say,
                          walk=plan.walk or None)
                all_ok = True
                looked = False  # a "look" step ran: the rest of this plan was made without the screenshot
                after_confirm = 0  # > 0: steps dropped after an approved destructive step
                round_no_change = ""
                round_trace: list[tuple[tuple[Any, ...], str]] = []
                is_wait_for_round = bool(steps_to_run) and any(s.op == "wait_for" for s in steps_to_run) and all(
                    s.op in ("wait_for", "wait", "look") for s in steps_to_run
                )
                # teaching / walkthrough per-round tracking
                teach_shown = 0
                teach_items: list[str] = []
                teach_deferred: list[str] = []
                wt_prev_cursor = self._walkthrough.cursor if self._walkthrough is not None else -1
                wt_had_checks = False
                wt_cleared_prev_hl = False
                wt_drew_hl_id = ""
                wt_drew_hl_rect: GRect | None = None
                wt_round_hl_ids: list[str] = []
                created_checklist_this_round = False
                guidance_only_round = round_teaching or all(
                    s.op in OVERLAY_OPS or s.op in ("look", "wait", "ask")
                    or (s.op == "fast" and s.fast in _TEACH_ALLOWED_FAST)
                    for s in steps_to_run
                )
                wt_single_highlight = (
                    wt_mode == "teach"
                    or (guidance_only_round and any(s.op == "checklist" and len(s.items) >= 2 for s in steps_to_run))
                )
                prev_wt_guard = self._wt_other_guard
                self._wt_other_guard = (wt_mode == "other" and self._walkthrough is not None)
                try:
                    for i, st in enumerate(steps_to_run):
                        if i == 0 and self._pre_resolve_task is not None:
                            await self._settle_pre_resolve(st)
                        if st.op == "ask":
                            turn.note = st.text.strip() or plan.say.strip() or ASK_FALLBACK  # never an empty ask
                            self.say(turn.note)
                            self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="ask", say=turn.note)
                            m.outcome = "asked"
                            return
                        if round_teaching:
                            guarded = self._teach_step(st)
                            if guarded is None:
                                note = f"{st.describe()}: skipped (teaching mode: point and explain, never act)"
                                turn.did.append(note)
                                results.append(note)
                                self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="teaching_skip",
                                          step=st.describe())
                                continue
                            if guarded is not st:
                                self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="teaching_annotate",
                                          step=st.describe())
                                st = guarded
                        if wt_single_highlight and st.op in ("annotate", "point") and st.target:
                            if wt_drew_hl_id:
                                # Blueprint #3: draw at most ONE active-step highlight per walkthrough teach round
                                # so Step 1 stays highlighted and no stray/orphan badges remain on advance or exit.
                                note = (f"{st.describe()}: deferred (walkthrough draws one active-step highlight "
                                        "at a time)")
                                turn.did.append(note)
                                results.append(note)
                                self._rec("brain.decision", turn_id=turn_id, round=rnd,
                                          decision="walkthrough_extra_highlight_skipped", step=st.describe())
                                continue
                            if self._walkthrough is not None and not wt_cleared_prev_hl:
                                self._clear_walkthrough_highlight()
                                wt_cleared_prev_hl = True
                        approved_before = self._confirmations
                        await self._hold_point(epoch)
                        sm = fast_settle_mode(steps_to_run, i, plan.done)
                        is_terminal = (i == len(steps_to_run) - 1) and plan.done
                        active_rec.current_action = phrase(st)
                        try:
                            if st.op == "checklist":
                                out = self._checklist(st, active_first=(guidance_only_round and len(st.items) >= 2))
                                if out.ok:
                                    created_checklist_this_round = True
                            else:
                                out = await self._run(st, epoch, settle_mode=sm, terminal=is_terminal)
                        except BudgetExceeded as e:  # an engine step could not be reserved: stop spending now
                            self._budget_hit(e, m)
                            return
                        except ProviderError as e:  # the decider / grounder failed mid-step: say so, end the turn
                            self.say("Model error — try again")
                            self.bus.emit("log", msg=f"step failed: {e}")
                            self._rec("brain.error", turn_id=turn_id, where="step", round=rnd,
                                      step=st.describe(), error=str(e), traceback=traceback.format_exc())
                            turn.did.append(f"{st.describe()}: FAILED (model error)")
                            m.outcome = "error"
                            return
                        finally:
                            active_rec.current_action = ""
                        if st.op == "check" and out.ok:
                            wt_had_checks = True
                        if (round_teaching or wt_single_highlight) and st.op in ("annotate", "point") and st.target:
                            t_label = (st.text or element_name(st.target) or st.label).strip()[:ANNOTATION_LABEL_MAX]
                            if out.ok:
                                teach_shown += 1
                                teach_items.append(t_label)
                                wt_round_hl_ids.append(self._last_ann_id)
                                if not wt_drew_hl_id:
                                    wt_drew_hl_id = self._last_ann_id
                                    wt_drew_hl_rect = out.rect
                                if self._walkthrough is not None and wt_mode == "teach":
                                    self._walkthrough = with_highlight(self._walkthrough, wt_drew_hl_id)
                                    self._walkthrough_highlight_rect = wt_drew_hl_rect
                                    self._arm_walkthrough_timer()
                            elif teach_shown or self._walkthrough is not None or wt_mode == "teach" \
                                    or any(s.op == "checklist" for s in steps_to_run):
                                # A target not yet visible on screen during teaching/walkthrough (e.g. inside an
                                # unopened submenu) is valid guidance rather than a failure/replan loop.
                                teach_items.append(t_label)
                                if teach_shown:
                                    teach_deferred.append(t_label)
                                note = (f"{st.describe()}: not on screen yet (appears after an earlier step) — "
                                        "guidance shown, not annotated")
                                turn.did.append(note)
                                results.append(note)
                                self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="teaching_deferred",
                                          step=st.describe())
                                continue
                        m.steps += 1
                        self._note_action(m, out, origin)
                        s = summary(st, out)
                        turn.did.append(_scrub_memory(s) if st.op == "type" else s)
                        results.append(s)
                        noop = self._silent_noop(st, out)
                        tag = "fail" if not out.ok else ("no_change" if out.settle == "no_change" else "ok")
                        round_trace.append((_step_sig(st), tag))
                        if out.ok and not noop:  # a verified no-op is not a success (it may be re-planned)
                            any_succeeded = True
                        if out.declined:
                            m.outcome = "declined"
                            return
                        if not out.ok:
                            if st.op != "wait_for":
                                fails += 1
                                if escalated:
                                    escalated_fails += 1
                            all_ok = False
                            last_error = _friendly_failure(st, out.detail)
                            break
                        if st.op == "look":
                            looked = True
                            if i < len(steps_to_run) - 1:
                                results.append("(you asked to look first: the screenshot is attached now; plan the rest "
                                               "from it)")
                            break
                        if noop:
                            unchanged += 1
                            round_no_change = st.describe()
                            last_noop_step = st
                            self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="silent_noop",
                                      step=st.describe(), effect=step_effect(st))
                            if step_effect(st) == EFFECT_DESKTOP and i < len(steps_to_run) - 1:
                                # later steps were planned on top of a window / page that never appeared: re-plan
                                dropped = len(steps_to_run) - i - 1
                                results.append(f"(stopped there: {dropped} later step(s) depended on it and were not run)")
                                self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="dropped_after_noop",
                                          dropped=dropped)
                                break
                        else:
                            unchanged = 0
                            round_no_change = ""
                        if self._confirmations > approved_before and i < len(steps_to_run) - 1:
                            # anything planned after an approved destructive step was planned before its effect
                            # (a dialog, a changed list) existed: drop it and re-plan from what actually happened
                            dropped = len(steps_to_run) - i - 1
                            self.bus.emit("log", msg=f"dropped {dropped} step(s) planned past a confirmed destructive step")
                            self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="dropped_after_confirm",
                                      dropped=dropped)
                            results.append(f"(stopped after that confirmed step; {dropped} later step(s) not run: plan "
                                           "only what is still needed, or no steps if done)")
                            after_confirm = dropped
                            break
                finally:
                    self._wt_other_guard = prev_wt_guard
                if teach_deferred and not any(s.op == "checklist" for s in steps_to_run):
                    # the unshown later steps still reach the user: every step of the how-to in order, as a checklist
                    self._checklist(Step("checklist", text="Steps", items=teach_items),
                                    active_first=(len(teach_items) >= 2))
                    created_checklist_this_round = True
                # Blueprint #3: Enter or advance persistent walkthrough state cleanly
                if guidance_only_round and created_checklist_this_round and self.checklist is not None \
                        and len(self.checklist[1]) >= 2:
                    cid, c_items = self.checklist
                    wt_new = start_walkthrough(
                        goal=text,
                        items=[it[1] for it in c_items],
                        anchor_window=(ctx.active.address if ctx.active is not None else ""),
                        checklist_id=cid,
                        highlight_id=wt_drew_hl_id,
                    )
                    self._walkthrough = wt_new
                    self._walkthrough_highlight_rect = wt_drew_hl_rect
                    self._walkthrough_extra_overlays = {
                        oid for oid in wt_round_hl_ids if oid and oid != wt_drew_hl_id
                    }
                    self.checklist = (cid, [[it.id, it.text, it.status] for it in wt_new.items])
                    self._arm_walkthrough_timer()
                    wt_active = True
                    self._rec("brain.walkthrough_start", id=wt_new.id, items=len(wt_new.items),
                              anchor=wt_new.anchor_window or None)
                elif self._walkthrough is not None and wt_mode == "teach":
                    self._walkthrough = normalize(self._walkthrough)
                    wt_cur = self._walkthrough
                    self.checklist = (wt_cur.checklist_id, [[it.id, it.text, it.status] for it in wt_cur.items])
                    if wt_cur.completed:
                        self._clear_walkthrough_highlight()
                        # Give the completed walkthrough checklist a finite expiry so it fades cleanly
                        self.bus.emit(
                            "checklist",
                            id=wt_cur.checklist_id,
                            title=self._checklist_title or "Steps",
                            items=checklist_items_payload(wt_cur),
                            duration_ms=8000,
                        )
                        self.clear_walkthrough("completed", clear_overlays=False)
                        wt_active = False
                    elif (wt_cur.cursor != wt_prev_cursor or wt_had_checks) and not wt_drew_hl_id \
                            and wt_cur.current_item is not None:
                        self._clear_walkthrough_highlight()
                        cur_it = wt_cur.current_item
                        synth = Step(
                            "annotate",
                            target=cur_it.text,
                            text=cur_it.text[:ANNOTATION_LABEL_MAX],
                            kind="step",
                            number=wt_cur.cursor + 1,
                        )
                        try:
                            out_hl = await self._annotate(synth, epoch)
                            if out_hl.ok:
                                self._walkthrough = with_highlight(self._walkthrough, self._last_ann_id)
                                self._walkthrough_highlight_rect = out_hl.rect
                        except (BudgetExceeded, ProviderError, Exception):  # noqa: BLE001
                            pass  # target not yet visible -> valid guidance, never fail the turn
                        self._arm_walkthrough_timer()
                    else:
                        self._arm_walkthrough_timer()
                if after_confirm:
                    if rnd == turn_max_rounds:
                        # the planned follow-up steps never ran and there is no round left to re-plan them: never
                        # report that as done
                        left = after_confirm
                        msg = clip_words(f"Stopped after that step — {left} more step{'s' if left != 1 else ''} "
                                         "not run", 60)
                        turn.note = msg
                        self.say(msg)
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="incomplete_after_confirm",
                                  dropped=left, say=msg)
                        m.outcome = "incomplete"
                        return
                    continue
                if looked:
                    if rnd < turn_max_rounds:
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="look",
                                  scope=self._look[1] if self._look else "")
                        continue
                    # the look was the last round: nothing was seen or done for it, so this is not "done"
                    self._take_look()
                    msg = last_error or "Ran out of rounds before I could look"
                    turn.note = msg
                    self.say(msg)
                    self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="incomplete_look", say=msg)
                    m.outcome = "incomplete"
                    return
                # P5.3: repeated-plan stuck-loop detection across failing or no_change rounds
                # (exempt legitimate wait_for polling rounds so >30 s waits across multiple 15 s polls never abort!)
                if round_trace and (not all_ok or round_no_change) and not is_wait_for_round:
                    sig_key = tuple(round_trace)
                    seen_stuck[sig_key] = seen_stuck.get(sig_key, 0) + 1
                    if seen_stuck[sig_key] >= 2:
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="stuck_loop",
                                  escalated=escalated, frontier=frontier_routed)
                        if not escalated and not frontier_routed and rnd < turn_max_rounds:
                            escalate = True
                            results.append(
                                "(STUCK LOOP DETECTED: you repeated the exact same failing/no-change step sequence; "
                                "try a fundamentally different approach or stop and explain why)"
                            )
                            self._rec("brain.escalate", turn_id=turn_id, round=rnd, fails=fails,
                                      unchanged=unchanged, stuck=True, model=self.escalation_model.id)
                            continue
                        msg = last_error or (_no_change_failure(last_noop_step) if last_noop_step is not None
                                             else "Got stuck repeating the same step — stopped")
                        turn.note = msg
                        self.say(msg)
                        m.outcome = "stuck"
                        return
                if all_ok and plan.done:
                    if round_no_change and no_change_replans < MAX_NO_CHANGE_REPLANS and rnd < turn_max_rounds:
                        no_change_replans += 1
                        results.append(_NO_CHANGE_HINT)
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="replan_no_change",
                                  step=round_no_change, attempt=no_change_replans)
                        self.bus.emit("log", msg=f"verify: {round_no_change} changed nothing; trying another way")
                        if not escalated and not frontier_routed and (unchanged >= 2 or no_change_replans >= 2):
                            escalate = True
                            self._rec("brain.escalate", turn_id=turn_id, round=rnd, fails=fails,
                                      unchanged=unchanged, model=self.escalation_model.id)
                        continue
                    if round_no_change:
                        # tried alternatives and the screen still never changed: say so, never a silent "done"
                        msg = _no_change_failure(last_noop_step)
                        turn.note = msg
                        self.say(msg)
                        self._rec("brain.decision", turn_id=turn_id, round=rnd, decision="no_change_gave_up",
                                  step=round_no_change, say=msg)
                        m.outcome = "failed"
                        return
                    m.outcome = "done"
                    return
                if all_ok and round_no_change:
                    results.append(_NO_CHANGE_HINT)
                if not is_wait_for_round:
                    if not escalated and not frontier_routed and (fails >= 2 or unchanged >= 2):
                        escalate = True
                        self._rec("brain.escalate", turn_id=turn_id, round=rnd, fails=fails,
                                  unchanged=unchanged, model=self.escalation_model.id)
                    elif escalated and not all_ok and escalated_fails >= 2:
                        break
            m.outcome = m.outcome or "gave-up"
            msg = last_error or (_no_change_failure(last_noop_step) if last_noop_step is not None
                                 else "Couldn't finish that")
            turn.note = msg
            self.say(msg)
        except (StaleEpoch, Paused):
            turn.did.append("(cancelled)")
            m.outcome = "cancelled"
        except asyncio.CancelledError:
            if asyncio.current_task() in self._revised_turns:
                self._forget_turn(turn)  # superseded by the corrected transcript before it did anything
                m.outcome = "revised"
            else:
                turn.did.append("(interrupted)")
                m.outcome = "interrupted"
            raise
        except Exception as e:  # noqa: BLE001 - never let a turn task die silently with no card
            self.say("Error — try again")
            self.bus.emit("log", msg=f"turn failed: {type(e).__name__}: {e}")
            if self.recorder is not None:
                self.recorder.record_exception("brain.turn", e, turn_id=turn_id, text=text)
            m.outcome = "error"
        finally:
            if callable(clr := getattr(self.desk, "clear_region_cache", None)):
                clr()
            pt, self._pre_resolve_task = self._pre_resolve_task, None
            if pt is not None and not pt.done():
                pt.cancel()
            if early_percept is not None and not early_percept.done():
                early_percept.cancel()  # cancelled / stale turn: its Round-1 read never outlives it
            self._take_look()  # an unconsumed look of this turn never reaches the next one
            m.total_ms = (time.monotonic() - origin) * 1000
            if self._active is active_rec:
                self._active = None
            if cur_task is not None and cur_task is self._task:
                self._task = None
            if not self._queue and (self._task is None or self._task.done()):
                self._set_phase("idle")
            self.bus.emit("metrics", text=text, ms=round(m.first_action_ms if m.first_action_ms is not None
                                                          else m.total_ms), first_action_ms=m.first_action_ms,
                          plan_ms=[round(x) for x in m.plan_ms], total_ms=round(m.total_ms), usd=m.usd,
                          session_usd=self.spend.spent, models=m.models, cache_read=m.cache_read,
                          rounds=m.rounds, steps=m.steps, outcome=m.outcome)
            self._rec(
                "turn.end", turn_id=turn_id, text=text, outcome=m.outcome, rounds=m.rounds, steps=m.steps,
                first_action_ms=round(m.first_action_ms, 1) if m.first_action_ms is not None else None,
                plan_ms=[round(x, 1) for x in m.plan_ms], total_ms=round(m.total_ms, 1),
                usd=m.usd, session_usd=self.spend.spent,
                by_source={k: round(v, 5) for k, v in self.spend.by_source.items()},
                models=m.models, cache_read=m.cache_read,
                did=list(turn.did), prefocus=m.prefocus or None,
            )
            if self.recorder is not None:
                self.recorder.clear_turn(turn_id)

    async def _confirm(self, action: str, rect: GRect | None) -> bool:
        prev = self.phase
        self._set_phase("confirm")
        fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._pending = fut
        self._confirm_action = action
        self._confirm_opened_at = time.monotonic()
        rlist = rect.as_list() if rect else None
        self.bus.emit("confirm", action=action, rect=rlist)
        self._rec("brain.confirm", action=action, rect=rlist)
        ok = False
        timed_out = False
        try:
            ok = await asyncio.wait_for(fut, self.confirm_timeout_s)
        except TimeoutError:
            ok = False
            timed_out = True
        finally:
            if ok:
                self._confirmations += 1
            self._pending = None
            self._confirm_opened_at = None
            self.bus.emit("confirm_done", action=action, ok=ok)
            self._rec("brain.confirm_done", action=action, ok=ok, timed_out=timed_out)
            if self.phase == "confirm":
                self._set_phase(prev if prev != "confirm" else "acting")
        return ok

    def _where(self) -> list[tuple[str, str]]:
        """Where the next step lands, read fresh for every step (a plan's own focus_window / workspace steps move
        it), preferring the app a focus step just switched to in case the compositor's view still lags."""
        ctx = self.desk.context()
        cur = (ctx.active.cls, ctx.active.title) if ctx.active else ("", "")
        out: list[tuple[str, str]] = []
        if self._focus_hint and self._focus_hint.lower() != cur[0].lower():
            out.append((self._focus_hint, ""))
        out.append(cur)
        return out

    def _why(self, st: Step, where: list[tuple[str, str]]) -> str | None:
        # A bare #cid ("#12") is judged by the candidate's known name from perception ("push button 'Close'"), so a
        # click on a close button is a plain close and a click on "Delete" is caught; the label / flag carry over
        if st.target and st.op in _CLICK_STEP_OPS:
            cid, rest = parse_cid_target(st.target)
            if cid is not None and not rest and cid in self._ui_ctx[2]:
                st = dataclasses.replace(st, target=self._ui_ctx[2][cid])
        for app, title in where:
            why = needs_confirm(st, app, title, self.typed_before, dialog_text=self._dialog_hint)
            if why is not None:
                return why
        return None

    def _phantom(self, st: Step, res: StepResult) -> bool:
        """A step aimed at something *else* ("the confirmation button to permanently delete") that resolved to the
        very element the user just approved in this turn: what it meant isn't on screen (a dialog that never opened), so
        asking again would be a phantom duplicate. The same target asked for again is a real repeat and is asked."""
        for target, label, rect in self._approved:
            if target == (st.target or st.label) or label != res.target_label:
                continue
            if rect is None or res.target is None or _same_rect(rect, res.target):
                return True
        return False

    def _gate(self, st: Step, where: list[tuple[str, str]], epoch: int) -> Gate:
        async def gate(res: StepResult) -> bool:
            await self._hold_point(epoch)  # target found, nothing emitted yet: user speaking up stops it here
            # Blueprint #3 backstop: in walk="other" mode, refuse any click landing on the active walkthrough
            # highlight without an explicit walk="exit" (keeps PopOff hands-off the guided control).
            if (
                self._wt_other_guard
                and self._walkthrough is not None
                and self._walkthrough_highlight_rect is not None
                and st.op in _CLICK_STEP_OPS
                and res.target is not None
            ):
                hl_r = self._walkthrough_highlight_rect
                if hl_r.contains(res.target.center) or _same_rect(hl_r, res.target):
                    self._wt_click_refused = True
                    self.bus.emit("log", msg=f"walkthrough: refused click on highlighted target {st.target!r} without walk='exit'")
                    self._rec("brain.walkthrough_refuse_click", target=st.target, rect=res.target.as_list())
                    return False
            why = self._why(st, where)
            if why is None and res.target_label and st.op in ("click", "double_click", "triple_click", "middle_click",
                                                              "drag"):
                # the *resolved* element is destructive ("push button 'Send'" / drag into Trash)
                probe = (Step("drag", target=st.target, to=res.target_label, label=st.label)
                         if st.op == "drag" else Step(st.op, target=res.target_label, label=st.label))
                why = self._why(probe, where)
            if why is None:
                return True
            why = _resolved_phrase(st, res, why)
            if self._phantom(st, res):
                self._dup = True
                self.bus.emit("log", msg=f"confirm: {st.target!r} resolved to the element already approved; skipped")
                self._rec("brain.confirm_skipped", target=st.target, resolved_label=res.target_label)
                return False
            ok = await self._confirm(why, res.target)
            if ok:
                self._approved.append((st.target or st.label, res.target_label, res.target))
            return ok
        return gate

    async def _run(self, st: Step, epoch: int, settle_mode: str = "full", *, terminal: bool = False) -> Outcome:
        """One step. Raises ``BudgetExceeded`` if an engine step cannot be reserved (the turn then stops)."""
        self.desk.epoch.check(epoch)
        cur = asyncio.current_task()
        if cur is not None:
            self._acted_turns.add(cur)  # from here on this turn may emit input: a revised final never replaces it
        if hasattr(self.desk, "set_settle_mode"):
            try:
                self.desk.set_settle_mode(settle_mode, terminal=terminal)
            except TypeError:
                self.desk.set_settle_mode(settle_mode)
        try:
            return await self._run_inner(st, epoch)
        finally:
            if hasattr(self.desk, "set_settle_mode"):
                self.desk.set_settle_mode(None)

    async def _wait_for(self, st: Step, epoch: int) -> Outcome:
        """P5.3: Poll AT-SPI / windows / screen hash cleanly every ~250 ms until the requested element/text/window
        appears (respecting epoch, pause, and barge-in hold on every poll tick)."""
        timeout_ms = max(250, min(WAIT_FOR_MAX_MS, int(st.amount or WAIT_FOR_DEFAULT_MS)))
        kind = str(st.args.get("kind") or "").strip().lower()
        self._set_phase("acting")
        self.bus.emit("action", phrase=phrase(st))
        fn = getattr(self.desk, "wait_for", None)
        if callable(fn):
            return await fn(st.target, timeout_ms, epoch, kind=kind,
                            hold_fn=lambda: self._hold_point(epoch), poll_s=self.wait_for_poll_s)
        # Fallback for minimal FakeDesk in unit tests: poll desk.context() for window title/class match
        deadline = time.monotonic() + timeout_ms / 1000.0
        t0 = time.monotonic()
        needle = st.target.strip().lower()
        while True:
            self.desk.epoch.check(epoch)
            if bool(getattr(self.desk, "paused", False)):
                raise Paused("paused: resume required")
            await self._hold_point(epoch)
            ctx = self.desk.context()
            wins = ([ctx.active] if ctx.active else []) + list(ctx.windows)
            for w in wins:
                if needle and (needle in w.title.lower() or needle in w.cls.lower()):
                    elapsed = round((time.monotonic() - t0) * 1000)
                    return Outcome(True, f"appeared after {elapsed}ms: {w.cls} {w.title[:40]!r}")
            rem = deadline - time.monotonic()
            if rem <= 0:
                return Outcome(False, f"Timed out waiting for {st.target!r}")
            await asyncio.sleep(min(self.wait_for_poll_s, rem))

    def _teach_step(self, st: Step) -> Step | None:
        """Teaching turns never emit input: pointer ops become a labeled ring on their target, read-only / navigation
        fast paths run, everything else (typing, keys, scrolling, state-changing fast paths) is skipped."""
        if st.op in OVERLAY_OPS or st.op in ("look", "ask", "wait"):
            return st
        if st.op == "fast" and st.fast in _TEACH_ALLOWED_FAST:
            return st
        if st.op in _TEACH_TO_RING and st.target:
            return Step("annotate", target=st.target, at=st.at, kind="ring",
                        text=element_name(st.target)[:ANNOTATION_LABEL_MAX] or st.label,
                        quote=st.quote, nth=st.nth)
        return None

    def _monitor_rect(self, rect: GRect) -> GRect | None:
        """The monitor holding ``rect``'s center (global layout coords), if the desk knows the layout."""
        fn = getattr(self.desk, "monitor_rect", None)
        if fn is None:
            return None
        try:
            return fn(rect.center)
        except Exception:  # noqa: BLE001 - Hyprland restarting: fall back to the target-relative tail
            return None

    def _monitor_name(self, rect: GRect) -> str:
        """The monitor name holding ``rect``'s center, if the desk knows the layout."""
        fn = getattr(self.desk, "monitor_name", None)
        if fn is None:
            return ""
        try:
            return str(fn(rect.center) or "")
        except Exception:  # noqa: BLE001
            return ""

    def _new_ann_id(self, kind: str) -> str:
        self._ann_seq += 1
        return f"popoff-{kind}-{self._ann_seq}"

    async def _annotate(self, st: Step, epoch: int) -> Outcome:
        """``point`` / ``annotate``: resolve the target like a click in highlight mode (perception only: no pointer
        move, no press, ``announce=False`` so no duplicate fading target ring is drawn), then draw a persistent
        labeled annotation there on the overlay canvas with its monitor stamped."""
        kind = st.kind or ("ring" if st.target else "card")
        label = (st.text or element_name(st.target) or st.label).strip()[:ANNOTATION_LABEL_MAX]
        ann_id = st.ann_id or self._new_ann_id(kind)
        payload: dict[str, Any] = {"id": ann_id, "kind": kind, "duration_ms": 0}
        for k, v in (("color", st.color), ("bg", st.bg), ("size", st.size), ("anchor", st.anchor)):
            if v:
                payload[k] = v
        rect: GRect | None = None
        rlabel = ""
        if st.target:
            tab = open_tab(self.spend, STEP_RESERVE_USD, "engine step")
            self._set_phase("acting")
            self.bus.emit("action", phrase=phrase(st))
            click_extra: dict[str, Any] = {"announce": False}
            if st.at is not None:
                click_extra["at"] = st.at
            if st.quote:
                click_extra["quote"] = st.quote
            if st.nth != 1:
                click_extra["nth"] = st.nth
            click_kw = _kw_supported(self.desk.click, **click_extra)
            try:
                out = await self.desk.click(st.target, epoch, True, None, tab, **click_kw)  # highlight only: never input
            finally:
                tab.close()
            if not out.ok or out.rect is None:
                return Outcome(False, out.detail or "target not found", usd=out.usd)
            rect, rlabel = out.rect, out.label
            _, rel_at = parse_region_target(st.target, st.at)
            if rel_at is not None:
                pt = project_region_point(rect, rel_at)
                cx, cy = pt.x, pt.y
                # Tighten highlight/ring/card anchor rect around the relative point inside the region
                half = 18
                x0 = max(rect.x, cx - half)
                y0 = max(rect.y, cy - half)
                x1 = min(rect.x2, cx + half)
                y1 = min(rect.y2, cy + half)
                rect = GRect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))
            else:
                cx, cy = rect.center.x, rect.center.y
            if mon := self._monitor_name(rect):
                payload["monitor"] = mon
            if kind == "circle":
                payload.update(point=[cx, cy], radius=max(rect.w, rect.h) // 2 + 12)
            elif kind == "arrow":
                fx, fy = arrow_tail(cx, cy, self._monitor_rect(rect))
                payload.update(from_pt=[fx, fy], to_pt=[cx, cy], rect=rect.as_list())
            elif kind == "step":
                payload.update(rect=rect.as_list(), point=[cx, cy], step=st.number or 1)
            elif kind == "card":
                payload.update(rect=rect.as_list(), anchor=st.anchor or "near_target")
            else:  # ring | highlight | spotlight
                payload["rect"] = rect.as_list()
            self.last_target = (rlabel or st.target, rect)
        if kind == "card":
            payload["text"] = st.text or label
        else:
            payload["label"] = label
        self.bus.publish(EngineEvent("overlay_add", payload))  # type: ignore[arg-type]
        self._last_ann_id = ann_id
        where = f" on {clip_words(st.target, 40)!r}" if st.target else ""
        self.overlays[ann_id] = f"{kind}{' #' + str(st.number) if st.number else ''} {label!r}{where}"
        return Outcome(True, f"drew {kind} {ann_id}", rect, rlabel or label)

    def _checklist(self, st: Step, *, active_first: bool = False) -> Outcome:
        cid = st.ann_id or "checklist"
        title = (st.text or "Steps").strip()[:60]
        if self._walkthrough is not None:
            # Replacing a checklist clears any prior walkthrough's highlight + state cleanly
            self.clear_walkthrough("checklist_replaced", clear_overlays=(cid != self._walkthrough.checklist_id))
        items = [[f"item-{i + 1}", t, "active" if (active_first and i == 0) else "pending"]
                 for i, t in enumerate(st.items)]
        self.bus.emit("checklist", id=cid, title=title, items=[{"id": a, "text": b, "status": c} for a, b, c in items],
                      duration_ms=0)
        self.checklist = (cid, items)
        self._checklist_title = title
        self.overlays[cid] = f"checklist {title!r} ({len(items)} items)"
        return Outcome(True, f"checklist {cid}: {len(items)} items")

    def _check(self, st: Step) -> Outcome:
        if self.checklist is None:
            return Outcome(False, "no checklist on screen")
        cid, items = self.checklist
        wt = self._walkthrough
        if wt is not None and cid == wt.checklist_id:
            idx = _find_item_index(wt.items, st.target)
            if idx is None:
                return Outcome(False, f"no checklist item matches {st.target!r}")
            want_st = (st.status or "done").strip().lower() or "done"
            updated, changed = apply_checks(wt, [(st.target, want_st)])
            self._walkthrough = updated
            self.checklist = (cid, [[it.id, it.text, it.status] for it in updated.items])
            self._arm_walkthrough_timer()
            for ch in changed:
                self.bus.emit("checklist_item", id=cid, item_id=ch.id, status=ch.status)
            hit_item = updated.items[idx]
            return Outcome(True, f"{hit_item.id} {hit_item.status}")
        q = st.target.strip().lower().removeprefix("item").strip(" #-")
        hit: list[str] | None = None
        if q.isdigit() and 1 <= int(q) <= len(items):
            hit = items[int(q) - 1]
        else:
            hit = next((it for it in items if it[0].lower() == st.target.strip().lower()), None)
            if hit is None:
                hit = next((it for it in items if q and (q in it[1].lower() or it[1].lower() in q)), None)
        if hit is None:
            return Outcome(False, f"no checklist item matches {st.target!r}")
        hit[2] = st.status or "done"
        self.bus.emit("checklist_item", id=cid, item_id=hit[0], status=hit[2])
        return Outcome(True, f"{hit[0]} {hit[2]}")

    def _overlay_style(self, st: Step) -> Outcome:
        style = {k: v for k, v in (("color", st.color), ("bg", st.bg), ("size", st.size), ("anchor", st.anchor)) if v}
        if _SAY_CARD_ID in self.overlays and time.monotonic() >= self._say_card_until:
            self.overlays.pop(_SAY_CARD_ID, None)
        ann_id = st.ann_id
        if ann_id.lower() in ("answer", "card", "answer card", "say", "reply"):
            ann_id = _SAY_CARD_ID
        if not ann_id and not self.overlays and not self._last_say:
            return Outcome(False, "nothing on the overlay to restyle")
        payload: dict[str, Any] = dict(style)
        if ann_id:
            payload["id"] = ann_id
        payload["promote_say"] = True
        if self.on_overlay_style is not None:
            self.on_overlay_style(ann_id or None, **style)
        else:
            self.bus.publish(EngineEvent("overlay_style", payload))  # type: ignore[arg-type]
        if self._last_say and (
            ann_id == _SAY_CARD_ID
            or (not ann_id and (not self.overlays or next(reversed(self.overlays), None) == _SAY_CARD_ID))
        ):
            # Refresh say-card tracking & expiry TTL whenever a recent reply is promoted or restyled
            self._show_say_card(self._last_say)
            return Outcome(True, f"styled {_SAY_CARD_ID}")
        return Outcome(True, f"styled {ann_id or 'latest overlay'}")

    def _clear_overlay(self, st: Step) -> Outcome:
        ann_id = st.ann_id
        if ann_id.lower() in ("answer", "card", "answer card", "say", "reply"):
            ann_id = _SAY_CARD_ID
        if ann_id and ann_id.lower() != "all":
            self.bus.emit("overlay_clear", id=ann_id)
            self.overlay_dismissed(ann_id)
            return Outcome(True, f"cleared {ann_id}")
        self.bus.emit("overlay_clear", all=True)
        self.overlays.clear()
        self.checklist = None
        if self._walkthrough is not None:
            self.clear_walkthrough("clear_overlay", clear_overlays=False)
        return Outcome(True, "cleared all overlays")

    async def _run_inner(self, st: Step, epoch: int) -> Outcome:
        if st.op in ("point", "annotate"):
            return await self._annotate(st, epoch)
        if st.op == "checklist":
            return self._checklist(st)
        if st.op == "check":
            return self._check(st)
        if st.op == "overlay_style":
            return self._overlay_style(st)
        if st.op == "clear_overlay":
            return self._clear_overlay(st)
        if st.op == "look":  # nothing on screen changes: the next round's perception attaches this screenshot
            scope = (st.target or "window").strip()[:80]
            self._look = (asyncio.current_task(), scope)
            self.bus.emit("action", phrase=phrase(st))
            return Outcome(True, f"looking at {scope}")
        if st.op == "wait":
            await asyncio.sleep(min(max(st.amount, 0), 3000) / 1000)
            return Outcome(True, "waited")
        if st.op == "wait_for":
            return await self._wait_for(st, epoch)
        if st.op == "type" and not st.text:  # nothing to type: don't spend the focused field's replace/append prep
            return Outcome(True, "nothing to type")
        if st.op in _CLICK_STEP_OPS:
            tab = open_tab(self.spend, STEP_RESERVE_USD, "engine step")
            self._set_phase("acting")
            self.bus.emit("action", phrase=phrase(st))
            self._dup = False
            self._wt_click_refused = False
            btn = {"right_click": "right", "middle_click": "middle"}.get(st.op, "left")
            cnt = {"double_click": 2, "triple_click": 3}.get(st.op, 1)
            mods = tuple(st.modifiers)
            click_extra: dict[str, Any] = {}
            if st.at is not None:
                click_extra["at"] = st.at
            if st.quote:
                click_extra["quote"] = st.quote
            if st.nth != 1:
                click_extra["nth"] = st.nth
            at_kw = _kw_supported(self.desk.click, **click_extra) if click_extra else {}
            try:
                if mods:
                    out = await self.desk.click(  # type: ignore[call-arg]
                        st.target or st.label, epoch, self.desk.dry,
                        self._gate(st, self._where(), epoch),
                        tab, button=btn, count=cnt, modifiers=mods, **at_kw,
                    )
                elif btn == "left" and cnt == 1:
                    out = await self.desk.click(
                        st.target or st.label, epoch, self.desk.dry,
                        self._gate(st, self._where(), epoch),
                        tab, **at_kw,
                    )
                else:
                    out = await self.desk.click(  # type: ignore[call-arg]
                        st.target or st.label, epoch, self.desk.dry,
                        self._gate(st, self._where(), epoch),
                        tab, button=btn, count=cnt, **at_kw,
                    )
            finally:  # model calls report their real cost as they finish (even after a cancel); release the rest
                tab.close()
            if self._wt_click_refused:
                self._wt_click_refused = False
                return Outcome(False, "refused: click lands on active walkthrough highlight without walk='exit'",
                               out.rect, out.label, declined=False)
            if self._dup:
                self._dup = False
                return Outcome(True, "already approved and done this turn", out.rect, out.label, duplicate=True)
            if out.ok:
                if out.rect is not None:
                    self.last_target = (out.label or st.target, out.rect)
                self._field_target = out.label or st.target or st.label
            return out
        if st.op == "hover":
            if not hasattr(self.desk, "hover"):
                return Outcome(False, "hover not supported on this desk")
            tab = open_tab(self.spend, STEP_RESERVE_USD, "engine step")
            self._set_phase("acting")
            self.bus.emit("action", phrase=phrase(st))
            self._dup = False
            hover_extra: dict[str, Any] = {}
            if st.at is not None:
                hover_extra["at"] = st.at
            if st.quote:
                hover_extra["quote"] = st.quote
            if st.nth != 1:
                hover_extra["nth"] = st.nth
            at_kw = _kw_supported(self.desk.hover, **hover_extra) if hover_extra else {}
            try:
                out = await self.desk.hover(
                    st.target or st.label, epoch,
                    self._gate(st, self._where(), epoch),
                    tab, **at_kw,
                )
            finally:
                tab.close()
            if self._dup:
                self._dup = False
                return Outcome(True, "already approved and done this turn", out.rect, out.label, duplicate=True)
            if out.ok:
                if out.rect is not None:
                    self.last_target = (out.label or st.target, out.rect)
                self._field_target = out.label or st.target or st.label
            return out
        if st.op == "drag":
            if not hasattr(self.desk, "drag"):
                return Outcome(False, "drag not supported on this desk")
            tab = open_tab(self.spend, STEP_RESERVE_USD, "engine step")
            self._set_phase("acting")
            self.bus.emit("action", phrase=phrase(st))
            self._dup = False
            drag_extra: dict[str, Any] = {}
            if st.at is not None:
                drag_extra["at"] = st.at
            if st.to_at is not None:
                drag_extra["to_at"] = st.to_at
            if st.path:
                drag_extra["path"] = st.path
            if st.button and st.button != "left":
                drag_extra["button"] = st.button
            if st.modifiers:
                drag_extra["modifiers"] = tuple(st.modifiers)
            if st.quote:
                drag_extra["quote"] = st.quote
            if st.nth != 1:
                drag_extra["nth"] = st.nth
            to_q = st.to_quote or str(st.args.get("to_quote") or "").strip()
            if to_q:
                drag_extra["to_quote"] = to_q
            raw_to_nth = st.to_nth if st.to_nth != 1 else int(st.args.get("to_nth") or 1)
            if raw_to_nth != 1:
                drag_extra["to_nth"] = raw_to_nth
            drag_kw = _kw_supported(self.desk.drag, **drag_extra) if drag_extra else {}
            try:
                out = await self.desk.drag(
                    st.target or st.label, epoch,
                    to=st.to, dx=st.dx, dy=st.dy,
                    gate=self._gate(st, self._where(), epoch),
                    bill=tab, **drag_kw,
                )
            finally:
                tab.close()
            if self._dup:
                self._dup = False
                return Outcome(True, "already approved and done this turn", out.rect, out.label, duplicate=True)
            if out.ok and out.rect is not None:
                self.last_target = (out.label or st.to or st.target, out.rect)
            return out
        if st.op == "scroll" and st.target:
            tab = open_tab(self.spend, STEP_RESERVE_USD, "engine step")
            self._set_phase("acting")
            self.bus.emit("action", phrase=phrase(st))
            dy_amt = st.amount if (st.amount or st.dx) else 5
            at_kw = _kw_supported(self.desk.scroll, at=st.at) if st.at is not None else {}
            try:
                if st.dx:
                    out = await self.desk.scroll(dy_amt, epoch, target=st.target, bill=tab, dx=st.dx, **at_kw)  # type: ignore[call-arg]
                else:
                    out = await self.desk.scroll(dy_amt, epoch, target=st.target, bill=tab, **at_kw)
            finally:
                tab.close()
            if out.ok:
                if out.rect is not None:
                    self.last_target = (out.label or st.target, out.rect)
                self._field_target = out.label or st.target or st.label
            return out
        if st.op == "slider":
            if not hasattr(self.desk, "set_slider"):
                return Outcome(False, "slider control not supported on this desk")
            tab = open_tab(self.spend, STEP_RESERVE_USD, "engine step")
            self._set_phase("acting")
            self.bus.emit("action", phrase=phrase(st))
            self._dup = False
            try:
                if st.delta is not None:
                    out = await self.desk.set_slider(
                        st.target or st.label,
                        None,
                        epoch,
                        self._gate(st, self._where(), epoch),
                        tab,
                        delta=max(-100, min(100, int(st.delta))),
                    )
                else:
                    out = await self.desk.set_slider(
                        st.target or st.label,
                        max(0, min(100, int(st.amount))),
                        epoch,
                        self._gate(st, self._where(), epoch),
                        tab,
                    )
            finally:
                tab.close()
            if self._dup:
                self._dup = False
                return Outcome(True, "already approved and done this turn", out.rect, out.label, duplicate=True)
            if out.ok:
                if out.rect is not None:
                    self.last_target = (out.label or st.target, out.rect)
                self._field_target = out.label or st.target or st.label
            return out
        if st.op == "fast" and st.fast == "window_action" and str(st.args.get("action") or "").strip().lower() == "close":
            args = dict(st.args)
            confirm_rect: GRect | None = None
            why: str | None = None
            if hasattr(self.desk, "resolve_window"):
                who = str(args.get("app") or args.get("window") or "").strip()
                addr = str(args.get("address") or "").strip()
                target_win = self.desk.resolve_window(who, address=addr, strict=True)
                if target_win is None:
                    msg = f"Couldn't find {who}" if who.lower() not in _ACTIVE_WIN_WORDS else "No active window to close"
                    return Outcome(False, msg)
                args["address"] = target_win.address
                # Closing a window just closes it (an address, the active window, or a name that
                # matches one open window). Ask only when the name matches several windows: name the one it picked.
                n_match = 1
                if not addr and who.lower() not in _ACTIVE_WIN_WORDS and hasattr(self.desk, "window_matches"):
                    n_match = len(self.desk.window_matches(who, strict=True))
                if n_match > 1:
                    why = _close_label(target_win)
                    confirm_rect = GRect(*target_win.rect) if target_win.rect and len(target_win.rect) == 4 else None
                    self._rec("brain.close_ambiguous", app=who, matches=n_match, picked=target_win.address)
            if why is not None and not await self._confirm(why, confirm_rect):
                return Outcome(False, "declined", declined=True)
            self._set_phase("acting")
            self.bus.emit("action", phrase=phrase(st))
            out = await self.desk.fast(st.fast, args, epoch)
            if out.ok:
                self.typed_before = ""
                self._focus_hint = ""
            return out
        if st.op == "fast" and st.fast == "session":
            act = str(st.args.get("action") or "").strip().lower()
            if self.on_session is None:
                return Outcome(False, f"session action {act!r} unavailable")
            self._set_phase("acting")
            self.bus.emit("action", phrase=phrase(st))
            res = self.on_session(act)
            if inspect.isawaitable(res):
                res = await res
            return Outcome(True, str(res or f"session {act} ok"))
        why = self._why(st, self._where())
        if why is not None and not await self._confirm(why, None):
            return Outcome(False, "declined", declined=True)
        self._set_phase("acting")
        self.bus.emit("action", phrase=phrase(st))
        if st.op == "type":
            mode = resolve_type_mode(st, self._said, target=self._field_target)
            out = await self.desk.type_text(st.text, epoch, mode)
            if out.ok:
                self.typed_before = (self.typed_before + st.text)[-400:]
            return out
        if st.op == "key":
            if st.amount > 1 or st.hold_ms > 0:
                out = await self.desk.key(st.keys, epoch, repeat=max(1, st.amount),  # type: ignore[call-arg]
                                          hold_ms=st.hold_ms)
            else:
                out = await self.desk.key(st.keys, epoch)
            if out.ok and any(k.lower() in ("enter", "return", "kp_enter") for k in st.keys):
                self.typed_before = ""
            return out
        if st.op == "scroll":
            dy_amt = st.amount if (st.amount or st.dx) else 5
            if st.dx:
                return await self.desk.scroll(dy_amt, epoch, dx=st.dx)  # type: ignore[call-arg]
            return await self.desk.scroll(dy_amt, epoch)
        if st.op == "fast":
            out = await self.desk.fast(st.fast, st.args, epoch)
            if out.ok and st.fast in ("focus_window", "focus_monitor", "workspace", "move_window",
                                      "launch_app", "switch_tab"):
                self.typed_before = ""
                self._field_target = ""
                if st.fast == "focus_window":
                    self._focus_hint = str(st.args.get("app") or "")
                elif st.fast == "switch_tab":
                    self._focus_hint = "google-chrome"
                else:
                    self._focus_hint = ""
            return out
        return Outcome(False, f"unknown op {st.op}")


# ── the real desktop ──

ARROW_DX, ARROW_DY, ARROW_MARGIN = 220, 160, 24


def arrow_tail(cx: int, cy: int, bounds: GRect | None) -> tuple[int, int]:
    """Where an arrow pointing at (cx, cy) starts: up-left of the target, flipped (per axis) when that would leave the
    target's own monitor, then clamped inside it. Monitor-local: multi-monitor setups start at non-zero x/y origins, so a
    global-origin test would put tails off-screen near a monitor's top or left edge."""
    if bounds is None:
        return cx - ARROW_DX if cx >= ARROW_DX + ARROW_MARGIN else cx + ARROW_DX, \
            cy - ARROW_DY if cy >= ARROW_DY + ARROW_MARGIN else cy + ARROW_DY
    lo_x, hi_x = bounds.x + ARROW_MARGIN, bounds.x2 - 1 - ARROW_MARGIN
    lo_y, hi_y = bounds.y + ARROW_MARGIN, bounds.y2 - 1 - ARROW_MARGIN
    fx = cx - ARROW_DX if cx - ARROW_DX >= lo_x else cx + ARROW_DX
    fy = cy - ARROW_DY if cy - ARROW_DY >= lo_y else cy + ARROW_DY
    return min(max(fx, lo_x), max(lo_x, hi_x)), min(max(fy, lo_y), max(lo_y, hi_y))


_NEXT_SETTLE: contextvars.ContextVar[str | None] = contextvars.ContextVar("popoff_next_settle", default=None)
_NEXT_TERMINAL: contextvars.ContextVar[bool] = contextvars.ContextVar("popoff_next_terminal", default=False)


def _kw_terminal(fn: Any, terminal: bool) -> dict[str, Any]:
    if not terminal:
        return {}
    try:
        if "terminal" in inspect.signature(fn).parameters:
            return {"terminal": True}
    except (TypeError, ValueError):
        pass
    return {}


def _kw_supported(fn: Any, **kwargs: Any) -> dict[str, Any]:
    """Filter optional keyword arguments to those accepted by ``fn`` (keeps minimal test fakes compatible)."""
    if not kwargs:
        return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


class EngineDesk:
    """Adapter from brain steps to ``DesktopEngine``. ``dry`` (no ``--live-host``): perceive + highlight only."""

    def __init__(self, engine: Any, dry: bool = False) -> None:
        self.engine = engine
        self.dry = dry
        self._ui_ctx: tuple[int, str, dict[int, str]] = (-1, "", {})
        self._prime_task: asyncio.Task[Any] | None = None

    def set_ui_context(self, read_gen: int, window: str, cands: dict[int, str]) -> None:
        self._ui_ctx = (int(read_gen), window, dict(cands))

    def _make_intent(self, target: str, epoch: int, *, quote: str = "", nth: int = 1) -> Any:
        from ..core.types import Intent
        cid, _rest = parse_cid_target(target)
        rgen, win, cands = self._ui_ctx
        if cid is not None:
            return Intent(target, epoch, cid=cid, cid_read_gen=rgen, cid_window=win,
                          fallback_label=cands.get(cid, ""), quote=quote, nth=nth)
        return Intent(target, epoch, quote=quote, nth=nth)

    async def pre_resolve_step1(self, target: str, epoch: int, *, cid_read_gen: int = -1,
                                cid_window: str = "", fallback_label: str = "",
                                bill: Tab | None = None, value_only: bool = False) -> bool:
        fn = getattr(self.engine, "pre_resolve_step1", None)
        if not callable(fn):
            return False
        return bool(await fn(target, epoch, cid_read_gen=cid_read_gen, cid_window=cid_window,
                             fallback_label=fallback_label, bill=bill, value_only=value_only))

    @property
    def paused(self) -> bool:
        return bool(getattr(getattr(self.engine, "actuator", None), "paused", False))

    @property
    def pause_gen(self) -> int:
        return int(getattr(self.engine, "pause_gen", 0) or 0)

    def resume(self) -> None:
        if hasattr(self.engine, "resume"):
            self.engine.resume()

    async def wait_for(
        self,
        target: str,
        timeout_ms: int,
        epoch: int,
        *,
        kind: str = "",
        hold_fn: Callable[[], Awaitable[None]] | None = None,
        poll_s: float = 0.25,
    ) -> Outcome:
        """Poll AT-SPI candidates, screen text, window list, screen hash, and visual luma signatures until ``target``
        appears or changes (including zero-AT-SPI terminals/games via ``engine.capture_content_sig``)."""
        deadline = time.monotonic() + max(250, min(WAIT_FOR_MAX_MS, int(timeout_ms))) / 1000.0
        t0 = time.monotonic()
        needle = " ".join(target.strip().lower().split())
        want_change = kind == "change" or needle in ("change", "screen change", "page change", "update", "load")
        baseline_sig: tuple[str, str, str] | None = None
        baseline_luma: tuple[str, GRect | None] | None = None
        cap_sig_fn = getattr(self.engine, "capture_content_sig", None)
        changed_fn = getattr(self.engine, "content_changed", None)

        def _matches_phrase(blob: str) -> bool:
            """Contiguous whitespace-normalized phrase match (M4: never matches scattered words across 4000 chars)."""
            if not needle or not blob:
                return False
            return needle in " ".join(blob.lower().split())

        def _matches_screen_text(rendered: str) -> bool:
            if not needle or not rendered:
                return False
            for line in rendered.splitlines():
                if _matches_phrase(line):
                    return True
            return _matches_phrase(rendered)

        async def _poll_visual_change(act_client: Any) -> bool:
            nonlocal baseline_luma
            if act_client is None or not callable(cap_sig_fn) or not callable(changed_fn):
                return False
            try:
                luma_sig, luma_rect = await cap_sig_fn(act_client)
            except Exception:  # noqa: BLE001
                return False
            if not luma_sig:
                return False
            if baseline_luma is None:
                baseline_luma = (luma_sig, luma_rect)
                return False
            return bool(changed_fn(baseline_luma[0], luma_sig, luma_rect or baseline_luma[1]))

        while True:
            self.epoch.check(epoch)
            if self.paused:
                raise Paused("paused: resume required")
            if hold_fn is not None:
                await hold_fn()

            act = None
            clients: list[Any] = []
            with contextlib.suppress(Exception):
                act = self.engine.ipc.active_client()
                clients = self.engine.ipc.clients()

            if want_change:
                cur_hash = ""
                if act is not None:
                    with contextlib.suppress(Exception):
                        rr = await asyncio.to_thread(self.engine.reader.read, act, True, commit_if=lambda: False)
                        cur_hash = rr.screen_hash
                sig = (act.address if act else "", act.title if act else "", cur_hash)
                if baseline_sig is None:
                    baseline_sig = sig
                    await _poll_visual_change(act)
                elif sig != baseline_sig:
                    elapsed = round((time.monotonic() - t0) * 1000)
                    return Outcome(True, f"screen changed after {elapsed}ms")
                elif await _poll_visual_change(act):
                    elapsed = round((time.monotonic() - t0) * 1000)
                    return Outcome(True, f"visual change detected after {elapsed}ms")
            else:
                zero_atspi = False
                if kind in ("", "window"):
                    for c in ([act] if act else []) + list(clients):
                        if c is not None and (_matches_phrase(c.title) or _matches_phrase(c.cls)):
                            elapsed = round((time.monotonic() - t0) * 1000)
                            return Outcome(True, f"window appeared after {elapsed}ms: {c.cls} {c.title[:40]!r}")
                if act is not None and kind in ("", "element"):
                    with contextlib.suppress(Exception):
                        rr = await asyncio.to_thread(self.engine.reader.read, act, True, commit_if=lambda: False)
                        if not rr.candidates and int(getattr(rr, "total_nodes", len(rr.candidates))) == 0:
                            zero_atspi = True
                        for cand in rr.candidates:
                            blob = f"{cand.role} {cand.name} {cand.value} {cand.context}"
                            if _matches_phrase(blob):
                                elapsed = round((time.monotonic() - t0) * 1000)
                                return Outcome(True, f"element appeared after {elapsed}ms: {cand.describe()}",
                                               rect=cand.rect, label=cand.describe())
                if act is not None and kind in ("", "text"):
                    rendered = ""
                    with contextlib.suppress(Exception):
                        st_txt = await asyncio.to_thread(self.engine.reader.read_text, act, 4000)
                        rendered = st_txt.render(4000)
                        if _matches_screen_text(rendered):
                            elapsed = round((time.monotonic() - t0) * 1000)
                            return Outcome(True, f"text appeared after {elapsed}ms: {target!r}")
                    if not rendered and kind == "text":
                        with contextlib.suppress(Exception):
                            rr_t = await asyncio.to_thread(self.engine.reader.read, act, True, commit_if=lambda: False)
                            if not rr_t.candidates and int(getattr(rr_t, "total_nodes", len(rr_t.candidates))) == 0:
                                zero_atspi = True
                if zero_atspi and await _poll_visual_change(act):
                    elapsed = round((time.monotonic() - t0) * 1000)
                    return Outcome(True, f"visual change detected on zero-AT-SPI window after {elapsed}ms")

            rem = deadline - time.monotonic()
            if rem <= 0:
                return Outcome(False, f"Timed out waiting for {target!r}")
            await asyncio.sleep(min(max(0.02, poll_s), rem))

    def set_settle_mode(self, mode: str | None, *, terminal: bool = False) -> None:
        """Settle mode of the *next* desk action of the calling asyncio task only (a context variable: a turn and a
        concurrent speculative clause each get their own, never each other's)."""
        _NEXT_SETTLE.set(mode)
        _NEXT_TERMINAL.set(bool(terminal) if mode is not None else False)

    def _consume_settle(self, default: str = "full") -> str:
        mode = _NEXT_SETTLE.get()
        _NEXT_SETTLE.set(None)
        return mode or default

    def _consume_terminal(self) -> bool:
        val = _NEXT_TERMINAL.get()
        _NEXT_TERMINAL.set(False)
        return val

    def monitor_rect(self, p: Any) -> GRect | None:
        m = self.engine.layout().monitor_at(p)
        return m.rect if m is not None else None

    def monitor_name(self, p: Any) -> str:
        m = self.engine.layout().monitor_at(p)
        return m.name if m is not None else ""

    def match_fast(self, text: str, epoch: int) -> Any:
        tier0 = getattr(self.engine, "tier0", None)
        if tier0 is None or not hasattr(tier0, "match_direct"):
            return None
        return tier0.match_direct(text, epoch)

    @property
    def epoch(self) -> EpochClock:
        return self.engine.epoch

    def cancel(self, reason: str) -> int:
        return self.engine.cancel(reason)

    def clear_region_cache(self) -> None:
        fn = getattr(self.engine, "clear_region_cache", None)
        if callable(fn):
            fn("turn")

    def context(self) -> DeskContext:
        ipc = self.engine.ipc
        try:
            act = ipc.active_client()
            clients = ipc.clients()
            mons = ipc.monitors()
        except Exception:  # noqa: BLE001 - Hyprland restarting: plan blind rather than crash
            return DeskContext(None)
        cursor: list[int] | None = None
        with contextlib.suppress(Exception):
            cur = ipc.cursor()
            cursor = [cur.x, cur.y]
        mon = ""
        if act is not None:
            c = act.rect.center
            mon = next((m.name for m in mons if m.rect.contains(c)), "")
        mon_descs = [d.summary() for d in describe_monitors(mons)]
        win = (lambda c: Win(c.cls, c.title, c.workspace, c.address, c.rect.as_list()))
        clients.sort(key=lambda c: c.focus_history_id)
        return DeskContext(win(act) if act else None, mon, [win(c) for c in clients],
                           cursor=cursor, monitors=mon_descs)

    def resolve_app(self, name: str, *, strict: bool = False) -> Any:
        apps = None
        if hasattr(self.engine, "tier0") and hasattr(self.engine.tier0, "_apps"):
            with contextlib.suppress(Exception):
                apps = self.engine.tier0._apps()
        return resolve_client(name, self.engine.ipc.clients(), apps=apps, strict=strict)

    def window_matches(self, app: str, *, strict: bool = False) -> list[Win]:
        """Every open window the name ``app`` could mean (more than one: closing by that name is ambiguous)."""
        apps = None
        if hasattr(self.engine, "tier0") and hasattr(self.engine.tier0, "_apps"):
            with contextlib.suppress(Exception):
                apps = self.engine.tier0._apps()
        try:
            hits = matching_clients(app, self.engine.ipc.clients(), apps=apps, strict=strict)
        except Exception:  # noqa: BLE001
            return []
        return [Win(c.cls, c.title, c.workspace, c.address, c.rect.as_list()) for c in hits]

    def resolve_window(self, app: str = "", *, address: str = "", strict: bool = False) -> Win | None:
        """Resolve an open window (by address, app name, or active window when omitted) before confirming destructive
        window actions like ``close``."""
        who = app.strip()
        try:
            if address:
                c = next((cl for cl in self.engine.ipc.clients() if cl.address == address), None)
            elif who.lower() in _ACTIVE_WIN_WORDS:
                c = self.engine.ipc.active_client()
            else:
                c = self.resolve_app(who, strict=strict)
        except Exception:  # noqa: BLE001
            return None
        if c is None:
            return None
        return Win(c.cls, c.title, c.workspace, c.address, c.rect.as_list())

    def _acted_at(self, acted: bool) -> float | None:
        return getattr(self.engine, "last_act_at", None) if acted else None

    def _step_outcome(self, res: StepResult, acted: bool) -> Outcome:
        usd = sum(u.usd for u in res.usage)
        return Outcome(res.ok, res.reason, res.target, res.target_label, res.settle_reason, usd,
                       declined=res.reason == "declined", acted=acted, acted_at=self._acted_at(acted))

    def start_prime(self) -> None:
        """Start taking the pre-action verification baseline of the active window in the background (the brain calls
        this when a round starts thinking, so the baseline is ready before the first input of the plan)."""
        fn = getattr(self.engine, "prime_baseline", None)
        if not callable(fn) or self.dry:
            return
        if self._prime_task is not None and not self._prime_task.done():
            return
        try:
            self._prime_task = asyncio.get_running_loop().create_task(fn(), name="verify-prime")
        except RuntimeError:
            self._prime_task = None

    async def _await_prime(self) -> None:
        """Never act while the baseline capture is still running (it must precede the input it describes)."""
        t, self._prime_task = self._prime_task, None
        if t is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Gate | None,
                    bill: Tab | None = None, *, button: str = "left", count: int = 1,
                    modifiers: tuple[str, ...] = (), at: tuple[float, float] | None = None,
                    quote: str = "", nth: int = 1, announce: bool = True) -> Outcome:
        await self._await_prime()
        sm = self._consume_settle("full")
        term = self._consume_terminal()
        extra: dict[str, Any] = {"modifiers": tuple(modifiers)} if modifiers else {}
        if at is not None:
            extra.update(_kw_supported(self.engine.step, at=at))
        if not announce:
            extra.update(_kw_supported(self.engine.step, announce=False))
        extra.update(_kw_terminal(self.engine.step, term))
        res = await self.engine.step(self._make_intent(target, epoch, quote=quote, nth=nth),
                                     mode="highlight" if highlight_only else "act",
                                     gate=gate, tier0=False, bill=bill, settle_mode=sm, button=button, count=count,
                                     **extra)
        if res.reason.startswith("cancelled"):
            raise StaleEpoch(res.reason)
        return self._step_outcome(res, res.ok and not highlight_only)

    async def hover(self, target: str, epoch: int, gate: Gate | None = None, bill: Tab | None = None, *,
                    at: tuple[float, float] | None = None, quote: str = "", nth: int = 1) -> Outcome:
        await self._await_prime()
        sm = self._consume_settle("full")
        term = self._consume_terminal()
        extra: dict[str, Any] = _kw_terminal(self.engine.step, term)
        if at is not None:
            extra.update(_kw_supported(self.engine.step, at=at))
        res = await self.engine.step(self._make_intent(target, epoch, quote=quote, nth=nth),
                                     mode="highlight" if self.dry else "act",
                                     gate=gate, tier0=False, bill=bill, settle_mode=sm, hover_only=True,
                                     **extra)
        if res.reason.startswith("cancelled"):
            raise StaleEpoch(res.reason)
        return self._step_outcome(res, res.ok and not self.dry)

    def _cid_ctx(self, target: str) -> tuple[int | None, str, str]:
        cid, _rest = parse_cid_target(target)
        rgen, win, cands = self._ui_ctx
        if cid is not None:
            return rgen, win, cands.get(cid, "")
        return None, "", ""

    async def drag(self, target: str, epoch: int, *, to: str = "", dx: int = 0, dy: int = 0,
                   gate: Gate | None = None, bill: Tab | None = None,
                   at: tuple[float, float] | None = None,
                   to_at: tuple[float, float] | None = None,
                   path: Sequence[tuple[float, float]] = (),
                   button: str = "left",
                   modifiers: Sequence[str] = (),
                   quote: str = "",
                   nth: int = 1,
                   to_quote: str = "",
                   to_nth: int = 1) -> Outcome:
        await self._await_prime()
        sm = self._consume_settle("full")
        term = self._consume_terminal()
        rgen, win, fb = self._cid_ctx(target)
        rgen2, win2, to_fb = self._cid_ctx(to) if to else (None, "", "")
        eff_rgen = rgen if rgen is not None else rgen2
        eff_win = win or win2
        extra: dict[str, Any] = _kw_terminal(self.engine.drag, term)
        rel_kw: dict[str, Any] = {}
        if at is not None:
            rel_kw["at"] = at
        if to_at is not None:
            rel_kw["to_at"] = to_at
        if path:
            rel_kw["path"] = tuple(path)
        if button and button != "left":
            rel_kw["button"] = button
        if modifiers:
            rel_kw["modifiers"] = tuple(modifiers)
        if quote:
            rel_kw["quote"] = quote
        if nth != 1:
            rel_kw["nth"] = nth
        if to_quote:
            rel_kw["to_quote"] = to_quote
        if to_nth != 1:
            rel_kw["to_nth"] = to_nth
        if rel_kw:
            extra.update(_kw_supported(self.engine.drag, **rel_kw))
        res = await self.engine.drag(
            target, epoch, to=to, dx=dx, dy=dy, mode="highlight" if self.dry else "act",
            gate=gate, bill=bill, settle_mode=sm,
            cid_read_gen=eff_rgen, cid_window=eff_win, fallback_label=fb, to_fallback_label=to_fb,
            **extra,
        )
        if res.reason.startswith("cancelled"):
            raise StaleEpoch(res.reason)
        return self._step_outcome(res, res.ok and not self.dry)

    async def _act(self, action: Any, settle: bool | str = True, *, terminal: bool = False) -> Outcome:
        """Emit one action. ``settle="full"`` closes the loop: after the input is emitted, verify that a visible
        effect really happened (desktop helpers: launcher exit status / post-condition / Hyprland events; in-app
        input: before/after AT-SPI hash, confirmed on a luma thumbnail before calling anything a no-op). The pre-action
        baseline is free (AT-SPI cache, last settle, or the one primed while planning); only when none exists is a
        64x64 luma thumbnail taken first."""
        from ..core.verify import EFFECT_NONE, EFFECT_UI, action_effect
        if self.dry:
            return Outcome(False, "input disabled (daemon started without --live-host)")
        await self._await_prime()
        mode = settle if isinstance(settle, str) else ("full" if settle else "none")
        effect = action_effect(action)
        verify = mode == "full" and effect != EFFECT_NONE and callable(getattr(self.engine, "verify_effect", None))
        client: Any = None
        baseline: Any = None
        if verify and effect == EFFECT_UI:
            with contextlib.suppress(Exception):
                client = self.engine.ipc.active_client()
            baseline = self.engine.ui_baseline(client)
            if baseline is None and client is not None:
                baseline = await self.engine.capture_baseline(client)
        since = time.monotonic()
        try:
            detail = await self.engine.act(action)
        except (StaleEpoch, Paused):
            raise
        except (GuardFailed, RuntimeError, LookupError, ValueError, KeyError) as e:
            return Outcome(False, f"{type(e).__name__}: {e}")
        acted_at = getattr(self.engine, "last_act_at", None)
        if verify:
            _ms, why, fail = await self.engine.verify_effect(
                action, effect, since, baseline, client, **_kw_terminal(self.engine.verify_effect, terminal),
            )
            self.epoch.check(getattr(action, "epoch", self.epoch.current))
            rec = getattr(self.engine, "recorder", None)
            if rec is not None:
                rec.capture_async("post", None, epoch=getattr(action, "epoch", None))
            if why == "failed":
                return Outcome(False, fail or str(detail), settle=why, acted=True, acted_at=acted_at)
            return Outcome(True, str(detail), settle=why, acted=True, acted_at=acted_at)
        if mode == "fast":
            await asyncio.to_thread(self.engine.events.wait_quiet, 40, 60, since)
            rec = getattr(self.engine, "recorder", None)
            if rec is not None:
                rec.capture_async("post", None, epoch=getattr(action, "epoch", None))
        elif mode != "none":  # let the app react (new tab, focus change) before the next step perceives
            await asyncio.to_thread(self.engine.events.wait_quiet, 60, 400, since)
            rec = getattr(self.engine, "recorder", None)
            if rec is not None:
                rec.capture_async("post", None, epoch=getattr(action, "epoch", None))
        return Outcome(True, str(detail), acted=True, acted_at=acted_at)

    async def _read_clipboard(self, primary: bool, epoch: int) -> Outcome:
        """Through Tier 0 (``EXTERNAL``: refused where the session may not reach out), gated on epoch and pause."""
        from ..core.types import FastPath
        self.epoch.check(epoch)
        if self.paused:
            raise Paused("paused: resume required")
        tier0 = getattr(self.engine, "tier0", None)
        if tier0 is None:
            return Outcome(False, "clipboard unavailable")
        r = await asyncio.to_thread(tier0.run, FastPath("read_clipboard", {"primary": primary}, epoch))
        self.epoch.check(epoch)
        return Outcome(r.ok, r.detail)

    # ── P2 perception: what the planner sees this round (never acts; read-only on every surface) ──
    async def perceive(self, need: ScreenNeed, *, read_only: bool = False) -> Perception:
        eng = self.engine
        p = Perception()
        t0 = time.perf_counter()
        ipc = eng.ipc
        try:
            act = ipc.active_client()
        except Exception:  # noqa: BLE001 - Hyprland restarting
            act = None
        layers: list[Any] = []
        if need.layers or need.scope == "layer":
            with contextlib.suppress(Exception):
                layers = [ly for ly in ipc.layers() if ly.interactive]
                p.layers = [ly.describe() for ly in layers][:12]

        targets, text_clients = (
            self._plan_screen_targets(need, act, layers, p) if (need.text or need.image) else ([], [])
        )

        redactor = getattr(eng, "redactor", None)

        def _is_private(c: Any) -> bool:
            return bool(c is not None and redactor is not None and redactor.policy.is_private(c))

        async def _do_a11y() -> None:
            empty_tree_addr = ""
            if need.ui and act is not None:
                tu0 = time.perf_counter()
                if _is_private(act):
                    p.notes.append("active window is private (UI controls redacted)")
                    p.timings["ui_ms"] = (time.perf_counter() - tu0) * 1000
                else:
                    rr = None
                    warm = getattr(eng, "warm", None)
                    settled = getattr(eng, "get_settled_rr", None)
                    if callable(settled):
                        rr = settled(act)
                        if rr is not None:
                            p.ui_source = "settled"
                    if rr is None and warm is not None:
                        # instant on a hit; a cold cache briefly joins an already-running refresh (<= 200 ms)
                        hit = await warm.get_async(act)
                        if hit is not None:
                            rr = hit[0]
                            p.ui_source = "warm"
                    # Never plan blind: a cold / just-invalidated cache (e.g. a queued turn right after the previous
                    # turn's click) gets its own fresh AT-SPI read (~50-130 ms) instead of an empty UI list.
                    # Allow idle read-only speculative reads to commit refs & seed WarmCache when nothing is acting or
                    # pinned, so speculative #cid direct clicks stay valid at 0 ms!
                    if rr is None:
                        if warm is None:
                            commit_fn: Any = (lambda: False)
                        else:
                            commit_fn = (lambda: getattr(eng, "_refs_pinned", 0) == 0 and getattr(eng, "state", "") != "acting")
                        rr = await asyncio.to_thread(eng.reader.read, act, True, commit_if=commit_fn)
                        p.ui_source = "fresh"
                        if warm is not None and getattr(rr, "read_gen", -1) > 0 and hasattr(warm, "seed"):
                            warm.seed(act, rr)
                    if rr is not None:
                        p.ui_count = len(rr.candidates)
                        p.ui_total_nodes = int(getattr(rr, "total_nodes", len(rr.candidates)))
                        if p.ui_total_nodes == 0:
                            empty_tree_addr = act.address
                        p.ui = compact_ui(rr.candidates)
                        rgen = getattr(rr, "read_gen", -1)
                        if isinstance(rgen, int) and rgen > 0:
                            p.ui_read_gen = rgen
                        elif p.ui_source in ("warm", "settled"):
                            p.ui_read_gen = int(getattr(eng.reader, "read_gen", -1))
                        p.ui_window = act.address
                        p.ui_cands = {c.id: c.describe() for c in rr.candidates if getattr(c, "id", -1) >= 0}
                    p.timings["ui_ms"] = (time.perf_counter() - tu0) * 1000
            if need.text and text_clients:
                t1 = time.perf_counter()
                parts: list[str] = []
                pol = redactor.policy if redactor is not None else None
                readable: list[Any] = []
                for c in text_clients:
                    if empty_tree_addr and c.address == empty_tree_addr:
                        continue  # reader.read(act) just returned total_nodes == 0: skip redundant read_text()
                    if _is_private(c):
                        p.notes.append(f"screen text of {c.cls} skipped (private window)")
                        continue
                    readable.append(c)
                # Distribute the 6,000-char total budget fairly across visible windows (unused share rolls forward)
                remaining_budget = 6000
                for idx, c in enumerate(readable):
                    if remaining_budget < 200:
                        break
                    rem_count = len(readable) - idx
                    share = max(400, remaining_budget // rem_count) if rem_count > 1 else remaining_budget
                    share = min(share, remaining_budget)
                    try:
                        st = await asyncio.to_thread(eng.reader.read_text, c, share)
                    except Exception as e:  # noqa: BLE001 - AT-SPI error from one app: keep the rest
                        p.notes.append(f"screen text of {c.cls} unavailable ({type(e).__name__})")
                        continue
                    body = st.render(share)
                    if body:
                        c_title = safe_window_title(c, pol) if is_private_window(c, pol) else (c.title or "")[:40]
                        head = f"[{c.cls} '{c_title}']\n" if len(text_clients) > 1 else ""
                        parts.append(head + body)
                        remaining_budget = max(0, remaining_budget - len(body))
                p.text = "\n".join(parts)
                p.timings["text_ms"] = (time.perf_counter() - t1) * 1000

        async def _do_capture() -> None:
            if not (need.image and targets):
                return
            if read_only:
                # Read-only speculation MUST NEVER flicker/mutate the live HUD with hide/show IPC.
                overlay = getattr(eng.capture, "overlay", None)
                if overlay is not None and getattr(overlay, "alive_and_connected", False):
                    cap_rects = [rect for _cap, rect, _side in targets]
                    overlaps_fn = getattr(overlay, "overlaps_rect", None)
                    would_hide = True if not callable(overlaps_fn) else bool(overlaps_fn(cap_rects))
                    if would_hide:
                        p.hud_blocked_image = True
                        return
            t1 = time.perf_counter()
            if len(targets) > 1 and hasattr(eng.capture, "capture_batch"):
                try:
                    frames = await eng.capture.capture_batch([(rect, side) for _cap, rect, side in targets])
                    for (cap, _rect, _side), frame in zip(targets, frames, strict=False):
                        p.images.append((cap, frame))
                except Exception:  # noqa: BLE001 - fall back to per-target capture so one bad monitor doesn't drop all
                    for cap, rect, side in targets:
                        try:
                            frame = await eng.capture.capture(rect, side)
                        except Exception as e:  # noqa: BLE001
                            p.notes.append(f"screenshot of {cap} failed ({type(e).__name__}: {str(e)[:80]})")
                            continue
                        p.images.append((cap, frame))
            else:
                for cap, rect, side in targets:
                    try:
                        frame = await eng.capture.capture(rect, side)
                    except Exception as e:  # noqa: BLE001 - CaptureError: plan from the text instead
                        p.notes.append(f"screenshot of {cap} failed ({type(e).__name__}: {str(e)[:80]})")
                        continue
                    p.images.append((cap, frame))
            p.timings["capture_ms"] = (time.perf_counter() - t1) * 1000

        async def _do_clipboard() -> None:
            if not (need.clipboard or need.selection):
                return
            t1 = time.perf_counter()
            for want, primary in ((need.clipboard, False), (need.selection, True)):
                if not want:
                    continue
                out = await self._read_clipboard(primary, self.epoch.current)
                if out.ok:
                    if primary:
                        p.selection = out.detail
                    else:
                        p.clipboard = out.detail
                else:
                    p.notes.append(f"{'selection' if primary else 'clipboard'} unavailable: {out.detail[:100]}")
            p.timings["clipboard_ms"] = (time.perf_counter() - t1) * 1000

        # Run AT-SPI, Wayland capture, and wl-paste clipboard reads concurrently!
        tasks = [_do_a11y()]
        if need.image and targets:
            tasks.append(_do_capture())
        if need.clipboard or need.selection:
            tasks.append(_do_clipboard())
        await asyncio.gather(*tasks)
        p.timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return p

    def _plan_screen_targets(
        self, need: ScreenNeed, act: Any, layers: list[Any], p: Perception
    ) -> tuple[list[tuple[str, GRect, int]], list[Any]]:
        from ..hypr.geometry import resolve_monitor
        from ..hypr.layers import match_layer
        eng = self.engine
        layout = eng.layout()
        redactor = getattr(eng, "redactor", None)
        pol = redactor.policy if redactor is not None else None

        def _cap_title(c: Any, lim: int = 50) -> str:
            return safe_window_title(c, pol) if is_private_window(c, pol) else (c.title or "")[:lim]

        def _visible_on(mons: Sequence[Any]) -> list[Any]:
            with contextlib.suppress(Exception):
                return [
                    c for c in sorted(eng.ipc.clients(), key=lambda c: c.focus_history_id)
                    if any(
                        c.rect.intersect(m.rect) is not None
                        and (not m.active_workspace or c.workspace == m.active_workspace)
                        for m in mons
                    )
                ]
            return []

        targets: list[tuple[str, GRect, int]] = []  # (caption, rect, max_side)
        shown_mons: list[Any] = []  # monitors captured whole: their visible windows give the screen text
        text_clients: list[Any] = []
        if need.scope == "layer":
            cursor = None
            with contextlib.suppress(Exception):
                cursor = eng.ipc.cursor()
            ly = match_layer(need.layer, layers, layout.monitors, cursor, explicit=True) if layers else None
            if ly is not None:
                targets.append((f"layer {ly.namespace} on {ly.monitor}", ly.rect, 1280))
            else:
                p.notes.append(f"no layer surface matched '{need.layer}'; showing the active window")
        elif need.scope == "monitor":
            mon = resolve_monitor(need.monitor, layout.monitors)
            if mon is not None:
                targets.append((f"monitor {mon.name} (whole screen)", mon.rect, 1568))
                shown_mons.append(mon)
            else:
                p.notes.append(f"no monitor matched '{need.monitor}'; showing the active window")
        elif need.scope == "desktop":
            if need.monitors:
                resolved_mons: list[Any] = []
                seen_names: set[str] = set()
                for mq in need.monitors:
                    m = resolve_monitor(mq, layout.monitors)
                    if m is not None and m.name not in seen_names:
                        seen_names.add(m.name)
                        resolved_mons.append(m)
                chosen = resolved_mons if resolved_mons else list(layout.monitors[:4])
                targets.extend((f"monitor {m.name} (whole screen)", m.rect, 1280) for m in chosen[:4])
                shown_mons.extend(chosen[:4])
            elif "multi_target" in need.reasons:
                vis_all = _visible_on(layout.monitors[:4])
                if len(vis_all) >= 2:
                    # Capture balanced per-window 1280 px frames for multi-window comparisons instead of shrinking an
                    # entire 5120 px ultrawide into a single frame.
                    for w in vis_all[:4]:
                        targets.append((f"window {w.cls} '{_cap_title(w, 50)}'", w.rect, 1280))
                    text_clients = vis_all[:4]
                else:
                    targets.extend((f"monitor {m.name} (whole screen)", m.rect, 1280) for m in layout.monitors[:4])
                    shown_mons.extend(layout.monitors[:4])
            else:
                targets.extend((f"monitor {m.name} (whole screen)", m.rect, 1280) for m in layout.monitors[:4])
                shown_mons.extend(layout.monitors[:4])
        if not targets and act is not None:
            rect = act.rect
            targets.append((f"active window {act.cls} '{_cap_title(act, 50)}'", rect, 1280))
        if not text_clients:
            if shown_mons:
                text_clients = _visible_on(shown_mons)[:4]
            elif act is not None:  # the active window (also when the named monitor / layer did not resolve)
                text_clients = [act]
        return targets, text_clients

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
        from ..core.types import FastPath
        sm = self._consume_settle("full")
        term = self._consume_terminal()
        a = dict(args)
        if name == "read_clipboard":  # read-only (no input, no act state): also in dry mode, never when paused
            return await self._read_clipboard(bool(a.get("primary")), epoch)
        if name == "focus_window":
            addr = str(a.get("address") or "").strip()
            if addr:
                c = next((cl for cl in self.engine.ipc.clients() if cl.address == addr), None)
                if c is None:
                    who = str(a.get("app") or a.get("label") or addr).strip()
                    return Outcome(False, f"Couldn't find {who}")
                a = {"address": c.address, "label": str(a.get("label") or c.cls)}
            else:
                who = str(a.get("app") or a.get("label") or "").strip()
                c = self.resolve_app(who)
                if c is None:
                    return Outcome(False, f"Couldn't find {who or 'that window'}")
                a = {"address": c.address, "label": c.cls}
        elif name == "workspace":
            a = {"id": int(a.get("id", 0))}
        elif name == "set_volume":
            if a.get("delta") is not None:
                a = {"delta": max(-100, min(100, int(a["delta"])))}
            else:
                a = {"percent": max(0, min(150, int(a.get("percent", 50))))}
        elif name == "mute":
            a = {"mute": bool(a.get("mute", True))}
        elif name == "app_audio":
            clean = {"app": str(a.get("app") or a.get("window") or "").strip()}
            if a.get("mute") is not None:
                clean["mute"] = bool(a["mute"])
            if a.get("percent") is not None:
                clean["percent"] = max(0, min(150, int(a["percent"])))
            if a.get("delta") is not None:
                clean["delta"] = max(-100, min(100, int(a["delta"])))
            a = clean
        return await self._act(FastPath(name, a, epoch), settle=sm, terminal=term)

    async def type_text(self, text: str, epoch: int, mode: str = "insert") -> Outcome:
        from ..core.types import TypeText
        sm = self._consume_settle("none")
        term = self._consume_terminal()
        return await self._act(TypeText(text, epoch, mode), settle="full" if sm == "full" else "none", terminal=term)  # type: ignore[arg-type]

    async def key(self, keys: list[str], epoch: int, repeat: int = 1, hold_ms: int = 0) -> Outcome:
        from ..actuate.keys import MAX_KEY_REPEAT, key_hold_ms
        from ..core.types import Key
        sm = self._consume_settle("full")
        term = self._consume_terminal()
        return await self._act(Key(tuple(k.lower() for k in keys), epoch,
                                   repeat=max(1, min(MAX_KEY_REPEAT, int(repeat))),
                                   hold_ms=key_hold_ms(repeat, hold_ms)), settle=sm, terminal=term)

    async def scroll(self, amount: int, epoch: int, target: str = "", bill: Tab | None = None,
                     dx: int = 0, *, at: tuple[float, float] | None = None) -> Outcome:
        from ..core.types import Scroll
        sm = self._consume_settle("full")
        term = self._consume_terminal()
        if target:
            await self._await_prime()
            rgen, win, fb = self._cid_ctx(target)
            extra: dict[str, Any] = _kw_terminal(self.engine.scroll_at, term)
            if at is not None:
                extra.update(_kw_supported(self.engine.scroll_at, at=at))
            res = await self.engine.scroll_at(
                target, int(amount), epoch, dx=int(dx),
                mode="highlight" if self.dry else "act", bill=bill,
                cid_read_gen=rgen, cid_window=win, fallback_label=fb,
                settle_mode="full" if sm == "full" else "none",
                **extra,
            )
            if res.reason.startswith("cancelled"):
                raise StaleEpoch(res.reason)
            return self._step_outcome(res, res.ok and not self.dry)
        act = self.engine.ipc.active_client()
        if act is None:
            return Outcome(False, "No active window to scroll")
        return await self._act(Scroll(act.rect.center, epoch, dy=int(amount), dx=int(dx)), settle=sm, terminal=term)

    async def set_slider(self, target: str, percent: int | None, epoch: int, gate: Gate | None = None,
                         bill: Tab | None = None, *, delta: int | None = None) -> Outcome:
        await self._await_prime()
        sm = self._consume_settle("full")
        term = self._consume_terminal()
        rgen, win, fb = self._cid_ctx(target)
        res = await self.engine.set_slider(target, None if percent is None else int(percent), epoch,
                                           mode="highlight" if self.dry else "act", gate=gate,
                                           bill=bill, settle_mode=sm, delta=delta,
                                           cid_read_gen=rgen, cid_window=win, fallback_label=fb,
                                           **_kw_terminal(self.engine.set_slider, term))
        if res.reason.startswith("cancelled"):
            raise StaleEpoch(res.reason)
        return self._step_outcome(res, res.ok and not self.dry)
