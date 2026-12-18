"""DesktopEngine: the async facade Slice 2 plugs into.

* Voice (Slice 2) is just an ``Intent`` producer: ``await engine.step(Intent(text, engine.epoch.current))`` and
  ``engine.cancel(reason)`` on barge-in.
* The HUD (Slice 2) is just an ``EventBus`` subscriber (in-process, or over ``control.sock``): ``state``,
  ``target`` (published between decide and act, so the highlight leads the click), ``step_done``, ``cancelled``,
  ``takeover``.
* ``mode="highlight"`` (teaching / visual pointing) and ``mode="dry_run"`` stop after publishing the target.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import re
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from PIL import Image

from ..a11y.reader import TYPE_FIELD_ROLES, VALUE_ROLES, A11yReader, ReadResult, prune
from ..actuate.actuator import TERMINAL_CLASSES, Actuator, DragAction, DragPath, GuardFailed, Paused
from ..actuate.backends.base import InputBackend
from ..actuate.clipboard import Clipboard
from ..actuate.takeover import TakeoverWatch
from ..brain.fastlane import cid_label_matches, direct_click_enabled, match_unique_exact_candidate
from ..brain.plan import parse_cid_target
from ..brain.region import has_distinct_rel, parse_region_target, project_region_point, region_cache_key
from ..capture.auto import AutoSource
from ..capture.grim import NO_OVERLAY, OverlayHook, luma_sigs_changed, passthrough_overlay, suppress_overlay
from ..capture.redact import FrameRedactor
from ..hypr.events import EventStream
from ..hypr.geometry import Layout
from ..hypr.ipc import HyprIPC
from ..hypr.layers import Layer, match_layer
from ..models.deciders import MIN_CONFIDENCE as DECIDER_MIN_CONFIDENCE, Choice, Decider
from ..models.grounders import Grounder, Grounding
from ..models.http import ProviderError
from ..tier0.router import Tier0Router
from .bus import EngineState, EventBus
from .epoch import EpochClock, StaleEpoch
from .session import Session
from .types import (Action, Activate, Candidate, Click, Client, Drag, FastPath, Frame, GPoint, GRect, Hover, Intent,
                    Key, Monitor, Observation, Scroll, SetValue, StepResult, TypeText, Usage)
from .verify import EFFECT_DESKTOP, EFFECT_NONE, EFFECT_UI, LAUNCH_FAST, desktop_evidence, layout_snapshot
from .warm import WarmCache, _same_client

Mode = Literal["act", "highlight", "dry_run"]
SettleMode = Literal["full", "fast", "focus", "none"]

# Post-action verification budgets (all measured from the moment the input was emitted; none delays the input).
VERIFY_POSTCOND_MS = 700  # an explicit compositor post-condition (focused window / workspace / monitor / gone)
VERIFY_DESKTOP_MS = 700  # a desktop helper with no post-condition: any Hyprland desktop event within this window
LAUNCH_ALIVE_MS = 3000  # a detached launcher still running with nothing on screen yet: "pending", not a failure
OPEN_EXIT_GRACE_MS = 1500  # xdg-open exited 0: its handler had this long to show anything
LAUNCH_EXIT_NO_WINDOW_MS = 4000  # an app launcher exited 0 (forked off): no window by then means it did nothing
BASELINE_MAX_AGE_S = 30.0
SETTLE_SIG_SIZE = (32, 32)  # inter-step settle thumbnail (coarse: "did anything happen yet")
# closed-loop verification thumbnail: 320x320 8-bit area-averaged luma so thin 1-2 px drawing strokes AND small real
# UI effects (checkbox ticks, 6-8 px radio dots, short typed words) register cleanly across 800x600..5120x1440 while
# luma_sigs_changed filters blinking text cursors and small bar clock ticks
VERIFY_SIG_SIZE = (320, 320)
DECIDER_HINT_MIN_CONFIDENCE = 0.85  # decider picks below this never bias Tier-2 vision as hints
ZOOM_SCALE_TRIGGER = 0.6  # pass-1 image/desktop scale below which crop-and-zoom may refine small/uncertain boxes
ZOOM_SENT_MIN_PX = 10.0  # trigger zoom when min(bbox.w, bbox.h) * scale <= this many sent image pixels
ZOOM_CONF_TRIGGER = 0.8  # trigger zoom when pass-1 confidence is below this threshold
ZOOM_MIN_SIDE = 320  # minimum desktop-px zoom crop side
ZOOM_MAX_SIDE = 640  # maximum desktop-px zoom crop side
ZOOM_UPSCALE_BELOW_W = 640  # upscale zoom crop 2x when narrower than this width
ZOOM_QUALITY = 90  # JPEG quality for precision zoom crops (always subsampling=0)
REGION_CACHE_TTL_S = 30.0
_REGION_INVALIDATE_EVENTS = frozenset({
    "openwindow", "closewindow",
    "workspace", "workspacev2", "focusedmon", "movewindow", "movewindowv2",
    "fullscreen", "changefloatingmode", "windowresize",
})
_REGION_KEEP_FAST = frozenset({
    "set_volume", "mute", "app_audio", "mic_mute", "copy_text", "read_clipboard",
    "media", "nightlight", "brightness", "audio_devices", "audio_device", "list_tabs",
})
_ZOOM_KEY_TOKENS = frozenset({
    "+", "=", "equal", "plus", "kp_add", "-", "minus", "kp_subtract", "0", "kp_0",
})


@dataclass(frozen=True)
class _CachedRegion:
    """Same-turn cached region bounding box for within-region relative targeting (canvas, diagram, map, ...)."""

    bbox: GRect
    label: str
    tier: Literal["tier1", "tier2"]
    confidence: float | None
    ts: float
    client_cls: str = ""


@dataclass
class UiBaseline:
    """A pre-action content signature of one window state, in up to two independent channels: the AT-SPI tree hash
    and a 64x64 luma thumbnail of ``vis_rect`` (None: the window rect). ``key`` = (address, title, geometry)."""

    key: tuple[str, str, tuple[int, int, int, int]]
    a11y: str = ""
    vis: str = ""
    vis_rect: GRect | None = None
    seq: int = 0
    ts: float = 0.0

_SCROLL_REGION_RE = re.compile(
    r"\b(sidebar|side bar|pane|panel|area|section|column|list|feed|chat|thread|threads|messages|"
    r"editor|drawer|timeline|transcript|code|preview|viewport|content|body|left|right|middle|center|main)\b",
    re.I,
)
_SENSITIVE_FIELD_RE = re.compile(
    r"\b(password|passwd|passphrase|passcode|pin|secret|token|api[-_ ]?key|cvv|ssn|credit[-_ ]?card|"
    r"vault|2fa|otp|mfa|security[-_ ]?code|master[-_ ]?key)\b",
    re.I,
)


class Bill(Protocol):
    """Where a step's paid model calls report what they cost, when each really finishes (``brain.spend.Tab``)."""

    def begin(self) -> None: ...
    def done(self, usd: float | None) -> None: ...


def _rect_union(a: GRect, b: GRect) -> GRect:
    x0, y0 = min(a.x, b.x), min(a.y, b.y)
    x1, y1 = max(a.x2, b.x2), max(a.y2, b.y2)
    return GRect(x0, y0, x1 - x0, y1 - y0)


def _parse_pct_text(val: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", val or "")
    if m:
        return max(0.0, min(100.0, float(m.group(1))))
    return None


def _serialize_action(action: Action, *, sensitive: bool = False, redact_typed: bool = False) -> dict[str, Any]:
    if isinstance(action, Click):
        return {
            "kind": "click", "point": [action.point.x, action.point.y], "button": action.button,
            "count": action.count, "modifiers": list(action.modifiers), "target_client": action.target_client,
            "target_rect": action.target_rect.as_list() if action.target_rect else None,
            "summary": ("+".join(action.modifiers) + "+" if action.modifiers else "")
            + f"({action.point.x},{action.point.y}) {action.button}" + (f" x{action.count}" if action.count > 1 else ""),
        }
    if isinstance(action, Hover):
        return {
            "kind": "hover", "point": [action.point.x, action.point.y], "target_client": action.target_client,
            "target_rect": action.target_rect.as_list() if action.target_rect else None,
            "summary": f"hover ({action.point.x},{action.point.y})",
        }
    if isinstance(action, Drag):
        wps = tuple(getattr(action, "waypoints", ()) or ())
        mods = tuple(getattr(action, "modifiers", ()) or ())
        mod_pfx = "+".join(mods) + "+" if mods else ""
        out_d: dict[str, Any] = {
            "kind": "drag", "start": [action.start.x, action.start.y], "end": [action.end.x, action.end.y],
            "button": action.button, "steps": action.steps, "target_client": action.target_client,
            "summary": (
                f"{mod_pfx}drag path({len(wps)} pts) ({action.start.x},{action.start.y})->({action.end.x},{action.end.y}) {action.button}"
                if len(wps) > 2 else
                f"{mod_pfx}drag ({action.start.x},{action.start.y})->({action.end.x},{action.end.y}) {action.button}"
            ),
        }
        if action.end_client and action.end_client != action.target_client:
            out_d["end_client"] = action.end_client
        if mods:
            out_d["modifiers"] = list(mods)
        if len(wps) > 2:
            out_d["waypoints"] = [[p.x, p.y] for p in wps]
        return out_d
    if isinstance(action, Activate):
        return {"kind": "activate", "candidate_id": action.candidate_id, "action_name": action.action_name,
                "summary": f"cand#{action.candidate_id} {action.action_name}".strip()}
    if isinstance(action, SetValue):
        return {"kind": "set_value", "candidate_id": action.candidate_id, "percent": action.percent,
                "summary": f"cand#{action.candidate_id} {round(action.percent)}%"}
    if isinstance(action, Scroll):
        return {"kind": "scroll", "point": [action.point.x, action.point.y], "dy": action.dy, "dx": action.dx,
                "summary": f"dy={action.dy} dx={action.dx} @({action.point.x},{action.point.y})"}
    if isinstance(action, Key):
        return {"kind": "key", "chord": list(action.chord), "repeat": action.repeat, "hold_ms": action.hold_ms,
                "summary": "+".join(action.chord) + (f" x{action.repeat}" if action.repeat > 1 else "")
                + (f" hold {action.hold_ms}ms" if action.hold_ms else "")}
    if isinstance(action, TypeText):
        if sensitive or redact_typed:
            return {"kind": "type", "text": "[REDACTED]", "mode": action.mode, "len": len(action.text),
                    "summary": f"{action.mode} [REDACTED]", "sensitive": sensitive, "redacted": True}
        return {"kind": "type", "text": action.text, "mode": action.mode, "len": len(action.text),
                "summary": f"{action.mode} {action.text[:30]!r}"}
    if isinstance(action, FastPath):
        return {"kind": "fast", "name": action.name, "args": action.args, "summary": f"{action.name} {action.args}"}
    return {"kind": type(action).__name__, "summary": repr(action)}


def _cand_point_ok(cand: Candidate, client: Client, popup_bounds: GRect | None) -> bool:
    """A candidate rect is a usable pointer target: the reader trusts its geometry (not an open Wayland popup's
    guessed position), positive size, and its center inside the target window or the observed popup (the same region
    the actuator's click guard allows)."""
    r = cand.rect
    if not getattr(cand, "pointer_ok", True) or r is None or r.w <= 0 or r.h <= 0:
        return False
    c = r.center
    return client.rect.contains(c) or (popup_bounds is not None and popup_bounds.contains(c))


def _not_found(res: StepResult) -> str:
    if res.timings.get("low_confidence") and res.confidence is not None:
        return f"target not found (low confidence {res.confidence:.2f})"
    return "target not found"


class DesktopEngine:
    # Where the engine settles after an action / cancel / resume. The voice daemon sets its own (muted / listening,
    # or "acting" while a multi-step plan is still running, so the HUD never flickers between steps).
    rest_fn: Callable[[], EngineState] | None = None
    recorder: Any = None
    warm: WarmCache | None = None
    redactor: FrameRedactor | None = None
    _refs_pinned: int = 0
    _popup_hint: tuple[str, GPoint, float] | None = None
    _state_turn_token: int = 0
    _confirm_suspended: bool = False
    _text_field_sensitive: bool = False
    _settled_rr: tuple[Client, Any, float] | None = None
    # (epoch, window address, instruction) -> (read_gen, candidates, decider choice, candidates sidecar ref) from
    # ``pre_resolve_step1``
    _pre_resolved: dict[tuple[int, str, str], tuple[int, list[Candidate], Any, str | None]] | None = None
    # same-turn grounded region bbox cache: (epoch, window address, rect tuple, canonical region key) -> _CachedRegion
    _region_cache: dict[tuple[int, str, tuple[int, int, int, int], str], _CachedRegion] | None = None
    # closed-loop verification bookkeeping: input count, when the last input was emitted, the pre-action content
    # baseline (window address, read_gen-free signature, AT-SPI?, input count it was taken at, monotonic time), and
    # the last Tier-0 result (launcher handles + post-condition) so ``verify_effect`` can check it.
    _act_seq: int = 0
    last_act_at: float | None = None
    _baseline: UiBaseline | None = None
    _last_fast: tuple[Any, Any] | None = None
    # bumped by every human takeover / pause: a request queued before it must never run (or unpause) after it;
    # ``pause_listeners`` are called synchronously (possibly on the takeover watcher's thread) on every pause
    pause_gen: int = 0
    pause_listeners: tuple[Callable[[str], None], ...] = ()
    # optional actuation-boundary hold hook (Wave 3 mid-turn steering holds stray pointer/key input cleanly)
    hold_check: Callable[[], Awaitable[None]] | None = None

    def rest_state(self) -> EngineState:
        return self.rest_fn() if self.rest_fn is not None else "idle"

    def __init__(self, session: Session, backend: InputBackend, decider: Decider | None = None,
                 grounder: Grounder | None = None, overlay: OverlayHook = NO_OVERLAY, prefer_semantic: bool = True,
                 decision_cap: int = 150, recorder: Any = None,
                 hold_check: Callable[[], Awaitable[None]] | None = None) -> None:
        self.session = session
        self.ipc = HyprIPC(session)
        self.events = EventStream(session).start()
        self.bus = EventBus()
        self.epoch = EpochClock()
        self.redactor = FrameRedactor(self.ipc, env=session.env)
        self.reader = A11yReader(is_private=self._is_private_client)
        self.capture = AutoSource(session, self.layout, overlay, redactor=self.redactor)  # native screencopy, grim fallback
        self.actuator = Actuator(backend, self.ipc, self.layout, self.epoch, Clipboard(session))
        self.watch = TakeoverWatch(self.ipc, self.actuator, self._on_takeover, self.events, session=session)
        self.tier0 = Tier0Router(session, self.ipc)
        self.decider = decider
        self.grounder = grounder
        self.prefer_semantic = prefer_semantic  # slider SetValue only; clicks are always real pointer input
        self.decision_cap = decision_cap
        self.recorder = recorder
        self.state: EngineState = "idle"
        self._last_obs: Observation | None = None
        # the editable text field the last step focused (live accessible, window address): a following TypeText
        # with mode replace/append prepares its caret/selection over AT-SPI. Any other action forgets it.
        self._text_field: tuple[Any, str] | None = None
        self._text_field_sensitive = False
        self._refs_pinned = 0
        self._popup_hint: tuple[str, GPoint, float] | None = None
        self._state_turn_token = 0
        self._confirm_suspended = False
        self._settled_rr = None
        self._pre_resolved = None
        self._region_cache = {}
        self._act_seq = 0
        self.last_act_at = None
        self._baseline = None
        self._last_fast = None
        self.pause_gen = 0
        self.pause_listeners = ()
        self.hold_check = hold_check
        self.warm = WarmCache(self.ipc, self.reader, busy_fn=lambda: self._refs_pinned > 0 or self.state == "acting")
        self.events.on_event(self.warm.on_hypr_event)
        self.events.on_event(self._on_hypr_event_a11y)
        self.events.on_event(self._on_hypr_event_region_cache)
        self.events.on_reconnect(self._on_events_reconnect)

    def _on_hypr_event_region_cache(self, ev: Any) -> None:
        """Invalidate cached region boxes on window/layout/focus changes, ignoring same-window title updates.

        Hyprland fires ``activewindow`` and ``activewindowv2`` on focused-window title updates (e.g. a dirty ``*``
        suffix after the first canvas stroke) as well as focus changes, so only evict entries whose window address
        (or window class) no longer matches the newly active window.
        """
        name = getattr(ev, "name", "")
        if name in _REGION_INVALIDATE_EVENTS:
            self.clear_region_cache(name)
            return
        if not self._region_cache:
            return
        if name == "activewindowv2":
            addr = str(getattr(ev, "data", "") or "").strip().lower().removeprefix("0x")
            if not addr:
                self.clear_region_cache("activewindowv2:empty")
                return
            stale = [k for k in self._region_cache if k[1].strip().lower().removeprefix("0x") != addr]
            for k in stale:
                self._region_cache.pop(k, None)
            return
        if name == "activewindow":
            raw = str(getattr(ev, "data", "") or "")
            cls = raw.split(",", 1)[0].strip().lower()
            if not cls:
                self.clear_region_cache("activewindow:empty")
                return
            stale = []
            for k, v in self._region_cache.items():
                if not v.client_cls:
                    continue
                c_low = v.client_cls.strip().lower()
                c_leaf = c_low.rsplit(".", 1)[-1]
                if cls != c_low and cls != c_leaf:
                    stale.append(k)
            for k in stale:
                self._region_cache.pop(k, None)

    def clear_region_cache(self, reason: str = "") -> None:
        if self._region_cache:
            self._region_cache.clear()

    def _get_cached_region(self, epoch: int, client: Client | None, base_target: str) -> _CachedRegion | None:
        if not self._region_cache or client is None:
            return None
        rk = region_cache_key(base_target)
        if not rk:
            return None
        r = client.rect
        key = (epoch, client.address, (r.x, r.y, r.w, r.h), rk)
        entry = self._region_cache.get(key)
        if entry is None:
            return None
        if (time.monotonic() - entry.ts) > REGION_CACHE_TTL_S:
            self._region_cache.pop(key, None)
            return None
        return entry

    def _put_cached_region(
        self,
        epoch: int,
        client: Client | None,
        base_target: str,
        bbox: GRect | None,
        label: str,
        tier: Literal["tier1", "tier2"],
        confidence: float | None,
    ) -> None:
        if bbox is None or bbox.w <= 1 or bbox.h <= 1 or client is None:
            return
        rk = region_cache_key(base_target)
        if not rk:
            return
        if self._region_cache is None:
            self._region_cache = {}
        r = client.rect
        key = (epoch, client.address, (r.x, r.y, r.w, r.h), rk)
        self._region_cache[key] = _CachedRegion(bbox, label, tier, confidence, time.monotonic(), client.cls)

    def _on_hypr_event_a11y(self, ev: Any) -> None:
        """Invalidate zero-AT-SPI negative cache on window lifecycle changes so newly started apps never stay locked out."""
        name = getattr(ev, "name", "")
        if name not in ("openwindow", "closewindow"):
            return
        fn = getattr(self.reader, "invalidate_zero_cache", None)
        if not callable(fn):
            return
        raw = str(getattr(ev, "data", "") or "")
        addr = raw.split(",", 1)[0].strip()
        with contextlib.suppress(Exception):
            fn(address=addr or None)

    def _on_events_reconnect(self) -> None:
        self._settled_rr = None
        self._pre_resolved = None
        self.clear_region_cache("hypr_reconnect")
        self._baseline = None  # events were missed while disconnected: nothing cached describes "now"
        if self.warm is not None:
            self.warm.invalidate("hypr_reconnect")
            if self.warm.enabled:
                self.warm.trigger_refresh(immediate=True)
        self._rec("hypr.events_reconnected", reconnects=getattr(self.events, "reconnect_count", 0))

    def _is_sensitive_target(self, cand: Candidate | None, client: Client | None,
                             target_label: str = "", intent_text: str = "") -> bool:
        if cand is not None:
            if "password" in (cand.role or "").lower():
                return True
            if _SENSITIVE_FIELD_RE.search(cand.name or ""):
                return True
        if client is not None and self.redactor is not None and self.redactor.policy.is_private(client):
            return True
        hint = f"{target_label} {intent_text}".strip()
        return bool(hint and _SENSITIVE_FIELD_RE.search(hint))

    def _is_private_client(self, client: Client | None) -> bool:
        red = getattr(self, "redactor", None)
        return bool(client is not None and red is not None and red.policy.is_private(client))

    def _rec(self, kind: str, **data: Any) -> None:
        if self.recorder is not None:
            self.recorder.record(kind, **data)

    def _persist_candidates(self, obs: Observation, instruction: str, site: str) -> str | None:
        """Hand the full candidate list of a Tier-1 decider call to the flight recorder's sidecar writer (enqueue
        only: conversion + disk I/O run on its writer thread). Returns the session-relative sidecar path or None."""
        rec = getattr(self, "recorder", None)
        save = getattr(rec, "save_candidates", None) if rec is not None else None
        if save is None or obs.client is None:
            return None
        try:
            private = self._is_private_client(obs.client)
            return save(obs.candidates, tag=site, instruction=instruction,
                        model=self.decider.spec.id if self.decider is not None else "",
                        app=obs.client.cls, window=obs.client.rect, private=private, epoch=obs.epoch)
        except Exception:  # noqa: BLE001 - recording never breaks a step
            return None

    def _decider_floor(self) -> float:
        return float(getattr(self.decider, "min_confidence", DECIDER_MIN_CONFIDENCE))

    def _apply_decider_floor(self, choice: Any) -> Any:
        """Reject low-confidence Tier-1 decider guesses as NONE so they neither misfire nor bias Tier-2 vision."""
        floor = self._decider_floor()
        cid = getattr(choice, "id", None)
        conf = float(getattr(choice, "confidence", 0.0) or 0.0)
        if cid is not None and conf < floor:
            raw_rank = getattr(choice, "ranking", ()) or ()
            rank_list = list(raw_rank) if not isinstance(raw_rank, str) else []
            return Choice(
                None, conf, rank_list,
                getattr(choice, "usage", None) or Usage(),
                refused=getattr(choice, "refused", "") or f"low_confidence {conf:.2f} < {floor:.2f}",
            )
        return choice

    @staticmethod
    def _ground_hint(
        cand: Candidate | None,
        *,
        from_direct: bool,
        confidence: float,
        obs: Observation,
        fallback: str = "",
    ) -> str:
        """Choose whether to pass a candidate description as a hint to Tier-2 vision.

        Direct verified matches (``#cid`` / unique exact match) pass through cleanly. Decider picks are NEVER passed
        as hints when AT-SPI geometry is broken/untrusted (GTK4 apps like Pinta), when the candidate is unlabeled, or
        when decider confidence is below ``DECIDER_HINT_MIN_CONFIDENCE``.
        """
        if cand is None or not (cand.name or "").strip():
            return fallback
        if from_direct:
            return cand.describe()
        if not obs.geom_ok or confidence < DECIDER_HINT_MIN_CONFIDENCE:
            return fallback
        return cand.describe()

    async def _choose_tier1(self, bill: Bill | None, clean_text: str, obs: Observation,
                            site: str, *, allow_fallback: bool = True) -> tuple[Any, str | None]:
        """One paid Tier-1 decider call over ``obs.candidates``; the exact list it saw is persisted as a sidecar.

        Retries once on transient retryable ``ProviderError``, enforces the decider confidence floor, and falls back
        cleanly to Tier-2 vision (``Choice(None, 0.0)``) when ``allow_fallback`` and a grounder is configured.
        """
        assert self.decider is not None and obs.client is not None
        ref = self._persist_candidates(obs, clean_text, site)
        last_err: ProviderError | None = None
        for attempt in range(2):
            try:
                choice = await self._paid(bill, self.decider.choose, clean_text, obs.candidates, obs.client.rect,
                                          obs.client.cls)
                return self._apply_decider_floor(choice), ref
            except ProviderError as e:
                if not e.retryable:
                    raise
                last_err = e
                self.epoch.check(obs.epoch)
                if attempt == 0:
                    self._rec("engine.decide_retry", epoch=obs.epoch, site=site,
                              model=self.decider.spec.id, error=str(e), error_kind=e.kind, status=e.status)
                    continue
        assert last_err is not None
        if allow_fallback and self.grounder is not None:
            self._rec("engine.decide_fallback", epoch=obs.epoch, site=site,
                      model=self.decider.spec.id, error=str(last_err), error_kind=last_err.kind,
                      status=last_err.status)
            return Choice(None, 0.0), ref
        raise last_err

    # ── state / control plane ──
    def layout(self) -> Layout:
        return Layout(tuple(self.ipc.monitors()))

    def begin_turn(self) -> int:
        """Start continuous human-takeover watching for an active multi-step turn (thinking + grounding + acting)."""
        watch = getattr(self, "watch", None)
        actuator = getattr(self, "actuator", None)
        if watch is not None and hasattr(watch, "begin_turn") and not (actuator is not None and actuator.paused):
            tok = watch.begin_turn()
            return int(tok) if isinstance(tok, int) else 1
        return 0

    def end_turn(self, token: int | None = None) -> None:
        """End one continuous-turn watching scope (stale tokens are clean no-ops)."""
        watch = getattr(self, "watch", None)
        if watch is not None and hasattr(watch, "end_turn"):
            if isinstance(watch, TakeoverWatch):
                watch.end_turn(token)
            else:
                watch.end_turn()

    def _force_disarm_watch(self) -> None:
        watch = getattr(self, "watch", None)
        if watch is None:
            return
        if isinstance(watch, TakeoverWatch):
            watch.disarm(force=True)
        else:
            watch.disarm()

    @contextlib.contextmanager
    def turn(self) -> Iterator[None]:
        tok = self.begin_turn()
        try:
            yield
        finally:
            if tok:
                self.end_turn(tok)

    def _release_state_turn(self) -> None:
        tok, self._state_turn_token = self._state_turn_token, 0
        if tok:
            self.end_turn(tok)

    def _set_confirm_suspend(self, suspend: bool) -> None:
        watch = getattr(self, "watch", None)
        if suspend:
            if not self._confirm_suspended:
                self._confirm_suspended = True
                if watch is not None and hasattr(watch, "suspend"):
                    watch.suspend()
        else:
            if self._confirm_suspended:
                self._confirm_suspended = False
                if watch is not None and hasattr(watch, "unsuspend"):
                    watch.unsuspend()

    def set_state(self, s: EngineState) -> None:
        if s != self.state:
            prev = self.state
            self.state = s
            self.bus.emit("state", state=s)
            self._rec("engine.state", state=s, prev_state=prev)
            if s == "confirm":
                # Never trip a hard takeover pause while waiting for the user to confirm, hit the decline hotkey,
                # or click the HUD Stop button.
                self._release_state_turn()
                self._set_confirm_suspend(True)
            elif s in ("thinking", "acting"):
                self._set_confirm_suspend(False)
                actuator = getattr(self, "actuator", None)
                if not self._state_turn_token and not (actuator is not None and actuator.paused):
                    self._state_turn_token = self.begin_turn()
            elif s in ("idle", "listening", "muted", "paused_by_human"):
                self._release_state_turn()
                self._set_confirm_suspend(False)

    def cancel(self, reason: str = "cancel") -> int:
        self._settled_rr = None
        self._pre_resolved = None
        self.clear_region_cache("cancel")
        self._baseline = None
        e = self.epoch.bump(reason)
        released = self.actuator.all_keys_up()
        self.bus.emit("cancelled", epoch=e, reason=reason, released=released)
        self._rec("engine.cancelled", epoch=e, reason=reason, released=released)
        if self.state in ("acting", "thinking", "confirm"):
            self.set_state(self.rest_state())
        return e

    def panic(self) -> int:
        e = self.cancel("panic")
        self.pause("panic")
        return e

    def add_pause_listener(self, fn: Callable[[str], None]) -> None:
        self.pause_listeners = (*self.pause_listeners, fn)

    def _paused_by(self, reason: str) -> None:
        """Every pause (``ctl pause`` / panic / human takeover): newer pause generation, no stale baseline, and the
        listeners (the daemon drops requests queued before it) are told synchronously."""
        self.pause_gen += 1
        self.clear_region_cache("pause")
        self._baseline = None
        for fn in list(getattr(self, "pause_listeners", None) or ()):
            with contextlib.suppress(Exception):
                fn(reason)

    def pause(self, reason: str = "paused") -> None:
        self.actuator.pause()
        self._paused_by(reason)
        self._state_turn_token = 0
        self._confirm_suspended = False
        self._force_disarm_watch()
        self.set_state("paused_by_human")

    def resume(self) -> None:
        self.actuator.resume()
        self.clear_region_cache("resume")
        self._baseline = None  # the user's own input meanwhile changed the screen
        self._state_turn_token = 0
        self._confirm_suspended = False
        if hasattr(self.watch, "on_resume"):
            self.watch.on_resume()
        self.set_state(self.rest_state())

    def _on_takeover(self, reason: str) -> None:
        # stop input first, announce last: a failing subscriber must never leave the engine un-paused
        e = self.epoch.bump(f"human takeover: {reason}")
        self.actuator.pause()  # also releases every held key
        self._paused_by(f"human takeover: {reason}")
        self._state_turn_token = 0
        self._confirm_suspended = False
        self._force_disarm_watch()
        self.set_state("paused_by_human")
        self.bus.emit("takeover", reason=reason)
        self._rec("engine.takeover", epoch=e, reason=reason)

    def _release_last_fast(self) -> None:
        """Drop the previous Tier-0 result's launcher handles (verified or not: e.g. a mid-chain step that skipped
        verification). Idempotent."""
        last, self._last_fast = self._last_fast, None
        for sp in (getattr(last[1], "spawned", None) or ()) if last is not None else ():
            with contextlib.suppress(Exception):
                sp.close()

    def close(self) -> None:
        self._release_last_fast()
        self._baseline = None
        self._settled_rr = None
        self._pre_resolved = None
        self.clear_region_cache("close")
        if self.warm is not None:
            self.warm.close()
        cb = getattr(self.actuator, "clipboard", None)
        if cb is not None and hasattr(cb, "flush_restore"):
            with contextlib.suppress(Exception):
                cb.flush_restore()
        self.actuator.all_keys_up()
        self.watch.close()
        self.events.stop()
        self.reader.close()
        self.actuator.backend.close()
        if hasattr(self.capture, "close"):
            self.capture.close()

    # ── perception ──
    def get_settled_rr(self, client: Client, max_age_s: float = 1.5) -> Any:
        """Return a verified post-action AT-SPI settle ``ReadResult`` if still fresh and valid for ``client``."""
        entry = self._settled_rr
        if entry is None:
            return None
        s_client, rr, ts = entry
        if (time.monotonic() - ts) > max_age_s or not _same_client(s_client, client):
            self._settled_rr = None
            return None
        rr_gen = getattr(rr, "read_gen", -1)
        cur_gen = getattr(self.reader, "read_gen", None)
        if rr_gen < 0 or (cur_gen is not None and rr_gen > 0 and int(cur_gen) != int(rr_gen)):
            self._settled_rr = None
            return None
        return rr

    async def observe(self, client: Client | None = None, with_frame: bool = False, max_side: int = 1280,
                      instruction: str = "") -> Observation:
        t0 = time.perf_counter()
        epoch = self.epoch.current
        if client is None:
            client = self.ipc.active_client()
        t1 = time.perf_counter()
        timings: dict[str, float] = {"hypr_ms": (t1 - t0) * 1000}
        if client is None:
            return Observation(epoch, None, [], "", None, timings)
        private = self._is_private_client(client)
        if private:
            rr = ReadResult([], 0, "", 0.0, 0, read_gen=-1)
            timings["a11y_ms"] = 0.0
            timings["wake_rounds"] = 0
            timings["cache_hit"] = 0.0
        else:
            settled_rr = self.get_settled_rr(client)
            if settled_rr is not None:
                rr = settled_rr
                timings["a11y_ms"] = 0.0
                timings["wake_rounds"] = 0
                timings["cache_hit"] = 1.0
                timings["settled_reuse"] = 1.0
            else:
                hit = await self.warm.get_async(client) if self.warm is not None else None
                if hit is not None:
                    rr, age_s = hit
                    timings["a11y_ms"] = 0.0
                    timings["wake_rounds"] = 0
                    timings["cache_hit"] = 1.0
                    timings["cache_age_ms"] = age_s * 1000
                else:
                    rr = await asyncio.to_thread(self.reader.read, client)
                    timings["a11y_ms"] = rr.walk_ms
                    timings["wake_rounds"] = rr.wake_rounds
                    timings["cache_hit"] = 0.0
        cap = self.decision_cap
        if self.decider is not None:
            cap = min(cap, self.decider.spec.max_choices - 1)
        cands = [] if private else prune(rr.candidates, instruction, cap)
        frame = None
        if with_frame:
            frame = await self.capture.capture(client.rect, max_side)
            timings["capture_ms"] = frame.captured_ms
            timings["encode_ms"] = frame.encode_ms
        rgen = getattr(rr, "read_gen", 0)
        obs_rgen = -1 if private else (int(rgen) if rgen > 0 else int(getattr(self.reader, "read_gen", -1)))
        popup_rect = None if private else getattr(rr, "popup_rect", None)
        obs = Observation(epoch, client, cands, rr.screen_hash, frame, timings, rr.total_nodes, rr.geom_ok,
                          obs_rgen, popup_rect=popup_rect, all_candidates=[] if private else list(rr.candidates))
        self._last_obs = obs
        self._rec(
            "engine.observe", epoch=epoch,
            client={"address": client.address, "cls": client.cls, "title": client.title[:90],
                    "workspace": client.workspace, "rect": client.rect.as_list()},
            total_nodes=rr.total_nodes, candidates_count=len(cands), geom_ok=rr.geom_ok,
            a11y_ms=round(timings["a11y_ms"], 1), hypr_ms=round(timings["hypr_ms"], 1),
            wake_rounds=timings["wake_rounds"], cache_hit=bool(timings["cache_hit"]),
            cache_age_ms=round(timings.get("cache_age_ms", 0.0), 1),
            screen_hash=rr.screen_hash[:32],
            candidates_summary=[
                {"id": c.id, "role": c.role, "name": ("[REDACTED]" if private else c.name[:50]),
                 "rect": c.rect.as_list()}
                for c in cands[:15]
            ],
        )
        return obs

    def _layer_for(self, text: str) -> Layer | None:
        """The Wayland layer surface (launcher, bar popup, notification, dock) a click target refers to, if any."""
        if not hasattr(self.ipc, "layers"):
            return None
        try:
            layers = self.ipc.layers()
            if not layers:
                return None
            mons = self.ipc.monitors()
            cur = self.ipc.cursor() if hasattr(self.ipc, "cursor") else None
        except Exception:  # noqa: BLE001 - no layer info: the target is in the active window as before
            return None
        return match_layer(text, layers, mons, cur)

    def _layer_observation(self, layer: Layer, epoch: int) -> Observation:
        """A layer surface observed as a pseudo-client: no AT-SPI candidates (one Quickshell process serves the bar,
        dock and notifications, so its tree can't be scoped to one surface), Tier 2 vision inside the layer's bounds,
        and the actuator guards the click against the layer (mapped at the same rect) instead of a window."""
        c = Client(layer.address, layer.pid, f"layer:{layer.namespace}", layer.namespace, layer.rect, "", -1,
                   False, 0)
        self._rec("engine.layer", epoch=epoch, namespace=layer.namespace, address=layer.address,
                  rect=layer.rect.as_list(), level=layer.level, monitor=layer.monitor)
        obs = Observation(epoch, c, [], "", None, {"hypr_ms": 0.0}, 0, False, -1)
        self._last_obs = obs
        return obs

    def _capture_rect_for(self, obs: Observation) -> GRect:
        assert obs.client is not None
        rect = obs.client.rect
        if obs.popup_rect is not None:
            rect = _rect_union(rect, obs.popup_rect)
        hint = self._popup_hint
        if hint is not None:
            addr, pt, ts = hint
            if addr == obs.client.address and (time.monotonic() - ts) <= 8.0:
                rect = _rect_union(rect, GRect(pt.x - 420, pt.y - 420, 840, 840))
            elif (time.monotonic() - ts) > 8.0:
                self._popup_hint = None
        return rect

    def _popup_bounds_for(self, obs: Observation) -> GRect | None:
        """Exact observed AT-SPI popup rect allowed outside ``client.rect``.

        Never returns a bounding hull with ``client.rect`` and never widens the click guard using the speculative
        ``_popup_hint`` screenshot margin, so clicks can never land inside an unrelated neighboring tiled window.
        """
        if obs.client is None:
            return None
        return obs.popup_rect

    def _overlay(self) -> OverlayHook:
        return getattr(getattr(self, "capture", None), "overlay", None) or NO_OVERLAY

    async def _sig(self, client: Client | None, use_a11y: bool, capture_rect: GRect | None = None,
                   size: tuple[int, int] = SETTLE_SIG_SIZE) -> str:
        """Pre-action content signature. A vision signature is captured with PopOff's own HUD hidden (rect-aware):
        the target ring published just before the action must never pollute the before/after comparison."""
        if use_a11y:
            return await asyncio.to_thread(self._content_sig, client, True, capture_rect)
        rect = capture_rect or (client.rect if client is not None else None)
        async with suppress_overlay(self._overlay(), rect):
            return await asyncio.to_thread(self._content_sig, client, False, capture_rect, size)

    def _rect_luma_sig(self, rect: GRect, size: tuple[int, int] = SETTLE_SIG_SIZE) -> str:
        if hasattr(self.capture, "luma_sig_sync"):
            if size == SETTLE_SIG_SIZE:
                return str(self.capture.luma_sig_sync(rect))
            return str(self.capture.luma_sig_sync(rect, size))
        f = self.capture.capture_sync(rect, max(96, 3 * size[0]))
        im = Image.open(io.BytesIO(f.jpeg)).convert("L").resize(size, Image.Resampling.BOX)
        return im.tobytes().hex()

    def _content_sig(self, client: Client | None, use_a11y: bool, capture_rect: GRect | None = None,
                     size: tuple[int, int] = SETTLE_SIG_SIZE) -> str:
        if client is None:
            return ""
        if use_a11y:
            if self._is_private_client(client):
                return ""
            return self.reader.read(client, wake=False).screen_hash
        rect = capture_rect or client.rect
        return self._rect_luma_sig(rect, size)

    async def capture_content_sig(
        self,
        client: Client | None = None,
        *,
        rect: GRect | None = None,
        size: tuple[int, int] = VERIFY_SIG_SIZE,
    ) -> tuple[str, GRect | None]:
        """Capture a HUD-suppressed 8-bit luma visual signature for ``client`` (or ``rect``) using the fast
        ``luma_sig_sync`` path so ``wait_for`` can detect pixel changes in zero-AT-SPI apps (terminals/games).
        Returns ``(sig_hex, captured_rect)``, or ``("", None)`` if unavailable."""
        if client is None and rect is None:
            with contextlib.suppress(Exception):
                client = self.ipc.active_client()
        eff_rect = rect or (client.rect if client is not None else None)
        if eff_rect is None:
            return "", None
        try:
            if client is not None:
                sig = await self._sig(client, False, capture_rect=eff_rect, size=size)
            else:
                async with suppress_overlay(self._overlay(), eff_rect):
                    sig = await asyncio.to_thread(self._rect_luma_sig, eff_rect, size)
        except Exception:  # noqa: BLE001 - window closed / off-monitor / capture unavailable
            return "", None
        return sig, eff_rect

    @staticmethod
    def content_changed(
        sig_a: str,
        sig_b: str,
        rect: GRect | None = None,
        *,
        size: tuple[int, int] = VERIFY_SIG_SIZE,
    ) -> bool:
        """True when two visual signatures from ``capture_content_sig`` differ by a real visual change."""
        return luma_sigs_changed(sig_a, sig_b, rect=rect, size=size)

    @staticmethod
    def _sigs_changed(
        pre: str,
        post: str,
        *,
        use_a11y: bool,
        rect: GRect | None,
        sig_size: tuple[int, int],
    ) -> bool:
        if use_a11y:
            return pre != post
        return luma_sigs_changed(pre, post, rect=rect, size=sig_size)

    def _a11y_sig_and_read(self, client: Client) -> tuple[str, Any]:
        rr = self.reader.read(client, wake=False)
        return rr.screen_hash, rr

    def _wait_quiet(self, quiet_ms: float, max_ms: float, since: float | None,
                    *, target: str | None = None) -> tuple[float, bool]:
        """Invoke ``events.wait_quiet`` with optional ``target`` filter (compatible with minimal test fakes)."""
        wq = self.events.wait_quiet
        if target:
            try:
                return wq(quiet_ms, max_ms, since, target=target)
            except TypeError:
                pass
        return wq(quiet_ms, max_ms, since)

    async def settle(self, client: Client | None, pre_sig: str, use_a11y: bool, since: float,
                     max_ms: float = 800, capture_rect: GRect | None = None,
                     sig_size: tuple[int, int] = SETTLE_SIG_SIZE, min_ms: float = 250,
                     *, skip_a11y_on_events: bool = False) -> tuple[float, str]:
        """Wait for the UI to settle after an action. Many clicks emit no socket2 event, so 'quiet' alone is not
        trusted: we also require the content signature to change from ``pre_sig``, or two equal post-reads.
        When ``use_a11y=True``, caches the verified final ``ReadResult`` so the next step/round skips a redundant walk.
        Desktop events count as evidence only when structural (a window opened / closed / got focus...) or when they
        come from ``client`` itself: another window retitling in the background is not this action's doing.
        When ``skip_a11y_on_events=True`` (terminal ``done=True`` step) and positive desktop events already confirmed
        the change, return immediately without blocking on a synchronous AT-SPI re-walk and trigger ``WarmCache``
        asynchronously instead.
        Returns ``timeout`` only when the content never moved away from ``pre_sig`` (or could not be read at all).
        """
        t0 = time.perf_counter()
        target = client.address if client is not None else None
        await asyncio.to_thread(self._wait_quiet, 60, min(max_ms, 250), since, target=target)
        prev = None
        last_sig = ""
        last_rr: Any = None
        why = "timeout"
        evidence: list[str] = []
        skipped_a11y = False
        rect = capture_rect or (client.rect if client is not None else None)
        # vision polls run with the HUD hidden for the whole loop (one hide/show handshake, rect-aware)
        async with (contextlib.nullcontext() if use_a11y else suppress_overlay(self._overlay(), rect)):
            while (time.perf_counter() - t0) * 1000 < max_ms:
                # a window opened / closed / got focus, or the target retitled: the action visibly did something
                # even when the original window's own content did not change (a link that opened a window, a dialog)
                evidence = self._desktop_events_since(since, target=target)
                if evidence and skip_a11y_on_events:
                    why = "changed"
                    skipped_a11y = True
                    if self.warm is not None and hasattr(self.warm, "trigger_refresh"):
                        self.warm.trigger_refresh(immediate=False)
                    break
                try:
                    if use_a11y and client is not None:
                        sig, last_rr = await asyncio.to_thread(self._a11y_sig_and_read, client)
                    else:
                        sig = await asyncio.to_thread(self._content_sig, client, use_a11y, capture_rect, sig_size)
                    last_sig = sig
                except Exception:  # noqa: BLE001 - window closed by the action, etc.
                    why = "target_gone"
                    last_rr = None
                    break
                if evidence:
                    why = "changed"
                    break
                changed_now = self._sigs_changed(pre_sig, sig, use_a11y=use_a11y, rect=rect, sig_size=sig_size)
                stable = prev is not None and not self._sigs_changed(
                    prev, sig, use_a11y=use_a11y, rect=rect, sig_size=sig_size,
                )
                if changed_now and stable:
                    why = "changed"
                    break
                if stable and (time.perf_counter() - t0) * 1000 > min_ms:
                    why = "no_change"
                    break
                prev = sig
                await asyncio.sleep(0.03)
        if why == "timeout" and last_sig and self._sigs_changed(
            pre_sig, last_sig, use_a11y=use_a11y, rect=rect, sig_size=sig_size,
        ):
            why = "changed"  # still moving after max_ms, away from the pre-action state: something is happening
        if use_a11y and why != "target_gone" and client is not None and last_rr is not None:
            self._settled_rr = (client, last_rr, time.monotonic())
            if self.warm is not None and hasattr(self.warm, "seed"):
                self.warm.seed(client, last_rr)
        ms = (time.perf_counter() - t0) * 1000
        self._rec(
            "engine.settle", settle_ms=round(ms, 1), reason=why, use_a11y=use_a11y,
            pre_sig=pre_sig[:32], post_sig=last_sig[:32],
            changed=(why == "changed") or bool(
                last_sig and self._sigs_changed(pre_sig, last_sig, use_a11y=use_a11y, rect=rect, sig_size=sig_size)
            ),
            desktop_events=evidence[:6] or None,
            skipped_a11y=True if skipped_a11y else None,
        )
        if why != "target_gone" and client is not None and last_sig and (use_a11y or sig_size == VERIFY_SIG_SIZE):
            # the settled state is the next action's pre-action baseline (no extra capture before that input)
            if use_a11y:
                self._store_baseline(client, a11y=last_sig)
            else:
                self._store_baseline(client, vis=last_sig, vis_rect=capture_rect)
        return ms, why

    def _desktop_events_since(self, since: float, *, target: str | None = None,
                              kinds: Any = None) -> list[str]:
        fn = getattr(getattr(self, "events", None), "since", None)
        if not callable(fn):
            return []
        try:
            return desktop_evidence(fn(since), target=target, kinds=kinds)
        except Exception:  # noqa: BLE001 - no event history: content signatures still decide
            return []

    # ── closed-loop verification ──
    @staticmethod
    def _baseline_key(client: Client) -> tuple[str, str, tuple[int, int, int, int]]:
        r = client.rect
        return client.address, client.title, (r.x, r.y, r.w, r.h)

    def _store_baseline(self, client: Client, *, a11y: str = "", vis: str = "", vis_rect: GRect | None = None,
                        seq: int | None = None) -> None:
        """Record a pre-next-action signature channel of ``client`` (merged with the other channel when both describe
        the same window state: same window, title, geometry and input count)."""
        seq = self._act_seq if seq is None else seq
        if seq != self._act_seq:
            return  # an input landed meanwhile: not a pre-action signature any more
        key = self._baseline_key(client)
        b = self._baseline
        if b is not None and b.key == key and b.seq == seq:
            if a11y:
                b.a11y = a11y
            if vis:
                b.vis, b.vis_rect = vis, vis_rect
            b.ts = time.monotonic()
            return
        self._baseline = UiBaseline(key, a11y, vis, vis_rect, seq, time.monotonic())

    def invalidate_baseline(self) -> None:
        self._baseline = None

    def ui_baseline(self, client: Client | None) -> UiBaseline | None:
        """A pre-action content signature of ``client`` that costs nothing now: the verified post-settle AT-SPI read,
        the warm AT-SPI cache, or signatures captured since the last input (by a settle or ``prime_baseline``). Only
        valid for the same window *state* (address, title, geometry) and input count, for ``BASELINE_MAX_AGE_S``."""
        if client is None:
            return None
        a11y = ""
        rr = self.get_settled_rr(client)
        if rr is None and self.warm is not None and hasattr(self.warm, "get"):
            with contextlib.suppress(Exception):
                hit = self.warm.get(client)
                rr = hit[0] if hit is not None else None
        if rr is not None and getattr(rr, "total_nodes", 0) > 0 and getattr(rr, "candidates", None) \
                and getattr(rr, "screen_hash", ""):
            a11y = rr.screen_hash
        key = self._baseline_key(client)
        b = self._baseline
        vis, vis_rect = "", None
        if b is not None and b.key == key and b.seq == self._act_seq \
                and (time.monotonic() - b.ts) <= BASELINE_MAX_AGE_S:
            a11y = a11y or b.a11y
            vis, vis_rect = b.vis, b.vis_rect
        if not a11y and not vis:
            return None
        return UiBaseline(key, a11y, vis, vis_rect, self._act_seq, time.monotonic())

    async def capture_baseline(self, client: Client | None) -> UiBaseline | None:
        """Capture a vision baseline of ``client`` now (a 64x64 luma thumbnail, HUD hidden). Only used when no free
        baseline exists; ``prime_baseline`` normally takes it while the planner is still thinking."""
        if client is None:
            return None
        seq = self._act_seq
        try:
            sig = await self._sig(client, False, size=VERIFY_SIG_SIZE)
        except Exception:  # noqa: BLE001 - capture unavailable: the action runs unverified on content
            return None
        if not sig or seq != self._act_seq:
            return None  # an input landed meanwhile: this is not a pre-action signature any more
        self._store_baseline(client, vis=sig, seq=seq)
        return self.ui_baseline(client)

    async def prime_baseline(self) -> None:
        """Best-effort pre-action baseline of the active window, run concurrently with planning (never on the
        action's critical path): a non-committing AT-SPI read (no HUD involvement at all) *and* a vision thumbnail.
        Both, because AT-SPI is blind to much of what input changes (long text values, secret fields, formatting,
        selection, canvas / media / prose content): "nothing changed" needs both channels to agree."""
        try:
            client = self.ipc.active_client()
        except Exception:  # noqa: BLE001
            return
        if client is None:
            return
        have = self.ui_baseline(client)
        seq = self._act_seq
        if have is None or not have.a11y:
            rr: Any = None
            with contextlib.suppress(Exception):
                rr = await asyncio.to_thread(self.reader.read, client, False, commit_if=lambda: False)
            if rr is not None and getattr(rr, "total_nodes", 0) > 0 and getattr(rr, "candidates", None) \
                    and getattr(rr, "screen_hash", ""):
                self._store_baseline(client, a11y=rr.screen_hash, seq=seq)
        if have is None or not have.vis:
            await self.capture_baseline(client)

    async def _pixels_confirm(self, client: Client, since: float, baseline: UiBaseline | None,
                              rect: GRect | None = None) -> str:
        """AT-SPI saw nothing change. Confirm on pixels before calling the action a no-op (``unverified`` when there
        is no vision baseline of the same region: AT-SPI alone can't prove that nothing happened)."""
        if baseline is None or not baseline.vis or (baseline.vis_rect or client.rect) != (rect or client.rect):
            return "unverified"
        _ms, why = await self.settle(client, baseline.vis, False, since, max_ms=500, capture_rect=baseline.vis_rect,
                                     sig_size=VERIFY_SIG_SIZE, min_ms=120)
        return why if why in ("changed", "no_change", "target_gone") else "unverified"

    async def verify_effect(self, action: Action, effect: str, since: float,
                            baseline: UiBaseline | None = None,
                            client: Client | None = None,
                            *, terminal: bool = False) -> tuple[float, str, str]:
        """Did ``action`` (already emitted at ``since``) visibly do anything? Returns ``(ms, reason, failure)``:
        ``changed`` / ``verified`` (post-condition holds) / ``pending`` (a launcher still starting) / ``no_change``
        (it silently did nothing) / ``failed`` (a detached launcher exited non-zero; ``failure`` says why) /
        ``skipped`` (non-visual) / ``unverified`` (no baseline to compare against, or no way to tell).

        In-app input: the AT-SPI hash decides "changed"; "no_change" needs the vision thumbnail to agree."""
        t0 = time.perf_counter()
        if effect == EFFECT_NONE:
            return 0.0, "skipped", ""
        if effect == EFFECT_DESKTOP and isinstance(action, FastPath):
            last = self._last_fast
            fr = last[1] if last is not None and last[0] is action else None
            ms, why, fail = await asyncio.to_thread(self._verify_desktop_sync, action, fr, since)
            self._rec("engine.verify", effect=effect, action=action.name, reason=why, verify_ms=round(ms, 1),
                      failure=fail or None)
            return ms, why, fail
        if baseline is None or client is None:
            # no pre-action signature: desktop events are the only evidence available
            target = client.address if client is not None else None
            ms, _ = await asyncio.to_thread(self._wait_quiet, 60, 250, since, target=target)
            why = "changed" if self._desktop_events_since(since, target=target) else "unverified"
            self._rec("engine.verify", effect=effect, action=type(action).__name__, reason=why,
                      verify_ms=round(ms, 1))
            return ms, why, ""
        channel = "a11y" if baseline.a11y else "vision"
        if baseline.a11y:
            _ms, why = await self.settle(client, baseline.a11y, True, since, skip_a11y_on_events=terminal)
            if why in ("no_change", "timeout"):
                why = await self._pixels_confirm(client, since, baseline, baseline.vis_rect)
                channel = "a11y+vision"
        else:
            _ms, why = await self.settle(client, baseline.vis, False, since, capture_rect=baseline.vis_rect,
                                         sig_size=VERIFY_SIG_SIZE, skip_a11y_on_events=terminal)
        if why == "timeout":
            why = "unverified"  # never read anything different from the pre-action state, nor two stable reads
        self._rec("engine.verify", effect=effect, action=type(action).__name__, reason=why,
                  verify_ms=round((time.perf_counter() - t0) * 1000, 1), channel=channel)
        return (time.perf_counter() - t0) * 1000, why, ""

    def _postcondition(self, expect: dict[str, Any]) -> bool | None:
        """Whether a Tier-0 helper's explicit post-condition holds now (None: it has none / unreadable)."""
        if not expect:
            return None
        ipc = self.ipc
        try:
            if expect.get("satisfied"):
                return True
            if "layout_before" in expect:
                # a changed layout proves it; an unchanged one defers to events (pin / group / special workspace)
                return True if layout_snapshot(ipc.clients()) != expect["layout_before"] else None
            if "active_title_contains" in expect:
                # the window the user is looking at shows it; otherwise the live title / focus events decide (a cached
                # tab title may have changed since it was listed)
                needle = " ".join(str(expect["active_title_contains"]).split()).lower()
                act = ipc.active_client()
                hit = bool(needle) and act is not None and needle in " ".join(act.title.split()).lower()
                return True if hit else None
            if "active" in expect:
                act = ipc.active_client()
                return act is not None and act.address == expect["active"]
            if "gone" in expect:
                return all(c.address != expect["gone"] for c in ipc.clients())
            if "window" in expect:
                c = next((cl for cl in ipc.clients() if cl.address == expect["window"]), None)
                if c is None:
                    return False
                if "workspace_of" in expect:
                    return str(c.workspace) == str(expect["workspace_of"])
                if "window_monitor" in expect:
                    mon = next((m for m in ipc.monitors() if m.name == expect["window_monitor"]), None)
                    return mon is not None and mon.rect.contains(c.rect.center)
                return None
            if "workspace" in expect:
                mons = ipc.monitors()
                foc = next((m for m in mons if m.focused), None)
                if foc is not None and foc.active_workspace:
                    return str(foc.active_workspace) == str(expect["workspace"])
                act = ipc.active_client()
                return act is not None and str(act.workspace) == str(expect["workspace"])
            if "monitor" in expect:
                foc = next((m for m in ipc.monitors() if m.focused), None)
                return foc is not None and foc.name == expect["monitor"]
        except Exception:  # noqa: BLE001 - compositor unreadable: fall back to events
            return None
        return None

    def _verify_desktop_sync(self, action: FastPath, fr: Any, since: float) -> tuple[float, str, str]:
        """Worker-thread loop for desktop helpers: launcher exit status, explicit post-condition, desktop events."""
        t_start = time.monotonic()
        spawned = list(getattr(fr, "spawned", None) or ())
        expect = dict(getattr(fr, "expect", None) or {})
        what = getattr(fr, "what", "") or action.name.replace("_", " ")
        launcher = action.name in LAUNCH_FAST and bool(spawned)
        events_ok = bool(getattr(self.events, "connected", True))
        exited_at: float | None = None
        why, fail = "no_change", ""
        kinds = expect.pop("evidence", None)

        def _evidence() -> list[str]:
            target = None
            if "active_title_contains" in expect:  # a tab switch shows in the window the user is looking at
                with contextlib.suppress(Exception):
                    act = self.ipc.active_client()
                    target = act.address if act is not None else None
            return self._desktop_events_since(since, target=target, kinds=kinds)

        try:
            while True:
                if self.epoch.current != action.epoch:  # cancelled (stop word / mute / takeover): stop watching
                    return (time.monotonic() - t_start) * 1000, "skipped", ""
                now = time.monotonic()
                el_ms = (now - since) * 1000
                for sp in spawned:  # an early non-zero exit is a hard failure, whatever else happened
                    rc = sp.poll()
                    if rc is not None and rc != 0:
                        err = sp.stderr_head()
                        fail = f"Couldn't {what}: {sp.name} exited {rc}" + (f" ({err})" if err else "")
                        return (now - t_start) * 1000, "failed", fail
                post = self._postcondition(expect)
                if post:
                    why = "verified"
                    break
                if post is None and _evidence():
                    why = "changed"
                    break
                if launcher:
                    codes = [sp.poll() for sp in spawned]
                    if all(rc is not None for rc in codes):
                        exited_at = exited_at or now
                        limit = OPEN_EXIT_GRACE_MS if action.name != "launch_app" else 0.0
                        if (now - exited_at) * 1000 >= limit and (
                                action.name != "launch_app" or el_ms >= LAUNCH_EXIT_NO_WINDOW_MS):
                            why = "no_change" if events_ok else "unverified"
                            break
                    elif el_ms >= LAUNCH_ALIVE_MS:
                        why = "pending"  # still starting (a cold app, a browser running in the foreground)
                        break
                elif el_ms >= (VERIFY_POSTCOND_MS if post is not None else VERIFY_DESKTOP_MS):
                    why = "no_change" if (post is not None or events_ok) else "unverified"
                    break
                time.sleep(0.03)
            if why in ("verified", "changed"):
                # let trailing focus / title events land now, so they never count as the *next* action's evidence
                self.events.wait_quiet(40, 250, None)
            if why == "no_change":
                fail = f"{what[:1].upper() + what[1:]} didn't change anything on screen"
            return (time.monotonic() - t_start) * 1000, why, fail
        finally:
            for sp in spawned:
                sp.close()

    @staticmethod
    def _pointer_action_rect(action: Action) -> GRect | None:
        """Bounding rect touched by a synthetic pointer action (padded 2 px), or None for non-pointer actions."""
        if isinstance(action, (Click, Hover, Scroll)):
            return GRect(action.point.x - 2, action.point.y - 2, 5, 5)
        if isinstance(action, Drag):
            wps = tuple(getattr(action, "waypoints", ()) or ())
            pts = (action.start, *wps, action.end) if wps else (action.start, action.end)
            x0, x1 = min(p.x for p in pts), max(p.x for p in pts)
            y0, y1 = min(p.y for p in pts), max(p.y for p in pts)
            return GRect(x0 - 2, y0 - 2, (x1 - x0) + 5, (y1 - y0) + 5)
        return None

    async def _run_pointer_action(self, action: Click | Hover | Drag | Scroll, fn: Callable[[], None]) -> None:
        """Emit a synthetic pointer action with PopOff's own HUD/overlay hit regions made pass-through when overlapped."""
        ptr_rect = self._pointer_action_rect(action)
        async with passthrough_overlay(self._overlay(), ptr_rect):
            if getattr(self.watch, "is_active", False) and hasattr(self.watch, "check_now"):
                self.watch.check_now()
            self.epoch.check(action.epoch)
            if self.actuator.paused:
                raise Paused("paused: resume required")
            if hasattr(self.watch, "mark_synthetic"):
                self.watch.mark_synthetic()
            await asyncio.to_thread(fn)

    async def _await_hold_check(self, epoch: int) -> None:
        """Lightweight actuation-boundary hold hook: pause before emitting pointer/key input when mid-turn speech is
        being arbitrated, then re-verify epoch and human-pause state before proceeding."""
        fn = getattr(self, "hold_check", None)
        if fn is None:
            return
        await fn()
        self.epoch.check(epoch)
        if getattr(self, "actuator", None) is not None and self.actuator.paused:
            raise Paused("paused: resume required")

    # ── actuation ──
    async def act(self, action: Action) -> str:
        act_epoch = getattr(action, "epoch", self.epoch.current)
        # Hold right at the actuation boundary before arming or emitting any pointer/key input.
        await self._await_hold_check(act_epoch)
        # Check for human cursor movement synchronously *before* gating/moving so PopOff can never warp the pointer
        # back away from the user's hand even if they moved it 1 ms ago before the poll thread woke up.
        if getattr(self.watch, "is_active", False) and hasattr(self.watch, "check_now"):
            self.watch.check_now()
        # gate *before* arming/announcing: a paused engine (panic / pause / human takeover) runs nothing at all,
        # Tier 0 included, and its paused_by_human state must survive the attempt
        self.epoch.check(act_epoch)
        if self.actuator.paused:
            raise Paused("paused: resume required")
        self._settled_rr = None
        self._pre_resolved = None
        if self.warm is not None:
            self.warm.invalidate("act_pre")
        self.watch.arm()
        # arm() inside an active turn also runs a synchronous check; never proceed if it just tripped takeover.
        self.epoch.check(getattr(action, "epoch", self.epoch.current))
        if self.actuator.paused:
            raise Paused("paused: resume required")
        is_synthetic_input = isinstance(action, (Click, Hover, Drag, Scroll, Key, TypeText))
        if isinstance(action, (FastPath, Activate, SetValue)):
            # these legitimately move focus / switch workspaces (Hyprland warps the cursor on focus changes)
            self.watch.expect_transition()
            if isinstance(action, FastPath) and action.name in LAUNCH_FAST \
                    and hasattr(self.watch, "expect_launch"):
                self.watch.expect_launch()
        elif is_synthetic_input and hasattr(self.watch, "mark_synthetic"):
            self.watch.mark_synthetic()
        self.set_state("acting")
        self._act_seq += 1
        field, self._text_field = self._text_field, None
        field_sensitive, self._text_field_sensitive = self._text_field_sensitive, False
        t_act = time.perf_counter()
        act_epoch = getattr(action, "epoch", self.epoch.current)
        result_str = ""
        act_err = ""
        type_sensitive = False
        try:
            if isinstance(action, Click):
                await self._run_pointer_action(action, lambda: self.actuator.click(action))
                if action.button == "right" and action.target_client:
                    self._popup_hint = (action.target_client, action.point, time.monotonic())
                else:
                    self._popup_hint = None
                result_str = (f"{action.button}_click" if action.button != "left" else
                              {2: "double_click", 3: "triple_click"}.get(action.count, "click"))
                if action.modifiers:
                    result_str = "+".join(action.modifiers) + "+" + result_str
                return result_str
            if isinstance(action, Hover):
                await self._run_pointer_action(action, lambda: self.actuator.hover(action))
                result_str = "hover"
                return result_str
            # Any non-right-click / non-hover action dismisses or supersedes a prior right-click popup hint.
            self._popup_hint = None
            if isinstance(action, Drag):
                await self._run_pointer_action(action, lambda: self.actuator.drag(action))
                mods = tuple(getattr(action, "modifiers", ()) or ())
                result_str = "+".join(mods) + "+drag" if mods else "drag"
                return result_str
            if isinstance(action, Activate):
                self.epoch.check(action.epoch)
                if self.actuator.paused:
                    raise Paused("paused")
                if action.read_gen >= 0:
                    cur_rgen = getattr(self.reader, "read_gen", None)
                    if cur_rgen is not None and int(cur_rgen) != action.read_gen:
                        raise LookupError(f"stale a11y refs (expected gen {action.read_gen}, current {cur_rgen})")
                try:
                    if action.read_gen >= 0 and isinstance(self.reader, A11yReader):
                        result_str = await asyncio.to_thread(
                            self.reader.activate, action.candidate_id, action.action_name, expected_gen=action.read_gen
                        )
                    else:
                        result_str = await asyncio.to_thread(self.reader.activate, action.candidate_id, action.action_name)
                    return result_str
                finally:
                    self.watch.expect_transition()  # focus events from this land after it returns
            if isinstance(action, SetValue):
                self.epoch.check(action.epoch)
                if self.actuator.paused:
                    raise Paused("paused")
                if action.read_gen >= 0:
                    cur_rgen = getattr(self.reader, "read_gen", None)
                    if cur_rgen is not None and int(cur_rgen) != action.read_gen:
                        raise LookupError(f"stale a11y refs (expected gen {action.read_gen}, current {cur_rgen})")
                try:
                    if action.read_gen >= 0 and isinstance(self.reader, A11yReader):
                        result_str = await asyncio.to_thread(
                            self.reader.set_value, action.candidate_id, action.percent, expected_gen=action.read_gen
                        )
                    else:
                        result_str = await asyncio.to_thread(self.reader.set_value, action.candidate_id, action.percent)
                    return result_str
                finally:
                    self.watch.expect_transition()
            if isinstance(action, Scroll):
                self.clear_region_cache("scroll")
                await self._run_pointer_action(action, lambda: self.actuator.scroll(action))
                result_str = "scroll"
                return result_str
            if isinstance(action, Key):
                chord_low = {k.strip().lower() for k in action.chord}
                if ("f11" in chord_low) or (
                    any(m in chord_low for m in ("ctrl", "control", "ctrl_l", "ctrl_r"))
                    and bool(chord_low & _ZOOM_KEY_TOKENS)
                ):
                    self.clear_region_cache("key_zoom")
                await asyncio.to_thread(self.actuator.key, action)
                result_str = "key"
                return result_str
            if isinstance(action, TypeText):
                active = self.ipc.active_client()
                cls = active.cls if active else ""
                type_sensitive = field_sensitive
                if not type_sensitive and active is not None and self.redactor is not None:
                    type_sensitive = self.redactor.policy.is_private(active)
                if not type_sensitive and field is not None and hasattr(field[0], "get_role_name"):
                    with contextlib.suppress(Exception):
                        type_sensitive = "password" in str(field[0].get_role_name()).lower()
                prep = ""
                if action.mode != "insert" and field is not None and active is not None \
                        and active.address == field[1] and cls.lower() not in TERMINAL_CLASSES:
                    prep = await self._prepare_field(field[0], action)
                    await self._await_hold_check(action.epoch)
                how = await asyncio.to_thread(self.actuator.type_text, action, cls)
                result_str = f"{how} ({prep})" if prep else how
                return result_str
            if isinstance(action, FastPath):
                self.epoch.check(action.epoch)
                if action.name not in _REGION_KEEP_FAST:
                    self.clear_region_cache(f"fast:{action.name}")
                try:
                    r = await asyncio.to_thread(self.tier0.run, action)
                    self._release_last_fast()
                    self._last_fast = (action, r)
                finally:
                    self.watch.expect_transition()
                    if action.name in LAUNCH_FAST and hasattr(self.watch, "expect_launch"):
                        self.watch.expect_launch()
                if not r.ok:
                    raise RuntimeError(r.detail)
                result_str = r.detail
                return result_str
            raise TypeError(f"unknown action {action!r}")
        except BaseException as e:
            act_err = f"{type(e).__name__}: {e}"
            raise
        finally:
            if not act_err:
                self.last_act_at = time.monotonic()  # when the input was really emitted (first_action_ms)
            if is_synthetic_input and not self.actuator.paused and hasattr(self.watch, "mark_synthetic"):
                self.watch.mark_synthetic()
            self._settled_rr = None
            self._pre_resolved = None
            if self.warm is not None:
                self.warm.invalidate("act_post")
            redact_typed = bool(getattr(self.recorder, "redact_typed_text", False))
            self._rec(
                "engine.act", epoch=act_epoch,
                action=_serialize_action(action, sensitive=type_sensitive, redact_typed=redact_typed),
                result=result_str, error=act_err or None,
                act_ms=round((time.perf_counter() - t_act) * 1000, 1),
            )
            self.watch.disarm()
            if self.state == "acting":
                self.set_state("paused_by_human" if self.actuator.paused else self.rest_state())

    async def _prepare_field(self, node: Any, action: TypeText) -> str:
        """Make typing replace (select all of the field's text) or append (caret at its end) instead of inserting
        wherever focus left the caret (AT-SPI focus puts it at index 0: "Alex JohnsonSam", "call mom at 6Groceries").
        Selection/caret go over AT-SPI, scoped to that one field (single-line or a multi-line textarea / composer,
        never a terminal); if the toolkit refuses, the field is a known focused editable entry, so Ctrl+A / End
        (Ctrl+End in a multi-line one) only ever touch that field. ``mode="insert"`` is always a no-op."""
        if action.mode not in ("replace", "append"):
            return "skip"
        try:
            r = await asyncio.to_thread(self.reader.prepare_typing, node, action.mode)
        except Exception as e:  # noqa: BLE001 - node gone: type at the caret like before
            return f"prep failed: {type(e).__name__}"
        if r.startswith("failed"):
            chord = ("ctrl", "a") if action.mode == "replace" else \
                (("ctrl", "end") if r == "failed:multi" else ("end",))
            await asyncio.to_thread(self.actuator.key, Key(chord, action.epoch))
            return f"{action.mode} via {'+'.join(chord)}"
        return r

    def plan_for(self, cand: Candidate, client: Client, epoch: int, geom_ok: bool = True,
                 read_gen: int = -1, *, button: Literal["left", "right", "middle"] = "left",
                 count: int = 1, hover_only: bool = False,
                 popup_bounds: GRect | None = None, modifiers: tuple[str, ...] = ()) -> Action | None:
        """AT-SPI is a read-only map of controls and coordinates: every click / hover is *real* pointer input at the
        candidate's on-screen center (never an AT-SPI ``Activate`` / ``do_action`` / ``grab_focus`` widget hook), so
        apps see exactly what a human click produces. ``None`` means: escalate to Tier 2 vision — the toolkit's
        geometry can't be trusted (``geom_ok`` False, e.g. GTK4), or this candidate's rect is missing / invalid / off
        the window (and any open popup) the actuator would allow the click in."""
        if not geom_ok or not _cand_point_ok(cand, client, popup_bounds):
            return None
        if hover_only:
            return Hover(cand.rect.center, epoch, target_client=client.address, target_rect=client.rect,
                         popup_bounds=popup_bounds)
        return Click(cand.rect.center, epoch, button=button, count=count, target_client=client.address,
                     target_rect=client.rect, popup_bounds=popup_bounds, modifiers=modifiers)

    async def _paid(self, bill: Bill | None, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run a paid model call in a thread. With a ``bill`` the call reports its real cost when it finishes, even
        if this step was cancelled meanwhile (the request still completes and is still billed)."""
        if bill is None:
            return await asyncio.to_thread(fn, *args, **kwargs)
        bill.begin()

        def run() -> Any:
            usd: float | None = 0.0
            try:
                r = fn(*args, **kwargs)
                usd = r.usage.usd
                return r
            except BaseException as e:
                u = getattr(e, "usage", None)
                usd = u.usd if u is not None else (None if getattr(e, "billed", False) else 0.0)
                raise
            finally:
                bill.done(usd)

        return await asyncio.to_thread(run)

    @staticmethod
    def _filter_kwargs(fn: Any, **kwargs: Any) -> dict[str, Any]:
        """Keep only keyword arguments accepted by ``fn`` (keeps minimal test fakes compatible)."""
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return {}
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        return {k: v for k, v in kwargs.items() if k in params}

    def _capture_sync_compat(
        self,
        rect: GRect,
        max_side: int,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        fn = self.capture.capture_sync
        extra = self._filter_kwargs(fn, quality=quality, subsampling=subsampling, upscale=upscale)
        return fn(rect, max_side, **extra)

    async def _capture_compat(
        self,
        rect: GRect,
        max_side: int,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        fn = self.capture.capture
        extra = self._filter_kwargs(fn, quality=quality, subsampling=subsampling, upscale=upscale)
        return await fn(rect, max_side, **extra)

    def _locate_grounder_compat(self, text: str, frame: Frame, *, zoomed: bool = False) -> Any:
        assert self.grounder is not None
        fn = self.grounder.locate
        if zoomed and self._filter_kwargs(fn, zoomed=True):
            return fn(text, frame, zoomed=True)
        return fn(text, frame)

    def _zoom_rect_for(self, bbox: GRect, cap_rect: GRect) -> GRect | None:
        """Compute a 320..640 desktop-px zoom crop centered on ``bbox``, clamped to ``cap_rect`` and legal monitor
        layout so precision re-captures never straddle dead zones or leave the active capture region."""
        side = max(ZOOM_MIN_SIDE, min(ZOOM_MAX_SIDE, int(round(8 * max(bbox.w, bbox.h)))))
        zw = min(side, cap_rect.w)
        zh = min(side, cap_rect.h)
        if zw < 16 or zh < 16:
            return None
        cx, cy = bbox.center.x, bbox.center.y
        zx = max(cap_rect.x, min(cap_rect.x2 - zw, cx - zw // 2))
        zy = max(cap_rect.y, min(cap_rect.y2 - zh, cy - zh // 2))
        rect = GRect(zx, zy, zw, zh)
        with contextlib.suppress(Exception):
            layout = self.layout()
            if layout.monitors:
                mon = layout.monitor_at(bbox.center)
                if mon is not None:
                    eff = cap_rect.intersect(mon.rect)
                    if eff is not None and eff.w >= 16 and eff.h >= 16:
                        zw = min(side, eff.w)
                        zh = min(side, eff.h)
                        zx = max(eff.x, min(eff.x2 - zw, cx - zw // 2))
                        zy = max(eff.y, min(eff.y2 - zh, cy - zh // 2))
                        rect = GRect(zx, zy, zw, zh)
                    else:
                        clamped = layout.clamp_to_monitor(rect)
                        if clamped is None:
                            return None
                        rect = clamped
                else:
                    clamped = layout.clamp_to_monitor(rect)
                    if clamped is None:
                        return None
                    rect = clamped
        if rect.w < 16 or rect.h < 16:
            return None
        return rect

    @staticmethod
    def _should_refine_ground(frame: Frame, g: Any, cap_rect: GRect) -> bool:
        """Geometry-triggered crop-and-zoom gate (Blueprint #2A): fires ONLY when the pass-1 frame was appreciably
        downscaled (``s < 0.6``), a coarse box was returned, and either the sent target was tiny (``<= 10`` image px),
        confidence was below ``0.8``, or pass-1 was refused low-confidence with a plausible coarse box."""
        if frame.crop.w <= 0 or frame.img_w <= 0 or max(frame.img_w, frame.img_h) < 128:
            return False
        s = frame.img_w / frame.crop.w
        if s >= ZOOM_SCALE_TRIGGER:
            return False
        bbox = getattr(g, "bbox", None)
        if bbox is None or bbox.w < 2 or bbox.h < 2:
            return False
        if bbox.intersect(cap_rect) is None:
            return False
        if max(bbox.w, bbox.h) > ZOOM_MAX_SIDE:
            return False
        sent_min = min(bbox.w, bbox.h) * s
        small_trigger = sent_min <= ZOOM_SENT_MIN_PX
        conf = getattr(g, "confidence", None)
        low_conf_trigger = bool(g.found and conf is not None and conf < ZOOM_CONF_TRIGGER)
        plausible_refused = (
            not g.found
            and bool(getattr(g, "refused", ""))
            and (bbox.w < cap_rect.w * 0.9 or bbox.h < cap_rect.h * 0.9)
        )
        return small_trigger or low_conf_trigger or plausible_refused

    async def _ground_zoom_rect(
        self,
        text: str,
        zoom_rect: GRect,
        epoch: int,
        res: StepResult,
        bill: Bill | None,
    ) -> tuple[Any, Frame]:
        """Re-capture ``zoom_rect`` at 1:1 native pixels inside its own ``suppress_overlay`` scope (upscaling 2x if
        ``< 640 px`` wide, JPEG quality 90 + ``subsampling=0``) and run one ``zoomed=True`` grounder call."""
        assert self.grounder is not None
        self.epoch.check(epoch)
        upscale = 2.0 if zoom_rect.w < ZOOM_UPSCALE_BELOW_W else 1.0
        zoom_max_side = max(1280, int(round(max(zoom_rect.w, zoom_rect.h) * upscale)))
        t_cap = time.perf_counter()
        if hasattr(self.capture, "capture_sync"):
            async with suppress_overlay(self._overlay(), zoom_rect):
                zoom_frame = await asyncio.to_thread(
                    self._capture_sync_compat, zoom_rect, zoom_max_side,
                    quality=ZOOM_QUALITY, subsampling=0, upscale=upscale,
                )
        else:
            zoom_frame = await self._capture_compat(
                zoom_rect, zoom_max_side,
                quality=ZOOM_QUALITY, subsampling=0, upscale=upscale,
            )
        cap_ms = (time.perf_counter() - t_cap) * 1000
        res.timings["zoom_capture_ms"] = res.timings.get("zoom_capture_ms", 0.0) + cap_ms
        res.timings["capture_ms"] = res.timings.get("capture_ms", 0.0) + cap_ms
        t_g = time.perf_counter()
        try:
            g2 = await self._paid(bill, self._locate_grounder_compat, text, zoom_frame, zoomed=True)
        except ProviderError as e:
            if not e.retryable:
                raise
            self.epoch.check(epoch)
            self._rec("engine.ground_retry", epoch=epoch, model=self.grounder.spec.id,
                      error=str(e), error_kind=e.kind, status=e.status, zoom=True)
            g2 = await self._paid(bill, self._locate_grounder_compat, text, zoom_frame, zoomed=True)
        g_ms = (time.perf_counter() - t_g) * 1000
        res.timings["zoom_ground_ms"] = res.timings.get("zoom_ground_ms", 0.0) + g_ms
        res.timings["ground_ms"] = res.timings.get("ground_ms", 0.0) + g_ms
        res.timings["zoom"] = 1.0
        res.usage.append(g2.usage)
        return g2, zoom_frame

    async def _refine_ground(
        self,
        text: str,
        intent: Intent,
        res: StepResult,
        frame: Frame,
        g: Any,
        cap_rect: GRect,
        bill: Bill | None,
    ) -> tuple[Any, Frame, bool, GRect | None, str]:
        """Single Blueprint #2A crop-and-zoom refinement pass for a coarse pass-1 box."""
        assert g.bbox is not None
        s = frame.img_w / frame.crop.w
        sent_min = min(g.bbox.w, g.bbox.h) * s
        small_trigger = sent_min <= ZOOM_SENT_MIN_PX
        low_conf_trigger = bool(g.found and g.confidence is not None and g.confidence < ZOOM_CONF_TRIGGER)
        refused_trigger = not g.found and bool(getattr(g, "refused", ""))
        size_only = small_trigger and not low_conf_trigger and not refused_trigger and bool(g.found)

        zoom_rect = self._zoom_rect_for(g.bbox, cap_rect)
        if zoom_rect is None:
            return g, frame, False, None, ""
        g2, zoom_frame = await self._ground_zoom_rect(text, zoom_rect, intent.epoch, res, bill)
        consistent = (
            bool(g2.found)
            and g2.bbox is not None
            and g2.point is not None
            and g2.bbox.w >= 2
            and g2.bbox.h >= 2
            and zoom_frame.crop.contains(g2.bbox.center)
            and g2.bbox.intersect(cap_rect) is not None
            and not (
                g2.bbox.area >= 0.9 * zoom_frame.crop.area
                and g.bbox.area < 0.5 * zoom_frame.crop.area
            )
        )
        if consistent:
            return g2, zoom_frame, True, zoom_rect, ""
        if size_only and g.confidence is not None and g.confidence >= ZOOM_CONF_TRIGGER:
            return g, frame, True, zoom_rect, "pass1"
        miss = (
            g2 if not g2.found else
            Grounding(False, confidence=g2.confidence, usage=g2.usage, raw=g2.raw, refused="zoom_inconsistent")
        )
        return miss, zoom_frame, True, zoom_rect, "miss"

    async def _ground(self, intent: Intent, obs: Observation, res: StepResult, hint: str = "",
                      bill: Bill | None = None, *, button: Literal["left", "right", "middle"] = "left",
                      count: int = 1, hover_only: bool = False,
                      popup_bounds: GRect | None = None, modifiers: tuple[str, ...] = (),
                      sig_out: dict[GRect, str] | None = None,
                      sig_size: tuple[int, int] = SETTLE_SIG_SIZE,
                      rel_at: tuple[float, float] | None = None) -> Click | Hover | None:
        """Tier 2 vision grounding. ``sig_out``: also take the pre-action vision settle signature of the capture
        rect inside the same HUD-hidden window, *while the grounder call is in flight* (zero added latency)."""
        if self.grounder is None or obs.client is None:
            return None
        cap_rect = self._capture_rect_for(obs)
        text = f"{intent.text} (the {hint})" if hint else intent.text
        t = time.perf_counter()
        async def _locate_with_retry(fr: Frame, first_task: asyncio.Future[Any] | None = None) -> Any:
            try:
                if first_task is not None:
                    return await first_task
                return await self._paid(bill, self.grounder.locate, text, fr)  # type: ignore[union-attr]
            except ProviderError as e:
                if not e.retryable:
                    raise
                self.epoch.check(intent.epoch)
                self._rec("engine.ground_retry", epoch=intent.epoch,
                          model=self.grounder.spec.id, error=str(e), error_kind=e.kind, status=e.status)  # type: ignore[union-attr]
                return await self._paid(bill, self.grounder.locate, text, fr)  # type: ignore[union-attr]

        if sig_out is not None and hasattr(self.capture, "capture_sync"):
            g_task: asyncio.Future[Any] | None = None
            try:
                async with suppress_overlay(self._overlay(), cap_rect):
                    frame = await asyncio.to_thread(self.capture.capture_sync, cap_rect, self.grounder.spec.max_side)
                    res.timings["capture_ms"] = (time.perf_counter() - t) * 1000
                    t = time.perf_counter()
                    g_task = asyncio.ensure_future(self._paid(bill, self.grounder.locate, text, frame))
                    with contextlib.suppress(Exception):
                        sig_out[cap_rect] = await asyncio.to_thread(self._content_sig, obs.client, False, cap_rect,
                                                                    sig_size)
                g = await _locate_with_retry(frame, g_task)
            except BaseException:
                if g_task is not None and not g_task.done():
                    g_task.cancel()
                raise
        else:
            frame = await self.capture.capture(cap_rect, self.grounder.spec.max_side)
            res.timings["capture_ms"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            g = await _locate_with_retry(frame)
        res.timings["ground_ms"] = (time.perf_counter() - t) * 1000
        res.usage.append(g.usage)
        zoom_used = False
        zoom_rect_used: GRect | None = None
        zoom_fallback = ""
        if self._should_refine_ground(frame, g, cap_rect):
            g, frame, zoom_used, zoom_rect_used, zoom_fallback = await self._refine_ground(
                text, intent, res, frame, g, cap_rect, bill,
            )
        pt = (
            project_region_point(g.bbox, rel_at)
            if (g.found and rel_at is not None and g.bbox is not None)
            else g.point
        )
        raw_name: str | None = None
        ann_name: str | None = None
        if self.recorder is not None:
            raw_name, ann_name = self.recorder.save_frame(
                "tier2", frame,
                bbox=g.bbox if g.found else None,
                point=pt if g.found else None,
                label=(g.label or intent.text) if g.found else "",
                epoch=intent.epoch,
            )
        self._rec(
            "engine.ground", epoch=intent.epoch, instruction=intent.text, hint=hint,
            model=self.grounder.spec.id, found=g.found,
            bbox=g.bbox.as_list() if g.bbox else None,
            point=[pt.x, pt.y] if pt else None,
            rel_at=list(rel_at) if rel_at is not None else None,
            label=g.label, confidence=g.confidence, refused=g.refused or None,
            zoom=zoom_used,
            zoom_rect=zoom_rect_used.as_list() if zoom_rect_used else None,
            zoom_fallback=zoom_fallback or None,
            capture_ms=round(res.timings["capture_ms"], 1),
            ground_ms=round(res.timings["ground_ms"], 1),
            usage=g.usage.to_json(), frame=raw_name, annotated_frame=ann_name, raw=g.raw,
        )
        if not (g.found and pt is not None):
            if g.refused:
                res.confidence = g.confidence
                res.timings["low_confidence"] = 1.0
            return None
        res.tier, res.target, res.target_label, res.confidence = "tier2", g.bbox, g.label, g.confidence
        eff_pb = popup_bounds
        if hover_only:
            return Hover(pt, intent.epoch, target_client=obs.client.address, target_rect=obs.client.rect,
                         popup_bounds=eff_pb)
        return Click(pt, intent.epoch, button=button, count=count, target_client=obs.client.address,
                     target_rect=obs.client.rect, popup_bounds=eff_pb, modifiers=modifiers)

    async def _resolve_text_box(
        self,
        intent: Intent,
        obs: Observation,
        res: StepResult,
        bill: Bill | None = None,
        *,
        popup_bounds: GRect | None = None,
        sig_out: dict[GRect, str] | None = None,
        sig_size: tuple[int, int] = SETTLE_SIG_SIZE,
    ) -> tuple[GRect | None, str, bool, str]:
        """Blueprint #2B inline word targeting: resolve ``intent.quote`` (occurrence ``intent.nth``) before Tier-1
        decider / direct-candidate / region-cache shortcuts.

        Returns ``(bbox, label, use_a11y, match_note)`` where ``match_note`` is ``"k of N visible"`` when resolved
        from AT-SPI matches.
        """
        quote = (intent.quote or "").strip()
        nth = max(1, int(intent.nth or 1))
        if not quote or obs.client is None:
            return None, "", False, ""
        matches: list[Any] = []
        if hasattr(self.reader, "find_text") and not self._is_private_client(obs.client):
            t_ft = time.perf_counter()
            matches = await asyncio.to_thread(self.reader.find_text, obs.client, quote)
            res.timings["find_text_ms"] = res.timings.get("find_text_ms", 0.0) + (time.perf_counter() - t_ft) * 1000
        if matches:
            if nth > len(matches):
                res.reason = f"only {len(matches)} occurrence(s) of {quote!r} visible (requested #{nth})"
                self._rec("engine.text_target", epoch=intent.epoch, quote=quote, nth=nth, total=len(matches),
                          mode="nth_out_of_range", found=False)
                return None, "", False, ""
            hit = matches[nth - 1]
            note = f"{nth} of {len(matches)} visible"
            hit_geom_ok = bool(obs.geom_ok and getattr(hit, "geom_ok", True))
            rect_in_bounds = (
                hit.rect.w >= 2
                and hit.rect.h >= 2
                and (
                    obs.client.rect.contains(hit.rect.center)
                    or (popup_bounds is not None and popup_bounds.contains(hit.rect.center))
                )
            )
            if hit_geom_ok and rect_in_bounds:
                lbl = f"text {hit.quote!r} ({note})"
                res.tier, res.target, res.target_label, res.confidence = "tier1", hit.rect, lbl, 1.0
                res.timings["decide_ms"] = 0.0
                res.timings["text_a11y"] = 1.0
                self._rec("engine.text_target", epoch=intent.epoch, quote=quote, nth=nth, total=len(matches),
                          mode="a11y", found=True, bbox=hit.rect.as_list())
                return hit.rect, lbl, True, note
            # Untrusted geometry (GTK4 geom_ok=False or Wayland popup): pad the approximate AT-SPI rect as a zoom
            # crop for one Blueprint #2A native-res vision pass rather than trusting shifted coordinates.
            if self.grounder is None:
                res.reason = f"untrusted text geometry for {quote!r} and no vision grounder configured"
                return None, "", False, ""
            cap_rect = self._capture_rect_for(obs)
            zoom_rect = self._zoom_rect_for(hit.rect, cap_rect)
            if zoom_rect is None:
                return None, "", False, ""
            q_text = f'the exact text "{quote}"'
            if intent.text and quote.lower() not in intent.text.lower():
                q_text = f'{q_text} in {intent.text}'
            if getattr(hit, "context", ""):
                q_text = f'{q_text} (near "{hit.context}")'
            g2, zoom_frame = await self._ground_zoom_rect(q_text, zoom_rect, intent.epoch, res, bill)
            consistent = (
                bool(g2.found)
                and g2.bbox is not None
                and g2.point is not None
                and g2.bbox.w >= 2
                and g2.bbox.h >= 2
                and zoom_frame.crop.contains(g2.bbox.center)
                and g2.bbox.intersect(cap_rect) is not None
            )
            raw_name: str | None = None
            ann_name: str | None = None
            if self.recorder is not None:
                raw_name, ann_name = self.recorder.save_frame(
                    "tier2", zoom_frame,
                    bbox=g2.bbox if consistent else None,
                    point=g2.point if consistent else None,
                    label=f"text {quote!r}" if consistent else "",
                    epoch=intent.epoch,
                )
            self._rec(
                "engine.ground", epoch=intent.epoch, instruction=q_text, hint=f"a11y_text_seed {note}",
                model=self.grounder.spec.id, found=consistent,
                bbox=g2.bbox.as_list() if consistent and g2.bbox else None,
                point=[g2.point.x, g2.point.y] if consistent and g2.point else None,
                label=g2.label, confidence=g2.confidence, refused=g2.refused or None,
                zoom=True, zoom_rect=zoom_rect.as_list(),
                capture_ms=round(res.timings.get("capture_ms", 0.0), 1),
                ground_ms=round(res.timings.get("ground_ms", 0.0), 1),
                usage=g2.usage.to_json(), frame=raw_name, annotated_frame=ann_name, raw=g2.raw,
            )
            if consistent and g2.bbox is not None:
                lbl = f"text {quote!r} ({note})"
                res.tier, res.target, res.target_label, res.confidence = "tier2", g2.bbox, lbl, g2.confidence
                self._rec("engine.text_target", epoch=intent.epoch, quote=quote, nth=nth, total=len(matches),
                          mode="a11y_zoom", found=True, bbox=g2.bbox.as_list())
                return g2.bbox, lbl, False, note
            if g2.refused:
                res.confidence = g2.confidence
                res.timings["low_confidence"] = 1.0
            self._rec("engine.text_target", epoch=intent.epoch, quote=quote, nth=nth, total=len(matches),
                      mode="a11y_zoom", found=False)
            return None, "", False, ""

        # No AT-SPI hit (canvas editors, QLabel/QML, zero-AT-SPI apps): fail honestly for nth > 1 instead of guessing.
        if nth > 1:
            res.reason = f"couldn't locate occurrence #{nth} of {quote!r} (no accessibility text matches)"
            self._rec("engine.text_target", epoch=intent.epoch, quote=quote, nth=nth, total=0,
                      mode="vision_nth_unsupported", found=False)
            return None, "", False, ""
        if self.grounder is None:
            return None, "", False, ""
        if intent.text and quote.lower() in intent.text.lower():
            vis_text = intent.text
            vis_hint = f'exact text "{quote}" only (tight box around that word or phrase)'
        else:
            vis_text = f'the exact text "{quote}"' + (f' ({intent.text})' if intent.text else '')
            vis_hint = f'tight box around the text "{quote}" only'
        g_act = await self._ground(
            Intent(vis_text, intent.epoch), obs, res, hint=vis_hint, bill=bill,
            popup_bounds=popup_bounds, sig_out=sig_out, sig_size=sig_size,
        )
        if g_act is not None and res.target is not None:
            lbl = res.target_label or f"text {quote!r}"
            self._rec("engine.text_target", epoch=intent.epoch, quote=quote, nth=1, total=0,
                      mode="vision", found=True, bbox=res.target.as_list())
            return res.target, lbl, False, ""
        self._rec("engine.text_target", epoch=intent.epoch, quote=quote, nth=1, total=0,
                  mode="vision", found=False)
        return None, "", False, ""

    async def _resolve_region_box(
        self,
        base_target: str,
        obs: Observation,
        res: StepResult,
        epoch: int,
        bill: Bill | None = None,
        *,
        hint: str = "",
        popup_bounds: GRect | None = None,
        cid_read_gen: int | None = None,
        cid_window: str = "",
        fallback_label: str = "",
        rel_at: tuple[float, float] | None = None,
        sig_out: dict[GRect, str] | None = None,
        sig_size: tuple[int, int] = SETTLE_SIG_SIZE,
    ) -> tuple[GRect | None, str]:
        """Resolve a spatial region's bounding box using the same-turn cache, local AT-SPI match, or Tier 2 vision."""
        assert obs.client is not None
        cached = self._get_cached_region(epoch, obs.client, base_target)
        if cached is not None:
            res.tier, res.target, res.target_label, res.confidence = (
                cached.tier, cached.bbox, cached.label, cached.confidence,
            )
            res.timings["region_cache_hit"] = 1.0
            res.timings.setdefault("ground_ms", 0.0)
            res.timings.setdefault("decide_ms", 0.0)
            self._rec(
                "engine.region_cache_hit", epoch=epoch, region=region_cache_key(base_target),
                bbox=cached.bbox.as_list(), label=cached.label,
                rel_at=list(rel_at) if rel_at is not None else None,
            )
            return cached.bbox, cached.label

        base_intent = Intent(base_target, epoch, cid_read_gen=cid_read_gen, cid_window=cid_window,
                             fallback_label=fallback_label)
        direct_cand, direct_src, clean_text = self._try_direct_candidate(base_intent, obs)
        if direct_cand is not None and obs.geom_ok and _cand_point_ok(direct_cand, obs.client, popup_bounds):
            res.tier, res.target, res.target_label, res.confidence = (
                "tier1", direct_cand.rect, direct_cand.describe(), 1.0,
            )
            res.timings["decide_ms"] = 0.0
            res.timings["direct_cid" if direct_src == "local-cid" else "exact_match"] = 1.0
            self._put_cached_region(epoch, obs.client, clean_text, direct_cand.rect, direct_cand.describe(),
                                    "tier1", 1.0)
            return direct_cand.rect, direct_cand.describe()

        if self.grounder is not None:
            g_act = await self._ground(
                Intent(clean_text, epoch), obs, res,
                hint=(direct_cand.describe() if direct_cand else hint),
                bill=bill, popup_bounds=popup_bounds, rel_at=rel_at,
                sig_out=sig_out, sig_size=sig_size,
            )
            if g_act is not None and res.target is not None:
                lbl = res.target_label or clean_text
                self._put_cached_region(epoch, obs.client, clean_text, res.target, lbl, "tier2", res.confidence)
                return res.target, lbl
            return None, ""

        if obs.candidates and self.decider is not None:
            t = time.perf_counter()
            choice, _ref = await self._choose_tier1(bill, clean_text, obs, "region")
            res.timings["decide_ms"] = res.timings.get("decide_ms", 0.0) + (time.perf_counter() - t) * 1000
            res.usage.append(choice.usage)
            if choice.id is not None:
                cand = next((c for c in obs.candidates if c.id == choice.id), None)
                if cand is not None and obs.geom_ok and _cand_point_ok(cand, obs.client, popup_bounds):
                    res.tier, res.target, res.target_label, res.confidence = (
                        "tier1", cand.rect, cand.describe(), choice.confidence,
                    )
                    self._put_cached_region(epoch, obs.client, clean_text, cand.rect, cand.describe(),
                                            "tier1", choice.confidence)
                    return cand.rect, cand.describe()
        return None, ""

    def _try_direct_candidate(
        self,
        intent: Intent,
        obs: Observation,
        *,
        value_only: bool = False,
    ) -> tuple[Candidate | None, str, str]:
        """Try local 0-ms Tier 1 resolution before calling the decision model:

        1. Explicit ``#cid`` selected by the planner (verified against ``read_gen`` and active window).
        2. Strict unique exact-name AT-SPI match across ALL usable candidates in the active window.

        Returns ``(candidate_or_None, source_tag, fallback_instruction)``. Controlled by
        ``POPOFF_DIRECT_CLICK`` (enabled by default; set ``0`` to A/B test legacy 2-step decider).
        """
        raw_cid, rest = parse_cid_target(intent.text)
        cid = intent.cid if intent.cid is not None else raw_cid
        fallback_text = rest or intent.fallback_label or intent.text
        if not direct_click_enabled():
            return None, "", fallback_text
        pool = obs.all_candidates or obs.candidates
        if not pool:
            return None, "", fallback_text

        # 1. Direct #cid selection (strictly requires BOTH bound read_gen AND bound window address!)
        if cid is not None:
            gen_ok = (
                intent.cid_read_gen is not None
                and intent.cid_read_gen >= 0
                and obs.read_gen >= 0
                and obs.read_gen == intent.cid_read_gen
            )
            win_ok = (
                bool(intent.cid_window)
                and obs.client is not None
                and obs.client.address == intent.cid_window
            )
            if gen_ok and win_ok:
                hit = next((c for c in pool if c.id == cid and "disabled" not in c.states), None)
                if hit is not None and (not value_only or hit.role in VALUE_ROLES):
                    # "#105 menu item 'Unmute site'": the id must name a control that reads like the label the
                    # planner gave with it; a stale / hallucinated id is dropped and the label text resolves instead
                    if not rest or cid_label_matches(rest, hit):
                        return hit, "local-cid", fallback_text
                    self._rec("engine.cid_rejected", epoch=intent.epoch, cid=cid, label=rest,
                              actual=hit.describe())

        # 2. Strict unique exact-name local AT-SPI match across the entire active window
        exact = match_unique_exact_candidate(fallback_text, pool, value_only=value_only)
        if exact is not None:
            return exact, "local-exact", fallback_text

        return None, "", fallback_text

    def _take_pre_resolved(self, epoch: int, obs: Observation, clean_text: str) -> Any:
        """Pop the Step-1 pre-resolved decider choice for this step, or None. Reusable only while its candidate
        ids still mean the same controls: the same *versioned* AT-SPI read (``read_gen > 0``; unversioned readers
        report -1/0 for every read), or a re-read that produced an identical candidate list (ids/labels/rects)."""
        return self._take_pre_resolved_ref(epoch, obs, clean_text)[0]

    def _take_pre_resolved_ref(self, epoch: int, obs: Observation, clean_text: str) -> tuple[Any, str | None]:
        """``_take_pre_resolved`` plus the candidate sidecar ref recorded when that choice was made."""
        if not self._pre_resolved or obs.client is None:
            return None, None
        pre = self._pre_resolved.pop((epoch, obs.client.address, clean_text), None)
        if pre is None:
            return None, None
        gen, cands, choice, ref = pre
        if (gen > 0 and gen == obs.read_gen) or cands == obs.candidates:
            return choice, ref
        return None, None

    async def pre_resolve_step1(
        self,
        target: str,
        epoch: int,
        *,
        cid_read_gen: int = -1,
        cid_window: str = "",
        fallback_label: str = "",
        bill: Bill | None = None,
        value_only: bool = False,
    ) -> bool:
        """Strictly read-only Step-1 preparation while the rest of a streamed plan finishes.

        Never executes, moves pointer, clicks, or emits HUD rings/confirms. Populates ``self._pre_resolved``
        with a read-only decider choice (if needed) so Step 1 can consume it at 0 ms once the plan commits.
        """
        try:
            self.epoch.check(epoch)
            if getattr(self, "actuator", None) is not None and self.actuator.paused:
                return False
            if self._layer_for(target) is not None:
                return False
            obs = await self.observe(None, instruction=target)
            self.epoch.check(epoch)
            if obs.client is None or not obs.candidates:
                return False
            intent = Intent(target, epoch, cid_read_gen=cid_read_gen, cid_window=cid_window,
                            fallback_label=fallback_label)
            # ``value_only`` mirrors ``set_slider``'s own local resolution, so a slider step never pays the decider
            # here for a control it would then resolve locally (or vice versa)
            direct_cand, _src, clean_text = self._try_direct_candidate(intent, obs, value_only=value_only)
            if direct_cand is not None:
                return True  # already 0 ms local resolution
            if self.decider is None:
                return False
            if not value_only and not obs.geom_ok and self.grounder is not None:
                return False  # GTK4 / untrusted AT-SPI bounds go straight to Tier-2 vision
            choice, ref = await self._choose_tier1(bill, clean_text, obs, "pre_resolve", allow_fallback=False)
            self.epoch.check(epoch)
            if self._pre_resolved is None:
                self._pre_resolved = {}
            self._pre_resolved[(epoch, obs.client.address, clean_text)] = (obs.read_gen, list(obs.candidates), choice,
                                                                           ref)
            return True
        except Exception:  # noqa: BLE001 - best-effort read-only prep never breaks a turn
            return False

    async def step(self, intent: Intent, mode: Mode = "act", client: Client | None = None,
                   gate: Callable[[StepResult], Awaitable[bool]] | None = None, tier0: bool = True,
                   bill: Bill | None = None, settle_mode: SettleMode = "full", *,
                   button: Literal["left", "right", "middle"] = "left", count: int = 1,
                   hover_only: bool = False, modifiers: tuple[str, ...] = (),
                   terminal: bool = False, at: tuple[float, float] | None = None,
                   announce: bool = True) -> StepResult:
        """``gate`` (Slice 2 destructive-action confirmation) runs after the target is published and before any
        input: it sees the resolved target/label and returns False to decline (nothing is emitted).

        ``tier0=False``: ``intent.text`` is an on-screen element to click/hover, never a fast-path phrase (the voice
        brain routes fast paths itself; a click target must not slip past ``gate`` through the Tier-0 regexes).

        ``announce=False``: skip emitting the ``target`` ring event (used by walkthrough ``_annotate`` so only its
        custom annotation renders without a duplicate fading ring)."""
        t0 = time.perf_counter()
        res = StepResult(intent.epoch, False, "none")
        self.bus.emit("step_started", text=intent.text, epoch=intent.epoch)
        pinned = False
        fell_back = False
        turn_token = 0
        is_primary_click = not hover_only and button == "left" and count == 1 and not modifiers
        has_quote = bool((getattr(intent, "quote", "") or "").strip())
        text_match_note = ""
        try:
            self.epoch.check(intent.epoch)
            actuator = getattr(self, "actuator", None)
            if actuator is not None and actuator.paused:
                raise Paused("paused: resume required")
            if getattr(self, "watch", None) is not None:
                turn_token = self.begin_turn()
            base_target, rel_at = parse_region_target(intent.text, at)
            fp = (
                self.tier0.match(intent.text, intent.epoch)
                if (tier0 and is_primary_click and rel_at is None and not has_quote)
                else None
            )
            if fp is not None:
                res.tier, res.action = "tier0", fp
                if mode == "act":
                    try:
                        res.reason = await self.act(fp)
                    except (StaleEpoch, Paused):
                        raise
                    except RuntimeError as e:
                        res.reason = f"tier0 failed: {e}"
                        self._rec("engine.tier0", epoch=intent.epoch, fast_path=fp.name, args=fp.args,
                                  mode=mode, ok=False, reason=res.reason,
                                  ms=round((time.perf_counter() - t0) * 1000, 1))
                        return res
                res.ok = True
                self._rec("engine.tier0", epoch=intent.epoch, fast_path=fp.name, args=fp.args,
                          mode=mode, ok=True, reason=res.reason,
                          ms=round((time.perf_counter() - t0) * 1000, 1))
                return res
            layer = self._layer_for(base_target) if client is None else None
            action: Action | None = None
            use_a11y = False
            cand: Candidate | None = None
            ground_sig: dict[GRect, str] = {}
            obs: Observation | None = None
            if rel_at is not None and layer is None and not has_quote:
                active = client if client is not None else self.ipc.active_client()
                cached = self._get_cached_region(intent.epoch, active, base_target) if active is not None else None
                if active is not None and cached is not None:
                    pt = project_region_point(cached.bbox, rel_at)
                    if active.rect.contains(pt):
                        obs = Observation(intent.epoch, active, [], "", None, {"hypr_ms": 0.0}, 0, False, -1)
                        res.tier, res.target, res.target_label, res.confidence = (
                            cached.tier, cached.bbox, cached.label, cached.confidence,
                        )
                        res.timings["region_cache_hit"] = 1.0
                        res.timings["ground_ms"] = 0.0
                        res.timings["decide_ms"] = 0.0
                        self._rec(
                            "engine.region_cache_hit", epoch=intent.epoch, region=region_cache_key(base_target),
                            bbox=cached.bbox.as_list(), label=cached.label, point=[pt.x, pt.y],
                            rel_at=list(rel_at),
                        )
                        action = (
                            Hover(pt, intent.epoch, target_client=active.address, target_rect=active.rect)
                            if hover_only else
                            Click(pt, intent.epoch, button=button, count=count,
                                  target_client=active.address, target_rect=active.rect, modifiers=modifiers)
                        )
            if obs is None:
                if layer is not None:
                    obs = self._layer_observation(layer, intent.epoch)
                else:
                    obs = await self.observe(client, instruction=base_target)
                res.timings.update({k: v for k, v in obs.timings.items() if k.endswith("_ms") or k == "cache_hit"})
                if obs.client is None:
                    res.reason = "no active window"
                    return res
                # Protect reader._refs from background WarmCache refreshes while deciding and acting on this step.
                self._refs_pinned += 1
                pinned = True
                if obs.read_gen >= 0:
                    cur_rgen = getattr(self.reader, "read_gen", None)
                    if cur_rgen is not None and int(cur_rgen) != obs.read_gen:
                        # A background refresh raced before we pinned: re-observe while pinned so refs match candidates.
                        obs = await self.observe(client, instruction=base_target)
                        res.timings.update({k: v for k, v in obs.timings.items() if k.endswith("_ms") or k == "cache_hit"})
                        if obs.client is None:
                            res.reason = "no active window"
                            return res
                popup_bounds = self._popup_bounds_for(obs)
                if has_quote:
                    tb_rect, _tb_lbl, use_a11y, text_match_note = await self._resolve_text_box(
                        intent, obs, res, bill,
                        popup_bounds=popup_bounds,
                        sig_out=ground_sig if (mode == "act" and settle_mode == "full" and button != "right") else None,
                        sig_size=VERIFY_SIG_SIZE,
                    )
                    if tb_rect is not None:
                        pt = project_region_point(tb_rect, rel_at) if rel_at is not None else tb_rect.center
                        action = (
                            Hover(pt, intent.epoch, target_client=obs.client.address, target_rect=obs.client.rect,
                                  popup_bounds=popup_bounds)
                            if hover_only else
                            Click(pt, intent.epoch, button=button, count=count,
                                  target_client=obs.client.address, target_rect=obs.client.rect,
                                  popup_bounds=popup_bounds, modifiers=modifiers)
                        )
                elif rel_at is not None and at is None and (obs.all_candidates or obs.candidates) and (
                    match_unique_exact_candidate(intent.text, obs.all_candidates or obs.candidates) is not None
                ):
                    # Belt-and-suspenders: if an actual AT-SPI control's literal name matches intent.text, treat it
                    # as that control rather than an inline natural-language region coordinate.
                    rel_at = None
                    base_target = intent.text
                if not has_quote and rel_at is not None:
                    bbox, _lbl = await self._resolve_region_box(
                        base_target, obs, res, intent.epoch, bill,
                        popup_bounds=popup_bounds,
                        cid_read_gen=intent.cid_read_gen, cid_window=intent.cid_window,
                        fallback_label=intent.fallback_label,
                        rel_at=rel_at,
                        sig_out=ground_sig if (mode == "act" and settle_mode == "full" and button != "right") else None,
                        sig_size=VERIFY_SIG_SIZE,
                    )
                    if bbox is not None:
                        pt = project_region_point(bbox, rel_at)
                        action = (
                            Hover(pt, intent.epoch, target_client=obs.client.address, target_rect=obs.client.rect,
                                  popup_bounds=popup_bounds)
                            if hover_only else
                            Click(pt, intent.epoch, button=button, count=count,
                                  target_client=obs.client.address, target_rect=obs.client.rect,
                                  popup_bounds=popup_bounds, modifiers=modifiers)
                        )
                    use_a11y = False
                elif not has_quote:
                    direct_cand, direct_src, clean_text = self._try_direct_candidate(intent, obs)
                    ground_intent = intent if clean_text == intent.text else Intent(clean_text, intent.epoch)
                    cand_from_direct = False
                    cand_conf = 0.0
                    if direct_cand is not None:
                        cand = direct_cand
                        cand_from_direct = True
                        cand_conf = 1.0
                        res.tier, res.target, res.target_label, res.confidence = "tier1", cand.rect, cand.describe(), 1.0
                        res.timings["decide_ms"] = 0.0
                        res.timings["direct_cid" if direct_src == "local-cid" else "exact_match"] = 1.0
                        action = self.plan_for(
                            cand, obs.client, intent.epoch, obs.geom_ok, read_gen=obs.read_gen,
                            button=button, count=count, hover_only=hover_only, popup_bounds=popup_bounds,
                            modifiers=modifiers,
                        )
                        use_a11y = True
                        if self.recorder is not None:
                            plan_act = ("semantic" if isinstance(action, Activate) else
                                        "hover" if isinstance(action, Hover) else
                                        "pointer" if isinstance(action, Click) else "escalate_tier2")
                            self._rec(
                                "engine.decide", epoch=intent.epoch, instruction=intent.text,
                                model=direct_src, chosen_id=cand.id, chosen_label=cand.describe(),
                                confidence=1.0, top5=[{"id": str(cand.id), "prob": 1.0, "label": cand.describe()}],
                                decide_ms=0.0, usage={}, plan_action=plan_act,
                            )
                    elif obs.candidates and self.decider is not None and (obs.geom_ok or self.grounder is None):
                        pre_choice, cands_ref = self._take_pre_resolved_ref(intent.epoch, obs, clean_text)
                        if pre_choice is not None:
                            choice = self._apply_decider_floor(pre_choice)
                            res.timings["decide_ms"] = 0.0
                            res.timings["pre_resolved"] = 1.0
                        else:
                            t = time.perf_counter()
                            choice, cands_ref = await self._choose_tier1(bill, clean_text, obs, "step")
                            res.timings["decide_ms"] = (time.perf_counter() - t) * 1000
                        res.usage.append(choice.usage)
                        refused = getattr(choice, "refused", "") or ""
                        if choice.id is not None:
                            cand = next((c for c in obs.candidates if c.id == choice.id), None)
                            if cand is not None:
                                cand_conf = float(choice.confidence)
                                res.tier, res.target, res.target_label, res.confidence = (
                                    "tier1", cand.rect, cand.describe(), choice.confidence,
                                )
                                action = self.plan_for(
                                    cand, obs.client, intent.epoch, obs.geom_ok, read_gen=obs.read_gen,
                                    button=button, count=count, hover_only=hover_only, popup_bounds=popup_bounds,
                                    modifiers=modifiers,
                                )
                                use_a11y = True
                        elif refused and self.grounder is None:
                            res.confidence = choice.confidence
                            res.timings["low_confidence"] = 1.0
                        if self.recorder is not None:
                            id_map = {str(c.id): c.describe() for c in obs.candidates}
                            top5 = [{"id": k, "prob": round(v, 4),
                                     "label": id_map.get(k, "NONE" if k == "NONE" else "")}
                                    for k, v in choice.ranking[:5]]
                            plan_act = ("semantic" if isinstance(action, Activate) else
                                        "hover" if isinstance(action, Hover) else
                                        "pointer" if isinstance(action, Click) else
                                        "escalate_tier2" if choice.id is not None else "none")
                            self._rec(
                                "engine.decide", epoch=intent.epoch, instruction=intent.text,
                                model=self.decider.spec.id, chosen_id=choice.id,
                                chosen_label=cand.describe() if cand else "NONE",
                                confidence=round(choice.confidence, 4), refused=refused or None, top5=top5,
                                decide_ms=round(res.timings["decide_ms"], 1),
                                usage=choice.usage.to_json(), plan_action=plan_act,
                                candidates_count=len(obs.candidates), candidates_ref=cands_ref,
                            )
                    if action is None:
                        g_hint = self._ground_hint(
                            cand, from_direct=cand_from_direct, confidence=cand_conf, obs=obs,
                        )
                        action = await self._ground(
                            ground_intent, obs, res, g_hint, bill,
                            button=button, count=count, hover_only=hover_only, popup_bounds=popup_bounds,
                            modifiers=modifiers,
                            sig_out=ground_sig if (mode == "act" and settle_mode == "full" and button != "right") else None,
                            sig_size=VERIFY_SIG_SIZE,
                        )
                        use_a11y = False
            if action is None and layer is not None:
                # not in the layer the words seemed to name: it is in the active window after all
                self._rec("engine.layer_fallback", epoch=intent.epoch, namespace=layer.namespace,
                          reason=_not_found(res))
                active = self.ipc.active_client()
                if active is not None:
                    if pinned:
                        self._refs_pinned -= 1
                    pinned, fell_back = False, True  # the retry publishes its own step_started / step_done
                    inner = await self.step(intent, mode, active, gate, False, bill, settle_mode, button=button,
                                            count=count, hover_only=hover_only, modifiers=modifiers, terminal=terminal,
                                            at=at, announce=announce)
                    inner.usage[:0] = res.usage  # the layer's grounding was paid too
                    return inner
            if action is None:
                if not res.reason:
                    res.reason = _not_found(res)
                return res
            res.action = action
            if announce:
                self.bus.emit("target", rect=res.target.as_list() if res.target else None, label=res.target_label,
                              tier=res.tier, epoch=intent.epoch)
            self.epoch.check(intent.epoch)  # a barge-in during decide cancels before anything is emitted
            if mode == "act" and gate is not None:
                watch = getattr(self, "watch", None)
                if watch is not None and hasattr(watch, "suspend"):
                    watch.suspend()
                try:
                    allowed = await gate(res)
                finally:
                    if watch is not None and hasattr(watch, "unsuspend"):
                        watch.unsuspend()
                if not allowed:
                    res.reason = "declined"
                    return res
                self.epoch.check(intent.epoch)  # cancelled while waiting for the spoken "yes"
            if mode != "act":
                res.ok = True
                res.reason = f"{mode} ({text_match_note})" if text_match_note else mode
                return res
            cap_rect = self._capture_rect_for(obs)
            # Use one identical rect for pre_sig and post_sig so vision settle never falsely reports "changed"
            # just because right_click set or left_click cleared _popup_hint!
            settle_rect = cap_rect
            if button == "right" and isinstance(action, Click):
                settle_rect = _rect_union(
                    cap_rect, GRect(action.point.x - 420, action.point.y - 420, 840, 840),
                )
            # Non-blocking pre-act debug capture for Tier 1 or region-cache hits (Tier 2 miss already saved its frame)
            if self.recorder is not None and (res.tier != "tier2" or res.timings.get("region_cache_hit")):
                pt = action.point if isinstance(action, (Click, Hover)) else (res.target.center if res.target else None)
                tag = "prehover" if hover_only else "preclick"
                self.recorder.capture_async(tag, cap_rect, bbox=res.target, point=pt,
                                            label=res.target_label, epoch=intent.epoch)
            # a text field we are about to focus: keep its live accessible for the TypeText that follows (the
            # settle re-read below replaces the reader's id -> node map). An editable combo box (a web search /
            # autocomplete field) counts too: prepare_typing verifies it is editable, so a dropdown is never touched
            if is_primary_click and cand is not None and cand.role in TYPE_FIELD_ROLES:
                if obs.read_gen >= 0 and isinstance(self.reader, A11yReader):
                    text_node = self.reader.node(cand.id, expected_gen=obs.read_gen)
                elif obs.read_gen >= 0 and getattr(self.reader, "read_gen", obs.read_gen) != obs.read_gen:
                    text_node = None
                else:
                    text_node = self.reader.node(cand.id)
            else:
                text_node = None
            pre_sig = ""
            pixels: UiBaseline | None = None
            if settle_mode == "full":
                if use_a11y:
                    pre_sig = obs.screen_hash
                    pixels = self.ui_baseline(obs.client)  # primed while planning: confirms an AT-SPI "no change"
                else:  # normally taken during grounding (free); a right-click's wider rect needs its own
                    pre_sig = ground_sig.get(settle_rect) or await self._sig(obs.client, False, settle_rect,
                                                                             size=VERIFY_SIG_SIZE)
            t = time.perf_counter()
            since = time.monotonic()
            res.reason = await self.act(action)
            if text_match_note:
                res.reason = f"{res.reason} ({text_match_note})"
            res.timings["act_ms"] = (time.perf_counter() - t) * 1000
            if text_node is not None:
                self._text_field = (text_node, obs.client.address)
            self._text_field_sensitive = self._is_sensitive_target(cand, obs.client, res.target_label, intent.text)
            if settle_mode == "none":
                ms, why = 0.0, "skipped"
            elif settle_mode == "focus":
                if text_node is not None and hasattr(self.reader, "wait_focused"):
                    t_s = time.perf_counter()
                    focused = await asyncio.to_thread(self.reader.wait_focused, text_node, 0.12)
                    ms = (time.perf_counter() - t_s) * 1000
                    why = "focused" if focused else "focus_timeout"
                else:
                    ms, _ = await asyncio.to_thread(self.events.wait_quiet, 40, 80, since)
                    why = "fast_focus"
                self._rec("engine.settle", settle_ms=round(ms, 1), reason=why, use_a11y=use_a11y,
                          settle_mode=settle_mode)
            elif settle_mode == "fast":
                ms, _ = await asyncio.to_thread(self.events.wait_quiet, 40, 60, since)
                why = "fast"
                self._rec("engine.settle", settle_ms=round(ms, 1), reason=why, use_a11y=use_a11y,
                          settle_mode=settle_mode)
            else:
                ms, why = await self.settle(obs.client, pre_sig, use_a11y, since, capture_rect=settle_rect,
                                            sig_size=VERIFY_SIG_SIZE, skip_a11y_on_events=terminal)
                if use_a11y and why == "no_change":
                    t_px = time.perf_counter()
                    why = await self._pixels_confirm(obs.client, since, pixels, settle_rect)
                    ms += (time.perf_counter() - t_px) * 1000
            if button == "right" and why == "no_change":
                # Right-click opened nothing: don't keep a stale popup hint around.
                self._popup_hint = None
            post_cap_rect = self._capture_rect_for(obs)
            res.timings["settle_ms"], res.settle_reason = ms, why
            if self.recorder is not None:
                self.recorder.capture_async("post", None if why == "target_gone" else post_cap_rect,
                                            epoch=intent.epoch)
            res.ok = True
            return res
        except (StaleEpoch, Paused) as e:
            res.reason = f"cancelled: {e}"
            return res
        except GuardFailed as e:
            res.reason = f"guard: {e}"
            return res
        except Exception as e:
            if self.recorder is not None:
                self.recorder.record_exception("engine.step", e, epoch=intent.epoch, instruction=intent.text)
            raise
        finally:
            if turn_token:
                self.end_turn(turn_token)
            if pinned:
                self._refs_pinned = max(0, self._refs_pinned - 1)
            res.timings["total_ms"] = (time.perf_counter() - t0) * 1000
            if not fell_back:
                self._emit_step_done(intent, res)

    def _emit_step_done(self, intent: Intent, res: StepResult) -> None:
        self.bus.emit("step_done", ok=res.ok, tier=res.tier, reason=res.reason, timings=res.timings,
                      usd=sum(u.usd for u in res.usage), epoch=intent.epoch)
        self._rec(
            "engine.step_done", epoch=intent.epoch, ok=res.ok, tier=res.tier, reason=res.reason,
            target=res.target.as_list() if res.target else None, target_label=res.target_label,
            confidence=res.confidence, timings={k: round(v, 1) for k, v in res.timings.items()},
            usd=sum(u.usd for u in res.usage), settle_reason=res.settle_reason,
        )

    async def scroll_at(self, target: str, dy: int, epoch: int, dx: int = 0, client: Client | None = None,
                        mode: Mode = "act", bill: Bill | None = None, *,
                        cid_read_gen: int | None = None, cid_window: str = "",
                        fallback_label: str = "", settle_mode: SettleMode = "none",
                        terminal: bool = False, at: tuple[float, float] | None = None) -> StepResult:
        """Hover-before-scroll: locate ``target`` (via AT-SPI candidate or Tier 2 vision), move the pointer onto it
        WITHOUT clicking or activating anything, and emit wheel scroll there."""
        t0 = time.perf_counter()
        res = StepResult(epoch, False, "none")
        base_target, rel_at = parse_region_target(target, at)
        intent = Intent(base_target, epoch, cid_read_gen=cid_read_gen, cid_window=cid_window,
                        fallback_label=fallback_label)
        self.bus.emit("step_started", text=f"scroll {target}", epoch=epoch)
        turn_token = 0
        try:
            self.epoch.check(epoch)
            actuator = getattr(self, "actuator", None)
            if actuator is not None and actuator.paused:
                raise Paused("paused: resume required")
            if getattr(self, "watch", None) is not None:
                turn_token = self.begin_turn()
            obs = await self.observe(client, instruction=base_target)
            res.timings.update({k: v for k, v in obs.timings.items() if k.endswith("_ms")})
            if obs.client is None:
                res.reason = "No active window to scroll"
                return res

            async def _via_a11y() -> Any:
                if not (obs.candidates and obs.geom_ok):
                    return None
                scroll_pb = self._popup_bounds_for(obs)
                direct_cand, direct_src, clean_text = self._try_direct_candidate(intent, obs)
                if direct_cand is not None:
                    if not _cand_point_ok(direct_cand, obs.client, scroll_pb):
                        return None  # untrusted / invalid rect: hover where vision sees the pane instead
                    res.timings["decide_ms"] = 0.0
                    res.timings["direct_cid" if direct_src == "local-cid" else "exact_match"] = 1.0
                    res.tier, res.target, res.target_label, res.confidence = (
                        "tier1", direct_cand.rect, direct_cand.describe(), 1.0,
                    )
                    return project_region_point(direct_cand.rect, rel_at) if rel_at is not None else direct_cand.rect.center
                if self.decider is None:
                    return None
                t = time.perf_counter()
                choice, _ref = await self._choose_tier1(bill, clean_text, obs, "scroll")
                res.timings["decide_ms"] = (time.perf_counter() - t) * 1000
                res.usage.append(choice.usage)
                if choice.id is None:
                    return None
                cand = next(c for c in obs.candidates if c.id == choice.id)
                if not _cand_point_ok(cand, obs.client, scroll_pb):
                    return None
                res.tier, res.target, res.target_label, res.confidence = (
                    "tier1", cand.rect, cand.describe(), choice.confidence,
                )
                return project_region_point(cand.rect, rel_at) if rel_at is not None else cand.rect.center

            ground_sig: dict[GRect, str] = {}

            async def _via_vision() -> Any:
                hint = "scrollable content area (hover inside the scrollable region, never a toggle or header button)"
                g_click = await self._ground(intent, obs, res, hint=hint, bill=bill,
                                             sig_out=ground_sig if (mode == "act" and settle_mode == "full") else None,
                                             sig_size=VERIFY_SIG_SIZE, rel_at=rel_at)
                return g_click.point if g_click is not None else None

            # Spatial container/pane targets ("thread list sidebar", "main chat pane") are not interactive buttons in
            # AT-SPI (and AT-SPI often has a trap "Toggle Sidebar" button), so prefer Tier 2 vision when available.
            prefer_vision = self.grounder is not None and (rel_at is not None or bool(_SCROLL_REGION_RE.search(base_target)))
            point = await (_via_vision() if prefer_vision else _via_a11y())
            if point is None:
                point = await (_via_a11y() if prefer_vision else _via_vision())
            if point is None:
                res.reason = f"Couldn't find {target}"
                return res

            action = Scroll(point, epoch, dy=int(dy), dx=int(dx))
            res.action = action
            self.bus.emit("target", rect=res.target.as_list() if res.target else None, label=res.target_label,
                          tier=res.tier, epoch=epoch)
            self.epoch.check(epoch)
            if mode != "act":
                res.ok, res.reason = True, mode
                return res
            # pre-action baseline: the AT-SPI hash we just read (scrolling moves every visible control), else the
            # vision signature taken during grounding, else whatever free baseline exists
            # (the vision signature keeps the exact rect it was taken over: settle compares that same rect after)
            baseline: UiBaseline | None = None
            if settle_mode == "full":
                baseline = self.ui_baseline(obs.client)
                cap = self._capture_rect_for(obs)
                if ground_sig.get(cap):
                    baseline = UiBaseline(self._baseline_key(obs.client), baseline.a11y if baseline else "",
                                          ground_sig[cap], cap, self._act_seq, time.monotonic())
                if obs.total_nodes > 0 and obs.candidates and obs.screen_hash:
                    if baseline is None:
                        baseline = UiBaseline(self._baseline_key(obs.client), seq=self._act_seq,
                                              ts=time.monotonic())
                    baseline.a11y = obs.screen_hash
            t = time.perf_counter()
            since = time.monotonic()
            res.reason = await self.act(action)
            res.timings["act_ms"] = (time.perf_counter() - t) * 1000
            if settle_mode == "full":
                ms, why, _fail = await self.verify_effect(action, EFFECT_UI, since, baseline, obs.client,
                                                          terminal=terminal)
                res.timings["settle_ms"], res.settle_reason = ms, why
            if self.recorder is not None:
                self.recorder.capture_async("post", obs.client.rect, epoch=epoch)
            res.ok = True
            return res
        except (StaleEpoch, Paused) as e:
            res.reason = f"cancelled: {e}"
            return res
        except GuardFailed as e:
            res.reason = f"guard: {e}"
            return res
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            if self.recorder is not None:
                self.recorder.record_exception("engine.scroll_at", e, epoch=epoch, target=target)
            res.reason = f"scroll failed: {type(e).__name__}: {e}"
            return res
        finally:
            if turn_token:
                self.end_turn(turn_token)
            res.timings["total_ms"] = (time.perf_counter() - t0) * 1000
            self.bus.emit("step_done", ok=res.ok, tier=res.tier, reason=res.reason, timings=res.timings,
                          usd=sum(u.usd for u in res.usage), epoch=epoch)
            self._rec(
                "engine.step_done", epoch=epoch, ok=res.ok, tier=res.tier, reason=res.reason,
                target=res.target.as_list() if res.target else None, target_label=res.target_label,
                confidence=res.confidence, timings={k: round(v, 1) for k, v in res.timings.items()},
                usd=sum(u.usd for u in res.usage), settle_reason=res.settle_reason,
            )

    async def _resolve_point(self, target: str, obs: Observation, res: StepResult, epoch: int,
                             bill: Bill | None = None, *, hint: str = "",
                             popup_bounds: GRect | None = None,
                             cid_read_gen: int | None = None, cid_window: str = "",
                             fallback_label: str = "") -> tuple[GPoint | None, GRect | None, str, bool]:
        """Resolve a pointer coordinate via AT-SPI (when ``geom_ok`` and the candidate's own rect is a usable pointer
        target, see ``_cand_point_ok``) or Tier 2 vision."""
        assert obs.client is not None
        cand: Candidate | None = None
        cand_from_direct = False
        cand_conf = 0.0
        intent = Intent(target, epoch, cid_read_gen=cid_read_gen, cid_window=cid_window,
                        fallback_label=fallback_label)
        direct_cand, direct_src, clean_text = self._try_direct_candidate(intent, obs)
        if direct_cand is not None:
            cand = direct_cand
            cand_from_direct = True
            cand_conf = 1.0
            if obs.geom_ok and _cand_point_ok(cand, obs.client, popup_bounds):
                res.tier = "tier1"
                res.confidence = 1.0
                res.timings["direct_cid" if direct_src == "local-cid" else "exact_match"] = 1.0
                return cand.rect.center, cand.rect, cand.describe(), True
        elif obs.candidates and self.decider is not None and (obs.geom_ok or self.grounder is None):
            t = time.perf_counter()
            choice, _ref = await self._choose_tier1(bill, clean_text, obs, "point")
            res.timings["decide_ms"] = res.timings.get("decide_ms", 0.0) + (time.perf_counter() - t) * 1000
            res.usage.append(choice.usage)
            if choice.id is not None:
                cand = next((c for c in obs.candidates if c.id == choice.id), None)
                if cand is not None:
                    cand_conf = float(choice.confidence)
                    if obs.geom_ok and _cand_point_ok(cand, obs.client, popup_bounds):
                        res.tier = "tier1"
                        res.confidence = choice.confidence
                        return cand.rect.center, cand.rect, cand.describe(), True
        g_hint = self._ground_hint(
            cand, from_direct=cand_from_direct, confidence=cand_conf, obs=obs, fallback=hint,
        )
        g_act = await self._ground(
            Intent(clean_text, epoch), obs, res, hint=g_hint,
            bill=bill, popup_bounds=popup_bounds,
        )
        if g_act is not None:
            return g_act.point, res.target, res.target_label, False
        return None, None, "", False

    def _visible_clients(self) -> list[Client]:
        """Currently visible windows on screen (active workspace per monitor, ordered most-recently-focused first)."""
        try:
            clients = sorted(self.ipc.clients(), key=lambda c: c.focus_history_id)
            mons = list(self.ipc.monitors())
        except Exception:  # noqa: BLE001
            return []
        if not mons:
            return clients
        out: list[Client] = []
        for c in clients:
            if c.pinned:
                out.append(c)
                continue
            for m in mons:
                if c.rect.intersect(m.rect) is not None and (not m.active_workspace or c.workspace == m.active_workspace):
                    out.append(c)
                    break
        return out

    def _match_monitor_target(self, text: str) -> Monitor | None:
        """Match an explicit monitor destination (e.g., ``'right monitor'``, ``'main screen'``, ``'DP-1'``)."""
        raw = " ".join((text or "").split()).strip()
        if not raw:
            return None
        try:
            mons = list(self.ipc.monitors())
        except Exception:  # noqa: BLE001
            return None
        if not mons:
            return None
        low = raw.lower()
        for m in mons:
            if low == m.name.lower() or re.search(rf"\b{re.escape(m.name.lower())}\b", low):
                return m
        if not re.search(r"\b(monitor|screen|display)\b", low):
            return None
        return Layout(tuple(mons)).resolve(raw)

    @staticmethod
    def _client_aliases(c: Client) -> set[str]:
        """Short human-facing app aliases for ``c`` (class leaf, hyphen-split, title app suffix)."""
        skip = frozenset({"org", "com", "net", "io", "app", "kde", "gnome", "github", "freedesktop",
                          "window", "the", "gtk", "qt", "project", "linux", "desktop"})
        out: set[str] = set()
        cls_low = (c.cls or "").strip().lower()
        if cls_low:
            if len(cls_low) >= 3 and cls_low not in skip:
                out.add(cls_low)
            leaf = cls_low.rsplit(".", 1)[-1]
            if len(leaf) >= 3 and leaf not in skip:
                out.add(leaf)
            if "-" in leaf:
                spaced = leaf.replace("-", " ")
                out.add(spaced)
                parts = [p for p in leaf.split("-") if len(p) >= 3 and p not in skip]
                if parts:
                    out.add(parts[-1])
        title = (c.title or "").strip()
        if title:
            segs = [s.strip().lower() for s in re.split(r"\s+[-–—|·]\s+", title) if s.strip()]
            if segs:
                tail = segs[-1]
                if 3 <= len(tail) <= 28 and tail not in skip:
                    out.add(tail)
                    words = [w for w in tail.split() if len(w) >= 3 and w not in skip]
                    if len(words) == 2 and words[-1] not in skip:
                        out.add(words[-1])
        return out

    def _match_destination_window(
        self,
        to_text: str,
        src_client: Client,
        visible: list[Client],
    ) -> tuple[Client | None, str, bool]:
        """If ``to_text`` names another visible window (e.g. ``'Discord'``, ``'the Discord window'``,
        ``'Archive in Dolphin'``, ``'Discord message box'``), return ``(dest_client, sub_target, explicit)``.
        """
        raw = " ".join((to_text or "").split()).strip()
        if not raw:
            return None, "", False
        others = [c for c in visible if c.address != src_client.address]
        if not others:
            return None, "", False
        src_aliases = self._client_aliases(src_client)

        def _pick_by_ref(ref_str: str) -> Client | None:
            ref_low = re.sub(r"^(?:the|a|an)\s+", "", ref_str.strip().lower())
            ref_low = re.sub(r"\s+window$", "", ref_low).strip()
            if len(ref_low) < 3:
                return None
            hits = [c for c in others if any(
                a == ref_low or re.search(rf"\b{re.escape(a)}\b", ref_low)
                for a in self._client_aliases(c)
            )]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                # Try disambiguating by monitor position or unique title token
                mon = self._match_monitor_target(ref_str)
                if mon is not None:
                    on_mon = [c for c in hits if c.rect.intersect(mon.rect) is not None]
                    if len(on_mon) == 1:
                        return on_mon[0]
            return None

        # Pattern 1: "<subtarget> in/on/into/onto [the] <window>"
        m_in = re.match(r"^(.+?)\s+(?:in|on|into|onto)\s+(?:the\s+)?(.+)$", raw, re.I)
        if m_in:
            hit = _pick_by_ref(m_in.group(2))
            if hit is not None:
                return hit, m_in.group(1).strip(), True

        # Pattern 2: "[the] <window> window" (explicit whole-window drop)
        if re.search(r"\bwindow\s*$", raw, re.I):
            hit = _pick_by_ref(raw)
            if hit is not None:
                return hit, "", True

        # Pattern 3: Whole-window or "<window> <subtarget>" when the alias uniquely identifies another visible window
        # (and is NOT also an alias of the source window).
        low_no_art = re.sub(r"^(?:the|a|an)\s+", "", raw, flags=re.I).strip()
        low = low_no_art.lower()
        scored: list[tuple[int, Client, str]] = []
        for c in others:
            for alias in sorted(self._client_aliases(c) - src_aliases, key=len, reverse=True):
                if low == alias:
                    scored.append((len(alias) + 100, c, ""))
                    break
                m_pfx = re.match(rf"^{re.escape(alias)}\s+(.+)$", low_no_art, re.I)
                if m_pfx:
                    scored.append((len(alias), c, m_pfx.group(1).strip()))
                    break
        if len(scored) == 1:
            _, hit, sub = scored[0]
            return hit, sub, False
        if len(scored) > 1:
            scored.sort(key=lambda x: -x[0])
            if scored[0][0] > scored[1][0]:
                _, hit, sub = scored[0]
                return hit, sub, False
        return None, "", False

    async def drag(self, target: str, epoch: int, *, to: str = "", dx: int = 0, dy: int = 0,
                   button: Literal["left", "right", "middle"] = "left", steps: int = 10,
                   client: Client | None = None, mode: Mode = "act",
                   gate: Callable[[StepResult], Awaitable[bool]] | None = None,
                   bill: Bill | None = None, settle_mode: SettleMode = "full",
                   cid_read_gen: int | None = None, cid_window: str = "",
                   fallback_label: str = "", to_fallback_label: str = "",
                   terminal: bool = False,
                   at: tuple[float, float] | None = None,
                   to_at: tuple[float, float] | None = None,
                   path: Sequence[tuple[float, float]] = (),
                   modifiers: Sequence[str] = (),
                   to_client: Client | None = None,
                   quote: str = "",
                   nth: int = 1,
                   to_quote: str = "",
                   to_nth: int = 1,
                   announce: bool = True) -> StepResult:
        """Drag from ``target`` to another element ``to`` (in the same window, another visible window, or another
        monitor), between within-region relative positions (``at``/``to_at`` or natural-language coordinates), along a
        multi-point ``path``, between inline word boxes (``quote``/``to_quote``), or by a desktop-px offset
        ``(dx, dy)``. Supports ``button`` (``left``/``right``/``middle``) and held ``modifiers``."""
        t0 = time.perf_counter()
        res = StepResult(epoch, False, "none")
        mods = tuple(str(m) for m in (modifiers or ()))
        rel_path = tuple((float(p[0]), float(p[1])) for p in (path or ()))
        use_path = len(rel_path) >= 2
        has_start_quote = bool((quote or "").strip())
        has_end_quote = bool((to_quote or "").strip())
        text_match_note = ""
        if use_path:
            desc = f"drag {target} path({len(rel_path)} pts)"
        elif to or has_end_quote:
            desc = f"drag {target} -> {to or to_quote}"
        elif to_at is not None:
            desc = f"drag {target} -> @({to_at[0]:.2f},{to_at[1]:.2f})"
        else:
            desc = f"drag {target} ({dx:+d},{dy:+d})"
        self.bus.emit("step_started", text=desc, epoch=epoch)
        turn_token = 0
        try:
            self.epoch.check(epoch)
            actuator = getattr(self, "actuator", None)
            if actuator is not None and actuator.paused:
                raise Paused("paused: resume required")
            if getattr(self, "watch", None) is not None:
                turn_token = self.begin_turn()
            start_base, start_rel = parse_region_target(target, at)
            if use_path:
                end_base, end_rel = "", None
            elif to:
                end_base, end_rel = parse_region_target(to, to_at)
            elif has_end_quote:
                end_base, end_rel = start_base, to_at
            elif to_at is not None:
                end_base, end_rel = start_base, to_at
            else:
                end_base, end_rel = "", None

            same_region = bool(
                to_client is None and not has_start_quote and not has_end_quote
                and end_base and region_cache_key(start_base)
                and region_cache_key(start_base) == region_cache_key(end_base)
            )
            start_uses_region = (not has_start_quote) and (
                use_path or start_rel is not None or (end_rel is not None and same_region)
            )
            end_uses_region = (not use_path) and (not has_end_quote) and bool(end_base) and (
                end_rel is not None or (start_rel is not None and same_region)
            )

            # Skip AT-SPI observation (0 ms) when every needed region bbox is already valid in the same-turn cache.
            obs: Observation | None = None
            if (
                start_uses_region
                and (not end_base or end_uses_region)
                and to_client is None
                and not has_start_quote
                and not has_end_quote
            ):
                active = client if client is not None else self.ipc.active_client()
                if active is not None and self._get_cached_region(epoch, active, start_base) is not None:
                    if not end_uses_region or self._get_cached_region(epoch, active, end_base) is not None:
                        obs = Observation(epoch, active, [], "", None, {"hypr_ms": 0.0}, 0, False, -1)
            if obs is None:
                obs = await self.observe(client, instruction=f"{start_base} {end_base}".strip())
                res.timings.update({k: v for k, v in obs.timings.items() if k.endswith("_ms") or k == "cache_hit"})
            if obs.client is None:
                res.reason = "no active window"
                return res
            popup_bounds = self._popup_bounds_for(obs)
            ground_sig: dict[GRect, str] = {}
            sig_opt = ground_sig if (mode == "act" and settle_mode == "full") else None
            dest_client_obj: Client | None = obs.client
            dest_addr: str = obs.client.address
            dest_win_rect: GRect | None = obs.client.rect

            if use_path:
                if has_start_quote:
                    bbox, region_label, _tb_a11y, text_match_note = await self._resolve_text_box(
                        Intent(start_base, epoch, quote=quote, nth=nth), obs, res, bill,
                        popup_bounds=popup_bounds, sig_out=sig_opt, sig_size=VERIFY_SIG_SIZE,
                    )
                else:
                    bbox, region_label = await self._resolve_region_box(
                        start_base, obs, res, epoch, bill,
                        popup_bounds=popup_bounds,
                        cid_read_gen=cid_read_gen, cid_window=cid_window, fallback_label=fallback_label,
                        rel_at=rel_path[0], sig_out=sig_opt, sig_size=VERIFY_SIG_SIZE,
                    )
                if bbox is None:
                    if not res.reason:
                        res.reason = _not_found(res)
                    return res
                pts = tuple(project_region_point(bbox, rp) for rp in rel_path)
                if len(set(pts)) < 2 and any(has_distinct_rel(a, b) for a, b in zip(rel_path, rel_path[1:])):
                    res.reason = "grounded region too small for distinct drag path"
                    return res
                if len(set(pts)) < 2:
                    res.reason = "drag start and end resolved to the same point"
                    return res
                start_pt, end_pt = pts[0], pts[-1]
                start_rect = bbox
                use_a11y = False
                res.target = bbox
                res.target_label = f"{region_label or start_base} path({len(pts)} pts)"
                action: Drag = DragPath(
                    start_pt, end_pt, epoch, button=button, steps=steps,
                    target_client=obs.client.address, target_rect=obs.client.rect,
                    end_client=obs.client.address, end_rect=obs.client.rect,
                    popup_bounds=popup_bounds, modifiers=mods, waypoints=pts,
                )
            else:
                start_rect: GRect | None = None
                start_label = ""
                if has_start_quote:
                    start_rect, start_label, use_a11y, text_match_note = await self._resolve_text_box(
                        Intent(start_base, epoch, quote=quote, nth=nth), obs, res, bill,
                        popup_bounds=popup_bounds, sig_out=sig_opt, sig_size=VERIFY_SIG_SIZE,
                    )
                    if start_rect is None:
                        if not res.reason:
                            res.reason = _not_found(res)
                        return res
                    start_pt = project_region_point(start_rect, start_rel) if start_rel is not None else start_rect.center
                elif start_uses_region:
                    eff_start_rel = start_rel if start_rel is not None else (0.5, 0.5)
                    start_rect, start_label = await self._resolve_region_box(
                        start_base, obs, res, epoch, bill,
                        popup_bounds=popup_bounds,
                        cid_read_gen=cid_read_gen, cid_window=cid_window, fallback_label=fallback_label,
                        rel_at=eff_start_rel, sig_out=sig_opt, sig_size=VERIFY_SIG_SIZE,
                    )
                    if start_rect is None:
                        res.reason = _not_found(res)
                        return res
                    start_pt = project_region_point(start_rect, eff_start_rel)
                    use_a11y = False
                else:
                    start_pt, start_rect, start_label, use_a11y = await self._resolve_point(
                        target, obs, res, epoch, bill, popup_bounds=popup_bounds,
                        cid_read_gen=cid_read_gen, cid_window=cid_window, fallback_label=fallback_label,
                    )
                    if start_pt is None:
                        res.reason = _not_found(res)
                        return res

                end_label = ""
                end_rect: GRect | None = None
                end_pt: GPoint | None = None

                async def _resolve_in_client(
                    target_client_obj: Client,
                    target_obs: Observation | None,
                    q_text: str,
                    q_rel: tuple[float, float] | None,
                    *,
                    use_region: bool,
                ) -> tuple[GPoint | None, GRect | None, str, bool]:
                    if not q_text.strip():
                        pt = project_region_point(target_client_obj.rect, q_rel) if q_rel is not None else target_client_obj.rect.center
                        return pt, target_client_obj.rect, target_client_obj.title or target_client_obj.cls, False
                    c_obs = target_obs if target_obs is not None else await self.observe(target_client_obj, instruction=q_text)
                    if c_obs.client is None:
                        return None, None, "", False
                    c_pb = self._popup_bounds_for(c_obs)
                    same_win = c_obs.client.address == obs.client.address
                    c_rgen = cid_read_gen if (same_win or cid_window == c_obs.client.address) else None
                    c_win = cid_window if (same_win or cid_window == c_obs.client.address) else ""
                    if use_region or q_rel is not None:
                        eff_rel = q_rel if q_rel is not None else (0.5, 0.5)
                        r_box, r_lbl = await self._resolve_region_box(
                            q_text, c_obs, res, epoch, bill,
                            popup_bounds=c_pb,
                            cid_read_gen=c_rgen, cid_window=c_win, fallback_label=to_fallback_label,
                            rel_at=eff_rel,
                            sig_out=(sig_opt if (same_win and not ground_sig) else None),
                            sig_size=VERIFY_SIG_SIZE,
                        )
                        if r_box is None:
                            return None, None, "", False
                        return project_region_point(r_box, eff_rel), r_box, r_lbl, False
                    return await self._resolve_point(
                        q_text, c_obs, res, epoch, bill, popup_bounds=c_pb,
                        cid_read_gen=c_rgen, cid_window=c_win, fallback_label=to_fallback_label,
                    )

                if has_start_quote and not to and not has_end_quote and to_at is not None and to_client is None:
                    assert start_rect is not None
                    end_rect = start_rect
                    end_pt = project_region_point(start_rect, to_at)
                    end_label = f"@({to_at[0]:.2f},{to_at[1]:.2f})"
                elif has_end_quote:
                    dest_target = to_client if to_client is not None else obs.client
                    dest_obs = obs if dest_target.address == obs.client.address else await self.observe(
                        dest_target, instruction=end_base or to_quote,
                    )
                    if dest_obs.client is None:
                        res.reason = f"Couldn't find {to_quote!r}"
                        return res
                    d_pb = self._popup_bounds_for(dest_obs)
                    same_win = dest_obs.client.address == obs.client.address
                    end_rect, end_label, end_a11y, end_note = await self._resolve_text_box(
                        Intent(end_base or to or target, epoch, quote=to_quote, nth=to_nth), dest_obs, res, bill,
                        popup_bounds=d_pb,
                        sig_out=(sig_opt if (same_win and not ground_sig) else None),
                        sig_size=VERIFY_SIG_SIZE,
                    )
                    if end_rect is None:
                        if not res.reason:
                            res.reason = f"Couldn't find {to_quote!r}"
                        return res
                    end_pt = project_region_point(end_rect, end_rel) if end_rel is not None else end_rect.center
                    if end_note:
                        text_match_note = f"{text_match_note}; {end_note}" if text_match_note else end_note
                    use_a11y = use_a11y and end_a11y and same_win
                    dest_client_obj = dest_obs.client
                    dest_addr, dest_win_rect = dest_obs.client.address, dest_obs.client.rect
                elif to_client is not None:
                    dest_obs = obs if to_client.address == obs.client.address else None
                    end_pt, end_rect, end_label, end_a11y = await _resolve_in_client(
                        to_client, dest_obs, end_base, end_rel, use_region=end_uses_region,
                    )
                    use_a11y = use_a11y and end_a11y and (to_client.address == obs.client.address)
                    if end_pt is None:
                        res.reason = f"Couldn't find {to or end_base}"
                        return res
                    dest_client_obj = to_client
                    dest_addr, dest_win_rect = to_client.address, to_client.rect
                elif end_base:
                    visible = self._visible_clients()
                    mon_hit = self._match_monitor_target(end_base)
                    win_hit, win_sub, win_explicit = self._match_destination_window(end_base, obs.client, visible)
                    if win_hit is not None and not win_explicit:
                        # If the active window has a literal local AT-SPI match for end_base, stay in the active window.
                        direct_end, _, _ = self._try_direct_candidate(
                            Intent(end_base, epoch, cid_read_gen=cid_read_gen, cid_window=cid_window,
                                   fallback_label=to_fallback_label),
                            obs,
                        )
                        if direct_end is not None:
                            win_hit = None

                    if win_hit is not None:
                        end_pt, end_rect, end_label, _end_a11y = await _resolve_in_client(
                            win_hit, None, win_sub, end_rel, use_region=bool(win_sub and end_rel is not None),
                        )
                        if end_pt is None and not win_sub:
                            end_pt = project_region_point(win_hit.rect, end_rel) if end_rel is not None else win_hit.rect.center
                            end_rect = win_hit.rect
                            end_label = win_hit.title or win_hit.cls
                        if end_pt is None:
                            res.reason = f"Couldn't find {to or end_base}"
                            return res
                        dest_client_obj = win_hit
                        dest_addr, dest_win_rect = win_hit.address, win_hit.rect
                        use_a11y = False
                    elif mon_hit is not None:
                        end_pt = project_region_point(mon_hit.rect, end_rel) if end_rel is not None else mon_hit.rect.center
                        end_rect = mon_hit.rect
                        end_label = mon_hit.name
                        occupant = next((c for c in visible if c.rect.contains(end_pt)), None)
                        if occupant is not None:
                            dest_client_obj = occupant
                            dest_addr, dest_win_rect = occupant.address, occupant.rect
                        else:
                            dest_client_obj = None
                            dest_addr, dest_win_rect = "", None
                        use_a11y = False
                    else:
                        end_pt, end_rect, end_label, end_a11y = await _resolve_in_client(
                            obs.client, obs, end_base, end_rel, use_region=end_uses_region,
                        )
                        if end_pt is not None:
                            use_a11y = use_a11y and end_a11y
                            if same_region:
                                s_rel = start_rel if start_rel is not None else (0.5, 0.5)
                                eff_end_rel = end_rel if end_rel is not None else (0.5, 0.5)
                                if has_distinct_rel(s_rel, eff_end_rel) and start_pt == end_pt:
                                    res.reason = "grounded region too small for distinct drag endpoints"
                                    return res
                        else:
                            # Cross-window fallback: search other visible windows on screen (e.g. tiled/second monitor).
                            other_visible = [c for c in visible if c.address != obs.client.address][:4]
                            for other in other_visible:
                                cand_pt, cand_rect, cand_lbl, _ = await _resolve_in_client(
                                    other, None, end_base, end_rel, use_region=end_rel is not None,
                                )
                                if cand_pt is not None:
                                    end_pt, end_rect, end_label = cand_pt, cand_rect, cand_lbl
                                    dest_client_obj = other
                                    dest_addr, dest_win_rect = other.address, other.rect
                                    use_a11y = False
                                    break
                        if end_pt is None:
                            res.reason = f"Couldn't find {to or end_base}"
                            return res
                else:
                    if dx == 0 and dy == 0:
                        res.reason = "drag requires destination or non-zero offset"
                        return res
                    raw_end = GPoint(start_pt.x + int(dx), start_pt.y + int(dy))
                    # Clamp offset drags inside the active window so they never bleed into a neighboring tiled window.
                    wrect = obs.client.rect
                    end_pt = GPoint(
                        max(wrect.x, min(wrect.x2 - 1, raw_end.x)),
                        max(wrect.y, min(wrect.y2 - 1, raw_end.y)),
                    )
                    end_label = f"({dx:+d},{dy:+d})"

                assert end_pt is not None
                if start_pt == end_pt:
                    res.reason = "drag start and end resolved to the same point"
                    return res
                res.target = end_rect or start_rect
                res.target_label = f"{start_label or start_base} -> {end_label or end_base or to}".strip()
                if mods:
                    action = DragAction(
                        start_pt, end_pt, epoch, button=button, steps=steps,
                        target_client=obs.client.address, target_rect=obs.client.rect,
                        end_client=dest_addr, end_rect=dest_win_rect,
                        popup_bounds=popup_bounds, modifiers=mods,
                    )
                else:
                    action = Drag(
                        start_pt, end_pt, epoch, button=button, steps=steps,
                        target_client=obs.client.address, target_rect=obs.client.rect,
                        end_client=dest_addr, end_rect=dest_win_rect,
                        popup_bounds=popup_bounds,
                    )
            res.action = action
            if announce:
                self.bus.emit("target", rect=res.target.as_list() if res.target else None, label=res.target_label,
                              tier=res.tier, epoch=epoch)
            self.epoch.check(epoch)
            if mode == "act" and gate is not None:
                watch = getattr(self, "watch", None)
                if watch is not None and hasattr(watch, "suspend"):
                    watch.suspend()
                try:
                    allowed = await gate(res)
                finally:
                    if watch is not None and hasattr(watch, "unsuspend"):
                        watch.unsuspend()
                if not allowed:
                    res.reason = "declined"
                    return res
                self.epoch.check(epoch)
            if mode != "act":
                res.ok = True
                res.reason = f"{mode} ({text_match_note})" if text_match_note else mode
                return res
            cap_rect = self._capture_rect_for(obs)
            if self.recorder is not None:
                self.recorder.capture_async("predrag", cap_rect, bbox=start_rect, point=start_pt,
                                            label=res.target_label, epoch=epoch)
            pre_sig = ""
            dest_pre_sig = ""
            pixels: UiBaseline | None = None
            cross_dest = (
                dest_client_obj if (dest_client_obj is not None and dest_client_obj.address != obs.client.address)
                else None
            )
            if settle_mode == "full":
                if use_a11y:
                    pre_sig = obs.screen_hash
                    pixels = self.ui_baseline(obs.client)
                else:
                    pre_sig = ground_sig.get(cap_rect) or await self._sig(obs.client, False, cap_rect,
                                                                          size=VERIFY_SIG_SIZE)
                if cross_dest is not None:
                    with contextlib.suppress(Exception):
                        dest_pre_sig = await self._sig(cross_dest, False, cross_dest.rect, size=VERIFY_SIG_SIZE)
            t = time.perf_counter()
            since = time.monotonic()
            res.reason = await self.act(action)
            if text_match_note:
                res.reason = f"{res.reason} ({text_match_note})"
            res.timings["act_ms"] = (time.perf_counter() - t) * 1000
            if settle_mode == "none":
                ms, why = 0.0, "skipped"
            elif settle_mode == "fast":
                ms, _ = await asyncio.to_thread(self.events.wait_quiet, 40, 60, since)
                why = "fast"
                self._rec("engine.settle", settle_ms=round(ms, 1), reason=why, use_a11y=use_a11y,
                          settle_mode=settle_mode)
            else:
                ms, why = await self.settle(obs.client, pre_sig, use_a11y, since, capture_rect=cap_rect,
                                            sig_size=VERIFY_SIG_SIZE, skip_a11y_on_events=terminal)
                if use_a11y and why == "no_change":
                    t_px = time.perf_counter()
                    why = await self._pixels_confirm(obs.client, since, pixels, cap_rect)
                    ms += (time.perf_counter() - t_px) * 1000
                if why == "no_change" and cross_dest is not None and dest_pre_sig:
                    t_dx = time.perf_counter()
                    _, why_d = await self.settle(
                        cross_dest, dest_pre_sig, False, since, max_ms=400,
                        capture_rect=cross_dest.rect, sig_size=VERIFY_SIG_SIZE, min_ms=100,
                    )
                    ms += (time.perf_counter() - t_dx) * 1000
                    if why_d in ("changed", "target_gone"):
                        why = why_d
            res.timings["settle_ms"], res.settle_reason = ms, why
            if self.recorder is not None:
                self.recorder.capture_async("post", None if why == "target_gone" else cap_rect, epoch=epoch)
            res.ok = True
            return res
        except (StaleEpoch, Paused) as e:
            res.reason = f"cancelled: {e}"
            return res
        except GuardFailed as e:
            res.reason = f"guard: {e}"
            return res
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            if self.recorder is not None:
                self.recorder.record_exception("engine.drag", e, epoch=epoch, target=target, to=to)
            res.reason = f"drag failed: {type(e).__name__}: {e}"
            return res
        finally:
            if turn_token:
                self.end_turn(turn_token)
            res.timings["total_ms"] = (time.perf_counter() - t0) * 1000
            self.bus.emit("step_done", ok=res.ok, tier=res.tier, reason=res.reason, timings=res.timings,
                          usd=sum(u.usd for u in res.usage), epoch=epoch)
            self._rec(
                "engine.step_done", epoch=epoch, ok=res.ok, tier=res.tier, reason=res.reason,
                target=res.target.as_list() if res.target else None, target_label=res.target_label,
                confidence=res.confidence, timings={k: round(v, 1) for k, v in res.timings.items()},
                usd=sum(u.usd for u in res.usage), settle_reason=res.settle_reason,
            )

    @staticmethod
    def slider_track_point(rect: GRect, percent: float) -> GPoint:
        """Map ``percent`` (0..100) to the exact point along a horizontal or vertical slider track (never blind 50%)."""
        pct = max(0.0, min(100.0, float(percent)))
        if rect.w >= rect.h:
            pad = min(2, max(0, rect.w // 12))
            span = max(0, rect.w - 1 - 2 * pad)
            x = rect.x + pad + round(span * (pct / 100.0))
            return GPoint(min(rect.x2 - 1, max(rect.x, x)), rect.center.y)
        pad = min(2, max(0, rect.h // 12))
        span = max(0, rect.h - 1 - 2 * pad)
        y = rect.y2 - 1 - pad - round(span * (pct / 100.0))
        return GPoint(rect.center.x, min(rect.y2 - 1, max(rect.y, y)))

    async def set_slider(self, target: str, percent: float | None, epoch: int, client: Client | None = None,
                         mode: Mode = "act", gate: Callable[[StepResult], Awaitable[bool]] | None = None,
                         bill: Bill | None = None, settle_mode: SettleMode = "full", *,
                         delta: float | None = None, cid_read_gen: int | None = None,
                         cid_window: str = "", fallback_label: str = "",
                         terminal: bool = False, announce: bool = True) -> StepResult:
        """Set a UI slider to ``percent`` (0..100) or adjust it relatively by ``delta`` (-100..100): tries AT-SPI
        Value interface first, falls back to clicking the exact fractional position along a verified slider track
        (never track-clicking buttons/spin-buttons)."""
        t0 = time.perf_counter()
        if percent is None and delta is None:
            return StepResult(epoch, False, "none", reason="slider requires percent or delta")
        pct: float | None = None if delta is not None else max(0.0, min(100.0, float(percent)))  # type: ignore[arg-type]
        res = StepResult(epoch, False, "none")
        intent = Intent(target, epoch, cid_read_gen=cid_read_gen, cid_window=cid_window,
                        fallback_label=fallback_label)
        step_txt = f"slider {target} {int(delta):+d}%" if delta is not None else f"slider {target} -> {round(pct or 0)}%"
        self.bus.emit("step_started", text=step_txt, epoch=epoch)
        pinned = False
        turn_token = 0
        try:
            self.epoch.check(epoch)
            actuator = getattr(self, "actuator", None)
            if actuator is not None and actuator.paused:
                raise Paused("paused: resume required")
            if getattr(self, "watch", None) is not None:
                turn_token = self.begin_turn()
            obs = await self.observe(client, instruction=target)
            res.timings.update({k: v for k, v in obs.timings.items() if k.endswith("_ms") or k == "cache_hit"})
            if obs.client is None:
                res.reason = "no active window"
                return res
            self._refs_pinned += 1
            pinned = True
            if obs.read_gen >= 0:
                cur_rgen = getattr(self.reader, "read_gen", None)
                if cur_rgen is not None and int(cur_rgen) != obs.read_gen:
                    obs = await self.observe(client, instruction=target)
                    res.timings.update({k: v for k, v in obs.timings.items() if k.endswith("_ms") or k == "cache_hit"})
                    if obs.client is None:
                        res.reason = "no active window"
                        return res

            cand: Candidate | None = None
            rejected_role = ""
            action: Action | None = None
            use_a11y = False
            picked: Candidate | None = None
            picked_from_direct = False
            picked_conf = 1.0
            direct_cand, direct_src, clean_text = self._try_direct_candidate(intent, obs, value_only=True)
            ground_intent = intent if clean_text == intent.text else Intent(clean_text, intent.epoch)
            if direct_cand is not None:
                picked = direct_cand
                picked_from_direct = True
                res.timings["decide_ms"] = 0.0
                res.timings["direct_cid" if direct_src == "local-cid" else "exact_match"] = 1.0
            elif obs.candidates and self.decider is not None:
                choice = self._take_pre_resolved(epoch, obs, clean_text)
                if choice is not None:
                    choice = self._apply_decider_floor(choice)
                    res.timings["decide_ms"] = 0.0
                    res.timings["pre_resolved"] = 1.0
                else:
                    t = time.perf_counter()
                    choice, _ref = await self._choose_tier1(bill, clean_text, obs, "slider")
                    res.timings["decide_ms"] = (time.perf_counter() - t) * 1000
                res.usage.append(choice.usage)
                if choice.id is not None:
                    picked = next((c for c in obs.candidates if c.id == choice.id), None)
                    picked_conf = float(choice.confidence)
            if picked is not None:
                if picked.role in VALUE_ROLES:
                    cand = picked
                    res.tier, res.target, res.target_label, res.confidence = (
                        "tier1", cand.rect, cand.describe(), picked_conf,
                    )
                    use_a11y = True
                    if delta is not None:
                        cur_pct: float | None = None
                        if hasattr(self.reader, "read_value_percent"):
                            cur_pct = await asyncio.to_thread(
                                self.reader.read_value_percent, cand.id, expected_gen=obs.read_gen,
                            )
                        if cur_pct is None:
                            cur_pct = _parse_pct_text(cand.value)
                        if cur_pct is None:
                            res.reason = "couldn't read current slider value for relative adjustment"
                            return res
                        pct = max(0.0, min(100.0, cur_pct + float(delta)))
                    assert pct is not None
                    if self.prefer_semantic and hasattr(self.reader, "set_value"):
                        action = SetValue(cand.id, epoch, pct, read_gen=obs.read_gen)
                    elif cand.role == "slider" and obs.geom_ok and \
                            _cand_point_ok(cand, obs.client, self._popup_bounds_for(obs)):
                        pt = self.slider_track_point(cand.rect, pct)
                        action = Click(pt, epoch, target_client=obs.client.address, target_rect=obs.client.rect)
                else:
                    # Never track-click a misresolved button/link/menu item as if it were a slider.
                    rejected_role = picked.role

            if action is None and pct is None:
                res.reason = (f"target is not a slider ({rejected_role})" if rejected_role
                              else "couldn't read current slider value for relative adjustment")
                return res

            if action is None and (cand is None or cand.role == "slider"):
                assert pct is not None
                sl_hint = self._ground_hint(
                    cand, from_direct=picked_from_direct, confidence=picked_conf, obs=obs, fallback="slider track",
                )
                g_click = await self._ground(ground_intent, obs, res, sl_hint, bill)
                if g_click is not None:
                    pt = self.slider_track_point(res.target, pct) if res.target is not None else g_click.point
                    action = Click(pt, epoch, target_client=obs.client.address, target_rect=obs.client.rect)
                    use_a11y = False

            if action is None:
                res.reason = f"target is not a slider ({rejected_role})" if rejected_role else _not_found(res)
                return res
            assert pct is not None

            res.action = action
            if announce:
                self.bus.emit("target", rect=res.target.as_list() if res.target else None, label=res.target_label,
                              tier=res.tier, epoch=epoch)
            self.epoch.check(epoch)
            if mode == "act" and gate is not None:
                watch = getattr(self, "watch", None)
                if watch is not None and hasattr(watch, "suspend"):
                    watch.suspend()
                try:
                    allowed = await gate(res)
                finally:
                    if watch is not None and hasattr(watch, "unsuspend"):
                        watch.unsuspend()
                if not allowed:
                    res.reason = "declined"
                    return res
                self.epoch.check(epoch)
            if mode != "act":
                res.ok, res.reason = True, mode
                return res

            if self.recorder is not None and res.tier != "tier2":
                pt = action.point if isinstance(action, Click) else (
                    self.slider_track_point(res.target, pct) if res.target else None
                )
                self.recorder.capture_async("preclick", obs.client.rect, bbox=res.target, point=pt,
                                            label=f"{res.target_label} -> {round(pct)}%", epoch=epoch)

            pre_sig = ""
            pixels: UiBaseline | None = None
            if settle_mode == "full":
                if use_a11y:
                    pre_sig = obs.screen_hash
                    pixels = self.ui_baseline(obs.client)
                else:
                    pre_sig = await self._sig(obs.client, False, size=VERIFY_SIG_SIZE)
            t = time.perf_counter()
            since = time.monotonic()
            try:
                res.reason = await self.act(action)
            except LookupError as e:
                assert isinstance(action, SetValue) and cand is not None
                res.timings["semantic_fail_ms"] = (time.perf_counter() - t) * 1000
                if cand.role != "slider":
                    res.reason = f"semantic set_value failed ({e}) and '{cand.role}' is not a slider track"
                    return res
                if obs.geom_ok and _cand_point_ok(cand, obs.client, self._popup_bounds_for(obs)):
                    pt = self.slider_track_point(cand.rect, pct)
                    fb: Action | None = Click(pt, epoch, target_client=obs.client.address, target_rect=obs.client.rect)
                else:
                    fb_hint = self._ground_hint(
                        cand, from_direct=picked_from_direct, confidence=picked_conf, obs=obs, fallback="slider track",
                    )
                    g_click = await self._ground(intent, obs, res, fb_hint, bill)
                    if g_click is not None:
                        pt = self.slider_track_point(res.target, pct) if res.target is not None else g_click.point
                        fb = Click(pt, epoch, target_client=obs.client.address, target_rect=obs.client.rect)
                    else:
                        fb = None
                if fb is None:
                    res.reason = f"semantic set_value failed ({e}) and no safe fallback"
                    return res
                self.epoch.check(epoch)
                res.action = fb
                if res.tier == "tier1":
                    res.tier = "tier1-pointer"
                since = time.monotonic()  # after any cloud grounding: only this input's effect counts
                res.reason = await self.act(fb)
            res.timings["act_ms"] = (time.perf_counter() - t) * 1000
            if settle_mode == "none":
                ms, why = 0.0, "skipped"
            elif settle_mode == "fast":
                ms, _ = await asyncio.to_thread(self.events.wait_quiet, 40, 60, since)
                why = "fast"
            else:
                ms, why = await self.settle(obs.client, pre_sig, use_a11y, since, sig_size=VERIFY_SIG_SIZE,
                                            skip_a11y_on_events=terminal)
                if use_a11y and why == "no_change":
                    t_px = time.perf_counter()
                    why = await self._pixels_confirm(obs.client, since, pixels)
                    ms += (time.perf_counter() - t_px) * 1000
            res.timings["settle_ms"], res.settle_reason = ms, why
            if self.recorder is not None:
                self.recorder.capture_async("post", None if why == "target_gone" else obs.client.rect, epoch=epoch)
            res.ok = True
            return res
        except (StaleEpoch, Paused) as e:
            res.reason = f"cancelled: {e}"
            return res
        except GuardFailed as e:
            res.reason = f"guard: {e}"
            return res
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001
            if self.recorder is not None:
                self.recorder.record_exception("engine.set_slider", e, epoch=epoch, target=target)
            res.reason = f"slider failed: {type(e).__name__}: {e}"
            return res
        finally:
            if turn_token:
                self.end_turn(turn_token)
            if pinned:
                self._refs_pinned = max(0, self._refs_pinned - 1)
            res.timings["total_ms"] = (time.perf_counter() - t0) * 1000
            self.bus.emit("step_done", ok=res.ok, tier=res.tier, reason=res.reason, timings=res.timings,
                          usd=sum(u.usd for u in res.usage), epoch=epoch)
            self._rec(
                "engine.step_done", epoch=epoch, ok=res.ok, tier=res.tier, reason=res.reason,
                target=res.target.as_list() if res.target else None, target_label=res.target_label,
                confidence=res.confidence, timings={k: round(v, 1) for k, v in res.timings.items()},
                usd=sum(u.usd for u in res.usage), settle_reason=res.settle_reason,
            )
