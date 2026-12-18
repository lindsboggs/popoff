"""Pre-focus target-window routing: skip the planner round-trip that only emits ``focus_window``.

A cross-window command ("On Chrome, go to espn.com in a new tab" while Wireshark is focused, "Stop the Wireshark
capture" while Chrome is focused) used to cost two planner calls: Round 1 only switched windows (~1.7-1.9 s), and
Round 2 planned on the right window's UI. Hyprland already lists every open window locally, so one closed-set
``gemini-decision-2`` choice (~130-180 ms, ~$0.00003) can tell, before Round 1, whether the command's *first* action
needs a specific other open window in front. When it confidently does, the brain focuses that window first and
Round 1 plans directly on its fresh UI in a single planner call.

The classifier abstains (the planner then decides as before) whenever the command acts on the focused window, needs
an app that is not open, is a desktop-level operation (workspaces, monitors, volume, moving / closing windows,
questions about several windows), is unclear or not a command, picks an app with several open windows, or the call
is below ``PREFOCUS_MIN_CONF`` / errors / times out. No keyword or phrasing rules: the model reads the utterance.
"""
from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..capture.redact import PrivacyPolicy
from ..core.types import Usage
from ..models import registry
from ..models.creds import KeyStore
from ..models.http import ProviderError, Transport, post_json_bounded, stall_timeout
from ..models.registry import ModelSpec

if TYPE_CHECKING:
    from .brain import DeskContext, Win

PREFOCUS_MIN_CONF = 0.80  # below this the planner decides (a wrong pre-focus costs a whole extra round)
PREFOCUS_TIMEOUT_S = 0.8  # the turn never waits longer than this for the verdict (median ~150 ms)
PREFOCUS_STALL_S = 1.0  # transport-level stall bound for the (abandoned-after-timeout) request
EST_PREFOCUS_USD = 0.0005  # conservative spend reserve per call (actual ~$0.00003)
MAX_APP_CHOICES = 24  # most recently focused app groups offered (the Decisions API takes up to 255 options)
_TITLE_MAX = 60
PRIVATE_TITLE_PLACEHOLDER = "[private window]"
_DEFAULT_PRIVACY = PrivacyPolicy()
_PRIVATE_BROWSER_TITLE_RE = re.compile(
    r"(?:^|[\s(\[-])(?:incognito|inprivate|private\s+browsing|private\s+window)(?:$|[\s)\]-])"
    r"|\(\s*private\s*\)"
    r"|[—–-]\s*private\s*$",
    re.I,
)

CURRENT = "CURRENT"
NOT_OPEN = "NOT_OPEN"
DESKTOP = "DESKTOP"
UNCLEAR = "UNCLEAR"
_FIXED = (CURRENT, NOT_OPEN, DESKTOP, UNCLEAR)

# decide_fn(instructions, criteria) -> (ranking [(choice, prob), ...] best first, usage): the model boundary
DecideFn = Callable[[str, dict[str, str]], tuple[list[tuple[str, float]], Usage]]


def prefocus_enabled(env: dict[str, str] | None = None) -> bool:
    """Enabled by default; ``POPOFF_PREFOCUS=0`` turns pre-focus routing off."""
    src = os.environ if env is None else env
    return str(src.get("POPOFF_PREFOCUS", "1")).strip().lower() not in ("0", "false", "no", "off")


@dataclass
class AppGroup:
    key: str
    cls: str
    windows: list[Win]
    same_as_active: bool = False  # another window of the focused app


@dataclass(frozen=True)
class TargetDecision:
    """``prefocus`` True only when one specific other open window is confidently the first action's target."""

    choice: str  # CURRENT | NOT_OPEN | DESKTOP | UNCLEAR | the picked app's class | "" (no call made)
    reason: str  # target | current | not_open | desktop | unclear | low_confidence | ambiguous_multi_window |
    #              same_app_as_active | no_other_windows | no_active_window | disabled | budget | error
    prefocus: bool = False
    window: Win | None = None
    confidence: float = 0.0
    latency_ms: float = 0.0
    usd: float = 0.0
    model: str = ""
    candidates: int = 0  # other-app choices offered
    ranking: list[tuple[str, float]] = field(default_factory=list)  # top choices as (label, prob)
    error: str = ""
    private_window: bool = False

    def to_record(self) -> dict[str, Any]:
        w = self.window
        safe_title = (
            PRIVATE_TITLE_PLACEHOLDER
            if (w is not None and (self.private_window or is_private_window(w)))
            else (w.title[:60] if w is not None else "")
        )
        return {
            "choice": self.choice, "reason": self.reason, "prefocus": self.prefocus,
            "window": ({"cls": w.cls, "title": safe_title, "address": w.address, "workspace": w.workspace}
                       if w is not None else None),
            "confidence": round(self.confidence, 3), "latency_ms": round(self.latency_ms, 1), "usd": self.usd,
            "model": self.model, "candidates": self.candidates,
            "top": [{"choice": c, "prob": round(p, 3)} for c, p in self.ranking[:3]],
            "error": self.error or None,
        }


def _clip(s: str) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= _TITLE_MAX else s[: _TITLE_MAX - 1] + "…"


def is_private_window(win: Win | None, privacy: PrivacyPolicy | None = None) -> bool:
    """True when ``win`` matches PopOff's privacy policy or private/incognito browser window markers."""
    pol = _DEFAULT_PRIVACY if privacy is None else privacy
    if not pol.enabled or win is None:
        return False
    cls_low = (win.cls or "").strip().lower()
    title_low = (win.title or "").strip().lower()
    if cls_low and any(ex in cls_low for ex in pol.exclude_classes):
        return False
    if title_low and any(ex in title_low for ex in pol.exclude_titles):
        return False
    if pol.is_private(win):  # type: ignore[arg-type]
        return True
    return bool(win.title and _PRIVATE_BROWSER_TITLE_RE.search(win.title))


def safe_window_title(win: Win, privacy: PrivacyPolicy | None = None) -> str:
    """Clipped window title safe to send to cloud decision models (redacted for private/incognito windows)."""
    if is_private_window(win, privacy):
        return PRIVATE_TITLE_PLACEHOLDER
    return _clip(win.title)


def app_groups(ctx: DeskContext, max_groups: int = MAX_APP_CHOICES) -> list[AppGroup]:
    """Every open window except the focused one, grouped by app class (most recently focused first)."""
    act = ctx.active
    if act is None:
        return []
    act_cls = act.cls.lower()
    order: list[str] = []
    by_cls: dict[str, list[Win]] = {}
    for w in ctx.windows:
        if (w.address and w.address == act.address) or (not w.address and w.cls == act.cls and w.title == act.title):
            continue
        k = w.cls.lower()
        if k not in by_cls:
            by_cls[k] = []
            order.append(k)
        by_cls[k].append(w)
    groups = []
    for i, k in enumerate(order[:max_groups], start=1):
        ws = by_cls[k]
        groups.append(AppGroup(f"W{i}", ws[0].cls, ws, same_as_active=(k == act_cls)))
    return groups


def _group_text(g: AppGroup, *, privacy: PrivacyPolicy | None = None) -> str:
    if len(g.windows) == 1:
        w = g.windows[0]
        s = f'{g.cls} window "{safe_window_title(w, privacy)}" (workspace {w.workspace})'
    else:
        titles = "; ".join(f'"{safe_window_title(w, privacy)}"' for w in g.windows[:3])
        more = f" and {len(g.windows) - 3} more" if len(g.windows) > 3 else ""
        s = f"{g.cls} ({len(g.windows)} windows: {titles}{more})"
    if g.same_as_active:
        s += " - another window of the focused app"
    return s


def build_question(
    text: str,
    ctx: DeskContext,
    groups: list[AppGroup],
    *,
    privacy: PrivacyPolicy | None = None,
) -> tuple[str, dict[str, str]]:
    act = ctx.active
    assert act is not None
    focused = f'{act.cls} "{safe_window_title(act, privacy)}"'
    instr = (
        f'A user controlling their Linux desktop by voice said: "{text}"\n'
        f"Focused window right now: {focused}.\n"
        "Which window has to be in front for the FIRST action this command needs? If the command involves several "
        "apps (for example copying from one app and pasting into another), pick the app where it STARTS, never a "
        "later one. Pick CURRENT when it acts on the focused window or names no other specific app. Pick NOT_OPEN "
        "when the app it means is not in the list (it has to be launched first). Pick DESKTOP for desktop-level "
        "operations that need no window in front (workspaces, monitors, system or per-app volume / mute, moving, "
        "resizing, closing or minimizing a window, questions about several windows or screens). Pick UNCLEAR when "
        "the target is ambiguous or it is not a command for the computer."
    )
    criteria: dict[str, str] = {
        CURRENT: f"The focused window ({focused}): the command acts on what is already in front, or names no "
                 "other specific app",
    }
    for g in groups:
        criteria[g.key] = _group_text(g, privacy=privacy)
    criteria[NOT_OPEN] = "An app that is not open in this list: it has to be launched or opened first"
    criteria[DESKTOP] = ("The desktop itself (workspaces, monitors, volume, moving / resizing / closing a window, "
                         "questions about several windows or screens): no particular window needs to be in front")
    criteria[UNCLEAR] = "Ambiguous which window it starts in, or not a command for the computer"
    return instr, criteria


class TargetWindowRouter:
    """Closed-set ``gemini-decision-2`` (or ``openai-luna-decisions``) choice of the first action's target window."""

    def __init__(self, keys: KeyStore | None = None, transport: Transport | None = None, *,
                 model_id: str = registry.DEFAULT_DECIDER, decide_fn: DecideFn | None = None, spend: Any = None,
                 enabled: bool = True, min_conf: float = PREFOCUS_MIN_CONF,
                 timeout_s: float = PREFOCUS_TIMEOUT_S, privacy: PrivacyPolicy | None = None) -> None:
        self.keys = keys
        self.t = transport
        self.model_id = model_id
        self.spec: ModelSpec | None = registry.REGISTRY.get(model_id)
        self._decide_fn = decide_fn
        self.spend = spend
        self.enabled = enabled
        self.min_conf = min_conf
        self.timeout_s = timeout_s
        self._privacy = privacy

    @property
    def privacy(self) -> PrivacyPolicy:
        if self._privacy is not None:
            return self._privacy
        try:
            return PrivacyPolicy.load()
        except Exception:  # noqa: BLE001
            return _DEFAULT_PRIVACY

    def _headers(self, spec: ModelSpec) -> dict[str, str]:
        k = self.keys.get(spec.provider) if self.keys is not None else None
        if k is None:
            raise ProviderError(f"no {spec.provider} key")
        if spec.style == "gemini_decisions":
            return {"x-goog-api-key": k.reveal()}
        return {"authorization": f"Bearer {k.reveal()}"}

    def _call(self, instr: str, criteria: dict[str, str]) -> tuple[list[tuple[str, float]], Usage]:
        if self._decide_fn is not None:
            return self._decide_fn(instr, criteria)
        spec = self.spec
        if spec is None or self.t is None or self.keys is None:
            raise ProviderError("target-window decider unavailable")
        if spec.style == "gemini_decisions":
            payload: dict[str, Any] = {
                "model": spec.model,
                "input": [{"type": "text", "text": instr}],
                "questions": {"target": {"type": "choice", "instructions": instr, "criteria": criteria}},
            }
        else:
            payload = {
                "model": spec.model,
                "input": [{"role": "user", "content": [{"type": "input_text", "text": instr}]}],
                "questions": [{"type": "choice", "name": "target", "instructions": instr,
                               "choices": [{"value": k, "description": v} for k, v in criteria.items()]}],
            }
        data, ttfb, total = post_json_bounded(self.t, spec.endpoint, self._headers(spec), payload,
                                             stall_timeout(PREFOCUS_STALL_S))
        if spec.style == "gemini_decisions":
            ans = (data.get("answers") or {}).get("target") or {}
            probs = ans.get("probabilities") or {}
            ranking = sorted(((str(k), float(v)) for k, v in probs.items()), key=lambda kv: -kv[1])
            u = data.get("usage") or {}
            inp = int(u.get("total_input_tokens") or u.get("input_tokens") or 0)
            usage = Usage(spec.id, inp, 0, 0, spec.price.usd(inp, 0, 0), ttfb, total)
        else:
            answers = data.get("answers") or []
            ans = next((a for a in answers if isinstance(a, dict) and a.get("name") == "target"),
                       answers[0] if answers else {})
            if ans.get("type") == "refusal":
                raise ProviderError(f"{spec.id} refused", billed=True)
            ranking = sorted(((str(p.get("value")), float(p.get("probability") or 0.0))
                              for p in ans.get("probabilities") or [] if isinstance(p, dict)),
                             key=lambda kv: -kv[1])
            u = data.get("usage") or {}
            inp = int(u.get("input_tokens") or 0)
            cached = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
            out = int(u.get("output_tokens") or 0)
            usage = Usage(spec.id, inp, out, cached, spec.price.usd(inp, cached, out), ttfb, total)
        if not ranking and ans.get("choice") is not None:
            ranking = [(str(ans["choice"]), float(ans.get("confidence") or 1.0))]
        if not ranking:
            raise ProviderError(f"{spec.id} returned no target choice", usage=usage, billed=True)
        return ranking, usage

    def decide(self, text: str, ctx: DeskContext) -> TargetDecision:
        """Blocking (run it via ``asyncio.to_thread``). Never raises: every failure is an abstaining decision."""
        t0 = time.perf_counter()

        def ms() -> float:
            return (time.perf_counter() - t0) * 1000

        if not self.enabled:
            return TargetDecision("", "disabled")
        if ctx.active is None:
            return TargetDecision("", "no_active_window")
        groups = app_groups(ctx)
        if not groups:
            return TargetDecision("", "no_other_windows")
        if self.spend is not None and getattr(self.spend, "exhausted", False):
            return TargetDecision("", "budget", candidates=len(groups))
        source = f"prefocus-{self.model_id}"
        held = 0.0
        if self.spend is not None:
            try:
                held = self.spend.reserve(EST_PREFOCUS_USD, source)
            except Exception:  # noqa: BLE001 - BudgetExceeded: the planner decides as before
                return TargetDecision("", "budget", candidates=len(groups))
        pol = self.privacy
        instr, criteria = build_question(text, ctx, groups, privacy=pol)
        try:
            ranking, usage = self._call(instr, criteria)
        except Exception as e:  # noqa: BLE001 - network / key / malformed reply: never cost the turn
            u = getattr(e, "usage", None)
            if self.spend is not None and held > 0:
                self.spend.settle(held, u.usd if u is not None else 0.0, source)
            return TargetDecision("", "error", latency_ms=ms(), usd=u.usd if u is not None else 0.0,
                                  model=self.model_id, candidates=len(groups), error=f"{type(e).__name__}: {e}"[:160])
        if self.spend is not None and held > 0:
            self.spend.settle(held, usage.usd, source)
        by_key = {g.key: g for g in groups}
        label = {g.key: g.cls for g in groups}
        named = [(label.get(k, k), p) for k, p in ranking]
        top, conf = ranking[0]
        common = dict(confidence=conf, latency_ms=ms(), usd=usage.usd, model=self.model_id,
                      candidates=len(groups), ranking=named)
        g = by_key.get(top)
        if g is None:
            reason = top.lower() if top in _FIXED else "unclear"
            return TargetDecision(top if top in _FIXED else UNCLEAR, reason, **common)
        if conf < self.min_conf:
            return TargetDecision(g.cls, "low_confidence", **common)
        if g.same_as_active:
            return TargetDecision(g.cls, "same_app_as_active", **common)
        if len(g.windows) != 1:
            return TargetDecision(g.cls, "ambiguous_multi_window", **common)
        picked = g.windows[0]
        return TargetDecision(
            g.cls, "target", prefocus=True, window=picked,
            private_window=is_private_window(picked, pol), **common,
        )
