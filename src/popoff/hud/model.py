"""HUD view model: engine events in, pill bar + multi-monitor overlay annotations out.

Zero GTK imports here so every state transition, verbal styling override, checklist update,
annotation expiry, and crash-recovery snapshot is unit-tested directly; ``app.py`` and
``canvas.py`` only render a ``HudView``.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from ..config import DEFAULT_PLANNER, PLANNER_LABELS, PLANNERS, next_planner, normalize_planner

BADGES = {
    "muted": "Muted",
    "idle": "Muted",
    "listening": "Listening",
    "dictating": "Dictating",
    "thinking": "Thinking",
    "acting": "Acting",
    "paused_by_human": "Paused",
    "confirm": "Confirm",
    "error": "Error",
}
PAUSED_SUB = "You have control"
RING_HOLD_S = 0.6  # a target ring stays fully lit this long, then fades
RING_FADE_S = 0.3
OVERLAY_FADE_S = 0.3
SAY_S = 3.0
SAY_HOLD_S = 1.0  # a fresh card ("Stopped") wins over a live partial this long, so a trailing "stop" can't bury it
SAY_ALERT_HOLD_S = 2.0  # a fresh say wins over the next request's heard text / action phrase at least this long

SUB_MAX = 80  # brief status pill subtitle cap; long/styled answers promote to rich multi-line cards
ANSWER_CARD_MIN_MS = 14_000  # a rich answer card fades after this (its X still dismisses it early)
ANSWER_CARD_MAX_MS = 30_000
ANSWER_CARD_MS_PER_CHAR = 60  # ~16 chars/s reading pace: long answers stay up longer, up to the max
SAY_CARD_ID = "say-card"
_SAY_CARD_ALIASES = frozenset({SAY_CARD_ID, "answer", "card", "answer card", "say", "reply"})

RGBA = tuple[float, float, float, float]

NAMED_COLORS: dict[str, str] = {
    "red": "#FF5C6C",
    "crimson": "#E11D48",
    "coral": "#FF784E",
    "orange": "#FB923C",
    "amber": "#FBBF24",
    "gold": "#F5C451",
    "yellow": "#FDE047",
    "lime": "#A3E635",
    "green": "#34D399",
    "emerald": "#10B981",
    "mint": "#34E096",
    "teal": "#2DD4BF",
    "cyan": "#38BDF8",
    "sky": "#60A5FA",
    "blue": "#3B82F6",
    "indigo": "#818CF8",
    "violet": "#A78BFA",
    "purple": "#C084FC",
    "magenta": "#F472B6",
    "pink": "#F472B6",
    "rose": "#FB7185",
    "white": "#F8FAFC",
    "silver": "#E2E8F0",
    "light": "#E2E8F0",
    "gray": "#94A3B8",
    "grey": "#94A3B8",
    "slate": "#1E293B",
    "navy": "#0F172A",
    "dark": "#0F1117",
    "charcoal": "#131620",
    "black": "#05070B",
}

SIZE_SCALES: dict[str, float] = {
    "xs": 0.75,
    "small": 0.85,
    "sm": 0.85,
    "normal": 1.0,
    "md": 1.0,
    "medium": 1.0,
    "large": 1.3,
    "lg": 1.3,
    "xl": 1.5,
    "huge": 1.65,
    "xxl": 2.0,
}

VALID_ANCHORS = (
    "top",
    "center",
    "bottom",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
    "near_target",
)
VALID_BAR_ANCHORS = ("top-left", "top-center", "top-right")
VALID_CHECKLIST_STATUSES = ("pending", "active", "done", "failed", "skipped")

_RGBA_RE = re.compile(
    r"rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)$",
    re.IGNORECASE,
)


def answer_card_ms(text: str) -> int:
    """How long a rich answer card stays readable before fading (scales with its length)."""
    return max(ANSWER_CARD_MIN_MS, min(ANSWER_CARD_MAX_MS, len(text) * ANSWER_CARD_MS_PER_CHAR))


def clip(text: str, n: int = SUB_MAX, keep_tail: bool = False) -> str:
    """At most ``n`` chars, cut on a word boundary (``…`` marks the cut); ``keep_tail`` keeps the newest words."""
    text = " ".join(text.split())
    if len(text) <= n:
        return text
    if keep_tail:
        tail = text[-(n - 1):]
        sp = tail.find(" ")
        return "…" + (tail[sp + 1:] if 0 <= sp <= (n - 1) * 2 // 3 else tail).lstrip()
    cut = text[:n - 1]
    sp = cut.rfind(" ")
    return (cut[:sp] if sp >= n // 3 else cut).rstrip(" ,;:-—–") + "…"


def confirm_text(action: str) -> str:
    return f'{clip(action, 32)} — say "yes" or press Super+KP_Enter to cancel'


def metrics_text(ms: float, usd: float) -> str:
    cost = f"${usd:.4f}" if 0 < usd < 0.001 else f"${usd:.3f}"  # sub-tenth-cent sessions still show a figure
    return f"{int(round(ms))} ms · {cost}"


# The bar's always-visible latency / spend meter: a muted placeholder until the first turn reports, and a slot pinned
# to the widest figure it is sized for (wider figures ellipsize at the start, keeping the session cost in view).
METRICS_PLACEHOLDER = "— ms · $0.000"
METRICS_SLOT_TEXTS = frozenset({METRICS_PLACEHOLDER, metrics_text(99999, 99.999), metrics_text(88888, 88.888),
                                metrics_text(99999, 0.0009)})


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def parse_color(value: Any) -> RGBA | None:
    """Parse named colors, hex (#rgb/#rgba/#rrggbb/#rrggbbaa), rgb()/rgba(), or 3/4-tuples into 0..1 RGBA."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) in (3, 4):
        try:
            nums = [float(x) for x in value]
        except (TypeError, ValueError):
            return None
        if any(x > 1.0 for x in nums[:3]):
            r, g, b = (x / 255.0 for x in nums[:3])
            a = nums[3] / 255.0 if len(nums) == 4 and nums[3] > 1.0 else (nums[3] if len(nums) == 4 else 1.0)
        else:
            r, g, b = nums[:3]
            a = nums[3] if len(nums) == 4 else 1.0
        return (_clamp01(r), _clamp01(g), _clamp01(b), _clamp01(a))
    if not isinstance(value, str):
        return None
    s = value.strip().lower()
    if not s:
        return None
    if s == "transparent":
        return (0.0, 0.0, 0.0, 0.0)
    if s in NAMED_COLORS:
        s = NAMED_COLORS[s].lower()
    if s.startswith("#"):
        hx = s[1:]
        try:
            if len(hx) in (3, 4):
                r = int(hx[0] * 2, 16) / 255.0
                g = int(hx[1] * 2, 16) / 255.0
                b = int(hx[2] * 2, 16) / 255.0
                a = int(hx[3] * 2, 16) / 255.0 if len(hx) == 4 else 1.0
                return (r, g, b, a)
            if len(hx) in (6, 8):
                r = int(hx[0:2], 16) / 255.0
                g = int(hx[2:4], 16) / 255.0
                b = int(hx[4:6], 16) / 255.0
                a = int(hx[6:8], 16) / 255.0 if len(hx) == 8 else 1.0
                return (r, g, b, a)
        except ValueError:
            return None
    m = _RGBA_RE.match(s)
    if m:
        r, g, b = float(m.group(1)), float(m.group(2)), float(m.group(3))
        if max(r, g, b) > 1.0:
            r, g, b = r / 255.0, g / 255.0, b / 255.0
        a = float(m.group(4)) if m.group(4) is not None else 1.0
        if a > 1.0:
            a = a / 255.0
        return (_clamp01(r), _clamp01(g), _clamp01(b), _clamp01(a))
    return None


def parse_font_scale(size: Any = None, font_scale: Any = None, current: float = 1.0) -> float:
    """Resolve ``font_scale`` or ``size`` (small/normal/large/huge/bigger/smaller or float) clamped to [0.6, 3.0]."""
    val = font_scale if font_scale is not None else size
    if val is None:
        return current
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return max(0.6, min(3.0, float(val)))
    if isinstance(val, str):
        s = val.strip().lower()
        if s in SIZE_SCALES:
            return SIZE_SCALES[s]
        if s in ("bigger", "larger", "up", "+"):
            return max(0.6, min(3.0, round(current * 1.25, 2)))
        if s in ("smaller", "down", "-"):
            return max(0.6, min(3.0, round(current / 1.25, 2)))
        try:
            return max(0.6, min(3.0, float(s)))
        except ValueError:
            return current
    return current


def normalize_anchor(anchor: Any, default: str = "top") -> str:
    if not isinstance(anchor, str) or not anchor.strip():
        return default
    a = anchor.strip().lower().replace("-", "_").replace(" ", "_")
    return a if a in VALID_ANCHORS else default


def normalize_bar_anchor(anchor: Any, default: str = "top-center") -> str:
    if not isinstance(anchor, str) or not anchor.strip():
        return default
    a = anchor.strip().lower().replace("_", "-").replace(" ", "-")
    aliases = {"left": "top-left", "center": "top-center", "centre": "top-center", "right": "top-right"}
    a = aliases.get(a, a)
    return a if a in VALID_BAR_ANCHORS else default


def normalize_hud_planner(value: Any, default: str = DEFAULT_PLANNER) -> str:
    return normalize_planner(value) or default


def next_hud_planner(current: str) -> str:
    return next_planner(current)


def _as_rect(v: Any) -> tuple[int, int, int, int] | None:
    if isinstance(v, (list, tuple)) and len(v) == 4:
        try:
            return (int(v[0]), int(v[1]), int(v[2]), int(v[3]))
        except (TypeError, ValueError):
            return None
    return None


def _as_point(v: Any) -> tuple[int, int] | None:
    if isinstance(v, (list, tuple)) and len(v) == 2:
        try:
            return (int(v[0]), int(v[1]))
        except (TypeError, ValueError):
            return None
    return None


def _normalize_kind(kind: Any) -> str:
    k = str(kind or "ring").strip().lower()
    aliases = {
        "badge": "step",
        "step_badge": "step",
        "pin": "step",
        "text": "card",
        "answer": "card",
        "explanation": "card",
        "box": "highlight",
        "rect": "highlight",
        "bounds": "highlight",
    }
    return aliases.get(k, k)


@dataclass(frozen=True)
class OverlayStyle:
    fg: str | None = None
    bg: str | None = None
    font_scale: float = 1.0
    anchor: str = "top"
    anchor_point: tuple[int, int] | None = None

    def fg_rgba(self, default: RGBA) -> RGBA:
        return parse_color(self.fg) or default

    def bg_rgba(self, default: RGBA) -> RGBA:
        return parse_color(self.bg) or default

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"font_scale": self.font_scale, "anchor": self.anchor}
        if self.fg is not None:
            out["fg"] = self.fg
        if self.bg is not None:
            out["bg"] = self.bg
        if self.anchor_point is not None:
            out["anchor_point"] = list(self.anchor_point)
        return out

    @classmethod
    def from_mapping(cls, d: dict[str, Any], base: OverlayStyle | None = None) -> OverlayStyle:
        b = base or cls()
        fg = b.fg
        if "fg" in d:
            fg = str(d["fg"]) if d["fg"] is not None else None
        elif "color" in d and d["color"] is not None:
            fg = str(d["color"])
        bg = b.bg
        if "bg" in d:
            bg = str(d["bg"]) if d["bg"] is not None else None
        elif "background" in d and d["background"] is not None:
            bg = str(d["background"])
        scale = parse_font_scale(d.get("size"), d.get("font_scale"), current=b.font_scale)
        anchor = normalize_anchor(d.get("anchor"), default=b.anchor) if "anchor" in d else b.anchor
        ap = b.anchor_point
        if "anchor_point" in d:
            ap = _as_point(d["anchor_point"])
        elif "x" in d and "y" in d and d["x"] is not None and d["y"] is not None:
            try:
                ap = (int(d["x"]), int(d["y"]))
            except (TypeError, ValueError):
                pass
        return cls(fg=fg, bg=bg, font_scale=scale, anchor=anchor, anchor_point=ap)


@dataclass
class ChecklistItem:
    id: str
    text: str
    status: str = "pending"  # pending | active | done | failed | skipped

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "status": self.status}

    @classmethod
    def from_any(cls, raw: Any, idx: int) -> ChecklistItem:
        if isinstance(raw, cls):
            return cls(raw.id, raw.text, raw.status)
        if isinstance(raw, str):
            return cls(id=f"item-{idx + 1}", text=raw, status="pending")
        if isinstance(raw, dict):
            item_id = str(raw.get("id") or f"item-{idx + 1}")
            text = str(raw.get("text") or raw.get("label") or "")
            if "status" in raw and raw["status"]:
                st = str(raw["status"]).strip().lower()
                if st not in VALID_CHECKLIST_STATUSES:
                    st = "pending"
            elif raw.get("done") is True:
                st = "done"
            else:
                st = "pending"
            return cls(id=item_id, text=text, status=st)
        return cls(id=f"item-{idx + 1}", text=str(raw), status="pending")


@dataclass
class Annotation:
    """One persistent or timed overlay item rendered on the global multi-monitor canvas."""

    id: str
    kind: str  # circle | ring | arrow | highlight | spotlight | step | card | checklist
    t0: float = 0.0
    rect: tuple[int, int, int, int] | None = None
    point: tuple[int, int] | None = None
    radius: int | None = None
    from_pt: tuple[int, int] | None = None
    to_pt: tuple[int, int] | None = None
    shape: str = "rounded"  # rounded | circle
    label: str = ""
    title: str = ""
    text: str = ""
    step: int | str | None = None
    items: tuple[ChecklistItem, ...] = ()
    duration_ms: int = 0  # 0 = persistent until cleared or dismissed via X
    dismissible: bool = True
    monitor: str | None = None
    style: OverlayStyle = field(default_factory=OverlayStyle)
    dim_alpha: float = 0.48
    scroll_y: int = 0

    def alpha(self, now: float) -> float:
        if self.duration_ms <= 0:
            return 1.0
        dt = now - self.t0
        hold_s = self.duration_ms / 1000.0
        if dt <= hold_s:
            return 1.0
        return max(0.0, 1.0 - (dt - hold_s) / OVERLAY_FADE_S)

    @property
    def persistent(self) -> bool:
        return self.duration_ms <= 0

    def target_point(self) -> tuple[int, int] | None:
        if self.point is not None:
            return self.point
        if self.rect is not None:
            x, y, w, h = self.rect
            return (x + w // 2, y + h // 2)
        if self.to_pt is not None:
            return self.to_pt
        if self.from_pt is not None:
            return self.from_pt
        if self.style.anchor_point is not None:
            return self.style.anchor_point
        return None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "shape": self.shape,
            "label": self.label,
            "title": self.title,
            "text": self.text,
            "duration_ms": self.duration_ms,
            "dismissible": self.dismissible,
            "dim_alpha": self.dim_alpha,
            "scroll_y": self.scroll_y,
            "style": self.style.to_dict(),
        }
        if self.rect is not None:
            d["rect"] = list(self.rect)
        if self.point is not None:
            d["point"] = list(self.point)
        if self.radius is not None:
            d["radius"] = self.radius
        if self.from_pt is not None:
            d["from_pt"] = list(self.from_pt)
        if self.to_pt is not None:
            d["to_pt"] = list(self.to_pt)
        if self.step is not None:
            d["step"] = self.step
        if self.items:
            d["items"] = [it.to_dict() for it in self.items]
        if self.monitor is not None:
            d["monitor"] = self.monitor
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any], now: float, default_id: str = "ann") -> Annotation:
        kind = _normalize_kind(d.get("kind") or d.get("ann_kind") or d.get("type"))
        ann_id = str(d.get("id") or default_id)
        style_src = dict(d.get("style") or {}) if isinstance(d.get("style"), dict) else {}
        for k in ("fg", "color", "bg", "background", "font_scale", "size", "anchor", "anchor_point", "x", "y"):
            if k in d and k not in style_src:
                style_src[k] = d[k]
        default_anchor = "top_right" if kind == "checklist" else ("near_target" if (d.get("rect") or d.get("point")) and kind == "card" else "top")
        base_style = OverlayStyle(anchor=default_anchor)
        style = OverlayStyle.from_mapping(style_src, base=base_style)

        items_raw = d.get("items") or ()
        items = tuple(ChecklistItem.from_any(it, idx) for idx, it in enumerate(items_raw))

        duration_ms = int(d.get("duration_ms") or 0)
        if "duration_ms" not in d and d.get("ttl") is not None:
            duration_ms = max(0, int(float(d["ttl"]) * 1000))
        if d.get("persistent") is True:
            duration_ms = 0

        point = _as_point(d.get("point"))
        if point is None and "cx" in d and "cy" in d:
            try:
                point = (int(d["cx"]), int(d["cy"]))
            except (TypeError, ValueError):
                pass
        if point is None and kind in ("circle", "step") and "x" in d and "y" in d:
            try:
                point = (int(d["x"]), int(d["y"]))
            except (TypeError, ValueError):
                pass

        from_pt = _as_point(d.get("from_pt") or d.get("from") or d.get("origin"))
        to_pt = _as_point(d.get("to_pt") or d.get("to") or d.get("target"))

        radius = int(d["radius"]) if d.get("radius") is not None else None
        shape = str(d.get("shape") or ("circle" if kind == "circle" else "rounded")).lower()

        return cls(
            id=ann_id,
            kind=kind,
            t0=now,
            rect=_as_rect(d.get("rect")),
            point=point,
            radius=radius,
            from_pt=from_pt,
            to_pt=to_pt,
            shape=shape,
            label=str(d.get("label") or ""),
            title=str(d.get("title") or ""),
            text=str(d.get("text") or ""),
            step=d.get("step") if d.get("step") is not None else d.get("number"),
            items=items,
            duration_ms=duration_ms,
            dismissible=bool(d.get("dismissible", True)),
            monitor=str(d["monitor"]) if d.get("monitor") else None,
            style=style,
            dim_alpha=_clamp01(float(d.get("dim_alpha", 0.48))),
            scroll_y=max(0, int(d.get("scroll_y") or 0)),
        )


@dataclass
class Ring:
    rect: tuple[int, int, int, int]
    kind: str  # target | confirm
    t0: float
    label: str = ""

    def alpha(self, now: float) -> float:
        if self.kind == "confirm":
            return 1.0
        dt = now - self.t0
        if dt <= RING_HOLD_S:
            return 1.0
        return max(0.0, 1.0 - (dt - RING_HOLD_S) / RING_FADE_S)


def annotation_belongs_to_monitor(
    ann: Annotation,
    mon_name: str,
    mon_rect: tuple[int, int, int, int],
    fallback_monitor: bool,
) -> bool:
    """Decide whether ``ann`` should be drawn on the monitor with name ``mon_name`` and global ``mon_rect``.

    Shared single source of truth between ``hud/canvas.py`` (rendering) and ``hud/process.py`` (screenshot
    suppression), so positioned annotations on unfocused monitors suppress everywhere they render and only
    genuinely unpositioned annotations fall back to the focused monitor.
    """
    mx, my, mw, mh = mon_rect
    if ann.monitor:
        return ann.monitor == mon_name
    pt = ann.target_point()
    if pt is not None:
        px, py = pt
        if mx <= px < mx + mw and my <= py < my + mh:
            return True
        if ann.rect is not None:
            rx, ry, rw, rh = ann.rect
            return rx < mx + mw and rx + rw > mx and ry < my + mh and ry + rh > my
        return False
    return fallback_monitor


def annotation_monitors(
    ann: Annotation,
    mons: dict[str, Any],
    fallback_name: str | None = None,
) -> list[tuple[str, Any]]:
    """Return every ``(mon_name, mon_rect)`` in ``mons`` where ``ann`` renders per ``annotation_belongs_to_monitor``."""
    if not mons:
        return []
    eff_fallback = fallback_name if (fallback_name and fallback_name in mons) else next(iter(mons))
    matched: list[tuple[str, Any]] = []
    for name, r in mons.items():
        rect_tuple = (int(r.x), int(r.y), int(r.w), int(r.h)) if hasattr(r, "x") else (int(r[0]), int(r[1]), int(r[2]), int(r[3]))
        if annotation_belongs_to_monitor(ann, name, rect_tuple, fallback_monitor=(name == eff_fallback)):
            matched.append((name, r))
    return matched


@dataclass
class HudView:
    state: str
    badge: str
    subtitle: str
    metrics: str | None
    ring: Ring | None
    hidden: bool  # screenshot suppression in force on the overlay canvases (rings, cards, annotations)
    passthrough: bool = False  # temporary empty pointer input regions for PopOff's own pointer actions
    annotations: tuple[Annotation, ...] = ()
    focused_monitor: str | None = None
    bar_anchor: str = "top-center"
    text_input_open: bool = False
    tts_enabled: bool = False
    planner: str = DEFAULT_PLANNER
    planner_label: str = PLANNER_LABELS[DEFAULT_PLANNER]
    show_stop: bool = False
    is_muted: bool = True
    error_msg: str = ""
    pill_hidden: bool = False  # screenshot suppression in force on the floating bar + caption surface


@dataclass
class HudModel:
    state: str = "muted"
    partial: str = ""
    heard: str = ""
    action: str = ""
    confirm: str = ""
    say: str = ""
    say_until: float = 0.0
    say_hold_until: float = 0.0
    # while thinking / acting a status alert ("Slow response — retrying", "Couldn't hear that", the previous
    # request's failure) outranks the heard text / action phrase until this time, and for as long as nothing newer
    # (a new heard / action) arrived after it
    say_alert_until: float = 0.0
    _status_tick: int = 0  # bumped by every heard / action / say: which one is newest
    _say_tick: int = 0
    _activity_tick: int = 0
    error_msg: str = ""
    metrics: str | None = None
    ring: Ring | None = None
    hides: set[int] = field(default_factory=set)  # hides covering the overlay canvases
    pill_hides: set[int] = field(default_factory=set)  # hides covering the floating bar + caption surface
    passthroughs: set[int] = field(default_factory=set)
    annotations: dict[str, Annotation] = field(default_factory=dict)
    focused_monitor: str | None = None
    bar_anchor: str = "top-center"
    text_input_open: bool = False
    tts_enabled: bool = False
    planner: str = DEFAULT_PLANNER
    _seq: int = 0
    _last_annotation_id: str | None = None
    _last_say: str = ""
    _last_say_style: OverlayStyle | None = None

    def _next_id(self, prefix: str = "ann") -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    def add_annotation(self, data: dict[str, Any], now: float | None = None) -> Annotation:
        now = time.monotonic() if now is None else now
        ann_id = str(data.get("id") or self._next_id(_normalize_kind(data.get("kind"))))
        ann = Annotation.from_dict({**data, "id": ann_id}, now=now, default_id=ann_id)
        self.annotations[ann.id] = ann
        self._last_annotation_id = ann.id
        return ann

    def update_annotation(
        self,
        data: dict[str, Any],
        now: float | None = None,
        *,
        promote_say: bool = False,
    ) -> Annotation | None:
        now = time.monotonic() if now is None else now
        self._prune_expired(now)
        raw_id = str(data.get("id") or "").strip()
        wants_say_card = False
        if raw_id:
            if raw_id not in self.annotations and raw_id.lower() in _SAY_CARD_ALIASES:
                ann_id = SAY_CARD_ID
                wants_say_card = True
            else:
                ann_id = raw_id
                wants_say_card = (ann_id == SAY_CARD_ID)
        else:
            ann_id = self._last_annotation_id or (next(reversed(self.annotations)) if self.annotations else "")
        style_src = dict(data.get("style") or {}) if isinstance(data.get("style"), dict) else {}
        for k in ("fg", "color", "bg", "background", "font_scale", "size", "anchor", "anchor_point", "x", "y"):
            if k in data and k not in style_src:
                style_src[k] = data[k]
        ann = self.annotations.get(ann_id)
        if ann is None:
            can_promote = wants_say_card or (not raw_id and not self.annotations)
            if can_promote and (promote_say or bool(style_src)):
                say_text = self.say or self._last_say
                if say_text:
                    card_data = dict(data)
                    card_data["id"] = SAY_CARD_ID
                    card_data["kind"] = "card"
                    card_data["text"] = say_text
                    if self._last_say_style is not None:
                        merged = OverlayStyle.from_mapping(style_src, base=self._last_say_style)
                        card_data["style"] = merged.to_dict()
                    if "duration_ms" not in card_data and "ttl" not in card_data and not card_data.get("persistent"):
                        card_data["duration_ms"] = answer_card_ms(say_text)
                    ann = self.add_annotation(card_data, now=now)
                    self._last_say = say_text
                    self._last_say_style = ann.style
                    if self.say == say_text:
                        # Clear duplicate unstyled caption under the steady bar once promoted to a styled card
                        self.say = ""
                        self.say_until = 0.0
                        self.say_hold_until = 0.0
                        self.say_alert_until = 0.0
                    return ann
            return None
        if style_src:
            ann.style = OverlayStyle.from_mapping(style_src, base=ann.style)
        if "text" in data and data["text"] is not None:
            ann.text = str(data["text"])
        if "title" in data and data["title"] is not None:
            ann.title = str(data["title"])
        if "label" in data and data["label"] is not None:
            ann.label = str(data["label"])
        if "rect" in data:
            ann.rect = _as_rect(data["rect"])
        if "point" in data:
            ann.point = _as_point(data["point"])
        if "from_pt" in data or "from" in data:
            ann.from_pt = _as_point(data.get("from_pt") or data.get("from"))
        if "to_pt" in data or "to" in data:
            ann.to_pt = _as_point(data.get("to_pt") or data.get("to"))
        if "duration_ms" in data and data["duration_ms"] is not None:
            ann.duration_ms = int(data["duration_ms"])
            ann.t0 = now
        elif "ttl" in data and data["ttl"] is not None:
            ann.duration_ms = max(0, int(float(data["ttl"]) * 1000))
            ann.t0 = now
        elif data.get("persistent") is True:
            ann.duration_ms = 0
        elif ann.duration_ms > 0:
            # Refresh timed annotation expiry on restyle/update so restyled cards stay visible for a full TTL
            ann.t0 = now
        if "monitor" in data:
            ann.monitor = str(data["monitor"]) if data["monitor"] else None
        if "items" in data and data["items"] is not None:
            ann.items = tuple(ChecklistItem.from_any(it, idx) for idx, it in enumerate(data["items"]))
        if "scroll_y" in data and data["scroll_y"] is not None:
            ann.scroll_y = max(0, int(data["scroll_y"]))
        if ann.id == SAY_CARD_ID:
            self._last_say_style = ann.style
            if ann.text:
                self._last_say = ann.text
        self._last_annotation_id = ann.id
        return ann

    def update_checklist_item(self, data: dict[str, Any]) -> Annotation | None:
        ann_id = str(data.get("id") or data.get("checklist_id") or "")
        ann: Annotation | None = None
        if ann_id:
            ann = self.annotations.get(ann_id)
        else:
            for cand in reversed(list(self.annotations.values())):
                if cand.kind == "checklist":
                    ann = cand
                    break
        if ann is None or ann.kind != "checklist":
            return None
        item_id = str(data.get("item_id") or data.get("item") or "")
        if not item_id:
            return None
        new_items: list[ChecklistItem] = []
        matched = False
        for it in ann.items:
            if it.id == item_id:
                matched = True
                status = it.status
                if "status" in data and data["status"]:
                    st = str(data["status"]).strip().lower()
                    if st in VALID_CHECKLIST_STATUSES:
                        status = st
                elif "done" in data:
                    status = "done" if data["done"] else "pending"
                text = str(data["text"]) if data.get("text") is not None else it.text
                new_items.append(ChecklistItem(it.id, text, status))
            else:
                new_items.append(it)
        if not matched and data.get("text"):
            st = str(data.get("status") or ("done" if data.get("done") else "pending")).lower()
            if st not in VALID_CHECKLIST_STATUSES:
                st = "pending"
            new_items.append(ChecklistItem(item_id, str(data["text"]), st))
        ann.items = tuple(new_items)
        return ann

    def clear_annotation(self, ann_id: str) -> bool:
        key = str(ann_id)
        removed = self.annotations.pop(key, None) is not None
        if key == SAY_CARD_ID:
            self._last_say = ""
            self._last_say_style = None
        if self._last_annotation_id == key:
            self._last_annotation_id = next(reversed(self.annotations), None)
        return removed

    def clear_all_annotations(self) -> int:
        n = len(self.annotations)
        self.annotations.clear()
        self._last_annotation_id = None
        self._last_say = ""
        self._last_say_style = None
        return n

    def export_snapshot(self, now: float | None = None) -> dict[str, Any]:
        """Serialize current live HUD state + persistent overlays for crash-recovery replay."""
        now = time.monotonic() if now is None else now
        self._prune_expired(now)
        persisted = [a.to_dict() for a in self.annotations.values() if a.persistent or a.alpha(now) > 0.25]
        return {
            "state": self.state,
            "heard": self.heard,
            "action": self.action,
            "confirm": self.confirm,
            "error_msg": self.error_msg,
            "metrics": self.metrics,
            "focused_monitor": self.focused_monitor,
            "bar_anchor": self.bar_anchor,
            "text_input_open": self.text_input_open,
            "tts_enabled": self.tts_enabled,
            "planner": self.planner,
            "last_say": self._last_say,
            "annotations": persisted,
        }

    def import_snapshot(self, snap: dict[str, Any], now: float | None = None) -> None:
        """Restore state from a crash-recovery snapshot."""
        now = time.monotonic() if now is None else now
        if snap.get("state"):
            self.state = str(snap["state"])
        if "heard" in snap:
            self.heard = str(snap["heard"] or "")
        if "action" in snap:
            self.action = str(snap["action"] or "")
        if "confirm" in snap:
            self.confirm = str(snap["confirm"] or "")
        if "error_msg" in snap:
            self.error_msg = str(snap["error_msg"] or "")
        if "metrics" in snap:
            self.metrics = str(snap["metrics"]) if snap["metrics"] is not None else None
        if snap.get("focused_monitor"):
            self.focused_monitor = str(snap["focused_monitor"])
        if snap.get("bar_anchor"):
            self.bar_anchor = normalize_bar_anchor(snap["bar_anchor"], default=self.bar_anchor)
        if "text_input_open" in snap:
            self.text_input_open = bool(snap["text_input_open"])
        if "tts_enabled" in snap:
            self.tts_enabled = bool(snap["tts_enabled"])
        if "planner" in snap:
            self.planner = normalize_hud_planner(snap["planner"], default=self.planner)
        if "last_say" in snap:
            self._last_say = str(snap["last_say"] or "")
            self._last_say_style = None
        self.annotations.clear()
        self._last_annotation_id = None
        for raw in snap.get("annotations") or ():
            if isinstance(raw, dict):
                ann = self.add_annotation(raw, now=now)
                if ann.id == SAY_CARD_ID:
                    self._last_say_style = ann.style
                    if ann.text:
                        self._last_say = ann.text

    def _apply_hud_op(self, op: Any, d: dict[str, Any], now: float) -> list[tuple[str, int]]:
        i = int(d.get("id") or 0) if isinstance(d.get("id"), (int, float)) or (isinstance(d.get("id"), str) and d["id"].isdigit()) else 0
        if op == "hide":
            # scope: "all" (default), "pill" (bar + caption only) or "overlays" (overlay canvases only), so a capture
            # that only overlaps a ring never blinks the bar, and one that only overlaps the bar never hides cards
            scope = str(d.get("scope") or "all")
            if scope != "pill":
                self.hides.add(i)
            if scope != "overlays":
                self.pill_hides.add(i)
            return [("hide", i)]
        if op == "show":
            self.hides.discard(i)
            self.pill_hides.discard(i)
            return [("show", i)]
        if op == "passthrough_on":
            self.passthroughs.add(i)
            return [("passthrough_on", i)]
        if op == "passthrough_off":
            self.passthroughs.discard(i)
            return [("passthrough_off", i)]
        if op == "ping":
            return [("ping", i)]
        if op == "set_focused_monitor":
            mon = str(d.get("monitor") or d.get("name") or "")
            if mon:
                self.focused_monitor = mon
        elif op == "toggle_text_input":
            if "open" in d and d["open"] is not None:
                self.text_input_open = bool(d["open"])
            else:
                self.text_input_open = not self.text_input_open
        elif op == "set_text_input":
            self.text_input_open = bool(d.get("open", False))
        elif op == "set_bar_anchor":
            self.bar_anchor = normalize_bar_anchor(d.get("anchor"), default=self.bar_anchor)
        elif op == "set_tts":
            self.tts_enabled = bool(d.get("enabled", False))
        elif op == "toggle_tts":
            self.tts_enabled = not self.tts_enabled
        elif op == "set_planner":
            self.planner = normalize_hud_planner(d.get("planner"), default=self.planner)
        elif op in ("overlay_add", "annotation"):
            self.add_annotation(d, now=now)
        elif op in ("overlay_update", "overlay_style"):
            self.update_annotation(d, now=now, promote_say=(op == "overlay_style" or bool(d.get("promote_say"))))
        elif op == "clear_annotation":
            if d.get("annotation_id") or d.get("id"):
                self.clear_annotation(str(d.get("annotation_id") or d.get("id")))
        elif op == "clear_all_annotations":
            self.clear_all_annotations()
        elif op in ("checklist", "checklist_set"):
            self.add_annotation({**d, "kind": "checklist", "id": d.get("id") or "checklist"}, now=now)
        elif op in ("checklist_item", "checklist_update"):
            self.update_checklist_item(d)
        elif op == "replay":
            snap = d.get("snapshot")
            if isinstance(snap, dict):
                self.import_snapshot(snap, now=now)
        return []

    def apply(self, ev: dict[str, Any], now: float | None = None) -> list[tuple[str, int]]:
        """Fold one event in. Returns HUD-protocol requests to act on: ``[("hide", id)]`` / ``[("show", id)]`` / ``[("ping", id)]``."""
        now = time.monotonic() if now is None else now
        kind, d = ev.get("kind"), ev.get("data") or {}
        if kind == "state":
            s = str(d.get("state") or "")
            if s:
                if s in ("muted", "listening", "dictating") and self.state not in ("muted", "listening", "dictating"):
                    self.action = ""
                if s != "error":
                    self.error_msg = ""
                if s in ("muted", "paused_by_human"):
                    self.partial = ""
                self.state = s
        elif kind == "error":
            self.state = "error"
            self.error_msg = str(d.get("text") or d.get("msg") or d.get("error") or "")
        elif kind == "partial":
            self.partial = str(d.get("text") or "")
        elif kind == "heard":
            self.heard, self.partial = str(d.get("text") or ""), ""
            self._status_tick += 1
            self._activity_tick = self._status_tick
        elif kind == "action":
            self.action = str(d.get("phrase") or "")
            self._status_tick += 1
            self._activity_tick = self._status_tick
        elif kind == "say":
            text = str(d.get("text") or "")
            is_rich = bool(
                text and (
                    d.get("card")
                    or d.get("persistent")
                    or d.get("title")
                    or d.get("duration_ms") == 0
                    or "\n" in text
                    or len(text) > SUB_MAX
                    or any(k in d for k in ("fg", "color", "bg", "background", "font_scale", "size", "anchor", "anchor_point", "rect", "point"))
                )
            )
            if is_rich:
                card_id = str(d.get("id") or SAY_CARD_ID)
                card_data = dict(d)
                card_data["id"] = card_id
                card_data["kind"] = "card"
                card_data["text"] = text
                if "duration_ms" not in card_data and "ttl" not in card_data and not d.get("persistent"):
                    # answer cards auto-dismiss (X still closes them early); explicit persistent / duration_ms=0
                    # callers (dictation card, pinned overlays) stay until cleared
                    card_data["duration_ms"] = answer_card_ms(text)
                ann = self.add_annotation(card_data, now=now)
                self._last_say = text
                if card_id == SAY_CARD_ID:
                    self._last_say_style = ann.style
                if d.get("subtitle"):
                    ttl = float(d.get("ttl") or SAY_S)
                    self.say = str(d["subtitle"])
                    self.say_until = now + ttl
                    self.say_hold_until = now + min(SAY_HOLD_S, ttl)
                self.partial = ""
            else:
                ttl = float(d.get("ttl") or (float(d["duration_ms"]) / 1000.0 if d.get("duration_ms") else SAY_S))
                self.say = text
                self.say_until = now + ttl if text else 0.0
                self.say_hold_until = now + min(SAY_HOLD_S, ttl) if text else 0.0
                self.say_alert_until = now + min(SAY_ALERT_HOLD_S, ttl) if text else 0.0
                if text:
                    self._last_say = text
                    self._last_say_style = None
                self._status_tick += 1
                self._say_tick = self._status_tick
                self.partial = ""
                if not text and d.get("clear_card"):
                    self.clear_annotation(str(d.get("id") or SAY_CARD_ID))
        elif kind == "metrics":
            if d.get("ms") is not None:
                self.metrics = metrics_text(float(d["ms"]), float(d.get("session_usd") or d.get("usd") or 0.0))
        elif kind == "target":
            r = d.get("rect")
            if r and len(r) == 4:
                self.ring = Ring(tuple(int(v) for v in r), "target", now, str(d.get("label") or ""))  # type: ignore[arg-type]
        elif kind == "confirm":
            self.confirm = str(d.get("action") or "this")
            r = d.get("rect")
            if r and len(r) == 4:
                self.ring = Ring(tuple(int(v) for v in r), "confirm", now, str(d.get("label") or self.confirm))  # type: ignore[arg-type]
            elif self.ring is not None:
                self.ring = Ring(self.ring.rect, "confirm", now, self.ring.label)
        elif kind == "confirm_done":
            self.confirm = ""
            if self.ring is not None and self.ring.kind == "confirm":
                self.ring = Ring(self.ring.rect, "target", now - RING_HOLD_S, self.ring.label)  # fade out now
        elif kind in ("cancelled", "takeover"):
            self.action = ""
            if self.ring is not None and self.ring.kind == "confirm":
                self.ring = None
        elif kind == "hud":
            return self._apply_hud_op(d.get("op"), d, now)
        elif kind in ("overlay_add", "annotation"):
            self.add_annotation(d, now=now)
        elif kind in ("overlay_update", "overlay_style"):
            self.update_annotation(d, now=now, promote_say=(kind == "overlay_style" or bool(d.get("promote_say"))))
        elif kind in ("overlay_clear", "clear_annotation"):
            target_id = d.get("annotation_id") or d.get("id")
            if target_id and not d.get("all"):
                self.clear_annotation(str(target_id))
            else:
                self.clear_all_annotations()
        elif kind == "clear_all_annotations":
            self.clear_all_annotations()
        elif kind in ("checklist", "checklist_set"):
            self.add_annotation({**d, "kind": "checklist", "id": d.get("id") or "checklist"}, now=now)
        elif kind in ("checklist_item", "checklist_update"):
            self.update_checklist_item(d)
        elif kind == "focused_monitor":
            mon = str(d.get("monitor") or d.get("name") or "")
            if mon:
                self.focused_monitor = mon
        elif kind == "toggle_text_input":
            if "open" in d and d["open"] is not None:
                self.text_input_open = bool(d["open"])
            else:
                self.text_input_open = not self.text_input_open
        elif kind == "bar_anchor":
            self.bar_anchor = normalize_bar_anchor(d.get("anchor"), default=self.bar_anchor)
        elif kind == "tts":
            if "enabled" in d and d["enabled"] is not None:
                self.tts_enabled = bool(d["enabled"])
            else:
                self.tts_enabled = not self.tts_enabled
        elif kind == "planner":
            self.planner = normalize_hud_planner(d.get("planner"), default=self.planner)
        return []

    def _prune_expired(self, now: float) -> None:
        expired = [k for k, a in self.annotations.items() if a.alpha(now) <= 0.0]
        for k in expired:
            self.annotations.pop(k, None)
            if self._last_annotation_id == k:
                self._last_annotation_id = next(reversed(self.annotations), None)

    def view(self, now: float | None = None) -> HudView:
        now = time.monotonic() if now is None else now
        self._prune_expired(now)
        s = self.state
        if self.confirm and s != "paused_by_human":
            s = "confirm"
        say_active = clip(self.say if now < self.say_until else "")
        if s == "confirm":
            sub = confirm_text(self.confirm or "this")
        elif s == "paused_by_human":
            sub = PAUSED_SUB
        elif s == "error":
            sub = clip(self.error_msg or say_active or "Something went wrong")
        elif s in ("muted", "idle"):
            sub = say_active
        elif s in ("acting", "thinking") and say_active and (
                now < self.say_alert_until or self._say_tick > self._activity_tick):
            # a status / error alert (or anything said after the newest heard / action) is not buried by the next
            # request starting up, nor by the heard text of the one that is retrying
            sub = say_active
        elif s == "acting":
            sub = clip(self.action) or say_active or clip(self.heard, keep_tail=True)
        elif s == "thinking":
            sub = clip(self.heard, keep_tail=True) or say_active
        else:  # a live partial keeps its newest words in view, except over a card that just appeared
            sub = say_active if say_active and now < self.say_hold_until else clip(self.partial, keep_tail=True) or say_active
        ring = self.ring
        if ring is not None and ring.alpha(now) <= 0.0:
            ring = self.ring = None
        return HudView(
            state=s,
            badge=BADGES.get(s, s.title()),
            subtitle=sub,
            metrics=self.metrics,
            ring=ring,
            hidden=bool(self.hides),
            passthrough=bool(self.passthroughs),
            annotations=tuple(self.annotations.values()),
            focused_monitor=self.focused_monitor,
            bar_anchor=self.bar_anchor,
            text_input_open=self.text_input_open,
            tts_enabled=self.tts_enabled,
            planner=self.planner,
            planner_label=PLANNER_LABELS.get(self.planner, PLANNER_LABELS[DEFAULT_PLANNER]),
            show_stop=s in ("acting", "thinking", "confirm", "dictating"),
            is_muted=s in ("muted", "idle"),
            error_msg=self.error_msg,
            pill_hidden=bool(self.pill_hides),
        )
