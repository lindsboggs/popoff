"""Shared data contracts. One coordinate space everywhere: Hyprland global logical px ("G")."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class GPoint:
    x: int
    y: int


@dataclass(frozen=True)
class GRect:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def center(self) -> GPoint:
        return GPoint(self.x + self.w // 2, self.y + self.h // 2)

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def contains(self, p: GPoint) -> bool:
        return self.x <= p.x < self.x2 and self.y <= p.y < self.y2

    def contains_rect(self, r: GRect) -> bool:
        return r.x >= self.x and r.y >= self.y and r.x2 <= self.x2 and r.y2 <= self.y2

    def intersect(self, r: GRect) -> GRect | None:
        x, y = max(self.x, r.x), max(self.y, r.y)
        x2, y2 = min(self.x2, r.x2), min(self.y2, r.y2)
        if x2 <= x or y2 <= y:
            return None
        return GRect(x, y, x2 - x, y2 - y)

    def offset(self, dx: int, dy: int) -> GRect:
        return GRect(self.x + dx, self.y + dy, self.w, self.h)

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


@dataclass(frozen=True)
class Monitor:
    name: str
    rect: GRect  # post-transform, divided by scale
    transform: int
    scale: float
    focused: bool = False
    active_workspace: str = ""


@dataclass(frozen=True)
class Client:
    address: str
    pid: int
    cls: str
    title: str
    rect: GRect
    workspace: str
    monitor: int
    xwayland: bool
    focus_history_id: int
    floating: bool = False
    fullscreen: bool = False
    pinned: bool = False
    fullscreen_mode: int = 0  # Hyprland bitmask: 0=none, 1=maximized, 2=fullscreen, 3=both


@dataclass
class Candidate:
    id: int
    role: str
    name: str
    rect: GRect
    value: str = ""
    states: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    context: str = ""  # enclosing row/list-item label: disambiguates repeated "Open"/"Share" controls
    # False: this control's rect can't be trusted for a pointer click (an open Wayland popup / dialog surface whose
    # global position the client itself can't know) -> the engine grounds it with Tier 2 vision instead
    pointer_ok: bool = True
    # opaque handle to the live accessible (reader-thread only); never serialized
    ref: Any = field(default=None, repr=False, compare=False)

    def describe(self) -> str:
        val = f" = {self.value!r}" if self.value else ""
        return f"{self.role} {self.name!r}{val}"

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "role": self.role, "name": self.name, "value": self.value,
                "rect": self.rect.as_list(), "states": list(self.states), "actions": list(self.actions),
                "context": self.context}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Candidate:
        return cls(d["id"], d["role"], d["name"], GRect(*d["rect"]), d.get("value", ""),
                   tuple(d.get("states", ())), tuple(d.get("actions", ())), d.get("context", ""))


@dataclass
class Frame:
    """A captured image. ``crop`` is the global rect it shows; ``img_w``/``img_h`` the pixel size sent to models
    (separate x/y factors: no single rounded scalar, so portrait crops don't drift)."""

    jpeg: bytes
    crop: GRect
    img_w: int
    img_h: int
    captured_ms: float = 0.0
    encode_ms: float = 0.0

    def to_global(self, px: float, py: float) -> GPoint:
        if self.img_w <= 0 or self.img_h <= 0:
            return GPoint(self.crop.x, self.crop.y)
        return GPoint(int(round(self.crop.x + px * self.crop.w / self.img_w)),
                      int(round(self.crop.y + py * self.crop.h / self.img_h)))

    def rect_to_global(self, x0: float, y0: float, x1: float, y1: float) -> GRect:
        a, b = self.to_global(x0, y0), self.to_global(x1, y1)
        return GRect(min(a.x, b.x), min(a.y, b.y), abs(b.x - a.x), abs(b.y - a.y))

    def to_image(self, p: GPoint) -> tuple[float, float]:
        if self.crop.w <= 0 or self.crop.h <= 0:
            return (0.0, 0.0)
        return ((p.x - self.crop.x) * self.img_w / self.crop.w, (p.y - self.crop.y) * self.img_h / self.crop.h)


@dataclass
class Observation:
    epoch: int
    client: Client | None
    candidates: list[Candidate]
    screen_hash: str
    frame: Frame | None = None
    timings: dict[str, float] = field(default_factory=dict)
    total_nodes: int = 0
    geom_ok: bool = True  # False: candidate rects can't be trusted for pointer clicks (GTK4)
    read_gen: int = -1  # A11yReader generation matching candidates/refs (-1 when unversioned)
    popup_rect: GRect | None = None  # global union bounds of any open AT-SPI popup frame(s)
    all_candidates: list[Candidate] = field(default_factory=list)  # unpruned candidates for strict uniqueness checks


@dataclass
class Usage:
    model: str = ""
    in_tok: int = 0
    out_tok: int = 0
    cached_tok: int = 0
    usd: float = 0.0
    ttfb_ms: float = 0.0  # request sent -> first response byte / WS frame
    total_ms: float = 0.0  # request sent -> body fully read
    first_tok_ms: float = 0.0  # request sent -> first output text delta
    reasoning_tok: int = 0  # reasoning tokens included in out_tok (OpenAI output_tokens_details)

    def to_json(self) -> dict[str, Any]:
        return self.__dict__.copy()


# ── actions (every action carries the epoch it was planned in) ──

@dataclass(frozen=True)
class Click:
    point: GPoint
    epoch: int
    button: Literal["left", "right", "middle"] = "left"
    count: int = 1
    target_client: str = ""  # Client.address the point was planned against ("" = no guard)
    target_rect: GRect | None = None
    popup_bounds: GRect | None = None  # optional expanded bounds when clicking an overhanging xdg_popup
    modifiers: tuple[str, ...] = ()  # canonical click modifiers held around the click ("shift", "ctrl", ...)


@dataclass(frozen=True)
class Hover:
    """Move the pointer to ``point`` without pressing any button (reveals hover controls/tooltips)."""

    point: GPoint
    epoch: int
    target_client: str = ""
    target_rect: GRect | None = None
    popup_bounds: GRect | None = None


@dataclass(frozen=True)
class Drag:
    """Press ``button`` at ``start``, move smoothly to ``end`` in ``steps``, and release."""

    start: GPoint
    end: GPoint
    epoch: int
    button: Literal["left", "right", "middle"] = "left"
    steps: int = 10
    target_client: str = ""
    target_rect: GRect | None = None
    end_client: str = ""
    end_rect: GRect | None = None
    popup_bounds: GRect | None = None


@dataclass(frozen=True)
class Activate:
    """Semantic AT-SPI activation (no pointer motion at all)."""

    candidate_id: int
    epoch: int
    action_name: str = ""
    read_gen: int = -1


@dataclass(frozen=True)
class SetValue:
    """Semantic AT-SPI Value assignment on a slider/spin-button (0..100 percent)."""

    candidate_id: int
    epoch: int
    percent: float
    read_gen: int = -1


@dataclass(frozen=True)
class Scroll:
    point: GPoint
    epoch: int
    dy: int = 0  # wheel notches, + = down
    dx: int = 0


@dataclass(frozen=True)
class Key:
    chord: tuple[str, ...]  # e.g. ("ctrl", "v")
    epoch: int
    repeat: int = 1  # press the chord this many times (1..MAX_KEY_REPEAT), epoch re-checked before each press
    hold_ms: int = 0  # keep the final key down this long (0..MAX_KEY_HOLD_MS), cancellable while held


@dataclass(frozen=True)
class TypeText:
    """``mode`` (only applied right after a step focused a known single-line text field): ``replace`` selects the
    field's existing text first so typing overwrites it, ``append`` puts the caret at its end; ``insert`` types at
    the caret wherever it is (terminals, documents, anything PopOff did not just focus)."""

    text: str
    epoch: int
    mode: Literal["insert", "replace", "append"] = "insert"


@dataclass(frozen=True)
class FastPath:
    name: str
    args: dict[str, Any]
    epoch: int


Action = Click | Hover | Drag | Activate | SetValue | Scroll | Key | TypeText | FastPath


@dataclass
class Intent:
    text: str
    epoch: int
    cid: int | None = None
    cid_read_gen: int | None = None
    cid_window: str = ""
    fallback_label: str = ""
    quote: str = ""
    nth: int = 1


@dataclass
class StepResult:
    epoch: int
    ok: bool
    tier: Literal["tier0", "tier1", "tier2", "none"]
    reason: str = ""
    action: Action | None = None
    target: GRect | None = None
    target_label: str = ""
    confidence: float | None = None
    usage: list[Usage] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)  # perceive/decide/act/settle/total ms
    settle_reason: str = ""
