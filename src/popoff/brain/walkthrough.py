"""Pure persistent walkthrough state for multi-step guided teaching mode (Blueprint #3).

Walkthrough state is intentionally distinct from PopOff's own autonomous progress checklists:
a walkthrough tracks a guided user-driven sequence where Step 1 starts ``"active"`` immediately,
``normalize()`` keeps exactly the first unfinished item ``"active"`` until all items are
``"done"``/``"skipped"``, and idle sessions expire after 5 minutes.

This module is pure state + transition helpers with zero I/O, HUD, or desktop side effects.
"""
from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from .plan import CHECK_STATUSES, CHECKLIST_ITEM_MAX, CHECKLIST_MAX_ITEMS

WALKTHROUGH_IDLE_TIMEOUT_S = 300.0  # 5-minute idle expiry
WALKTHROUGH_CHECKLIST_ID = "walkthrough-checklist"
_VALID_STATUSES = frozenset(CHECK_STATUSES)
_UNFINISHED_CURSOR_STATUSES = frozenset({"pending", "active"})
_FINISHED_STATUSES = frozenset({"done", "skipped"})


@dataclass(frozen=True)
class WalkthroughItem:
    id: str
    text: str
    status: str = "pending"  # pending | active | done | skipped | failed

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUSES:
            raise ValueError(f"invalid walkthrough item status {self.status!r} (expected one of {CHECK_STATUSES})")


@dataclass(frozen=True)
class Walkthrough:
    id: str
    revision: int
    goal: str
    anchor_window: str
    checklist_id: str
    items: tuple[WalkthroughItem, ...]
    cursor: int = 0
    highlight_id: str = ""
    last_touch: float = 0.0

    @property
    def completed(self) -> bool:
        """True once every step is finished (``done`` or ``skipped``)."""
        return bool(self.items) and all(it.status in _FINISHED_STATUSES for it in self.items)

    @property
    def current_item(self) -> WalkthroughItem | None:
        """The currently active item, or ``None`` when no unfinished item remains."""
        if 0 <= self.cursor < len(self.items):
            return self.items[self.cursor]
        return None


def _clean_text(text: str, limit: int) -> str:
    return " ".join(str(text or "").split()).strip()[:limit]


def _normalize_items(items: Sequence[WalkthroughItem]) -> tuple[tuple[WalkthroughItem, ...], int]:
    """Advance cursor to the first unfinished item (``pending``/``active``) and mark only that one ``active``."""
    first_idx: int | None = None
    for i, it in enumerate(items):
        if it.status in _UNFINISHED_CURSOR_STATUSES:
            first_idx = i
            break
    if first_idx is None:
        return tuple(items), len(items)
    out: list[WalkthroughItem] = []
    for i, it in enumerate(items):
        if i == first_idx:
            out.append(it if it.status == "active" else replace(it, status="active"))
        elif it.status == "active":
            out.append(replace(it, status="pending"))
        else:
            out.append(it)
    return tuple(out), first_idx


def start_walkthrough(
    goal: str,
    items: Sequence[str | WalkthroughItem],
    *,
    anchor_window: str = "",
    checklist_id: str = WALKTHROUGH_CHECKLIST_ID,
    highlight_id: str = "",
    walkthrough_id: str = "",
    now: float | None = None,
) -> Walkthrough:
    """Create a fresh persistent ``Walkthrough`` with Step 1 immediately marked ``active``."""
    built: list[WalkthroughItem] = []
    for raw in items:
        if len(built) >= CHECKLIST_MAX_ITEMS:
            break
        if isinstance(raw, WalkthroughItem):
            txt = _clean_text(raw.text, CHECKLIST_ITEM_MAX)
            if not txt:
                continue
            item_id = raw.id.strip() or f"item-{len(built) + 1}"
            built.append(WalkthroughItem(item_id, txt, raw.status))
        else:
            txt = _clean_text(str(raw), CHECKLIST_ITEM_MAX)
            if not txt:
                continue
            built.append(WalkthroughItem(f"item-{len(built) + 1}", txt, "pending"))
    if not built:
        raise ValueError("walkthrough requires at least one non-empty item")

    norm_items, cursor = _normalize_items(built)
    cid = checklist_id.strip() or WALKTHROUGH_CHECKLIST_ID
    wid = walkthrough_id.strip() or f"wt-{cid}"
    ts = time.monotonic() if now is None else float(now)
    return Walkthrough(
        id=wid,
        revision=1,
        goal=_clean_text(goal, 160),
        anchor_window=str(anchor_window or "").strip(),
        checklist_id=cid,
        items=norm_items,
        cursor=cursor,
        highlight_id=str(highlight_id or "").strip(),
        last_touch=ts,
    )


def normalize(
    wt: Walkthrough,
    *,
    bump_revision: bool = False,
    now: float | None = None,
) -> Walkthrough:
    """Ensure cursor points to the first unfinished item (``pending``/``active``) and only that item is ``active``.

    Detects completion when all items are ``done``/``skipped`` (``wt.completed`` is True and ``cursor == len(items)``).
    Bumps ``revision`` whenever items/cursor change or ``bump_revision=True``.
    """
    norm_items, cursor = _normalize_items(wt.items)
    changed = norm_items != wt.items or cursor != wt.cursor
    rev = wt.revision + 1 if (changed or bump_revision) else wt.revision
    ts = wt.last_touch if now is None else float(now)
    if not changed and rev == wt.revision and ts == wt.last_touch:
        return wt
    return replace(wt, items=norm_items, cursor=cursor, revision=rev, last_touch=ts)


_STEP_NUM_RE = re.compile(r"^(?:(?:item|step)\s*[-#:]?\s*|#)?(\d+)\s*[:.)]*$", re.I)


def _find_item_index(items: Sequence[WalkthroughItem], target: str) -> int | None:
    raw = str(target or "").strip()
    if not raw:
        return None
    if m := _STEP_NUM_RE.match(raw):
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(items):
            return idx
    low = raw.lower()
    q = re.sub(r"^(?:item|step)\b", "", low).strip(" #-:")
    for i, it in enumerate(items):
        if it.id.lower() == low:
            return i
    if q:
        for i, it in enumerate(items):
            txt = it.text.lower()
            if q in txt or txt in q:
                return i
    return None


def apply_checks(
    wt: Walkthrough,
    checks: Sequence[tuple[str, str] | Any],
    *,
    now: float | None = None,
    highlight_id: str | None = None,
) -> tuple[Walkthrough, list[WalkthroughItem]]:
    """Apply a sequence of checklist updates, re-normalize cursor/active state, and return ``(updated, changed)``.

    Each entry in ``checks`` may be a ``(target, status)`` tuple or an object with ``.target`` and ``.status``
    attributes (e.g. a planner ``Step``). Unmatched targets are ignored safely. ``changed`` lists every
    ``WalkthroughItem`` whose status changed relative to ``wt.items`` (including the auto-activated next step).
    """
    items = list(wt.items)
    for entry in checks:
        if isinstance(entry, tuple) and len(entry) >= 2:
            target, raw_status = str(entry[0]), str(entry[1])
        else:
            target = str(getattr(entry, "target", "") or "")
            raw_status = str(getattr(entry, "status", "") or "")
        st = raw_status.strip().lower() or "done"
        if st not in _VALID_STATUSES:
            raise ValueError(f"invalid walkthrough status {raw_status!r} (expected one of {CHECK_STATUSES})")
        idx = _find_item_index(items, target)
        if idx is None:
            continue
        if items[idx].status != st:
            items[idx] = replace(items[idx], status=st)

    norm_items, cursor = _normalize_items(items)
    new_hl = wt.highlight_id if highlight_id is None else str(highlight_id).strip()
    changed_items = [new for old, new in zip(wt.items, norm_items, strict=True) if old.status != new.status]
    mutated = bool(changed_items) or cursor != wt.cursor or new_hl != wt.highlight_id
    rev = wt.revision + 1 if mutated else wt.revision
    ts = time.monotonic() if now is None else float(now)
    updated = replace(
        wt,
        items=norm_items,
        cursor=cursor,
        revision=rev,
        highlight_id=new_hl,
        last_touch=ts,
    )
    return updated, changed_items


def with_highlight(wt: Walkthrough, highlight_id: str, *, now: float | None = None) -> Walkthrough:
    """Return an updated walkthrough tracking ``highlight_id`` (bumping revision if it changed)."""
    hl = str(highlight_id or "").strip()
    rev = wt.revision + 1 if hl != wt.highlight_id else wt.revision
    ts = time.monotonic() if now is None else float(now)
    return replace(wt, highlight_id=hl, revision=rev, last_touch=ts)


def touch(wt: Walkthrough, *, now: float | None = None) -> Walkthrough:
    """Refresh ``last_touch`` without altering checklist items or revision."""
    ts = time.monotonic() if now is None else float(now)
    return replace(wt, last_touch=ts)


def checklist_items_payload(wt: Walkthrough) -> list[dict[str, str]]:
    """Serialize items into the HUD ``checklist`` event schema."""
    return [{"id": it.id, "text": it.text, "status": it.status} for it in wt.items]


def context_line(wt: Walkthrough) -> str:
    """Compact single-line status injected into the planner prompt while a walkthrough is active."""
    total = len(wt.items)
    done_n = sum(1 for it in wt.items if it.status in _FINISHED_STATUSES)
    if wt.completed:
        progress = f"completed {done_n}/{total}"
    elif wt.current_item is not None:
        progress = f"step {wt.cursor + 1}/{total}"
    else:
        progress = f"{done_n}/{total} finished"
    meta = [f"rev {wt.revision}", f"goal={wt.goal!r}" if wt.goal else "", progress]
    if wt.anchor_window:
        meta.append(f"anchor={wt.anchor_window!r}")
    if wt.checklist_id:
        meta.append(f"checklist={wt.checklist_id!r}")
    if wt.highlight_id:
        meta.append(f"highlight={wt.highlight_id!r}")
    header = "Walkthrough (" + ", ".join(m for m in meta if m) + ")"
    steps_s = "; ".join(f"{i + 1}. {it.text} [{it.status}]" for i, it in enumerate(wt.items))
    return f"{header}: {steps_s}"


def is_expired(
    wt: Walkthrough,
    *,
    now: float | None = None,
    timeout_s: float = WALKTHROUGH_IDLE_TIMEOUT_S,
) -> bool:
    """True when the walkthrough has been idle for at least ``timeout_s`` seconds (default 5 min)."""
    if timeout_s <= 0:
        return True
    cur = time.monotonic() if now is None else float(now)
    return (cur - wt.last_touch) >= timeout_s


def matches_anchor(wt: Walkthrough, window: Any) -> bool:
    """True when ``window`` (an address string or window object with ``.address``) matches ``wt.anchor_window``.

    An unanchored walkthrough (empty ``anchor_window``) matches any window.
    """
    if not wt.anchor_window:
        return True
    if window is None:
        return False
    addr = window if isinstance(window, str) else str(getattr(window, "address", "") or "")
    return addr.strip().lower() == wt.anchor_window.strip().lower()


def overlay_ids(wt: Walkthrough) -> tuple[str, ...]:
    """Return the deduplicated overlay IDs owned by this walkthrough (checklist + active highlight)."""
    out: list[str] = []
    for oid in (wt.checklist_id, wt.highlight_id):
        cleaned = str(oid or "").strip()
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return tuple(out)
