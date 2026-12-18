"""Monitor layout: legal points, dead zones of the L-shape, crop clamping, and dynamic monitor descriptions."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..core.types import GPoint, GRect, Monitor

ULTRAWIDE_RATIO = 2.1

_FILLER = frozenset({"the", "my", "monitor", "screen", "display", "on", "to", "in", "at", "of"})
_ORDINALS: dict[str, int] = {
    "1": 1, "1st": 1, "first": 1, "one": 1,
    "2": 2, "2nd": 2, "second": 2, "two": 2,
    "3": 3, "3rd": 3, "third": 3, "three": 3,
    "4": 4, "4th": 4, "fourth": 4, "four": 4,
    "5": 5, "5th": 5, "fifth": 5, "five": 5,
    "6": 6, "6th": 6, "sixth": 6, "six": 6,
}
_WORD_RE = re.compile(r"[a-z0-9]+")


class IllegalPoint(ValueError):
    pass


@dataclass(frozen=True)
class MonitorDesc:
    """Human-readable metadata dynamically derived from a monitor's live geometry."""

    monitor: Monitor
    position: str  # e.g. "left", "middle", "right", "top", "bottom", "top left", "" for single
    orientation: str  # "ultrawide" | "portrait" | "landscape"
    is_main: bool
    order: int  # 1-based reading order (left-to-right, top-to-bottom)
    aliases: tuple[str, ...]

    def summary(self) -> str:
        tags: list[str] = []
        if self.position:
            tags.append(self.position)
        tags.append(self.orientation)
        if self.is_main:
            tags.append("main")
        tags.append(f"{self.monitor.rect.w}x{self.monitor.rect.h}")
        if self.monitor.active_workspace:
            tags.append(f"ws {self.monitor.active_workspace}")
        if self.monitor.focused:
            tags.append("focused")
        return f"{self.monitor.name} ({', '.join(tags)})"


def _orientation(m: Monitor) -> str:
    if m.transform % 2 == 1 or m.rect.h > m.rect.w:
        return "portrait"
    if m.rect.w / max(m.rect.h, 1) >= ULTRAWIDE_RATIO:
        return "ultrawide"
    return "landscape"


def _x_overlap_ratio(a: Monitor, b: Monitor) -> float:
    inter = min(a.rect.x2, b.rect.x2) - max(a.rect.x, b.rect.x)
    if inter <= 0:
        return 0.0
    return inter / max(1, min(a.rect.w, b.rect.w))


def _axis_labels(count: int, low: str, high: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return (primary_label, extra_aliases) for ``count`` slots along one axis."""
    if count <= 1:
        return [("", ())]
    if count == 2:
        return [
            (low, (low, f"far {low}", f"{low}most")),
            (high, (high, f"far {high}", f"{high}most")),
        ]
    if count == 3:
        return [
            (low, (low, f"far {low}", f"{low}most")),
            ("middle", ("middle", "center", "centre")),
            (high, (high, f"far {high}", f"{high}most")),
        ]
    out: list[tuple[str, tuple[str, ...]]] = [(f"far {low}", (f"far {low}", low, f"{low}most"))]
    for idx in range(1, count - 1):
        if count == 4:
            lbl = f"middle {low}" if idx == 1 else f"middle {high}"
            out.append((lbl, (lbl, "middle", "center", "centre")))
        else:
            out.append((f"middle {idx}", (f"middle {idx}", "middle", "center", "centre")))
    out.append((f"far {high}", (f"far {high}", high, f"{high}most")))
    return out


def describe_monitors(monitors: Sequence[Monitor]) -> list[MonitorDesc]:
    """Derive position, orientation, main-ness, and natural aliases purely from live Hyprland geometry."""
    if not monitors:
        return []
    ordered = sorted(monitors, key=lambda m: (m.rect.x, m.rect.y, m.name))

    # Main monitor: widest -> largest area -> closest to origin (deterministic; never flips on focus)
    main_mon = max(ordered, key=lambda m: (m.rect.w, m.rect.area, -abs(m.rect.x) - abs(m.rect.y), -m.rect.x))

    # Cluster monitors into left-to-right columns by horizontal overlap (>= 40% of narrower monitor).
    columns: list[list[Monitor]] = []
    for m in ordered:
        placed = False
        for col in columns:
            if any(_x_overlap_ratio(m, other) >= 0.4 for other in col):
                col.append(m)
                placed = True
                break
        if not placed:
            columns.append([m])
    columns.sort(key=lambda col: (min(m.rect.x for m in col), min(m.rect.y for m in col)))
    for col in columns:
        col.sort(key=lambda m: (m.rect.y, m.rect.x, m.name))

    col_labels = _axis_labels(len(columns), "left", "right")
    descs: list[MonitorDesc] = []
    order = 0
    for c_idx, col in enumerate(columns):
        h_lbl, h_aliases = col_labels[c_idx]
        row_labels = _axis_labels(len(col), "top", "bottom")
        for r_idx, m in enumerate(col):
            order += 1
            v_lbl, v_aliases = row_labels[r_idx]
            if v_lbl and h_lbl:
                pos = f"{v_lbl} {h_lbl}"
            else:
                pos = v_lbl or h_lbl
            ori = _orientation(m)
            is_main = m.name == main_mon.name

            aliases: list[str] = [m.name.lower()]
            if pos:
                aliases.append(pos)
            aliases.extend(h_aliases)
            aliases.extend(v_aliases)
            if v_lbl == "top":
                aliases.extend(("upper", "above"))
            elif v_lbl == "bottom":
                aliases.extend(("lower", "below"))
            if v_lbl and h_lbl:
                for va in v_aliases:
                    for ha in h_aliases:
                        aliases.append(f"{va} {ha}")
                        aliases.append(f"{ha} {va}")
            if ori == "portrait":
                aliases.extend(("portrait", "vertical", "tall"))
            elif ori == "ultrawide":
                aliases.extend(("ultrawide", "ultra wide", "wide", "widescreen", "superwide", "landscape"))
            else:
                aliases.extend(("landscape", "horizontal", "wide"))
            if is_main:
                aliases.extend(("main", "primary"))

            # Deduplicate while preserving order
            uniq = tuple(dict.fromkeys(a for a in aliases if a))
            descs.append(MonitorDesc(m, pos, ori, is_main, order, uniq))

    return descs


def resolve_monitor(query: str, monitors: Sequence[Monitor]) -> Monitor | None:
    """Resolve a natural-language monitor reference or connector name against live monitors."""
    if not monitors:
        return None
    raw = " ".join(query.strip().lower().split())
    if not raw:
        return None

    # 1. Exact connector name (case-insensitive)
    for m in monitors:
        if m.name.lower() == raw:
            return m

    descs = describe_monitors(monitors)
    words = [w for w in _WORD_RE.findall(raw) if w not in _FILLER]
    if not words:
        return None
    cleaned = " ".join(words)

    # 2. Connector name after stripping filler ("the DP-3 monitor" -> "dp 3")
    compact = "".join(words)
    for d in descs:
        if d.monitor.name.lower().replace("-", "") == compact:
            return d.monitor

    # 3. Relative selectors ("next", "previous", "other")
    focused_idx = next((i for i, d in enumerate(descs) if d.monitor.focused), 0)
    if cleaned in ("next", "next one"):
        return descs[(focused_idx + 1) % len(descs)].monitor
    if cleaned in ("previous", "prev", "last"):
        return descs[(focused_idx - 1) % len(descs)].monitor
    if cleaned == "other" and len(descs) >= 2:
        return descs[(focused_idx + 1) % len(descs)].monitor

    # 4. Ordinal selector ("first", "second", "monitor 2", "3rd")
    if len(words) == 1 and words[0] in _ORDINALS:
        idx = _ORDINALS[words[0]] - 1
        return descs[idx].monitor if 0 <= idx < len(descs) else None

    # 5. Exact alias phrase match
    exact_hits = [d for d in descs if cleaned in d.aliases]
    if len(exact_hits) == 1:
        return exact_hits[0].monitor
    if len(exact_hits) > 1:
        # Prefer primary / exact position match, then non-focused if switching, then reading order
        exact_hits.sort(key=lambda d: (d.position != cleaned, not d.is_main, d.order))
        return exact_hits[0].monitor

    # 6. Multi-token match against monitor aliases (e.g. "middle portrait", "far left ultrawide")
    # Every query word must appear in at least one alias of the candidate so unknown words like "projector" never match.
    scored: list[tuple[int, int, int, MonitorDesc]] = []
    for d in descs:
        alias_words = set()
        for a in d.aliases:
            alias_words.update(_WORD_RE.findall(a))
        if all(w in alias_words for w in words):
            # Prefer exact phrase containment and more specific position/orientation matches
            phrase_hits = sum(1 for a in d.aliases if a in cleaned)
            pos_match = 1 if d.position and all(w in words for w in _WORD_RE.findall(d.position)) else 0
            scored.append((pos_match, phrase_hits, 1 if d.is_main else 0, d))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3].order))
    return scored[0][3].monitor


@dataclass(frozen=True)
class Layout:
    monitors: tuple[Monitor, ...]

    @property
    def bounds(self) -> GRect:
        xs = [m.rect.x for m in self.monitors] + [m.rect.x2 for m in self.monitors]
        ys = [m.rect.y for m in self.monitors] + [m.rect.y2 for m in self.monitors]
        return GRect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def describe(self) -> list[MonitorDesc]:
        return describe_monitors(self.monitors)

    def resolve(self, query: str) -> Monitor | None:
        return resolve_monitor(query, self.monitors)

    def monitor_at(self, p: GPoint) -> Monitor | None:
        for m in self.monitors:
            if m.rect.contains(p):
                return m
        return None

    def is_legal(self, p: GPoint) -> bool:
        return self.monitor_at(p) is not None

    def require_legal(self, p: GPoint) -> Monitor:
        m = self.monitor_at(p)
        if m is None:
            raise IllegalPoint(f"({p.x},{p.y}) is outside every monitor (dead zone of the layout)")
        return m

    def dead_area(self) -> int:
        covered = sum(m.rect.area for m in self.monitors)
        return self.bounds.area - covered

    def clamp_to_monitor(self, r: GRect) -> GRect | None:
        """The part of ``r`` on the monitor holding most of it (a crop never straddles a dead zone)."""
        best: GRect | None = None
        for m in self.monitors:
            inter = r.intersect(m.rect)
            if inter is not None and (best is None or inter.area > best.area):
                best = inter
        return best
