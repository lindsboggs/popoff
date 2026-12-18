"""General within-region relative coordinate parsing, normalization, and pixel projection.

Supports both structured planner coordinates (``at``, ``to_at``, ``path`` in normalized ``0..1`` or ``0..100%``)
and natural-language relative descriptions embedded in target strings (e.g. ``"canvas at 35% across and 15% down"``,
``"drawing area at (0.4, 0.6)"``, ``"top-left quarter of canvas"``). Completely app-agnostic: applies to any
canvas, photo editor, diagram, map, timeline, viewport, or arbitrary UI region.
"""
from __future__ import annotations

import math
import re
from typing import Any

from ..core.types import GPoint, GRect

MAX_PATH_POINTS = 64

_CID_PREFIX_RE = re.compile(r"^\s*(#\d+)\s+(.+)$")
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.I)

# Single numeric coordinate token (percentage, fraction, or normalized 0..1 decimal)
_PCT_TOK = r"\d+(?:\.\d+)?\s*%"
_FRAC_TOK = r"\d+\s*/\s*\d+"
_DEC_TOK = r"(?:0(?:\.\d+)?|1(?:\.0+)?)"
_ANY_VAL = rf"(?:{_PCT_TOK}|{_FRAC_TOK}|{_DEC_TOK})"
_STRICT_VAL = rf"(?:{_PCT_TOK}|{_FRAC_TOK}|(?:0\.\d+|1\.0+))"

_X_FWD = r"(?:across|from\s+(?:the\s+)?left(?:\s+edge)?|in\s+from\s+(?:the\s+)?left|horizontally|horizontal|width|wide|x|rightward)"
_X_REV = r"(?:from\s+(?:the\s+)?right(?:\s+edge)?|in\s+from\s+(?:the\s+)?right)"
_Y_FWD = r"(?:down|from\s+(?:the\s+)?top(?:\s+edge)?|in\s+from\s+(?:the\s+)?top|vertically|vertical|height|tall|y|downward)"
_Y_REV = r"(?:from\s+(?:the\s+)?bottom(?:\s+edge)?|up\s+from\s+(?:the\s+)?bottom|in\s+from\s+(?:the\s+)?bottom)"

_AXIS_ALL = rf"(?:{_X_FWD}|{_X_REV}|{_Y_FWD}|{_Y_REV})"
_X_FWD_RE = re.compile(rf"^{_X_FWD}$", re.I)
_X_REV_RE = re.compile(rf"^{_X_REV}$", re.I)
_Y_FWD_RE = re.compile(rf"^{_Y_FWD}$", re.I)
_Y_REV_RE = re.compile(rf"^{_Y_REV}$", re.I)

# Directional single-axis labels (require unambiguous directional wording so "50% zoom button" never matches)
_SINGLE_AXIS = (
    r"(?:across|down|horizontally|vertically|"
    r"(?:in\s+|up\s+)?from\s+(?:the\s+)?(?:left|right|top|bottom)(?:\s+edge)?)"
)

# 1. Axis-labeled 2D pair AFTER base region:
#    "canvas at 35% across and 15% down", "canvas at 20% from right, 10% from bottom",
#    "canvas at 30% down and 60% across", "canvas (1/4 across, 3/4 down)"
_AXIS_PAIR_AFTER_RE = re.compile(
    rf"^(?P<base>.+?)(?:\s+(?:at|around|near)\s+|\s*[,(]\s*|\s+)\(?"
    rf"(?P<v1>{_ANY_VAL})\s+(?P<a1>{_AXIS_ALL})"
    rf"\s*(?:,?\s*(?:and|&)\s+|,\s*|\s+)"
    rf"(?P<v2>{_ANY_VAL})\s+(?P<a2>{_AXIS_ALL})\)?\s*$",
    re.I,
)

# 2. Axis-labeled 2D pair BEFORE base region:
#    "35% across and 15% down on the canvas", "40% from left, 60% from top of drawing area"
_AXIS_PAIR_BEFORE_RE = re.compile(
    rf"^(?:at\s+)?\(?(?P<v1>{_ANY_VAL})\s+(?P<a1>{_AXIS_ALL})"
    rf"\s*(?:,?\s*(?:and|&)\s+|,\s*|\s+)"
    rf"(?P<v2>{_ANY_VAL})\s+(?P<a2>{_AXIS_ALL})\)?"
    rf"\s+(?:on|in|of|within|inside)\s+(?P<base>.+?)\s*$",
    re.I,
)

# 3. Explicit x=..., y=... pair after base region (requires explicit locative preposition at/around/near):
#    "canvas at x=0.35, y=0.15", "canvas at (x=35%, y=15%)", "canvas at y=20% x=80%"
_XY_KV_AFTER_RE = re.compile(
    rf"^(?P<base>.+?)\s+(?:at|around|near)\s+\(?"
    rf"(?P<k1>[xy])\s*[:=]\s*(?P<v1>{_ANY_VAL})"
    rf"\s*(?:,?\s*(?:and|&)\s+|,\s*|\s+)"
    rf"(?P<k2>[xy])\s*[:=]\s*(?P<v2>{_ANY_VAL})\)?\s*$",
    re.I,
)

# 4. Tuple pair "at (0.4, 0.6)" or "at (35%, 15%)" or "at 0.4, 0.6" after base region.
#    Requires explicit locative preposition (at/around/near) AND at least one explicit % / decimal / fraction
#    so UI labels like "Scale (50%, 50%)", "Gamma (0.5, 1)", or "item (1, 2)" are never misparsed.
_TUPLE_PAREN_RE = re.compile(
    rf"^(?P<base>.+?)\s+(?:at|around|near)\s+\(\s*(?P<v1>{_ANY_VAL})\s*,\s*(?P<v2>{_ANY_VAL})\s*\)\s*$",
    re.I,
)
_TUPLE_AT_RE = re.compile(
    rf"^(?P<base>.+?)\s+(?:at|around|near)\s+(?P<v1>{_ANY_VAL})\s*,\s*(?P<v2>{_ANY_VAL})\s*$",
    re.I,
)
_HAS_EXPLICIT_FMT_RE = re.compile(rf"^(?:{_STRICT_VAL})$")

# General spatial surface/container nouns for single-axis and named fractional phrases (excludes "screen" so
# window-tiling options like "Left half of screen" / "Bottom third of the screen" stay ordinary UI targets).
_SPATIAL_REGION_RE = re.compile(
    r"\b(canvas|drawing|artboard|whiteboard|board|image|photo|picture|artwork|document|page|sheet|"
    r"map|minimap|timeline|track|waveform|graph|chart|plot|diagram|grid|viewport|preview|editor|"
    r"pane|panel|area|region|frame|stage|scene|video|player|workspace|surface|view)\b",
    re.I,
)

# 5. Single-axis directional percentage or fraction (requires explicit "at" + spatial region base, so UI controls
#    like "Margin 10% from top", "Indent 10% from left", or "Volume 30% down" are never misparsed):
#    "timeline at 25% across", "25% across on the timeline", "canvas at 1/3 down"
_SINGLE_AXIS_AFTER_RE = re.compile(
    rf"^(?P<base>.+?)\s+(?:at|around|near)\s+(?P<v>{_PCT_TOK}|{_FRAC_TOK})\s+(?P<a>{_SINGLE_AXIS})\s*$",
    re.I,
)
_SINGLE_AXIS_BEFORE_RE = re.compile(
    rf"^(?:at\s+)?(?P<v>{_PCT_TOK}|{_FRAC_TOK})\s+(?P<a>{_SINGLE_AXIS})\s+(?:on|in|of|along|within|inside)\s+(?P<base>.+?)\s*$",
    re.I,
)

# 6. Named fractional sub-regions at start of target followed by "of <spatial region>":
#    "top-left quarter of canvas", "bottom-right quadrant of the drawing area",
#    "left half of the timeline", "right third of canvas"
_QUARTER_RE = re.compile(
    r"^(?:the\s+)?(?P<vert>top|upper|bottom|lower)[\s-]+(?P<horiz>left|right)\s+(?:quarter|quadrant)\s+of\s+(?P<base>.+?)\s*$",
    re.I,
)
_HALF_RE = re.compile(
    r"^(?:the\s+)?(?P<dir>left|right|top|upper|bottom|lower)\s+half\s+of\s+(?P<base>.+?)\s*$",
    re.I,
)
_THIRD_RE = re.compile(
    r"^(?:the\s+)?(?P<dir>left|right|top|upper|bottom|lower|middle|center|centre)\s+third\s+of\s+(?P<base>.+?)\s*$",
    re.I,
)


def _check_finite_num(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{what} must be a number")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"{what} must be finite")
    return fv


def parse_rel_point(val: Any, what: str = "at") -> tuple[float, float]:
    """Parse a structured ``[x, y]`` relative coordinate in ``0..1`` (or ``0..100`` percentage)."""
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"{what} must be a [x, y] pair")
    x = _check_finite_num(val[0], f"{what}[0]")
    y = _check_finite_num(val[1], f"{what}[1]")
    if x < 0.0 or y < 0.0:
        raise ValueError(f"{what} coordinates [{x}, {y}] must be >= 0")
    if x <= 1.0 and y <= 1.0:
        return (x, y)
    if x <= 100.0 and y <= 100.0:
        return (x / 100.0, y / 100.0)
    raise ValueError(f"{what} coordinates [{x}, {y}] out of range 0..1 (or 0..100%)")


def parse_rel_path(
    val: Any,
    what: str = "path",
    *,
    at: tuple[float, float] | None = None,
    to_at: tuple[float, float] | None = None,
) -> tuple[tuple[float, float], ...]:
    """Parse a multi-point relative ``path: [[x1, y1], [x2, y2], ...]`` inside a grounded target region."""
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"{what} must be a list of [x, y] points")
    if len(val) > MAX_PATH_POINTS:
        raise ValueError(f"{what} exceeds maximum {MAX_PATH_POINTS} waypoints")
    raw_pairs: list[tuple[float, float]] = []
    for idx, pt in enumerate(val):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"{what}[{idx}] must be a [x, y] pair")
        x = _check_finite_num(pt[0], f"{what}[{idx}][0]")
        y = _check_finite_num(pt[1], f"{what}[{idx}][1]")
        if x < 0.0 or y < 0.0 or x > 100.0 or y > 100.0:
            raise ValueError(f"{what}[{idx}] coordinates [{x}, {y}] out of range 0..1 (or 0..100%)")
        raw_pairs.append((x, y))
    # Detect scale across the whole path so a 0..100% path containing [0, 1] is never half-scaled
    is_pct = any(x > 1.0 or y > 1.0 for x, y in raw_pairs)
    pts: list[tuple[float, float]] = [
        (x / 100.0, y / 100.0) if is_pct else (x, y)
        for x, y in raw_pairs
    ]
    if at is not None:
        if not pts or abs(pts[0][0] - at[0]) > 1e-6 or abs(pts[0][1] - at[1]) > 1e-6:
            pts.insert(0, at)
    if to_at is not None:
        if not pts or abs(pts[-1][0] - to_at[0]) > 1e-6 or abs(pts[-1][1] - to_at[1]) > 1e-6:
            pts.append(to_at)
    if len(pts) < 2:
        raise ValueError(f"{what} requires at least 2 waypoints")
    if len(pts) > MAX_PATH_POINTS:
        raise ValueError(f"{what} exceeds maximum {MAX_PATH_POINTS} waypoints")
    return tuple(pts)


def _parse_val_token(tok: str) -> float | None:
    s = tok.strip()
    if s.endswith("%"):
        try:
            v = float(s[:-1].strip())
        except ValueError:
            return None
        return v / 100.0 if 0.0 <= v <= 100.0 else None
    if "/" in s:
        a, b = s.split("/", 1)
        try:
            num, den = float(a.strip()), float(b.strip())
        except ValueError:
            return None
        if den <= 0.0:
            return None
        v = num / den
        return v if 0.0 <= v <= 1.0 else None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if 0.0 <= v <= 1.0 else None


def _classify_axis(axis: str) -> tuple[str, bool] | None:
    """Return ``('x'|'y', reversed_bool)`` for an axis phrase, else None."""
    a = " ".join(axis.strip().lower().split())
    if _X_FWD_RE.match(a):
        return ("x", False)
    if _X_REV_RE.match(a):
        return ("x", True)
    if _Y_FWD_RE.match(a):
        return ("y", False)
    if _Y_REV_RE.match(a):
        return ("y", True)
    return None


def _clean_base(base: str) -> str:
    return " ".join(base.strip(" ,;:-").split())


def _is_spatial_region(base: str) -> bool:
    return bool(_SPATIAL_REGION_RE.search(base))


def _parse_nl_region(text: str, *, allow_named: bool = True) -> tuple[str, tuple[float, float]] | None:
    s = " ".join(text.split())
    if not s:
        return None

    # 1 & 2. Axis-labeled 2D pair (after or before base) — unambiguous for any region name
    for rx in (_AXIS_PAIR_AFTER_RE, _AXIS_PAIR_BEFORE_RE):
        m = rx.match(s)
        if m is None:
            continue
        base = _clean_base(m.group("base"))
        v1 = _parse_val_token(m.group("v1"))
        v2 = _parse_val_token(m.group("v2"))
        c1 = _classify_axis(m.group("a1"))
        c2 = _classify_axis(m.group("a2"))
        if not base or v1 is None or v2 is None or c1 is None or c2 is None or c1[0] == c2[0]:
            continue
        val1 = (1.0 - v1) if c1[1] else v1
        val2 = (1.0 - v2) if c2[1] else v2
        fx, fy = (val1, val2) if c1[0] == "x" else (val2, val1)
        return base, (fx, fy)

    # 3. Explicit "at x=..., y=..." pair
    if m := _XY_KV_AFTER_RE.match(s):
        base = _clean_base(m.group("base"))
        k1, k2 = m.group("k1").lower(), m.group("k2").lower()
        v1, v2 = _parse_val_token(m.group("v1")), _parse_val_token(m.group("v2"))
        if base and k1 != k2 and v1 is not None and v2 is not None:
            fx, fy = (v1, v2) if k1 == "x" else (v2, v1)
            return base, (fx, fy)

    # 4. Tuple pair "at (0.4, 0.6)" / "at (35%, 15%)" / "at 0.4, 0.6"
    for rx in (_TUPLE_PAREN_RE, _TUPLE_AT_RE):
        m = rx.match(s)
        if m is None:
            continue
        base = _clean_base(m.group("base"))
        raw1, raw2 = m.group("v1").strip(), m.group("v2").strip()
        if not (_HAS_EXPLICIT_FMT_RE.match(raw1) or _HAS_EXPLICIT_FMT_RE.match(raw2)):
            continue
        v1, v2 = _parse_val_token(raw1), _parse_val_token(raw2)
        if base and v1 is not None and v2 is not None:
            return base, (v1, v2)

    # 5. Single-axis directional percentage / fraction (requires spatial region base)
    for rx in (_SINGLE_AXIS_AFTER_RE, _SINGLE_AXIS_BEFORE_RE):
        m = rx.match(s)
        if m is None:
            continue
        base = _clean_base(m.group("base"))
        v = _parse_val_token(m.group("v"))
        c = _classify_axis(m.group("a"))
        if not base or not _is_spatial_region(base) or v is None or c is None:
            continue
        val = (1.0 - v) if c[1] else v
        return base, ((val, 0.5) if c[0] == "x" else (0.5, val))

    if not allow_named:
        return None

    # 6. Named fractional sub-regions at start of target followed by "of <spatial region>"
    if m := _QUARTER_RE.match(s):
        base = _clean_base(m.group("base"))
        if base and _is_spatial_region(base):
            fx = 0.25 if m.group("horiz").lower() == "left" else 0.75
            fy = 0.25 if m.group("vert").lower() in ("top", "upper") else 0.75
            return base, (fx, fy)

    if m := _HALF_RE.match(s):
        base = _clean_base(m.group("base"))
        if base and _is_spatial_region(base):
            d = m.group("dir").lower()
            rel = {
                "left": (0.25, 0.5), "right": (0.75, 0.5),
                "top": (0.5, 0.25), "upper": (0.5, 0.25),
                "bottom": (0.5, 0.75), "lower": (0.5, 0.75),
            }[d]
            return base, rel

    if m := _THIRD_RE.match(s):
        base = _clean_base(m.group("base"))
        if base and _is_spatial_region(base):
            d = m.group("dir").lower()
            rel = {
                "left": (1.0 / 6.0, 0.5), "right": (5.0 / 6.0, 0.5),
                "top": (0.5, 1.0 / 6.0), "upper": (0.5, 1.0 / 6.0),
                "bottom": (0.5, 5.0 / 6.0), "lower": (0.5, 5.0 / 6.0),
                "middle": (0.5, 0.5), "center": (0.5, 0.5), "centre": (0.5, 0.5),
            }[d]
            return base, rel

    return None


def parse_region_target(
    target: str,
    explicit_at: tuple[float, float] | None = None,
) -> tuple[str, tuple[float, float] | None]:
    """Split a target string into ``(clean_base_region, normalized_xy_or_None)``.

    Preserves any leading ``#cid`` prefix. If ``explicit_at`` is supplied AND ``target`` also carries an inline
    natural-language relative phrase, the phrase is still stripped so the grounder and region cache receive the
    clean base region name while ``explicit_at`` takes precedence.
    """
    raw = (target or "").strip()
    if not raw:
        return "", explicit_at
    cid_prefix = ""
    body = raw
    if m := _CID_PREFIX_RE.match(raw):
        cid_prefix, body = m.group(1) + " ", m.group(2).strip()
    parsed = _parse_nl_region(body, allow_named=not cid_prefix)
    if parsed is not None:
        base, nl_at = parsed
        return f"{cid_prefix}{base}", (explicit_at if explicit_at is not None else nl_at)
    return raw, explicit_at


def region_cache_key(base_target: str) -> str:
    """Canonical cache key for a grounded region description (``"the Canvas"`` -> ``"canvas"``)."""
    raw = (base_target or "").strip()
    if m := _CID_PREFIX_RE.match(raw):
        raw = m.group(2).strip()
    norm = " ".join(raw.strip(" '\"").lower().split())
    norm = _LEADING_ARTICLE_RE.sub("", norm).strip(" '\"")
    return norm


def project_region_point(rect: GRect, at: tuple[float, float]) -> GPoint:
    """Project normalized ``(fx, fy)`` in ``0..1`` onto an interior pixel strictly inside ``rect``."""
    if rect.w <= 0 or rect.h <= 0:
        return GPoint(rect.x, rect.y)
    fx = max(0.0, min(1.0, float(at[0])))
    fy = max(0.0, min(1.0, float(at[1])))
    x = max(rect.x, min(rect.x2 - 1, rect.x + round(fx * rect.w)))
    y = max(rect.y, min(rect.y2 - 1, rect.y + round(fy * rect.h)))
    return GPoint(x, y)


def has_distinct_rel(a: tuple[float, float], b: tuple[float, float], eps: float = 0.01) -> bool:
    """True when two normalized region points are meaningfully distinct."""
    return abs(a[0] - b[0]) >= eps or abs(a[1] - b[1]) >= eps
