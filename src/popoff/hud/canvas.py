"""Cairo + PangoCairo overlay canvas renderer and hit-region layout engine.

Renders all multi-monitor OS-level overlays onto a monitor-local Cairo context and returns
precise ``HitTarget`` rectangles for interactive controls (hover/visible ``X`` dismiss buttons
and optional overflow scroll buttons), keeping the rest of every monitor 100% click-through.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo  # noqa: E402

from .model import RGBA, Annotation, HudView, Ring, annotation_belongs_to_monitor  # noqa: E402

UI_FONT = "Inter, Noto Sans, DejaVu Sans, sans-serif"
MONO_FONT = "JetBrains Mono, DejaVu Sans Mono, monospace"

RING_TARGET: RGBA = (0.29, 0.85, 1.00, 1.0)
RING_CONFIRM: RGBA = (1.00, 0.68, 0.22, 1.0)
CARD_BG_DEFAULT: RGBA = (0.07, 0.085, 0.12, 0.93)
CARD_FG_DEFAULT: RGBA = (0.94, 0.96, 0.99, 1.0)
ACCENT_TEACHING: RGBA = (0.30, 0.78, 1.00, 1.0)
ACCENT_STEP: RGBA = (0.22, 0.74, 0.97, 1.0)
ACCENT_DONE: RGBA = (0.20, 0.88, 0.59, 1.0)
ACCENT_ACTIVE: RGBA = (0.30, 0.78, 1.00, 1.0)
ACCENT_FAIL: RGBA = (1.00, 0.36, 0.42, 1.0)
ACCENT_WARN: RGBA = (1.00, 0.76, 0.30, 1.0)

TOP_BAR_CLEARANCE = 104  # clears Omarchy 30px bar + PopOff top HUD bar + breathing room
EDGE_MARGIN = 24


@dataclass(frozen=True)
class HitTarget:
    """Interactive rectangle in monitor-local pixel coordinates."""

    action: str  # dismiss | scroll_up | scroll_down
    ann_id: str
    x: int
    y: int
    w: int
    h: int

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


def _luminance(rgba: RGBA) -> float:
    return 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]


def _rounded(cr: Any, x: float, y: float, w: float, h: float, r: float) -> None:
    r = max(0.0, min(r, w / 2.0, h / 2.0))
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2.0, 0.0)
    cr.arc(x + w - r, y + h - r, r, 0.0, math.pi / 2.0)
    cr.arc(x + r, y + h - r, r, math.pi / 2.0, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 3.0 * math.pi / 2.0)
    cr.close_path()


def _clamp(v: float, lo: float, hi: float) -> float:
    if hi < lo:
        return lo
    return max(lo, min(hi, v))


def _make_layout(
    cr: Any,
    text: str,
    size_px: float,
    weight: Pango.Weight = Pango.Weight.NORMAL,
    family: str = UI_FONT,
    max_width_px: int | None = None,
    line_spacing: float = 1.32,
) -> tuple[Pango.Layout, int, int]:
    layout = PangoCairo.create_layout(cr)
    desc = Pango.FontDescription()
    desc.set_family(family)
    desc.set_weight(weight)
    desc.set_absolute_size(int(round(size_px * Pango.SCALE)))
    layout.set_font_description(desc)
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    if hasattr(layout, "set_line_spacing"):
        layout.set_line_spacing(line_spacing)
    if max_width_px is not None and max_width_px > 0:
        layout.set_width(int(max_width_px * Pango.SCALE))
    layout.set_text(text, -1)
    w, h = layout.get_pixel_size()
    return layout, w, h


def _draw_shadow(cr: Any, x: float, y: float, w: float, h: float, r: float, alpha: float = 1.0) -> None:
    for spread, dy, a in ((14, 8, 0.14), (8, 4, 0.18), (3, 2, 0.22)):
        cr.set_source_rgba(0.01, 0.02, 0.04, a * alpha)
        _rounded(cr, x - spread * 0.4, y - spread * 0.2 + dy, w + spread * 0.8, h + spread * 0.6, r + spread * 0.35)
        cr.fill()


def _draw_dismiss_button(
    cr: Any,
    cx: float,
    cy: float,
    radius: float,
    hovered: bool,
    light_bg: bool,
    alpha: float,
    ann_id: str,
    mw: int,
    mh: int,
    hits: list[HitTarget],
) -> None:
    cr.new_path()
    if hovered:
        cr.set_source_rgba(1.0, 0.36, 0.42, 0.32 * alpha)
        cr.arc(cx, cy, radius + 3.5, 0, 2 * math.pi)
        cr.fill()
        cr.new_path()
        cr.set_source_rgba(0.95, 0.27, 0.36, 0.96 * alpha)
        cr.arc(cx, cy, radius, 0, 2 * math.pi)
        cr.fill()
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.98 * alpha)
    else:
        if light_bg:
            cr.set_source_rgba(0.06, 0.09, 0.16, 0.12 * alpha)
        else:
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.12 * alpha)
        cr.arc(cx, cy, radius, 0, 2 * math.pi)
        cr.fill()
        cr.new_path()
        if light_bg:
            cr.set_source_rgba(0.06, 0.09, 0.16, 0.26 * alpha)
        else:
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.22 * alpha)
        cr.set_line_width(1.0)
        cr.arc(cx, cy, radius, 0, 2 * math.pi)
        cr.stroke()
        if light_bg:
            cr.set_source_rgba(0.10, 0.14, 0.22, 0.84 * alpha)
        else:
            cr.set_source_rgba(0.94, 0.96, 0.99, 0.84 * alpha)

    arm = radius * 0.40
    cr.new_path()
    cr.set_line_width(1.8)
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.move_to(cx - arm, cy - arm)
    cr.line_to(cx + arm, cy + arm)
    cr.move_to(cx + arm, cy - arm)
    cr.line_to(cx - arm, cy + arm)
    cr.stroke()

    pad = 4.0
    hx = int(max(0, math.floor(cx - radius - pad)))
    hy = int(max(0, math.floor(cy - radius - pad)))
    hx2 = int(min(mw, math.ceil(cx + radius + pad)))
    hy2 = int(min(mh, math.ceil(cy + radius + pad)))
    if hx2 > hx and hy2 > hy:
        hits.append(HitTarget("dismiss", ann_id, hx, hy, hx2 - hx, hy2 - hy))


def _draw_label_pill(
    cr: Any,
    text: str,
    anchor_x: float,
    anchor_y: float,
    accent: RGBA,
    fg: RGBA,
    bg: RGBA,
    font_scale: float,
    alpha: float,
    mw: int,
    mh: int,
    prefer_above: bool = True,
    avoid_rect: tuple[float, float, float, float] | None = None,
    dismiss_id: str | None = None,
    hovered_hit: tuple[str, str] | None = None,
    hits: list[HitTarget] | None = None,
) -> tuple[float, float, float, float]:
    """Draw a crisp floating label tag with optional embedded X dismiss button, clamped inside monitor bounds."""
    fs = 13.0 * font_scale
    pad_x = 12.0 * min(1.3, font_scale)
    pad_y = 6.0 * min(1.3, font_scale)
    x_btn_r = 9.5 * min(1.25, max(0.9, font_scale))
    x_reserve = (x_btn_r * 2 + 8.0) if dismiss_id else 0.0
    max_text_w = max(120, min(int(360 * font_scale), mw - 80))

    layout, tw, th = _make_layout(cr, text, fs, Pango.Weight.SEMIBOLD, max_width_px=max_text_w, line_spacing=1.2)
    pw = tw + pad_x * 2 + x_reserve + 6.0
    ph = max(th + pad_y * 2, (x_btn_r * 2 + 8.0) if dismiss_id else 0.0)

    px = _clamp(anchor_x - pw / 2.0, 12.0, mw - pw - 12.0)
    if avoid_rect is not None:
        rx, ry, rw, rh = avoid_rect
        above_y = ry - ph - 10.0
        below_y = ry + rh + 10.0
        if prefer_above and above_y >= 12.0:
            py = above_y
        elif below_y + ph <= mh - 12.0:
            py = below_y
        else:
            py = _clamp(above_y, 12.0, mh - ph - 12.0)
    else:
        py = _clamp(anchor_y - ph - 10.0 if prefer_above else anchor_y + 10.0, 12.0, mh - ph - 12.0)

    rad = min(ph / 2.0, 14.0)
    light_bg = _luminance(bg) > 0.62
    _draw_shadow(cr, px, py, pw, ph, rad, alpha=alpha * 0.85)
    cr.set_source_rgba(bg[0], bg[1], bg[2], bg[3] * alpha)
    _rounded(cr, px, py, pw, ph, rad)
    cr.fill()

    cr.set_line_width(1.25)
    cr.set_source_rgba(accent[0], accent[1], accent[2], 0.68 * alpha)
    _rounded(cr, px + 0.5, py + 0.5, pw - 1.0, ph - 1.0, rad)
    cr.stroke()

    # Accent dot on left
    dot_x = px + pad_x * 0.72
    dot_y = py + ph / 2.0
    cr.new_path()
    cr.set_source_rgba(accent[0], accent[1], accent[2], alpha)
    cr.arc(dot_x, dot_y, 3.2, 0, 2 * math.pi)
    cr.fill()

    cr.save()
    cr.set_source_rgba(fg[0], fg[1], fg[2], fg[3] * alpha)
    cr.move_to(px + pad_x + 6.0, py + (ph - th) / 2.0)
    PangoCairo.show_layout(cr, layout)
    cr.new_path()
    cr.restore()

    if dismiss_id and hits is not None:
        bx = px + pw - pad_x * 0.55 - x_btn_r
        by = py + ph / 2.0
        _draw_dismiss_button(
            cr, bx, by, x_btn_r, hovered_hit == ("dismiss", dismiss_id), light_bg, alpha, dismiss_id, mw, mh, hits
        )
    return (px, py, pw, ph)


def ring_belongs_to_monitor(ring: Ring, mon_rect: tuple[int, int, int, int]) -> bool:
    mx, my, mw, mh = mon_rect
    rx, ry, rw, rh = ring.rect
    cx, cy = rx + rw // 2, ry + rh // 2
    return mx <= cx < mx + mw and my <= cy < my + mh


def _draw_ring_or_circle(
    cr: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    rgb: RGBA,
    alpha: float,
    is_circle: bool,
    dt: float,
    pulse: bool = False,
) -> None:
    if pulse:
        alpha = alpha * (0.76 + 0.24 * (0.5 + 0.5 * math.sin(dt * 3.0 * math.pi)))
    grow = 8.0 * (1.0 - min(1.0, max(0.0, dt) / 0.18)) ** 3
    gx, gy = x - grow, y - grow
    gw, gh = max(4.0, w + 2.0 * grow), max(4.0, h + 2.0 * grow)

    def _trace(inset: float = 0.0) -> None:
        ix, iy = gx + inset, gy + inset
        iw, ih = max(2.0, gw - 2.0 * inset), max(2.0, gh - 2.0 * inset)
        if is_circle:
            cr.save()
            cr.translate(ix + iw / 2.0, iy + ih / 2.0)
            cr.scale(iw / 2.0, ih / 2.0)
            cr.new_sub_path()
            cr.arc(0.0, 0.0, 1.0, 0.0, 2.0 * math.pi)
            cr.restore()
        else:
            rad = min(12.0, iw / 4.0, ih / 4.0)
            _rounded(cr, ix, iy, iw, ih, rad)

    # Faint translucent tint inside
    cr.set_source_rgba(rgb[0], rgb[1], rgb[2], 0.07 * alpha)
    _trace()
    cr.fill()

    # Soft layered outer glow
    for k in range(4, 0, -1):
        cr.set_line_width(5.5 + k * 2.6)
        cr.set_source_rgba(rgb[0], rgb[1], rgb[2], 0.065 * alpha * (5 - k) / 4.0)
        _trace()
        cr.stroke()

    # Crisp dark halo separates ring from light pages & vivid buttons
    cr.set_line_width(6.8)
    cr.set_source_rgba(0.02, 0.03, 0.05, 0.62 * alpha)
    _trace()
    cr.stroke()

    # Vivid core stroke
    cr.set_line_width(3.4)
    cr.set_source_rgba(rgb[0], rgb[1], rgb[2], alpha)
    _trace()
    cr.stroke()

    # Hairline inner specular highlight
    cr.set_line_width(1.0)
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.52 * alpha)
    _trace(inset=2.8)
    cr.stroke()


def _draw_legacy_ring(
    cr: Any,
    ring: Ring,
    mon_rect: tuple[int, int, int, int],
    now: float,
) -> None:
    a = ring.alpha(now)
    if a <= 0.0:
        return
    mx, my, mw, mh = mon_rect
    rx, ry, rw, rh = ring.rect
    lx, ly = float(rx - mx), float(ry - my)
    rgb = RING_CONFIRM if ring.kind == "confirm" else RING_TARGET
    _draw_ring_or_circle(cr, lx, ly, float(rw), float(rh), rgb, a, is_circle=False, dt=now - ring.t0,
                         pulse=(ring.kind == "confirm"))
    if ring.label:
        _draw_label_pill(
            cr,
            ring.label,
            lx + rw / 2.0,
            ly,
            accent=rgb,
            fg=CARD_FG_DEFAULT,
            bg=CARD_BG_DEFAULT,
            font_scale=1.0,
            alpha=a,
            mw=mw,
            mh=mh,
            prefer_above=True,
            avoid_rect=(lx, ly, float(rw), float(rh)),
        )


def _draw_spotlights(
    cr: Any,
    spotlights: list[Annotation],
    mon_rect: tuple[int, int, int, int],
    now: float,
    hovered_hit: tuple[str, str] | None,
    hits: list[HitTarget],
) -> None:
    mx, my, mw, mh = mon_rect
    valid: list[tuple[Annotation, float, float, float, float, float]] = []
    max_dim = 0.0
    for ann in spotlights:
        a = ann.alpha(now)
        if a <= 0.0:
            continue
        if ann.rect is not None:
            rx, ry, rw, rh = ann.rect
            lx, ly, lw, lh = float(rx - mx) - 8.0, float(ry - my) - 8.0, float(rw) + 16.0, float(rh) + 16.0
        elif ann.point is not None:
            r = float(ann.radius or 56)
            lx, ly, lw, lh = float(ann.point[0] - mx) - r, float(ann.point[1] - my) - r, 2 * r, 2 * r
        else:
            continue
        valid.append((ann, lx, ly, lw, lh, a))
        max_dim = max(max_dim, ann.dim_alpha * a)
    if not valid:
        return

    # Single unified EVEN_ODD dim veil across monitor with clean rounded cutouts
    cr.save()
    cr.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
    cr.rectangle(0, 0, mw, mh)
    for ann, lx, ly, lw, lh, _a in valid:
        if ann.shape == "circle":
            cr.new_sub_path()
            cr.arc(lx + lw / 2.0, ly + lh / 2.0, max(lw, lh) / 2.0, 0, 2 * math.pi)
        else:
            _rounded(cr, lx, ly, lw, lh, min(14.0, lw / 4.0, lh / 4.0))
    cr.set_source_rgba(0.03, 0.04, 0.07, max_dim)
    cr.fill()
    cr.restore()

    for ann, lx, ly, lw, lh, a in valid:
        accent = ann.style.fg_rgba(ACCENT_TEACHING)
        _draw_ring_or_circle(cr, lx, ly, lw, lh, accent, a, is_circle=(ann.shape == "circle"), dt=now - ann.t0)
        if ann.label:
            _draw_label_pill(
                cr, ann.label, lx + lw / 2.0, ly, accent=accent, fg=CARD_FG_DEFAULT,
                bg=ann.style.bg_rgba(CARD_BG_DEFAULT), font_scale=ann.style.font_scale, alpha=a,
                mw=mw, mh=mh, prefer_above=True, avoid_rect=(lx, ly, lw, lh),
                dismiss_id=ann.id if ann.dismissible else None, hovered_hit=hovered_hit, hits=hits,
            )
        elif ann.dismissible:
            _draw_dismiss_button(
                cr, _clamp(lx + lw + 6.0, 16.0, mw - 16.0), _clamp(ly - 6.0, 16.0, mh - 16.0),
                11.0, hovered_hit == ("dismiss", ann.id), False, a, ann.id, mw, mh, hits,
            )


def _draw_highlight(
    cr: Any,
    ann: Annotation,
    mon_rect: tuple[int, int, int, int],
    now: float,
    hovered_hit: tuple[str, str] | None,
    hits: list[HitTarget],
) -> None:
    if ann.rect is None:
        return
    a = ann.alpha(now)
    if a <= 0.0:
        return
    mx, my, mw, mh = mon_rect
    rx, ry, rw, rh = ann.rect
    lx, ly, lw, lh = float(rx - mx), float(ry - my), float(rw), float(rh)
    accent = ann.style.fg_rgba(ACCENT_TEACHING)
    rad = min(10.0, lw / 4.0, lh / 4.0)

    # Soft translucent fill + crisp border
    cr.set_source_rgba(accent[0], accent[1], accent[2], 0.13 * a)
    _rounded(cr, lx, ly, lw, lh, rad)
    cr.fill()
    cr.set_line_width(5.5)
    cr.set_source_rgba(0.02, 0.03, 0.05, 0.55 * a)
    _rounded(cr, lx, ly, lw, lh, rad)
    cr.stroke()
    cr.set_line_width(2.6)
    cr.set_source_rgba(accent[0], accent[1], accent[2], 0.96 * a)
    _rounded(cr, lx, ly, lw, lh, rad)
    cr.stroke()

    if ann.label:
        _draw_label_pill(
            cr, ann.label, lx + lw / 2.0, ly, accent=accent, fg=CARD_FG_DEFAULT,
            bg=ann.style.bg_rgba(CARD_BG_DEFAULT), font_scale=ann.style.font_scale, alpha=a,
            mw=mw, mh=mh, prefer_above=True, avoid_rect=(lx, ly, lw, lh),
            dismiss_id=ann.id if ann.dismissible else None, hovered_hit=hovered_hit, hits=hits,
        )
    elif ann.dismissible:
        _draw_dismiss_button(
            cr, _clamp(lx + lw + 6.0, 16.0, mw - 16.0), _clamp(ly - 6.0, 16.0, mh - 16.0),
            11.0, hovered_hit == ("dismiss", ann.id), False, a, ann.id, mw, mh, hits,
        )


def _draw_circle_ann(
    cr: Any,
    ann: Annotation,
    mon_rect: tuple[int, int, int, int],
    now: float,
    hovered_hit: tuple[str, str] | None,
    hits: list[HitTarget],
) -> None:
    a = ann.alpha(now)
    if a <= 0.0:
        return
    mx, my, mw, mh = mon_rect
    if ann.rect is not None:
        rx, ry, rw, rh = ann.rect
        lx, ly, lw, lh = float(rx - mx), float(ry - my), float(rw), float(rh)
    elif ann.point is not None:
        r = float(ann.radius or 36)
        lx, ly, lw, lh = float(ann.point[0] - mx) - r, float(ann.point[1] - my) - r, 2 * r, 2 * r
    else:
        return
    accent = ann.style.fg_rgba(RING_TARGET)
    is_circle = ann.kind == "circle" or ann.shape == "circle"
    _draw_ring_or_circle(cr, lx, ly, lw, lh, accent, a, is_circle=is_circle, dt=now - ann.t0)

    if ann.label:
        _draw_label_pill(
            cr, ann.label, lx + lw / 2.0, ly, accent=accent, fg=CARD_FG_DEFAULT,
            bg=ann.style.bg_rgba(CARD_BG_DEFAULT), font_scale=ann.style.font_scale, alpha=a,
            mw=mw, mh=mh, prefer_above=True, avoid_rect=(lx, ly, lw, lh),
            dismiss_id=ann.id if ann.dismissible else None, hovered_hit=hovered_hit, hits=hits,
        )
    elif ann.dismissible:
        _draw_dismiss_button(
            cr, _clamp(lx + lw + 6.0, 16.0, mw - 16.0), _clamp(ly - 6.0, 16.0, mh - 16.0),
            11.0, hovered_hit == ("dismiss", ann.id), False, a, ann.id, mw, mh, hits,
        )


def _rect_edge_point(fx: float, fy: float, rx: float, ry: float, rw: float, rh: float) -> tuple[float, float]:
    """Point on the boundary of rect closest to the ray from (fx, fy) toward rect center."""
    cx, cy = rx + rw / 2.0, ry + rh / 2.0
    dx, dy = cx - fx, cy - fy
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return (cx, ry)
    sx = (rw / 2.0 + 6.0) / abs(dx) if abs(dx) > 1e-3 else 1e9
    sy = (rh / 2.0 + 6.0) / abs(dy) if abs(dy) > 1e-3 else 1e9
    t = min(sx, sy)
    return (cx - dx * t, cy - dy * t)


def _draw_arrow(
    cr: Any,
    ann: Annotation,
    mon_rect: tuple[int, int, int, int],
    now: float,
    hovered_hit: tuple[str, str] | None,
    hits: list[HitTarget],
) -> None:
    a = ann.alpha(now)
    if a <= 0.0:
        return
    mx, my, mw, mh = mon_rect
    if ann.from_pt is None and ann.to_pt is None and ann.rect is None:
        return

    if ann.to_pt is not None:
        tx, ty = float(ann.to_pt[0] - mx), float(ann.to_pt[1] - my)
    elif ann.rect is not None:
        rx, ry, rw, rh = ann.rect
        lrx, lry = float(rx - mx), float(ry - my)
        if ann.from_pt is not None:
            tx, ty = _rect_edge_point(float(ann.from_pt[0] - mx), float(ann.from_pt[1] - my), lrx, lry, float(rw), float(rh))
        else:
            tx, ty = lrx + rw / 2.0, lry
    else:
        return

    if ann.from_pt is not None:
        fx, fy = float(ann.from_pt[0] - mx), float(ann.from_pt[1] - my)
    else:
        fx, fy = _clamp(tx - 90.0, 40.0, mw - 40.0), _clamp(ty - 70.0, 40.0, mh - 40.0)

    dx, dy = tx - fx, ty - fy
    dist = math.hypot(dx, dy)
    if dist < 4.0:
        return

    # Gentle natural curve perpendicular to shaft (flat when very short)
    curve = min(28.0, dist * 0.14)
    nx, ny = -dy / dist, dx / dist
    cpx, cpy = (fx + tx) / 2.0 + nx * curve, (fy + ty) / 2.0 + ny * curve
    # Tangent at tip for crisp arrowhead orientation
    ang = math.atan2(ty - cpy, tx - cpx)
    head_len = 15.0 * min(1.4, max(0.85, ann.style.font_scale))
    head_ang = 0.46
    # Shorten curve slightly so shaft meets base of arrowhead cleanly
    shaft_tx = tx - math.cos(ang) * (head_len * 0.65)
    shaft_ty = ty - math.sin(ang) * (head_len * 0.65)

    accent = ann.style.fg_rgba(ACCENT_TEACHING)

    def _curve_path() -> None:
        cr.new_sub_path()
        cr.move_to(fx, fy)
        cr.curve_to(
            fx + (cpx - fx) * 0.66,
            fy + (cpy - fy) * 0.66,
            shaft_tx + (cpx - shaft_tx) * 0.66,
            shaft_ty + (cpy - shaft_ty) * 0.66,
            shaft_tx,
            shaft_ty,
        )

    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    # Soft glow
    cr.set_line_width(11.0)
    cr.set_source_rgba(accent[0], accent[1], accent[2], 0.18 * a)
    _curve_path()
    cr.stroke()
    # Dark outer casing
    cr.set_line_width(6.6)
    cr.set_source_rgba(0.02, 0.03, 0.05, 0.68 * a)
    _curve_path()
    cr.stroke()
    # Bright shaft
    cr.set_line_width(3.4)
    cr.set_source_rgba(accent[0], accent[1], accent[2], a)
    _curve_path()
    cr.stroke()

    # Filled chevron arrowhead with dark casing
    p1x, p1y = tx - head_len * math.cos(ang - head_ang), ty - head_len * math.sin(ang - head_ang)
    p2x, p2y = tx - head_len * math.cos(ang + head_ang), ty - head_len * math.sin(ang + head_ang)
    notch_x, notch_y = tx - head_len * 0.72 * math.cos(ang), ty - head_len * 0.72 * math.sin(ang)

    def _head_path() -> None:
        cr.new_sub_path()
        cr.move_to(tx, ty)
        cr.line_to(p1x, p1y)
        cr.line_to(notch_x, notch_y)
        cr.line_to(p2x, p2y)
        cr.close_path()

    cr.set_line_join(cairo.LINE_JOIN_ROUND)
    cr.set_line_width(3.0)
    cr.set_source_rgba(0.02, 0.03, 0.05, 0.72 * a)
    _head_path()
    cr.stroke_preserve()
    cr.set_source_rgba(accent[0], accent[1], accent[2], a)
    cr.fill()

    # Optional tail callout label
    if ann.label:
        _draw_label_pill(
            cr, ann.label, fx, fy, accent=accent, fg=CARD_FG_DEFAULT,
            bg=ann.style.bg_rgba(CARD_BG_DEFAULT), font_scale=ann.style.font_scale, alpha=a,
            mw=mw, mh=mh, prefer_above=(fy <= ty),
            dismiss_id=ann.id if ann.dismissible else None, hovered_hit=hovered_hit, hits=hits,
        )
    elif ann.dismissible:
        _draw_dismiss_button(
            cr, _clamp(fx, 16.0, mw - 16.0), _clamp(fy, 16.0, mh - 16.0),
            10.5, hovered_hit == ("dismiss", ann.id), False, a, ann.id, mw, mh, hits,
        )


def _draw_step_badge(
    cr: Any,
    ann: Annotation,
    mon_rect: tuple[int, int, int, int],
    now: float,
    hovered_hit: tuple[str, str] | None,
    hits: list[HitTarget],
) -> None:
    a = ann.alpha(now)
    if a <= 0.0:
        return
    mx, my, mw, mh = mon_rect
    accent = ann.style.bg_rgba(ACCENT_STEP)
    fg = ann.style.fg_rgba((0.03, 0.05, 0.09, 1.0) if _luminance(accent) > 0.5 else CARD_FG_DEFAULT)
    scale = ann.style.font_scale

    if ann.rect is not None:
        rx, ry, rw, rh = ann.rect
        lx, ly, lw, lh = float(rx - mx), float(ry - my), float(rw), float(rh)
        # Subtle companion border around the step's target rect
        cr.set_line_width(4.5)
        cr.set_source_rgba(0.02, 0.03, 0.05, 0.50 * a)
        _rounded(cr, lx, ly, lw, lh, min(10.0, lw / 4.0, lh / 4.0))
        cr.stroke()
        cr.set_line_width(2.2)
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.85 * a)
        _rounded(cr, lx, ly, lw, lh, min(10.0, lw / 4.0, lh / 4.0))
        cr.stroke()
        cx, cy = lx, ly
    elif ann.point is not None:
        cx, cy = float(ann.point[0] - mx), float(ann.point[1] - my)
    else:
        return

    r = 15.0 * min(1.5, max(0.85, scale))
    cx = _clamp(cx, r + 8.0, mw - r - 8.0)
    cy = _clamp(cy, r + 8.0, mh - r - 8.0)

    # Drop shadow + dark rim + bright badge fill + inner highlight
    cr.new_path()
    cr.set_source_rgba(0.01, 0.02, 0.04, 0.36 * a)
    cr.arc(cx, cy + 3.0, r + 2.5, 0, 2 * math.pi)
    cr.fill()
    cr.new_path()
    cr.set_source_rgba(0.03, 0.04, 0.07, 0.90 * a)
    cr.arc(cx, cy, r + 2.2, 0, 2 * math.pi)
    cr.fill()
    cr.new_path()
    cr.set_source_rgba(accent[0], accent[1], accent[2], a)
    cr.arc(cx, cy, r, 0, 2 * math.pi)
    cr.fill()
    cr.new_path()
    cr.set_line_width(1.2)
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.45 * a)
    cr.arc(cx, cy, r - 1.2, 0, 2 * math.pi)
    cr.stroke()

    badge_txt = str(ann.step if ann.step is not None else "1")
    layout, tw, th = _make_layout(cr, badge_txt, 14.0 * min(1.5, scale), Pango.Weight.BOLD, line_spacing=1.0)
    cr.save()
    cr.set_source_rgba(fg[0], fg[1], fg[2], fg[3] * a)
    cr.move_to(cx - tw / 2.0, cy - th / 2.0)
    PangoCairo.show_layout(cr, layout)
    cr.new_path()
    cr.restore()

    if ann.label:
        # Place caption pill cleanly right beside the pin (above target rect border when rect is present)
        fs = 12.5 * scale
        pad_x, pad_y = 11.0, 6.0
        x_btn_r = 9.0
        x_res = (x_btn_r * 2 + 8.0) if ann.dismissible else 0.0
        llay, ltw, lth = _make_layout(cr, ann.label, fs, Pango.Weight.SEMIBOLD, max_width_px=min(280, mw - 100), line_spacing=1.2)
        pw = ltw + pad_x * 2 + x_res
        ph = max(lth + pad_y * 2, 28.0)
        px = cx + r + 8.0
        if px + pw > mw - 12.0:
            px = max(12.0, cx - r - 8.0 - pw)
        target_py = (cy - ph - 5.0) if ann.rect is not None else (cy - ph / 2.0)
        py = _clamp(target_py, 12.0, mh - ph - 12.0)
        rad = min(ph / 2.0, 12.0)
        _draw_shadow(cr, px, py, pw, ph, rad, alpha=a * 0.75)
        cr.set_source_rgba(CARD_BG_DEFAULT[0], CARD_BG_DEFAULT[1], CARD_BG_DEFAULT[2], CARD_BG_DEFAULT[3] * a)
        _rounded(cr, px, py, pw, ph, rad)
        cr.fill()
        cr.set_line_width(1.1)
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.55 * a)
        _rounded(cr, px + 0.5, py + 0.5, pw - 1.0, ph - 1.0, rad)
        cr.stroke()
        cr.save()
        cr.set_source_rgba(CARD_FG_DEFAULT[0], CARD_FG_DEFAULT[1], CARD_FG_DEFAULT[2], a)
        cr.move_to(px + pad_x, py + (ph - lth) / 2.0)
        PangoCairo.show_layout(cr, llay)
        cr.new_path()
        cr.restore()
        if ann.dismissible:
            _draw_dismiss_button(
                cr, px + pw - pad_x * 0.55 - x_btn_r, py + ph / 2.0, x_btn_r,
                hovered_hit == ("dismiss", ann.id), False, a, ann.id, mw, mh, hits,
            )
    elif ann.dismissible:
        _draw_dismiss_button(
            cr, _clamp(cx + r + 5.0, 14.0, mw - 14.0), _clamp(cy - r - 2.0, 14.0, mh - 14.0),
            9.5, hovered_hit == ("dismiss", ann.id), False, a, ann.id, mw, mh, hits,
        )


def _anchor_box(
    anchor: str,
    bw: float,
    bh: float,
    mw: int,
    mh: int,
    mon_rect: tuple[int, int, int, int],
    target_rect: tuple[int, int, int, int] | None,
    anchor_pt: tuple[int, int] | None,
    stack_offsets: dict[str, float],
) -> tuple[float, float]:
    """Compute top-left monitor-local position for a card or checklist with vertical stacking per anchor."""
    mx, my, _, _ = mon_rect
    if anchor == "near_target" and (anchor_pt is not None or target_rect is not None):
        if target_rect is not None:
            tx, ty, tw, th = target_rect
            lx, ly = float(tx - mx), float(ty - my)
            # Prefer right of target, then left, then below, then above
            if lx + tw + 16.0 + bw <= mw - EDGE_MARGIN:
                x, y = lx + tw + 16.0, ly
            elif lx - 16.0 - bw >= EDGE_MARGIN:
                x, y = lx - 16.0 - bw, ly
            elif ly + th + 14.0 + bh <= mh - EDGE_MARGIN:
                x, y = lx, ly + th + 14.0
            else:
                x, y = lx, ly - bh - 14.0
            return (_clamp(x, EDGE_MARGIN, mw - bw - EDGE_MARGIN), _clamp(y, TOP_BAR_CLEARANCE * 0.5, mh - bh - EDGE_MARGIN))
        assert anchor_pt is not None
        lx, ly = float(anchor_pt[0] - mx), float(anchor_pt[1] - my)
        x = lx + 16.0 if lx + 16.0 + bw <= mw - EDGE_MARGIN else lx - bw - 16.0
        y = ly - bh / 2.0
        return (_clamp(x, EDGE_MARGIN, mw - bw - EDGE_MARGIN), _clamp(y, TOP_BAR_CLEARANCE * 0.5, mh - bh - EDGE_MARGIN))

    used = stack_offsets.get(anchor, 0.0)
    gap = 12.0
    if anchor == "top":
        x = (mw - bw) / 2.0
        y = TOP_BAR_CLEARANCE + used
        stack_offsets[anchor] = used + bh + gap
    elif anchor == "top_left":
        x = EDGE_MARGIN
        y = TOP_BAR_CLEARANCE + used
        stack_offsets[anchor] = used + bh + gap
    elif anchor == "top_right":
        x = mw - bw - EDGE_MARGIN
        y = TOP_BAR_CLEARANCE + used
        stack_offsets[anchor] = used + bh + gap
    elif anchor == "center":
        x = (mw - bw) / 2.0
        y = (mh - bh) / 2.0 + used
        stack_offsets[anchor] = used + bh + gap
    elif anchor == "bottom":
        x = (mw - bw) / 2.0
        y = mh - bh - EDGE_MARGIN - used
        stack_offsets[anchor] = used + bh + gap
    elif anchor == "bottom_left":
        x = EDGE_MARGIN
        y = mh - bh - EDGE_MARGIN - used
        stack_offsets[anchor] = used + bh + gap
    elif anchor == "bottom_right":
        x = mw - bw - EDGE_MARGIN
        y = mh - bh - EDGE_MARGIN - used
        stack_offsets[anchor] = used + bh + gap
    else:
        x = (mw - bw) / 2.0
        y = TOP_BAR_CLEARANCE + used
        stack_offsets["top"] = used + bh + gap

    return (_clamp(x, EDGE_MARGIN, mw - bw - EDGE_MARGIN), _clamp(y, EDGE_MARGIN, mh - bh - EDGE_MARGIN))


def _draw_card(
    cr: Any,
    ann: Annotation,
    mon_rect: tuple[int, int, int, int],
    now: float,
    hovered_hit: tuple[str, str] | None,
    hits: list[HitTarget],
    stack_offsets: dict[str, float],
) -> None:
    a = ann.alpha(now)
    if a <= 0.0:
        return
    _, _, mw, mh = mon_rect
    scale = ann.style.font_scale
    bg = ann.style.bg_rgba(CARD_BG_DEFAULT)
    light_bg = _luminance(bg) > 0.62
    default_fg: RGBA = (0.07, 0.09, 0.14, 1.0) if light_bg else CARD_FG_DEFAULT
    fg = ann.style.fg_rgba(default_fg)
    accent = fg if ann.style.fg is not None else ACCENT_TEACHING

    pad_x = 18.0 * min(1.3, max(0.85, scale))
    pad_y = 15.0 * min(1.3, max(0.85, scale))
    left_inset = 6.0  # breathing room past the left accent stripe
    x_btn_r = 11.0 * min(1.2, max(0.9, scale))
    max_card_w = min(int(560 * min(1.4, max(0.9, scale))), mw - EDGE_MARGIN * 2)
    min_card_w = min(220, max_card_w)
    body_max_w = max(120, int(max_card_w - pad_x * 2 - left_inset - 4.0))
    inner_max_w = max(120, int(body_max_w - (x_btn_r * 2 + 16.0 if ann.dismissible else 0.0)))

    title_layout = None
    title_w, title_h = 0, 0
    if ann.title:
        title_layout, title_w, title_h = _make_layout(
            cr, ann.title, 15.0 * scale, Pango.Weight.BOLD, max_width_px=inner_max_w, line_spacing=1.22
        )

    body_text = ann.text or ann.label or ""
    body_layout, body_w, body_h = _make_layout(
        cr, body_text, 14.0 * scale, Pango.Weight.NORMAL, max_width_px=body_max_w, line_spacing=1.36
    )

    header_gap = 8.0 if title_layout is not None else 0.0
    content_w = max(title_w + (x_btn_r * 2 + 16.0 if ann.dismissible else 0.0), body_w)
    card_w = _clamp(content_w + pad_x * 2 + left_inset + 6.0, min_card_w, max_card_w)

    max_card_h = max(160, min(460, mh - TOP_BAR_CLEARANCE - EDGE_MARGIN * 2))
    header_h = (title_h + header_gap) if title_layout is not None else 0.0
    max_body_view_h = max(60.0, max_card_h - pad_y * 2 - header_h)
    scrollable = body_h > max_body_view_h + 2.0
    footer_h = 26.0 if scrollable else 0.0
    view_body_h = min(float(body_h), max(60.0, max_body_view_h - footer_h))
    card_h = pad_y * 2 + header_h + view_body_h + footer_h
    if ann.dismissible and title_layout is None:
        # Leave clean space at top-right if body starts right next to X
        if body_w > card_w - pad_x * 2 - left_inset - (x_btn_r * 2 + 14.0):
            body_layout, body_w, body_h = _make_layout(
                cr, body_text, 14.0 * scale, Pango.Weight.NORMAL,
                max_width_px=max(100, int(card_w - pad_x * 2 - left_inset - (x_btn_r * 2 + 16.0))), line_spacing=1.36
            )
            scrollable = body_h > max_body_view_h + 2.0
            footer_h = 26.0 if scrollable else 0.0
            view_body_h = min(float(body_h), max(60.0, max_body_view_h - footer_h))
            card_h = pad_y * 2 + view_body_h + footer_h

    cx, cy = _anchor_box(
        ann.style.anchor, card_w, card_h, mw, mh, mon_rect,
        ann.rect, ann.style.anchor_point or ann.point, stack_offsets,
    )
    rad = 16.0
    _draw_shadow(cr, cx, cy, card_w, card_h, rad, alpha=a)

    # Glass card body
    cr.set_source_rgba(bg[0], bg[1], bg[2], bg[3] * a)
    _rounded(cr, cx, cy, card_w, card_h, rad)
    cr.fill()

    # Subtle outer border + inner top specular edge
    border_rgba = (0.06, 0.09, 0.16, 0.18 * a) if light_bg else (1.0, 1.0, 1.0, 0.14 * a)
    cr.set_line_width(1.2)
    cr.set_source_rgba(*border_rgba)
    _rounded(cr, cx + 0.6, cy + 0.6, card_w - 1.2, card_h - 1.2, rad)
    cr.stroke()

    # Refined left accent stripe
    cr.set_source_rgba(accent[0], accent[1], accent[2], 0.85 * a)
    _rounded(cr, cx + 4.0, cy + 12.0, 3.0, max(18.0, card_h - 24.0), 1.5)
    cr.fill()

    # Title
    y_cursor = cy + pad_y
    if title_layout is not None:
        cr.save()
        cr.set_source_rgba(fg[0], fg[1], fg[2], fg[3] * a)
        cr.move_to(cx + pad_x + left_inset, y_cursor)
        PangoCairo.show_layout(cr, title_layout)
        cr.new_path()
        cr.restore()
        y_cursor += title_h + 4.0
        div_rgba = (0.06, 0.09, 0.16, 0.10 * a) if light_bg else (1.0, 1.0, 1.0, 0.09 * a)
        cr.set_line_width(1.0)
        cr.set_source_rgba(*div_rgba)
        cr.new_path()
        cr.move_to(cx + pad_x + left_inset, y_cursor)
        cr.line_to(cx + card_w - pad_x, y_cursor)
        cr.stroke()
        y_cursor += 5.0

    # Body (clipped cleanly with full right-side clearance so no glyph edge clips)
    max_scroll = max(0, int(body_h - view_body_h))
    scroll_y = min(max_scroll, max(0, ann.scroll_y))
    cr.save()
    cr.rectangle(cx + pad_x + left_inset - 2.0, y_cursor, card_w - pad_x * 2 - left_inset + 6.0, view_body_h + 2.0)
    cr.clip()
    cr.set_source_rgba(fg[0], fg[1], fg[2], (0.94 if title_layout else 1.0) * fg[3] * a)
    cr.move_to(cx + pad_x + left_inset, y_cursor - scroll_y)
    PangoCairo.show_layout(cr, body_layout)
    cr.new_path()
    cr.restore()

    # Scroll indicator + compact ▲/▼ buttons only when content overflows
    if scrollable:
        bar_x = cx + card_w - 8.0
        track_h = max(20.0, view_body_h)
        thumb_h = max(18.0, track_h * (view_body_h / max(1.0, float(body_h))))
        thumb_y = y_cursor + (track_h - thumb_h) * (scroll_y / max(1.0, float(max_scroll)))
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.48 * a)
        _rounded(cr, bar_x, thumb_y, 3.0, thumb_h, 1.5)
        cr.fill()

        fy = cy + card_h - 14.0
        for idx, (act, sym, bx) in enumerate((("scroll_up", "▲", cx + card_w - 58.0), ("scroll_down", "▼", cx + card_w - 30.0))):
            hov = hovered_hit == (act, ann.id)
            cr.set_source_rgba(accent[0], accent[1], accent[2], (0.38 if hov else 0.14) * a)
            _rounded(cr, bx - 11.0, fy - 9.0, 22.0, 18.0, 6.0)
            cr.fill()
            sl, sw, sh = _make_layout(cr, sym, 10.0, Pango.Weight.BOLD, line_spacing=1.0)
            cr.save()
            cr.set_source_rgba(fg[0], fg[1], fg[2], (0.95 if hov else 0.72) * a)
            cr.move_to(bx - sw / 2.0, fy - sh / 2.0)
            PangoCairo.show_layout(cr, sl)
            cr.restore()
            hits.append(HitTarget(act, ann.id, int(bx - 13), int(fy - 11), 26, 22))
            _ = idx

    if ann.dismissible:
        _draw_dismiss_button(
            cr, cx + card_w - pad_x * 0.6 - x_btn_r, cy + pad_y * 0.65 + x_btn_r,
            x_btn_r, hovered_hit == ("dismiss", ann.id), light_bg, a, ann.id, mw, mh, hits,
        )


def _draw_checklist(
    cr: Any,
    ann: Annotation,
    mon_rect: tuple[int, int, int, int],
    now: float,
    hovered_hit: tuple[str, str] | None,
    hits: list[HitTarget],
    stack_offsets: dict[str, float],
) -> None:
    a = ann.alpha(now)
    if a <= 0.0:
        return
    _, _, mw, mh = mon_rect
    scale = ann.style.font_scale
    bg = ann.style.bg_rgba(CARD_BG_DEFAULT)
    light_bg = _luminance(bg) > 0.62
    default_fg: RGBA = (0.07, 0.09, 0.14, 1.0) if light_bg else CARD_FG_DEFAULT
    fg = ann.style.fg_rgba(default_fg)

    pad_x = 18.0
    pad_y = 14.0
    x_btn_r = 11.0
    card_w = min(int(360 * min(1.35, max(0.9, scale))), mw - EDGE_MARGIN * 2)
    text_max_w = max(120, int(card_w - pad_x * 2 - 34))

    title = ann.title or ann.label or "Steps"
    done_cnt = sum(1 for it in ann.items if it.status == "done")
    total_cnt = len(ann.items)
    t_lay, _, t_h = _make_layout(cr, title, 14.0 * scale, Pango.Weight.BOLD, max_width_px=text_max_w - 40, line_spacing=1.2)
    cnt_txt = f"{done_cnt}/{total_cnt}"
    c_lay, c_w, c_h = _make_layout(cr, cnt_txt, 11.5 * scale, Pango.Weight.SEMIBOLD, family=MONO_FONT, line_spacing=1.0)

    row_layouts: list[tuple[Any, int, int, Any]] = []
    rows_h = 0.0
    for it in ann.items:
        wt = Pango.Weight.SEMIBOLD if it.status == "active" else Pango.Weight.NORMAL
        rl, rw, rh = _make_layout(cr, it.text, 13.0 * scale, wt, max_width_px=text_max_w, line_spacing=1.25)
        row_h = max(rh + 10, 28)
        row_layouts.append((rl, rw, row_h, it))
        rows_h += row_h + 4.0

    header_h = max(t_h, 24) + 16.0
    card_h = pad_y * 2 + header_h + max(24.0, rows_h)
    cx, cy = _anchor_box(
        ann.style.anchor or "top_right", card_w, card_h, mw, mh, mon_rect,
        ann.rect, ann.style.anchor_point or ann.point, stack_offsets,
    )
    rad = 16.0
    _draw_shadow(cr, cx, cy, card_w, card_h, rad, alpha=a)

    cr.set_source_rgba(bg[0], bg[1], bg[2], bg[3] * a)
    _rounded(cr, cx, cy, card_w, card_h, rad)
    cr.fill()
    cr.set_line_width(1.2)
    cr.set_source_rgba(1.0, 1.0, 1.0, (0.14 if not light_bg else 0.18) * a)
    _rounded(cr, cx + 0.6, cy + 0.6, card_w - 1.2, card_h - 1.2, rad)
    cr.stroke()

    # Header: title + progress count + X dismiss
    cr.save()
    cr.set_source_rgba(fg[0], fg[1], fg[2], fg[3] * a)
    cr.move_to(cx + pad_x, cy + pad_y + 1.0)
    PangoCairo.show_layout(cr, t_lay)
    cr.new_path()
    cr.restore()

    cnt_x = cx + card_w - pad_x - (x_btn_r * 2 + 12.0 if ann.dismissible else 0.0) - c_w
    cr.save()
    cr.set_source_rgba(ACCENT_DONE[0] if done_cnt == total_cnt and total_cnt > 0 else ACCENT_ACTIVE[0],
                       ACCENT_DONE[1] if done_cnt == total_cnt and total_cnt > 0 else ACCENT_ACTIVE[1],
                       ACCENT_DONE[2] if done_cnt == total_cnt and total_cnt > 0 else ACCENT_ACTIVE[2],
                       0.92 * a)
    cr.move_to(cnt_x, cy + pad_y + max(0.0, (t_h - c_h) / 2.0))
    PangoCairo.show_layout(cr, c_lay)
    cr.new_path()
    cr.restore()

    # Progress bar
    pb_y = cy + pad_y + max(t_h, 22) + 6.0
    pb_w = card_w - pad_x * 2
    cr.set_source_rgba(1.0, 1.0, 1.0, (0.10 if not light_bg else 0.12) * a)
    _rounded(cr, cx + pad_x, pb_y, pb_w, 4.0, 2.0)
    cr.fill()
    frac = (done_cnt / total_cnt) if total_cnt > 0 else 0.0
    if frac > 0.0:
        cr.set_source_rgba(ACCENT_DONE[0], ACCENT_DONE[1], ACCENT_DONE[2], 0.92 * a)
        _rounded(cr, cx + pad_x, pb_y, max(6.0, pb_w * frac), 4.0, 2.0)
        cr.fill()

    # Rows
    ry = pb_y + 12.0
    for rl, _rw, row_h, it in row_layouts:
        if it.status == "active":
            cr.set_source_rgba(ACCENT_ACTIVE[0], ACCENT_ACTIVE[1], ACCENT_ACTIVE[2], 0.12 * a)
            _rounded(cr, cx + pad_x - 6.0, ry, card_w - pad_x * 2 + 12.0, row_h, 8.0)
            cr.fill()

        icx, icy = cx + pad_x + 9.0, ry + row_h / 2.0
        ir = 7.5
        cr.new_path()
        if it.status == "done":
            cr.set_source_rgba(ACCENT_DONE[0], ACCENT_DONE[1], ACCENT_DONE[2], a)
            cr.arc(icx, icy, ir, 0, 2 * math.pi)
            cr.fill()
            cr.new_path()
            cr.set_line_width(1.9)
            cr.set_line_cap(cairo.LINE_CAP_ROUND)
            cr.set_line_join(cairo.LINE_JOIN_ROUND)
            cr.set_source_rgba(0.03, 0.06, 0.08, a)
            cr.move_to(icx - 3.2, icy + 0.3)
            cr.line_to(icx - 0.8, icy + 2.8)
            cr.line_to(icx + 3.6, icy - 2.6)
            cr.stroke()
            txt_a = 0.62 * a
        elif it.status == "active":
            pulse = 0.65 + 0.35 * (0.5 + 0.5 * math.sin(now * 4.5))
            cr.set_source_rgba(ACCENT_ACTIVE[0], ACCENT_ACTIVE[1], ACCENT_ACTIVE[2], 0.25 * pulse * a)
            cr.arc(icx, icy, ir + 2.8, 0, 2 * math.pi)
            cr.fill()
            cr.new_path()
            cr.set_line_width(2.0)
            cr.set_source_rgba(ACCENT_ACTIVE[0], ACCENT_ACTIVE[1], ACCENT_ACTIVE[2], a)
            cr.arc(icx, icy, ir, 0, 2 * math.pi)
            cr.stroke()
            cr.new_path()
            cr.set_source_rgba(ACCENT_ACTIVE[0], ACCENT_ACTIVE[1], ACCENT_ACTIVE[2], a)
            cr.arc(icx, icy, 3.0, 0, 2 * math.pi)
            cr.fill()
            txt_a = 0.98 * a
        elif it.status == "failed":
            cr.set_source_rgba(ACCENT_FAIL[0], ACCENT_FAIL[1], ACCENT_FAIL[2], a)
            cr.arc(icx, icy, ir, 0, 2 * math.pi)
            cr.fill()
            cr.new_path()
            cr.set_line_width(1.8)
            cr.set_source_rgba(1.0, 1.0, 1.0, a)
            cr.move_to(icx, icy - 3.2)
            cr.line_to(icx, icy + 0.8)
            cr.stroke()
            cr.new_path()
            cr.arc(icx, icy + 3.0, 1.0, 0, 2 * math.pi)
            cr.fill()
            txt_a = 0.92 * a
        elif it.status == "skipped":
            cr.set_line_width(1.6)
            cr.set_source_rgba(fg[0], fg[1], fg[2], 0.38 * a)
            cr.arc(icx, icy, ir, 0, 2 * math.pi)
            cr.stroke()
            cr.new_path()
            cr.move_to(icx - 3.0, icy)
            cr.line_to(icx + 3.0, icy)
            cr.stroke()
            txt_a = 0.45 * a
        else:  # pending
            cr.set_line_width(1.6)
            cr.set_source_rgba(fg[0], fg[1], fg[2], 0.36 * a)
            cr.arc(icx, icy, ir, 0, 2 * math.pi)
            cr.stroke()
            txt_a = 0.88 * a

        _, rh = rl.get_pixel_size()
        cr.save()
        if it.status == "failed":
            cr.set_source_rgba(ACCENT_FAIL[0], ACCENT_FAIL[1], ACCENT_FAIL[2], txt_a)
        else:
            cr.set_source_rgba(fg[0], fg[1], fg[2], txt_a)
        cr.move_to(cx + pad_x + 26.0, ry + (row_h - rh) / 2.0)
        PangoCairo.show_layout(cr, rl)
        cr.new_path()
        cr.restore()
        ry += row_h + 4.0

    if ann.dismissible:
        _draw_dismiss_button(
            cr, cx + card_w - pad_x * 0.6 - x_btn_r, cy + pad_y * 0.65 + x_btn_r,
            x_btn_r, hovered_hit == ("dismiss", ann.id), light_bg, a, ann.id, mw, mh, hits,
        )


def render_monitor_overlay(
    cr: Any,
    mon_name: str,
    mon_rect: tuple[int, int, int, int],
    view: HudView,
    now: float,
    hovered_hit: tuple[str, str] | None = None,
    fallback_monitor: bool = False,
) -> list[HitTarget]:
    """Render all overlays belonging to ``mon_name`` onto ``cr`` and return interactive hit rects."""
    # Always start with OPERATOR_CLEAR so GTK 4.24.1 commits a clean transparent frame (critical for suppression!)
    cr.save()
    cr.set_operator(cairo.OPERATOR_CLEAR)
    cr.paint()
    cr.restore()

    if view.hidden:
        return []

    hits: list[HitTarget] = []
    anns = [a for a in view.annotations if annotation_belongs_to_monitor(a, mon_name, mon_rect, fallback_monitor)]

    # 1. Spotlights (dim veil first)
    spotlights = [a for a in anns if a.kind == "spotlight"]
    if spotlights:
        _draw_spotlights(cr, spotlights, mon_rect, now, hovered_hit, hits)

    # 2. Bounding highlights
    for a in anns:
        if a.kind == "highlight":
            _draw_highlight(cr, a, mon_rect, now, hovered_hit, hits)

    # 3. Circles / rings + legacy target/confirm ring
    for a in anns:
        if a.kind in ("circle", "ring"):
            _draw_circle_ann(cr, a, mon_rect, now, hovered_hit, hits)
    if view.ring is not None and ring_belongs_to_monitor(view.ring, mon_rect):
        _draw_legacy_ring(cr, view.ring, mon_rect, now)

    # 4. Arrows
    for a in anns:
        if a.kind == "arrow":
            _draw_arrow(cr, a, mon_rect, now, hovered_hit, hits)

    # 5. Numbered step badges
    for a in anns:
        if a.kind == "step":
            _draw_step_badge(cr, a, mon_rect, now, hovered_hit, hits)

    # 6. Checklists & rich multi-line answer cards (highest z-order, stacked cleanly per anchor)
    stack_offsets: dict[str, float] = {}
    for a in anns:
        if a.kind == "checklist":
            _draw_checklist(cr, a, mon_rect, now, hovered_hit, hits, stack_offsets)
        elif a.kind == "card":
            _draw_card(cr, a, mon_rect, now, hovered_hit, hits, stack_offsets)

    return hits
