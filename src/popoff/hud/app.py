"""GTK4 + gtk4-layer-shell HUD child process (``python -m popoff.hud``).

Import only via ``__main__`` (which preloads ``libgtk4-layer-shell.so`` before GTK).

Surfaces:
* Floating HUD surface (``popoff-hud``): a constant ``SURFACE_W x SURFACE_H`` layer surface (``hud/layout.py``) at
  top-center (grip-snapped to top-left / top-center / top-right) on whichever monitor has focus; exclusive zone 0.
  It holds the steady control bar (grip, Mic, state badge, latency / spend meter, planner, Stop, keyboard, Quit:
  fixed-width slots so nothing shifts while the user speaks or a turn reports) plus the click-through caption pill right
  under it (live spoken words, transient status: fades, eases to a second line, scrolls; drawn with cairo/Pango).
  Because the surface never changes size, Hyprland never re-centers it. Input region = the bar's border box only. The text
  drawer expands inside the bar (``keyboard_interactivity`` ``ON_DEMAND`` only while open) and pushes the caption down.
* Multi-monitor global overlay canvas (``popoff-overlay-<connector>``): one full-monitor
  OVERLAY window per connected monitor, 100% click-through via ``cairo.Region`` everywhere
  EXCEPT precise interactive hit-regions on visible/hover ``X`` dismiss buttons (and overflow
  scroll arrows on long cards).

Upward events (``overlay_dismissed``, ``text_submit``, ``stop_clicked``, ``toggle_mute_clicked``,
``tts_toggled``, ``planner_changed``, ``bar_anchor_changed``, ``quit``) are emitted as JSONL lines on stdout so they never
block ``control.sock`` ``hide``/``ping``/``hello`` RPC acks. ``geometry`` acks on control.sock report the bar / caption
bounds inside the surface so the daemon's suppression and passthrough bounds are exact.

Screenshot suppression is scoped (``hide`` ``scope``: ``all`` / ``pill`` / ``overlays``): the bar surface keeps the
GTK 4.24.1 ``OPERATOR_CLEAR`` keeper, every mapped overlay window paints a full-canvas ``OPERATOR_CLEAR``, and
``hidden`` is acked only after two frame-clock ticks across all mapped windows.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cairo
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk4LayerShell", "1.0")
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
gi.require_foreign("cairo")
from gi.repository import Gdk, GLib, Gtk, Pango, PangoCairo  # noqa: E402
from gi.repository import Gtk4LayerShell as LS  # noqa: E402

from .canvas import (  # noqa: E402
    RING_CONFIRM,
    RING_TARGET,
    HitTarget,
    annotation_belongs_to_monitor,
    render_monitor_overlay,
    ring_belongs_to_monitor,
)
from .layout import (  # noqa: E402
    CAPTION_AREA_H,
    CAPTION_GAP,
    CAPTION_MAX_LINES,
    EDGE_MARGIN,
    SHELL_MARGIN_TOP,
    SHELL_MARGIN_X,
    SURFACE_H,
    SURFACE_W,
)
from .model import (  # noqa: E402
    BADGES,
    DEFAULT_PLANNER,
    METRICS_PLACEHOLDER,
    METRICS_SLOT_TEXTS,
    PLANNER_LABELS,
    HudModel,
    HudView,
    next_hud_planner,
    normalize_bar_anchor,
)

FONT = '"Inter", "Noto Sans", "DejaVu Sans", sans-serif'
MONO = '"JetBrains Mono", "DejaVu Sans Mono", monospace'
MAX_TEXT_INPUT_CHARS = 4096
MAX_UPWARD_LINE_BYTES = 16384

# State -> vivid accent RGB
ACCENT: dict[str, tuple[float, float, float]] = {
    "muted": (0.58, 0.62, 0.70),
    "idle": (0.58, 0.62, 0.70),
    "listening": (0.20, 0.88, 0.59),
    "dictating": (0.95, 0.45, 0.75),
    "thinking": (0.71, 0.61, 1.00),
    "acting": (0.30, 0.76, 1.00),
    "paused_by_human": (1.00, 0.77, 0.34),
    "confirm": (1.00, 0.47, 0.31),
    "error": (1.00, 0.33, 0.41),
}

CSS = f"""
window.popoff-hud, window.popoff-overlay, window.popoff-ring {{
  background: transparent;
}}
.hud-shell {{
  margin: {SHELL_MARGIN_TOP}px {SHELL_MARGIN_X}px 0 {SHELL_MARGIN_X}px;
  padding: 6px 8px 6px 8px;
  border-radius: 22px;
  background-color: rgba(14, 17, 24, 0.88);
  border: 1px solid rgba(255, 255, 255, 0.12);
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.36), inset 0 1px rgba(255, 255, 255, 0.08);
  transition: border-color 160ms ease, box-shadow 160ms ease;
}}
.hud-shell.expanded {{
  border-radius: 18px;
  padding: 6px 8px 10px 8px; /* same top / side padding as collapsed: the bar row never shifts when it opens */
}}
.pill-row {{
  min-height: 30px;
}}
.drag-grip {{
  padding: 0 2px 0 2px;
}}
button.icon-btn {{
  min-width: 28px;
  min-height: 28px;
  padding: 0;
  border-radius: 999px;
  background-image: none;
  background-color: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.14);
  box-shadow: none;
  color: rgba(232, 238, 248, 0.92);
  transition: background-color 120ms ease, border-color 120ms ease;
}}
button.icon-btn:hover {{
  background-image: none;
  background-color: rgba(255, 255, 255, 0.17);
  border-color: rgba(255, 255, 255, 0.28);
}}
button.icon-btn.active {{
  background-image: none;
  background-color: rgba(76, 194, 255, 0.24);
  border-color: rgba(76, 194, 255, 0.58);
  color: rgba(148, 224, 255, 1.0);
}}
button.icon-btn.mic-live {{
  background-image: none;
  background-color: rgba(52, 224, 150, 0.18);
  border-color: rgba(52, 224, 150, 0.45);
}}
button.icon-btn.quit-btn {{
  min-width: 24px;
  min-height: 24px;
  background-color: rgba(255, 255, 255, 0.05);
  border-color: rgba(255, 255, 255, 0.10);
}}
button.icon-btn.quit-btn:hover {{
  background-image: none;
  background-color: rgba(235, 52, 82, 0.26);
  border-color: rgba(255, 110, 130, 0.62);
}}
button.icon-btn.mic-muted {{
  background-image: none;
  background-color: rgba(255, 255, 255, 0.07);
  border-color: rgba(255, 255, 255, 0.14);
}}
.badge {{
  padding: 3px 10px 3px 8px;
  border-radius: 999px;
  font-family: {FONT};
  font-weight: 600;
  font-size: 12px;
  letter-spacing: 0.02em;
  transition: color 160ms ease, background-color 160ms ease;
}}
.metrics-chip {{
  padding: 3px 9px;
  border-radius: 999px;
  font-family: {MONO};
  font-size: 11px;
  color: rgba(206, 216, 232, 0.86);
  background-color: rgba(255, 255, 255, 0.045);
  border: 1px solid rgba(255, 255, 255, 0.08);
  transition: color 200ms ease;
}}
.metrics-chip.idle {{
  color: rgba(206, 216, 232, 0.36); /* colour only: the slot keeps its pinned width */
}}
button.icon-btn.stop-btn {{
  transition: background-color 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
}}
button.icon-btn.stop-btn:disabled {{
  background-image: none;
  background-color: rgba(255, 255, 255, 0.04);
  border-color: rgba(255, 255, 255, 0.08);
  box-shadow: none;
}}
button.icon-btn.stop-btn.armed {{
  background-image: none;
  background-color: rgba(235, 52, 82, 0.92);
  border-color: rgba(255, 168, 182, 0.55);
  box-shadow: 0 2px 10px rgba(235, 52, 82, 0.34);
}}
button.icon-btn.stop-btn.armed:hover {{
  background-image: none;
  background-color: rgba(255, 68, 98, 1.0);
}}
button.tts-btn {{
  min-height: 24px;
  padding: 2px 8px;
  border-radius: 999px;
  font-family: {FONT};
  font-weight: 600;
  font-size: 11px;
  color: rgba(167, 243, 208, 0.96);
  background-image: none;
  background-color: rgba(16, 185, 129, 0.20);
  border: 1px solid rgba(52, 211, 153, 0.44);
  box-shadow: none;
}}
button.planner-btn {{
  min-height: 26px;
  padding: 2px 10px;
  border-radius: 999px;
  font-family: {FONT};
  font-weight: 600;
  font-size: 11px;
  letter-spacing: 0.01em;
  background-image: none;
  box-shadow: none;
  transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
}}
button.planner-btn.planner-haiku {{
  color: rgba(214, 224, 244, 0.94);
  background-color: rgba(148, 163, 184, 0.16);
  border: 1px solid rgba(148, 163, 184, 0.34);
}}
button.planner-btn.planner-haiku:hover {{
  background-color: rgba(148, 163, 184, 0.28);
  border-color: rgba(148, 163, 184, 0.54);
}}
button.planner-btn.planner-terra {{
  color: rgba(125, 244, 212, 0.98);
  background-color: rgba(20, 184, 166, 0.22);
  border: 1px solid rgba(45, 212, 191, 0.52);
}}
button.planner-btn.planner-terra:hover {{
  background-color: rgba(20, 184, 166, 0.34);
  border-color: rgba(45, 212, 191, 0.72);
}}
button.planner-btn.planner-terra-priority {{
  color: rgba(254, 240, 138, 0.99);
  background-color: rgba(245, 158, 11, 0.24);
  border: 1px solid rgba(251, 191, 36, 0.62);
}}
button.planner-btn.planner-terra-priority:hover {{
  background-color: rgba(245, 158, 11, 0.36);
  border-color: rgba(251, 191, 36, 0.84);
}}
.text-drawer {{
  margin-top: 7px;
  padding-top: 7px;
  border-top: 1px solid rgba(255, 255, 255, 0.09);
}}
entry.hud-entry {{
  min-width: 160px;
  min-height: 32px;
  padding: 4px 12px;
  border-radius: 12px;
  font-family: {FONT};
  font-size: 13px;
  color: rgba(245, 248, 252, 0.98);
  caret-color: #4CC2FF;
  background-image: none;
  background-color: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(76, 194, 255, 0.38);
  box-shadow: none;
}}
entry.hud-entry:focus-within {{
  background-image: none;
  background-color: rgba(255, 255, 255, 0.11);
  border-color: rgba(76, 194, 255, 0.78);
  box-shadow: 0 0 0 2px rgba(76, 194, 255, 0.18);
}}
button.send-btn {{
  min-width: 32px;
  min-height: 32px;
  padding: 0 12px;
  border-radius: 11px;
  font-family: {FONT};
  font-weight: 700;
  font-size: 12px;
  color: #06131C;
  background-image: none;
  background-color: #4CC2FF;
  border: 1px solid rgba(255, 255, 255, 0.25);
  box-shadow: 0 2px 8px rgba(76, 194, 255, 0.26);
}}
button.send-btn:hover {{
  background-image: none;
  background-color: #7AD4FF;
}}
"""


def _rgba(rgb: tuple[float, float, float], a: float) -> str:
    return f"rgba({int(rgb[0] * 255)}, {int(rgb[1] * 255)}, {int(rgb[2] * 255)}, {a})"


def state_css() -> str:
    out = []
    for st, rgb in ACCENT.items():
        border_a = 0.34 if st not in ("muted", "idle") else 0.14
        out.append(f".hud-shell.st-{st} {{ border-color: {_rgba(rgb, border_a)}; }}")
        out.append(f".hud-shell.st-{st} .badge {{ color: {_rgba(rgb, 1.0)}; background-color: {_rgba(rgb, 0.15)}; }}")
    out.append(
        f".hud-shell.st-dictating {{ box-shadow: 0 0 0 1px {_rgba(ACCENT['dictating'], 0.36)}, "
        f"0 8px 24px {_rgba(ACCENT['dictating'], 0.22)}; }}"
    )
    out.append(
        f".hud-shell.st-confirm {{ box-shadow: 0 0 0 1px {_rgba(ACCENT['confirm'], 0.40)}, "
        f"0 8px 26px {_rgba(ACCENT['confirm'], 0.26)}; }}"
    )
    out.append(
        f".hud-shell.st-error {{ box-shadow: 0 0 0 1px {_rgba(ACCENT['error'], 0.42)}, "
        f"0 8px 26px {_rgba(ACCENT['error'], 0.25)}; }}"
    )
    return "\n".join(out)


def _clear(_area: Any, cr: Any, _w: int, _h: int) -> None:
    cr.set_operator(cairo.OPERATOR_CLEAR)
    cr.paint()


def _layer(win: Gtk.Window, namespace: str, exclusive: int) -> None:
    LS.init_for_window(win)
    LS.set_namespace(win, namespace)
    LS.set_layer(win, LS.Layer.OVERLAY)
    LS.set_keyboard_mode(win, LS.KeyboardMode.NONE)
    LS.set_exclusive_zone(win, exclusive)


def _draw_grip_icon(_area: Any, cr: Any, w: int, h: int) -> None:
    cr.set_source_rgba(0.75, 0.80, 0.88, 0.42)
    r = 1.25
    xs = (w * 0.32, w * 0.68)
    ys = (h * 0.28, h * 0.50, h * 0.72)
    for x in xs:
        for y in ys:
            cr.arc(x, y, r, 0, 2 * math.pi)
            cr.fill()


def _draw_quit_icon(_area: Any, cr: Any, w: int, h: int) -> None:
    """A small power glyph (open ring + stem): quits PopOff."""
    cx, cy = w / 2.0, h / 2.0
    r = min(w, h) * 0.24
    cr.set_source_rgba(0.90, 0.80, 0.84, 0.86)
    cr.set_line_width(1.6)
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.new_path()
    cr.arc(cx, cy + 0.6, r, -0.5 * math.pi + 0.62, 1.5 * math.pi - 0.62)
    cr.stroke()
    cr.new_path()
    cr.move_to(cx, cy - r - 1.4)
    cr.line_to(cx, cy - 0.4)
    cr.stroke()


def _draw_kbd_icon(_area: Any, cr: Any, w: int, h: int, active: bool) -> None:
    if active:
        cr.set_source_rgba(0.48, 0.85, 1.0, 0.98)
    else:
        cr.set_source_rgba(0.84, 0.88, 0.95, 0.82)
    pad_x, pad_y = 4.5, 6.5
    rw, rh = w - 2 * pad_x, h - 2 * pad_y
    cr.set_line_width(1.4)
    cr.rectangle(pad_x, pad_y, rw, rh)
    cr.stroke()
    # Two rows of keycap dots + spacebar
    for kx in (pad_x + 3.0, pad_x + 6.5, pad_x + 10.0, pad_x + 13.5):
        if kx < pad_x + rw - 2.0:
            cr.rectangle(kx, pad_y + 3.0, 2.0, 2.0)
            cr.rectangle(kx, pad_y + 6.5, 2.0, 2.0)
    cr.rectangle(pad_x + 4.0, pad_y + rh - 3.6, max(4.0, rw - 8.0), 1.8)
    cr.fill()


def _fix_label_width(label: Gtk.Label, texts: set[str]) -> None:
    """Pin ``label`` to the natural width of its widest possible text, measured by GTK itself (CSS font, weight and
    letter-spacing included), so swapping between those texts never changes the bar's width."""
    current = label.get_label()
    widest = 0
    for t in texts:
        label.set_label(t)
        widest = max(widest, label.measure(Gtk.Orientation.HORIZONTAL, -1)[1])
    label.set_label(current)
    if widest > 0:
        label.set_size_request(widest, -1)


def _pin_meter_width(label: Gtk.Label, texts: set[str]) -> None:
    """Pin ``label`` to its widest expected text (GTK-measured) AND cap it there: a figure wider than the slot (a
    100 s turn, a $100 session) ellipsizes at the start instead of widening the bar. Measure before ellipsizing: an
    ellipsized label's natural width is capped by ``max-width-chars``."""
    label.set_ellipsize(Pango.EllipsizeMode.NONE)
    label.set_max_width_chars(-1)
    _fix_label_width(label, texts)
    label.set_ellipsize(Pango.EllipsizeMode.START)
    label.set_max_width_chars(1)  # natural width collapses to the size request: the slot is exactly the pinned width


def _draw_stop_icon(_area: Any, cr: Any, w: int, h: int, armed: bool) -> None:
    """A rounded stop square: bright white while there is something to stop, a faint outline otherwise."""
    side = min(w, h) * 0.36
    x, y = (w - side) / 2.0, (h - side) / 2.0
    _rounded_rect(cr, x, y, side, side, 2.0)
    if armed:
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.98)
        cr.fill()
    else:
        cr.set_source_rgba(0.80, 0.84, 0.92, 0.34)
        cr.set_line_width(1.4)
        cr.stroke()


def _rounded_rect(cr: Any, x: float, y: float, w: float, h: float, r: float) -> None:
    r = max(0.0, min(r, w / 2.0, h / 2.0))
    cr.new_path()
    cr.arc(x + w - r, y + r, r, -0.5 * math.pi, 0.0)
    cr.arc(x + w - r, y + h - r, r, 0.0, 0.5 * math.pi)
    cr.arc(x + r, y + h - r, r, 0.5 * math.pi, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    cr.close_path()


def _ease(cur: float, target: float, dt: float, tau: float) -> float:
    """Frame-rate independent exponential approach of ``cur`` toward ``target`` (snaps when close)."""
    nxt = target + (cur - target) * math.exp(-max(0.0, dt) / tau)
    return target if abs(nxt - target) < 0.004 * max(1.0, abs(target)) else nxt


CAPTION_FONT = "Inter, Noto Sans, DejaVu Sans Medium 13px"
CAPTION_PAD_X = 13.0
CAPTION_PAD_Y = 6.0
CAPTION_RADIUS = 14.0


class CaptionPill:
    """Spoken transcript / transient status caption, drawn just below the bar on the same fixed-size surface.

    Same width as the bar and aligned with it at every anchor, so streaming words never stretch anything: new words
    flow in on the right, a second line eases the pill taller, longer text scrolls up smoothly (newest words stay in
    view), and the pill fades in / out. Pure cairo + Pango inside a constant-size ``DrawingArea``: never a widget
    re-layout or a Wayland surface resize. Never takes pointer input (outside the surface input region too).
    """

    def __init__(self, hud: Hud) -> None:
        self.hud = hud
        self.area = Gtk.DrawingArea()
        self.area.set_content_height(CAPTION_AREA_H)
        self.area.set_content_width(1)
        self.area.set_halign(Gtk.Align.FILL)
        self.area.set_margin_start(SHELL_MARGIN_X)
        self.area.set_margin_end(SHELL_MARGIN_X)
        self.area.set_can_target(False)
        self.area.set_can_focus(False)
        self.area.set_draw_func(self._draw)
        self.area.add_tick_callback(self._tick)
        self.font = Pango.FontDescription.from_string(CAPTION_FONT)
        self.text = ""
        self.accent: tuple[float, float, float] = ACCENT["muted"]
        self.alpha = 0.0
        self.target_alpha = 0.0
        self.height = 0.0
        self.target_height = 0.0
        self.scroll = 0.0
        self.target_scroll = 0.0
        self._last_t: float | None = None
        self._snap = True  # next draw adopts the target height / scroll at once (the pill is appearing)

    @property
    def visible(self) -> bool:
        return self.alpha > 0.0 or self.target_alpha > 0.0

    def set_content(self, text: str, accent: tuple[float, float, float]) -> None:
        """Spoken words / transient status only (turn metrics live on the bar's meter): no text -> fade out."""
        if text:
            if (text, accent) != (self.text, self.accent) or self.target_alpha != 1.0:
                if self.alpha <= 0.0:
                    self._snap = True  # appearing: size for the new text, not the last (faded-out) one
                self.text, self.accent = text, accent
                self.target_alpha = 1.0
                self.area.queue_draw()
        elif self.target_alpha != 0.0:
            self.target_alpha = 0.0  # keep the last words while they fade out
            self.area.queue_draw()

    def _tick(self, _widget: Gtk.Widget, _clock: Gdk.FrameClock) -> bool:
        now = time.monotonic()
        dt = 0.0 if self._last_t is None else min(0.1, now - self._last_t)
        self._last_t = now
        before = (self.alpha, self.height, self.scroll)
        self.alpha = _ease(self.alpha, self.target_alpha, dt, 0.055 if self.target_alpha > self.alpha else 0.075)
        if self.alpha <= 0.0 and self.target_alpha <= 0.0:
            self.height, self.scroll = self.target_height, self.target_scroll
        else:
            self.height = _ease(self.height, self.target_height, dt, 0.05)
            self.scroll = _ease(self.scroll, self.target_scroll, dt, 0.06)
        if (self.alpha, self.height, self.scroll) != before:
            self.area.queue_draw()
        return True

    def _layouts(self, cr: Any, width: float) -> tuple[Any, float]:
        layout = PangoCairo.create_layout(cr)
        layout.set_font_description(self.font)
        layout.set_wrap(Pango.WrapMode.WORD_CHAR)
        layout.set_width(int(max(40.0, width - 2 * CAPTION_PAD_X) * Pango.SCALE))
        layout.set_text(self.text or "", -1)
        probe = PangoCairo.create_layout(cr)
        probe.set_font_description(self.font)
        probe.set_text("Ag", -1)
        line_h = float(probe.get_pixel_size()[1])
        return layout, line_h

    def _draw(self, _area: Any, cr: Any, w: int, _h: int) -> None:
        v = self.hud.view
        if v is None or v.pill_hidden:
            return
        layout, line_h = self._layouts(cr, w)
        n_lines = max(1, layout.get_line_count()) if self.text else 1
        shown = min(CAPTION_MAX_LINES, n_lines)
        self.target_height = 2 * CAPTION_PAD_Y + shown * line_h
        self.target_scroll = max(0, n_lines - CAPTION_MAX_LINES) * line_h
        if self._snap or self.height <= 0.0:
            self._snap = False
            self.height, self.scroll = self.target_height, self.target_scroll  # appear at final size, then fade in
        if self.alpha <= 0.0:
            return
        a = self.alpha
        top = CAPTION_GAP - (1.0 - a) * 4.0  # a 4 px drop-in with the fade
        ph = self.height
        # soft shadow
        for spread, sa in ((6.0, 0.05), (3.5, 0.08), (1.5, 0.12)):
            _rounded_rect(cr, -spread * 0.5, top + 3.0 - spread * 0.3, w + spread, ph + spread, CAPTION_RADIUS + spread)
            cr.set_source_rgba(0, 0, 0, sa * a)
            cr.fill()
        _rounded_rect(cr, 0.5, top + 0.5, w - 1.0, ph - 1.0, CAPTION_RADIUS)
        cr.set_source_rgba(14 / 255, 17 / 255, 24 / 255, 0.93 * a)
        cr.fill_preserve()
        cr.set_source_rgba(1, 1, 1, 0.11 * a)
        cr.set_line_width(1.0)
        cr.stroke()
        # state accent tick at the left edge
        r, g, b = self.accent
        _rounded_rect(cr, 5.0, top + ph / 2.0 - min(9.0, ph / 2.0 - 5.0), 2.5, 2 * min(9.0, ph / 2.0 - 5.0), 1.25)
        cr.set_source_rgba(r, g, b, 0.9 * a)
        cr.fill()
        # text (clipped to the pill; the newest lines stay in view)
        cr.save()
        # clip to the text band: lines scrolled above it never peek into the top padding
        cr.rectangle(0.0, top + CAPTION_PAD_Y - 0.5, w, max(0.0, ph - CAPTION_PAD_Y - 1.0))
        cr.clip()
        if self.text:
            cr.move_to(CAPTION_PAD_X, top + CAPTION_PAD_Y - self.scroll)
            cr.set_source_rgba(0.94, 0.95, 0.97, 0.96 * a)
            PangoCairo.show_layout(cr, layout)
        cr.restore()

    def local_bounds(self) -> tuple[int, int, int, int] | None:
        ok, rect = self.area.compute_bounds(self.hud.pill)
        if not ok:
            return None
        return (int(math.floor(rect.origin.x)), int(math.floor(rect.origin.y)),
                int(math.ceil(rect.size.width)), int(math.ceil(rect.size.height)))


class OverlaySurface:
    """Full-monitor transparent click-through overlay canvas with targeted ``X`` hit-regions."""

    def __init__(self, hud: Hud, mon: Gdk.Monitor) -> None:
        self.hud = hud
        self.monitor = mon
        self.connector = mon.get_connector() or "unknown"
        self.hits: list[HitTarget] = []
        self._last_hit_sig: tuple[tuple[int, int, int, int], ...] | None = None
        self._last_reported_hits: tuple[tuple[int, int, int, int], ...] | None = None
        self.hovered: tuple[str, str] | None = None

        self.win = Gtk.Window(application=hud.app)
        self.win.add_css_class("popoff-overlay")
        self.win.set_decorated(False)
        _layer(self.win, f"popoff-overlay-{self.connector}", -1)  # -1: exact monitor-local coords
        for edge in (LS.Edge.TOP, LS.Edge.BOTTOM, LS.Edge.LEFT, LS.Edge.RIGHT):
            LS.set_anchor(self.win, edge, True)
            LS.set_margin(self.win, edge, 0)
        LS.set_monitor(self.win, mon)

        self.area = Gtk.DrawingArea()
        self.area.set_hexpand(True)
        self.area.set_vexpand(True)
        self.area.set_draw_func(self._draw)
        self.win.set_child(self.area)

        self.win.connect("realize", lambda *_: self.apply_input_region(force=True))
        self.win.connect("map", lambda *_: self.apply_input_region(force=True))

        motion = Gtk.EventControllerMotion()
        motion.connect("enter", self._on_motion)
        motion.connect("motion", self._on_motion)
        motion.connect("leave", self._on_leave)
        self.area.add_controller(motion)

        click = Gtk.GestureClick()
        click.set_button(1)
        click.connect("pressed", self._on_click)
        self.area.add_controller(click)

        self.win.add_tick_callback(self._tick)

    def geometry(self) -> tuple[int, int, int, int]:
        g = self.monitor.get_geometry()
        return (g.x, g.y, g.width, g.height)

    def apply_input_region(self, force: bool = False) -> bool:
        surf = self.win.get_surface()
        if surf is None:
            return False
        if self.hud.accept_input:
            return False
        view = self.hud.view
        inactive = view is not None and (view.hidden or view.passthrough)
        rects = () if inactive else tuple((h.x, h.y, h.w, h.h) for h in self.hits)
        if not force and rects == self._last_hit_sig:
            return False
        self._last_hit_sig = rects
        region = cairo.Region()
        for rx, ry, rw, rh in rects:
            if rw > 0 and rh > 0:
                region.union(cairo.RectangleInt(rx, ry, rw, rh))
        surf.set_input_region(region)
        # wl_surface.set_input_region is double-buffered: it only takes effect on the next surface commit. This runs
        # from an idle after the frame that computed ``hits`` was already committed, and a static card never redraws
        # on its own, so queue one more frame (converges: the redraw finds an unchanged signature and stops here).
        self.area.queue_draw()
        return False

    def _report_hits(self, *, force: bool = False, allow_inactive: bool = False) -> None:
        """Report exact global interactive hit-rects (X dismiss & scroll buttons) to HudProcess for takeover exemption.

        Temporary screenshot ``hidden`` / ``passthrough`` frames skip reporting unless ``allow_inactive=True`` (used
        when an overlay surface actually empties or is destroyed so stale hit rects are never left behind).
        """
        if getattr(self.hud, "sock", None) is None:
            return
        view = self.hud.view
        if not allow_inactive and view is not None and (view.hidden or view.passthrough):
            return
        mx, my, _mw, _mh = self.geometry()
        global_rects = tuple(
            (mx + h.x, my + h.y, h.w, h.h)
            for h in self.hits
            if h.w > 0 and h.h > 0
        )
        if not force and global_rects == getattr(self, "_last_reported_hits", None):
            return
        self._last_reported_hits = global_rects
        self.hud.send(
            op="overlay_hits",
            monitor=self.connector,
            rects=[list(r) for r in global_rects],
        )

    def _draw(self, _area: Any, cr: Any, _w: int, _h: int) -> None:
        view = self.hud.view
        if view is None:
            _clear(_area, cr, _w, _h)
            return
        fallback = self.hud.is_fallback_monitor(self.connector)
        self.hits = render_monitor_overlay(
            cr,
            mon_name=self.connector,
            mon_rect=self.geometry(),
            view=view,
            now=time.monotonic(),
            hovered_hit=self.hovered,
            fallback_monitor=fallback,
        )
        if not (view.hidden or view.passthrough):
            self._report_hits()
        sig = () if (view.hidden or view.passthrough) else tuple((h.x, h.y, h.w, h.h) for h in self.hits)
        if sig != self._last_hit_sig:
            GLib.idle_add(self.apply_input_region)

    def _hit_at(self, x: float, y: float) -> HitTarget | None:
        for h in reversed(self.hits):
            if h.contains(x, y):
                return h
        return None

    def _on_motion(self, _ctrl: Any, x: float, y: float) -> None:
        if self.hud._overlay_inactive():
            return
        hit = self._hit_at(x, y)
        new_hov = (hit.action, hit.ann_id) if hit is not None else None
        if new_hov != self.hovered:
            self.hovered = new_hov
            self.area.queue_draw()

    def _on_leave(self, _ctrl: Any) -> None:
        if self.hovered is not None:
            self.hovered = None
            self.area.queue_draw()

    def _on_click(self, _gest: Any, _n_press: int, x: float, y: float) -> None:
        if self.hud._overlay_inactive():
            return
        hit = self._hit_at(x, y)
        if hit is None:
            return
        if hit.action == "dismiss":
            self.hovered = None
            self.hud.dismiss_annotation(hit.ann_id)
        elif hit.action == "scroll_up":
            self.hud.scroll_annotation(hit.ann_id, -90)
        elif hit.action == "scroll_down":
            self.hud.scroll_annotation(hit.ann_id, 90)

    def _tick(self, _widget: Gtk.Widget, _clock: Gdk.FrameClock) -> bool:
        self.hud._count_tick(self.win)
        if not self.win.get_visible():
            return True
        now = time.monotonic()
        v = self.hud.model.view(now)
        need_render = False
        if self.hud.view is not None and (
            len(v.annotations) != len(self.hud.view.annotations)
            or (v.ring is None) != (self.hud.view.ring is None)
        ):
            need_render = True
        if need_render:
            self.hud.render()
            return True
        # Animate timed/pulsing elements smoothly
        animating = v.ring is not None or any(
            (not a.persistent)
            or (a.kind == "checklist" and any(it.status == "active" for it in a.items))
            or (now - a.t0 < 0.25)
            for a in v.annotations
        )
        if animating:
            self.area.queue_draw()
        return True

    def destroy(self) -> None:
        self.hits = []
        self._report_hits(allow_inactive=True)
        self.win.set_visible(False)
        self.win.destroy()


class Hud:
    def __init__(self, app: Gtk.Application, runtime_dir: Path, monitor: str, accept_input: bool = False) -> None:
        self.app = app
        self.sock_path = runtime_dir / "popoff" / "control.sock"
        self.monitor_name = monitor
        self.current_monitor_name: str | None = None
        self.current_bar_anchor: str = "top-center"
        self.current_kbd_on_demand: bool = False
        self._dragging: bool = False
        self._last_pill_region: tuple[int, int, int, int] | None | str = "unset"
        self._last_geom_sig: tuple[Any, ...] | None = None
        self.accept_input = accept_input
        self.model = HudModel(focused_monitor=monitor)
        self.sock: socket.socket | None = None
        self.wlock = threading.Lock()
        self._out_lock = threading.Lock()
        self.view: HudView | None = None
        self.pending_hides: dict[int, dict[Any, int]] = {}
        self.pending_passthroughs: dict[int, dict[Any, int]] = {}
        self.overlays: dict[str, OverlaySurface] = {}
        self.t_start = time.monotonic()

        disp = Gdk.Display.get_default()
        prov = Gtk.CssProvider()
        prov.load_from_string(CSS + state_css())
        Gtk.StyleContext.add_provider_for_display(disp, prov, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        # ── floating HUD bar (interactive, top-center, draggable to corners) ──
        self.pill = Gtk.Window(application=app)
        self.pill.add_css_class("popoff-hud")
        self.pill.set_decorated(False)
        _layer(self.pill, "popoff-hud", 0)  # 0: placed below top bar's exclusive zone
        self._apply_bar_anchor("top-center")
        mon = self.find_monitor(monitor)
        if mon is not None:
            LS.set_monitor(self.pill, mon)
            self.current_monitor_name = mon.get_connector()

        self.shell = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.shell.add_css_class("hud-shell")
        self.box = self.shell  # alias kept for suppression/telemetry compatibility

        self.top_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=7)
        self.top_row.add_css_class("pill-row")
        self.top_row.set_valign(Gtk.Align.CENTER)

        # 1. Drag grip
        self.grip = Gtk.DrawingArea()
        self.grip.add_css_class("drag-grip")
        self.grip.set_content_width(12)
        self.grip.set_content_height(22)
        self.grip.set_valign(Gtk.Align.CENTER)
        self.grip.set_draw_func(_draw_grip_icon)
        self.grip.set_tooltip_text("Drag horizontally to snap top-left / top-center / top-right")
        self._install_drag(self.grip)

        # 2. Mic toggle button
        self.mic_btn = Gtk.Button()
        self.mic_btn.add_css_class("icon-btn")
        self.mic_btn.add_css_class("mic-muted")
        self.mic_btn.set_valign(Gtk.Align.CENTER)
        self.mic_btn.set_focusable(False)
        self.mic_btn.set_tooltip_text("Toggle microphone (Mute / Listen)")
        self.mic_icon = Gtk.DrawingArea()
        self.mic_icon.set_content_width(26)
        self.mic_icon.set_content_height(26)
        self.mic_icon.set_draw_func(self._draw_mic_icon)
        self.mic_btn.set_child(self.mic_icon)
        self.mic_btn.connect("clicked", self._on_mic_clicked)

        # 3. State badge
        badge = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        badge.add_css_class("badge")
        badge.set_valign(Gtk.Align.CENTER)
        self.dot = Gtk.DrawingArea()
        self.dot.set_content_width(8)
        self.dot.set_content_height(8)
        self.dot.set_valign(Gtk.Align.CENTER)
        self.dot.set_draw_func(self._draw_dot)
        self.badge = Gtk.Label(label="Muted")
        self.badge.set_xalign(0.0)
        badge.append(self.dot)
        badge.append(self.badge)
        # Fixed width (widest state label): "Muted" -> "Listening" -> "Thinking" never shifts the buttons
        self.badge.connect("realize", lambda *_: _fix_label_width(self.badge, set(BADGES.values())))

        # 4. Latency / session-spend meter: always shown, in a slot pinned to its widest figure, so the first turn's
        #    numbers (or 578 ms -> 12345 ms) never change the bar's width. Muted placeholder until a turn reports.
        self.chip = Gtk.Label(label=METRICS_PLACEHOLDER)
        self.chip.add_css_class("metrics-chip")
        self.chip.add_css_class("idle")
        self.chip.set_valign(Gtk.Align.CENTER)
        self.chip.set_xalign(1.0)  # right-aligned: the session cost keeps one column as the latency grows / shrinks
        self.chip.set_tooltip_text("Last turn latency · session spend (no turn yet)")
        self.chip.connect("realize", lambda *_: _pin_meter_width(self.chip, set(METRICS_SLOT_TEXTS)))

        # 5. The spoken transcript and status text live in the caption pill under the bar (below)

        # 6. Opt-in TTS indicator/toggle (P3.5 ready, hidden when silent default)
        self.tts_btn = Gtk.Button(label="TTS On")
        self.tts_btn.add_css_class("tts-btn")
        self.tts_btn.set_valign(Gtk.Align.CENTER)
        self.tts_btn.set_focusable(False)
        self.tts_btn.set_visible(False)
        self.tts_btn.connect("clicked", self._on_tts_clicked)

        # 7. Stop button: always in place (so the bar never changes width), armed red while acting / thinking /
        #    confirming and inert otherwise
        self.stop_btn = Gtk.Button()
        self.stop_btn.add_css_class("icon-btn")
        self.stop_btn.add_css_class("stop-btn")
        self.stop_btn.set_valign(Gtk.Align.CENTER)
        self.stop_btn.set_focusable(False)
        self.stop_btn.set_sensitive(False)
        self.stop_btn.set_tooltip_text("Stop")
        self.stop_icon = Gtk.DrawingArea()
        self.stop_icon.set_content_width(26)
        self.stop_icon.set_content_height(26)
        self.stop_icon.set_draw_func(
            lambda a, cr, w, h: _draw_stop_icon(a, cr, w, h, bool(self.view is not None and self.view.show_stop))
        )
        self.stop_btn.set_child(self.stop_icon)
        self.stop_btn.connect("clicked", self._on_stop_clicked)

        # 8. Clickable fast-planner toggle (Haiku -> Terra -> Terra Fast)
        self.planner_btn = Gtk.Button(label=PLANNER_LABELS[DEFAULT_PLANNER])
        self.planner_btn.add_css_class("planner-btn")
        self.planner_btn.add_css_class(f"planner-{DEFAULT_PLANNER}")
        self.planner_btn.set_valign(Gtk.Align.CENTER)
        self.planner_btn.set_focusable(False)
        self.planner_btn.set_tooltip_text("Fast planner: Haiku / Terra / Terra Fast (click to switch)")
        self.planner_btn.connect("clicked", self._on_planner_clicked)
        planner_lbl = self.planner_btn.get_child()
        if isinstance(planner_lbl, Gtk.Label):
            planner_lbl.connect("realize", lambda lbl: _fix_label_width(lbl, set(PLANNER_LABELS.values())))

        # 9. Keyboard / text-input toggle button
        self.kbd_btn = Gtk.Button()
        self.kbd_btn.add_css_class("icon-btn")
        self.kbd_btn.set_valign(Gtk.Align.CENTER)
        self.kbd_btn.set_focusable(False)
        self.kbd_btn.set_tooltip_text("Toggle text command input")
        self.kbd_icon = Gtk.DrawingArea()
        self.kbd_icon.set_content_width(26)
        self.kbd_icon.set_content_height(26)
        self.kbd_icon.set_draw_func(lambda a, cr, w, h: _draw_kbd_icon(a, cr, w, h, self.model.text_input_open))
        self.kbd_btn.set_child(self.kbd_icon)
        self.kbd_btn.connect("clicked", self._on_kbd_clicked)

        # 10. Quit PopOff (right end; same clean shutdown as ``popoff ctl quit``)
        self.quit_btn = Gtk.Button()
        self.quit_btn.add_css_class("icon-btn")
        self.quit_btn.add_css_class("quit-btn")
        self.quit_btn.set_valign(Gtk.Align.CENTER)
        self.quit_btn.set_focusable(False)
        self.quit_btn.set_tooltip_text("Quit PopOff")
        self.quit_icon = Gtk.DrawingArea()
        self.quit_icon.set_content_width(22)
        self.quit_icon.set_content_height(22)
        self.quit_icon.set_draw_func(_draw_quit_icon)
        self.quit_btn.set_child(self.quit_icon)
        self.quit_btn.connect("clicked", self._on_quit_clicked)

        for w in (
            self.grip,
            self.mic_btn,
            badge,
            self.chip,
            self.tts_btn,
            self.planner_btn,
            self.stop_btn,
            self.kbd_btn,
            self.quit_btn,
        ):
            self.top_row.append(w)
        self.shell.append(self.top_row)

        # Expandable text input drawer (hidden by default; keyboard_interactivity = ON_DEMAND only while open!)
        self.text_drawer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.text_drawer.add_css_class("text-drawer")
        self.text_drawer.set_visible(False)

        self.entry = Gtk.Entry()
        self.entry.add_css_class("hud-entry")
        self.entry.set_hexpand(True)
        self.entry.set_max_length(MAX_TEXT_INPUT_CHARS)
        # tiny natural width: the drawer fills the bar's width instead of widening (and so shifting) the bar
        self.entry.set_width_chars(4)
        self.entry.set_max_width_chars(4)
        self.entry.set_placeholder_text("Type a command for PopOff… (Enter to send, Esc to close)")
        self.entry.connect("activate", self._on_entry_submit)
        key_ctrl = Gtk.EventControllerKey()
        key_ctrl.connect("key-pressed", self._on_entry_key)
        self.entry.add_controller(key_ctrl)

        self.send_btn = Gtk.Button(label="Send ↵")
        self.send_btn.add_css_class("send-btn")
        self.send_btn.set_focusable(False)
        self.send_btn.connect("clicked", self._on_entry_submit)

        self.text_drawer.append(self.entry)
        self.text_drawer.append(self.send_btn)
        self.shell.append(self.text_drawer)

        # Caption pill (spoken words / transient status) right under the bar, same width, click-through
        self.caption = CaptionPill(self)

        self.content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.content.set_valign(Gtk.Align.START)
        self.content.append(self.shell)
        self.content.append(self.caption.area)

        # GTK 4.24.1 suppression keeper underneath everything. It is also what pins the layer surface to a constant
        # SURFACE_W x SURFACE_H: nothing on the bar or in the caption can ever resize (and so re-center) the surface.
        self.keeper = Gtk.DrawingArea()
        self.keeper.set_draw_func(_clear)
        self.keeper.set_size_request(SURFACE_W, SURFACE_H)
        stack = Gtk.Overlay()
        stack.set_child(self.keeper)
        stack.add_overlay(self.content)
        self.pill.set_child(stack)
        self.pill.set_default_size(SURFACE_W, SURFACE_H)
        self._apply_bar_anchor(self.current_bar_anchor)
        self.pill.connect("realize", lambda *_: self._apply_pill_input_region(force=True))
        self.pill.connect("map", lambda *_: self._apply_pill_input_region(force=True))

        motion = Gtk.EventControllerMotion()
        motion.connect("enter", lambda *_: print("probe: pointer-enter pill", flush=True))
        self.pill.add_controller(motion)
        self.pill.add_tick_callback(self._pill_tick)

        # ── multi-monitor overlay windows ──
        self._sync_monitors()
        mons = disp.get_monitors()
        mons.connect("items-changed", lambda *_: self._sync_monitors())

        self.render()
        self.pill.present()
        threading.Thread(target=self._reader, name="hud-reader", daemon=True).start()

    # ── monitors & bar placement ──
    @staticmethod
    def find_monitor(name: str | None) -> Gdk.Monitor | None:
        mons = Gdk.Display.get_default().get_monitors()
        found = [mons.get_item(i) for i in range(mons.get_n_items())]
        if name:
            hit = next((m for m in found if m.get_connector() == name), None)
            if hit is not None:
                return hit
        if found:
            return max(found, key=lambda m: m.get_geometry().width)
        return None

    def is_fallback_monitor(self, connector: str) -> bool:
        target = self.current_monitor_name or self.monitor_name
        if target and connector == target:
            return True
        if target not in self.overlays and self.overlays:
            first = next(iter(self.overlays))
            return connector == first
        return False

    def _sync_monitors(self) -> None:
        mons = Gdk.Display.get_default().get_monitors()
        live: dict[str, Gdk.Monitor] = {}
        for i in range(mons.get_n_items()):
            m = mons.get_item(i)
            conn = m.get_connector() or f"mon-{i}"
            live[conn] = m
        for old in list(self.overlays):
            if old not in live:
                self.overlays.pop(old).destroy()
        for conn, m in live.items():
            if conn not in self.overlays:
                self.overlays[conn] = OverlaySurface(self, m)

    def _apply_bar_anchor(self, anchor: str) -> None:
        a = normalize_bar_anchor(anchor)
        self.current_bar_anchor = a
        LS.set_anchor(self.pill, LS.Edge.TOP, True)
        LS.set_anchor(self.pill, LS.Edge.BOTTOM, False)
        LS.set_anchor(self.pill, LS.Edge.LEFT, a == "top-left")
        LS.set_anchor(self.pill, LS.Edge.RIGHT, a == "top-right")
        LS.set_margin(self.pill, LS.Edge.TOP, 0)
        LS.set_margin(self.pill, LS.Edge.LEFT, EDGE_MARGIN if a == "top-left" else 0)
        LS.set_margin(self.pill, LS.Edge.RIGHT, EDGE_MARGIN if a == "top-right" else 0)
        content = getattr(self, "content", None)
        if content is not None:  # the bar + caption hug the snapped edge inside the fixed-size surface
            content.set_halign(
                Gtk.Align.START if a == "top-left" else Gtk.Align.END if a == "top-right" else Gtk.Align.CENTER
            )
            # the anchor change also reconfigures the layer surface; make sure GTK re-lays the content out and
            # commits a frame for it (otherwise the old alignment can linger until the next unrelated redraw)
            content.queue_resize()
            self.keeper.queue_draw()

    def _move_pill_to_monitor(self, target_name: str) -> None:
        mon = self.find_monitor(target_name)
        if mon is None:
            return
        conn = mon.get_connector() or target_name
        if conn == self.current_monitor_name:
            return
        was_visible = self.pill.get_visible()
        self.pill.set_visible(False)
        LS.set_monitor(self.pill, mon)
        self._apply_bar_anchor(self.current_bar_anchor)
        self.current_monitor_name = conn
        if was_visible:
            self.pill.present()
            if self.current_kbd_on_demand:
                LS.set_keyboard_mode(self.pill, LS.KeyboardMode.ON_DEMAND)
                self.entry.grab_focus()
            else:
                LS.set_keyboard_mode(self.pill, LS.KeyboardMode.NONE)

    def _set_keyboard_on_demand(self, enabled: bool) -> None:
        if enabled == self.current_kbd_on_demand:
            return
        self.current_kbd_on_demand = enabled
        LS.set_keyboard_mode(
            self.pill, LS.KeyboardMode.ON_DEMAND if enabled else LS.KeyboardMode.NONE
        )
        if enabled:
            GLib.idle_add(self._focus_entry)

    def _pointer_passthrough_active(self) -> bool:
        """The bar surface takes no pointer input (hidden for a capture, or PopOff's own pointer action)."""
        v = self.view
        return v is not None and (v.pill_hidden or v.passthrough)

    def _overlay_inactive(self) -> bool:
        """The overlay canvases take no pointer input (hidden for a capture, or PopOff's own pointer action)."""
        v = self.view
        return v is not None and (v.hidden or v.passthrough)

    def _apply_pill_input_region(self, force: bool = False) -> bool:
        """Restrict the pill surface input region strictly to visible .hud-shell bounds (empty while hidden/passthrough)."""
        surf = self.pill.get_surface()
        if surf is None or self.accept_input:
            return False
        if self._pointer_passthrough_active():
            sig: tuple[int, int, int, int] | None = None
            if not force and self._last_pill_region == sig:
                return False
            self._last_pill_region = sig
            surf.set_input_region(cairo.Region())
            self.keeper.queue_draw()
            return False
        ok, rect = self.shell.compute_bounds(self.pill)
        if not ok or rect.size.width <= 0 or rect.size.height <= 0:
            return False
        box = (
            max(0, int(math.floor(rect.origin.x))),
            max(0, int(math.floor(rect.origin.y))),
            int(math.ceil(rect.size.width)),
            int(math.ceil(rect.size.height)),
        )
        if not force and self._last_pill_region == box:
            return False
        self._last_pill_region = box
        surf.set_input_region(cairo.Region(cairo.RectangleInt(*box)))
        self.keeper.queue_draw()  # double-buffered region: make sure a commit follows (see OverlaySurface)
        return False

    def _local_bounds(self, widget: Gtk.Widget) -> tuple[int, int, int, int] | None:
        """``widget``'s border box in pill-surface-local px, or None while unallocated / hidden."""
        if not widget.get_mapped():
            return None
        ok, rect = widget.compute_bounds(self.pill)
        if not ok or rect.size.width <= 0 or rect.size.height <= 0:
            return None
        return (
            int(math.floor(rect.origin.x)),
            int(math.floor(rect.origin.y)),
            int(math.ceil(rect.size.width)),
            int(math.ceil(rect.size.height)),
        )

    def layout_report(self) -> dict[str, Any]:
        """Surface-local bounds of the bar, the caption area and every control (geometry acks + pong)."""
        widgets = {
            "shell": self.shell,
            "caption": self.caption.area,
            "grip": self.grip,
            "mic": self.mic_btn,
            "chip": self.chip,
            "planner": self.planner_btn,
            "tts": self.tts_btn,
            "stop": self.stop_btn,
            "kbd": self.kbd_btn,
            "quit": self.quit_btn,
            "entry": self.entry,
            "send": self.send_btn,
        }
        out: dict[str, Any] = {k: self._local_bounds(w) for k, w in widgets.items()}
        out["surface"] = [self.pill.get_width(), self.pill.get_height()]
        out["chip_text"] = self.chip.get_label()
        out["caption_text"] = self.caption.text if self.caption.target_alpha > 0.0 else ""
        return out

    def _report_geometry(self, force: bool = False) -> None:
        """Tell the daemon where the bar (interactive) and caption (visual only) sit inside the fixed surface, so its
        screenshot-suppression / pointer-passthrough bounds are exact instead of a monitor-wide guess."""
        if self.sock is None:
            return
        shell = self._local_bounds(self.shell)
        caption = self._local_bounds(self.caption.area)
        sig = (
            shell,
            caption,
            self.pill.get_width(),
            self.pill.get_height(),
            self.current_bar_anchor,
            self.current_monitor_name,
            self.model.text_input_open,
            self.model.tts_enabled,
        )
        if shell is None or (not force and sig == self._last_geom_sig):
            return
        self._last_geom_sig = sig
        self.send(
            op="geometry",
            surface=[self.pill.get_width(), self.pill.get_height()],
            shell=list(shell),
            caption=list(caption) if caption else None,
            anchor=self.current_bar_anchor,
            monitor=self.current_monitor_name or "",
            expanded=self.model.text_input_open,
            tts=self.model.tts_enabled,
        )

    def _focus_entry(self) -> bool:
        if self.model.text_input_open and self.entry.get_visible():
            if hasattr(self.entry, "grab_focus_without_selecting"):
                self.entry.grab_focus_without_selecting()
            else:
                self.entry.grab_focus()
        return False

    def _install_drag(self, widget: Gtk.Widget) -> None:
        drag = Gtk.GestureDrag()
        drag.set_button(1)
        drag.connect("drag-begin", self._on_drag_begin)
        drag.connect("drag-end", self._on_drag_end)
        drag.connect("cancel", self._on_drag_cancel)
        widget.add_controller(drag)

    def _on_drag_begin(self, _gest: Any, _start_x: float, _start_y: float) -> None:
        if self._pointer_passthrough_active():
            return
        self._dragging = True
        self.emit_upward({"type": "bar_drag", "active": True})

    def _on_drag_cancel(self, _gest: Any, _seq: Any = None) -> None:
        if getattr(self, "_dragging", False):
            self._dragging = False
            self.emit_upward({"type": "bar_drag", "active": False})

    def _on_drag_end(self, _gest: Any, offset_x: float, _offset_y: float) -> None:
        if getattr(self, "_dragging", False):
            self._dragging = False
            self.emit_upward({"type": "bar_drag", "active": False})
        order = ("top-left", "top-center", "top-right")
        cur_idx = order.index(self.current_bar_anchor) if self.current_bar_anchor in order else 1
        new_idx = cur_idx
        if offset_x <= -220:
            new_idx = 0
        elif offset_x >= 220:
            new_idx = 2
        elif offset_x <= -45:
            new_idx = max(0, cur_idx - 1)
        elif offset_x >= 45:
            new_idx = min(2, cur_idx + 1)
        if new_idx != cur_idx:
            new_anchor = order[new_idx]
            self.model.bar_anchor = new_anchor
            self._apply_bar_anchor(new_anchor)
            self.emit_upward({"type": "bar_anchor_changed", "anchor": new_anchor})
            self.render()

    # ── interactive bar callbacks & upward JSONL events ──
    def emit_upward(self, event: dict[str, Any]) -> None:
        """Write one bounded JSONL upward UI event to stdout (never blocks control.sock RPC acks)."""
        payload = dict(event)
        line = json.dumps(payload, separators=(",", ":"))
        raw = line.encode("utf-8")
        if len(raw) > MAX_UPWARD_LINE_BYTES:
            if isinstance(payload.get("text"), str):
                # Trim text to stay well below MAX_UPWARD_LINE_BYTES even with worst-case UTF-8 / JSON escaping
                budget = max(256, MAX_UPWARD_LINE_BYTES // 4)
                payload["text"] = payload["text"][:budget]
                payload["truncated"] = True
                line = json.dumps(payload, separators=(",", ":"))
            else:
                return
        with self._out_lock:
            try:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            except OSError:
                pass

    def _on_mic_clicked(self, _btn: Gtk.Button) -> None:
        if self._pointer_passthrough_active():
            return
        self.emit_upward({"type": "toggle_mute_clicked"})

    def _on_stop_clicked(self, _btn: Gtk.Button) -> None:
        if self._pointer_passthrough_active():
            return
        self.emit_upward({"type": "stop_clicked"})

    def _on_tts_clicked(self, _btn: Gtk.Button) -> None:
        if self._pointer_passthrough_active():
            return
        self.model.tts_enabled = not self.model.tts_enabled
        self.emit_upward({"type": "tts_toggled", "enabled": self.model.tts_enabled})
        self.render()

    def _on_planner_clicked(self, _btn: Gtk.Button) -> None:
        if self._pointer_passthrough_active():
            return
        nxt = next_hud_planner(self.model.planner)
        self.model.planner = nxt
        self.emit_upward({"type": "planner_changed", "planner": nxt})
        self.render()

    def _on_quit_clicked(self, _btn: Gtk.Button) -> None:
        # PopOff's own synthetic pointer actions run with the HUD in passthrough: they can never quit PopOff
        if self._pointer_passthrough_active():
            return
        self.emit_upward({"type": "quit"})

    def _on_kbd_clicked(self, _btn: Gtk.Button) -> None:
        if self._pointer_passthrough_active():
            return
        self.model.text_input_open = not self.model.text_input_open
        self.emit_upward({"type": "text_input_changed", "open": self.model.text_input_open})
        self.render()

    def _on_entry_submit(self, *_args: Any) -> None:
        text = self.entry.get_text().strip()
        self.entry.set_text("")
        self.model.text_input_open = False
        self.render()
        self.emit_upward({"type": "text_input_changed", "open": False})
        if text:
            self.emit_upward({"type": "text_submit", "text": text})

    def _on_entry_key(self, _ctrl: Any, keyval: int, _keycode: int, _state: Any) -> bool:
        if keyval == Gdk.KEY_Escape:
            self.model.text_input_open = False
            self.emit_upward({"type": "text_input_changed", "open": False})
            self.render()
            return True
        return False

    def dismiss_annotation(self, ann_id: str) -> None:
        if self.model.clear_annotation(ann_id):
            self.emit_upward({"type": "overlay_dismissed", "id": ann_id})
            self.render()

    def scroll_annotation(self, ann_id: str, delta: int) -> None:
        ann = self.model.annotations.get(ann_id)
        if ann is not None:
            ann.scroll_y = max(0, ann.scroll_y + delta)
            self.render()

    # ── control.sock ──
    def _reader(self) -> None:
        """Follow the daemon; however that ends (EOF, reset, refused, a crash) the HUD quits with it."""
        try:
            self._follow()
        except OSError as e:
            print(f"hud: control.sock: {type(e).__name__}", file=sys.stderr, flush=True)
        finally:
            GLib.idle_add(self.app.quit)

    def _follow(self) -> None:
        deadline = time.monotonic() + 15
        while True:
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(str(self.sock_path))
                break
            except OSError:
                s.close()
                if time.monotonic() > deadline:
                    return
                time.sleep(0.1)
        self.sock = s
        s.sendall(b'{"cmd": "subscribe"}\n')
        f = s.makefile("rb")
        first = True
        for line in f:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if first:
                first = False
                GLib.idle_add(self._on_hello, msg)
                continue
            GLib.idle_add(self._on_event, msg)

    def send(self, **msg: Any) -> None:
        s = self.sock
        if s is None:
            return
        try:
            with self.wlock:
                s.sendall(json.dumps({"cmd": "hud_ack", **msg}).encode() + b"\n")
        except OSError:
            pass

    def _on_hello(self, msg: dict[str, Any]) -> bool:
        if msg.get("state"):
            self.model.state = str(msg["state"])
        self.render()
        mon = self.find_monitor(self.current_monitor_name or self.monitor_name)
        g = mon.get_geometry() if mon is not None else None
        self.send(
            op="hello",
            pid=os.getpid(),
            monitor=mon.get_connector() if mon else "",
            monitors=list(self.overlays.keys()),
            monitor_rect=[g.x, g.y, g.width, g.height] if g else None,
            bar_anchor=self.current_bar_anchor,
            input_region="interactive-bar+targeted-overlay",
            surface=[SURFACE_W, SURFACE_H],
        )
        self._last_geom_sig = None
        self._report_geometry(force=True)
        for ov in self.overlays.values():
            ov._report_hits(force=True)
        return False

    def _on_event(self, ev: dict[str, Any]) -> bool:
        # Ignore crash-recovery replays meant for a different HUD pid
        if ev.get("kind") == "hud" and (ev.get("data") or {}).get("op") == "replay":
            tpid = (ev.get("data") or {}).get("target_pid")
            if tpid is not None and int(tpid) != os.getpid():
                return False
        ops = self.model.apply(ev)
        # Render first so view.hidden / view.passthrough and empty Wayland input regions are staged
        # before starting the compositor frame-commit handshake.
        self.render()
        for op, i in ops:
            if op == "hide":
                self._begin_hide(i)
            elif op == "show":
                self.pending_hides.pop(i, None)
            elif op == "passthrough_on":
                self._begin_passthrough(i)
            elif op == "passthrough_off":
                self.pending_passthroughs.pop(i, None)
            elif op == "ping":
                self.send(
                    op="pong",
                    id=i,
                    pid=os.getpid(),
                    monitor=self.current_monitor_name or "",
                    bar_anchor=self.current_bar_anchor,
                    text_input_open=self.model.text_input_open,
                    planner=self.model.planner,
                    annotations=len(self.model.annotations),
                    passthrough=bool(self.model.passthroughs),
                    layout=self.layout_report(),
                )
        return False

    # ── screenshot suppression & pointer passthrough (compositor-synchronized commits) ──
    def _visible_windows(self) -> list[Gtk.Window]:
        wins: list[Gtk.Window] = []
        if self.pill.get_mapped():
            wins.append(self.pill)
        for ov in self.overlays.values():
            if ov.win.get_mapped():
                wins.append(ov.win)
        return wins

    def _queue_window_commit(self, win: Gtk.Window) -> None:
        """Schedule a real paint + Wayland surface commit on ``win`` (even when visually unchanged)."""
        win.queue_draw()
        if win is self.pill:
            self.keeper.queue_draw()
            return
        for ov in self.overlays.values():
            if ov.win is win:
                ov.area.queue_draw()
                return

    @staticmethod
    def _sync_display() -> None:
        with contextlib.suppress(Exception):
            disp = Gdk.Display.get_default()
            if disp is not None:
                disp.sync()

    def _begin_hide(self, i: int) -> None:
        wins = self._visible_windows()
        self.pending_hides[i] = {w: 0 for w in wins}
        if not wins:
            self.send(op="hidden", id=i, via="nothing-mapped")
            self.pending_hides.pop(i, None)
            return
        for w in wins:
            self._queue_window_commit(w)
        GLib.timeout_add(220, self._hide_fallback, i)

    def _begin_passthrough(self, i: int) -> None:
        wins = self._visible_windows()
        self.pending_passthroughs[i] = {w: 0 for w in wins}
        if not wins:
            self.send(op="passthrough_ready", id=i, via="nothing-mapped")
            self.pending_passthroughs.pop(i, None)
            return
        for w in wins:
            self._queue_window_commit(w)
        GLib.timeout_add(220, self._passthrough_fallback, i)

    def _count_tick(self, win: Gtk.Window) -> None:
        for i in list(self.pending_hides):
            ticks = self.pending_hides[i]
            for dead in [w for w in ticks if not w.get_mapped()]:
                ticks.pop(dead, None)
            if win in ticks:
                ticks[win] += 1
                self._queue_window_commit(win)
            if all(n >= 2 for n in ticks.values()):
                self.pending_hides.pop(i)
                self.send(
                    op="hidden",
                    id=i,
                    via="frame",
                    box_opacity=self.content.get_opacity(),
                    wins=len(ticks),
                )
        for i in list(self.pending_passthroughs):
            ticks = self.pending_passthroughs[i]
            for dead in [w for w in ticks if not w.get_mapped()]:
                ticks.pop(dead, None)
            if win in ticks:
                ticks[win] += 1
                self._queue_window_commit(win)
            if all(n >= 2 for n in ticks.values()):
                self.pending_passthroughs.pop(i)
                self._sync_display()
                self.send(
                    op="passthrough_ready",
                    id=i,
                    via="frame",
                    wins=len(ticks),
                )

    def _hide_fallback(self, i: int) -> bool:
        if self.pending_hides.pop(i, None) is not None:
            self.send(op="hidden", id=i, via="timeout")
        return False

    def _passthrough_fallback(self, i: int) -> bool:
        if self.pending_passthroughs.pop(i, None) is not None:
            self._sync_display()
            self.send(op="passthrough_ready", id=i, via="timeout")
        return False

    # ── rendering ──
    def render(self) -> None:
        v = self.model.view()
        self.view = v

        # Dynamic focused-monitor placement & bar anchor
        if v.focused_monitor and v.focused_monitor != self.current_monitor_name:
            self._move_pill_to_monitor(v.focused_monitor)
        if v.bar_anchor != self.current_bar_anchor:
            self._apply_bar_anchor(v.bar_anchor)

        st = v.state
        for c in list(self.shell.get_css_classes()):
            if c.startswith("st-"):
                self.shell.remove_css_class(c)
        self.shell.add_css_class(f"st-{st}")

        if v.text_input_open:
            self.shell.add_css_class("expanded")
            self.kbd_btn.add_css_class("active")
        else:
            self.shell.remove_css_class("expanded")
            self.kbd_btn.remove_css_class("active")

        if v.is_muted:
            self.mic_btn.remove_css_class("mic-live")
            self.mic_btn.add_css_class("mic-muted")
        else:
            self.mic_btn.remove_css_class("mic-muted")
            self.mic_btn.add_css_class("mic-live")

        for c in list(self.planner_btn.get_css_classes()):
            if c.startswith("planner-") and c != "planner-btn":
                self.planner_btn.remove_css_class(c)
        self.planner_btn.add_css_class(f"planner-{v.planner}")

        # Only set what changed: an unchanged set_label / set_visible still costs a GTK re-layout
        if self.badge.get_label() != v.badge:
            self.badge.set_label(v.badge)
        if self.stop_btn.get_sensitive() != v.show_stop:
            self.stop_btn.set_sensitive(v.show_stop)
            if v.show_stop:
                self.stop_btn.add_css_class("armed")
            else:
                self.stop_btn.remove_css_class("armed")
            self.stop_icon.queue_draw()
        stop_tip = "Stop dictation" if st == "dictating" else "Stop"
        if self.stop_btn.get_tooltip_text() != stop_tip:
            self.stop_btn.set_tooltip_text(stop_tip)
        if self.tts_btn.get_visible() != v.tts_enabled:
            self.tts_btn.set_visible(v.tts_enabled)
        if self.planner_btn.get_label() != v.planner_label:
            self.planner_btn.set_label(v.planner_label)
        if self.text_drawer.get_visible() != v.text_input_open:
            self.text_drawer.set_visible(v.text_input_open)

        # Latency / session spend: persistent on the bar's pinned meter slot (muted placeholder before the first turn)
        chip_text = v.metrics or METRICS_PLACEHOLDER
        if self.chip.get_label() != chip_text:
            self.chip.set_label(chip_text)
            self.chip.set_tooltip_text(f"Last turn latency · session spend: {v.metrics}" if v.metrics
                                       else "Last turn latency · session spend (no turn yet)")
            if v.metrics:
                self.chip.remove_css_class("idle")
            else:
                self.chip.add_css_class("idle")

        # Spoken words / transient status -> the caption pill under the bar (never metrics: no empty metric pop-ups)
        self.caption.set_content(v.subtitle, ACCENT.get(st, ACCENT["muted"]))

        # Keyboard focus discipline: ON_DEMAND strictly while text input is expanded.
        # Keep keyboard mode unchanged across screenshot suppression so typing isn't interrupted.
        self._set_keyboard_on_demand(v.text_input_open)

        # Screenshot suppression on the bar + caption surface (transparent + empty pointer input region while hidden)
        self.content.set_opacity(0.0 if v.pill_hidden else 1.0)
        self._apply_pill_input_region()
        GLib.idle_add(self._apply_pill_input_region)
        self.keeper.queue_draw()
        self.dot.queue_draw()
        self.mic_icon.queue_draw()
        self.kbd_icon.queue_draw()

        # Multi-monitor overlay windows
        self._sync_overlay_windows(v)

    def _sync_overlay_windows(self, v: HudView) -> None:
        for conn, ov in self.overlays.items():
            mon_rect = ov.geometry()
            fallback = self.is_fallback_monitor(conn)
            has_content = (v.ring is not None and ring_belongs_to_monitor(v.ring, mon_rect)) or any(
                annotation_belongs_to_monitor(a, conn, mon_rect, fallback) for a in v.annotations
            )
            if has_content:
                if not ov.win.get_visible():
                    ov.win.present()
                if v.hidden or v.passthrough:
                    ov.hovered = None
                ov.apply_input_region()
                ov.area.queue_draw()
            else:
                if ov.win.get_visible():
                    ov.hits = []
                    ov.hovered = None
                    ov.apply_input_region()
                    ov._report_hits(allow_inactive=True)
                    ov.win.set_visible(False)
                elif ov.hits or getattr(ov, "_last_reported_hits", None):
                    ov.hits = []
                    ov._report_hits(allow_inactive=True)

    def _pill_tick(self, _widget: Gtk.Widget, _clock: Gdk.FrameClock) -> bool:
        self._count_tick(self.pill)
        self._apply_pill_input_region()
        self._report_geometry()
        v = self.view
        if v is not None:
            if v.state in ("listening", "dictating", "thinking", "acting", "confirm", "error"):
                self.dot.queue_draw()
            now = time.monotonic()
            if self.model.say and now >= self.model.say_until:
                self.model.say = ""
                self.render()
        return True

    def _draw_dot(self, _area: Any, cr: Any, w: int, h: int) -> None:
        st = self.view.state if self.view else "muted"
        rgb = ACCENT.get(st, ACCENT["muted"])
        t = time.monotonic() - self.t_start
        speed = {"listening": 1.6, "dictating": 2.2, "thinking": 4.0, "acting": 2.8, "confirm": 3.2, "error": 3.6}.get(st)
        a = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(t * speed * math.pi)) if speed else 1.0
        r = min(w, h) / 2.0
        cr.new_path()
        cr.set_source_rgba(*rgb, a * 0.35)
        cr.arc(w / 2.0, h / 2.0, r, 0, 2 * math.pi)
        cr.fill()
        cr.new_path()
        cr.set_source_rgba(*rgb, a)
        cr.arc(w / 2.0, h / 2.0, r * 0.62, 0, 2 * math.pi)
        cr.fill()

    def _draw_mic_icon(self, _area: Any, cr: Any, w: int, h: int) -> None:
        muted = self.view.is_muted if self.view else True
        cx, cy = w / 2.0, h / 2.0
        if muted:
            cr.set_source_rgba(0.76, 0.80, 0.88, 0.86)
        else:
            cr.set_source_rgba(0.24, 0.92, 0.64, 0.98)
        cr.set_line_cap(cairo.LINE_CAP_ROUND)
        cr.new_path()
        cr.move_to(cx, cy - 5.2)
        cr.line_to(cx, cy - 0.8)
        cr.set_line_width(4.2)
        cr.stroke()
        cr.set_line_width(1.5)
        cr.new_path()
        cr.arc(cx, cy - 0.5, 4.4, 0.15 * math.pi, 0.85 * math.pi)
        cr.stroke()
        cr.new_path()
        cr.move_to(cx, cy + 3.9)
        cr.line_to(cx, cy + 6.4)
        cr.move_to(cx - 2.6, cy + 6.4)
        cr.line_to(cx + 2.6, cy + 6.4)
        cr.stroke()
        if muted:
            cr.set_source_rgba(1.0, 0.42, 0.48, 0.95)
            cr.set_line_width(1.7)
            cr.new_path()
            cr.move_to(cx - 5.5, cy - 5.5)
            cr.line_to(cx + 5.5, cy + 5.5)
            cr.stroke()


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="popoff-hud")
    p.add_argument("--runtime-dir", required=True)
    p.add_argument("--monitor", default="DP-3")
    p.add_argument(
        "--debug-accept-input",
        action="store_true",
        help="do NOT set targeted input regions on overlays (debug control run only)",
    )
    a = p.parse_args(argv)
    if not LS.is_supported():
        print(
            "gtk4-layer-shell not supported here (preload missing or compositor lacks wlr-layer-shell)",
            file=sys.stderr,
        )
        return 2
    app = Gtk.Application(application_id=None)
    holder: list[Hud] = []
    app.connect("activate", lambda ap: holder.append(Hud(ap, Path(a.runtime_dir), a.monitor, a.debug_accept_input)))
    return app.run([])
