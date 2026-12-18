"""Fixed geometry of the floating HUD surface, shared by the GTK child (``app.py``) and the daemon (``process.py``).

The bar + caption live on ONE layer surface of a constant size: streaming words, the Stop button, the drawer and the
caption fading in/out never resize the Wayland surface, so Hyprland never re-centers it (no jitter, no flicker). The
transparent parts of the surface are click-through (input region = the bar's border box only).

Pure Python (no GTK import): the daemon uses it to bound the HUD for screenshot suppression and pointer passthrough.
"""
from __future__ import annotations

from ..core.types import GRect

SURFACE_W = 680  # widest bar (TTS on + "Terra Fast" + latency/spend meter + every icon: 569 px) + shadow + ~80 px slack
SURFACE_H = 200  # bar (10 px top margin) + expanded text drawer + 2-line caption pill + shadow
EDGE_MARGIN = 12  # layer-shell left/right margin when snapped top-left / top-right
SHELL_MARGIN_TOP = 10
SHELL_MARGIN_X = 14
CAPTION_GAP = 6  # space between the bar's border box and the caption pill
CAPTION_MAX_LINES = 2
CAPTION_AREA_H = 72  # caption DrawingArea height: gap + 2 text lines + padding + soft shadow
# Hyprland places an exclusive-zone-0 layer surface below other exclusive zones (Omarchy's 30 px bar on DP-1/DP-2);
# the daemon cannot see that offset, so its bounds cover a reserved strip up to this tall above the surface.
TOP_RESERVE_MAX = 64


def surface_x(mon: GRect, anchor: str, width: int = SURFACE_W) -> int:
    """Global x of the HUD surface's left edge on ``mon`` for a bar ``anchor``."""
    if anchor == "top-left":
        return mon.x + EDGE_MARGIN
    if anchor == "top-right":
        return mon.x2 - EDGE_MARGIN - width
    return mon.x + (mon.w - width) // 2


def surface_bounds(mon: GRect, anchor: str, width: int = SURFACE_W, height: int = SURFACE_H) -> GRect:
    """Conservative global box of the whole HUD surface (including the unknown reserved strip above it)."""
    return GRect(surface_x(mon, anchor, width), mon.y, width, min(mon.h, height + TOP_RESERVE_MAX))


def local_to_global(mon: GRect, anchor: str, local: tuple[int, int, int, int], width: int = SURFACE_W,
                    pad: int = 4, origin_y: int | None = None) -> GRect:
    """Surface-local ``(x, y, w, h)`` -> global rect (padded). With the surface's real global ``origin_y`` (from
    Hyprland's layer list) it is exact; without it, y spans the unknown reserved strip conservatively."""
    lx, ly, lw, lh = local
    x0 = surface_x(mon, anchor, width) + lx - pad
    if origin_y is not None:
        return GRect(x0, origin_y + ly - pad, lw + 2 * pad, lh + 2 * pad)
    return GRect(x0, mon.y + ly - pad, lw + 2 * pad, lh + TOP_RESERVE_MAX + 2 * pad)
