"""Wayland layer surfaces (``hyprctl layers -j``): Omarchy's launcher, bar + its popup menus, dock, notifications.

Layer surfaces are not Hyprland clients, so they never show up in ``clients``/``activewindow`` and the normal
window-bound click guard (point inside the target *window*) can never reach them. ``match_layer`` picks the layer a
spoken target explicitly refers to ("the wifi icon in the top bar", "the notification", "Firefox in the launcher"),
or a transient overlay such as an open launcher; the engine then grounds inside that layer's bounds and the actuator
guards the click against the *layer* (still mapped at the same rect, point inside it) instead of a window.

Verified live on Hyprland 0.56.2: Omarchy's Quickshell maps ``omarchy-background`` (level 0),
``omarchy-bar`` / ``omarchy-dock`` (level 2, top) and ``omarchy-notifications`` (level 3, overlay) per monitor; the
bar surface spans the whole monitor because its popup menus render inside it.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..core.types import GPoint, GRect, Monitor

LEVEL_NAMES = {0: "background", 1: "bottom", 2: "top", 3: "overlay"}

# never a click target: wallpapers, cursors/indicators drawn by tools, PopOff's own HUD / overlay canvas
_IGNORED = re.compile(r"(background|wallpaper|swaybg|hyprpaper|cursor|popoff|selection|screenshot|slurp|hyprpicker|"
                      r"lockscreen|hyprlock)", re.I)
# a transient overlay that is only mapped while it is open: when one is up, it is what the user is looking at
# (keyboard-grabbing launchers / pickers only: a passing OSD or toast must never steal a click meant for a window)
_TRANSIENT = re.compile(r"(launcher|walker|rofi|wofi|fuzzel|anyrun|tofi|bemenu|dmenu|vicinae|ulauncher|picker|"
                        r"switcher|powermenu|wlogout)", re.I)

# spoken words -> namespace words (a namespace matches when any of its tokens appears). Omarchy keeps the bar, dock and
# notification surfaces mapped on every monitor even when empty, so a pattern must name the *surface* ("in the top
# bar", "the notification popup", "in the dock"), never a word an app's own UI also uses ("Notifications" in GitHub
# or Chrome settings, DevTools' "Dock to bottom", a toolbar's "app menu").
_SPOKEN: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(launcher|app launcher|application launcher|walker|rofi|wofi|fuzzel|run dialog)\b", re.I),
     ("launcher", "walker", "rofi", "wofi", "fuzzel", "anyrun", "tofi", "vicinae", "menu")),
    (re.compile(r"\b((?:the|that|this|a|new|latest|last|desktop|system)\s+notification(?!s)|"
                r"notifications? (?:popup|toast|banner|bubble|center|centre|panel|area)|toasts?|"
                r"(?:dismiss|close|clear) (?:the |that |all |my )?notifications?)\b", re.I),
     ("notification", "notifications", "notify", "mako", "dunst", "swaync", "toast")),
    (re.compile(r"\b((?:top|status|omarchy|system|desktop) bar|(?:in|on|from) the bar|waybar|system tray|"
                r"tray icon)\b", re.I),
     ("bar", "waybar", "tray")),
    (re.compile(r"\b((?:in|on|from) (?:the |my )?(?:dock|taskbar)|(?:dock|taskbar) (?:icon|item|app))\b", re.I),
     ("dock", "taskbar")),
    (re.compile(r"\b(power menu|logout menu|session menu)\b", re.I), ("powermenu", "logout", "wlogout", "session")),
    (re.compile(r"\b(osd|on[- ]screen display)\b", re.I), ("osd",)),
)


@dataclass(frozen=True)
class Layer:
    address: str
    namespace: str
    rect: GRect
    level: int
    monitor: str
    pid: int = 0

    @property
    def tokens(self) -> set[str]:
        return set(re.split(r"[^a-z0-9]+", self.namespace.lower())) - {""}

    @property
    def interactive(self) -> bool:
        return self.level >= 2 and not _IGNORED.search(self.namespace) and self.rect.w > 1 and self.rect.h > 1

    @property
    def transient(self) -> bool:
        return self.interactive and bool(_TRANSIENT.search(self.namespace))

    def describe(self) -> str:
        r = self.rect
        return f"{self.namespace} ({LEVEL_NAMES.get(self.level, self.level)} layer on {self.monitor}, " \
               f"{r.w}x{r.h} at {r.x},{r.y})"


def parse_layers(data: Any) -> list[Layer]:
    """``hyprctl layers -j`` -> layers (``{monitor: {"levels": {"0": [...], ...}}}``)."""
    out: list[Layer] = []
    if not isinstance(data, dict):
        return out
    for mon, d in data.items():
        levels = (d or {}).get("levels") if isinstance(d, dict) else None
        if not isinstance(levels, dict):
            continue
        for lvl, items in levels.items():
            try:
                level = int(lvl)
            except (TypeError, ValueError):
                continue
            for it in items or []:
                if not isinstance(it, dict) or not it.get("address"):
                    continue
                try:
                    rect = GRect(int(it["x"]), int(it["y"]), int(it["w"]), int(it["h"]))
                except (KeyError, TypeError, ValueError):
                    continue
                out.append(Layer(str(it["address"]), str(it.get("namespace") or ""), rect, level, str(mon),
                                 int(it.get("pid") or 0)))
    return out


def _preferred_monitor(monitors: Sequence[Monitor], cursor: GPoint | None) -> str:
    if cursor is not None:
        m = next((m for m in monitors if m.rect.contains(cursor)), None)
        if m is not None:
            return m.name
    m = next((m for m in monitors if m.focused), None)
    return m.name if m is not None else ""


def match_layer(text: str, layers: Sequence[Layer], monitors: Sequence[Monitor] = (),
                cursor: GPoint | None = None, explicit: bool = False) -> Layer | None:
    """The layer surface a spoken target refers to, else an open transient overlay (launcher / menu / OSD), else
    None (the target is inside the active window). ``explicit``: the text is known to name a surface (a perception
    ``scope=layer``), so a bare namespace word ("notifications", "dock") is enough. Several monitors map the same
    namespace: the one under the pointer, else on the focused monitor, wins."""
    usable = [ly for ly in layers if ly.interactive]
    if not usable:
        return None
    low = text.lower()
    # a namespace given verbatim ("layer omarchy-bar" from the planner's look op)
    pick: list[Layer] = [ly for ly in usable if re.search(rf"(?<![\w-]){re.escape(ly.namespace.lower())}(?![\w-])", low)]
    for rx, words in (() if pick else _SPOKEN):
        if rx.search(text):
            pick = [ly for ly in usable if ly.tokens & set(words) or any(w in ly.namespace.lower() for w in words
                                                                          if len(w) > 3)]
            if pick:
                break
    if not pick and explicit:  # the caller already knows a surface is meant ("notifications", "dock"): bare words
        words = {w.rstrip("s") for w in re.split(r"[^a-z0-9]+", low) if len(w) > 2} - {"layer", "the", "omarchy"}
        pick = [ly for ly in usable if {t.rstrip("s") for t in ly.tokens} & words]
    if not pick:
        pick = [ly for ly in usable if ly.transient]
    if not pick:
        return None
    pref = _preferred_monitor(monitors, cursor)
    # transient overlays first (an open launcher beats the always-mapped bar), then the preferred monitor, then the
    # highest level, then the smallest surface (a popup inside a full-monitor shell)
    pick.sort(key=lambda ly: (not ly.transient, ly.monitor != pref, -ly.level, ly.rect.area))
    return pick[0]


def layer_described(layers: Sequence[Layer]) -> list[str]:
    """Short planner-context lines for the interactive layer surfaces that are mapped."""
    return [ly.describe() for ly in layers if ly.interactive]
