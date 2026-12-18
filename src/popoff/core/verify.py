"""Closed-loop outcome verification: which actions must visibly change something, and how to tell they did.

Every action PopOff emits falls in one *effect category* (by what kind of action it is, never by app or URL):

* ``ui``: input aimed at the focused app's own UI (clicks, drags, sliders, keys, scrolls, typed text). Verified
  by a before/after content signature of the target window (AT-SPI tree hash, or a 32x32 luma thumbnail for
  zero-AT-SPI windows) plus any Hyprland desktop event (a click that opened a new window / dialog).
* ``desktop``: OS / compositor helpers that should change the desktop (open a URL or file, launch an app, focus /
  move / resize a window, switch workspace / monitor / browser tab). Verified by an explicit post-condition when
  the helper knows one (the focused window is now X, the workspace is now N), by the detached launcher's exit
  status (a non-zero exit is a hard failure), and by Hyprland events (a window opened, closed, retitled, got
  focus or asked for attention) after the action.
* ``none``: read-only / non-visual actions (audio, mic, brightness, night light, media keys, clipboard, read tools,
  overlays, screenshots). Never verified on screen, so they can never trigger a false "nothing changed" replan.

Verification always runs *after* the input was emitted, so it never delays the action itself.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

EFFECT_UI = "ui"
EFFECT_DESKTOP = "desktop"
EFFECT_NONE = "none"

# Tier-0 helpers whose result is not (or not reliably) visible in a window: verifying them on screen would only
# ever produce false "no_change" replans.
NON_VISUAL_FAST = frozenset({
    "set_volume", "mute", "app_audio", "mic_mute", "audio_device", "audio_devices", "brightness", "nightlight",
    "media", "copy_text", "read_clipboard", "list_tabs", "qs_ipc", "screenshot", "screenrecord",
})
# Tier-0 helpers that should change the desktop (a window, a workspace, a tab, a page).
DESKTOP_FAST = frozenset({
    "open_url", "launch_app", "open_path", "switch_tab", "window_action", "focus_window", "focus_monitor",
    "workspace", "move_window",
})
# Detached launchers: success is "something showed up", and an early non-zero exit is a hard failure.
LAUNCH_FAST = frozenset({"open_url", "launch_app", "open_path"})

# Universal clipboard-copy chords: they never change what is on screen in any app. Compared as normalized key
# *sets* (modifier order and aliases never matter: "shift+ctrl+c" == "control+shift+c").
_NON_VISUAL_CHORDS = frozenset({frozenset({"ctrl", "c"}), frozenset({"ctrl", "shift", "c"}),
                                frozenset({"ctrl", "insert"})})
_KEY_ALIASES = {"control": "ctrl", "ctl": "ctrl", "lctrl": "ctrl", "rctrl": "ctrl", "leftctrl": "ctrl",
                "rightctrl": "ctrl", "ins": "insert", "lshift": "shift", "rshift": "shift", "leftshift": "shift",
                "rightshift": "shift"}
# Per-window events: they only prove *this* action did something when they come from the window it targeted (a
# background music player / chat / terminal retitling itself is not evidence of anything).
_WINDOW_SCOPED_EVENTS = frozenset({"windowtitle", "windowtitlev2", "urgent"})

# Hyprland socket2 events that are evidence the desktop reacted to an action. Layer-surface events (PopOff's own
# HUD, notifications) and cursor motion are deliberately absent.
DESKTOP_EVENTS = frozenset({
    "openwindow", "closewindow", "activewindow", "activewindowv2", "windowtitle", "windowtitlev2", "workspace",
    "workspacev2", "focusedmon", "focusedmonv2", "movewindow", "movewindowv2", "fullscreen", "changefloatingmode",
    "pin", "togglegroup", "moveintogroup", "moveoutofgroup", "activespecial", "activespecialv2", "urgent",
    "createworkspace", "createworkspacev2", "destroyworkspace", "destroyworkspacev2",
})

# Ops that never emit input or only draw PopOff's own overlay.
_NO_EFFECT_OPS = frozenset({"look", "wait", "wait_for", "ask", "point", "annotate", "checklist", "check",
                            "overlay_style", "clear_overlay", "hover"})
_UI_OPS = frozenset({"click", "right_click", "double_click", "triple_click", "middle_click", "drag", "slider",
                     "key", "scroll", "type"})


def fast_effect(name: str) -> str:
    if name in DESKTOP_FAST:
        return EFFECT_DESKTOP
    return EFFECT_NONE


def _norm_key(k: str) -> str:
    k = str(k).strip().lower()
    return _KEY_ALIASES.get(k, k)


def key_effect(chord: Iterable[str]) -> str:
    if frozenset(_norm_key(k) for k in chord) in _NON_VISUAL_CHORDS:
        return EFFECT_NONE
    return EFFECT_UI


def step_effect(step: Any) -> str:
    """Effect category of a planner ``Step`` (``op`` + ``fast`` / ``keys``)."""
    op = getattr(step, "op", "")
    if op == "fast":
        return fast_effect(getattr(step, "fast", ""))
    if op == "key":
        return key_effect(getattr(step, "keys", ()) or ())
    if op in _UI_OPS:
        return EFFECT_UI
    return EFFECT_NONE


def action_effect(action: Any) -> str:
    """Effect category of an engine ``Action``."""
    from .types import Activate, Click, Drag, FastPath, Key, Scroll, SetValue, TypeText
    if isinstance(action, FastPath):
        return fast_effect(action.name)
    if isinstance(action, Key):
        return key_effect(action.chord)
    if isinstance(action, (Click, Drag, Scroll, TypeText, Activate, SetValue)):
        return EFFECT_UI
    return EFFECT_NONE


def expects_visible_change(step: Any) -> bool:
    """True when a step that reports ``settle=no_change`` silently did nothing (and must be recovered from)."""
    return step_effect(step) != EFFECT_NONE and getattr(step, "op", "") not in _NO_EFFECT_OPS


def _addr(raw: str) -> str:
    a = raw.strip().lower()
    return a[2:] if a.startswith("0x") else a


def desktop_evidence(events: Iterable[Any], *, target: str | None = None,
                     kinds: Iterable[str] | None = None) -> list[str]:
    """Names of the desktop-change events in ``events`` (Hyprland ``HyprEvent`` objects).

    ``target``: the window the action was aimed at. Per-window events (retitle, urgency) of *other* windows are
    background noise, not evidence. ``kinds``: only these event names count (a helper that itself emits some events
    before its real effect, e.g. a launcher that first focuses a monitor)."""
    allowed = DESKTOP_EVENTS if kinds is None else DESKTOP_EVENTS & frozenset(kinds)
    tgt = _addr(target) if target else ""
    out: list[str] = []
    for e in events:
        name = getattr(e, "name", "")
        if name not in allowed:
            continue
        if tgt and name in _WINDOW_SCOPED_EVENTS:
            if _addr(str(getattr(e, "data", "")).split(",", 1)[0]) != tgt:
                continue
        out.append(name)
    return out


def layout_snapshot(clients: Iterable[Any]) -> tuple[Any, ...]:
    """Geometry / layout state of every window (position, size, workspace, monitor, floating, fullscreen): a window
    helper that resizes, centers, swaps, splits or moves windows without any socket2 event shows up as a diff."""
    snap = []
    for c in clients:
        r = getattr(c, "rect", None)
        rect = (r.x, r.y, r.w, r.h) if r is not None and hasattr(r, "w") else tuple(r or ())
        fs_mode = int(getattr(c, "fullscreen_mode", 0) or (2 if getattr(c, "fullscreen", False) else 0))
        snap.append((getattr(c, "address", ""), rect, str(getattr(c, "workspace", "")),
                     getattr(c, "monitor", None), bool(getattr(c, "floating", False)),
                     fs_mode))
    return tuple(sorted(snap, key=lambda s: str(s[0])))
