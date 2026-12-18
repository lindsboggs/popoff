"""Tier 0: direct OS/app IPC fast paths (no perception, no model).

Categorically prefers native Hyprland/Omarchy/Chrome interfaces:
- Hyprland: focus_window, focus_monitor, workspace, move_window, window_action (fullscreen/maximize/float/split/close)
- Hyprland (P4.2): window_action also resize / swap / pin / group / special workspace / center / directional focus+move
- Omarchy / Linux: launch_app (.desktop entries + optional target monitor), copy_text, open_url, set_volume, mute, qs_ipc
  (``qs ipc -p /usr/share/omarchy/shell``), media + nightlight (Omarchy bar Quickshell IPC), open_path (``xdg-open``),
  mic_mute (``wpctl`` default source), audio_devices / audio_device (``pactl`` sinks/sources), brightness
  (``omarchy-brightness-display`` / ``brightnessctl``), screenshot / screenrecord (Omarchy capture commands)
- Chrome: switch_tab, list_tabs via the local chrome-control Streamable HTTP bridge (127.0.0.1:8793/mcp)

``match(text)`` is a deterministic regex router; anything it doesn't claim (and destructive actions like ``close``)
falls through to VoiceBrain / Tier 1/2.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..brain.fastlane import (MAX_DIRECT_TIER0_WORDS, has_multi_clause_or_chatter, is_destructive_utterance,
                              strip_fast_prefix)
from ..core.session import Session
from ..core.types import FastPath
from ..core.verify import layout_snapshot
from ..hypr.geometry import resolve_monitor
from ..hypr.ipc import HyprIPC, lua_str
from .apps import (DesktopApp, matches_client_class, matching_clients, resolve_client, resolve_desktop_app,
                   scan_desktop_apps, terminal_argv)
from .audio import _APP_AUDIO_ALIASES, set_app_audio
from .chrome import ChromeBridge, match_tab


STDERR_HEAD_BYTES = 2048


class StderrDrain:
    """One background thread that drains the stderr pipes of every detached launcher PopOff started.

    A launcher (``xdg-open``, an app's ``Exec``) may become a long-lived GUI process (a browser that logs forever).
    Its stderr is a pipe that this thread keeps reading until EOF (the process and all its children exited), keeping
    only the first ``STDERR_HEAD_BYTES`` for failure messages and discarding the rest: the child never blocks on a
    full pipe, never gets SIGPIPE, nothing grows on disk, and PopOff's read end closes by itself at EOF."""

    _inst: StderrDrain | None = None
    _inst_lock = threading.Lock()

    def __init__(self) -> None:
        import selectors
        self._sel = selectors.DefaultSelector()
        self._lock = threading.Lock()
        self._heads: dict[int, bytearray] = {}
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)  # a full wake-up pipe already means "wake up": never block on it
        self._sel.register(self._wake_r, selectors.EVENT_READ, None)
        threading.Thread(target=self._loop, name="popoff-stderr-drain", daemon=True).start()

    @classmethod
    def shared(cls) -> StderrDrain:
        with cls._inst_lock:
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst

    def add(self, fd: int) -> bytearray:
        """Start draining ``fd`` (PopOff owns it from now on; it is closed at EOF). Returns its live head buffer."""
        import selectors
        os.set_blocking(fd, False)
        head = bytearray()
        with self._lock:
            self._heads[fd] = head
            self._sel.register(fd, selectors.EVENT_READ, head)
        with contextlib.suppress(OSError):
            os.write(self._wake_w, b"x")
        return head

    @property
    def open_fds(self) -> int:
        with self._lock:
            return len(self._heads)

    def _loop(self) -> None:
        while True:
            for key, _ in self._sel.select():
                if key.data is None:  # wake-up: a new fd was registered
                    with contextlib.suppress(OSError):
                        os.read(self._wake_r, 4096)
                    continue
                fd, head = key.fd, key.data
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if chunk:
                    room = STDERR_HEAD_BYTES - len(head)
                    if room > 0:
                        head.extend(chunk[:room])
                    continue
                with self._lock:  # EOF: every holder of the write end exited
                    self._heads.pop(fd, None)
                    with contextlib.suppress(OSError, ValueError, KeyError):
                        self._sel.unregister(fd)
                with contextlib.suppress(OSError):
                    os.close(fd)


@dataclass
class Spawned:
    """A detached launcher (``xdg-open`` / an app's ``Exec``) PopOff started: never waited on, but its early exit
    status and the head of its stderr (drained by ``StderrDrain``) are checked by post-action verification."""

    name: str
    proc: Any
    err: bytearray | None = None  # live head of the child's stderr (filled by the drain thread)

    def poll(self) -> int | None:
        fn = getattr(self.proc, "poll", None)
        if not callable(fn):
            return None
        try:
            return fn()
        except Exception:  # noqa: BLE001 - an unpollable handle is treated as still running
            return None

    def stderr_head(self, limit: int = 200) -> str:
        if not self.err:
            return ""
        return " ".join(bytes(self.err).decode(errors="replace").split())[:limit]

    def close(self) -> None:
        """Verification is done with this launcher: drop PopOff's references (the drain thread keeps draining its
        pipe until the child exits, so a long-lived GUI child is never left writing into a closed pipe)."""
        self.err = None
        self.proc = None


@dataclass
class FastPathResult:
    ok: bool
    detail: str
    ms: float
    # Post-action verification inputs: detached launchers started by this run, and a post-condition the handler
    # knows (``{"active": addr}``, ``{"workspace": "3"}``, ``{"gone": addr}``, ``{"title_contains": "..."}``...).
    spawned: list[Spawned] = field(default_factory=list)
    expect: dict[str, Any] = field(default_factory=dict)
    what: str = ""  # human phrase of the attempted effect ("open chrome://extensions") for failure messages


Handler = Callable[[dict[str, Any]], str]

# A bare "name.ext" is a URL only with an explicit scheme/www. or a web TLD: "open meeting-notes.md" is a file in the
# focused app (.md/.pdf/.zip/... are also real ccTLDs), and must fall through to Tier 1.
WEB_TLDS = ("com", "org", "net", "io", "dev", "app", "ai", "gov", "edu", "co", "us", "uk", "ca", "de", "fr", "tv",
            "me", "gg", "info", "xyz", "news", "wiki", "blog", "site", "tech", "cloud")
_URL = re.compile(r"\b(?:open|go to|visit|navigate to)\s+((?:https?://\S+)|(?:www\.[\w.-]+\.[a-z]{2,}(?:/\S*)?)|"
                  r"(?:[\w-]+(?:\.[\w-]+)*\.(?:" + "|".join(WEB_TLDS) + r"))(?:/\S*)?)(?=$|[\s,.!?])", re.I)
# System-wide PC volume / mute patterns (strictly anchored; NEVER match tab/stream/video/app audio requests)
_NON_SYSTEM_AUDIO_HINT = re.compile(
    r"\b(tab|tabs|stream|streams|video|videos|player|site|page|chrome|chromium|browser|"
    r"twitch|youtube|spotify|discord|firefox|mpv|vlc|obs|steam|game|song|track|music|podcast|clip|window|app)\b",
    re.I,
)
_SYS_SCOPE = r"(?:(?:system|pc|computer|master|desktop|overall)\s+)"
_VOL = re.compile(
    r"^\s*(?:please\s+)?(?:set\s+)?(?:the\s+)?" + _SYS_SCOPE + r"?volume\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?\s*[.!?]*$",
    re.I,
)
_VOL_STEP_1 = re.compile(
    r"^(?:turn\s+)?(?:the\s+)?" + _SYS_SCOPE + r"?volume\s+(up|down)(?:\s+(?:by\s+)?(\d{1,3})\s*(?:%|percent)?)?$",
    re.I,
)
_VOL_STEP_2 = re.compile(
    r"^turn\s+(up|down)\s+(?:the\s+)?" + _SYS_SCOPE + r"?volume(?:\s+(?:by\s+)?(\d{1,3})\s*(?:%|percent)?)?$",
    re.I,
)
_MUTE = re.compile(
    r"^\s*(un)?mute(?:\s+(?:the\s+|my\s+)?" + _SYS_SCOPE + r"?(?:audio|sound|volume|system|pc|computer))?\s*[.!?]*$",
    re.I,
)

# Per-app PipeWire audio (Discord, Spotify, Chrome, Firefox, etc.)
_APP_MUTE = re.compile(r"^(un)?mute\s+(?:the\s+)?([\w .'-]+?)$", re.I)
_APP_VOL_SET = re.compile(
    r"^(?:set\s+)?(?:the\s+)?(?:volume\s+(?:on|for|in|of)\s+(?:the\s+)?([\w .'-]+?)|([\w .'-]+?)\s+volume)\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?$",
    re.I,
)
_APP_VOL_STEP_1 = re.compile(
    r"^turn\s+(up|down)\s+(?:the\s+)?(?:volume\s+(?:on|for|in|of)\s+)?(?:the\s+)?([\w .'-]+?)(?:\s+(?:by\s+)?(\d{1,3})\s*(?:%|percent)?)?$",
    re.I,
)
_APP_VOL_STEP_2 = re.compile(
    r"^(?:turn\s+)?(?:the\s+)?volume\s+(up|down)(?:\s+(?:by\s+)?(\d{1,3})\s*(?:%|percent)?)?\s+(?:on|for|in|of)\s+(?:the\s+)?([\w .'-]+?)$",
    re.I,
)
_DEFAULT_VOL_STEP = 10
_WS = re.compile(r"\b(?:go to|switch to|show)\s+workspace\s+(\d+)\b", re.I)
_COPY = re.compile(r"^\s*copy\s+[\"“](.+)[\"”]\s*(?:to (?:the )?clipboard)?\s*$", re.I)

# Chrome tabs (must run before _FOCUS so "switch to the GitHub tab" never matches focus_window)
_TAB_NAMED = re.compile(
    r"\b(?:switch to|go to|open|focus|show)\s+(?:the\s+)?([\w .'-]+?)\s+tab(?:\s+(?:in|on)\s+(?:google\s+)?chrome)?\s*[.!?]*$",
    re.I,
)
_TAB_NUM = re.compile(
    r"\b(?:switch to|go to|open|focus|show)\s+tab\s+(\d+|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|next|previous|prev)"
    r"(?:\s+(?:in|on)\s+(?:google\s+)?chrome)?\s*[.!?]*$",
    re.I,
)
# A tab *name* is a short title-like noun phrase. Relational / deictic / possessive words mean the words describe
# something done on or with a tab, not which tab to switch to ("open Chrome settings on my current tab", "open a new
# tab", "go to the tab for my bank"): those never claim the switch_tab fast lane; the planner reads them.
_TAB_QUERY_REJECT = frozenset({
    "on", "in", "at", "of", "with", "to", "for", "from", "into", "onto", "inside", "under", "about", "and", "then",
    "my", "your", "our", "current", "this", "that", "same", "active", "new", "another", "other", "a", "an",
})
MAX_TAB_QUERY_WORDS = 4


def plausible_tab_query(query: str) -> bool:
    """True when ``query`` (captured from "<verb> the <query> tab") reads as a tab's own title words."""
    words = re.findall(r"[\w'.-]+", query.lower())
    return 0 < len(words) <= MAX_TAB_QUERY_WORDS and not any(w in _TAB_QUERY_REJECT for w in words)


# Native Hyprland monitor & window controls
_FOCUS_MON = re.compile(
    r"^\s*(?:focus|switch to|go to)\s+(?:on\s+)?(?:the\s+)?([\w -]+?)\s*(?:monitor|screen|display)?\s*[.!?]*$",
    re.I,
)
_MOVE_WS = re.compile(
    r"\b(?:move|put|send)\s+(?:the\s+)?([\w .'-]+?)\s+(?:to|onto|on)\s+workspace\s+(\d+)\s*[.!?]*$",
    re.I,
)
_MOVE_MON = re.compile(
    r"\b(?:move|put|send)\s+(?:the\s+)?([\w .'-]+?)\s+(?:to|onto|on|over to)\s+(?:the\s+)?([\w -]+?)\s*[.!?]*$",
    re.I,
)
_LAUNCH_MON = re.compile(
    r"^\s*(?:open|launch|start)\s+(?:the\s+)?([\w .'-]+?)\s+(?:on|to|onto)\s+(?:the\s+)?([\w -]+?)\s*[.!?]*$",
    re.I,
)
_LAUNCH = re.compile(
    r"^\s*(?:launch|open)\s+(?:the\s+)?([\w .'-]+?)\s*[.!?]*$",
    re.I,
)
_WIN_FULLSCREEN = re.compile(
    r"^\s*(?P<tog>toggle\s+)?(?:make\s+(?:this|the\s+window)\s+)?(?P<act>full\s*screen|maximize|maximise)\s*[.!?]*$",
    re.I,
)
_WIN_FLOAT = re.compile(r"^\s*(?P<tog>toggle\s+)?(?P<act>float|unfloat)(?:\s+(?:this|the)\s+window)?\s*[.!?]*$", re.I)
_WIN_SPLIT = re.compile(r"^\s*(?:toggle\s+)?split(?:\s+(?:this|the)\s+window|\s+direction)?\s*[.!?]*$", re.I)
_FOCUS = re.compile(r"\b(?:focus|switch to|bring up)\s+(?:the\s+)?([\w .-]+?)\s*(?:window)?\s*[.!?]*$", re.I)

_ACTIVE_WORDS = frozenset({"this", "this window", "current", "current window", "active", "active window", "it", "window"})

# ── P4.1 / P4.2 native OS controls (strictly anchored: the whole cleaned utterance) ──
OMARCHY_SHELL = "/usr/share/omarchy/shell"  # Omarchy's Quickshell config: `qs ipc` needs `-p` to find its targets
_MEDIA_NOUN = r"(?:\s+(?:the\s+|my\s+)?(?:music|media|song|track|playback|video|audio|player|podcast))?"
_O_MEDIA = (
    (re.compile(r"^(?:play\s*/?\s*pause|toggle\s+(?:the\s+)?(?:play(?:back)?|music|media))$", re.I), "play_pause"),
    (re.compile(r"^play" + _MEDIA_NOUN + r"$|^resume" + _MEDIA_NOUN.removesuffix("?") + r"$", re.I), "play"),
    (re.compile(r"^pause" + _MEDIA_NOUN + r"$", re.I), "pause"),
    (re.compile(r"^(?:(?:play\s+)?(?:the\s+)?next|skip(?:\s+(?:this|the))?)\s+(?:song|track)$|^skip\s+(?:to\s+the\s+)?next"
                r"\s+(?:song|track)$", re.I), "next"),
    (re.compile(r"^(?:(?:play\s+)?(?:the\s+)?(?:previous|last)\s+(?:song|track)|go\s+back\s+a\s+(?:song|track))$", re.I),
     "previous"),
)
_O_NIGHT = re.compile(
    r"^(?:(?:turn|switch)\s+(?P<a>on|off)\s+(?:the\s+)?night\s*light|(?:turn|switch)\s+(?:the\s+)?night\s*light\s+"
    r"(?P<b>on|off)|night\s*light\s+(?P<c>on|off)|(?P<d>enable|disable)\s+(?:the\s+)?night\s*light|"
    r"(?P<t>toggle\s+(?:the\s+)?night\s*light|night\s*light))$", re.I)
_O_MIC = re.compile(
    r"^(?:(?P<un>un)?mute\s+(?:my|the)\s+(?:mic|microphone)|(?:turn|switch)\s+(?P<onoff>on|off)\s+(?:my|the)\s+"
    r"(?:mic|microphone)|(?:turn|switch)\s+(?:my|the)\s+(?:mic|microphone)\s+(?P<onoff2>on|off)|"
    r"(?P<tog>toggle\s+(?:my\s+|the\s+)?(?:mic|microphone)(?:\s+mute)?))$", re.I)
_O_BRIGHT_SET = re.compile(r"^(?:set\s+)?(?:the\s+)?(?:screen\s+|display\s+|monitor\s+)?brightness\s+(?:to\s+)?"
                           r"(\d{1,3})\s*(?:%|percent)?$", re.I)
_O_BRIGHT_STEP = re.compile(
    r"^(?:(?:turn\s+)?(?:the\s+)?(?:screen\s+)?brightness\s+(?P<d1>up|down)|turn\s+(?P<d2>up|down)\s+(?:the\s+)?"
    r"(?:screen\s+)?brightness)(?:\s+(?:by\s+)?(?P<n>\d{1,3})\s*(?:%|percent)?)?$|"
    r"^(?:make\s+(?:the\s+)?screen\s+)?(?P<w>brighter|dimmer|darker)$|^dim\s+(?:the\s+)?screen$", re.I)
_O_SHOT = re.compile(r"^(?:take|grab|capture)\s+(?:a\s+)?(?P<m1>full\s*screen\s+|region\s+|window\s+)?screen\s*shot"
                     r"(?:\s+of\s+(?:the\s+|a\s+|this\s+)?(?:whole\s+)?(?P<m2>screen|region|window|area|desktop))?$|"
                     r"^screen\s*shot(?:\s+(?:the\s+|a\s+)?(?P<m3>screen|region|window))?$", re.I)
_O_REC = re.compile(r"^(?:(?P<a>start|stop)\s+(?:the\s+)?(?:screen\s*)?recording(?:\s+(?:the|my)\s+screen)?|"
                    r"(?P<b>record)\s+(?:my|the)\s+screen|(?P<t>toggle)\s+(?:the\s+)?screen\s*record(?:ing|er)?)$", re.I)
_XDG_DIRS = {"downloads": "~/Downloads", "download": "~/Downloads", "documents": "~/Documents", "pictures": "~/Pictures",
             "photos": "~/Pictures", "videos": "~/Videos", "music": "~/Music", "desktop": "~/Desktop", "home": "~"}
_O_OPEN_PATH = re.compile(r"^open\s+(?:the\s+(?:file|folder|directory)\s+)?(?P<p>~(?:/\S*)?|/\S+)$|"
                          r"^open\s+(?:my\s+|the\s+)?(?P<x>downloads?|documents|pictures|photos|videos|music|desktop|home)"
                          r"(?:\s+(?:folder|directory))?$", re.I)
_DIR_WORD = {"left": "left", "right": "right", "up": "up", "down": "down", "above": "up", "below": "down",
             "l": "left", "r": "right", "u": "up", "d": "down"}
_THIS_WIN = r"(?:(?:(?:this|the|current|active)\s+)?window|it|this)"
_O_RESIZE = re.compile(r"^(?:make\s+)?" + _THIS_WIN + r"\s+(?:a\s+(?:bit|little)\s+|much\s+)?"
                       r"(?P<d>wider|narrower|taller|shorter)$|^(?P<v>widen|narrow)\s+" + _THIS_WIN + r"$", re.I)
_O_PIN = re.compile(r"^(?P<un>un)?pin\s+" + _THIS_WIN + r"(?:\s+on\s+top)?$|^keep\s+" + _THIS_WIN + r"\s+on\s+top$", re.I)
_O_CENTER = re.compile(r"^cent(?:er|re)\s+" + _THIS_WIN + r"$", re.I)
_O_SWAP = re.compile(r"^swap\s+(?:" + _THIS_WIN + r"\s+)?(?:with\s+the\s+(?:one|window)\s+)?(?:to\s+the\s+|on\s+the\s+)?"
                     r"(?P<d>left|right|up|down|above|below)$", re.I)
_O_FOCUS_DIR = re.compile(r"^(?:focus|go\s+to|switch\s+to)\s+(?:the\s+)?(?:(?:window|pane)\s+(?:on\s+the\s+|to\s+the\s+)?"
                          r"(?P<d>left|right|up|down|above|below)|(?P<d2>left|right)\s+(?:window|pane))$", re.I)
_O_MOVE_DIR = re.compile(r"^move\s+" + _THIS_WIN + r"\s+(?:to\s+the\s+)?(?P<d>left|right|up|down)$", re.I)
_O_GROUP = re.compile(r"^(?:(?:toggle|make|create)\s+(?:a\s+)?(?:window\s+)?group|(?:un)?group\s+" + _THIS_WIN + r"|"
                      r"group\s+(?:the\s+)?windows)$", re.I)
_O_GROUP_NEXT = re.compile(r"^(?P<d>next|previous)\s+(?:window|tab)\s+in\s+(?:the\s+)?group$", re.I)
_O_SPECIAL = re.compile(r"^(?:toggle|show|hide|open)\s+(?:the\s+|my\s+)?(?:scratch\s*pad|special\s+workspace)$", re.I)
_O_MOVE_SPECIAL = re.compile(r"^(?:move|send|put)\s+" + _THIS_WIN + r"\s+(?:to|in|into)\s+(?:the\s+|my\s+)?scratch\s*pad$",
                             re.I)
RESIZE_STEP_PX = 100

# Strictly start-and-end anchored patterns for the Direct Tier 0 fast-lane (zero false positives on side chatter).
_D_URL = re.compile(
    r"^(?:open|go to|visit|navigate to)\s+((?:https?://\S+)|(?:www\.[\w.-]+\.[a-z]{2,}(?:/\S*)?)|"
    r"(?:[\w-]+(?:\.[\w-]+)*\.(?:" + "|".join(WEB_TLDS) + r"))(?:/\S*)?)$",
    re.I,
)
_D_VOL = re.compile(
    r"^(?:set\s+)?(?:the\s+)?" + _SYS_SCOPE + r"?volume\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?$",
    re.I,
)
_D_WS = re.compile(r"^(?:go to|switch to|show)\s+workspace\s+(\d+)$", re.I)
_D_TAB_ORD = (
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|next|previous|prev"
)
_D_TAB_NUM = re.compile(
    r"^(?:switch to|go to|open|focus|show)\s+(?:the\s+)?(?:tab\s+(\d+|" + _D_TAB_ORD + r")|"
    r"(" + _D_TAB_ORD + r")\s+tab)(?:\s+(?:in|on)\s+(?:google\s+)?chrome)?$",
    re.I,
)
_D_TAB_NAMED = re.compile(
    r"^(?:switch to|go to|open|focus|show)\s+(?:the\s+)?([\w .'-]+?)\s+tab(?:\s+(?:in|on)\s+(?:google\s+)?chrome)?$",
    re.I,
)
_D_MOVE_WS = re.compile(
    r"^(?:move|put)\s+(?:the\s+)?([\w .'-]+?)\s+(?:to|onto|on)\s+workspace\s+(\d+)$",
    re.I,
)
_D_MOVE_MON = re.compile(
    r"^(?:move|put)\s+(?:the\s+)?([\w .'-]+?)\s+(?:to|onto|on|over to)\s+(?:the\s+)?([\w -]+?)$",
    re.I,
)
_D_FOCUS = re.compile(r"^(?:focus|switch to|go to|bring up)\s+(?:the\s+)?([\w .-]+?)\s*(?:window)?$", re.I)
_EXPLICIT_CHROME = re.compile(r"\b(?:google\s+)?(?:chrome|chromium|browser)\b", re.I)
_GENERIC_UI_NOUNS = frozenset({
    "settings", "preferences", "menu", "tab", "window", "link", "file", "page", "dialog",
    "sidebar", "panel", "drawer", "search", "inbox", "profile", "account", "help", "home",
    "notifications", "console", "network", "elements", "sources", "drafts", "sent", "spam",
    "trash", "archive", "starred", "billing", "security", "dashboard", "feed", "messages",
    "threads", "channels", "downloads", "history", "bookmarks", "extensions", "general", "overview",
})
_IN_APP_TAB_NAMES = frozenset({
    "console", "network", "elements", "sources", "application", "performance", "memory", "lighthouse",
    "inspector", "debugger", "storage", "security", "settings", "general", "account", "profile",
    "overview", "files", "commits", "checks", "issues", "pull requests", "actions", "terminal",
    "output", "problems", "debug console",
})


# Handlers that act through host-global singletons a private XDG_RUNTIME_DIR does NOT isolate: xdg-open reaches the
# user's running browser via its profile SingletonSocket in /tmp; wpctl/pactl/qs reach the user's PipeWire/Quickshell;
# launch_app can launch host singletons (Chrome) or spawn live desktop apps; switch_tab/list_tabs drive Chrome.
# read_clipboard sends whatever the selection holds to a model: only where the session is allowed to reach out.
EXTERNAL = frozenset({
    "open_url", "set_volume", "mute", "qs_ipc", "launch_app", "switch_tab", "list_tabs", "app_audio",
    "read_clipboard", "media", "nightlight", "open_path", "mic_mute", "audio_devices", "audio_device", "brightness",
    "screenshot", "screenrecord",
})


class ExternalRefused(RuntimeError):
    pass


class Tier0Router:
    def __init__(self, session: Session, ipc: HyprIPC, allow_external: bool | None = None,
                 chrome: ChromeBridge | None = None,
                 desktop_dirs: Sequence[Path] | None = None) -> None:
        self.session = session
        self.ipc = ipc
        self.allow_external = session.is_host if allow_external is None else allow_external
        self.chrome = chrome or ChromeBridge()
        self._desktop_dirs = desktop_dirs
        self._apps_cache: list[DesktopApp] | None = None
        self.qs_config = OMARCHY_SHELL if os.path.isdir(OMARCHY_SHELL) else ""
        self.which: Callable[[str], str | None] = shutil.which
        self._tls = threading.local()  # per-run spawned launchers / post-condition (runs happen in worker threads)
        self.handlers: dict[str, Handler] = {
            "open_url": self._open_url,
            "set_volume": self._set_volume,
            "mute": self._mute,
            "workspace": self._workspace,
            "copy_text": self._copy_text,
            "focus_window": self._focus_window,
            "focus_monitor": self._focus_monitor,
            "move_window": self._move_window,
            "launch_app": self._launch_app,
            "window_action": self._window_action,
            "switch_tab": self._switch_tab,
            "list_tabs": self._list_tabs,
            "read_clipboard": self._read_clipboard,
            "app_audio": self._app_audio,
            "qs_ipc": self._qs_ipc,
            "media": self._media,
            "nightlight": self._nightlight,
            "open_path": self._open_path,
            "mic_mute": self._mic_mute,
            "audio_devices": self._audio_devices,
            "audio_device": self._audio_device,
            "brightness": self._brightness,
            "screenshot": self._screenshot,
            "screenrecord": self._screenrecord,
        }

    def _apps(self) -> list[DesktopApp]:
        if self._apps_cache is None:
            self._apps_cache = scan_desktop_apps(self._desktop_dirs)
        return self._apps_cache

    def _safe_monitors(self) -> list[Any]:
        if self.ipc is None:
            return []
        try:
            return self.ipc.monitors()
        except Exception:  # noqa: BLE001
            return []

    def _safe_clients(self) -> list[Any]:
        if self.ipc is None:
            return []
        try:
            return self.ipc.clients()
        except Exception:  # noqa: BLE001
            return []

    def _safe_active_client(self) -> Any:
        if self.ipc is None:
            return None
        try:
            return self.ipc.active_client()
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _is_personal_chrome_cls(cls: str) -> bool:
        c = cls.lower()
        if "debug" in c:
            return False
        return "chrome" in c or "chromium" in c

    def _active_is_chrome(self) -> bool:
        act = self._safe_active_client()
        if act is None:
            return False
        return self._is_personal_chrome_cls(act.cls)

    def _is_known_audio_app(self, name: str) -> bool:
        low = " ".join(name.strip().lower().split())
        if not low or _NON_SYSTEM_AUDIO_HINT.search(low) and low not in _APP_AUDIO_ALIASES:
            return False
        if low in _APP_AUDIO_ALIASES:
            return True
        apps = self._apps()
        c = resolve_client(low, self._safe_clients(), apps=apps)
        return c is not None and matches_client_class(low, c, apps=apps)

    def _match_audio_fast(self, body: str, epoch: int) -> FastPath | None:
        """Match system master audio or per-app PipeWire audio (strictly separated; tab/stream/video fall through to UI)."""
        # 1. System master volume / mute (ONLY when no app/tab/stream/video qualifier is present)
        if not _NON_SYSTEM_AUDIO_HINT.search(body):
            if m := _D_VOL.match(body):
                return FastPath("set_volume", {"percent": min(150, int(m.group(1)))}, epoch)
            if m := _VOL_STEP_1.match(body):
                step = max(1, min(100, int(m.group(2)))) if m.group(2) else _DEFAULT_VOL_STEP
                return FastPath("set_volume", {"delta": step if m.group(1).lower() == "up" else -step}, epoch)
            if m := _VOL_STEP_2.match(body):
                step = max(1, min(100, int(m.group(2)))) if m.group(2) else _DEFAULT_VOL_STEP
                return FastPath("set_volume", {"delta": step if m.group(1).lower() == "up" else -step}, epoch)
            if m := _MUTE.match(body):
                return FastPath("mute", {"mute": m.group(1) is None}, epoch)

        # 2. Per-app PipeWire audio (only for confirmed desktop/audio apps, never browser tab/site names)
        if m := _APP_MUTE.match(body):
            app_q = m.group(2).strip()
            if self._is_known_audio_app(app_q):
                return FastPath("app_audio", {"app": app_q, "mute": m.group(1) is None}, epoch)
        if m := _APP_VOL_SET.match(body):
            app_q = (m.group(1) or m.group(2) or "").strip()
            if self._is_known_audio_app(app_q):
                return FastPath("app_audio", {"app": app_q, "percent": min(150, int(m.group(3)))}, epoch)
        if m := _APP_VOL_STEP_1.match(body):
            app_q = m.group(2).strip()
            if self._is_known_audio_app(app_q):
                step = max(1, min(100, int(m.group(3)))) if m.group(3) else _DEFAULT_VOL_STEP
                return FastPath("app_audio", {"app": app_q, "delta": step if m.group(1).lower() == "up" else -step}, epoch)
        if m := _APP_VOL_STEP_2.match(body):
            app_q = m.group(3).strip()
            if self._is_known_audio_app(app_q):
                step = max(1, min(100, int(m.group(2)))) if m.group(2) else _DEFAULT_VOL_STEP
                return FastPath("app_audio", {"app": app_q, "delta": step if m.group(1).lower() == "up" else -step}, epoch)

        return None

    def match_os(self, body: str, epoch: int) -> FastPath | None:
        """P4.1/P4.2 OS controls on a cleaned single-clause utterance (media, night light, mic, brightness, capture,
        local paths, and the extra Hyprland window controls)."""
        for rx, action in _O_MEDIA:
            if rx.match(body):
                return FastPath("media", {"action": action}, epoch)
        if m := _O_NIGHT.match(body):
            word = (m.group("a") or m.group("b") or m.group("c") or "").lower()
            if m.group("d"):
                word = "on" if m.group("d").lower() == "enable" else "off"
            return FastPath("nightlight", {"state": word or "toggle"}, epoch)
        if m := _O_MIC.match(body):
            if m.group("tog"):
                return FastPath("mic_mute", {"mute": "toggle"}, epoch)
            onoff = (m.group("onoff") or m.group("onoff2") or "").lower()
            mute = (onoff == "off") if onoff else m.group("un") is None
            return FastPath("mic_mute", {"mute": mute}, epoch)
        if m := _O_BRIGHT_SET.match(body):
            return FastPath("brightness", {"percent": max(1, min(100, int(m.group(1))))}, epoch)
        if m := _O_BRIGHT_STEP.match(body):
            w = (m.group("w") or "").lower()
            if w or body.lower().startswith("dim"):
                return FastPath("brightness", {"delta": 10 if w == "brighter" else -10}, epoch)
            n = max(1, min(100, int(m.group("n")))) if m.group("n") else 10
            up = (m.group("d1") or m.group("d2") or "").lower() == "up"
            return FastPath("brightness", {"delta": n if up else -n}, epoch)
        if m := _O_SHOT.match(body):
            raw = (m.group("m1") or m.group("m2") or m.group("m3") or "").strip().lower().replace(" ", "")
            mode = {"region": "region", "area": "region", "window": "windows"}.get(raw, "fullscreen")
            return FastPath("screenshot", {"mode": mode}, epoch)
        if m := _O_REC.match(body):
            act = "toggle" if m.group("t") else ("start" if m.group("b") else m.group("a").lower())
            return FastPath("screenrecord", {"action": act}, epoch)
        if m := _O_OPEN_PATH.match(body):
            path = m.group("p") or _XDG_DIRS[m.group("x").lower()]
            return FastPath("open_path", {"path": path}, epoch)
        if m := _O_RESIZE.match(body):
            d = (m.group("d") or {"widen": "wider", "narrow": "narrower"}[m.group("v").lower()]).lower()
            return FastPath("window_action", {"action": "resize", "direction": d}, epoch)
        if m := _O_PIN.match(body):
            return FastPath("window_action", {"action": "unpin" if m.group("un") else "pin"}, epoch)
        if _O_CENTER.match(body):
            return FastPath("window_action", {"action": "center"}, epoch)
        if m := _O_SWAP.match(body):
            return FastPath("window_action", {"action": "swap", "direction": _DIR_WORD[m.group("d").lower()]}, epoch)
        if m := _O_MOVE_DIR.match(body):
            return FastPath("window_action", {"action": "move", "direction": _DIR_WORD[m.group("d").lower()]}, epoch)
        if m := _O_FOCUS_DIR.match(body):
            d = (m.group("d") or m.group("d2")).lower()
            return FastPath("window_action", {"action": "focus", "direction": _DIR_WORD[d]}, epoch)
        if _O_GROUP.match(body):
            return FastPath("window_action", {"action": "group"}, epoch)
        if m := _O_GROUP_NEXT.match(body):
            return FastPath("window_action", {"action": "group_next" if m.group("d").lower() == "next" else "group_prev"},
                            epoch)
        if _O_SPECIAL.match(body):
            return FastPath("window_action", {"action": "special"}, epoch)
        if _O_MOVE_SPECIAL.match(body):
            return FastPath("window_action", {"action": "move_special"}, epoch)
        return None

    def match(self, text: str, epoch: int) -> FastPath | None:
        t = text.strip()
        clean_os = re.sub(r"^(?:please\s+)", "", t.rstrip(".!?").strip(), flags=re.I)
        if (fp_os := self.match_os(clean_os, epoch)) is not None:
            return fp_os
        if m := _URL.search(t):
            url = m.group(1)
            return FastPath("open_url", {"url": url if "://" in url else f"https://{url}"}, epoch)
        clean_audio = re.sub(r"^(?:please\s+)", "", t.rstrip(".!?").strip(), flags=re.I)
        if (fp_audio := self._match_audio_fast(clean_audio, epoch)) is not None:
            return fp_audio
        if not _NON_SYSTEM_AUDIO_HINT.search(t):
            if m := _VOL.match(t):
                return FastPath("set_volume", {"percent": min(150, int(m.group(1)))}, epoch)
            if m := _MUTE.match(t):
                return FastPath("mute", {"mute": m.group(1) is None}, epoch)
        if m := _WS.search(t):
            return FastPath("workspace", {"id": int(m.group(1))}, epoch)
        if m := _COPY.match(t):
            return FastPath("copy_text", {"text": m.group(1)}, epoch)
        if (m := _TAB_NAMED.search(t)) and plausible_tab_query(m.group(1)):
            return FastPath("switch_tab", {"query": m.group(1).strip()}, epoch)
        if m := _TAB_NUM.search(t):
            raw = m.group(1).strip()
            args: dict[str, Any] = {"index": int(raw)} if raw.isdigit() else {"query": raw}
            return FastPath("switch_tab", args, epoch)
        if m := _MOVE_WS.search(t):
            who = m.group(1).strip()
            args = {"workspace": int(m.group(2))}
            if who.lower() not in _ACTIVE_WORDS:
                args["app"] = who
            return FastPath("move_window", args, epoch)
        if m := _MOVE_MON.search(t):
            who, mon_q = m.group(1).strip(), m.group(2).strip()
            mons = self._safe_monitors()
            if mons and resolve_monitor(mon_q, mons) is not None:
                args = {"monitor": mon_q}
                if who.lower() not in _ACTIVE_WORDS:
                    args["app"] = who
                return FastPath("move_window", args, epoch)
        if m := _LAUNCH_MON.search(t):
            app_q, mon_q = m.group(1).strip(), m.group(2).strip()
            mons = self._safe_monitors()
            if (not mons or resolve_monitor(mon_q, mons) is not None) and \
                    resolve_desktop_app(app_q, apps=self._apps(), allow_path_fallback=False) is not None:
                return FastPath("launch_app", {"app": app_q, "monitor": mon_q}, epoch)
        if m := _WIN_FULLSCREEN.match(t):
            word = m.group("act").lower().replace(" ", "")
            args = {"action": "fullscreen" if word == "fullscreen" else "maximize"}
            if m.group("tog"):
                args["toggle"] = True
            return FastPath("window_action", args, epoch)
        if m := _WIN_FLOAT.match(t):
            act = "toggle_float" if m.group("tog") else m.group("act").lower()
            return FastPath("window_action", {"action": act}, epoch)
        if _WIN_SPLIT.match(t):
            return FastPath("window_action", {"action": "split"}, epoch)
        if m := _FOCUS_MON.match(t):
            mon_q = m.group(1).strip()
            # Only claim focus_monitor when the phrase actually refers to a monitor (or ends with monitor/screen/display)
            mons = self._safe_monitors()
            has_mon_word = bool(re.search(r"\b(monitor|screen|display|ultrawide|portrait|dp-?\d+|hdmi[\w-]*|headless-?\d+)\b", t, re.I))
            if has_mon_word and mons and resolve_monitor(mon_q, mons) is not None:
                return FastPath("focus_monitor", {"monitor": mon_q}, epoch)
        if m := _FOCUS.search(t):
            name = m.group(1).strip()
            c = resolve_client(name, self._safe_clients(), apps=self._apps())
            if c is not None:
                return FastPath("focus_window", {"address": c.address, "label": c.cls}, epoch)
        if m := _LAUNCH.match(t):
            app_q = m.group(1).strip()
            # Only claim bare "open <app>" if it matches an installed .desktop app (never "open meeting-notes.md"
            # or "open the reply button")
            if "." not in app_q and len(app_q.split()) <= 2 and \
                    resolve_desktop_app(app_q, apps=self._apps(), allow_path_fallback=False) is not None:
                return FastPath("launch_app", {"app": app_q}, epoch)
        return None

    def match_direct(self, text: str, epoch: int) -> FastPath | None:
        """Strictly-anchored single-clause matcher for VoiceBrain's Direct Tier 0 fast-lane.

        Rejects conversational/side-chatter sentences, multi-clause utterances, questions, and any
        destructive/close/power phrases, and verifies window/monitor/app resolution before claiming.
        """
        body = strip_fast_prefix(text)
        if body is None:
            return None
        if has_multi_clause_or_chatter(body) or is_destructive_utterance(body):
            return None
        if m := _D_URL.match(body):
            url = m.group(1)
            return FastPath("open_url", {"url": url if "://" in url else f"https://{url}"}, epoch)
        if len(body.split()) > MAX_DIRECT_TIER0_WORDS:
            return None
        if (fp_os := self.match_os(body, epoch)) is not None:
            return fp_os
        if (fp_audio := self._match_audio_fast(body, epoch)) is not None:
            return fp_audio
        if m := _D_WS.match(body):
            return FastPath("workspace", {"id": int(m.group(1))}, epoch)
        if m := _D_TAB_NUM.match(body):
            if _EXPLICIT_CHROME.search(body) or self._active_is_chrome():
                raw = (m.group(1) or m.group(2) or "").strip()
                args: dict[str, Any] = {"index": int(raw)} if raw.isdigit() else {"query": raw}
                return FastPath("switch_tab", args, epoch)
            return None
        if (m := _D_TAB_NAMED.match(body)) and plausible_tab_query(m.group(1)):
            explicit = bool(_EXPLICIT_CHROME.search(body))
            q = m.group(1).strip()
            if explicit or (self._active_is_chrome() and q.lower() not in _IN_APP_TAB_NAMES):
                return FastPath("switch_tab", {"query": q}, epoch)
            return None
        if m := _D_MOVE_WS.match(body):
            who = m.group(1).strip()
            args = {"workspace": int(m.group(2))}
            if who.lower() not in _ACTIVE_WORDS:
                if resolve_client(who, self._safe_clients(), apps=self._apps()) is None:
                    return None
                args["app"] = who
            return FastPath("move_window", args, epoch)
        if m := _D_MOVE_MON.match(body):
            who, mon_q = m.group(1).strip(), m.group(2).strip()
            mons = self._safe_monitors()
            if mons and resolve_monitor(mon_q, mons) is not None:
                args = {"monitor": mon_q}
                if who.lower() not in _ACTIVE_WORDS:
                    if resolve_client(who, self._safe_clients(), apps=self._apps()) is None:
                        return None
                    args["app"] = who
                return FastPath("move_window", args, epoch)
        if m := _LAUNCH_MON.match(body):
            app_q, mon_q = m.group(1).strip(), m.group(2).strip()
            mons = self._safe_monitors()
            if (not mons or resolve_monitor(mon_q, mons) is not None) and \
                    resolve_desktop_app(app_q, apps=self._apps(), allow_path_fallback=False) is not None:
                return FastPath("launch_app", {"app": app_q, "monitor": mon_q}, epoch)
        if m := _WIN_FULLSCREEN.match(body):
            word = m.group("act").lower().replace(" ", "")
            args = {"action": "fullscreen" if word == "fullscreen" else "maximize"}
            if m.group("tog"):
                args["toggle"] = True
            return FastPath("window_action", args, epoch)
        if m := _WIN_FLOAT.match(body):
            act = "toggle_float" if m.group("tog") else m.group("act").lower()
            return FastPath("window_action", {"action": act}, epoch)
        if _WIN_SPLIT.match(body):
            return FastPath("window_action", {"action": "split"}, epoch)
        if m := _FOCUS_MON.match(body):
            mon_q = m.group(1).strip()
            mons = self._safe_monitors()
            has_mon_word = bool(re.search(
                r"\b(monitor|screen|display|ultrawide|portrait|dp-?\d+|hdmi[\w-]*|headless-?\d+)\b", body, re.I
            ))
            if has_mon_word and mons and resolve_monitor(mon_q, mons) is not None:
                return FastPath("focus_monitor", {"monitor": mon_q}, epoch)
        if m := _D_FOCUS.match(body):
            name = m.group(1).strip()
            if name.lower() in _GENERIC_UI_NOUNS:
                return None
            apps = self._apps()
            c = resolve_client(name, self._safe_clients(), apps=apps)
            if c is not None:
                active = self._safe_active_client()
                # Never hijack in-app navigation ("go to inbox", "go to billing") on the already-focused
                # window when the match only came from a title substring rather than the app's class/alias.
                if active is not None and c.address == active.address and not matches_client_class(name, c, apps=apps):
                    return None
                return FastPath("focus_window", {"address": c.address, "label": c.cls, "app": name}, epoch)
        if m := _LAUNCH.match(body):
            app_q = m.group(1).strip()
            if "." not in app_q and len(app_q.split()) <= 2 and app_q.lower() not in _GENERIC_UI_NOUNS and \
                    resolve_desktop_app(app_q, apps=self._apps(), allow_path_fallback=False) is not None:
                return FastPath("launch_app", {"app": app_q}, epoch)
        return None

    def run(self, fp: FastPath) -> FastPathResult:
        t = time.perf_counter()
        self._tls.spawned, self._tls.expect, self._tls.what = [], {}, ""
        try:
            if fp.name in EXTERNAL and not self.allow_external:
                raise ExternalRefused(f"{fp.name} would escape the isolated session; refused")
            detail = self.handlers[fp.name](fp.args)
            ok = True
        except Exception as e:  # noqa: BLE001
            detail, ok = f"{type(e).__name__}: {e}", False
        spawned, expect, what = self._tls.spawned, self._tls.expect, self._tls.what
        self._tls.spawned, self._tls.expect, self._tls.what = [], {}, ""
        if not ok:
            for sp in spawned:
                sp.close()
            spawned = []
        return FastPathResult(ok, detail, (time.perf_counter() - t) * 1000, spawned, expect, what)

    def _expect(self, what: str = "", **post: Any) -> None:
        """Record this run's post-condition for verification (no-op outside ``run``)."""
        if hasattr(self._tls, "expect"):
            self._tls.expect.update({k: v for k, v in post.items() if v not in (None, "")})
            if what:
                self._tls.what = what

    def _spawn_tracked(self, argv: list[str]) -> None:
        """Start a detached launcher (own session, never waited on) whose exit status verification checks. Its stderr
        is a pipe drained by ``StderrDrain`` (bounded head kept, never a growing file, never a blocked child)."""
        r = w = -1
        try:
            r, w = os.pipe()
        except OSError:
            r = w = -1
        try:
            proc = subprocess.Popen(argv, env=self.session.child_env(), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=w if w >= 0 else subprocess.DEVNULL,
                                    start_new_session=True)
        except BaseException:
            for fd in (r, w):
                if fd >= 0:
                    os.close(fd)
            raise
        head: bytearray | None = None
        if w >= 0:
            os.close(w)  # only the child holds the write end now: EOF the moment it (and its children) exit
            try:
                head = StderrDrain.shared().add(r)
            except OSError:
                os.close(r)
        sp = Spawned(os.path.basename(argv[0]) if argv else "", proc, head)
        if hasattr(self._tls, "spawned"):
            self._tls.spawned.append(sp)
        else:
            sp.close()

    def _sh(self, args: list[str], data: bytes | None = None) -> str:
        r = subprocess.run(args, input=data, capture_output=True, timeout=3, env=self.session.child_env())
        if r.returncode != 0:
            raise RuntimeError(f"{args[0]} exit {r.returncode}: {r.stderr.decode(errors='replace')[:200]}")
        return r.stdout.decode(errors="replace").strip()

    def _open_url(self, a: dict[str, Any]) -> str:
        self._expect(f"open {a['url']}")
        self._spawn_tracked(["xdg-open", a["url"]])
        return f"opened {a['url']}"

    def _set_volume(self, a: dict[str, Any]) -> str:
        if a.get("delta") is not None:
            amt = max(-100, min(100, int(a["delta"])))
            if amt == 0:
                return "volume unchanged"
            sign = "+" if amt > 0 else "-"
            self._sh(["wpctl", "set-volume", "-l", "1.5", "@DEFAULT_AUDIO_SINK@", f"{abs(amt)}%{sign}"])
            return f"volume {'+' if amt > 0 else ''}{amt}%"
        pct = max(0, min(150, int(a["percent"])))
        self._sh(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{pct}%"])
        return f"volume {pct}%"

    def _mute(self, a: dict[str, Any]) -> str:
        self._sh(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1" if a["mute"] else "0"])
        return "muted" if a["mute"] else "unmuted"

    def _workspace(self, a: dict[str, Any]) -> str:
        ws = str(int(a["id"]))
        if self.ipc.lua_mode:
            self.ipc.dispatch(f"hl.dsp.focus({{ workspace = {lua_str(ws)} }})")
        else:
            self.ipc.dispatch(f"workspace {ws}")
        self._expect(f"switch to workspace {ws}", workspace=ws)
        return f"workspace {ws}"

    def _read_clipboard(self, a: dict[str, Any]) -> str:
        """Read-only: the clipboard (or ``primary``: the highlighted selection) as capped text."""
        from ..actuate.clipboard import Clipboard
        return Clipboard(self.session).read_selection(bool(a.get("primary"))).describe()

    def _copy_text(self, a: dict[str, Any]) -> str:
        from ..actuate.clipboard import wl_copy
        rc = wl_copy(["wl-copy"], self.session.child_env(), a["text"].encode(), timeout=3)
        if rc != 0:
            raise RuntimeError(f"wl-copy exit {rc}")
        return f"copied {len(a['text'])} chars"

    def _focus_window(self, a: dict[str, Any]) -> str:
        addr = str(a.get("address") or "")
        label = str(a.get("label") or a.get("app") or addr)
        if not addr:
            app_q = str(a.get("app") or a.get("label") or "").strip()
            c = resolve_client(app_q, self.ipc.clients(), apps=self._apps())
            if c is None:
                raise LookupError(f"Couldn't find {app_q or 'that window'}")
            addr, label = c.address, c.cls
        if self.ipc.lua_mode:
            self.ipc.dispatch(f"hl.dsp.focus({{ window = {lua_str('address:' + addr)} }})")
        else:
            self.ipc.dispatch(f"focuswindow address:{addr}")
        self._expect(f"focus {label}", active=addr)
        return f"focused {label}"

    def _focus_monitor(self, a: dict[str, Any]) -> str:
        q = str(a.get("monitor") or a.get("target") or "").strip()
        if not q:
            raise ValueError("Need a monitor to focus")
        mons = self.ipc.monitors()
        mon = resolve_monitor(q, mons)
        if mon is None:
            raise LookupError(f"Couldn't match monitor '{q}'")
        if self.ipc.lua_mode:
            self.ipc.dispatch(f"hl.dsp.focus({{ monitor = {lua_str(mon.name)} }})")
        else:
            self.ipc.dispatch(f"focusmonitor {mon.name}")
        self._expect(f"focus monitor {mon.name}", monitor=mon.name)
        return f"focused monitor {mon.name}"

    def _move_window(self, a: dict[str, Any]) -> str:
        app_q = str(a.get("app") or a.get("window") or "").strip()
        mon_q = str(a.get("monitor") or "").strip()
        ws_raw = a.get("workspace")
        follow = bool(a.get("follow", True))

        addr = str(a.get("address") or "").strip()
        win_label = "active window"
        if not addr:
            if app_q and app_q.lower() not in _ACTIVE_WORDS:
                c = resolve_client(app_q, self.ipc.clients(), apps=self._apps())
                if c is None:
                    raise LookupError(f"Couldn't find {app_q}")
                addr, win_label = c.address, c.cls
            else:
                act = self.ipc.active_client()
                if act is None:
                    raise LookupError("No active window to move")
                addr, win_label = act.address, act.cls

        if mon_q:
            mon = resolve_monitor(mon_q, self.ipc.monitors())
            if mon is None:
                raise LookupError(f"Couldn't match monitor '{mon_q}'")
            if self.ipc.lua_mode:
                self.ipc.dispatch(
                    f"hl.dsp.window.move({{ monitor = {lua_str(mon.name)}, window = {lua_str('address:' + addr)} }})"
                )
            elif mon.active_workspace:
                verb = "movetoworkspace" if follow else "movetoworkspacesilent"
                self.ipc.dispatch(f"{verb} {mon.active_workspace},address:{addr}")
            else:
                self.ipc.dispatch(f"focuswindow address:{addr}")
                self.ipc.dispatch(f"movewindow mon:{mon.name}")
            self._expect(f"move {win_label} to {mon.name}", window=addr, window_monitor=mon.name)
            return f"moved {win_label} to {mon.name}"

        if ws_raw is not None and str(ws_raw).strip() != "":
            ws = str(ws_raw).strip()
            if self.ipc.lua_mode:
                f_lua = "true" if follow else "false"
                self.ipc.dispatch(
                    f"hl.dsp.window.move({{ workspace = {lua_str(ws)}, follow = {f_lua}, "
                    f"window = {lua_str('address:' + addr)} }})"
                )
            else:
                verb = "movetoworkspace" if follow else "movetoworkspacesilent"
                self.ipc.dispatch(f"{verb} {ws},address:{addr}")
            self._expect(f"move {win_label} to workspace {ws}", window=addr, workspace_of=ws)
            return f"moved {win_label} to workspace {ws}"

        raise ValueError("Need a target monitor or workspace")

    def _launch_app(self, a: dict[str, Any]) -> str:
        app_q = str(a.get("app") or "").strip()
        mon_q = str(a.get("monitor") or "").strip()
        if not app_q:
            raise ValueError("Need an app name to launch")

        target_mon = None
        if mon_q:
            target_mon = resolve_monitor(mon_q, self.ipc.monitors())
            if target_mon is None:
                raise LookupError(f"Couldn't match monitor '{mon_q}'")

        apps = self._apps()
        entry = resolve_desktop_app(app_q, apps=apps)
        if entry is None:
            raise LookupError(f"Couldn't find app '{app_q}'")

        if target_mon is not None:
            if self.ipc.lua_mode:
                self.ipc.dispatch(f"hl.dsp.focus({{ monitor = {lua_str(target_mon.name)} }})")
            else:
                self.ipc.dispatch(f"focusmonitor {target_mon.name}")

        argv = list(entry.exec_argv)
        if entry.terminal:
            argv = [*terminal_argv(apps), *argv]

        if target_mon is not None:
            # the monitor pre-focus above emits its own focus events: only a window the launch itself produced (or
            # its urgency request) proves the app started
            self._expect(f"launch {entry.name}", evidence=("openwindow", "urgent"))
        else:
            self._expect(f"launch {entry.name}")
        self._spawn_tracked(argv)
        where = f" on {target_mon.name}" if target_mon is not None else ""
        return f"launched {entry.name}{where}"

    def _window_action(self, a: dict[str, Any]) -> str:
        act_name = str(a.get("action") or "").strip().lower()
        app_q = str(a.get("app") or a.get("window") or "").strip()
        addr = str(a.get("address") or "").strip()
        target_client: Client | None = None
        if not addr and app_q and app_q.lower() not in _ACTIVE_WORDS:
            clients = self.ipc.clients()
            c = resolve_client(app_q, clients, apps=self._apps(), strict=(act_name == "close"))
            if c is None:
                raise LookupError(f"Couldn't find {app_q}")
            if act_name == "close" and len(matching_clients(app_q, clients, apps=self._apps(), strict=True)) > 1:
                # never close an arbitrary one of several matching windows: the brain confirms which (by address)
                raise LookupError(f"Several {app_q} windows are open: say which one to close")
            addr = c.address
            target_client = c
        elif addr:
            target_client = next((c for c in self._safe_clients() if c.address == addr), None)
        else:
            target_client = self._safe_active_client()

        win_opt = f", window = {lua_str('address:' + addr)}" if addr else ""
        win_only = f"{{ window = {lua_str('address:' + addr)} }}" if addr else ""
        if act_name != "close":
            # resize / center / split / swap / in-workspace move emit no socket2 event at all: verification compares
            # the window layout (geometry, workspace, monitor, floating, fullscreen) before and after instead
            self._expect(f"{act_name.replace('_', ' ')} the window",
                         layout_before=layout_snapshot(self._safe_clients()))

        if act_name in ("fullscreen", "unfullscreen", "exit_fullscreen", "toggle_fullscreen"):
            toggle = bool(a.get("toggle")) or act_name == "toggle_fullscreen"
            want_fs = act_name == "fullscreen"
            if not toggle and target_client is not None:
                # Hyprland fullscreen bitmask: 0=none, 1=maximized, 2=fullscreen, 3=both.
                fs_mode = int(getattr(target_client, "fullscreen_mode", 0) or 0)
                is_fs = bool(fs_mode & 2) if fs_mode else bool(getattr(target_client, "fullscreen", False))
                if is_fs == want_fs:
                    self._expect(f"{act_name.replace('_', ' ')} the window", satisfied=True)
                    return "already fullscreen" if want_fs else "already not fullscreen"
            if self.ipc.lua_mode:
                self.ipc.dispatch(f'hl.dsp.window.fullscreen({{ mode = "fullscreen"{win_opt} }})')
            else:
                if addr:
                    self.ipc.dispatch(f"focuswindow address:{addr}")
                self.ipc.dispatch("fullscreen 0")
            return "toggled fullscreen"

        if act_name in ("maximize", "maximise"):
            if not bool(a.get("toggle")) and target_client is not None:
                fs_mode = int(getattr(target_client, "fullscreen_mode", 0) or 0)
                if fs_mode == 1:
                    self._expect(f"{act_name.replace('_', ' ')} the window", satisfied=True)
                    return "already maximized"
            if self.ipc.lua_mode:
                self.ipc.dispatch(f'hl.dsp.window.fullscreen({{ mode = "maximized"{win_opt} }})')
            else:
                if addr:
                    self.ipc.dispatch(f"focuswindow address:{addr}")
                self.ipc.dispatch("fullscreen 1")
            return "toggled maximize"

        if act_name in ("float", "unfloat", "toggle_float"):
            toggle = bool(a.get("toggle")) or act_name == "toggle_float"
            want_float = act_name == "float"
            if not toggle and target_client is not None and bool(getattr(target_client, "floating", False)) == want_float:
                self._expect(f"{act_name.replace('_', ' ')} the window", satisfied=True)
                return "already floating" if want_float else "already tiled"
            if self.ipc.lua_mode:
                self.ipc.dispatch(f'hl.dsp.window.float({{ action = "toggle"{win_opt} }})')
            else:
                self.ipc.dispatch(f"togglefloating address:{addr}" if addr else "togglefloating")
            return "toggled float"

        if act_name in ("split", "togglesplit", "toggle_split"):
            if addr:
                if self.ipc.lua_mode:
                    self.ipc.dispatch(f"hl.dsp.focus({{ window = {lua_str('address:' + addr)} }})")
                else:
                    self.ipc.dispatch(f"focuswindow address:{addr}")
            if self.ipc.lua_mode:
                self.ipc.dispatch('hl.dsp.layout("togglesplit")')
            else:
                self.ipc.dispatch("togglesplit")
            return "toggled split"

        if act_name == "close":
            gone = addr
            if not gone:
                act = self._safe_active_client()
                gone = act.address if act is not None else ""
            self._expect("close the window", gone=gone)
            if self.ipc.lua_mode:
                self.ipc.dispatch(f"hl.dsp.window.close({win_only})")
            else:
                self.ipc.dispatch(f"closewindow address:{addr}" if addr else "killactive")
            return "closed window"

        return self._window_action_p42(act_name, addr, a)

    def _focus_addr(self, addr: str) -> None:
        if not addr:
            return
        if self.ipc.lua_mode:
            self.ipc.dispatch(f"hl.dsp.focus({{ window = {lua_str('address:' + addr)} }})")
        else:
            self.ipc.dispatch(f"focuswindow address:{addr}")

    def _window_action_p42(self, act: str, addr: str, a: dict[str, Any]) -> str:
        """P4.2 Hyprland window controls. Lua dispatchers verified against Omarchy's own bindings and Hyprland
        0.56's argument errors (``hl.window.move: ... { direction = "left" }``)."""
        lua = self.ipc.lua_mode
        win = lua_str("address:" + addr) if addr else ""
        win_opt = f", window = {win}" if addr else ""
        direction = _DIR_WORD.get(str(a.get("direction") or "").strip().lower(), "")
        short = direction[:1]
        if act == "resize":
            dx, dy = int(a.get("dx") or 0), int(a.get("dy") or 0)
            if not dx and not dy:
                step = max(10, min(2000, int(a.get("amount") or RESIZE_STEP_PX)))
                d = str(a.get("direction") or "").strip().lower()
                dx, dy = {"wider": (step, 0), "narrower": (-step, 0), "taller": (0, step), "shorter": (0, -step),
                          "bigger": (step, step), "smaller": (-step, -step)}.get(d, (0, 0))
            if not dx and not dy:
                raise ValueError("Need a resize direction (wider/narrower/taller/shorter) or dx/dy")
            if lua:
                self.ipc.dispatch(f"hl.dsp.window.resize({{ x = {dx}, y = {dy}, relative = true{win_opt} }})")
            else:
                self.ipc.dispatch(f"resizewindowpixel {dx} {dy},address:{addr}" if addr else f"resizeactive {dx} {dy}")
            return f"resized window by {dx:+d},{dy:+d}"
        if act in ("swap", "focus", "move"):
            if not direction:
                raise ValueError(f"Need a direction (left/right/up/down) to {act}")
            if act != "focus":
                self._focus_addr(addr)
            if lua:
                call = {"swap": "hl.dsp.window.swap", "focus": "hl.dsp.focus", "move": "hl.dsp.window.move"}[act]
                self.ipc.dispatch(f"{call}({{ direction = {lua_str(direction)} }})")
            else:
                self.ipc.dispatch({"swap": "swapwindow", "focus": "movefocus", "move": "movewindow"}[act] + f" {short}")
            return {"swap": "swapped window", "focus": "focused window", "move": "moved window"}[act] + f" {direction}"
        if act in ("pin", "unpin", "toggle_pin"):
            target = None
            if addr:
                target = next((c for c in self._safe_clients() if c.address == addr), None)
            else:
                target = self._safe_active_client()
            toggle = bool(a.get("toggle")) or act == "toggle_pin"
            want_pin = act == "pin"
            if not toggle and target is not None and bool(getattr(target, "pinned", False)) == want_pin:
                self._expect(f"{act.replace('_', ' ')} the window", satisfied=True)
                return "already pinned" if want_pin else "already unpinned"
            if (want_pin or (toggle and not getattr(target, "pinned", False))) \
                    and target is not None and not getattr(target, "floating", False):  # Hyprland pins floating windows only
                if lua:
                    self.ipc.dispatch(f'hl.dsp.window.float({{ action = "on", window = {lua_str("address:" + target.address)} }})')
                else:
                    self.ipc.dispatch(f"setfloating address:{target.address}")
            ref = lua_str("address:" + target.address) if target is not None else win
            if lua:
                self.ipc.dispatch(f"hl.dsp.window.pin({{ window = {ref} }})" if ref else "hl.dsp.window.pin()")
            else:
                self.ipc.dispatch(f"pin address:{target.address}" if target is not None else "pin")
            return "toggled pin"
        if act in ("center", "centre"):
            if lua:
                self.ipc.dispatch(f"hl.dsp.window.center({{ window = {win} }})" if addr else "hl.dsp.window.center()")
            else:
                self._focus_addr(addr)
                self.ipc.dispatch("centerwindow")
            return "centered window"
        if act in ("group", "group_next", "group_prev"):
            self._focus_addr(addr)
            if lua:
                self.ipc.dispatch({"group": "hl.dsp.group.toggle()", "group_next": "hl.dsp.group.next()",
                                   "group_prev": "hl.dsp.group.prev()"}[act])
            else:
                self.ipc.dispatch({"group": "togglegroup", "group_next": "changegroupactive f",
                                   "group_prev": "changegroupactive b"}[act])
            return {"group": "toggled group", "group_next": "next window in group",
                    "group_prev": "previous window in group"}[act]
        if act in ("special", "move_special"):
            name = re.sub(r"[^\w-]", "", str(a.get("name") or "scratchpad")) or "scratchpad"
            if act == "special":
                if lua:
                    self.ipc.dispatch(f"hl.dsp.workspace.toggle_special({lua_str(name)})")
                else:
                    self.ipc.dispatch(f"togglespecialworkspace {name}")
                return f"toggled special workspace {name}"
            if lua:
                self.ipc.dispatch(f"hl.dsp.window.move({{ workspace = {lua_str('special:' + name)}, follow = false{win_opt} }})")
            else:
                self.ipc.dispatch(f"movetoworkspacesilent special:{name}" + (f",address:{addr}" if addr else ""))
            return f"moved window to special workspace {name}"
        raise ValueError(f"Unknown window action '{act}'")

    def _focus_chrome_window(self, tab_title: str = "", *, prev_title: str = "") -> None:
        """Bring the destination personal Chrome window to front via Hyprland IPC (never a debug Chrome instance)."""
        if self.ipc is None:
            return
        try:
            active = self.ipc.active_client()
            clients = self.ipc.clients()
        except Exception:  # noqa: BLE001
            return
        chromes = [c for c in clients if self._is_personal_chrome_cls(c.cls)]
        if not chromes:
            return
        chromes.sort(key=lambda c: c.focus_history_id)
        chosen: Client | None = None
        for needle in (tab_title, prev_title):
            if not needle:
                continue
            nl = " ".join(needle.split()).lower()
            if not nl:
                continue
            hit = next((c for c in chromes if nl in " ".join(c.title.split()).lower()), None)
            if hit is not None:
                chosen = hit
                break
        if chosen is None:
            if active is not None and self._is_personal_chrome_cls(active.cls):
                return
            chosen = chromes[0]
        if active is not None and active.address == chosen.address:
            return
        try:
            if self.ipc.lua_mode:
                self.ipc.dispatch(f"hl.dsp.focus({{ window = {lua_str('address:' + chosen.address)} }})")
            else:
                self.ipc.dispatch(f"focuswindow address:{chosen.address}")
        except Exception:  # noqa: BLE001
            pass

    def _switch_tab(self, a: dict[str, Any]) -> str:
        query = str(a.get("query") or a.get("title") or a.get("tab") or "").strip()
        raw_idx = a.get("index")
        idx = int(raw_idx) if raw_idx is not None and str(raw_idx).strip() != "" else None
        was_cached = self.chrome.cached_tabs() is not None
        tabs, focused_wid = self.chrome.list_tabs(use_cache=True)
        tab, err = match_tab(tabs, query=query, index=idx, focused_window_id=focused_wid)
        if tab is None and was_cached:
            tabs, focused_wid = self.chrome.list_tabs(use_cache=False)
            tab, err = match_tab(tabs, query=query, index=idx, focused_window_id=focused_wid)
        if tab is None:
            raise LookupError(err or "No matching Chrome tab found")
        prev_active_title = next((t.title for t in tabs if t.window_id == tab.window_id and t.active), "")
        self.chrome.switch_tab(tab.tab_id)
        self._focus_chrome_window(tab.title, prev_title=prev_active_title)
        label = tab.title[:50] or tab.url[:50] or f"tab {tab.index + 1}"
        # a browser window's title is its active tab's title: the switch shows up there (or already did)
        self._expect(f"switch to the {label} tab", active_title_contains=" ".join(tab.title.split())[:40])
        return f"switched to Chrome tab '{label}'"

    def _list_tabs(self, _a: dict[str, Any]) -> str:
        tabs, _focused = self.chrome.list_tabs()
        if not tabs:
            return "no Chrome tabs open"
        shown = [f"{t.index + 1}. {t.title[:40] or t.url[:40]}" for t in tabs[:12] if not t.blocked]
        return f"{len(tabs)} tabs: " + "; ".join(shown)

    def _app_audio(self, a: dict[str, Any]) -> str:
        app_q = str(a.get("app") or a.get("window") or "").strip()
        mute = a.get("mute")
        percent = a.get("percent")
        delta = a.get("delta")
        if mute is not None:
            mute = bool(mute)
        if percent is not None:
            percent = max(0, min(150, int(percent)))
        if delta is not None:
            delta = max(-100, min(100, int(delta)))
        pids: set[int] = set()
        exclude_pids: set[int] = set()
        if app_q:
            apps = self._apps()
            wants_debug = "debug" in app_q.lower()
            wants_chrome = any(tok in app_q.lower() for tok in ("chrome", "chromium", "browser"))
            for c in self._safe_clients():
                if c.pid <= 0:
                    continue
                if wants_chrome and not wants_debug and "debug" in c.cls.lower():
                    exclude_pids.add(c.pid)
                    continue
                if wants_chrome and not wants_debug:
                    if self._is_personal_chrome_cls(c.cls):
                        pids.add(c.pid)
                elif matches_client_class(app_q, c, apps=apps):
                    pids.add(c.pid)
        return set_app_audio(
            self._sh, app_q, mute=mute, percent=percent, delta=delta,
            client_pids=pids, exclude_pids=exclude_pids,
        )

    # ── P4.1 Quickshell (Omarchy bar) IPC ──
    @staticmethod
    def _qs_arg(val: Any) -> str:
        if isinstance(val, bool):
            return "true" if val else "false"
        return str(val)

    @staticmethod
    def _norm_dnd_arg(val: Any) -> str:
        if isinstance(val, bool):
            return "true" if val else "false"
        s = str(val).strip().lower()
        if s in ("true", "1", "on", "yes", "enable", "enabled"):
            return "true"
        if s in ("false", "0", "off", "no", "disable", "disabled"):
            return "false"
        raise ValueError(f"Unknown DND state {val!r} (expected on/off or true/false)")

    def qs_argv(self, target: str, function: str, *args: Any) -> list[str]:
        """``qs ipc -p /usr/share/omarchy/shell call <target> <fn> [args]``: without ``-p`` qs looks for a default
        config and finds none of Omarchy's targets (verified live: ``qs ipc -p ... show`` lists media / nightlight /
        lock / osd / notifications / omarchy.*)."""
        base = ["qs", "ipc"] + (["-p", self.qs_config] if self.qs_config else [])
        return [*base, "call", str(target), str(function), *(self._qs_arg(x) for x in args)]

    def _qs_ipc(self, a: dict[str, Any]) -> str:
        target, fn = str(a.get("target") or "").strip(), str(a.get("function") or "").strip()
        if not target or not fn:
            raise ValueError("qs_ipc needs a target and a function")
        raw_args = a.get("args")
        if raw_args is None:
            args: list[Any] = []
        elif isinstance(raw_args, (list, tuple)):
            args = list(raw_args)
        else:
            args = [raw_args]
        if target == "notifications" and fn == "setDnd":
            if not args:
                for key in ("value", "enabled", "state", "on"):
                    if key in a and a[key] is not None:
                        args = [a[key]]
                        break
            if not args:
                raise ValueError("notifications.setDnd needs on/off or true/false")
            args = [self._norm_dnd_arg(args[0])]
        raw_out = self._sh(self.qs_argv(target, fn, *args))
        out = raw_out.strip() if isinstance(raw_out, str) else ""
        return out if out != "" else f"{target}.{fn} ok"

    def _media(self, a: dict[str, Any]) -> str:
        act = str(a.get("action") or "play_pause").strip().lower().replace("-", "_").replace(" ", "_")
        fn = {"play_pause": "playPause", "toggle": "playPause", "playpause": "playPause", "play": "play",
              "pause": "pause", "next": "next", "skip": "next", "previous": "previous", "prev": "previous",
              "back": "previous"}.get(act)
        if fn is None:
            raise ValueError(f"Unknown media action '{act}'")
        out = self._sh(self.qs_argv("media", fn))
        return f"media {fn}" + (f": {out[:80]}" if out else "")

    def _nightlight(self, a: dict[str, Any]) -> str:
        st = str(a.get("state") or "toggle").strip().lower()
        fn = {"on": "enable", "enable": "enable", "true": "enable", "off": "disable", "disable": "disable",
              "false": "disable", "toggle": "toggle"}.get(st)
        if fn is None:
            raise ValueError(f"Unknown night light state '{st}'")
        out = self._sh(self.qs_argv("nightlight", fn))
        return f"night light {fn}" + (f": {out[:80]}" if out else "")

    # ── P4.2 local files, mic, audio devices, brightness, capture ──
    def _open_path(self, a: dict[str, Any]) -> str:
        raw = str(a.get("path") or "").strip()
        if not raw:
            raise ValueError("Need a file or folder path to open")
        home = self.session.env.get("HOME") or os.path.expanduser("~")
        path = home + raw[1:] if raw == "~" or raw.startswith("~/") else raw
        if not os.path.isabs(path):
            raise ValueError(f"Need an absolute or ~/ path, got '{raw}'")
        path = os.path.normpath(path)
        if not os.path.exists(path):
            raise LookupError(f"Couldn't find {raw}")
        if os.path.isfile(path) and os.access(path, os.X_OK):
            raise PermissionError(f"Won't open executable {raw} (it could run)")  # xdg-open may execute it
        self._expect(f"open {raw}")
        self._spawn_tracked(["xdg-open", path])
        return f"opened {path}"

    def _mic_mute(self, a: dict[str, Any]) -> str:
        m = a.get("mute", True)
        val = "toggle" if str(m).lower() == "toggle" else ("1" if m in (True, 1, "1", "true", "on") else "0")
        self._sh(["wpctl", "set-mute", "@DEFAULT_AUDIO_SOURCE@", val])
        if val == "toggle":
            return "microphone mute toggled"
        return "microphone muted (PopOff can't hear you until it is unmuted)" if val == "1" else "microphone unmuted"

    def _pactl_devices(self, kind: str) -> list[tuple[str, str]]:
        """(name, description) of every sink (output) or real source (input; monitors excluded)."""
        what = "sources" if kind == "input" else "sinks"
        raw = self._sh(["pactl", "-f", "json", "list", what])
        try:
            data = json.loads(raw or "[]")
        except json.JSONDecodeError:
            raise RuntimeError(f"pactl returned unreadable {what}") from None
        out = []
        for d in data if isinstance(data, list) else []:
            name = str(d.get("name") or "")
            if not name:
                continue
            if kind == "input" and (name.endswith(".monitor") or str(d.get("monitor_of_sink") or "n/a") not in ("n/a", "")):
                continue  # a sink's monitor is not a microphone
            out.append((name, str(d.get("description") or name)))
        return out

    def _audio_devices(self, a: dict[str, Any]) -> str:
        kind = "input" if str(a.get("kind") or "").strip().lower() in ("input", "source", "mic", "microphone") \
            else "output"
        devs = self._pactl_devices(kind)
        default = self._sh(["pactl", "get-default-source" if kind == "input" else "get-default-sink"])
        if not devs:
            return f"no audio {kind} devices"
        shown = [f"{i + 1}. {desc}{' (default)' if name == default else ''}" for i, (name, desc) in enumerate(devs[:12])]
        return f"{len(devs)} {kind} devices: " + "; ".join(shown)

    def _audio_device(self, a: dict[str, Any]) -> str:
        kind = "input" if str(a.get("kind") or "").strip().lower() in ("input", "source", "mic", "microphone") \
            else "output"
        q = " ".join(str(a.get("device") or a.get("name") or "").lower().split())
        if not q:
            raise ValueError("Need a device name to switch to")
        devs = self._pactl_devices(kind)
        words = [w for w in re.findall(r"[a-z0-9]+", q) if w not in ("the", "my", "speakers", "speaker", "output",
                                                                     "input", "device")] or re.findall(r"[a-z0-9]+", q)
        best, score = None, 0
        for name, desc in devs:
            hay = f"{desc} {name}".lower()
            if q == desc.lower() or q == name.lower():
                best, score = (name, desc), 999
                break
            sc = sum(1 for w in words if re.search(r"\b" + re.escape(w), hay))
            if sc > score:
                best, score = (name, desc), sc
        if best is None or score == 0:
            raise LookupError(f"Couldn't find an audio {kind} matching '{q}'")
        self._sh(["pactl", "set-default-source" if kind == "input" else "set-default-sink", best[0]])
        return f"default {kind} -> {best[1]}"

    def _brightness(self, a: dict[str, Any]) -> str:
        if a.get("delta") is not None:
            d = max(-100, min(100, int(a["delta"])))
            if d == 0:
                return "brightness unchanged"
            val = f"+{d}%" if d > 0 else f"{abs(d)}%-"
        else:
            val = f"{max(1, min(100, int(a.get('percent', 50))))}%"
        mon = str(a.get("monitor") or "").strip()
        if self.which("omarchy-brightness-display"):  # handles laptop backlights, Apple displays and DDC monitors
            if mon:
                mons = self._safe_monitors()
                hit = resolve_monitor(mon, mons) if mons else None
                if hit is None:
                    raise LookupError(f"Couldn't match monitor '{mon}'")
                mon = hit.name
            self._sh(["omarchy-brightness-display", *(["--monitor", mon] if mon else []), val])
        elif self.which("brightnessctl"):
            self._sh(["brightnessctl", "set", val])
        else:
            raise RuntimeError("no brightness control available (omarchy-brightness-display / brightnessctl)")
        return f"brightness {val}" + (f" on {mon}" if mon else "")

    def _spawn(self, argv: list[str]) -> None:
        subprocess.Popen(argv, env=self.session.child_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)

    def _screenshot(self, a: dict[str, Any]) -> str:
        mode = str(a.get("mode") or "fullscreen").strip().lower()
        if mode not in ("fullscreen", "region", "windows", "smart"):
            raise ValueError(f"Unknown screenshot mode '{mode}'")
        if not self.which("omarchy-capture-screenshot"):
            raise RuntimeError("omarchy-capture-screenshot is not installed")
        self._spawn(["omarchy-capture-screenshot", mode])  # region / windows wait for user's pick: never block
        return f"screenshot ({mode})"

    def _screenrecord(self, a: dict[str, Any]) -> str:
        act = str(a.get("action") or "toggle").strip().lower()
        cmd = "omarchy-capture-screenrecording"
        if not self.which(cmd):
            raise RuntimeError(f"{cmd} is not installed")
        if act in ("start", "stop"):
            running = subprocess.run([cmd, "--status"], capture_output=True, timeout=3,
                                     env=self.session.child_env()).returncode == 0
            if act == "start" and running:
                return "already recording"
            if act == "stop" and not running:
                return "not recording"
        if act == "stop":
            # Omarchy waits up to 5 s for the recorder to flush, then runs ffprobe / ffmpeg synchronously before its
            # "saved" notification: detach it rather than SIGKILL the finalization on _sh's 3 s timeout
            self._spawn([cmd, "--stop-recording"])
            return "screen recording stopping (Omarchy notifies when the file is saved)"
        if act not in ("start", "toggle"):
            raise ValueError(f"Unknown screen recording action '{act}'")
        args = [cmd, "--fullscreen"]
        if a.get("audio"):
            args.append("--with-desktop-audio")
        self._spawn(args)  # the recorder keeps running: never wait on it
        return "screen recording toggled" if act == "toggle" else "screen recording started"
