"""Tier 1 AT-SPI2 reader.

Verified on Hyprland 0.56 (nested isolated session):
* ``CoordType.WINDOW`` extents are window-relative for Qt and GTK4; ``CoordType.SCREEN`` is wrong on Wayland
  (Qt: monitor origin + window-relative, i.e. off by the window's position on its monitor; GTK4: always 0,0).
  So: global rect = WINDOW extents + Hyprland ``client.at``.
* GTK4 child extents can drop one parent's margin (zenity buttons reported ~(-24,-12) off) — so ``geom_ok`` is False
  there and the engine grounds GTK4 clicks with Tier 2 vision. Clicks are always real pointer input: the engine uses
  this reader as a read-only map of controls + coordinates, never to fire widget actions for a click.
* Every Atspi call runs on one dedicated thread (libatspi is not thread-safe), with a short D-Bus timeout so a
  hung app costs ~200 ms instead of the 25 s default.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..core.types import Candidate, Client, GRect

INT_MIN = -(2**31)

INTERACTIVE_ROLES = {
    "push button", "button", "toggle button", "check box", "radio button", "menu item", "check menu item",
    "radio menu item", "link", "entry", "text", "password text", "combo box", "list item", "page tab",
    "tree item", "slider", "spin button", "toggle", "switch", "menu", "tab", "table cell", "icon",
    "tool bar item", "split button", "search box",
}
ROW_ROLES = {"table row", "row header", "list item", "tree item"}
TEXT_ROLES = {"entry", "text", "search box", "spin button"}
# a combo box may be an editable text field (a web search / autocomplete combobox, an editable GTK / Qt combo whose
# entry is its child) or a plain dropdown: ``prepare_typing`` only ever touches the editable kind
EDITABLE_COMBO_ROLES = {"combo box"}
TYPE_FIELD_ROLES = TEXT_ROLES | EDITABLE_COMBO_ROLES  # a click on one of these may focus a field typed into next
VALUE_ROLES = {"slider", "spin button", "scroll bar"}
SECRET_ROLES = {"password text"}
NEVER_PREPARE_ROLES = {"terminal"}  # select-all in a shell would be a disaster: typing there stays at the caret
MULTILINE_REPLACE_MAX = 4000  # a multi-line text longer than this is a document, not a notes box: append, never wipe
CHROMIUM_TOOLKITS = ("chromium", "chrome", "electron")
DOCUMENT_ROLES = {"document web", "root web area", "document frame"}
TAB_ROLES = {"page tab", "tab"}
TOOLBAR_ROLES = {"tool bar", "tool bar item"}
MENU_ITEM_ROLES = {"menu item", "check menu item", "radio menu item"}
POPUP_FRAME_ROLES = {"menu", "popup menu", "window", "dialog", "alert"}
_POPUP_MARGIN_PX = 800
_ADDRESS_HINTS = ("address", "url", "search bar", "location", "omnibox")
_PRUNE_STOPWORDS = frozenset({
    "the", "a", "an", "to", "in", "on", "of", "for", "at", "by", "is", "it", "this", "that", "my", "please",
})


# non-interactive roles whose text is what is *on screen* (labels, paragraphs, headings, dialog/alert text,
# terminals, documents): the screen-text reader (``read_text``) collects these, INTERACTIVE_ROLES aside
READ_ROLES = {
    "label", "static", "paragraph", "heading", "caption", "terminal", "text", "entry", "document text",
    "alert", "notification", "status bar", "tool tip", "info bar", "block quote", "description term",
    "description value", "math", "list item", "table cell", "comment", "footnote", "mark", "content insertion",
    "content deletion", "article", "title bar", "page", "editbar", "suggestion", "log", "marquee", "timer",
    "section",  # Chromium exposes a <div>'s own inline text on the section itself (no static-text children)
}
# Chromium exposes each inline text run of a paragraph twice: in the paragraph's own text AND as a text-leaf child
# (``static`` / ``text``) that has no embedded-object char of its own; only real objects (links, images, nested
# blocks) get a ``\ufffc`` in the parent's text
TEXT_LEAF_ROLES = {"static", "text"}
TEXT_NODE_MAX = 2400  # chars kept per text node (a terminal keeps its *tail*: the visible end of the scrollback)
TEXT_FIND_MAX = 32768  # upper bound on raw Atspi.Text length scanned per node in find_text
TERMINAL_TAIL = 4000
OBJ_CHAR = "\ufffc"


@dataclass(frozen=True)
class TextMatch:
    """One verified visible occurrence of an inline text quote resolved via ``Atspi.Text``."""

    quote: str
    rect: GRect
    role: str
    context: str = ""
    geom_ok: bool = True
    is_popup: bool = False
    start_offset: int = 0
    end_offset: int = 0


@dataclass
class ScreenText:
    """What ``A11yReader.read_text`` found on screen: ``(role, text)`` in reading order, popups/dialogs first."""

    items: list[tuple[str, str]]
    chars: int
    truncated: bool
    walk_ms: float
    total_nodes: int = 0

    def render(self, max_chars: int | None = None) -> str:
        """One line per item (some roles tagged ``[role]``), at most ``max_chars``: the item that overflows is cut
        (a terminal keeps its tail, the latest output), never dropped whole."""
        out: list[str] = []
        n = 0
        for role, text in self.items:
            pre = _text_prefix(role)
            sep = 1 if out else 0
            if max_chars is not None and n + sep + len(pre) + len(text) > max_chars:
                cut = _clip_text(role, text, max_chars - n - sep - len(pre))
                if cut:
                    out.append(pre + cut)
                break
            out.append(pre + text)
            n += sep + len(pre) + len(text)
        return "\n".join(out)


_PREFIXED_ROLES = frozenset({"heading", "alert", "notification", "terminal", "status bar", "tool tip", "dialog",
                             "entry"})


def _text_prefix(role: str) -> str:
    return f"[{role}] " if role in _PREFIXED_ROLES else ""


def _clip_text(role: str, text: str, room: int) -> str:
    """``text`` cut to ``room`` chars with an ellipsis: a terminal keeps its tail (the newest lines)."""
    if len(text) <= room:
        return text
    if room <= 1:
        return ""
    if role == "terminal":
        return "…" + text[len(text) - (room - 1):].lstrip()
    return text[:room - 1].rstrip() + "…"


@dataclass
class ReadResult:
    candidates: list[Candidate]
    total_nodes: int
    screen_hash: str
    walk_ms: float
    wake_rounds: int
    app_name: str = ""
    toolkit: str = ""
    toolkit_version: str = ""
    read_gen: int = 0  # committed A11yReader._read_gen (-1 when commit_if rejected the write)
    popup_rect: GRect | None = None  # global union bounds of any open top-level popup frame(s)

    @property
    def geom_ok(self) -> bool:
        """GTK4 child extents drop container margins (zenity: 12-34 px off, enough to land in the next field), so a
        pointer click planned from them is unsafe: the engine must use a semantic action or Tier 2 vision instead."""
        return not (self.toolkit == "gtk" and self.toolkit_version.startswith("4"))


def _role_of(node: Any) -> str:
    try:
        return (node.get_role_name() or "").lower()
    except Exception:  # noqa: BLE001 - a dead node: treat it as an object, never as inline text
        return ""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


class A11yReader:
    """Owns libatspi for this process. The process env must already point at the target session's D-Bus."""

    def __init__(self, walk_timeout_ms: int = 200, max_nodes: int = 6000,
                 zero_cache_ttl_s: float = 15.0, zero_cache_max_ttl_s: float = 60.0,
                 zero_confirm_reads: int = 2,
                 is_private: Callable[[Client], bool] | None = None) -> None:
        self._pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="atspi")
        self.walk_timeout_ms = walk_timeout_ms
        self.max_nodes = max_nodes
        self.zero_cache_ttl_s = max(0.0, float(zero_cache_ttl_s))
        self.zero_cache_max_ttl_s = max(self.zero_cache_ttl_s, float(zero_cache_max_ttl_s))
        self.zero_confirm_reads = max(1, int(zero_confirm_reads))
        self._is_private = is_private
        self.bus_address = os.environ.get("DBUS_SESSION_BUS_ADDRESS", "")
        self._refs: dict[int, Any] = {}
        self._read_gen = 0
        self._lock = threading.Lock()
        # Negative cache for confirmed zero-AT-SPI apps (Blender, games, Wine/Proton):
        # maps (pid, cls_lower, address) -> (expiry monotonic timestamp, active TTL).
        # Requires ``zero_confirm_reads`` consecutive confirmed empty wake reads before locking in,
        # starts with a short TTL (15s -> 30s -> 60s on re-confirm), and invalidates on window lifecycle events.
        self._zero_cache: dict[tuple[int, str, str], tuple[float, float]] = {}
        self._zero_strikes: dict[tuple[int, str, str], int] = {}
        self.zero_cache_hits = 0
        self._call(self._init)

    @staticmethod
    def _zero_key(client: Client) -> tuple[int, str, str]:
        return (int(client.pid), (client.cls or "").strip().lower(), client.address or "")

    def _is_zero_cached(self, client: Client, now: float | None = None) -> bool:
        ttl = getattr(self, "zero_cache_ttl_s", 0.0)
        cache = getattr(self, "_zero_cache", None)
        lock = getattr(self, "_lock", None)
        if ttl <= 0 or cache is None or lock is None:
            return False
        t = time.monotonic() if now is None else now
        key = self._zero_key(client)
        with lock:
            entry = cache.get(key)
            if entry is None:
                return False
            exp = entry[0] if isinstance(entry, tuple) else float(entry)
            if t >= exp:
                # Expired: leave strikes intact so a re-probe that is STILL empty re-caches with backed-off TTL,
                # while a slow-starting app that now exposes controls immediately clears strikes.
                cache.pop(key, None)
                return False
            return True

    def _mark_zero_cached(self, client: Client) -> bool:
        """Record a confirmed empty wake read. Returns True once ``zero_confirm_reads`` is reached and cached."""
        ttl = getattr(self, "zero_cache_ttl_s", 0.0)
        max_ttl = max(ttl, float(getattr(self, "zero_cache_max_ttl_s", ttl)))
        confirm_n = max(1, int(getattr(self, "zero_confirm_reads", 2)))
        cache = getattr(self, "_zero_cache", None)
        lock = getattr(self, "_lock", None)
        if ttl <= 0 or cache is None or lock is None:
            return False
        strikes = getattr(self, "_zero_strikes", None)
        if strikes is None:
            strikes = {}
            self._zero_strikes = strikes
        now = time.monotonic()
        key = self._zero_key(client)
        with lock:
            count = strikes.get(key, 0) + 1
            strikes[key] = count
            if len(strikes) > 256:
                strikes.pop(next(iter(strikes)), None)
            if count < confirm_n:
                return False
            # Progressive TTL: 15s on first confirmation, doubling up to 60s on subsequent expired re-probes
            step = count - confirm_n
            eff_ttl = min(max_ttl, ttl * (2 ** min(step, 4)))
            if len(cache) >= 128:
                expired = [k for k, v in cache.items() if now >= (v[0] if isinstance(v, tuple) else float(v))]
                for k in expired:
                    cache.pop(k, None)
                if len(cache) >= 128:
                    oldest = min(cache, key=lambda k: cache[k][0] if isinstance(cache[k], tuple) else float(cache[k]))
                    cache.pop(oldest, None)
            cache[key] = (now + eff_ttl, eff_ttl)
            return True

    def invalidate_zero_cache(self, pid: int | None = None, *, address: str | None = None) -> None:
        cache = getattr(self, "_zero_cache", None)
        strikes = getattr(self, "_zero_strikes", None)
        lock = getattr(self, "_lock", None)
        if cache is None or lock is None:
            return
        addr_norm = (address or "").strip()
        with lock:
            if pid is None and not addr_norm:
                cache.clear()
                if strikes is not None:
                    strikes.clear()
            else:
                def _match(k: tuple[int, str, str]) -> bool:
                    if pid is not None and k[0] == pid:
                        return True
                    if addr_norm and k[2] in (addr_norm, f"0x{addr_norm.removeprefix('0x')}", addr_norm.removeprefix("0x")):
                        return True
                    return False

                for k in [k for k in cache if _match(k)]:
                    cache.pop(k, None)
                if strikes is not None:
                    for k in [k for k in strikes if _match(k)]:
                        strikes.pop(k, None)

    @property
    def read_gen(self) -> int:
        with self._lock:
            return self._read_gen

    def _call(self, fn: Any, *a: Any) -> Any:
        return self._pool.submit(fn, *a).result()

    def _init(self) -> None:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi

        self.Atspi = Atspi
        Atspi.init()
        Atspi.set_timeout(self.walk_timeout_ms, 2000)

    # ── public API (thread-safe; executes on the reader thread) ──
    def read(self, client: Client, wake: bool = True, *, commit_if: Any = None) -> ReadResult:
        return self._call(self._read, client, wake, commit_if)

    def activate(self, candidate_id: int, action_name: str = "", *, expected_gen: int | None = None) -> str:
        return self._call(self._activate, candidate_id, action_name, expected_gen)

    def set_value(self, candidate_id: int, percent: float, *, expected_gen: int | None = None) -> str:
        """Set a slider / value-bearing control to ``percent`` (0..100) via AT-SPI Value interface."""
        return self._call(self._set_value, candidate_id, percent, expected_gen)

    def read_value_percent(self, candidate_id: int, *, expected_gen: int | None = None) -> float | None:
        """Read the current percentage (0..100) of a value-bearing control via AT-SPI Value interface."""
        return self._call(self._read_value_percent, candidate_id, expected_gen)

    def node(self, candidate_id: int, *, expected_gen: int | None = None) -> Any:
        """The live accessible behind a candidate of the latest observation (an opaque handle: only pass it back to
        this reader, whose thread makes every Atspi call)."""
        with self._lock:
            if expected_gen is not None and expected_gen >= 0 and self._read_gen != expected_gen:
                return None
            return self._refs.get(candidate_id)

    def wait_focused(self, node: Any, timeout_s: float = 0.12) -> bool:
        """Fast readiness check after focusing an AT-SPI text field: returns True as soon as ``FOCUSED`` lands."""
        if node is None:
            return False
        return bool(self._call(self._wait_focused, node, timeout_s))

    def _wait_focused(self, node: Any, timeout_s: float) -> bool:
        S = self.Atspi.StateType
        nodes = [node]
        try:
            if (node.get_role_name() or "").lower() in EDITABLE_COMBO_ROLES:
                field = self._combo_field(node)  # GTK / Qt editable combos: focus lands on the entry child
                if field is not None and field is not node:
                    nodes.append(field)
        except Exception:  # noqa: BLE001 - node gone: poll it as before
            pass

        def focused() -> bool:
            for n in nodes:
                try:
                    if n.get_state_set().contains(S.FOCUSED):
                        return True
                except Exception:  # noqa: BLE001
                    continue
            return False

        return _soon(focused, within_s=timeout_s, step_s=0.01)

    def prepare_typing(self, node: Any, mode: str) -> str:
        """Before typing into an editable text field (single-line, or a multi-line textarea / chat composer):
        ``replace`` selects all of its text (typing overwrites it), ``append`` puts the caret at its end, and
        ``insert`` leaves the caret untouched (returns ``skip`` so typing inserts directly at the current caret).
        Returns what was done: ``selected`` / ``caret-end`` / ``empty`` (nothing to replace or append to) /
        ``skip`` (insert mode, a terminal, not editable, not focused, or unknown: never touch a shell or another
        widget) / ``failed`` or ``failed:multi`` (the toolkit refused; the caller may use the keyboard on that
        focused field instead). A multi-line text too long to be a field (``MULTILINE_REPLACE_MAX``) is appended
        to, never replaced."""
        return self._call(self._prepare_typing, node, mode)

    def _prepare_typing(self, node: Any, mode: str) -> str:
        if node is None or mode not in ("replace", "append"):
            return "skip"
        S = self.Atspi.StateType
        T = self.Atspi.Text
        try:
            role = (node.get_role_name() or "").lower()
        except Exception:  # noqa: BLE001
            role = ""
        if role in EDITABLE_COMBO_ROLES:
            node = self._combo_field(node)  # the editable field itself (or the combo); a dropdown stays untouched
            if node is None:
                return "skip"
        st = node.get_state_set()
        if not st.contains(S.EDITABLE) or node.get_text_iface() is None:
            return "skip"
        if role in NEVER_PREPARE_ROLES:
            return "skip"
        if not st.contains(S.FOCUSED):  # focus is somewhere else (a vision click landed elsewhere): touch nothing
            return "skip"
        multi = st.contains(S.MULTI_LINE)
        failed = "failed:multi" if multi else "failed"
        n = T.get_character_count(node)  # unbound calls: see _candidate (get_text_iface() returns the node itself)
        if n <= 0:
            return "empty"
        if multi and mode == "replace" and n > MULTILINE_REPLACE_MAX:
            mode = "append"
        try:
            if mode == "append":
                ok = T.set_caret_offset(node, n)
                return "caret-end" if ok and _soon(lambda: T.get_caret_offset(node) == n) else failed
            ok = T.set_selection(node, 0, 0, n) if T.get_n_selections(node) > 0 else T.add_selection(node, 0, n)
            if not ok:
                return failed

            def selected() -> bool:
                sel = T.get_selection(node, 0)
                return (sel.start_offset, sel.end_offset) == (0, n)
            return "selected" if _soon(selected) else failed
        except Exception:  # noqa: BLE001 - AT-SPI error from the toolkit
            return failed

    def _combo_field(self, combo: Any) -> Any:
        """The text field of an editable combo box: the combo itself when it is editable text (a web combobox
        search box), else its one editable text child (GTK / Qt editable combos). None for a plain dropdown."""
        S = self.Atspi.StateType
        try:
            if combo.get_state_set().contains(S.EDITABLE) and combo.get_text_iface() is not None:
                return combo
            n = min(int(combo.get_child_count()), 8)
        except Exception:  # noqa: BLE001 - node gone
            return None
        for i in range(n):
            try:
                ch = combo.get_child_at_index(i)
                if ch is not None and (ch.get_role_name() or "").lower() in TEXT_ROLES \
                        and ch.get_state_set().contains(S.EDITABLE) and ch.get_text_iface() is not None:
                    return ch
            except Exception:  # noqa: BLE001
                continue
        return None

    def read_text(self, client: Client, max_chars: int = 6000) -> ScreenText:
        """Non-interactive screen text of ``client`` (labels, paragraphs, headings, dialog/alert text, document and
        terminal text — not only interactive controls cut at 40 chars), for "what's on my screen?" / "read that
        error" / "what's wrong with this config?". Read-only: never commits refs or touches the read generation."""
        return self._call(self._read_text, client, max_chars)

    def _client_private(self, client: Client | None) -> bool:
        fn = getattr(self, "_is_private", None)
        if not callable(fn) or client is None:
            return False
        try:
            return bool(fn(client))
        except Exception:  # noqa: BLE001 - fail closed on privacy predicate error
            return True

    def _read_text(self, client: Client, max_chars: int) -> ScreenText:
        t0 = time.perf_counter()
        if self._client_private(client) or self._is_zero_cached(client):
            return ScreenText([], 0, False, (time.perf_counter() - t0) * 1000, 0)
        S = self.Atspi.StateType
        apps = self._apps_for(client)
        for app in apps:  # wake Chromium/Electron's bridge (no-op for others)
            try:
                app.get_attributes()
            except Exception:  # noqa: BLE001
                pass
        popups, main = self._classify_frames(apps, client)
        items: list[tuple[str, str]] = []
        seen: set[str] = set()
        chars = 0
        truncated = False
        total = 0
        stack: list[tuple[Any, int, bool]] = [(f, 0, False) for f in reversed(main)]
        stack += [(f, 0, True) for f in reversed(popups)]  # popups / dialogs on top: read first ("read that error")
        while stack and total < self.max_nodes:
            node, depth, is_popup = stack.pop()
            total += 1
            try:
                st = node.get_state_set()
                if depth > 0 and not (st.contains(S.SHOWING) and st.contains(S.VISIBLE)):
                    continue
                role = (node.get_role_name() or "").lower()
                if role in SECRET_ROLES:
                    continue  # a password field and everything under it (shadow DOM text runs) is never read
                n_child = node.get_child_count()
            except Exception:  # noqa: BLE001
                continue
            kids: list[Any] = []
            for i in range(min(n_child, 2000)):
                try:
                    ch = node.get_child_at_index(i)
                except Exception:  # noqa: BLE001
                    continue
                if ch is not None:
                    kids.append(ch)
            walk = kids
            item: tuple[str, str] | None = None
            if role in READ_ROLES:
                text, walk = self._node_text(node, role, kids)
                if text:
                    item = (role, text)
            elif depth == 0 and is_popup:
                name = _norm(node.get_name() or "")
                if name:
                    item = ("dialog", name)
            if item is not None and item[1] not in seen:
                seen.add(item[1])
                r_, text = item
                pre = _text_prefix(r_)
                sep = 1 if items else 0
                room = max_chars - chars - sep - len(pre)  # what render(max_chars) can show of this line
                if len(text) > room:
                    text = _clip_text(r_, text, room)
                    truncated = True
                if text:
                    items.append((r_, text))
                    chars += sep + len(pre) + len(text)  # == len(render()) so far
                if truncated:
                    break
            for ch in reversed(walk):
                stack.append((ch, depth + 1, is_popup))
        return ScreenText(items, chars, truncated or bool(stack), (time.perf_counter() - t0) * 1000, total)

    def _node_text(self, node: Any, role: str, kids: list[Any]) -> tuple[str, list[Any]]:
        """A node's own visible text: its Text interface (unbound calls, see ``_candidate``), else its name, plus
        the children still to walk. Each embedded-object char (``\ufffc``) stands for one object child: one with a
        name that is not read on its own (a link, a button, an image) is spelled into the text; the others (a nested
        paragraph, a list) are left out and walked themselves. Inline text-leaf children already in the text are not
        walked again."""
        walk = kids
        text = ""
        ti = None
        try:
            ti = node.get_text_iface()
        except Exception:  # noqa: BLE001
            ti = None
        if ti is not None:
            try:
                T = self.Atspi.Text
                n = int(T.get_character_count(ti))
                if role == "terminal":
                    start = max(0, n - TERMINAL_TAIL)
                    text = T.get_text(ti, start, n)
                else:
                    text = T.get_text(ti, 0, min(n, TEXT_NODE_MAX * 2))
            except Exception:  # noqa: BLE001
                text = ""
        if text and OBJ_CHAR in text:
            if text.replace(OBJ_CHAR, "").strip() == "":
                return "", kids  # a pure container of child objects: the children are walked themselves
            text, walk = self._inline_children(text, kids)
        elif text.strip() and kids:
            walk = [k for k in kids if _role_of(k) not in TEXT_LEAF_ROLES]
        if not text and role not in ("entry", "text", "section"):
            try:
                text = node.get_name() or ""
            except Exception:  # noqa: BLE001
                text = ""
        if role == "terminal":
            lines = [ln.rstrip() for ln in text.splitlines()]
            while lines and not lines[-1]:
                lines.pop()
            return "\n".join(lines)[-TERMINAL_TAIL:], walk
        if "\n" in text:  # keep line structure (configs, code, multi-line labels); squeeze runs of spaces
            text = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines())
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
        else:
            text = _norm(text)
        return text[:TEXT_NODE_MAX], walk

    @staticmethod
    def _inline_children(text: str, kids: list[Any]) -> tuple[str, list[Any]]:
        """Spell the object children into ``text``; returns the text and the children left to walk."""
        parts = text.split(OBJ_CHAR)
        objs = kids if len(parts) - 1 == len(kids) else [k for k in kids if _role_of(k) not in TEXT_LEAF_ROLES]
        if len(parts) - 1 != len(objs):  # can't tell which child is which char: keep the text, walk the objects
            return text.replace(OBJ_CHAR, " "), objs
        out = [parts[0]]
        walk: list[Any] = []
        for ch, tail in zip(objs, parts[1:], strict=True):
            sub = ""
            r = _role_of(ch)
            try:
                if r not in READ_ROLES and r not in SECRET_ROLES:
                    sub = _norm(ch.get_name() or "")
            except Exception:  # noqa: BLE001
                sub = ""
            if not sub and r not in SECRET_ROLES:
                walk.append(ch)
            out.append(sub)
            out.append(tail)
        return "".join(out), walk

    def find_text(self, client: Client, quote: str, within: str | GRect | None = None) -> list[TextMatch]:
        """Find all visible, showing, non-secret occurrences of ``quote`` in ``client`` via raw ``Atspi.Text``.

        Verifies each hit via ``Atspi.Text.get_text(node, s, e)``, extracts global bounds via
        ``Atspi.Text.get_range_extents(..., CoordType.WINDOW)`` (falling back to ``get_character_extents`` /
        first-line extents for wrapped or unsupported ranges) + ``client.rect``, deduplicates Chromium's duplicate
        paragraph + text-leaf boxes by rect overlap, and drops off-screen hits.
        """
        return self._call(self._find_text, client, quote, within)

    def _find_text(self, client: Client, quote: str, within: str | GRect | None = None) -> list[TextMatch]:
        q_clean = _norm(quote)
        if not q_clean or self._client_private(client) or self._is_zero_cached(client):
            return []
        S = self.Atspi.StateType
        T = self.Atspi.Text
        apps = self._apps_for(client)
        if not apps:
            return []
        toolkit = ""
        version = ""
        try:
            toolkit = (apps[0].get_toolkit_name() or "").lower()
            version = apps[0].get_toolkit_version() or ""
        except Exception:  # noqa: BLE001
            pass
        base_geom_ok = not (toolkit == "gtk" and version.startswith("4"))
        for app in apps:  # wake Chromium/Electron's bridge (no-op for others)
            try:
                app.get_attributes()
            except Exception:  # noqa: BLE001
                pass
        popups, main = self._classify_frames(apps, client)
        screen_offset = self._screen_offset(main, client)
        within_rect = within if isinstance(within, GRect) else None
        within_str = _norm(within).lower() if isinstance(within, str) and within.strip() else ""
        q_low = q_clean.lower()

        word_matches: list[TextMatch] = []
        sub_matches: list[TextMatch] = []
        total = 0
        # (node, depth, is_popup, in_scope)
        stack: list[tuple[Any, int, bool, bool]] = [(f, 0, False, not within_str) for f in reversed(main)]
        stack += [(f, 0, True, not within_str) for f in reversed(popups)]
        while stack and total < self.max_nodes:
            node, depth, is_popup, in_scope = stack.pop()
            total += 1
            try:
                st = node.get_state_set()
                if depth > 0 and not (st.contains(S.SHOWING) and st.contains(S.VISIBLE)):
                    continue
                role = (node.get_role_name() or "").lower()
                if role in SECRET_ROLES:
                    continue  # never read or expose password fields or their children
                n_child = node.get_child_count()
            except Exception:  # noqa: BLE001
                continue

            node_in_scope = in_scope
            if not node_in_scope and within_str:
                try:
                    nm = _norm(node.get_name() or "").lower()
                    desc = _norm(node.get_description() or "").lower()
                except Exception:  # noqa: BLE001
                    nm, desc = "", ""
                if within_str in nm or within_str in desc or within_str == role:
                    node_in_scope = True

            if node_in_scope:
                ti = None
                try:
                    ti = node.get_text_iface()
                except Exception:  # noqa: BLE001
                    ti = None
                if ti is not None:
                    raw = ""
                    try:
                        n_chars = int(T.get_character_count(ti))
                        if n_chars > 0:
                            raw = T.get_text(ti, 0, min(n_chars, TEXT_FIND_MAX)) or ""
                    except Exception:  # noqa: BLE001
                        raw = ""
                    if raw:
                        w_spans, s_spans = _find_quote_spans(raw, q_clean)
                        w_set = set(w_spans)
                        match_geom_ok = base_geom_ok and not (is_popup and not client.xwayland)
                        for s_idx, e_idx in s_spans:
                            try:
                                verified = T.get_text(ti, s_idx, e_idx) or ""
                            except Exception:  # noqa: BLE001
                                continue
                            if _norm(verified).lower() != q_low:
                                continue
                            rect = self._text_range_rect(
                                ti, s_idx, e_idx, verified, client,
                                is_popup=is_popup, screen_offset=screen_offset,
                            )
                            if rect is None:
                                continue
                            if within_rect is not None and (
                                rect.intersect(within_rect) is None or not within_rect.contains(rect.center)
                            ):
                                continue
                            ctx = _norm(raw[max(0, s_idx - 24):min(len(raw), e_idx + 24)])[:80]
                            tm = TextMatch(
                                quote=verified,
                                rect=rect,
                                role=role,
                                context=ctx,
                                geom_ok=match_geom_ok,
                                is_popup=is_popup,
                                start_offset=s_idx,
                                end_offset=e_idx,
                            )
                            sub_matches.append(tm)
                            if (s_idx, e_idx) in w_set:
                                word_matches.append(tm)

            kids: list[Any] = []
            for i in range(min(n_child, 2000)):
                try:
                    ch = node.get_child_at_index(i)
                except Exception:  # noqa: BLE001
                    continue
                if ch is not None:
                    kids.append(ch)
            for ch in reversed(kids):
                stack.append((ch, depth + 1, is_popup, node_in_scope))

        chosen = word_matches if word_matches else sub_matches
        return _dedupe_text_matches(chosen)

    def _text_range_rect(
        self,
        ti: Any,
        s: int,
        e: int,
        verified: str,
        client: Client,
        *,
        is_popup: bool,
        screen_offset: tuple[int, int],
    ) -> GRect | None:
        T = self.Atspi.Text
        W = self.Atspi.CoordType.WINDOW
        SC = self.Atspi.CoordType.SCREEN

        def _valid(ext: Any) -> bool:
            return (
                ext is not None
                and int(ext.x) > INT_MIN + 1
                and int(ext.y) > INT_MIN + 1
                and int(ext.width) > 0
                and int(ext.height) > 0
            )

        def _char_first_line(coord_t: Any) -> GRect | None:
            x0 = y0 = x1 = y1 = 0
            have = False
            line_y = 0
            line_h = 1
            for idx in range(s, min(e, s + 64)):
                try:
                    ce = T.get_character_extents(ti, idx, coord_t)
                except Exception:  # noqa: BLE001
                    continue
                if not _valid(ce):
                    continue
                cx, cy, cw, ch = int(ce.x), int(ce.y), int(ce.width), int(ce.height)
                if not have:
                    have = True
                    x0, y0, x1, y1 = cx, cy, cx + cw, cy + ch
                    line_y, line_h = cy, max(1, ch)
                else:
                    if abs(cy - line_y) > max(6, line_h // 2):
                        break  # wrapped onto the next line: keep the first line segment
                    x0 = min(x0, cx)
                    y0 = min(y0, cy)
                    x1 = max(x1, cx + cw)
                    y1 = max(y1, cy + ch)
            if not have or x1 <= x0 or y1 <= y0:
                return None
            return GRect(x0, y0, x1 - x0, y1 - y0)

        def _extract(coord_t: Any) -> GRect | None:
            ext = None
            try:
                ext = T.get_range_extents(ti, s, e, coord_t)
            except Exception:  # noqa: BLE001
                ext = None
            if _valid(ext):
                rw, rh = int(ext.width), int(ext.height)
                if e - s > 1 and ("\n" in verified or rh > 36 or " " in verified):
                    try:
                        c0 = T.get_character_extents(ti, s, coord_t)
                        c_last = T.get_character_extents(ti, e - 1, coord_t)
                        if _valid(c0) and _valid(c_last) and abs(int(c_last.y) - int(c0.y)) > max(6, int(c0.height) // 2):
                            first_line = _char_first_line(coord_t)
                            if first_line is not None:
                                return first_line
                            return GRect(int(c0.x), int(c0.y), int(c0.width), int(c0.height))
                    except Exception:  # noqa: BLE001
                        pass
                return GRect(int(ext.x), int(ext.y), rw, rh)
            return _char_first_line(coord_t)

        g_rect: GRect | None = None
        if is_popup:
            r_sc = _extract(SC)
            if r_sc is not None:
                g_rect = r_sc.offset(screen_offset[0], screen_offset[1])
            else:
                r_w = _extract(W)
                if r_w is not None:
                    g_rect = r_w.offset(client.rect.x, client.rect.y)
            if g_rect is None:
                return None
            bounds = GRect(
                client.rect.x - _POPUP_MARGIN_PX,
                client.rect.y - _POPUP_MARGIN_PX,
                client.rect.w + 2 * _POPUP_MARGIN_PX,
                client.rect.h + 2 * _POPUP_MARGIN_PX,
            )
            hit = g_rect.intersect(bounds)
        else:
            r_w = _extract(W)
            if r_w is None:
                return None
            g_rect = r_w.offset(client.rect.x, client.rect.y)
            hit = g_rect.intersect(client.rect)
        if hit is None or hit.w < 2 or hit.h < 2:
            return None
        return hit

    def app_count(self) -> int:
        return self._call(lambda: self.Atspi.get_desktop(0).get_child_count())

    def find_rects(self, client: Client, roles: set[str], limit: int = 20) -> list[tuple[str, str, GRect]]:
        """Global rects of nodes with the given roles (any interactivity); used for bench ground truth."""
        return self._call(self._find_rects, client, roles, limit)

    def _find_rects(self, client: Client, roles: set[str], limit: int) -> list[tuple[str, str, GRect]]:
        W = self.Atspi.CoordType.WINDOW
        out: list[tuple[str, str, GRect]] = []
        stack = list(self._frames(self._apps_for(client), client))
        seen = 0
        while stack and len(out) < limit and seen < self.max_nodes:
            n = stack.pop()
            seen += 1
            try:
                role = n.get_role_name() or ""
                if role in roles:
                    comp = n.get_component_iface()
                    if comp is not None:
                        e = comp.get_extents(W)
                        out.append((role, n.get_name() or "",
                                    GRect(e.x, e.y, e.width, e.height).offset(client.rect.x, client.rect.y)))
                for i in range(n.get_child_count()):
                    ch = n.get_child_at_index(i)
                    if ch is not None:
                        stack.append(ch)
            except Exception:  # noqa: BLE001
                continue
        return out

    def close(self) -> None:
        self.invalidate_zero_cache()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ── reader thread ──
    def _apps_for(self, client: Client) -> list[Any]:
        desk = self.Atspi.get_desktop(0)
        out = []
        for i in range(desk.get_child_count()):
            try:
                app = desk.get_child_at_index(i)
                if app is not None and app.get_process_id() == client.pid:
                    out.append(app)
            except Exception:  # noqa: BLE001 - dead app on the bus
                continue
        return out

    def _classify_frames(self, apps: list[Any], client: Client) -> tuple[list[Any], list[Any]]:
        """Split an app's top-level accessible children into ``(popup_frames, main_frames)``.

        On Wayland/Hyprland, Chromium context menus (``xdg_popup``) appear as a second showing+visible top-level
        ``frame`` with an empty name (and ``ACTIVE`` state) alongside the main titled ``frame``. Returning both
        ensures open context menus are always walked first instead of dropped by the title matcher.
        """
        frames: list[Any] = []
        for app in apps:
            for j in range(app.get_child_count()):
                try:
                    f = app.get_child_at_index(j)
                except Exception:  # noqa: BLE001
                    continue
                if f is not None:
                    frames.append(f)
        if len(frames) <= 1:
            return [], frames
        S = self.Atspi.StateType
        SC = self.Atspi.CoordType.SCREEN
        title = _norm(client.title)

        def _frame_info(f: Any) -> tuple[bool, bool, str, str, int, int]:
            try:
                st = f.get_state_set()
                showing = bool(st.contains(S.SHOWING) and st.contains(S.VISIBLE))
                active = bool(st.contains(S.ACTIVE))
            except Exception:  # noqa: BLE001
                showing, active = False, False
            try:
                role = (f.get_role_name() or "").lower()
            except Exception:  # noqa: BLE001
                role = ""
            try:
                fname = _norm(f.get_name() or "")
            except Exception:  # noqa: BLE001
                fname = ""
            size_err = 10**9
            pos_err = 10**9
            try:
                comp = f.get_component_iface()
                if comp is not None:
                    e = comp.get_extents(SC)
                    if e.width > 1 and e.height > 1:
                        size_err = abs(int(e.width) - client.rect.w) + abs(int(e.height) - client.rect.h)
                    if e.x > INT_MIN + 1 and e.y > INT_MIN + 1:
                        pos_err = abs(int(e.x) - client.rect.x) + abs(int(e.y) - client.rect.y)
            except Exception:  # noqa: BLE001
                pass
            return showing, active, role, fname, size_err, pos_err

        info = {id(f): _frame_info(f) for f in frames}

        def _main_key(f: Any) -> tuple[int, int, int, int, int, int]:
            showing, active, _role, fname, size_err, pos_err = info[id(f)]
            exact = bool(title and fname == title)
            size_match = size_err <= 40
            return (0 if showing else 1, 0 if size_match else 1, 0 if active else 1, 0 if exact else 1, size_err, pos_err)

        named = [
            f for f in frames
            if title and info[id(f)][3] and (
                info[id(f)][3] in title or title in info[id(f)][3]
            )
        ]
        if named:
            main = [min(named, key=_main_key)]
        else:
            titled_non_notif = [f for f in frames if info[id(f)][3] and info[id(f)][2] != "notification"]
            non_notif = [f for f in frames if info[id(f)][2] != "notification"]
            pool = titled_non_notif or non_notif or frames
            main = [min(pool, key=_main_key)]
        main_ids = {id(f) for f in main}
        popups: list[Any] = []
        for f in frames:
            if id(f) in main_ids:
                continue
            showing, _active, role, fname, _size_err, _pos_err = info[id(f)]
            if not showing or role == "notification":
                continue
            # Unnamed top-level "frame" is Chromium's xdg_popup context menu; a titled sibling "frame" is another
            # main window of the same PID and must never be swept into popup_frames.
            if role in POPUP_FRAME_ROLES or (role == "frame" and not fname):
                popups.append(f)
        return popups, main

    def _frames(self, apps: list[Any], client: Client) -> list[Any]:
        popups, main = self._classify_frames(apps, client)
        return [*popups, *main]

    def _screen_offset(self, main_frames: list[Any], client: Client) -> tuple[int, int]:
        """Delta from ``CoordType.SCREEN`` to Hyprland global px, calibrated from the main frame.

        Cancels both Chromium Wayland's ``(0, 0)``-origin SCREEN coords and Qt Wayland's monitor-origin offsets,
        while staying ``(0, 0)`` when SCREEN is already global (XWayland / X11).
        """
        if main_frames:
            try:
                comp = main_frames[0].get_component_iface()
                if comp is not None:
                    e_s = comp.get_extents(self.Atspi.CoordType.SCREEN)
                    if e_s.x > INT_MIN + 1 and e_s.y > INT_MIN + 1:
                        return client.rect.x - e_s.x, client.rect.y - e_s.y
            except Exception:  # noqa: BLE001
                pass
        return client.rect.x, client.rect.y

    def _popup_union_rect(self, popup_frames: list[Any], client: Client,
                          screen_offset: tuple[int, int]) -> GRect | None:
        if not popup_frames:
            return None
        SC = self.Atspi.CoordType.SCREEN
        W = self.Atspi.CoordType.WINDOW
        bounds = GRect(
            client.rect.x - _POPUP_MARGIN_PX,
            client.rect.y - _POPUP_MARGIN_PX,
            client.rect.w + 2 * _POPUP_MARGIN_PX,
            client.rect.h + 2 * _POPUP_MARGIN_PX,
        )
        union: GRect | None = None
        for pf in popup_frames:
            try:
                comp = pf.get_component_iface()
                if comp is None:
                    continue
                e = comp.get_extents(SC)
                if e.x > INT_MIN + 1 and e.y > INT_MIN + 1 and e.width > 1 and e.height > 1:
                    r = GRect(e.x + screen_offset[0], e.y + screen_offset[1], e.width, e.height)
                else:
                    ew = comp.get_extents(W)
                    if ew.x <= INT_MIN + 1 or ew.y <= INT_MIN + 1 or ew.width <= 1 or ew.height <= 1:
                        continue
                    r = GRect(ew.x + client.rect.x, ew.y + client.rect.y, ew.width, ew.height)
                if r.intersect(bounds) is None:
                    continue
                if union is None:
                    union = r
                else:
                    x0, y0 = min(union.x, r.x), min(union.y, r.y)
                    x1, y1 = max(union.x2, r.x2), max(union.y2, r.y2)
                    union = GRect(x0, y0, x1 - x0, y1 - y0)
            except Exception:  # noqa: BLE001
                continue
        return union

    def _read(self, client: Client, wake: bool, commit_if: Any = None) -> ReadResult:
        t0 = time.perf_counter()
        if self._client_private(client):
            with self._lock:
                if commit_if is None or commit_if():
                    self._refs = {}
                    self._read_gen += 1
                    committed_gen = self._read_gen
                else:
                    committed_gen = -1
            h = screen_hash(client, [])
            return ReadResult([], 0, h, (time.perf_counter() - t0) * 1000, 0, "", "", "",
                              read_gen=committed_gen, popup_rect=None)
        if self._is_zero_cached(client):
            with self._lock:
                self.zero_cache_hits += 1
                if commit_if is None or commit_if():
                    self._refs = {}
                    self._read_gen += 1
                    committed_gen = self._read_gen
                else:
                    committed_gen = -1
            h = screen_hash(client, [])
            return ReadResult([], 0, h, (time.perf_counter() - t0) * 1000, 0, "", "", "",
                              read_gen=committed_gen, popup_rect=None)
        apps = self._apps_for(client)
        toolkit = ""
        app_name = ""
        version = ""
        if apps:
            try:
                toolkit = (apps[0].get_toolkit_name() or "").lower()
                app_name = apps[0].get_name() or ""
                version = apps[0].get_toolkit_version() or ""
            except Exception:  # noqa: BLE001
                pass
        rounds = 0
        cands: list[Candidate] = []
        total = 0
        popup_rect: GRect | None = None
        cls_low = (client.cls or "").lower()
        cls_chromium = any(k in cls_low for k in CHROMIUM_TOOLKITS)
        while True:
            rounds += 1
            if wake:
                # Chromium/Electron enable their AT-SPI bridge only after a GetAttributes on the application
                # object; until then get_child_at_index() returns None (verified with Chrome in the nested session).
                for app in apps:
                    try:
                        app.get_attributes()
                    except Exception:  # noqa: BLE001
                        pass
            popup_frames, main_frames = self._classify_frames(apps, client)
            screen_offset = self._screen_offset(main_frames, client)
            popup_rect = self._popup_union_rect(popup_frames, client, screen_offset)
            cands, total, refs = self._walk(
                main_frames, client, popup_frames=popup_frames, screen_offset=screen_offset,
            )
            chromium = cls_chromium or any(k in toolkit or k in app_name.lower() for k in CHROMIUM_TOOLKITS)
            # Chromium/Electron build their tree lazily after the first AT-SPI touch: re-walk (double wake).
            # Non-Chromium apps with no AT-SPI PID on the desktop at all (e.g. foot, games, Wine) have nothing
            # to wake, so skip the 80 + 160 ms lazy-wake sleeps immediately.
            if not wake or cands or rounds >= 3 or not (chromium or (bool(apps) and total <= 2)):
                break
            time.sleep(0.08 * rounds)
            apps = self._apps_for(client) or apps
        if not cands and total <= 2 and wake and not (cls_chromium or any(k in toolkit or k in app_name.lower() for k in CHROMIUM_TOOLKITS)):
            # Confirmed zero-AT-SPI app (e.g. Blender, games, Wine/Proton): avoid 80ms + 160ms retries on every click.
            self._mark_zero_cached(client)
        elif cands:
            key = self._zero_key(client)
            with self._lock:
                if hasattr(self, "_zero_cache"):
                    self._zero_cache.pop(key, None)
                if hasattr(self, "_zero_strikes"):
                    self._zero_strikes.pop(key, None)
        with self._lock:
            if commit_if is None or commit_if():
                self._refs = refs
                self._read_gen += 1
                committed_gen = self._read_gen
            else:
                committed_gen = -1
        h = screen_hash(client, cands)
        return ReadResult(cands, total, h, (time.perf_counter() - t0) * 1000, rounds, app_name, toolkit, version,
                          read_gen=committed_gen, popup_rect=popup_rect)

    def _walk(self, frames: list[Any], client: Client, *, popup_frames: list[Any] | None = None,
              screen_offset: tuple[int, int] = (0, 0)) -> tuple[list[Candidate], int, dict[int, Any]]:
        Atspi = self.Atspi
        S = Atspi.StateType
        W = Atspi.CoordType.WINDOW
        cands: list[Candidate] = []
        refs: dict[int, Any] = {}
        seen_rects: set[tuple[str, tuple[int, int, int, int]]] = set()
        total = 0
        # (node, depth, row context, index of the enclosing table-cell candidate or -1, is_popup)
        # Push main frames first, popup frames last (top of LIFO stack) so open context menus are walked first.
        stack: list[tuple[Any, int, str, int, bool]] = [(f, 0, "", -1, False) for f in reversed(frames)]
        for pf in reversed(popup_frames or []):
            stack.append((pf, 0, "", -1, True))
        wrapped: dict[int, list[int]] = {}  # table-cell candidate -> candidates found inside it
        while stack and total < self.max_nodes:
            node, depth, ctx, cell, is_popup = stack.pop()
            total += 1
            try:
                st = node.get_state_set()
                if not (st.contains(S.SHOWING) and st.contains(S.VISIBLE)) and depth > 0:
                    continue  # hidden / offscreen subtree: prune it whole
                role = node.get_role_name() or ""
                n_child = node.get_child_count()
            except Exception:  # noqa: BLE001 - node vanished mid-walk
                continue
            if role in ROW_ROLES:
                ctx = self._row_label(node) or ctx
            child_cell = cell
            if role in INTERACTIVE_ROLES:
                c = self._candidate(
                    node, role, st, client, W, S, is_popup=is_popup, screen_offset=screen_offset,
                )
                if c is not None:
                    if is_popup and not client.xwayland:
                        c.pointer_ok = False
                    key = (c.role, (c.rect.x, c.rect.y, c.rect.w, c.rect.h))
                    if key not in seen_rects:
                        seen_rects.add(key)
                        c.id = len(cands)
                        c.context = ctx if ctx != c.name else ""
                        refs[c.id] = node
                        cands.append(c)
                        if cell >= 0:
                            wrapped.setdefault(cell, []).append(c.id)
                        if role == "table cell":
                            child_cell = c.id
                    if role in ("push button", "button", "link", "menu item") and n_child <= 3:
                        continue  # label/icon children add nothing but duplicates
            doc_children: list[Any] = []
            other_children: list[Any] = []
            for i in range(min(n_child, 2000)):
                try:
                    ch = node.get_child_at_index(i)
                except Exception:  # noqa: BLE001
                    continue
                if ch is None:
                    continue
                try:
                    ch_role = ch.get_role_name() or ""
                except Exception:  # noqa: BLE001
                    ch_role = ""
                if ch_role in DOCUMENT_ROLES:
                    doc_children.append(ch)
                else:
                    other_children.append(ch)
            # Push web document subtrees first (bottom of LIFO stack) so sibling browser chrome
            # (tab strip, toolbar, address bar) is always walked before deep page DOM nodes hit max_nodes.
            for ch in reversed(doc_children):
                stack.append((ch, depth + 1, ctx, child_cell, is_popup))
            for ch in reversed(other_children):
                stack.append((ch, depth + 1, ctx, child_cell, is_popup))
        cands, refs = _drop_wrapper_cells(cands, refs, wrapped)
        if popup_frames and not client.xwayland:
            _mark_popup_geometry_untrusted(cands)
        return cands, total, refs

    def _row_label(self, node: Any) -> str:
        name = _norm(node.get_name() or "")
        if name:
            return name[:60]
        parts: list[str] = []
        try:
            for i in range(min(node.get_child_count(), 6)):
                ch = node.get_child_at_index(i)
                t = _norm(ch.get_name() or "") if ch is not None else ""
                if t and not t.lower().startswith("select ") and t not in parts:
                    parts.append(t)
                if len(parts) >= 3:
                    break
        except Exception:  # noqa: BLE001
            pass
        return " · ".join(parts)[:60]

    def _candidate(self, node: Any, role: str, st: Any, client: Client, W: Any, S: Any, *,
                   is_popup: bool = False, screen_offset: tuple[int, int] = (0, 0)) -> Candidate | None:
        comp = node.get_component_iface()
        if comp is None:
            return None
        if is_popup:
            e_s = comp.get_extents(self.Atspi.CoordType.SCREEN)
            if e_s.x > INT_MIN + 1 and e_s.y > INT_MIN + 1 and e_s.width > 1 and e_s.height > 1:
                r: GRect | None = GRect(
                    e_s.x + screen_offset[0], e_s.y + screen_offset[1], e_s.width, e_s.height,
                )
            else:
                e = comp.get_extents(W)
                if e.x <= INT_MIN + 1 or e.y <= INT_MIN + 1 or e.width <= 1 or e.height <= 1:
                    return None
                r = GRect(e.x, e.y, e.width, e.height).offset(client.rect.x, client.rect.y)
            bounds = GRect(
                client.rect.x - _POPUP_MARGIN_PX,
                client.rect.y - _POPUP_MARGIN_PX,
                client.rect.w + 2 * _POPUP_MARGIN_PX,
                client.rect.h + 2 * _POPUP_MARGIN_PX,
            )
            if r.intersect(bounds) is None or r.w < 2 or r.h < 2:
                return None
        else:
            e = comp.get_extents(W)
            if e.x <= INT_MIN + 1 or e.y <= INT_MIN + 1 or e.width <= 1 or e.height <= 1:
                return None
            r = GRect(e.x, e.y, e.width, e.height).offset(client.rect.x, client.rect.y)
            r = r.intersect(client.rect)
            if r is None or r.w < 2 or r.h < 2:
                return None  # entirely outside its window (scrolled away / bogus extents)
        name = _norm(node.get_name() or "")
        if not name:
            name = _norm(node.get_description() or "")
        if not name:
            name = self._child_text(node)
        value = ""
        if role in TEXT_ROLES and role not in SECRET_ROLES:
            ti = node.get_text_iface()
            if ti is not None:
                try:
                    # get_text_iface() returns the Accessible itself, whose own get_text() shadows Atspi.Text's:
                    # call the interface methods unbound (ti.get_text(0, 40) raises TypeError -> value was always "")
                    T = self.Atspi.Text
                    value = _norm(T.get_text(ti, 0, min(40, T.get_character_count(ti))))
                except Exception:  # noqa: BLE001
                    value = ""
        if not value and role in VALUE_ROLES:
            vi = node.get_value_iface()
            if vi is not None:
                try:
                    V = self.Atspi.Value
                    cur = float(V.get_current_value(vi))
                    lo = float(V.get_minimum_value(vi))
                    hi = float(V.get_maximum_value(vi))
                    if hi > lo:
                        pct = max(0, min(100, round(((cur - lo) / (hi - lo)) * 100)))
                        value = f"{pct}%"
                    else:
                        value = f"{cur:g}"
                except Exception:  # noqa: BLE001
                    value = ""
        states = []
        for s_name, s in (("focused", S.FOCUSED), ("checked", S.CHECKED), ("selected", S.SELECTED),
                          ("expanded", S.EXPANDED), ("disabled", None)):
            if s is not None and st.contains(s):
                states.append(s_name)
        if not st.contains(S.ENABLED) and not st.contains(S.SENSITIVE):
            states.append("disabled")
        actions: list[str] = []
        ai = node.get_action_iface()
        if ai is not None:
            try:
                actions = [ai.get_action_name(k) for k in range(min(ai.get_n_actions(), 6))]
            except Exception:  # noqa: BLE001
                actions = []
        return Candidate(-1, role, name[:60], r, value, tuple(states), tuple(a for a in actions if a))

    def _child_text(self, node: Any) -> str:
        try:
            for i in range(min(node.get_child_count(), 4)):
                ch = node.get_child_at_index(i)
                if ch is None:
                    continue
                t = _norm(ch.get_name() or "")
                if t:
                    return t
        except Exception:  # noqa: BLE001
            pass
        return ""

    def _activate(self, candidate_id: int, action_name: str, expected_gen: int | None = None) -> str:
        with self._lock:
            if expected_gen is not None and expected_gen >= 0 and self._read_gen != expected_gen:
                raise LookupError(f"stale a11y refs (expected gen {expected_gen}, current {self._read_gen})")
            node = self._refs.get(candidate_id)
        if node is None:
            raise LookupError(f"candidate {candidate_id} is not in the latest observation")
        if action_name == "focus":
            # text fields: their AT-SPI "activate" action means *Enter* (GTK submits the dialog), so focus instead
            try:
                comp = node.get_component_iface()
                ok = comp is not None and comp.grab_focus()
            except Exception as e:  # noqa: BLE001 - GTK4 answers GrabFocus with an AT-SPI error
                raise LookupError(f"candidate {candidate_id}: GrabFocus failed ({e})") from None
            if not ok:
                raise LookupError(f"candidate {candidate_id} does not support GrabFocus")
            return "focus"
        try:
            ai = node.get_action_iface()
            n_actions = ai.get_n_actions() if ai is not None else 0
            if ai is None or n_actions == 0:
                raise LookupError(f"candidate {candidate_id} exposes no AT-SPI action")
            names = [ai.get_action_name(k) for k in range(n_actions)]
            idx = pick_action(names, action_name)
            if idx is None:
                raise LookupError(f"candidate {candidate_id} has no activating action in {names}")
            ok = ai.do_action(idx)
        except LookupError:
            raise
        except Exception as e:  # noqa: BLE001 - AT-SPI D-Bus / GError / dead node -> pointer click fallback
            raise LookupError(f"candidate {candidate_id}: AT-SPI action failed ({e})") from None
        if not ok:
            raise LookupError(f"candidate {candidate_id}: do_action({names[idx]!r}) returned false")
        return names[idx]

    def _set_value(self, candidate_id: int, percent: float, expected_gen: int | None = None) -> str:
        with self._lock:
            if expected_gen is not None and expected_gen >= 0 and self._read_gen != expected_gen:
                raise LookupError(f"stale a11y refs (expected gen {expected_gen}, current {self._read_gen})")
            node = self._refs.get(candidate_id)
        if node is None:
            raise LookupError(f"candidate {candidate_id} is not in the latest observation")
        vi = node.get_value_iface()
        if vi is None:
            raise LookupError(f"candidate {candidate_id} exposes no AT-SPI Value interface")
        V = self.Atspi.Value
        try:
            lo = float(V.get_minimum_value(vi))
            hi = float(V.get_maximum_value(vi))
        except Exception as e:  # noqa: BLE001
            raise LookupError(f"candidate {candidate_id}: failed reading Value bounds ({e})") from None
        if hi <= lo:
            raise LookupError(f"candidate {candidate_id}: invalid Value range [{lo}, {hi}]")
        pct = max(0.0, min(100.0, float(percent)))
        target = lo + (pct / 100.0) * (hi - lo)
        try:
            ok = bool(V.set_current_value(vi, target))
        except Exception as e:  # noqa: BLE001
            raise LookupError(f"candidate {candidate_id}: set_current_value failed ({e})") from None
        if not ok:
            raise LookupError(f"candidate {candidate_id}: set_current_value returned false")
        tol = max(0.05 * (hi - lo), 1e-3)

        def applied() -> bool:
            try:
                return abs(float(V.get_current_value(vi)) - target) <= tol
            except Exception:  # noqa: BLE001
                return False

        if not _soon(applied, within_s=0.12, step_s=0.015):
            raise LookupError(f"candidate {candidate_id}: slider ignored AT-SPI set_current_value")
        return f"set_value {round(pct)}%"

    def _read_value_percent(self, candidate_id: int, expected_gen: int | None = None) -> float | None:
        with self._lock:
            if expected_gen is not None and expected_gen >= 0 and self._read_gen != expected_gen:
                return None
            node = self._refs.get(candidate_id)
        if node is None:
            return None
        vi = node.get_value_iface()
        if vi is None:
            return None
        V = self.Atspi.Value
        try:
            cur = float(V.get_current_value(vi))
            lo = float(V.get_minimum_value(vi))
            hi = float(V.get_maximum_value(vi))
        except Exception:  # noqa: BLE001
            return None
        if hi <= lo:
            return None
        return max(0.0, min(100.0, ((cur - lo) / (hi - lo)) * 100.0))


def _find_quote_spans(raw: str, quote: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return ``(word_boundary_spans, all_spans)`` for case-insensitive whitespace-normalized matches of ``quote``."""
    parts = quote.strip().split()
    if not parts:
        return [], []
    pat = r"\s+".join(re.escape(p) for p in parts)
    first_alnum = parts[0][0].isalnum()
    last_alnum = parts[-1][-1].isalnum()
    word_spans: list[tuple[int, int]] = []
    all_spans: list[tuple[int, int]] = []
    for m in re.finditer(pat, raw, re.IGNORECASE):
        s, e = m.start(), m.end()
        all_spans.append((s, e))
        left_ok = (not first_alnum) or s == 0 or not raw[s - 1].isalnum()
        right_ok = (not last_alnum) or e >= len(raw) or not raw[e].isalnum()
        if left_ok and right_ok:
            word_spans.append((s, e))
    return word_spans, all_spans


def _rects_overlap_dup(a: GRect, b: GRect) -> bool:
    inter = a.intersect(b)
    if inter is not None and (inter.area / max(1, min(a.area, b.area))) >= 0.5:
        return True
    return abs(a.center.x - b.center.x) <= 4 and abs(a.center.y - b.center.y) <= 4


def _dedupe_text_matches(matches: list[TextMatch]) -> list[TextMatch]:
    """Deduplicate Chromium's duplicate paragraph + text-leaf hits by rect overlap, keeping the tighter leaf box
    in original reading-order position."""
    kept: list[TextMatch] = []
    for m in matches:
        replaced = False
        for i, prev in enumerate(kept):
            if _rects_overlap_dup(m.rect, prev.rect):
                if m.rect.area < prev.rect.area or (
                    m.rect.area == prev.rect.area and m.role in TEXT_LEAF_ROLES and prev.role not in TEXT_LEAF_ROLES
                ):
                    kept[i] = m
                replaced = True
                break
        if not replaced:
            kept.append(m)
    return kept


def _soon(check: Any, within_s: float = 0.15, step_s: float = 0.015) -> bool:
    """Chromium applies an AT-SPI selection/caret change asynchronously (read back as unchanged at once, done ~50 ms
    later on the form fixture, 2026-12-14): poll briefly before calling it refused."""
    end = time.monotonic() + within_s
    while True:
        if check():
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(step_s)


ACTIVATE_NAMES = ("click", "press", "activate", "dodefault", "jump", "toggle", "open", "select")


def _mark_popup_geometry_untrusted(cands: list[Candidate]) -> None:
    """While a popup surface is open on Wayland, menu entries' rects are guesses: the client never learns where the
    compositor placed its ``xdg_popup``, and some toolkits also mirror the open menu inside the main window's tree at a
    second, equally wrong position (nested Chrome 2026-12-16: a pointer click on one copy's "Mute site" rect landed on
    "Pin"). Their clicks are grounded with Tier 2 vision instead (popup-frame candidates are already marked)."""
    for c in cands:
        if c.role in MENU_ITEM_ROLES:
            c.pointer_ok = False


def _drop_wrapper_cells(cands: list[Candidate], refs: dict[int, Any],
                        wrapped: dict[int, list[int]]) -> tuple[list[Candidate], dict[int, Any]]:
    """A table cell that just wraps one control of the same name ("Open" cell around the "Open" link) is noise that
    splits the decider's probability mass: keep the control, drop the cell. Ids are renumbered densely."""
    drop = {cell for cell, inner in wrapped.items() if any(cands[i].name == cands[cell].name for i in inner)}
    if not drop:
        return cands, refs
    out: list[Candidate] = []
    new_refs: dict[int, Any] = {}
    for c in cands:
        if c.id in drop:
            continue
        node = refs[c.id]
        c.id = len(out)
        new_refs[c.id] = node
        out.append(c)
    return out, new_refs


def pick_action(names: list[str], preferred: str = "") -> int | None:
    low = [n.lower() for n in names]
    if preferred and preferred.lower() in low:
        return low.index(preferred.lower())
    for want in ACTIVATE_NAMES:
        if want in low:
            return low.index(want)
    return None


def screen_hash(client: Client | None, cands: list[Candidate]) -> str:
    h = hashlib.sha1()
    if client is not None:
        h.update(f"{client.address}|{client.rect.as_list()}".encode())
    for c in sorted(cands, key=lambda c: (c.rect.y // 8, c.rect.x // 8, c.role, c.name)):
        h.update(f"{c.role}|{c.name}|{c.value}|{c.rect.x // 8},{c.rect.y // 8},{c.rect.w // 8},{c.rect.h // 8}|"
                 f"{','.join(c.states)}".encode())
    return h.hexdigest()[:16]


_WORD = re.compile(r"[a-z0-9]+")


def _chrome_priority(c: Candidate) -> int:
    """Prioritize open popup menu items and top-level browser chrome ahead of deep page DOM links."""
    role = c.role.lower()
    if role in MENU_ITEM_ROLES:
        return 3
    if role in TAB_ROLES:
        return 2
    if role in TOOLBAR_ROLES:
        return 1
    if role in ("entry", "combo box", "search box"):
        nl = f"{c.name} {c.context}".lower()
        if any(h in nl for h in _ADDRESS_HINTS):
            return 1
    return 0


def prune(cands: list[Candidate], instruction: str = "", cap: int = 150) -> list[Candidate]:
    """Keep at most ``cap`` candidates (Decisions API choice limit is 255).

    With an instruction, keep candidates sharing the most content words with it first, prioritizing top-level
    browser chrome (``page tab``, ``tool bar``, address bar ``entry``) ahead of deep page DOM links so tabs are
    never crowded out by large web pages. Ids are preserved (they key the AT-SPI refs).
    """
    usable = [c for c in cands if "disabled" not in c.states]
    if len(usable) <= cap:
        return usable
    raw_words = set(_WORD.findall(instruction.lower()))
    words = raw_words - _PRUNE_STOPWORDS or raw_words

    def key(c: Candidate) -> tuple[int, int, int]:
        cw = set(_WORD.findall(f"{c.name} {c.value} {c.role} {c.context}".lower()))
        hits = len(words & cw)
        chrome = _chrome_priority(c)
        # Word matches come first (with browser chrome winning ties); among non-matching controls, browser chrome
        # (tabs, toolbar, address bar) always beats deep page content links.
        return (-hits, -chrome, c.id)

    ranked = sorted(usable, key=key)[:cap]
    return sorted(ranked, key=lambda c: c.id)
