"""Lightweight Streamable HTTP MCP client for a local Chrome Control bridge (127.0.0.1:8793/mcp).

Strictly gated behind ``Tier0Router.allow_external`` so isolated / nested tests never touch the live browser.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

DEFAULT_CHROME_MCP_URL = "http://127.0.0.1:8793/mcp"
_WORD_RE = re.compile(r"[a-z0-9]+")

_ORDINALS: dict[str, int] = {
    "1": 1, "1st": 1, "first": 1, "one": 1,
    "2": 2, "2nd": 2, "second": 2, "two": 2,
    "3": 3, "3rd": 3, "third": 3, "three": 3,
    "4": 4, "4th": 4, "fourth": 4, "four": 4,
    "5": 5, "5th": 5, "fifth": 5, "five": 5,
    "6": 6, "6th": 6, "sixth": 6, "six": 6,
    "7": 7, "7th": 7, "seventh": 7, "seven": 7,
    "8": 8, "8th": 8, "eighth": 8, "eight": 8,
    "9": 9, "9th": 9, "ninth": 9, "nine": 9,
    "10": 10, "10th": 10, "tenth": 10, "ten": 10,
}


class ChromeBridgeError(RuntimeError):
    pass


@dataclass(frozen=True)
class ChromeTab:
    tab_id: int
    window_id: int
    index: int
    active: bool
    title: str
    url: str
    status: str = ""
    blocked: bool = False
    audible: bool = False


def _parse_mcp_body(content_type: str, body: str) -> dict[str, Any]:
    """Decode either Streamable HTTP SSE (``text/event-stream``) or plain JSON-RPC response body."""
    ct = (content_type or "").lower()
    if "text/event-stream" in ct or body.lstrip().startswith("event:") or body.lstrip().startswith("data:"):
        last: dict[str, Any] | None = None
        for line in body.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                last = obj
                if "result" in obj or "error" in obj:
                    return obj
        if last is not None:
            return last
        raise ChromeBridgeError("Chrome bridge returned an empty event stream")
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as e:
        raise ChromeBridgeError(f"Chrome bridge returned invalid JSON: {e}") from None
    if not isinstance(obj, dict):
        raise ChromeBridgeError("Chrome bridge returned unexpected payload")
    return obj


class ChromeBridge:
    """Minimal Streamable HTTP client for ``chrome_list_tabs`` and ``chrome_switch_tab``."""

    def __init__(self, url: str | None = None, timeout: float = 2.0, cache_ttl_s: float = 2.0) -> None:
        self.url = url or os.environ.get("POPOFF_CHROME_MCP_URL") or DEFAULT_CHROME_MCP_URL
        self.timeout = timeout
        self.cache_ttl_s = cache_ttl_s
        self._session_id: str | None = None
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._tabs_cache: tuple[float, list[ChromeTab], int | None] | None = None

    def _post(self, payload: dict[str, Any], session_id: str | None = None,
              timeout: float | None = None) -> tuple[int, dict[str, str], str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout if timeout is None else timeout) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, hdrs, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            hdrs = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
            return e.code, hdrs, body
        except (urllib.error.URLError, TimeoutError, OSError):
            raise ChromeBridgeError("Chrome bridge isn't reachable") from None

    def _ensure_session(self) -> str:
        if self._session_id:
            return self._session_id
        st, hdrs, body = self._post({
            "jsonrpc": "2.0",
            "id": next(self._ids),
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "popoff", "version": "0.1"},
            },
        })
        if st >= 400:
            raise ChromeBridgeError(f"Chrome bridge init failed (HTTP {st})")
        sid = hdrs.get("mcp-session-id")
        if not sid:
            # Stateless server fallback (still valid if no session id required)
            self._session_id = ""
            return ""
        self._session_id = sid
        # Best-effort initialized notification
        try:
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, session_id=sid)
        except ChromeBridgeError:
            pass
        return sid

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None,
                  *, timeout: float | None = None) -> Any:
        args = arguments or {}
        for attempt in range(2):
            sid = self._ensure_session()
            st, hdrs, body = self._post(
                {
                    "jsonrpc": "2.0",
                    "id": next(self._ids),
                    "method": "tools/call",
                    "params": {"name": name, "arguments": args},
                },
                session_id=sid or None,
                timeout=timeout,
            )
            if st in (400, 404) and attempt == 0 and self._session_id is not None:
                # Session expired or bridge restarted: re-initialize once and retry.
                self._session_id = None
                continue
            if st >= 400:
                raise ChromeBridgeError(f"Chrome bridge error (HTTP {st})")
            msg = _parse_mcp_body(hdrs.get("content-type", ""), body)
            if "error" in msg:
                err = msg["error"]
                detail = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                raise ChromeBridgeError(f"Chrome bridge error: {detail}")
            result = msg.get("result") or {}
            content = result.get("content") or []
            text = ""
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text += str(block.get("text") or "")
            if result.get("isError"):
                raise ChromeBridgeError(text.strip() or f"Chrome tool {name} failed")
            if not text.strip():
                return {}
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"text": text}
        raise ChromeBridgeError("Chrome bridge session failed")

    def invalidate_cache(self) -> None:
        with self._lock:
            self._tabs_cache = None

    def cached_tabs(self) -> tuple[list[ChromeTab], int | None] | None:
        with self._lock:
            if self._tabs_cache is None:
                return None
            ts, tabs, wid = self._tabs_cache
            if (time.monotonic() - ts) > self.cache_ttl_s:
                self._tabs_cache = None
                return None
            return list(tabs), wid

    def prewarm_tabs(self) -> bool:
        """Best-effort background fetch to populate the short TTL tab cache before speech finalizes."""
        if self.cached_tabs() is not None:
            return False
        try:
            self.list_tabs(use_cache=False)
            return True
        except ChromeBridgeError:
            return False

    def list_tabs(self, window_id: int | None = None, *, use_cache: bool = False) -> tuple[list[ChromeTab], int | None]:
        if use_cache and window_id is None:
            cached = self.cached_tabs()
            if cached is not None:
                return cached
        args: dict[str, Any] = {}
        if window_id is not None:
            args["window_id"] = int(window_id)
        data = self.call_tool("chrome_list_tabs", args)
        if not isinstance(data, dict):
            raise ChromeBridgeError("Unexpected response from Chrome tab list")
        focused_wid = data.get("focused_window_id")
        raw_tabs = data.get("tabs") or []
        tabs: list[ChromeTab] = []
        for i, t in enumerate(raw_tabs):
            if not isinstance(t, dict) or t.get("tab_id") is None:
                continue
            tabs.append(ChromeTab(
                tab_id=int(t["tab_id"]),
                window_id=int(t.get("window_id") or 0),
                index=int(t.get("index", i)),
                active=bool(t.get("active", False)),
                title=str(t.get("title") or ""),
                url=str(t.get("url") or ""),
                status=str(t.get("status") or ""),
                blocked=bool(t.get("blocked", False)),
                audible=bool(t.get("audible", False)),
            ))
        wid = int(focused_wid) if focused_wid is not None else None
        if window_id is None:
            with self._lock:
                self._tabs_cache = (time.monotonic(), list(tabs), wid)
        return tabs, wid

    def switch_tab(self, tab_id: int) -> dict[str, Any]:
        self.invalidate_cache()
        res = self.call_tool("chrome_switch_tab", {"tab_id": int(tab_id)})
        return res if isinstance(res, dict) else {"ok": True}


def _clean_tab_query(query: str) -> str:
    q = " ".join(query.strip().split())
    q = re.sub(r"\s+in\s+(?:google\s+)?chrome\s*$", "", q, flags=re.I)
    q = re.sub(r"\s+on\s+(?:google\s+)?chrome\s*$", "", q, flags=re.I)
    q = re.sub(r"^(?:the|a|an|my)\s+", "", q, flags=re.I)
    q = re.sub(r"\s+tab\s*$", "", q, flags=re.I)
    q = re.sub(r"^tab\s+", "", q, flags=re.I)
    return q.strip()


def _parse_tab_selector(query: str, index: int | None) -> tuple[str | None, int | None]:
    """Detect ordinal/relative tab selection (``('rel', 'next'|'prev'|'last')`` or ``('index', 1-based)``)."""
    if index is not None:
        return ("index", int(index))
    c = _clean_tab_query(query).lower()
    if c in ("next", "next one"):
        return ("rel", 1)
    if c in ("previous", "prev"):
        return ("rel", -1)
    if c in ("last", "final", "rightmost"):
        return ("rel", 0)
    if c in _ORDINALS:
        return ("index", _ORDINALS[c])
    if c.isdigit():
        return ("index", int(c))
    return (None, None)


def _host_labels(url: str) -> tuple[str, list[str]]:
    host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    labels = [p for p in host.split(".") if p]
    return host, labels


def match_tab(tabs: Sequence[ChromeTab], query: str = "", index: int | None = None,
              focused_window_id: int | None = None) -> tuple[ChromeTab | None, str]:
    """Match a Chrome tab by 1-based index, ordinal/relative selector, or title/URL query.

    Returns ``(tab, "")`` on match or ``(None, plain_english_reason)`` on miss.
    """
    if not tabs:
        return None, "No Chrome tabs are open"

    kind, val = _parse_tab_selector(query, index)
    if kind is not None:
        win_tabs = [t for t in tabs if focused_window_id is not None and t.window_id == focused_window_id]
        pool = sorted(win_tabs or list(tabs), key=lambda t: (t.index, t.tab_id))
        if kind == "index":
            assert val is not None
            if 1 <= val <= len(pool):
                return pool[val - 1], ""
            return None, f"Chrome only has {len(pool)} tab{'s' if len(pool) != 1 else ''}"
        if kind == "rel":
            if val == 0:
                return pool[-1], ""
            cur_idx = next((i for i, t in enumerate(pool) if t.active), 0)
            return pool[(cur_idx + int(val or 0)) % len(pool)], ""

    raw_label = _clean_tab_query(query) or query.strip()
    q = raw_label.lower()
    if not q:
        return None, "Need a tab name or number"
    q_words = _WORD_RE.findall(q)

    # Prefer non-blocked tabs unless only blocked tabs exist (blocked tabs have empty title/url anyway)
    candidates = [t for t in tabs if not t.blocked]
    if not candidates:
        return None, f"No Chrome tab matched '{raw_label}'"

    scored: list[tuple[int, int, int, int, ChromeTab]] = []
    for t in candidates:
        title_low = t.title.lower()
        url_low = t.url.lower()
        host, host_parts = _host_labels(t.url)
        title_words = set(_WORD_RE.findall(title_low))
        url_words = set(_WORD_RE.findall(url_low))

        tier: int | None = None
        if title_low == q or host == q or q in host_parts:
            tier = 1
        elif q_words and all(w in title_words for w in q_words):
            tier = 2
        elif q_words and all(w in url_words for w in q_words):
            tier = 3
        elif q in title_low:
            tier = 4
        elif q in url_low:
            tier = 5

        if tier is not None:
            not_focused_win = 0 if (focused_window_id is None or t.window_id == focused_window_id) else 1
            scored.append((tier, not_focused_win, len(t.title), t.index, t))

    if not scored:
        return None, f"No Chrome tab matched '{raw_label}'"
    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return scored[0][4], ""
