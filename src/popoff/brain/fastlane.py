"""Deterministic low-latency fast-lane routing & compound step settle policy.

Keeps unambiguous single-step utterances off the Haiku planning hop while preserving every safety,
confirmation, side-chatter, multi-clause, and steering guarantee:
* Direct Tier 0 fast-lane (<20 ms): anchored single-clause native Hyprland/Omarchy/Chrome commands.
* Direct Tier 1 click fast-lane (~220-380 ms): short, unambiguous imperative clicks (<= 8 words)
  that bypass Haiku planning and go straight to ``DesktopEngine.step(..., tier0=False, gate=...)``
  where the resolved-element destructive gate still runs before any input.
* Compound settle policy: crisp fast settle between deterministic chained steps (``click`` -> ``type``,
  ``type`` -> ``key``, repeated ``scroll``/``key``, terminal ``done=True`` steps) while keeping full
  settle before any step that must observe updated UI.
"""
from __future__ import annotations

import os
import re
from collections.abc import Sequence
from typing import Any

from ..a11y.reader import INTERACTIVE_ROLES
from .plan import DESTRUCTIVE_TARGET, TERMINALS, Step, _is_chat, _is_email, parse_cid_target
from .region import parse_region_target, region_cache_key

# Optional wake-word / courtesy prefix ONLY at the very start of the utterance.
_LEADING_WAKE = re.compile(r"^\s*(?:(?:hey\s+)?pop\s*off[\s,!.:-]+)?(?:please[\s,]+)?", re.I)
_TRAILING_PUNCT = re.compile(r"[.!]+$")

# Multi-clause conjunctions / sequencers / temporal chatter that must ALWAYS go to the LLM planner.
_MULTI_CLAUSE = re.compile(
    r"\b(and|then|after|also|before|while|until|but|instead|rather|actually|unless|except|because|since|"
    r"when|if|yesterday|tomorrow|earlier|later|plus)\b",
    re.I,
)

# Conversational / question / third-person starters that must NEVER fast-lane (side chatter protection).
_CONVERSATIONAL_START = re.compile(
    r"^(?:i|i'm|i've|i'd|i'll|we|we're|we've|he|he's|she|she's|they|they're|you|you're|can|could|would|"
    r"will|should|did|do|does|don't|dont|are|is|was|were|what|where|when|why|how|who|no|nope|nah|wait|"
    r"hold|hang|well|so|yeah|yes|yep|ok|okay|sure|just|maybe|probably|actually|never)\b",
    re.I,
)

# Extra destructive / close / system-power words beyond DESTRUCTIVE_TARGET.
_EXTRA_DESTRUCTIVE = re.compile(
    r"\b(close|kill|quit|exit|nuke|destroy|clear\s+all|revoke|ban|kick|leave\s+server|don'?t\s+save|"
    r"shut\s*down|reboot|power\s*off|suspend|sign\s*out|log\s*out)\b",
    re.I,
)

# Direct click anchor: strictly imperative at start of cleaned utterance.
_CLICK_CMD = re.compile(r"^(click(?:\s+on)?|press|hit)\s+(.+)$", re.I)

# Compound / typing / non-single-click verbs forbidden inside a direct single-click utterance.
_CLICK_FORBIDDEN_VERBS = re.compile(
    r"\b(type|typing|write|writing|paste|pasting|scroll|scrolling|drag|dragging|swipe|swiping|hover|hovering|"
    r"double[- ]?click|right[- ]?click|middle[- ]?click|long[- ]?press|close|closing|kill|quit)\b",
    re.I,
)

# Relative, steering, positional, or pronoun targets that need history / LLM reasoning.
_CLICK_RELATIVE = re.compile(
    r"\b(no|not|never|don'?t|instead|actually|rather|else|other|another|below|above|under|underneath|"
    r"beneath|beside|next|near|bottom|top|corner|it|that|this|them|one|first|second|third|fourth|fifth|"
    r"last|previous|prev|same|again|more|back|there|here)\b",
    re.I,
)

# Keyboard key / chord names after "press" or "hit" (those are op="key", never UI element clicks).
_KEY_TOKENS = frozenset({
    "enter", "return", "esc", "escape", "space", "spacebar", "tab", "backspace", "delete", "del",
    "insert", "home", "end", "pageup", "pagedown", "up", "down", "left", "right",
    "ctrl", "control", "alt", "shift", "super", "meta", "win", "windows", "cmd", "command",
    "capslock", "caps", "printscreen", "prtsc", "pause", "break", "menu",
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
    *(f"f{i}" for i in range(13, 25)), "numlock", "scrolllock", "sysrq", "numpad", "keypad", "kp",
    "arrowup", "arrowdown", "arrowleft", "arrowright",
})
_KEY_PHRASE = re.compile(
    r"^(?:the\s+)?(?:page\s+(?:up|down)|caps\s+lock|num\s+lock|scroll\s+lock|print\s+screen|"
    r"arrow\s+(?:up|down|left|right)|(?:up|down|left|right)\s+arrow|(?:num(?:ber)?\s*pad|keypad)\s+\S+)$",
    re.I,
)
_CHAT_SEND_EXTRA = re.compile(r"\b(send|post|submit|deliver|reply)\b", re.I)
_CTRL_MODS = frozenset({"ctrl", "control", "super", "meta", "alt", "win"})

MAX_DIRECT_CLICK_WORDS = 8
MAX_DIRECT_TIER0_WORDS = 12


def strip_fast_prefix(text: str) -> str | None:
    """Normalize and strip optional leading wake/courtesy prefix.

    Returns ``None`` if the utterance is a question or contains internal clause separators
    (commas, semicolons, ellipsis, colons outside URLs, or newlines).
    """
    raw = " ".join(text.split())
    if not raw or raw.endswith("?") or "?" in raw:
        return None
    if "..." in raw or "…" in raw or ";" in raw or "\n" in raw:
        return None
    body = _LEADING_WAKE.sub("", raw).strip()
    body = _TRAILING_PUNCT.sub("", body).strip()
    if not body or "," in body:
        return None
    return body


def is_destructive_utterance(body: str) -> bool:
    """True if ``body`` mentions any destructive, close, send, or power action."""
    return bool(DESTRUCTIVE_TARGET.search(body) or _EXTRA_DESTRUCTIVE.search(body))


def has_multi_clause_or_chatter(body: str) -> bool:
    """True if ``body`` looks multi-clause, temporal, or conversational rather than a single imperative."""
    if _CONVERSATIONAL_START.match(body):
        return True
    if _MULTI_CLAUSE.search(body):
        return True
    return False


def _looks_like_keyboard_key(target: str) -> bool:
    t = target.strip().lower()
    if not t:
        return True
    if t.endswith(" key") or t.endswith(" keys"):
        return True
    if _KEY_PHRASE.match(t):
        return True
    clean = re.sub(r"^(?:the\s+)", "", t)
    parts = [p for p in re.split(r"[\s+\-]+", clean) if p]
    if not parts:
        return True
    if any(p in _KEY_TOKENS for p in parts):
        return True
    return False


def match_direct_click(text: str, app: str = "", title: str = "") -> str | None:
    """Extract the click target for a clean, unambiguous, non-destructive single-click imperative.

    Returns ``None`` for anything multi-step, relative, conversational, destructive, keyboard-chord,
    too long (> 8 words), or unsafe for direct fast-lane execution.
    """
    body = strip_fast_prefix(text)
    if body is None or ":" in body:
        return None
    words = body.split()
    if len(words) < 2 or len(words) > MAX_DIRECT_CLICK_WORDS:
        return None
    if has_multi_clause_or_chatter(body):
        return None
    m = _CLICK_CMD.match(body)
    if m is None:
        return None
    verb = m.group(1).strip().lower()
    target = m.group(2).strip(" '\"")
    if not target or not any(ch.isalnum() for ch in target):
        return None
    if is_destructive_utterance(body):
        return None
    if _CLICK_FORBIDDEN_VERBS.search(target):
        return None
    if _CLICK_RELATIVE.search(target):
        return None
    if verb in ("press", "hit"):
        if _looks_like_keyboard_key(target):
            return None
        if app.lower() in TERMINALS:
            return None
    if (_is_chat(app, title) or _is_email(app, title)) and _CHAT_SEND_EXTRA.search(target):
        return None
    return target


def _region_stroke_key(st: Step) -> str:
    """Canonical base-region key when ``st`` is a within-region relative click/drag stroke, else ``""``."""
    if st.op not in ("click", "drag") or not st.target:
        return ""
    base, rel = parse_region_target(st.target, st.at)
    has_rel = rel is not None or st.to_at is not None or bool(st.path)
    if not has_rel and st.op == "drag" and st.to:
        _to_base, to_rel = parse_region_target(st.to, st.to_at)
        has_rel = to_rel is not None
    return region_cache_key(base) if has_rel else ""


def fast_settle_mode(steps: list[Step], index: int, done: bool) -> str:
    """Choose the post-action settle mode (``none`` | ``focus`` | ``fast`` | ``full``) for ``steps[index]``.

    Settling always runs *after* the input is emitted, so it never delays the action itself (``first_action_ms``);
    it only decides how soon the *next* step may start and whether the outcome is verified.

    * The terminal step of a ``done=True`` plan is always ``full``: its outcome is verified closed-loop (did the
      screen / desktop really change?), so a silent no-op is caught and replanned instead of being reported done.
      Non-visual steps (volume, clipboard, read tools...) verify for free (nothing to compare).
    * Deterministic mid-plan chains (``click`` -> ``type``, ``type`` -> ``key``, repeated ``scroll`` / ``key``, a
      step followed by a non-perceiving op) keep the crisp ``focus`` / ``fast`` / ``none`` handoff.
    * Every other step whose visual outcome the next step must observe keeps ``full``.
    """
    st = steps[index]
    is_last = index == len(steps) - 1
    nxt = None if is_last else steps[index + 1]
    nxt_non_perceiving = nxt is not None and (
        nxt.op in ("fast", "wait") or (nxt.op == "scroll" and not nxt.target)
    )
    terminal = is_last and done

    if st.op == "type":
        return "full" if terminal else "none"

    if st.op == "right_click":
        return "full"

    if st.op == "hover":  # revealing a tooltip / hover control: no change is not a failure
        if terminal or (nxt is not None and nxt.op in ("key", "type")) or nxt_non_perceiving:
            return "fast"
        return "full"

    if terminal:
        return "full"

    if st.op in ("double_click", "triple_click", "middle_click", "drag"):
        if st.op == "drag" and nxt is not None:
            rk = _region_stroke_key(st)
            if rk and rk == _region_stroke_key(nxt):
                return "none"
        if nxt is not None and nxt.op in ("key", "type"):
            return "fast"
        if nxt_non_perceiving:
            return "fast"
        return "full"

    if st.op == "click":
        if nxt is not None:
            rk = _region_stroke_key(st)
            if rk and rk == _region_stroke_key(nxt):
                return "none"
        if nxt is not None and nxt.op == "type":
            return "focus"
        if nxt is not None and nxt.op == "key":
            return "fast"
        if nxt_non_perceiving:
            return "fast"
        return "full"

    if st.op == "key":
        has_mod = any(k.lower() in _CTRL_MODS for k in st.keys)
        if nxt is not None and nxt.op in ("key", "scroll") and not has_mod:
            return "fast"
        if nxt is not None and nxt.op == "type" and not has_mod:
            return "fast"
        if nxt_non_perceiving and not has_mod:
            return "fast"
        return "full"

    if st.op == "scroll":
        if nxt is not None and nxt.op == "scroll":
            return "fast"
        if nxt_non_perceiving:
            return "fast"
        return "full"

    if st.op == "slider":
        if nxt_non_perceiving:
            return "fast"
        return "full"

    if st.op == "fast":
        if nxt is not None and nxt.op == "wait":
            return "none"
        if st.fast == "focus_monitor" and nxt is not None and nxt.op == "fast" and nxt.fast == "launch_app":
            return "fast"
        if nxt_non_perceiving and st.fast not in ("focus_window", "launch_app", "workspace", "switch_tab"):
            return "fast"
        return "full"

    return "full"


# ── Local Tier 1 direct-click & unique exact-name short-circuit (A/B toggleable via POPOFF_DIRECT_CLICK) ──

_EXACT_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.I)
_EXACT_ROLE_TAIL_RE = re.compile(
    r"\s+(push\s+button|toggle\s+button|radio\s+button|check\s*box|menu\s+item|page\s+tab|text\s+field|"
    r"search\s+box|combo\s*box|spin\s+button|button|link|tab|entry|field|input|slider|toggle|switch|"
    r"icon|item|option|menu)\s*$",
    re.I,
)
# the planner often echoes a candidate's own ``describe()`` / ``compact_ui`` form: "menu item 'Mute site'",
# "slider 'Volume' = '9%'", "menu item 'Close' [focused]", "push button 'Reply' (in 'Message 2')". The leading word(s)
# must be a real AT-SPI role, so spoken locators with a quoted anchor ("button below 'Save'", "second 'Save'") never
# parse as a literal control name.
_DESCRIBE_FORM_RE = re.compile(
    r"""^([a-z][a-z ]{0,24}?)\s+(['"])(.*?)\2"""  # role 'name' (non-greedy: a value / suffix never joins the name)
    r"""(?:\s*=\s*(['"]).*?\4)?"""  # = 'value'
    r"""(?:\s*\[[^\]]*\])?"""  # [focused,checked]
    r"""(?:\s*\(in\s+(['"]).*\5\))?\s*$""",  # (in 'row context')
    re.I | re.S)
# compact_ui cuts control names at this many characters: a label this long may end in a truncated word
COMPACT_NAME_MAX = 50


def parse_describe_form(text: str) -> tuple[str, str] | None:
    """``(role, name)`` when ``text`` is a control's own describe()/compact_ui line with a real AT-SPI role, else None."""
    m = _DESCRIBE_FORM_RE.match(" ".join((text or "").split()))
    if m is None:
        return None
    role = " ".join(m.group(1).lower().split())
    if role not in INTERACTIVE_ROLES:
        return None
    return role, m.group(3).strip()
_EXACT_QUALIFIER_RE = re.compile(
    r"\b(below|above|under|underneath|beneath|left|right|top|bottom|first|second|third|fourth|fifth|"
    r"last|next|previous|prev|other|another|near|beside|inside|corner|in\s+row|in\s+the|at\s+the|from)\b",
    re.I,
)
_ROLE_COMPAT: dict[str, frozenset[str]] = {
    "button": frozenset({"push button", "button", "toggle button", "split button", "radio button", "tool bar item"}),
    "push button": frozenset({"push button", "button", "split button"}),
    "toggle button": frozenset({"toggle button", "toggle", "switch", "button", "push button"}),
    "radio button": frozenset({"radio button", "radio menu item"}),
    "check box": frozenset({"check box", "check menu item", "toggle", "switch"}),
    "checkbox": frozenset({"check box", "check menu item", "toggle", "switch"}),
    "toggle": frozenset({"toggle", "toggle button", "switch", "check box"}),
    "switch": frozenset({"switch", "toggle", "toggle button", "check box"}),
    "link": frozenset({"link"}),
    "tab": frozenset({"page tab", "tab"}),
    "page tab": frozenset({"page tab", "tab"}),
    "menu item": frozenset({"menu item", "check menu item", "radio menu item"}),
    "menu": frozenset({"menu", "menu item", "combo box"}),
    "slider": frozenset({"slider", "spin button", "scroll bar"}),
    "spin button": frozenset({"spin button", "slider"}),
    "entry": frozenset({"entry", "text", "search box", "password text", "spin button"}),
    "field": frozenset({"entry", "text", "search box", "password text", "spin button", "combo box"}),
    "text field": frozenset({"entry", "text", "search box", "password text"}),
    "input": frozenset({"entry", "text", "search box", "password text", "spin button"}),
    "search box": frozenset({"search box", "entry", "text"}),
    "combo box": frozenset({"combo box"}),
    "combobox": frozenset({"combo box"}),
}
_VALUE_ROLE_NAMES = frozenset({"slider", "spin button", "scroll bar"})


def direct_click_enabled(env: dict[str, str] | None = None) -> bool:
    """Enabled by default; set ``POPOFF_DIRECT_CLICK=0`` to A/B test legacy 2-step decision-model routing."""
    src = os.environ if env is None else env
    raw = str(src.get("POPOFF_DIRECT_CLICK", "1")).strip().lower()
    return raw not in ("0", "false", "no", "off")


def _norm_label(s: str) -> str:
    return " ".join((s or "").strip(" '\"").lower().split())


def match_unique_exact_candidate(
    target: str,
    cands: Sequence[Any],
    *,
    value_only: bool = False,
) -> Any | None:
    """Return the single AT-SPI candidate whose name is an unambiguous exact match for ``target``, else ``None``.

    Strict guards:
    * Rejects any spatial/ordinal/relative qualifier ("below", "second", "other", "in row", ...).
    * Requires exact full-name equality (case/whitespace-normalized) to be UNIQUE across ALL usable
      (non-disabled) candidates in the active window — never guesses between duplicates.
    * If a trailing role hint was given ("the Save button"), verifies the candidate's role is compatible.
    """
    _, raw = parse_cid_target(target)
    raw = " ".join(raw.split())
    if not raw or not cands:
        return None
    role_hint = ""
    exact_role = ""
    if (df := parse_describe_form(raw)) is not None:
        # a control's own describe() line ("menu item 'Add tab to reading list'"): its quoted name is literal
        exact_role, body = df
    else:
        if _EXACT_QUALIFIER_RE.search(raw):
            return None
        body = _EXACT_ARTICLE_RE.sub("", raw).strip()
        if m := _EXACT_ROLE_TAIL_RE.search(body):
            stripped = body[: m.start()].strip()
            if stripped:
                role_hint = " ".join(m.group(1).lower().split())
                body = stripped
    core = _norm_label(body)
    if not core:
        return None

    exact: list[Any] = []
    for c in cands:
        states = getattr(c, "states", ()) or ()
        if "disabled" in states:
            continue
        role = str(getattr(c, "role", "") or "").lower()
        if value_only and role not in _VALUE_ROLE_NAMES:
            continue
        cname = _norm_label(str(getattr(c, "name", "") or ""))
        if cname == core:
            exact.append(c)
    if len(exact) != 1:
        return None
    hit = exact[0]
    if exact_role:
        hit_role = str(getattr(hit, "role", "") or "").lower()
        if hit_role != exact_role and hit_role not in _ROLE_COMPAT.get(exact_role, frozenset()):
            return None
    if role_hint and role_hint in _ROLE_COMPAT:
        if str(getattr(hit, "role", "") or "").lower() not in _ROLE_COMPAT[role_hint]:
            return None
    return hit


_LABEL_WORD_RE = re.compile(r"[\w']+")


def _label_words(text: str) -> list[str]:
    return [w.lower() for w in _LABEL_WORD_RE.findall((text or "").replace("…", " ").replace("...", " "))]


def _label_core(label: str) -> str:
    """The control-name text of a planner label: drops a describe()/compact_ui role prefix, value, [states] and
    (in '...') context, or articles and a spoken role tail."""
    raw = " ".join((label or "").split())
    if (df := parse_describe_form(raw)) is not None:
        return df[1]
    raw = _EXACT_ARTICLE_RE.sub("", raw).strip().strip(" '\"")
    if m := _EXACT_ROLE_TAIL_RE.search(raw):
        if raw[: m.start()].strip():
            raw = raw[: m.start()]
    return raw.strip()


def _contiguous_in(short: list[str], long: list[str], *, truncated: bool = False) -> bool:
    """``short`` appears as consecutive whole words of ``long``. ``truncated``: ``short`` is a label compact_ui cut at
    ``COMPACT_NAME_MAX``, so its last word may be a prefix of the real word ("... Best - Y")."""
    n = len(short)
    for i in range(len(long) - n + 1):
        if long[i:i + n - 1] != short[:-1]:
            continue
        last = long[i + n - 1]
        if last == short[-1] or (truncated and last.startswith(short[-1])):
            return True
    return False


def cid_label_matches(label: str, cand: Any) -> bool:
    """Does the planner's label text accompanying a ``#cid`` target ("#105 menu item 'Unmute site'") describe the
    candidate that id really names now? A stale or hallucinated id whose control reads differently ("Add tab to
    reading list") must not be clicked on the id alone.

    Word-level, app-agnostic: the label's name words must appear consecutively in the candidate's name (or its row
    context), or vice versa (the planner may abbreviate or the UI list may truncate). Whole words only, so an
    opposite action never passes for its twin ("Mute site" vs "Unmute site"). Nothing to compare (no label words, or
    an unnamed control with no context) counts as a match: there is no evidence against the id."""
    core = _label_core(label)
    lw = _label_words(core)
    if not lw:
        return True
    # only a label as long as compact_ui's name cut can end mid-word; short labels must match whole words ("No" is
    # not "Notifications", "Delete account" is not "D")
    truncated = len(core) >= COMPACT_NAME_MAX - 2
    names = [w for w in (_label_words(str(getattr(cand, "name", "") or "")),
                         _label_words(str(getattr(cand, "context", "") or ""))) if w]
    if not names:
        return True
    for nw in names:
        if len(lw) <= len(nw):
            if _contiguous_in(lw, nw, truncated=truncated):
                return True
        elif _contiguous_in(nw, lw):
            return True
    return False


# ── P4.3 rich-editing fast lane: one unambiguous editing chord, no planner hop ──
_EDIT_OBJ = r"(?:\s+(?:that|this|it|the\s+selection|the\s+selected\s+text|selected\s+text|the\s+text|everything))?"
_EDIT_KEYS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = tuple(
    (re.compile(r"^(?:" + rx + r")$", re.I), keys) for rx, keys in (
        (r"select\s+all(?:\s+(?:the\s+)?text)?|select\s+everything", ("ctrl", "a")),
        (r"undo(?:\s+(?:that|it|the\s+last\s+(?:change|edit)))?", ("ctrl", "z")),
        (r"redo(?:\s+(?:that|it))?", ("ctrl", "shift", "z")),
        (r"copy" + _EDIT_OBJ, ("ctrl", "c")),
        (r"cut" + _EDIT_OBJ, ("ctrl", "x")),
        (r"paste(?:\s+(?:it|that|here|the\s+clipboard))?", ("ctrl", "v")),
        (r"bold" + _EDIT_OBJ + r"|make\s+(?:that|this|it|the\s+selection)\s+bold", ("ctrl", "b")),
        (r"italici[sz]e" + _EDIT_OBJ + r"|make\s+(?:that|this|it|the\s+selection)\s+italic", ("ctrl", "i")),
        (r"underline" + _EDIT_OBJ, ("ctrl", "u")),
        (r"select\s+(?:the\s+)?(?:previous|last)\s+word", ("ctrl", "shift", "left")),
        (r"select\s+(?:the\s+)?next\s+word", ("ctrl", "shift", "right")),
        (r"select\s+to\s+(?:the\s+)?end\s+of\s+(?:the\s+)?line", ("shift", "end")),
        (r"select\s+to\s+(?:the\s+)?(?:start|beginning)\s+of\s+(?:the\s+)?line", ("shift", "home")),
    ))


def match_edit_keys(text: str, app: str = "") -> list[str] | None:
    """The chord for a bare editing command ("select all", "copy that", "bold it", "undo"), else None.

    Never in a terminal (Ctrl+C / Ctrl+Z there signal the running program): those go to the planner, which knows the
    terminal chords."""
    if app.lower() in TERMINALS:
        return None
    body = strip_fast_prefix(text)
    if body is None:
        return None
    for rx, keys in _EDIT_KEYS:
        if rx.match(body):
            return list(keys)
    return None

