"""What the planner gets to *see* each round (P2): a compact UI summary, screen text, screenshots, clipboard, clock.

The policy (``screen_need``) is deliberately cheap and deterministic, so fast commands stay fast:

* Every planner round gets the clock and a compact summary of the active window's controls: from the warm AT-SPI
  cache when it holds the window (no extra read), else one fresh read — no round ever plans blind on a cold cache.
  Tier 0 / direct-click fast lanes never get here.
* Screen text + a cropped screenshot are attached only when they are needed: a question / reading / explanation
  ("what's wrong with this config?", "summarize this", "read that error"), "where is ..." / "show me ...", a failed
  or ``settle=no_change`` step being recovered, a window with zero AT-SPI controls (canvas apps, games), or the
  planner's own ``look`` step.
* Scope: the active window by default; a named / described monitor ("the left monitor", "DP-2") or the whole desktop
  (one image per monitor) when the user asks about it; a layer surface (bar, notifications, launcher) when named.
* Clipboard / primary selection are read (read-only, capped) only when the utterance refers to them.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..core.types import Frame

_WAKE_FILLER = r"^\W*(?:(?:hey\s+)?pop\s*off\W+)?(?:(?:so|okay|ok|um+|uh+|hey|please)[\s,]+)*"
_POLITE_MODAL = r"(?:can|could|would|will)\s+you(?:\s+(?:please|just|also|go\s+ahead\s+and))*"
_POLITE_MIND = r"(?:do|would)\s+you\s+mind(?:\s+(?:please|just|also))*"
_INTERROG_OBJ = r"(?:me|us|if|whether|from|what(?:'s|s)?|which|who(?:se)?|where(?:'s|s)?|when|why|how)"
_INTERROG_CLAUSE = r"(?:if|whether|what(?:'s|s)?|which|who(?:se)?|where(?:'s|s)?|when|why|how)"
_POLITE_INSPECT_BASE = (
    r"(?:see|read|check|look|inspect|explain|summari[sz]e|describe|translate|proofread|review|verify|show|"
    r"identify|count|compare|tell\s+" + _INTERROG_OBJ + r"|confirm\s+" + _INTERROG_CLAUSE + r"|"
    r"(?:find|figure)\s+out|(?:take|have)\s+a\s+look|let\s+(?:me|us)\s+know|"
    r"walk\s+(?:me|us)\s+through|help\s+(?:me|us)\s+(?:understand|figure))"
)
_POLITE_INSPECT_GERUND = (
    r"(?:seeing|reading|checking|looking|inspecting|explaining|summari[sz]ing|describing|translating|"
    r"proofreading|reviewing|verifying|showing|identifying|counting|comparing|telling\s+" + _INTERROG_OBJ + r"|"
    r"confirming\s+" + _INTERROG_CLAUSE + r"|"
    r"(?:finding|figuring)\s+out|(?:taking|having)\s+a\s+look|letting\s+(?:me|us)\s+know|"
    r"walking\s+(?:me|us)\s+through|helping\s+(?:me|us)\s+(?:understand|figure))"
)

_QUESTION_START = re.compile(
    _WAKE_FILLER
    + r"(?:what|what's|whats|why|how|who|whose|which|where|where's|wheres|when|"
    r"tell\s+" + _INTERROG_OBJ + r"|explain|summari[sz]e|count|compare|"
    r"describe|read|translate|proofread|review|look at|check out|check\s+" + _INTERROG_CLAUSE + r"|"
    r"(?:find|figure)\s+out|let\s+(?:me|us)\s+know|walk\s+(?:me|us)\s+through|"
    r"is there|are there|do i have|does (?:this|that|it)|is (?:this|that|it)|"
    + _POLITE_MODAL + r"\s+" + _POLITE_INSPECT_BASE + r"|"
    + _POLITE_MIND + r"\s+if\s+you\s+" + _POLITE_INSPECT_BASE + r"|"
    + _POLITE_MIND + r"\s+" + _POLITE_INSPECT_GERUND + r"|"
    r"what do you see|help\s+(?:me|us)\s+(?:understand|figure))\b",
    re.I,
)
# Polite imperative framings ("Can you open Pinta?", "Could you close Discord?", "Would you turn down Spotify?"):
# a trailing "?" from STT on these is NOT a visual screen-reading question unless _QUESTION_START / _VISUAL / _WHERE matched.
_POLITE_IMPERATIVE = re.compile(
    _WAKE_FILLER + r"(?:" + _POLITE_MODAL + r"|" + _POLITE_MIND + r"(?:\s+if\s+you)?)\b",
    re.I,
)
_VISUAL = re.compile(
    r"\b(on (?:my|the|this) (?:screen|monitor|display)|what(?:'s| is) (?:on|showing)|look(?:s|ing)? like|"
    r"see|picture|image|photo|chart|graph|diagram|plot|layout|colou?r|icon|error|warning|wrong|broken|"
    r"says?|written|message|dialog|pop-?up|this (?:screen|config|file|code|document|email|chart|error|article)|"
    r"summari[sz]e|explain|read (?:it|this|that|me)|what does|compare|comparing|difference|differences)\b", re.I)
_TEXT = re.compile(
    r"\b(read|summari[sz]e|says?|said|text|wording|error|warning|message|config|code|line|paragraph|document|"
    r"email|article|page|explain|translate|proofread|typo|spell|wrong|terminal|output|log|what does|"
    r"compare|comparing|difference|differences|count)\b", re.I)
_WHERE = re.compile(r"\b(where(?:'s| is| are| do| can| would| should)?|show me|point (?:at|to)|find (?:the|my|a))\b",
                    re.I)
_DESKTOP = re.compile(
    r"\b((?:whole|entire|full|all(?: of)?(?: my)?|every) (?:screens?|desktop|displays?|monitors?)|"
    r"all (?:my |the )?(?:monitors|screens|displays)|across (?:my |the |all )?(?:monitors|screens)|"
    r"everything on (?:my |the )?screens?|my desktop)\b", re.I)
_MON_MOD = (
    r"(?:other|left|right|middle|center|centre|portrait|vertical|landscape|ultrawide|ultra-wide|wide|"
    r"main|primary|second|third|first|top|bottom|upper|lower|big|small)(?:[- ]most)?"
)
_MONITOR = re.compile(
    r"\b((?:the\s+)?" + _MON_MOD + r"\s+(?:monitor|screen|display)|"
    r"(?:monitor|screen|display)\s+(?:one|two|three|1|2|3)|DP-\d+|HDMI-A?-?\d+|HEADLESS-\d+|eDP-\d+)\b", re.I)
_MULTI_MONITOR_PAIR = re.compile(
    r"\b(?P<a1>" + _MON_MOD + r")\s+(?:and|vs\.?|versus|to|with)\s+(?:the\s+)?(?P<a2>" + _MON_MOD
    + r")\s+(?:monitors?|screens?|displays?)\b",
    re.I,
)
_MULTI_TARGET = re.compile(
    r"\b("
    r"(?:both|two|these\s+(?:two|2|three|3)|the\s+(?:two|2))\s+(?:monitors|screens|displays|windows|panes|splits)|"
    r"these\s+windows|all\s+(?:open\s+)?windows|side[- ]by[- ]side\s+(?:windows|monitors|screens|panes)|"
    r"(?:between|across)\s+(?:the\s+|my\s+)?(?:monitors|screens|displays|windows)|"
    r"(?:this|the)\s+(?:window|monitor|screen)\s+(?:and|with|to|vs\.?|versus)\s+(?:the\s+)?(?:other|left|right|second)\s+(?:window|monitor|screen)|"
    r"(?:left|right)\s+(?:and|vs\.?|versus|with)\s+(?:the\s+)?(?:left|right)\s+windows"
    r")\b",
    re.I,
)
_COMPARE = re.compile(r"\b(compare|comparing|comparison|diff(?:er|ers|erence|erences)?|versus|vs\.?|side[- ]by[- ]side)\b", re.I)
_MULTI_NOUN = re.compile(r"\b(windows|monitors|screens|displays|panes|splits|terminals|editors|documents|other\s+window|both)\b", re.I)
_LAYER = re.compile(r"\b(top bar|status bar|the bar|system tray|notifications?|launcher|the dock)\b", re.I)
_CLIPBOARD = re.compile(
    r"\b(clipboard|(?:i|i've|i have|i just|just) (?:just )?copied|what i copied|the copied|copied (?:text|link|url)|"
    r"what(?:'s| is) copied|paste(?:d)? (?:buffer|text))\b", re.I)
_SELECTION = re.compile(
    r"\b(selected text|the selection|my selection|what i (?:have )?(?:selected|highlighted)|highlighted (?:text|part)|"
    r"i (?:just )?(?:selected|highlighted)|this selection)\b", re.I)
_SCREEN_REF = re.compile(
    r"\b("
    r"screen|monitor|display|window|windows|see|shown|showing|visible|displayed|"
    r"compare|comparing|comparison|match(?:es|ing)?|diff(?:er|ers|erence|erences)?|against|versus|vs\.?|"
    r"context|surrounding|around|above|below|next\s+to|beside|"
    r"on\s+(?:this|the)\s+(?:page|tab|site|document|file|editor|terminal|app)|"
    r"(?:this|the\s+current|that)\s+(?:page|tab|file|code|config|document|doc|email|article|table|chart|graph|"
    r"list|form|dialog|error|terminal|editor|paragraph|line|section|panel|pane)"
    r")\b",
    re.I,
)
_RECOVERY = re.compile(r"FAILED|settle=no_change", re.I)
_UI_CHANGE_RESULT = re.compile(
    r"\b(click|right_click|double_click|triple_click|middle_click|hover|drag|scroll|key|"
    r"focus_window|focus_monitor|workspace|switch_tab|launch_app|open_url|open_path|window_action)\b",
    re.I,
)
_DIALOG_CTX_RE = re.compile(r"\b(dialog|alert|modal|popup|popover|compose|composer|menu)\b", re.I)
COMPACT_UI_LIMIT = 60
# a question about the clock / date alone: answered from the "Now:" line, no screenshot needed
_CLOCK_ONLY = re.compile(r"^\W*(?:what(?:'s| is)? (?:the )?(?:time|date|day)(?: (?:is it|today|now))?|"
                         r"what time is it|what day is (?:it|today)|what(?:'s| is) today(?:'s date)?)\W*$", re.I)


@dataclass
class ScreenNeed:
    ui: bool = True  # compact UI summary (warm cache; fresh read on a cold cache)
    text: bool = False  # non-interactive screen text
    image: bool = False  # cropped screenshot(s)
    scope: str = "window"  # window | monitor | desktop | layer
    monitor: str = ""  # monitor query for scope=monitor ("left monitor", "DP-2")
    monitors: list[str] = field(default_factory=list)  # explicit multi-monitor cues when comparing monitors
    layer: str = ""  # layer query for scope=layer ("top bar")
    clipboard: bool = False
    selection: bool = False
    fresh: bool = False  # the screen changed since the warm cache: read the UI fresh
    layers: bool = False  # attach Hyprland layer surfaces only when relevant (layer/recovery/look)
    reasons: list[str] = field(default_factory=list)

    @property
    def heavy(self) -> bool:
        return self.text or self.image or self.clipboard or self.selection


def screen_need(text: str, rnd: int = 1, results: Sequence[str] = (), *, ui_count: int | None = None,
                look: str | None = None, recovery: bool = False,
                walkthrough_active: bool = False) -> ScreenNeed:
    """Decide what this planner round should see. ``look``: the planner asked to look (scope description).
    ``recovery``: something already acted this turn (a fast lane that failed / verifiably did nothing), so even the
    first planner round is a recovery round: fresh UI read, and a screenshot when the last result failed.
    ``walkthrough_active``: an active teaching walkthrough forces fresh 1280 px vision (``image=True, text=True``)."""
    n = ScreenNeed()
    q_start = bool(_QUESTION_START.match(text))
    trailing_q = text.rstrip().endswith("?") and not _POLITE_IMPERATIVE.match(text)
    question = q_start or trailing_q
    if question:
        n.text = n.image = True
        n.reasons.append("question")
    elif _VISUAL.search(text):
        n.text = n.image = True
        n.reasons.append("visual")
    if _WHERE.search(text):
        n.image = True
        n.reasons.append("where")
    if n.image and not n.text and _TEXT.search(text):
        n.text = True
    if rnd > 1 or recovery:
        n.fresh = True
        recent = list(results)[-3:]
        if any(_RECOVERY.search(r) for r in recent):
            n.image = True
            n.layers = True
            n.reasons.append("recovery")
        elif rnd > 1:
            if ui_count is not None and ui_count > COMPACT_UI_LIMIT:
                n.image = True
                n.reasons.append("ui_truncated")
            elif any(_UI_CHANGE_RESULT.search(r) for r in recent):
                n.image = True
                n.reasons.append("round2_visual")
    if ui_count == 0:
        n.image = True
        n.reasons.append("no_atspi")
    if look is not None:
        n.image = n.text = True
        n.layers = True
        n.reasons.append("look")
    if _CLIPBOARD.search(text):
        n.clipboard = True
        n.reasons.append("clipboard")
    if _SELECTION.search(text):
        n.selection = True
        n.reasons.append("selection")
    if (n.clipboard or n.selection or _CLOCK_ONLY.match(text)) and look is None and not walkthrough_active \
            and not (_WHERE.search(text) or _SCREEN_REF.search(text)):
        n.image = n.text = False  # answered from the clipboard / selection / clock itself
    if walkthrough_active:
        n.fresh = True
        n.image = True
        n.text = True
        n.reasons.append("walkthrough")
    scope_src = look or text
    mon_matches = [m.group(1) for m in _MONITOR.finditer(scope_src)]
    pair_match = _MULTI_MONITOR_PAIR.search(scope_src)
    is_multi_target = (
        pair_match is not None
        or len(mon_matches) >= 2
        or bool(_MULTI_TARGET.search(scope_src))
        or (bool(_COMPARE.search(scope_src)) and bool(_MULTI_NOUN.search(scope_src)))
    )
    if look and (m := re.match(r"\s*(?:the\s+)?layer\s+(.+)", look, re.I)):
        n.scope, n.layer = "layer", m.group(1).strip()
    elif _DESKTOP.search(scope_src) or (look and re.search(r"\b(desktop|everything|whole|all)\b", look, re.I)):
        n.scope = "desktop"
    elif is_multi_target:
        n.scope = "desktop"
        if pair_match is not None:
            n.monitors = [pair_match.group("a1").strip(), pair_match.group("a2").strip()]
        elif len(mon_matches) >= 2:
            n.monitors = mon_matches[:4]
        n.reasons.append("multi_target")
    elif mon_matches:
        n.scope, n.monitor = "monitor", mon_matches[0]
    elif m := _LAYER.search(scope_src):
        n.scope, n.layer = "layer", m.group(1)
    elif look and look.strip().lower() not in ("window", "active window", "this window", "screen", "the screen"):
        # a monitor name the planner gave ("monitor right", "DP-2"); unknown names fall back to the window
        n.scope, n.monitor = "monitor", re.sub(r"^(?:the\s+)?(?:monitor|screen|display)\s+", "", look.strip(), flags=re.I)
    if n.scope == "layer" or _LAYER.search(text):
        n.layers = True
    return n


@dataclass
class Perception:
    ui: list[str] = field(default_factory=list)  # compact control lines of the active window
    ui_count: int | None = None  # None: unknown (cache cold, not read)
    ui_total_nodes: int | None = None  # total AT-SPI nodes walked (0 = truly no AT-SPI tree)
    ui_source: str = ""  # warm | fresh | settled
    ui_read_gen: int = -1  # A11yReader read_gen for #cid direct targeting
    ui_window: str = ""  # active window address corresponding to ui_read_gen
    ui_cands: dict[int, str] = field(default_factory=dict)  # cid -> candidate describe()
    text: str = ""  # screen text (rendered)
    images: list[tuple[str, Frame]] = field(default_factory=list)  # (caption, frame)
    clipboard: str = ""  # ClipText.describe()
    selection: str = ""
    layers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    hud_blocked_image: bool = False  # read-only speculation skipped capture to avoid HUD hide/show flicker

    def to_record(self) -> dict[str, Any]:
        return {"ui_count": self.ui_count, "ui_source": self.ui_source, "text_chars": len(self.text),
                "images": [{"caption": c, "crop": f.crop.as_list(), "w": f.img_w, "h": f.img_h}
                           for c, f in self.images],
                "clipboard_chars": len(self.clipboard), "selection_chars": len(self.selection),
                "layers": self.layers, "notes": self.notes,
                "timings": {k: round(v, 1) for k, v in self.timings.items()}}


def clock_line(now: datetime) -> str:
    """``Now: Tuesday 2026-12-15 14:03 EST (UTC-05:00)`` — time-aware questions and "in 10 minutes" work."""
    off = now.strftime("%z")
    off = f"UTC{off[:3]}:{off[3:]}" if off else ""
    tz = now.tzname() or ""
    return f"Now: {now.strftime('%A %Y-%m-%d %H:%M')} {tz} ({off})".replace("  ", " ").replace(" ()", "")


def compact_ui(cands: Sequence[Any], limit: int = COMPACT_UI_LIMIT) -> list[str]:
    """Interactive controls as short lines (``#12 button 'Save'``, ``#4 entry 'Search' = 'hypr'``, ``[focused]``),
    popup menu items, focused controls, and dialog/composer controls first, then top-to-bottom / left-to-right."""
    def prio(c: Any) -> tuple[int, int, int]:
        role = str(getattr(c, "role", ""))
        states = tuple(getattr(c, "states", ()) or ())
        ctx = str(getattr(c, "context", "") or "")
        if role.endswith("menu item"):
            first = 0
        elif "focused" in states:
            first = 1
        elif "modal" in states or role in ("dialog", "alert") or _DIALOG_CTX_RE.search(ctx):
            first = 2
        else:
            first = 3
        r = c.rect
        return first, r.y // 12, r.x
    out: list[str] = []
    for c in sorted(cands, key=prio)[:limit]:
        cid = getattr(c, "id", None)
        id_pre = f"#{cid} " if isinstance(cid, int) and not isinstance(cid, bool) and cid >= 0 else ""
        name = str(getattr(c, "name", ""))[:50]
        val = str(getattr(c, "value", "") or "")[:40]
        states = [s for s in (getattr(c, "states", ()) or ()) if s in ("focused", "checked", "selected", "expanded",
                                                                        "disabled")]
        line = (f"{id_pre}{c.role} '{name}'"
                + (f" = '{val}'" if val else "")
                + (f" [{','.join(states)}]" if states else ""))
        ctx = str(getattr(c, "context", "") or "")
        if ctx and ctx != name:
            line += f" (in '{ctx[:30]}')"
        out.append(line)
    if len(cands) > limit:
        out.append(f"(+{len(cands) - limit} more)")
    return out
