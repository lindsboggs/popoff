"""Plan schema (structured output), parsing, and the destructive-action gate's local backstop.

The model marks a step ``destructive`` itself; ``needs_confirm`` *also* flags it locally (send / delete / pay /
dangerous shell), so a model miss can never send a message or delete a file unconfirmed. Either one gates.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from ..actuate.keys import MAX_KEY_REPEAT, key_hold_ms, normalize_modifier
from .region import parse_rel_path, parse_rel_point

# "say": a brief acknowledgement for actions, or a full multi-sentence answer for questions / explanations (P3's HUD
# renders it in a card). The old 80-char ceiling cut every real answer off mid-sentence.
SAY_MAX = 1500
WAIT_FOR_DEFAULT_MS = 5000
WAIT_FOR_MAX_MS = 15_000
WAIT_FOR_KINDS = ("", "element", "text", "window", "change")
OPS = ("fast", "click", "right_click", "double_click", "triple_click", "middle_click", "hover", "drag",
       "point", "type", "key", "scroll", "slider", "wait", "wait_for", "ask", "look",
       "annotate", "checklist", "check", "overlay_style", "clear_overlay")
# P3 overlay ops: they draw on PopOff's own click-through canvas and never emit input
OVERLAY_OPS = ("point", "annotate", "checklist", "check", "overlay_style", "clear_overlay")
ANNOTATION_KINDS = ("ring", "circle", "arrow", "highlight", "spotlight", "step", "card")
CHECK_STATUSES = ("done", "active", "failed", "skipped", "pending")
CHECKLIST_MAX_ITEMS = 12
CHECKLIST_ITEM_MAX = 80
ANNOTATION_LABEL_MAX = 120
CLICK_OPS = ("click", "right_click", "double_click", "triple_click", "middle_click")
DRAG_BUTTONS = ("left", "right", "middle")
MODIFIERS = ("shift", "ctrl", "alt", "super")
TYPE_MODES = ("", "replace", "append", "insert")
WALK_MODES = ("", "teach", "exit", "other")
SESSION_ACTIONS = ("sleep", "dictation_on", "dictation_off", "tts_on", "tts_off")
FAST = ("", "focus_window", "focus_monitor", "workspace", "move_window", "launch_app", "window_action",
        "switch_tab", "list_tabs", "app_audio", "open_url", "set_volume", "mute", "copy_text", "read_clipboard", "qs_ipc",
        "media", "nightlight", "open_path", "mic_mute", "audio_devices", "audio_device", "brightness", "screenshot",
        "screenrecord", "session")

STEP_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    # Keep STEP_SCHEMA lean (<= 20 optional params total across PLAN_SCHEMA): Anthropic's structured-output
    # grammar compiler rejects > 24 optional params or overly broad enum combinations with HTTP 400.
    # Currently 19 optional params total (3 top-level + 16 step fields) with only ``op`` + ``fast`` + ``walk`` enums.
    # Secondary/overlay options (modifiers, button, hold_ms, quote, nth, mode, kind, number, items, status, color, bg,
    # size, anchor, id) ride cleanly in the JSON string ``args`` (and parse_plan also accepts flat keys for compatibility).
    "required": ["op"],
    "properties": {
        "op": {"type": "string", "enum": list(OPS)},
        "label": {"type": "string"},
        "target": {"type": "string"},
        "to": {"type": "string"},
        "at": {"type": "array", "items": {"type": "number"}},
        "to_at": {"type": "array", "items": {"type": "number"}},
        "path": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "text": {"type": "string"},
        "keys": {"type": "array", "items": {"type": "string"}},
        "fast": {"type": "string", "enum": list(FAST)},
        "args": {"type": "string"},
        "amount": {"type": "integer"},
        "delta": {"type": "integer"},
        "dx": {"type": "integer"},
        "dy": {"type": "integer"},
        "destructive": {"type": "boolean"},
        "append": {"type": "boolean"},
    },
}
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["steps", "done"],
    "properties": {"ignore": {"type": "boolean"}, "say": {"type": "string"},
                   "walk": {"type": "string", "enum": list(WALK_MODES[1:])},
                   "steps": {"type": "array", "items": STEP_SCHEMA}, "done": {"type": "boolean"}},
}


@dataclass
class Step:
    op: str
    label: str = ""
    target: str = ""
    text: str = ""
    keys: list[str] = field(default_factory=list)
    fast: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    amount: int = 0
    destructive: bool = False
    append: bool = False  # type: add to the field's existing text instead of replacing it
    mode: str = ""  # type: "" (infer) | "replace" | "append" | "insert" (via args JSON)
    to: str = ""  # drag: destination element/region description
    at: tuple[float, float] | None = None  # normalized (0..1, 0..1) position within grounded target region
    to_at: tuple[float, float] | None = None  # drag: normalized (0..1, 0..1) position within destination/target region
    path: tuple[tuple[float, float], ...] = ()  # drag: normalized (0..1, 0..1) multi-point waypoints inside target region
    dx: int = 0  # drag pixel offset or horizontal scroll notches (+ right, - left)
    dy: int = 0  # drag pixel offset (+ down, - up)
    delta: int | None = None  # slider relative adjustment (-100..100)
    modifiers: list[str] = field(default_factory=list)  # click/drag ops: held keys ("shift", "ctrl", "alt", "super")
    button: str = "left"  # drag: mouse button ("left", "right", "middle")
    hold_ms: int = 0  # key: keep the final key down this long (bounded, cancellable)
    quote: str = ""  # inline word/phrase targeting inside a text block (via args JSON)
    nth: int = 1  # 1-based occurrence index for inline quote targeting (default 1)
    to_quote: str = ""  # drag: inline word/phrase targeting for destination text block (via args JSON)
    to_nth: int = 1  # drag: 1-based occurrence index for destination inline quote targeting (default 1)
    # overlay ops
    kind: str = ""  # annotate: ring | circle | arrow | highlight | spotlight | step | card
    number: int | None = None  # annotate kind=step: the badge number
    items: list[str] = field(default_factory=list)  # checklist: item texts
    status: str = ""  # check: done | active | failed | skipped | pending
    color: str = ""
    bg: str = ""
    size: str = ""
    anchor: str = ""
    ann_id: str = ""  # annotate / overlay_style / clear_overlay: an overlay id ("all" clears every overlay)

    def describe(self) -> str:
        if self.op == "fast":
            return f"{self.fast} {json.dumps(self.args)}"
        q_s = f" quote={self.quote!r}" + (f"#{self.nth}" if self.nth > 1 else "") if self.quote else ""
        if self.op in CLICK_OPS:
            mods = "+".join(self.modifiers)
            at_s = f" @({self.at[0]:.2f},{self.at[1]:.2f})" if self.at is not None else ""
            return f"{mods}+{self.op} {self.target!r}{q_s}{at_s}" if mods else f"{self.op} {self.target!r}{q_s}{at_s}"
        if self.op in ("hover", "point"):
            at_s = f" @({self.at[0]:.2f},{self.at[1]:.2f})" if self.at is not None else ""
            return f"{self.op} {self.target!r}{q_s}{at_s}"
        if self.op == "look":
            return f"look {self.target!r}" if self.target else "look"
        if self.op == "drag":
            mods = "+".join(self.modifiers)
            btn = f"{self.button}-" if self.button and self.button != "left" else ""
            head = f"{mods}+{btn}drag" if mods else f"{btn}drag"
            if self.path:
                return f"{head} {self.target!r}{q_s} path({len(self.path)} pts)"
            at_s = f" @({self.at[0]:.2f},{self.at[1]:.2f})" if self.at is not None else ""
            if self.to:
                to_at_s = f" @({self.to_at[0]:.2f},{self.to_at[1]:.2f})" if self.to_at is not None else ""
                dest = f"-> {self.to!r}{to_at_s}"
            elif self.to_at is not None:
                dest = f"-> @({self.to_at[0]:.2f},{self.to_at[1]:.2f})"
            else:
                dest = f"({self.dx:+d},{self.dy:+d})"
            return f"{head} {self.target!r}{q_s}{at_s} {dest}"
        if self.op == "type":
            mode_s = f" ({self.mode})" if self.mode else ""
            return f"type{mode_s} {self.text[:40]!r}"
        if self.op == "key":
            base = "key " + "+".join(self.keys)
            if self.amount > 1:
                base += f" x{self.amount}"
            if self.hold_ms > 0:
                base += f" hold {self.hold_ms}ms"
            return base
        if self.op == "scroll":
            if self.dx and not self.amount:
                base = f"scroll dx={self.dx}"
            elif self.dx:
                base = f"scroll {self.amount} dx={self.dx}"
            else:
                base = f"scroll {self.amount}"
            return base + (f" on {self.target!r}" if self.target else "")
        if self.op == "slider":
            if self.delta is not None:
                return f"slider {self.target!r} {self.delta:+d}%"
            return f"slider {self.target!r} -> {self.amount}%"
        if self.op == "wait":
            return f"wait {self.amount}"
        if self.op == "wait_for":
            return f"wait_for {self.target!r} ({self.amount}ms)"
        if self.op == "annotate":
            what = f" {self.text[:40]!r}" if self.text else ""
            num = f" #{self.number}" if self.number is not None else ""
            return f"annotate {self.kind or 'ring'}{num} {self.target!r}{what}" if self.target else \
                f"annotate {self.kind or 'card'}{num}{what}"
        if self.op == "checklist":
            return f"checklist {self.text[:30]!r} " + json.dumps(self.items)[:120]
        if self.op == "check":
            return f"check {self.target!r} -> {self.status or 'done'}"
        if self.op == "overlay_style":
            style = {k: v for k, v in (("color", self.color), ("bg", self.bg), ("size", self.size),
                                       ("anchor", self.anchor)) if v}
            return f"overlay_style {self.ann_id or 'last'} {json.dumps(style)}"
        if self.op == "clear_overlay":
            return f"clear_overlay {self.ann_id or 'all'}"
        return f"{self.op} {self.text[:40]!r}"


@dataclass
class Plan:
    say: str
    steps: list[Step]
    done: bool
    ignore: bool = False  # background chatter / side conversation: not addressed to the computer
    walk: str = ""  # "" | "teach" | "exit" | "other" (persistent walkthrough follow-up routing)


class PlanError(ValueError):
    pass


def parse_plan(obj: Any) -> Plan:
    if not isinstance(obj, dict):
        raise PlanError("plan is not an object")
    steps: list[Step] = []
    for i, s in enumerate(obj.get("steps") or []):
        if not isinstance(s, dict) or s.get("op") not in OPS:
            raise PlanError(f"step {i}: bad op {s.get('op') if isinstance(s, dict) else s!r}")
        raw = s.get("args") or ""
        args: dict[str, Any] = {}
        if isinstance(raw, dict):
            args = raw
        elif isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                raise PlanError(f"step {i}: args is not JSON: {raw[:80]!r}") from None
            if not isinstance(parsed, dict):
                raise PlanError(f"step {i}: args is not a JSON object")
            args = parsed
        fast = str(s.get("fast") or "")
        if s["op"] == "fast" and fast not in FAST[1:]:
            raise PlanError(f"step {i}: unknown fast path {fast!r}")
        if fast == "window_action" and isinstance(args.get("action"), str):
            args = {**args, "action": args["action"].strip().lower()}
        if fast == "session":
            act_name = str(args.get("action") or "").strip().lower()
            if act_name not in SESSION_ACTIONS:
                raise PlanError(
                    f"step {i}: unknown session action {args.get('action')!r} "
                    f"({'|'.join(SESSION_ACTIONS)})"
                )
            args = {**args, "action": act_name}
        raw_amount = s.get("amount")
        raw_delta = s.get("delta")
        delta: int | None = None
        if s["op"] == "slider":
            if raw_delta is not None:
                if isinstance(raw_delta, bool):
                    raise PlanError(f"step {i}: slider delta must be an integer (-100..100)")
                try:
                    delta = int(raw_delta)
                except (TypeError, ValueError):
                    raise PlanError(f"step {i}: slider delta must be an integer (-100..100)") from None
                if not (-100 <= delta <= 100) or delta == 0:
                    raise PlanError(f"step {i}: slider delta {delta} out of range (-100..100, non-zero)")
                amt = 0
            else:
                if raw_amount is None or isinstance(raw_amount, bool):
                    raise PlanError(f"step {i}: slider requires explicit integer amount (0..100) or delta (-100..100)")
                try:
                    amt = int(raw_amount)
                except (TypeError, ValueError):
                    raise PlanError(f"step {i}: slider amount must be an integer (0..100)") from None
                if not (0 <= amt <= 100):
                    raise PlanError(f"step {i}: slider amount {amt} out of range 0..100")
        elif s["op"] == "key":
            # repeat count: "down 5 times" -> amount 5 (bounded 1..MAX_KEY_REPEAT; 0/absent = one press)
            amt = max(1, min(MAX_KEY_REPEAT, _int(raw_amount, 1, f"step {i}: key amount")))
        elif s["op"] == "wait_for":
            raw_to = raw_amount if raw_amount is not None else args.get("timeout_ms")
            amt = max(250, min(WAIT_FOR_MAX_MS, _int(raw_to, WAIT_FOR_DEFAULT_MS, f"step {i}: wait_for timeout")))
        else:
            amt = int(raw_amount or 0)
        hold_ms = 0
        raw_hold = s.get("hold_ms") if s.get("hold_ms") is not None else args.get("hold_ms")
        if raw_hold:
            if s["op"] != "key":
                raise PlanError(f"step {i}: hold_ms only applies to key steps")
            hold_ms = key_hold_ms(max(1, amt), _int(raw_hold, 0, f"step {i}: hold_ms"))
        mods: list[str] = []
        keys = [str(k) for k in s.get("keys") or []]
        raw_mods = s.get("modifiers") if s.get("modifiers") is not None else args.get("modifiers")
        for m in raw_mods or []:
            if s["op"] == "key":  # a chord written as modifiers + keys: fold them into the chord
                if str(m).lower() not in [k.lower() for k in keys]:
                    keys.insert(len(mods), str(m))
                    mods.append(str(m))
                continue
            if s["op"] not in (*CLICK_OPS, "drag"):
                raise PlanError(f"step {i}: modifiers only apply to click and drag ops")
            canon = normalize_modifier(str(m))
            if canon is None:
                raise PlanError(f"step {i}: unknown modifier {m!r} (shift|ctrl|alt|super)")
            if canon not in mods:
                mods.append(canon)
        btn = "left"
        raw_btn = s.get("button") if s.get("button") is not None else args.get("button")
        if raw_btn is not None and str(raw_btn).strip():
            btn = str(raw_btn).strip().lower()
            if btn not in DRAG_BUTTONS:
                raise PlanError(f"step {i}: unknown button {raw_btn!r} (left|right|middle)")
            if s["op"] not in (*CLICK_OPS, "drag"):
                raise PlanError(f"step {i}: button only applies to click and drag ops")
        to = str(s.get("to") or "")
        dx = int(s.get("dx") or 0)
        dy = int(s.get("dy") or 0)
        target = str(s.get("target") or "")
        raw_at = s.get("at") if s.get("at") is not None else args.get("at")
        raw_to_at = s.get("to_at") if s.get("to_at") is not None else args.get("to_at")
        raw_path = s.get("path") if s.get("path") is not None else args.get("path")
        at: tuple[float, float] | None = None
        to_at: tuple[float, float] | None = None
        path: tuple[tuple[float, float], ...] = ()
        if raw_at is not None and raw_at != []:
            if s["op"] in (*CLICK_OPS, "hover", "drag", "scroll", "point", "annotate"):
                try:
                    at = parse_rel_point(raw_at, f"step {i}: at")
                except ValueError as e:
                    raise PlanError(str(e)) from None
        if raw_to_at is not None and raw_to_at != []:
            if s["op"] == "drag":
                try:
                    to_at = parse_rel_point(raw_to_at, f"step {i}: to_at")
                except ValueError as e:
                    raise PlanError(str(e)) from None
        if raw_path is not None and raw_path != []:
            if s["op"] == "drag":
                try:
                    path = parse_rel_path(raw_path, f"step {i}: path", at=at, to_at=to_at)
                except ValueError as e:
                    raise PlanError(str(e)) from None
        if s["op"] == "drag":
            if not target.strip():
                raise PlanError(f"step {i}: drag requires a source target")
            raw_to_q = s.get("to_quote") if s.get("to_quote") is not None else args.get("to_quote")
            has_to_q = isinstance(raw_to_q, str) and bool(raw_to_q.strip())
            if not to.strip() and to_at is None and not path and dx == 0 and dy == 0 and not has_to_q:
                raise PlanError(f"step {i}: drag requires destination 'to', 'to_at', 'to_quote', 'path', or non-zero 'dx'/'dy'")
        if s["op"] == "wait_for":
            wk = str(args.get("kind") or "").strip().lower()
            if wk not in WAIT_FOR_KINDS:
                raise PlanError(f"step {i}: unknown wait_for kind {wk!r} (expected element|text|window|change)")
            if not target.strip() and wk != "change":
                raise PlanError(f"step {i}: wait_for requires a target (element/text/window) or kind='change'")
        raw_mode = s.get("mode") if s.get("mode") is not None else (
            args.get("mode") if s["op"] != "fast" else None
        )
        type_mode = ""
        if raw_mode is not None and str(raw_mode).strip():
            if s["op"] != "type":
                raise PlanError(f"step {i}: mode only applies to type steps")
            type_mode = str(raw_mode).strip().lower()
            if type_mode not in TYPE_MODES[1:]:
                raise PlanError(f"step {i}: unknown type mode {raw_mode!r} (replace|append|insert)")
        raw_quote = s.get("quote") if s.get("quote") is not None else (
            args.get("quote") if s["op"] != "fast" else None
        )
        quote = ""
        if raw_quote is not None:
            if not isinstance(raw_quote, str):
                raise PlanError(f"step {i}: quote must be a string")
            quote = raw_quote.strip()
            if quote and s["op"] not in (*CLICK_OPS, "hover", "drag", "point", "annotate"):
                raise PlanError(f"step {i}: quote only applies to pointer/annotation ops")
        raw_nth = s.get("nth") if s.get("nth") is not None else (
            args.get("nth") if s["op"] != "fast" else None
        )
        nth = 1
        if raw_nth is not None:
            if s["op"] not in (*CLICK_OPS, "hover", "drag", "point", "annotate"):
                raise PlanError(f"step {i}: nth only applies to pointer/annotation ops")
            nth = _int(raw_nth, 1, f"step {i}: nth")
            if nth < 1:
                raise PlanError(f"step {i}: nth must be >= 1 (got {nth})")
        raw_to_quote = s.get("to_quote") if s.get("to_quote") is not None else (
            args.get("to_quote") if s["op"] != "fast" else None
        )
        to_quote = ""
        if raw_to_quote is not None:
            if not isinstance(raw_to_quote, str):
                raise PlanError(f"step {i}: to_quote must be a string")
            to_quote = raw_to_quote.strip()
            if to_quote and s["op"] != "drag":
                raise PlanError(f"step {i}: to_quote only applies to drag ops")
        raw_to_nth = s.get("to_nth") if s.get("to_nth") is not None else (
            args.get("to_nth") if s["op"] != "fast" else None
        )
        to_nth = 1
        if raw_to_nth is not None:
            if s["op"] != "drag":
                raise PlanError(f"step {i}: to_nth only applies to drag ops")
            to_nth = _int(raw_to_nth, 1, f"step {i}: to_nth")
            if to_nth < 1:
                raise PlanError(f"step {i}: to_nth must be >= 1 (got {to_nth})")
        ov = _overlay_fields(s, args, i, target)
        steps.append(Step(op=s["op"], label=str(s.get("label") or "")[:60], target=target,
                          text=str(s.get("text") or ""), keys=keys, fast=fast,
                          args=args, amount=amt, destructive=bool(s.get("destructive")) and s["op"] not in OVERLAY_OPS,
                          append=bool(s.get("append")) or type_mode == "append", mode=type_mode,
                          to=to, at=at, to_at=to_at, path=path, dx=dx, dy=dy, delta=delta,
                          modifiers=[] if s["op"] == "key" else mods,
                          button=btn, hold_ms=hold_ms, quote=quote, nth=nth,
                          to_quote=to_quote, to_nth=to_nth, **ov))
    raw_walk = obj.get("walk")
    walk = ""
    if raw_walk is not None and str(raw_walk).strip():
        walk = str(raw_walk).strip().lower()
        if walk not in WALK_MODES[1:]:
            raise PlanError(f"unknown walk mode {raw_walk!r} (expected teach|exit|other)")
    ignore = bool(obj.get("ignore"))
    return Plan("" if ignore else str(obj.get("say") or "").strip()[:SAY_MAX], [] if ignore else steps,
                bool(obj.get("done", True)), ignore, "" if ignore else walk)


def _overlay_fields(s: dict[str, Any], args: dict[str, Any], i: int, target: str) -> dict[str, Any]:
    """Validate and normalize the overlay-op fields of one raw step (non-overlay ops never carry them).

    Accepts fields either flat on the step dict (backwards compatibility) or inside ``args`` (compact schema).
    """
    op = s["op"]
    if op not in OVERLAY_OPS:
        return {}

    def _get(key: str) -> Any:
        val = s.get(key)
        return val if val is not None else args.get(key)

    out: dict[str, Any] = {k: str(_get(k) or "").strip()[:40] for k in ("color", "bg", "size", "anchor")}
    out["ann_id"] = str(_get("id") or "").strip()[:40]
    kind = str(_get("kind") or "").strip().lower()
    if kind and kind not in ANNOTATION_KINDS:
        raise PlanError(f"step {i}: unknown annotation kind {kind!r}")
    out["kind"] = kind
    raw_num = _get("number")
    if raw_num is not None:
        out["number"] = max(1, min(99, _int(raw_num, 1, f"step {i}: number")))
    text = str(s.get("text") or "")
    if op == "annotate" and not target.strip() and not text.strip():
        raise PlanError(f"step {i}: annotate needs a target to mark or text for a card")
    if op == "annotate" and not target.strip() and kind not in ("", "card"):
        raise PlanError(f"step {i}: annotate kind {kind!r} needs an on-screen target")
    if op == "checklist":
        raw_items = _get("items") or []
        items = [" ".join(str(x).split())[:CHECKLIST_ITEM_MAX] for x in raw_items]
        items = [x for x in items if x][:CHECKLIST_MAX_ITEMS]
        if not items:
            raise PlanError(f"step {i}: checklist needs at least one item")
        out["items"] = items
    if op == "check":
        if not target.strip():
            raise PlanError(f"step {i}: check needs the item (number, id or text) in target")
        st = str(_get("status") or "done").strip().lower()
        if st not in CHECK_STATUSES:
            raise PlanError(f"step {i}: unknown checklist status {st!r}")
        out["status"] = st
    if op == "overlay_style" and not any(out[k] for k in ("color", "bg", "size", "anchor")):
        raise PlanError(f"step {i}: overlay_style needs color, bg, size or anchor")
    return out


def _int(v: Any, default: int, what: str) -> int:
    if v is None:
        return default
    if isinstance(v, bool):
        raise PlanError(f"{what} must be an integer")
    try:
        return int(v)
    except (TypeError, ValueError):
        raise PlanError(f"{what} must be an integer") from None


# ── destructive-action backstop ──
DESTRUCTIVE_TARGET = re.compile(
    r"\b(send|submit|post|reply all|delete|remove|trash|erase|discard|uninstall|format|wipe|reset|pay|purchase|buy|"
    r"checkout|check out|place order|order now|confirm order|transfer|empty trash|unsubscribe|close account|"
    r"deactivate|publish|merge|force push|overwrite|permanently|sign out|log out|logout|sign off|log off|"
    r"leave server|leave group|leave channel)\b", re.I)
_DESTRUCTIVE_SHELL = re.compile(
    r"(\brm\s+-\w*[rf]|\brm\s+\S|\bsudo\b|\bmkfs|\bdd\s+if=|\bdrop\s+(table|database)\b|\btruncate\s+table\b|"
    r"git\s+push\b[^\n;&|]*?\s(-f\b|--force)|git\s+reset\s+--hard|docker\s+system\s+prune|git\s+clean\s+-\w*f|"
    r"\bshutdown\b|\breboot\b|\bpoweroff\b|"
    r"\bkill(all)?\s+-9|>\s*/dev/sd|:\(\)\s*\{|\bchmod\s+-R\b|\bchown\s+-R\b|\bshred\b|\bwipefs\b)", re.I)
# Instant-chat apps where bare Enter or '\n' in typed text immediately sends a message.
CHAT_APPS = ("discord", "vesktop", "slack", "signal", "telegram", "element", "matrix", "whatsapp",
             "teams", "microsoft teams", "zulip", "mattermost", "beeper")
# Email clients where bare Enter / '\n' only confirms a To: recipient or inserts a body newline;
# only Ctrl+Enter or clicking Send actually transmits the email.
EMAIL_APPS = ("thunderbird", "geary", "evolution", "protonmail", "proton mail", "kmail", "claws-mail",
              "betterbird", "mailspring", "fastmail")
CHAT_MAIL = CHAT_APPS + EMAIL_APPS
CHAT_TITLES = ("messenger", "whatsapp", "discord", "slack", "linkedin", "telegram", "signal", "teams",
               "element", "matrix", "reddit", "twitter", "x.com")
EMAIL_TITLES = ("gmail", "outlook", "proton mail", "protonmail", "fastmail", "roundcube", "yahoo mail",
                "icloud mail", "thunderbird", "geary", "evolution", "betterbird")
# Whole-word / app-brand instant-chat title matchers: never falsely match "HTMLElement - MDN" or
# "The Matrix (1999) - IMDb" via bare substring checks.
_CHAT_TITLE_RE = re.compile(
    r"(?:"
    r"\b(?:messenger|whatsapp|discord|slack|linkedin|telegram|reddit|twitter|x\.com|microsoft\s+teams)\b"
    r"|\bhome\s*/\s*x\b|\(\d+\)\s*x\b|/\s*x\s*(?:[-–—|·]|$)"
    r"|(?:^|[-–—|·]\s*)(?:element|matrix|signal|teams)(?:\s*[-–—|·]|$)"
    r"|\belement\s+(?:web|chat|desktop|app)\b|app\.element\.io"
    r")",
    re.I,
)
_EMAIL_TITLE_RE = re.compile(
    r"(?:"
    r"\b(?:gmail|outlook|proton\s*mail|fastmail|roundcube|yahoo\s+mail|icloud\s+mail)\b"
    r"|(?:^|[-–—|·]\s*)(?:thunderbird|geary|evolution|betterbird)(?:\s*[-–—|·]|$)"
    r")",
    re.I,
)
_PUBLISH_TITLE_RE = re.compile(r"\b(?:github|gitlab|linear|jira)\b", re.I)
TERMINALS = ("foot", "kitty", "alacritty", "ghostty", "wezterm", "org.wezfurlong.wezterm", "xterm",
             "com.mitchellh.ghostty", "konsole", "org.kde.konsole", "tmux", "gnome-terminal",
             "xfce4-terminal", "tilix", "urxvt")
# Browser window classes (exact class / reverse-DNS leaf) where Ctrl+W closes ONE tab. Exact names only: a Chrome/Brave
# PWA window ("chrome-<app id>-Default") is a single-page app window that Ctrl+W closes outright, so it stays gated.
BROWSERS = ("google-chrome", "google-chrome-beta", "google-chrome-unstable", "chrome", "chromium", "chromium-browser",
            "brave-browser", "brave", "firefox", "firefox-esr", "librewolf", "zen", "zen-browser", "zen_browser",
            "vivaldi", "vivaldi-stable", "microsoft-edge", "thorium-browser", "chromium-debug")
FILE_MANAGERS = ("dolphin", "org.kde.dolphin", "nautilus", "org.gnome.nautilus", "thunar", "pcmanfm",
                 "pcmanfm-qt", "nemo", "yazi", "ranger", "files", "spacefm")
# Genuine destructive-dialog title & body matchers (H2): never match ordinary main-window menus/prose
# like Google Docs' "Format" menu, Dolphin's "Delete" menu item, or Chrome Settings' "Reset settings".
_DIALOG_TITLE_STRONG_RE = re.compile(
    r"\b(are you sure|confirm\s+(?:delete|deletion|remove|removal|erase|format|overwrite|discard|reset|action)|"
    r"permanently\s+(?:delete|remove|erase)|delete\s+permanently|cannot\s+be\s+undone)\b",
    re.I,
)
_DIALOG_TITLE_SHORT_RE = re.compile(
    r"^\s*(?:confirm|delete|remove|erase|format|overwrite|discard|reset)\b",
    re.I,
)
_DIALOG_BODY_STRONG_RE = re.compile(
    r"\b(are you sure|permanently\s+(?:delete|remove|erase)|delete\s+permanently|cannot\s+be\s+undone|"
    r"confirm\s+(?:delete|deletion|remove|removal|erase|format|overwrite|discard|reset)|"
    r"overwrite\s+(?:existing|this|the)\s+file|discard\s+(?:unsaved|all)\s+changes|"
    r"erase\s+(?:disk|drive|all)|format\s+(?:disk|drive|partition))\b",
    re.I,
)
_DIALOG_ROLE_LINE_RE = re.compile(
    r"^\[(?:dialog|alert)\].*\b(delete|remove|erase|format|overwrite|discard|reset|confirm|are you sure|permanently)\b",
    re.I | re.M,
)
_MAIN_APP_TITLE_SUFFIX_RE = re.compile(
    r"\s+[-–—|·]\s+(?:google\s+chrome|chromium|firefox|mozilla\s+firefox|google\s+docs|libreoffice|vs\s*code|"
    r"visual\s+studio\s+code|dolphin|thunar|nautilus|files|settings|obsidian|slack|discord)\s*$",
    re.I,
)
_KEY_CANON = {
    "control": "ctrl", "ctrl_l": "ctrl", "ctrl_r": "ctrl",
    "shift_l": "shift", "shift_r": "shift",
    "alt_l": "alt", "alt_r": "alt",
    "meta": "super", "win": "super", "windows": "super", "mod4": "super", "cmd": "super", "super_l": "super",
    "return": "enter", "kp_enter": "enter",
    "del": "delete", "kp_delete": "delete",
}


def _norm_chord(keys: list[str]) -> set[str]:
    return {_KEY_CANON.get(k.strip().lower(), k.strip().lower()) for k in keys if k.strip()}


def _is_chat(app: str, title: str) -> bool:
    """Instant-chat apps where bare Enter or newline sends a message immediately."""
    a = app.strip().lower()
    leaf = a.rsplit(".", 1)[-1]
    if a in CHAT_APPS or leaf in CHAT_APPS or any(c in a for c in CHAT_APPS if len(c) >= 5):
        return True
    return bool(_CHAT_TITLE_RE.search(title or ""))


def _is_email(app: str, title: str) -> bool:
    """Email clients where bare Enter/newline edits fields/body and only Ctrl+Enter or Send transmits."""
    a = app.strip().lower()
    leaf = a.rsplit(".", 1)[-1]
    if a in EMAIL_APPS or leaf in EMAIL_APPS or any(c in a for c in EMAIL_APPS if len(c) >= 5):
        return True
    return bool(_EMAIL_TITLE_RE.search(title or ""))


def _is_publish_app(app: str, title: str) -> bool:
    return _is_chat(app, title) or _is_email(app, title) or bool(_PUBLISH_TITLE_RE.search(title or ""))


def _is_terminal(app: str, title: str = "") -> bool:
    a = app.strip().lower()
    t = title.strip().lower()
    if a in TERMINALS or a == "st":
        return True
    leaf = a.rsplit(".", 1)[-1]
    if leaf in TERMINALS or leaf == "st":
        return True
    if any(term in a for term in TERMINALS if len(term) >= 4):
        return True
    return "tmux" in t


def _is_browser(app: str) -> bool:
    a = app.strip().lower()
    return a in BROWSERS or a.rsplit(".", 1)[-1] in BROWSERS


def _closes_one_browser_tab(step: Step, app: str) -> bool:
    """A single Ctrl+W in a browser closes one tab (runs at once, never asks); repeated / held
    (key-repeat) Ctrl+W stays gated."""
    return (step.op == "key" and _norm_chord(step.keys) == {"ctrl", "w"} and step.amount <= 1
            and step.hold_ms <= 0 and _is_browser(app))


# Window/app close chords: they act on the active window only, so the target is never ambiguous.
_CLOSE_CHORDS = ({"alt", "f4"}, {"ctrl", "shift", "w"}, {"super", "w"}, {"ctrl", "q"})
# A click on a window's own close control ("the close button", "#12 Close", "Close window"), never "Close account".
_CLOSE_CONTROL = re.compile(
    r"^\s*(?:#\d+\s+)?(?:the\s+)?(?:(?:push\s+)?button\s+)?['\"]?(?:(?:window|app|tab|title\s*bar)\s+)?close"
    r"(?:\s+(?:window|app|application|tab|button|icon))*['\"]?\s*$", re.I)


def is_window_close(step: Step, app: str = "", title: str = "") -> bool:
    """Closing a window or app: a close / quit chord on the
    active window, Ctrl+W outside a terminal, Ctrl+D in a terminal, a single window_action close, or a click on a
    window close control. These never need confirming by themselves; an *ambiguous* window_action close (an app
    name matching several open windows) is confirmed by the brain, which can see the open windows. A destructive
    label ("Close account", "Discard and close") means more than a plain close: not a window close then."""
    if DESTRUCTIVE_TARGET.search(step.label):
        return False
    if step.op == "key" and step.amount <= 1 and step.hold_ms <= 0:
        chord = _norm_chord(step.keys)
        if chord in _CLOSE_CHORDS:
            return True
        if chord == {"ctrl", "w"} and not _is_terminal(app, title):
            return True
        if chord == {"ctrl", "d"} and _is_terminal(app, title):
            return True
    if step.op == "fast" and step.fast == "window_action" and str(step.args.get("action") or "").strip().lower() == "close":
        return True
    return step.op == "click" and bool(_CLOSE_CONTROL.match(step.target)) and not DESTRUCTIVE_TARGET.search(step.target)


def _is_file_manager(app: str, title: str = "") -> bool:
    a = app.strip().lower()
    t = title.strip().lower()
    leaf = a.rsplit(".", 1)[-1]
    if a in FILE_MANAGERS or leaf in FILE_MANAGERS or a == "lf" or leaf == "lf":
        return True
    if any(fm in a for fm in FILE_MANAGERS if len(fm) >= 4 and fm != "files"):
        return True
    # Terminal-hosted file managers (yazi / ranger) show their name in the terminal title
    return bool(re.search(r"\b(yazi|ranger)\b", t))


def _dialog_phrase_from_word(word: str) -> str:
    w = word.lower()
    for verb in ("delete", "remove", "erase", "format", "overwrite", "discard", "reset"):
        if verb in w:
            return f"Confirm {verb}"
    return "Confirm dialog action"


def _is_destructive_dialog(title: str = "", dialog_text: str = "") -> str | None:
    """True only for genuine destructive modal/confirm dialogs, never normal app windows with menus/prose."""
    t = (title or "").strip()
    if t:
        if m := _DIALOG_TITLE_STRONG_RE.search(t):
            return _dialog_phrase_from_word(m.group(1))
        # Short standalone dialog titles ("Delete file?", "Format Drive", "Overwrite existing file",
        # "Discard unsaved changes", "Reset settings") without a full app suffix ("... - Google Chrome").
        if not _MAIN_APP_TITLE_SUFFIX_RE.search(t) and len(t.split()) <= 6:
            if m := _DIALOG_TITLE_SHORT_RE.search(t):
                return _dialog_phrase_from_word(m.group(0))
    body = (dialog_text or "").strip()
    if body:
        if m := _DIALOG_BODY_STRONG_RE.search(body):
            return _dialog_phrase_from_word(m.group(1))
        if m := _DIALOG_ROLE_LINE_RE.search(body):
            return _dialog_phrase_from_word(m.group(1))
    return None


LABEL_MAX = 40  # confirm phrases are cut on a word boundary at this length


def clip_words(text: str, n: int = LABEL_MAX) -> str:
    """``text`` cut to at most ``n`` chars on a word boundary (``…`` marks the cut), never mid-word."""
    text = " ".join(text.split())
    if len(text) <= n:
        return text
    cut = text[:n - 1]
    sp = cut.rfind(" ")
    if sp >= n // 3:  # keep at least a third: one giant word is still cut rather than emptied
        cut = cut[:sp]
    return cut.rstrip(" ,;:-—–") + "…"


def _model_label(step: Step) -> str:
    """The model's own label, only when it is the short action phrase the prompt asks for (not locator prose)."""
    lb = " ".join(step.label.split())
    return lb if lb and len(lb.split()) <= 5 else ""


def needs_confirm(step: Step, app: str = "", title: str = "", typed_before: str = "",
                  dialog_text: str = "") -> str | None:
    """A short action phrase for the confirm prompt if this step is destructive, else None.

    ``typed_before`` is text typed earlier in the same plan (Enter in a terminal runs it; Enter in a chat sends it).
    ``dialog_text`` is visible active dialog/UI text so Enter on a destructive confirm modal is always gated even
    when the window title is generic.
    The model's own ``destructive`` flag gates too; the phrase then prefers its (short) label, then the local reason,
    then what the step really does ("Send message in Crew Hangout", never a bare "Press Enter")."""
    if _closes_one_browser_tab(step, app) or is_window_close(step, app, title):
        return None  # even when the planner flagged it destructive
    local = _local_reason(step, app, title, typed_before, dialog_text)
    if step.destructive:
        why = _model_label(step) or local or _phrase(step, app, title, typed_before)
    else:
        why = local
    return clip_words(why) if why is not None else None


def _is_enter(step: Step) -> bool:
    return any(k.lower() in ("enter", "return", "kp_enter") for k in step.keys)


def _where_name(app: str, title: str) -> str:
    """A short name for the window: its title's first segment ("Crew Hangout - Google Chrome" -> "Crew Hangout")."""
    t = re.split(r"\s+[-–—|·]\s+", title.strip())[0].strip() if title.strip() else ""
    name = t or (app[:1].upper() + app[1:] if app else "")
    return clip_words(name, 22)


def _send_phrase(app: str, title: str) -> str:
    where = _where_name(app, title)
    return f"Send message in {where}" if where else "Send message"


def _local_reason(step: Step, app: str, title: str, typed_before: str, dialog_text: str = "") -> str | None:
    if step.op in ("click", "double_click", "triple_click", "middle_click") and DESTRUCTIVE_TARGET.search(step.target):
        return _model_label(step) or _phrase(step)
    if step.op == "drag" and (DESTRUCTIVE_TARGET.search(step.to) or DESTRUCTIVE_TARGET.search(step.target)):
        return _model_label(step) or _phrase(step)
    if step.op == "type" and "\n" in step.text and _is_terminal(app, title) and \
            _DESTRUCTIVE_SHELL.search(typed_before + step.text):
        return _model_label(step) or "Run command"  # typing alone runs nothing; a newline (or the Enter below) does
    if step.op == "type" and "\n" in step.text and _is_chat(app, title):
        return _send_phrase(app, title)
    if step.op == "key":
        chord = _norm_chord(step.keys)
        if _is_enter(step):
            if chord == {"ctrl", "enter"} and _is_publish_app(app, title):
                return _send_phrase(app, title)
            if _is_chat(app, title):
                return _send_phrase(app, title)
            if (dlg := _is_destructive_dialog(title, dialog_text)) is not None:
                return _model_label(step) or dlg
            if _is_terminal(app, title) and _DESTRUCTIVE_SHELL.search(typed_before):
                return "Run command"
        if chord in _CLOSE_CHORDS or (chord == {"ctrl", "w"} and not _is_terminal(app, title)):
            return _model_label(step) or "Close several tabs/windows"  # repeated / held close chord
        if chord == {"shift", "delete"}:
            return _model_label(step) or "Delete permanently"
        if chord == {"delete"} and _is_file_manager(app, title):
            return _model_label(step) or "Delete file"
        if _is_terminal(app, title):
            if chord == {"ctrl", "c"}:
                return _model_label(step) or "Interrupt terminal process"
            if chord == {"ctrl", "d"}:  # a single Ctrl+D is a plain close (above); repeated / held exits nested shells
                return _model_label(step) or "Exit several shells (Ctrl+D)"
    if step.op == "fast" and step.fast == "qs_ipc" and re.search(r"(power|shutdown|reboot|logout|suspend)",
                                                                   json.dumps(step.args), re.I):
        return step.label or "Power action"
    if step.op == "fast" and step.fast == "qs_ipc" and str(step.args.get("target") or "").strip().lower() == "lock" \
            and str(step.args.get("function") or "").strip().lower() == "lock":
        return _model_label(step) or "Lock screen"
    return None


def _phrase(step: Step, app: str = "", title: str = "", typed_before: str = "") -> str:
    """What the step really does, as a confirm phrase."""
    if step.op == "key":
        if _is_enter(step):
            if app.lower() in TERMINALS:
                return "Run command"
            if typed_before.strip() or _is_chat(app, title) or _is_email(app, title):
                return _send_phrase(app, title)  # Enter after typing a message sends it
        return "Press " + "+".join(k[:1].upper() + k[1:] for k in step.keys)
    if step.op == "type":
        return _send_phrase(app, title) if "\n" in step.text else "Type text"
    if step.op == "fast":
        return step.fast.replace("_", " ").capitalize()
    if step.op == "drag":
        src = element_name(step.target) or "item"
        dst = element_name(step.to) if step.to else ""
        return clip_words(f"Drag {src} to {dst}" if dst else f"Drag {src}")
    verb = {
        "right_click": "Right-click",
        "double_click": "Double-click",
        "triple_click": "Triple-click",
        "middle_click": "Middle-click",
        "hover": "Hover",
    }.get(step.op, step.op.capitalize())
    target = element_name(step.target)
    if not target:
        return verb
    if step.op in ("right_click", "hover") or DESTRUCTIVE_TARGET.search(target) is None:
        return clip_words(f"{verb} {target}")
    return clip_words(target[:1].upper() + target[1:])  # a destructive control's name already reads as the action


_ARTICLE = re.compile(r"^(the|a|an)\s+", re.I)
# a locator's role word ends the element's name: "Reset all preferences button at the bottom" -> "Reset all preferences"
_ROLE_TAIL = re.compile(r"\s+(button|link|menu item|item|tab|icon|option|entry|checkbox|check box|toggle|switch)\b.*$",
                        re.I)
# ... and so does a position phrase: "Reset near the bottom of the page" -> "Reset"
_WHERE_TAIL = re.compile(r"\s+(near|at|in|on|under|below|above|beside|next to|inside|to the (left|right) of)\s+"
                         r"(the\s+)?(top|bottom|left|right|corner|page|end|side|dialog|window|screen|list|menu|form|toolbar|"
                         r"sidebar|panel|section|header|footer|danger zone)\b.*$", re.I)


_CID_TARGET = re.compile(r"^\s*#(\d+)(?:\s+(.*))?$")


def parse_cid_target(target: str) -> tuple[int | None, str]:
    """Parse an optional compact AT-SPI candidate ID prefix (``"#12 Reply"`` -> ``(12, "Reply")``)."""
    m = _CID_TARGET.match(target or "")
    if m is None:
        return None, (target or "").strip()
    return int(m.group(1)), (m.group(2) or "").strip()


def element_name(target: str) -> str:
    """The element's own name from a locator description ("the Delete account button" -> "Delete account")."""
    _, cleaned = parse_cid_target(target)
    t = _ARTICLE.sub("", " ".join(cleaned.split())).strip(" '\"")
    for rx in (_WHERE_TAIL, _ROLE_TAIL):
        cut = rx.sub("", t)
        if cut.strip():
            t = cut
    return t.strip(" '\",.")


# ── typing: replace vs append vs insert ──
_APPEND = re.compile(
    r"\b("
    r"append(?:s|ed|ing)?|"
    r"add(?:s|ed|ing)?\b.{0,40}\b(?:to|onto|after)\b|"
    r"(?:at|to|on|onto)\s+the\s+end\b|"
    r"keep\s+what\b|"
    r"(?:continue|keep)\s+(?:typing|writing)\b"
    r")",
    re.I,
)
_INSERT = re.compile(
    r"\b("
    r"insert(?:s|ed|ing)?|"
    r"(?:at|from)\s+(?:the\s+)?(?:cursor|caret)|"
    r"(?:right\s+)?here|"
    r"(?:put|add|type|write)\b.{0,30}\b(?:before|after|between)\s+(?:the\s+)?\w+"
    r")\b",
    re.I,
)
_STEP_TEXT_SENTINEL = "__popoff_step_text__"
_CLAUSE_SENTENCE_SPLIT = re.compile(r"[.!?;]+")
_ACTION_VERB = (
    r"(?:set|change|replace|rename|overwrite|clear|erase|delete|click|select|focus|open|switch|go|move|"
    r"type|write|enter|put|insert|add|append|continue|keep|save|submit|send|press|hit|don'?t|do\s+not)"
)
_ACTION_VERB_RE = re.compile(rf"\b{_ACTION_VERB}\b", re.I)
# Split clauses on conjunctions / commas ONLY when followed by a new command/UI action clause (optionally preceded
# by a brief field lead-in like "in the notes ..."), never inside a dictated payload like "add milk and eggs to ...".
_CLAUSE_NEXT_ACTION_LEAD = (
    rf"(?:(?:just|please)\s+)?"
    rf"(?:(?:in|into|on|at|to)\s+(?:the\s+)?[a-z0-9' -]{{1,25}}?,?\s+)?"
    rf"{_ACTION_VERB}\b"
)
_CLAUSE_SPLIT_CAND = re.compile(
    rf"(?:,?\s+\b(?:and\s+then|and\s+also|after\s+that|then|and)\b\s+|,\s+)(?={_CLAUSE_NEXT_ACTION_LEAD})",
    re.I,
)
_BARE_TYPE_CLAUSE = re.compile(r"^\s*(?:just\s+)?(?:type|write|enter|insert)\b", re.I)
_REPLACE_VERB_RE = re.compile(r"\b(?:set|change|replace|rename|overwrite|clear)\b", re.I)
_SETUP_APPEND_RE = re.compile(
    r"(?:\bkeep\s+what\b|\bdon'?t\s+(?:clear|replace|overwrite|erase)\b|"
    r"\b(?:go|move|jump|scroll|click)\s+(?:at|to)\s+the\s+end\b|^\s*(?:at|to)\s+the\s+end\b)",
    re.I,
)
_TARGET_STOP_WORDS = frozenset({
    "the", "a", "an", "in", "on", "of", "to", "for", "field", "box", "input", "entry", "text", "area", "textarea",
    "button", "edit", "line", "bar", "control",
})


def _word_bounded(pattern: str, first: str, last: str) -> str:
    prefix = r"(?<!\w)" if first.isalnum() or first == "_" else ""
    suffix = r"(?!\w)" if last.isalnum() or last == "_" else ""
    return f"{prefix}{pattern}{suffix}"


def _mask_step_text(said: str, text: str) -> tuple[str, bool]:
    raw = (text or "").strip()
    if not raw:
        return said, False
    parts = raw.split()
    if parts:
        exact_pat = _word_bounded(r"\s+".join(re.escape(p) for p in parts), parts[0][0], parts[-1][-1])
        masked, count = re.compile(exact_pat, re.I).subn(f" {_STEP_TEXT_SENTINEL} ", said)
        if count > 0:
            return masked, True
    # Punctuation-tolerant fallback (handles leading ", ", trailing ".", quotes, or added internal commas)
    words = _TOK.findall(raw.lower())
    if words:
        flex_pat = _word_bounded(
            r"[\s,;:\-\u2013\u2014'\"()]+".join(re.escape(w) for w in words),
            words[0][0],
            words[-1][-1],
        )
        masked, count = re.compile(flex_pat, re.I).subn(f" {_STEP_TEXT_SENTINEL} ", said)
        if count > 0:
            return masked, True
    return said, False


def _split_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    for sent in _CLAUSE_SENTENCE_SPLIT.split(text):
        cur = sent.strip()
        while cur:
            split_done = False
            for m in _CLAUSE_SPLIT_CAND.finditer(cur):
                left = cur[:m.start()].strip()
                if left and _ACTION_VERB_RE.search(left):
                    clauses.append(left)
                    cur = cur[m.end():].strip()
                    split_done = True
                    break
            if not split_done:
                break
        if cur:
            clauses.append(cur)
    return clauses


def _matched_clause_indices(step: Step, said: str, target: str) -> tuple[list[str], list[int]]:
    masked, found_verbatim = _mask_step_text(said, step.text)
    clauses = _split_clauses(masked)
    if not clauses:
        return [], []
    target_words = {
        w for w in _TOK.findall(element_name(target).lower())
        if len(w) >= 2 and w not in _TARGET_STOP_WORDS
    }

    def _target_overlap(idx: int) -> int:
        if not target_words:
            return 0
        cl_words = set(_TOK.findall(clauses[idx].lower()))
        score = len(target_words & cl_words)
        if score == 0 and idx > 0 and _BARE_TYPE_CLAUSE.match(clauses[idx]):
            prev_words = set(_TOK.findall(clauses[idx - 1].lower()))
            score = len(target_words & prev_words)
        return score

    if found_verbatim:
        hits = [i for i, c in enumerate(clauses) if _STEP_TEXT_SENTINEL in c]
        if len(hits) == 1:
            return clauses, hits
        if len(hits) > 1:
            if target_words:
                scored = [(i, _target_overlap(i)) for i in hits]
                best = max(s for _, s in scored)
                if best > 0:
                    return clauses, [i for i, s in scored if s == best]
            return clauses, hits

    if len(clauses) == 1:
        return clauses, [0]

    text_words = {w for w in _TOK.findall((step.text or "").lower()) if len(w) >= 2}
    scores: list[int] = []
    for i, c in enumerate(clauses):
        cl_words = set(_TOK.findall(c.lower()))
        score = 2 * len(text_words & cl_words) + 3 * len(target_words & cl_words)
        if i > 0 and _BARE_TYPE_CLAUSE.match(c) and target_words:
            prev_words = set(_TOK.findall(clauses[i - 1].lower()))
            score += 2 * len(target_words & prev_words)
        scores.append(score)
    best_score = max(scores)
    if best_score <= 0:
        return clauses, []
    return clauses, [i for i, s in enumerate(scores) if s == best_score]


def wants_append(step: Step, said: str, *, target: str = "") -> bool:
    """Type into a field PopOff just focused: replace its text (the default for "click X, type Y" / "set X to Y")
    unless the model flagged ``append`` / ``mode="append"`` or the utterance clause for *this* step asks to add /
    append / continue typing (checked outside the typed text itself so a different clause never leaks)."""
    if step.mode == "append":
        return True
    if step.mode in ("replace", "insert"):
        return False
    if step.append:
        return True
    if not said or not said.strip():
        return False

    clauses, idxs = _matched_clause_indices(step, said, target)
    if not idxs:
        return False

    def _clause_wants_append(idx: int) -> bool:
        cl = clauses[idx].replace(_STEP_TEXT_SENTINEL, " ")
        if _APPEND.search(cl):
            return True
        if idx > 0 and _BARE_TYPE_CLAUSE.match(cl) and not _REPLACE_VERB_RE.search(cl):
            prev = clauses[idx - 1].replace(_STEP_TEXT_SENTINEL, " ")
            if _SETUP_APPEND_RE.search(prev) and _APPEND.search(prev):
                return True
        return False

    return all(_clause_wants_append(i) for i in idxs)


def resolve_type_mode(step: Step, said: str, *, target: str = "") -> Literal["replace", "append", "insert"]:
    """Resolve effective typing mode (``"replace"`` | ``"append"`` | ``"insert"``) for a ``type`` step.

    Explicit ``step.mode`` always wins; otherwise ``step.append`` selects ``"append"``, else clause-scoped
    utterance cues select ``"insert"`` (insert at caret) or ``"append"`` (end of field), defaulting to ``"replace"``.
    """
    if step.mode == "insert":
        return "insert"
    if step.mode == "append":
        return "append"
    if step.mode == "replace":
        return "replace"
    if step.append:
        return "append"
    if not said or not said.strip():
        return "replace"

    clauses, idxs = _matched_clause_indices(step, said, target)
    if idxs:
        def _clause_wants_insert(idx: int) -> bool:
            cl = clauses[idx].replace(_STEP_TEXT_SENTINEL, " ")
            return bool(_INSERT.search(cl)) and not _REPLACE_VERB_RE.search(cl)

        if all(_clause_wants_insert(i) for i in idxs):
            return "insert"

    if wants_append(step, said, target=target):
        return "append"
    return "replace"


# ── spoken confirm replies ──
_TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
# a decisive yes on its own ("yes", "yeah, go ahead", "I'm sure", "continue"); weak words ("okay", "sure", "fine", "please")
# only count next to one of these, so a bare "Okay." from someone else in the room never approves
_STRONG = {"yes", "yeah", "yep", "yup", "yea", "ya", "yah", "confirm", "confirmed", "affirmative", "absolutely",
           "definitely", "certainly", "correct", "proceed", "go", "continue"}
_STRONG_PHRASES = (("do", "it"), ("go", "ahead"), ("send", "it"), ("delete", "it"), ("run", "it"), ("go", "for", "it"),
                   ("of", "course"), ("i'm", "sure"), ("im", "sure"), ("i", "am", "sure"), ("why", "not"),
                   ("that's", "right"), ("thats", "right"), ("do", "that"), ("send", "that"), ("delete", "that"))
_WEAK = {"ok", "okay", "sure", "fine", "please", "alright", "right", "cool", "k", "guess"}
# words that may fill out an approval ("yes, I'm sure", "yeah, go ahead and send it", "yes please, delete the file")
_FILLER = {"i'm", "im", "i", "am", "sure", "please", "do", "it", "that", "this", "them", "go", "ahead", "and", "now",
           "just", "the", "a", "my", "send", "delete", "run", "remove", "submit", "post", "trash", "confirm", "proceed",
           "continue", "for", "of", "course", "why", "not", "that's", "thats", "right", "totally", "really", "positive",
           "yes", "yeah", "yep", "yup", "ok", "okay", "fine", "alright", "cool", "absolutely", "definitely", "certainly",
           "correct", "message", "file", "account", "email", "one", "already", "then", "so", "oh", "uh", "um", "hey",
           "popoff", "pop", "off", "let's", "lets", "lol", "you", "can", "bet", "k", "ya", "yah", "yea"}
# a negation anywhere declines ("yeah, don't", "yes actually cancel"); "why not" is an idiom for yes
_NEGATION = re.compile(r"\b(no|nope|not|never|don'?t|do not|cancel|stop|wait|hold on|hang on|abort|never ?mind|nah)\b|"
                       r"n't\b", re.I)
_NO = re.compile(r"^\W*(no|nope|nah|cancel|don'?t|do not|stop|never ?mind|abort|wait|hold on|hang on)\b", re.I)
# a caveat or a change of plan: not a yes; it reads as a new command / correction (which declines the pending action too)
_CAVEAT = re.compile(r"\b(actually|instead|but|change|first|later|except|unless|rather|before)\b", re.I)
_DECLINE_ONLY_WORDS = frozenset({
    "no", "nope", "nah", "not", "never", "mind", "nevermind", "dont", "don't", "do", "doesnt", "doesn't",
    "cancel", "stop", "wait", "hold", "hang", "on", "abort", "forget", "skip", "leave", "drop", "quit", "alone", "be",
    "it", "that", "this", "them", "please", "thanks", "thank", "you", "now", "yet", "just", "actually",
    "really", "sure", "okay", "ok", "yes", "yeah", "yep", "yup", "correct", "right", "hey", "popoff",
    "pop", "off", "uh", "um", "oh", "i", "i'm", "im", "am", "we", "let's", "lets", "the", "a", "my",
    "send", "delete", "remove", "run", "submit", "post", "trash", "close", "lock", "continue",
    "message", "file", "email", "account", "command", "action", "one", "thing", "all", "everything",
    "second", "sec", "moment", "minute",
})
_LEADING_DECLINE_WORD = re.compile(
    r"^\W*(?:(?:hey\s+)?pop\s*off\W+)?"
    r"(?:no(?:\s+thank(?:s|\s+you))?|nope|nah|cancel|abort|never\s*mind|wait|hold\s+on|hang\s+on|stop)"
    r"\b[\s,.;:\u2014\u2013-]*",
    re.I,
)
_LEADING_NEGATED_CLAUSE = re.compile(
    r"^\W*(?:(?:yes|yeah|yep|yup|ok|okay|sure|hey|pop\s*off)[\s,]+)*"
    r"(?:don'?t|do\s+not|never|not|no|nope|nah|cancel|abort|never\s*mind|wait|hold\s+on|hang\s+on|stop)\b"
    r"[^,.;:\u2014\u2013]*?(?:[,.;:\u2014\u2013]+\s*|\s+-\s+|\s+\bbut\b\s+)(?=\S)",
    re.I,
)
_STARTS_NEGATED_RE = re.compile(
    r"^\W*(?:don'?t|do\s+not|not|never|no|nope|nah|cancel|abort|never\s*mind|stop|wait|hold\s+on|hang\s+on)\b",
    re.I,
)
_SELF_REFUSAL_RE = re.compile(
    r"^\W*(?:i'?ll|i\s+will|i'?m|i\s+am|we'?ll|that'?s|it'?s|this\s+is)\b",
    re.I,
)
_CORRECTION_LEAD_STRIP = re.compile(
    r"^\W*(?:(?:actually|just|please|but|then|instead|go\s+ahead\s+and|can\s+you|could\s+you|would\s+you|let'?s)\b[\s,]*)+",
    re.I,
)
_ACTIONABLE_CORRECTION_VERB = re.compile(
    r"^(?:click|double[- ]click|right[- ]click|triple[- ]click|middle[- ]click|hover|drag|press|hit|scroll|"
    r"type|write|enter|put|insert|add|append|edit|change|rename|replace|set|update|fix|make|move|open|launch|"
    r"start|run|close|switch|go|focus|use|pick|choose|select|check|uncheck|toggle|enable|disable|turn|mute|"
    r"unmute|pause|play|save|export|archive|copy|paste|cut|undo|redo|send|email|mail|reply|respond|message|"
    r"dm|text|post|submit|share|forward|delete|remove|trash|search|find|google|look|show|read|summari[sz]e|"
    r"explain|compare|count|tell|ask|call|do|try|clear|resize|maximi[sz]e|minimi[sz]e|float|pin|split|tile|"
    r"zoom|reload|refresh|download|upload|install|print|record|screenshot|sleep|dictate)\b",
    re.I,
)
_DEFER_DO_RE = re.compile(r"^do\s+(?:it|that|this)\s+later\b", re.I)
_EXPLICIT_REDIRECT_RE = re.compile(r"\b(instead|rather)\b", re.I)
_LEADING_YES_CAVEAT = re.compile(
    r"^\W*(?:(?:yes|yeah|yep|yup|sure|ok|okay|alright|fine|correct|right|continue)\b[\s,.;:\u2014\u2013-]*)+(?:\bbut\b[\s,.;:\u2014\u2013-]*)?",
    re.I,
)
_CHANGED_MIND_RE = re.compile(r"\bchanged\s+my\s+mind\b", re.I)


@dataclass(frozen=True)
class ConfirmReply:
    """Structured parse of a spoken reply to an active confirmation prompt.

    * ``approve``: decisive yes (``"yes"``, ``"continue"``, ``"go ahead"``).
    * ``decline``: plain refusal with no replacement task (``"no"``, ``"no wait"``, ``"don't send it"``).
    * ``correct``: declined the pending action AND supplied a replacement/correction in ``correction``
      (``"No, send it to Bob instead"`` -> ``correction="send it to Bob instead"``).
    * ``weak``: ambiguous weak agreement (``"Okay."``, ``"Sure."``) — neither approves nor declines.
    * ``command``: standalone new command (``"switch to Chrome"``) — declines and runs ``correction``.
    """

    kind: Literal["approve", "decline", "correct", "weak", "command"]
    correction: str = ""


def _strong(words: list[str]) -> bool:
    if any(w in _STRONG for w in words):
        return True
    return any(tuple(words[i:i + len(p)]) == p for p in _STRONG_PHRASES for i in range(len(words)))


def _extract_decline_correction(text: str, action: str = "") -> str | None:
    """If a negated confirm reply carries a trailing actionable redirection/correction
    (e.g. ``"No, send it to Bob instead"``, ``"No, click the second one"``, ``"No, use Firefox"``),
    return the cleaned trailing correction text; return ``None`` for plain, polite, or explanatory declines."""
    raw = " ".join(text.split()).strip()
    if not raw:
        return None
    if _CHANGED_MIND_RE.search(raw) and not _EXPLICIT_REDIRECT_RE.search(raw):
        return None
    allowed_decline = _DECLINE_ONLY_WORDS | set(_TOK.findall(action.lower()))
    rem = raw
    peeled = False
    for _ in range(4):
        m_w = _LEADING_DECLINE_WORD.match(rem)
        if m_w is not None:
            rem = rem[m_w.end():].strip()
            peeled = True
            continue
        m_cl = _LEADING_NEGATED_CLAUSE.match(rem)
        if m_cl is not None:
            rem = rem[m_cl.end():].strip()
            peeled = True
            continue
        break
    if not peeled or not rem:
        return None
    # A trailing clause that is still negated (e.g. "No, don't send it to Bob", "No, not right now") is a plain decline
    if _STARTS_NEGATED_RE.match(rem):
        return None
    # Polite/explanatory statements ("I'll do it myself", "that's wrong", "it's fine", "I'm good") are plain declines
    if _SELF_REFUSAL_RE.match(rem):
        return None
    rem_words = _TOK.findall(rem.lower())
    if not rem_words or all(w in allowed_decline for w in rem_words):
        return None
    probe = _CORRECTION_LEAD_STRIP.sub("", rem).strip()
    if not probe or _DEFER_DO_RE.match(probe):
        return None
    if _ACTIONABLE_CORRECTION_VERB.match(probe):
        return rem
    if _EXPLICIT_REDIRECT_RE.search(rem):
        return rem
    return None


def parse_confirm_reply(text: str, action: str = "") -> ConfirmReply:
    """Parse a spoken reply to an active confirmation prompt into a structured ``ConfirmReply``."""
    raw = " ".join(text.split()).strip()
    if not raw:
        return ConfirmReply("command", "")
    t = re.sub(r"\bwhy\s+not\b", "why_not", raw.lower())
    has_neg = bool(_NO.match(t)) or bool(_NEGATION.search(t.replace("why_not", "")))
    if has_neg:
        corr = _extract_decline_correction(raw, action)
        if corr is not None:
            return ConfirmReply("correct", corr)
        return ConfirmReply("decline")
    if _CAVEAT.search(t):
        corr = _LEADING_YES_CAVEAT.sub("", raw).strip() or raw
        return ConfirmReply("correct", corr)
    words = [w for w in _TOK.findall(t.replace("why_not", "why not"))]
    if not words:
        return ConfirmReply("command", raw)
    allowed = _FILLER | set(_TOK.findall(action.lower()))
    if _strong(words) and all(w in allowed or w in _STRONG for w in words):
        return ConfirmReply("approve")
    if weak_yes(raw):
        return ConfirmReply("weak")
    return ConfirmReply("command", raw)


def confirm_correction(text: str, action: str = "") -> str | None:
    """Return the trailing correction text if ``text`` is a decline-with-correction or caveat, else ``None``."""
    parsed = parse_confirm_reply(text, action)
    return parsed.correction if parsed.kind == "correct" and parsed.correction else None


def confirm_reply(text: str, action: str = "") -> bool | None:
    """True (yes) / False (no) / None (correction / new command / weak yes).

    A pure negation declines ("yeah, do not do that", "yes actually cancel" -> False; "sure, why not" -> True),
    a decline-with-correction ("No, send it to Bob instead") or caveat ("yes, but change the name first") returns
    None so the caller declines the pending action and preserves the correction instead of dropping it, and a yes
    needs one decisive word or phrase ("yes", "continue", "yeah, go ahead and send it", "yes, I'm sure", "do it")
    with nothing in it but approval words and the words of the pending ``action``. A bare "okay" / "sure" / "please"
    is *unclear* (``weak_yes``): it never approves on its own."""
    parsed = parse_confirm_reply(text, action)
    if parsed.kind == "approve":
        return True
    if parsed.kind == "decline":
        return False
    return None


def weak_yes(text: str) -> bool:
    """Only weak agreement ("Okay.", "Sure.", "Fine, please"): too ambiguous to approve, too short to be a command."""
    words = _TOK.findall(text.lower())
    return bool(words) and len(words) <= 4 and any(w in _WEAK for w in words) and \
        all(w in _WEAK or w in _FILLER for w in words) and not _strong(words) and _NEGATION.search(text) is None
