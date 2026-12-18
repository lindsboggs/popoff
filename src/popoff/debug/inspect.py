"""Inspection helpers and CLI formatting for ``popoff debug path|last|clean``."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .recorder import clean_sessions, default_debug_dir, list_sessions

# Standalone events worth surfacing outside a turn (noisy partials/state chatter are omitted unless nothing else).
_NOTABLE_STANDALONE = frozenset({
    "daemon.start", "daemon.stop", "daemon.stderr", "error", "brain.error", "engine.error",
    "voice.interrupt", "voice.final", "stt.error", "stt.reconnect", "stt.go_away",
    "ctl.toggle", "ctl.mute", "ctl.unmute", "ctl.stop", "ctl.panic", "ctl.resume", "ctl.quit",
    "engine.takeover", "engine.cancelled", "engine.tier0", "engine.step_done",
    "frame.capture_error", "frame.write_error",
    # closed-loop verification, the A-then-B queue, and stalled-model recovery
    "engine.verify", "brain.queue", "brain.dequeue", "brain.queue_drop", "brain.queue_cancel", "brain.plan_retry",
    "brain.speculate_abandon", "voice.speculative_clause", "voice.early_dedup", "voice.early_extension",
    "voice.early_extension_dropped",
})
# Events that annotate the running turn (queued follow-ups, retries, verified no-ops) rather than a step.
_TURN_NOTES = frozenset({
    "brain.queue", "brain.dequeue", "brain.queue_drop", "brain.queue_cancel", "brain.plan_retry",
    "brain.speculate_abandon",
})


def _note_text(kind: str, data: dict[str, Any]) -> str:
    if kind == "brain.queue":
        return f"queued {data.get('text', '')!r} (position {data.get('position')}" + \
            (", replaced its earlier transcript)" if data.get("replaced") else ")")
    if kind == "brain.dequeue":
        return f"dequeued {data.get('text', '')!r} after {_fmt_ms(data.get('waited_ms'))}"
    if kind == "brain.queue_drop":
        return f"dropped queued {data.get('text', '')!r} ({data.get('reason', '')})"
    if kind == "brain.queue_cancel":
        return f"queue cleared ({data.get('reason', '')}): {data.get('dropped') or []}"
    if kind == "brain.plan_retry":
        return f"planner retry r{data.get('round', '?')} after {data.get('error_kind') or 'error'}: " \
               f"{str(data.get('error', ''))[:100]}"
    if kind == "brain.speculate_abandon":
        return f"speculative plan stalled after {_fmt_ms(data.get('age_ms'))}: planned fresh"
    if kind == "brain.decision":
        d = data.get("decision")
        if d == "silent_noop":
            return f"VERIFIED NO-OP: {data.get('step', '')} ({data.get('effect', '')}, {data.get('where', '')})"
        return f"gave up: nothing changed on screen ({data.get('say', '')})"
    return kind


def latest_session(root: Path | None = None) -> Path | None:
    """Resolve the newest session directory via the ``latest`` symlink (or newest directory fallback)."""
    base = (root or default_debug_dir()).expanduser()
    link = base / "latest"
    if link.is_symlink() or link.exists():
        try:
            resolved = link.resolve(strict=True)
            if resolved.is_dir():
                return resolved
        except OSError:
            pass
    sessions = list_sessions(base)
    return sessions[-1].resolve() if sessions else None


def load_events(session_dir: Path) -> list[dict[str, Any]]:
    """Read ``events.jsonl`` tolerating blank or truncated trailing lines."""
    path = session_dir / "events.jsonl"
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    return out


def _short_time(ts: str) -> str:
    # "2026-12-15T00:12:34.567-05:00" -> "00:12:34.567"
    if "T" in ts:
        part = ts.split("T", 1)[1]
        for sep in ("+", "-", "Z"):
            if sep in part:
                part = part.split(sep, 1)[0]
        return part
    return ts


def _step_brief(st: dict[str, Any]) -> str:
    op = st.get("op", "?")
    if op == "fast":
        return f"fast:{st.get('fast', '')}({json.dumps(st.get('args') or {})})"
    if op in ("click", "point"):
        return f"{op} {st.get('target', '')!r}"
    if op == "type":
        return f"type {str(st.get('text', ''))[:30]!r}"
    if op == "key":
        return "key " + "+".join(st.get("keys") or [])
    if op in ("scroll", "wait"):
        return f"{op} {st.get('amount', 0)}"
    if op == "ask":
        return f"ask {str(st.get('text', ''))[:40]!r}"
    return op


def summarize_timeline(events: list[dict[str, Any]], n: int = 20) -> list[dict[str, Any]]:
    """Aggregate ``events`` into a chronological timeline of turns + notable standalone events, returning the last N."""
    entries: list[dict[str, Any]] = []
    turns: dict[int, dict[str, Any]] = {}

    def _get_turn(tid: int, ev: dict[str, Any]) -> dict[str, Any]:
        t = turns.get(tid)
        if t is None:
            t = {
                "type": "turn",
                "turn_id": tid,
                "ts": ev.get("ts", ""),
                "mono_ms": ev.get("mono_ms", 0.0),
                "epoch": ev.get("epoch", 0),
                "transcript": "",
                "context": None,
                "plans": [],
                "steps": [],
                "confirms": [],
                "frames": [],
                "errors": [],
                "notes": [],
                "outcome": "",
                "latency_ms": None,
                "first_action_ms": None,
                "usd": 0.0,
            }
            turns[tid] = t
            entries.append(t)
        return t

    def _add_frame(target_list: list[str], name: str | None) -> None:
        if name and name not in target_list:
            target_list.append(name)

    for ev in events:
        kind = str(ev.get("kind") or "")
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        tid = ev.get("turn_id")

        if isinstance(tid, int) and tid > 0:
            t = _get_turn(tid, ev)
            if kind == "turn.start":
                t["transcript"] = str(data.get("text") or t["transcript"])
                t["context"] = {
                    "active_window": data.get("active_window"),
                    "monitor": data.get("monitor", ""),
                    "cursor": data.get("cursor"),
                }
            elif kind == "voice.final":
                if not t["transcript"] and data.get("text"):
                    t["transcript"] = str(data["text"])
                if data.get("error"):
                    t["errors"].append(f"stt: {data['error']}")
            elif kind == "brain.plan":
                p = data.get("plan") or {}
                t["plans"].append({
                    "round": data.get("round"),
                    "model": data.get("model", ""),
                    "escalated": bool(data.get("escalated")),
                    "latency_ms": data.get("latency_ms"),
                    "usd": data.get("usd", 0.0),
                    "in_tok": data.get("in_tok", 0),
                    "out_tok": data.get("out_tok", 0),
                    "cached_tok": data.get("cached_tok", 0),
                    "ignore": bool(p.get("ignore")),
                    "say": p.get("say", ""),
                    "done": p.get("done"),
                    "steps": [_step_brief(s) for s in (p.get("steps") or []) if isinstance(s, dict)],
                })
            elif kind == "brain.decision":
                if t["plans"] and data.get("decision"):
                    t["plans"][-1]["decision"] = data["decision"]
                if data.get("decision") in ("silent_noop", "no_change_gave_up"):
                    t["notes"].append(_note_text(kind, data))
            elif kind in _TURN_NOTES:
                t["notes"].append(_note_text(kind, data))
            elif kind == "engine.verify":
                target = t["steps"][-1] if t["steps"] and "verify" not in t["steps"][-1] else None
                if target is None:
                    target = {"tier": "verify", "target": str(data.get("action") or "")}
                    t["steps"].append(target)
                target["verify"] = data.get("reason")
                target["verify_ms"] = data.get("verify_ms")
                if data.get("failure"):
                    target["verify_failure"] = data["failure"]
            elif kind == "engine.tier0":
                t["steps"].append({
                    "tier": "tier0",
                    "target": str(data.get("fast_path") or ""),
                    "args": data.get("args"),
                    "ok": data.get("ok"),
                    "reason": data.get("reason", ""),
                    "ms": data.get("ms"),
                })
            elif kind == "engine.decide":
                t["steps"].append({
                    "tier": "tier1",
                    "instruction": data.get("instruction", ""),
                    "model": data.get("model", ""),
                    "target": data.get("chosen_label") or str(data.get("chosen_id")),
                    "confidence": data.get("confidence"),
                    "top5": data.get("top5") or [],
                    "decide_ms": data.get("decide_ms"),
                    "plan_action": data.get("plan_action", ""),
                })
            elif kind == "engine.ground":
                _add_frame(t["frames"], data.get("frame"))
                _add_frame(t["frames"], data.get("annotated_frame"))
                t["steps"].append({
                    "tier": "tier2",
                    "instruction": data.get("instruction", ""),
                    "model": data.get("model", ""),
                    "found": data.get("found"),
                    "target": data.get("label") or data.get("instruction", ""),
                    "bbox": data.get("bbox"),
                    "point": data.get("point"),
                    "confidence": data.get("confidence"),
                    "ground_ms": data.get("ground_ms"),
                    "capture_ms": data.get("capture_ms"),
                    "frame": data.get("frame"),
                    "annotated_frame": data.get("annotated_frame"),
                })
            elif kind == "engine.act":
                if t["steps"] and "action" not in t["steps"][-1]:
                    t["steps"][-1]["action"] = data.get("action")
                    t["steps"][-1]["act_ms"] = data.get("act_ms")
                    t["steps"][-1]["act_result"] = data.get("result")
                else:
                    t["steps"].append({
                        "tier": data.get("tier") or "act",
                        "action": data.get("action"),
                        "act_ms": data.get("act_ms"),
                        "act_result": data.get("result"),
                    })
                if data.get("error"):
                    t["errors"].append(str(data["error"]))
            elif kind == "engine.settle":
                if t["steps"]:
                    t["steps"][-1]["settle_ms"] = data.get("settle_ms")
                    t["steps"][-1]["settle_reason"] = data.get("reason")
                    t["steps"][-1]["screen_changed"] = data.get("changed")
            elif kind == "engine.step_done":
                if t["steps"]:
                    st = t["steps"][-1]
                    st["ok"] = data.get("ok")
                    if data.get("tier") and data["tier"] != "none":
                        st["tier"] = data["tier"]
                    if data.get("target") is not None:
                        st.setdefault("bbox", data.get("target"))
                    if data.get("target_label"):
                        st["target"] = data["target_label"]
                    if data.get("reason"):
                        st["reason"] = data["reason"]
                    st["total_ms"] = (data.get("timings") or {}).get("total_ms")
                else:
                    t["steps"].append({
                        "tier": data.get("tier", "none"),
                        "target": data.get("target_label", ""),
                        "bbox": data.get("target"),
                        "confidence": data.get("confidence"),
                        "ok": data.get("ok"),
                        "reason": data.get("reason", ""),
                        "total_ms": (data.get("timings") or {}).get("total_ms"),
                    })
            elif kind in ("brain.confirm", "brain.confirm_reply", "brain.confirm_done", "brain.confirm_skipped"):
                t["confirms"].append({"kind": kind, **data})
            elif kind == "frame.saved":
                _add_frame(t["frames"], data.get("file"))
                _add_frame(t["frames"], data.get("annotated"))
            elif kind in ("brain.error", "engine.error", "error", "stt.error", "daemon.stderr",
                          "frame.capture_error", "frame.write_error"):
                msg = data.get("error") or data.get("message") or data.get("text") or kind
                t["errors"].append(str(msg))
            elif kind == "turn.end":
                t["outcome"] = str(data.get("outcome") or "")
                t["latency_ms"] = data.get("total_ms")
                t["first_action_ms"] = data.get("first_action_ms")
                t["usd"] = float(data.get("usd") or 0.0)
            continue

        if kind in _NOTABLE_STANDALONE:
            entries.append({
                "type": "event",
                "kind": kind,
                "ts": ev.get("ts", ""),
                "mono_ms": ev.get("mono_ms", 0.0),
                "epoch": ev.get("epoch", 0),
                "data": data,
            })

    # If the session only had non-turn, non-notable events (e.g. simple custom events), show raw events
    if not entries and events:
        entries = [
            {
                "type": "event",
                "kind": str(ev.get("kind") or ""),
                "ts": ev.get("ts", ""),
                "mono_ms": ev.get("mono_ms", 0.0),
                "epoch": ev.get("epoch", 0),
                "data": ev.get("data") if isinstance(ev.get("data"), dict) else {},
            }
            for ev in events
        ]

    return entries[-max(1, n):]


def _fmt_ms(v: Any) -> str:
    if isinstance(v, (int, float)):
        return f"{v:.0f}ms"
    return "?"


def _fmt_usd(v: Any) -> str:
    if isinstance(v, (int, float)) and v > 0:
        if v < 0.001:
            return f"${v:.5f}"
        return f"${v:.4f}" if v < 0.01 else f"${v:.3f}"
    return "$0"


def format_timeline(session_dir: Path, events: list[dict[str, Any]], entries: list[dict[str, Any]]) -> str:
    lines = [f"Session: {session_dir} ({len(events)} events, showing last {len(entries)})"]
    if not entries:
        lines.append("  (no events recorded yet)")
        return "\n".join(lines)

    for item in entries:
        t_str = _short_time(str(item.get("ts") or ""))
        mono = item.get("mono_ms", 0.0)
        ep = item.get("epoch", 0)
        if item.get("type") == "turn":
            tid = item["turn_id"]
            said = item.get("transcript") or "(no transcript)"
            ctx_str = ""
            ctx = item.get("context") or {}
            aw = ctx.get("active_window") if isinstance(ctx, dict) else None
            if isinstance(aw, dict) and aw.get("cls"):
                mon = f" {ctx.get('monitor')}" if ctx.get("monitor") else ""
                title = str(aw.get("title") or "")[:36]
                ctx_str = f'  [{aw["cls"]} "{title}"{mon}]'
            lines.append(f"[{t_str} +{mono:.0f}ms e={ep}] TURN #{tid}  {said!r}{ctx_str}")

            for p in item.get("plans") or []:
                steps_s = ", ".join(p.get("steps") or []) or ("ignore" if p.get("ignore") else "no-steps")
                dec = f" ({p['decision']})" if p.get("decision") else ""
                say = f" say={p['say']!r}" if p.get("say") else ""
                esc = " [ESCALATED]" if p.get("escalated") else ""
                lines.append(
                    f"  plan r{p.get('round', '?')}: {p.get('model', '?')}{esc} "
                    f"{_fmt_ms(p.get('latency_ms'))} {_fmt_usd(p.get('usd'))}{dec}{say} -> [{steps_s}]"
                )

            for st in item.get("steps") or []:
                tier = st.get("tier", "?")
                conf = f" conf={st['confidence']:.2f}" if isinstance(st.get("confidence"), (int, float)) else ""
                tgt = st.get("target") or ""
                if not tgt and isinstance(st.get("action"), dict):
                    a = st["action"]
                    tgt = f"{a.get('kind', '')} {a.get('summary', '')}".strip()
                coords = ""
                if st.get("point"):
                    coords += f" pt={st['point']}"
                if st.get("bbox"):
                    coords += f" box={st['bbox']}"
                parts = []
                if st.get("decide_ms") is not None:
                    parts.append(f"decide={_fmt_ms(st['decide_ms'])}")
                if st.get("ground_ms") is not None:
                    parts.append(f"ground={_fmt_ms(st['ground_ms'])}")
                if st.get("act_ms") is not None:
                    parts.append(f"act={_fmt_ms(st['act_ms'])}")
                if st.get("settle_ms") is not None:
                    sr = st.get("settle_reason") or ""
                    parts.append(f"settle={_fmt_ms(st['settle_ms'])}({sr})")
                if st.get("verify"):
                    vf = f": {st['verify_failure']}" if st.get("verify_failure") else ""
                    parts.append(f"verify={st['verify']}({_fmt_ms(st.get('verify_ms'))}){vf}")
                if not parts and st.get("total_ms") is not None:
                    parts.append(f"total={_fmt_ms(st['total_ms'])}")
                if st.get("plan_action") == "none" or tgt == "NONE":
                    ok_s = "escalate"
                else:
                    ok_s = "ok" if st.get("ok", True) else f"FAIL({st.get('reason', '')})"
                timing_s = " ".join(parts)
                lines.append(f"  step: {tier}{conf} {tgt}{coords} -> {ok_s} {timing_s}".rstrip())

            for c in item.get("confirms") or []:
                ck = c.get("kind", "")
                if ck == "brain.confirm":
                    lines.append(f"  confirm: prompt {c.get('action', '')!r}")
                elif ck == "brain.confirm_reply":
                    lines.append(f"  confirm: reply {c.get('text', '')!r} -> {c.get('status', c.get('parsed'))}")
                elif ck == "brain.confirm_done":
                    lines.append(f"  confirm: {'APPROVED' if c.get('ok') else 'DECLINED'} ({c.get('action', '')})")

            out_parts = [f"outcome={item.get('outcome') or 'in-progress'}"]
            if item.get("first_action_ms") is not None:
                out_parts.append(f"first_act={_fmt_ms(item['first_action_ms'])}")
            if item.get("latency_ms") is not None:
                out_parts.append(f"total={_fmt_ms(item['latency_ms'])}")
            out_parts.append(_fmt_usd(item.get("usd")))
            if item.get("frames"):
                out_parts.append("frames=" + ", ".join(item["frames"]))
            lines.append("  " + "  ".join(out_parts))

            for note in item.get("notes") or []:
                lines.append(f"  note: {note}")
            for err in item.get("errors") or []:
                first_line = str(err).splitlines()[0][:180]
                lines.append(f"  ERROR: {first_line}")
        else:
            kind = item.get("kind", "event")
            data = item.get("data") or {}
            detail = _summarize_event_data(kind, data)
            lines.append(f"[{t_str} +{mono:.0f}ms e={ep}] {kind}: {detail}")

    return "\n".join(lines)


def _summarize_event_data(kind: str, data: dict[str, Any]) -> str:
    if kind == "voice.interrupt":
        return f"word={data.get('word')!r} text={data.get('text', '')!r} active={data.get('active')}"
    if kind == "voice.final":
        err = f" ERROR={data['error']}" if data.get("error") else ""
        return f"{data.get('text', '')!r} final={_fmt_ms(data.get('final_ms'))}{err}"
    if kind == "daemon.stderr":
        return str(data.get("text", ""))[:160]
    if kind in ("error", "brain.error", "engine.error"):
        return f"{data.get('where', '')} {data.get('exc_type', '')}: {str(data.get('message') or data.get('error', ''))[:160]}".strip()
    if kind == "engine.takeover":
        return f"reason={data.get('reason', '')}"
    if kind == "engine.cancelled":
        return f"reason={data.get('reason', '')} released={data.get('released', [])}"
    if kind in _TURN_NOTES:
        return _note_text(kind, data)
    if kind == "engine.verify":
        fail = f" — {data['failure']}" if data.get("failure") else ""
        return f"{data.get('action', '')} -> {data.get('reason', '')} ({_fmt_ms(data.get('verify_ms'))}){fail}"
    compact = {k: v for k, v in data.items() if k != "traceback"}
    s = json.dumps(compact, ensure_ascii=False)
    return s if len(s) <= 180 else s[:177] + "..."


# ── CLI subcommands ──

def cmd_path(debug_dir: str | None = None) -> int:
    root = Path(debug_dir).expanduser() if debug_dir else default_debug_dir()
    s = latest_session(root)
    if s is None:
        print(f"no debug session found in {root}")
        return 1
    print(s)
    return 0


def cmd_last(n: int = 20, as_json: bool = False, debug_dir: str | None = None) -> int:
    root = Path(debug_dir).expanduser() if debug_dir else default_debug_dir()
    s = latest_session(root)
    if s is None:
        if as_json:
            print(json.dumps({"error": f"no debug session found in {root}"}))
        else:
            print(f"no debug session found in {root}")
        return 1
    events = load_events(s)
    entries = summarize_timeline(events, n=n)
    if as_json:
        print(json.dumps({"session": str(s), "total_events": len(events), "entries": entries},
                         indent=2, ensure_ascii=False))
        return 0
    print(format_timeline(s, events, entries))
    return 0


def cmd_clean(debug_dir: str | None = None, max_mb: float | None = None, keep: int = 1,
              remove_all: bool = False) -> int:
    root = Path(debug_dir).expanduser() if debug_dir else default_debug_dir()
    rep = clean_sessions(root, max_mb=max_mb, keep_count=keep, remove_all=remove_all)
    freed_mb = rep.freed_bytes / (1024 * 1024)
    rem_mb = rep.remaining_bytes / (1024 * 1024)
    print(
        f"cleaned {root}: removed {len(rep.removed_sessions)} session(s), "
        f"{rep.removed_frames} frame(s), freed {freed_mb:.2f} MB (remaining {rem_mb:.2f} MB)"
    )
    return 0
