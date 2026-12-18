"""Replay a flight-recorder turn's exact planner prompts against the live planner (paid; a few tenths of a cent).

    PYTHONPATH=src python -m popoff.bench.trace_replay <session>/events.jsonl --rounds 1 3 --repeat 2 --max-usd 0.05

Each ``brain.plan`` event's recorded ``prompt`` goes back to ``claude-haiku-5-5`` with the *current* ``SYSTEM``
prompt, so a prompt fix can be checked against the very context that failed. A round that attached screenshots gets
the session's frame with the same pixel size (``frames/``), the closest saved match to what the planner saw.
``--after-switch`` also plans one synthetic follow-up round: the recorded round-1 context with the target Chrome
window made active (as after a successful ``switch_tab``) and no UI list — the step that should close the tab.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from ..brain.llm import HAIKU, BrainLLM
from ..brain.plan import Plan
from ..core.types import Frame, GRect
from ..models.creds import KeyStore
from ..models.http import Transport


def load_rounds(events: Path, turn: int = 1) -> dict[int, dict[str, Any]]:
    """``brain.plan`` events of one turn (1-based order of ``turn.start``), keyed by round."""
    out: dict[int, dict[str, Any]] = {}
    seen = 0
    for line in events.read_text().splitlines():
        ev = json.loads(line)
        if ev["kind"] == "turn.start":
            seen += 1
        elif ev["kind"] == "brain.plan" and seen == turn:
            out[int(ev["data"]["round"])] = ev["data"]
    return out


def frame_like(session: Path, perceive: dict[str, Any] | None) -> list[Frame]:
    """The session frame matching the round's attached screenshot size (crop + w x h), if any."""
    imgs = (perceive or {}).get("images") or []
    out: list[Frame] = []
    for im in imgs:
        for p in sorted((session / "frames").glob("*.jpg")):
            with Image.open(p) as f:
                if f.size == (im["w"], im["h"]):
                    out.append(Frame(p.read_bytes(), GRect(*im["crop"]), im["w"], im["h"]))
                    break
    return out


def perceive_events(events: Path, turn: int = 1) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    seen = 0
    for line in events.read_text().splitlines():
        ev = json.loads(line)
        if ev["kind"] == "turn.start":
            seen += 1
        elif ev["kind"] == "brain.perceive" and seen == turn:
            out[int(ev["data"]["round"])] = ev["data"]
    return out


def after_switch_prompt(round1: str) -> str:
    """Round-1 context with the Chrome window active (as right after ``switch_tab``) and its UI unknown."""
    m = re.search(r'google-chrome "([^"]*)" \(ws (\d+)\)', round1)
    if m is None:
        raise SystemExit("no google-chrome window in the round-1 prompt")
    title, ws = m.group(1), m.group(2)
    lines = []
    for ln in round1.splitlines():
        if ln.startswith("Active window:"):
            ln = f'Active window: google-chrome "{title}" (workspace {ws}, DP-3)'
        elif ln.startswith("Monitors:"):
            ln = ln.replace(", focused", "").replace(f"ws {ws})", f"ws {ws}, focused)", 1)
        elif ln.startswith("UI of the active window"):
            continue
        elif ln.startswith("User says:"):
            lines.append(f"This request so far (round 2): switch_tab {{'query': '{title[:30]}'}}: ok -> "
                         f"switched to Chrome tab '{title}'")
        lines.append(ln)
    return "\n".join(lines)


def _plan_json(p: Plan) -> dict[str, Any]:
    return {"say": p.say, "done": p.done, "ignore": p.ignore,
            "steps": [{k: v for k, v in vars(s).items() if v or (k == "amount" and v == 0 and s.op == "slider")}
                      for s in p.steps]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("events", type=Path)
    ap.add_argument("--turn", type=int, default=1)
    ap.add_argument("--rounds", type=int, nargs="+", default=[1])
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--after-switch", action="store_true")
    ap.add_argument("--max-usd", type=float, default=0.05)
    a = ap.parse_args(argv)
    rounds = load_rounds(a.events, a.turn)
    perc = perceive_events(a.events, a.turn)
    jobs: list[tuple[str, str, list[Frame]]] = []
    for r in a.rounds:
        if r not in rounds:
            raise SystemExit(f"round {r} not in turn {a.turn}")
        jobs.append((f"round {r} (recorded: {json.dumps(rounds[r]['plan'])})", rounds[r]["prompt"],
                     frame_like(a.events.parent, perc.get(r))))
    if a.after_switch:
        jobs.append(("synthetic after switch_tab", after_switch_prompt(rounds[1]["prompt"]), []))
    llm = BrainLLM(KeyStore(), Transport(timeout=20.0))
    spent = 0.0
    for name, prompt, images in jobs:
        print(f"== {name} | images={len(images)}")
        for i in range(a.repeat):
            if spent + HAIKU.worst_usd(len(prompt)) > a.max_usd:
                print(f"stop: spend cap ${a.max_usd} reached (${spent:.5f})")
                return 1
            plan, usage = llm.plan(HAIKU, prompt, images or None)
            spent += usage.usd
            print(f"  #{i + 1} {usage.total_ms:.0f} ms ${usage.usd:.5f} -> {json.dumps(_plan_json(plan))}")
    print(f"total ${spent:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
