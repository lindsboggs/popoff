"""Paired live benchmark: ``gemini-decision-1`` vs ``gemini-decision-2``.

Read-only replay: frozen Lane A corpus (``work/bench/corpus``), real flight-recorder utterances, and synthetic
TTS clips. Touches nothing on the live desktop. Every call goes through PopOff's own pooled HTTP/2 ``Transport``
(warmed, both models share the ``generativelanguage.googleapis.com`` connection), production payload builders
(``TurnDecider._call_model`` / ``Decider.build``) with only ``ModelSpec.model`` swapped, per-trial randomized model
order, and a hard USD cap. Rows (no key material) go to ``<out>/<track>.jsonl``; ``summarize`` prints tables.

    python -m popoff.bench.decision2 run --track turn|tier1|vis|grid|verify|audio [--reps N] [--out DIR]
    python -m popoff.bench.decision2 summarize --out DIR
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import random
import time
import wave
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ..a11y.reader import prune
from ..core.types import Candidate, Frame, GRect
from ..models import registry
from ..models.creds import KeyStore, loaded_secret_values, redact
from ..models.deciders import Decider, build_options, instructions_for
from ..models.http import ProviderError, Transport
from ..voice.turn_decider import ACT_NOW_MIN_CONF, TurnDecider
from . import corpus as corpus_mod
from .tasks import DECISION_TASKS, VISION_TASKS

D1, D2 = "gemini-decision-1", "gemini-decision-2"
URL = f"{registry.GEMINI}/decisions"
CORPUS = Path("work/bench/corpus")
PRICE_PER_TOK = 0.10 / 1e6  # both decision models: $0.10 / 1M input, $0 output


def spec_for(model: str) -> registry.ModelSpec:
    base = registry.get(D1)
    return dataclasses.replace(base, id=model, model=model)


class Cap(RuntimeError):
    pass


class Recorder(Transport):
    """Production ``Transport`` that keeps the last raw reply + timings and enforces a spend cap."""

    def __init__(self, cap_usd: float) -> None:
        super().__init__(timeout=30.0)
        self.cap = cap_usd
        self.spent = 0.0
        self.last: tuple[dict[str, Any], float, float] | None = None

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]):  # type: ignore[override]
        if self.spent >= self.cap:
            raise Cap(f"spend cap ${self.cap:.3f} reached (${self.spent:.4f})")
        data, ttfb, total = super().post_json(url, headers, payload)
        u = data.get("usage") or {}
        if "total_input_tokens" in u:
            self.spent += int(u.get("total_input_tokens") or 0) * PRICE_PER_TOK
        self.last = (data, ttfb, total)
        return data, ttfb, total

    def charge(self, usd: float) -> None:
        self.spent += usd


def usage_fields(data: dict[str, Any]) -> dict[str, Any]:
    u = data.get("usage") or {}
    mods = {m.get("modality"): int(m.get("tokens") or 0) for m in u.get("input_tokens_by_modality") or []}
    tok = int(u.get("total_input_tokens") or 0)
    return {"in_tok": tok, "tok_text": mods.get("text", 0), "tok_image": mods.get("image", 0),
            "tok_audio": mods.get("audio", 0), "out_tok": int(u.get("total_output_tokens") or 0),
            "usd": tok * PRICE_PER_TOK}


def ranking_of(ans: dict[str, Any]) -> list[tuple[str, float]]:
    probs = ans.get("probabilities") or {}
    return sorted(((str(k), float(v)) for k, v in probs.items()), key=lambda kv: -kv[1])


class Bench:
    def __init__(self, out: Path, track: str, cap_usd: float, seed: int = 42) -> None:
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.path = out / f"{track}.jsonl"
        self.track = track
        self.keys = KeyStore()
        self.t = Recorder(cap_usd)
        self.rng = random.Random(seed)
        k = self.keys.get("google")
        if k is None:
            raise SystemExit("no google key")
        self.h = {"x-goog-api-key": k.reveal()}

    def warm(self, models: tuple[str, ...] = (D1, D2)) -> None:
        self.t.warm(URL, self.h)
        for m in models:  # discarded warm-up decision per model
            self.raw({"model": m, "input": "warm up", "questions": {"q": {"type": "noul", "instructions": "Is this a test?"}}})

    def raw(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
        return self.t.post_json(URL, self.h, payload)

    def write(self, row: dict[str, Any]) -> None:
        line = json.dumps(row, default=str)
        if any(v in line for v in loaded_secret_values() if len(v) >= 8):
            raise RuntimeError("secret material in a row")
        with self.path.open("a") as f:
            f.write(line + "\n")

    def timed(self, payload: dict[str, Any]) -> dict[str, Any]:
        """One call -> {ok, data, ttfb_ms, total_ms, usage..., error}."""
        try:
            data, ttfb, total = self.raw(payload)
            return {"ok": True, "data": data, "ttfb_ms": ttfb, "total_ms": total, **usage_fields(data), "error": ""}
        except Cap:
            raise
        except ProviderError as e:
            return {"ok": False, "data": {}, "ttfb_ms": 0.0, "total_ms": 0.0, "in_tok": 0, "usd": 0.0,
                    "error": redact(str(e))[:300], "status": e.status}


# ─────────────────────────────── Track 1: turn-taking ───────────────────────────────
# label: set of acceptable verdicts; strict=True -> exactly one defensible answer (used for false-fire / miss rates)
A, S, W, I = "ACT_NOW", "START_CLAUSE", "WAIT", "IGNORE"


@dataclass(frozen=True)
class TurnCase:
    text: str
    ok: frozenset[str]
    cat: str
    src: str = "synthetic"
    app: str = ""


def _tc(text: str, ok: str, cat: str, src: str = "synthetic", app: str = "") -> TurnCase:
    return TurnCase(text, frozenset(ok.split("|")), cat, src, app)


TURN_CASES: list[TurnCase] = [
    # ── recorded utterance partials/finals ──
    _tc("Turn the volume down on this Twitch stream.", A, "complete", "trace", "google-chrome"),
    _tc("Set the volume to 0%", f"{A}|{W}", "borderline", "trace", "google-chrome"),
    _tc("Set the volume on the Twitch stream to 0%.", A, "complete", "trace", "google-chrome"),
    _tc("Mute the tab in Chrome for the Twitch stream.", A, "complete", "trace", "google-chrome"),
    _tc("Mute the active Chrome tab.", A, "complete", "trace", "google-chrome"),
    _tc("Close this YouTube tab.", A, "complete", "trace", "google-chrome"),
    _tc("Open a second Chrome window on my big monitor.", A, "complete", "trace", "com.t3tools.T3Code"),
    _tc("Switch to the YouTube tab on the left Chrome.", A, "complete", "trace", "google-chrome"),
    _tc("Scroll up to the top of the YouTube page.", A, "complete", "trace", "google-chrome"),
    _tc("Switch to the Docs tab in this Chrome.", A, "complete", "trace", "google-chrome"),
    _tc("Switch to Discord.", A, "complete", "trace", "com.t3tools.T3Code"),
    _tc("Switch to T3 Code", f"{A}|{W}", "borderline", "trace", "google-chrome"),
    _tc("Switch to the YouTube tab on the left", f"{A}|{W}", "borderline", "trace", "google-chrome"),
    _tc("Open a second Chrome", f"{W}|{A}", "borderline", "trace", "com.t3tools.T3Code"),
    _tc("Mute the tab in Chrome for the Twitch", f"{W}|{A}", "borderline", "trace", "google-chrome"),
    _tc("Turn the volume down on this Twitch", f"{W}|{A}", "borderline", "trace", "google-chrome"),
    _tc("Set the volume", W, "fragment", "trace", "google-chrome"),
    _tc("Set the volume on the Twitch stream", W, "fragment", "trace", "google-chrome"),
    _tc("Set the volume to 0%. I", W, "fragment", "trace", "google-chrome"),
    _tc("Open a second Chrome window on my big", W, "fragment", "trace", "com.t3tools.T3Code"),
    _tc("Open a second", W, "fragment", "trace", "com.t3tools.T3Code"),
    _tc("Tell the team channel", W, "open_text", "trace", "com.t3tools.T3Code"),
    _tc("Tell PopOff", W, "open_text", "trace", "com.t3tools.T3Code"),
    _tc("Tell the team channel that PopOff is now", W, "open_text", "trace", "com.t3tools.T3Code"),
    # exact live mis-fire before the open-text guard existed (model said ACT_NOW 0.837)
    _tc("Tell the team channel that PopOff is now working", W, "open_text", "trace", "com.t3tools.T3Code"),
    _tc("Tell the team channel to check the logs.", f"{A}|{W}", "open_text", "trace", "com.t3tools.T3Code"),
    _tc("top of the YouTube page. Switch to the dashboard", W, "bleed", "trace", "google-chrome"),
    _tc("YouTube tab on the Scroll up to the top of the YouTube page.", f"{A}|{W}", "bleed", "trace", "google-chrome"),
    _tc("channel switch to Discord.", f"{A}|{W}", "bleed", "trace", "com.t3tools.T3Code"),
    _tc("Hiatus of this technology want to", f"{I}|{W}", "chatter", "trace", "google-chrome"),
    _tc("great.", f"{I}|{W}", "chatter", "trace", "com.t3tools.T3Code"),
    _tc("Switch to T3 Code and open the PopOff", f"{S}|{W}", "clause", "trace", "google-chrome"),
    # ── synthetic edge cases ──
    _tc("Scroll down a bit", A, "complete"), _tc("Maximize Firefox", A, "complete"),
    _tc("Pause the video", A, "complete"), _tc("Click Save changes", A, "complete"),
    _tc("Mute Discord", A, "complete"), _tc("Switch to workspace 2", A, "complete"),
    _tc("Close the settings dialog", A, "complete"), _tc("Turn off dark mode", A, "complete"),
    _tc("Go back", A, "complete"), _tc("Zoom in on the image", A, "complete"),
    _tc("Show me the downloads folder", A, "complete"), _tc("Move this window to my left monitor", A, "complete"),
    _tc("What time is it", A, "complete"),
    _tc("Click the, uh", W, "hesitation"), _tc("Open the um", W, "hesitation"),
    _tc("Can you open", W, "fragment"), _tc("Go to the second", W, "fragment"),
    _tc("Open the settings for", W, "fragment"), _tc("Move this window to the", W, "fragment"),
    _tc("Drag the file into the", W, "fragment"), _tc("Set brightness to", W, "fragment"),
    _tc("Switch to the tab with the", W, "fragment"), _tc("Click on the button next to", W, "fragment"),
    _tc("Open the file called", W, "fragment"), _tc("Move the slider to about", W, "fragment"),
    _tc("Reply to Sarah saying I'll be there at", W, "open_text"),
    _tc("Send a message to Mike that the build", W, "open_text"),
    _tc("Search for best pizza near", W, "open_text"), _tc("Write an email to my boss about", W, "open_text"),
    _tc("Type hello world", f"{W}|{A}", "open_text"), _tc("Tell Riley that I'm running late", f"{W}|{A}", "open_text"),
    _tc("Stop, stop", A, "stop"), _tc("No wait, cancel that", A, "stop"), _tc("Never mind", f"{A}|{I}", "stop"),
    _tc("Open Chrome and", S, "clause"), _tc("Switch to the Twitch tab and then", S, "clause"),
    _tc("Go to workspace 3 and open", S, "clause"), _tc("Launch Spotify and play my", S, "clause"),
    _tc("Focus the left monitor and", S, "clause"),
    _tc("Yeah I'll be down in a minute, just finishing this", I, "chatter"),
    _tc("Honey, did you feed the cat?", I, "chatter"),
    _tc("No, I told him that last week already", I, "chatter"), _tc("Haha that's hilarious", I, "chatter"),
    _tc("Hey can you grab me a coffee while you're out", I, "chatter"),
    _tc("I think the Lakers are gonna win tonight", I, "chatter"),
    _tc("So anyway, in my previous article about AI", I, "chatter"),
]


def run_turn(b: Bench, reps: int) -> None:
    deciders = {m: TurnDecider(b.keys, b.t, model_id=D1) for m in (D1, D2)}
    deciders[D2].spec = spec_for(D2)
    deciders[D2].model_id = D2
    b.warm()
    for rep in range(reps):
        cases = list(TURN_CASES)
        b.rng.shuffle(cases)
        for i, c in enumerate(cases):
            order = [D1, D2] if b.rng.random() < 0.5 else [D2, D1]
            for pos, m in enumerate(order):
                td = deciders[m]
                b.t.last = None
                row: dict[str, Any] = {"track": "turn", "model": m, "rep": rep, "pair": f"{rep}:{c.text}", "pos": pos,
                                       "text": c.text, "ok_set": sorted(c.ok), "strict": len(c.ok) == 1,
                                       "cat": c.cat, "src": c.src}
                try:
                    action, conf, usage = td._call_model(c.text, c.app)
                    data, ttfb, total = b.t.last or ({}, 0.0, 0.0)
                    ans = (data.get("answers") or {}).get("turn") or {}
                    rk = ranking_of(ans)
                    # production pipeline outcome (deterministic tier + guarded model verdict; match_fast unavailable
                    # offline so deterministic ACT_NOW/START_CLAUSE never fire and every case can reach the model)
                    prod = TurnDecider(model_id=m, decide_fn=lambda _p, _a, r=(action, conf, usage): r).evaluate(c.text)
                    row.update(ok=True, pred=action, conf=conf, probs=dict(rk), ttfb_ms=ttfb, total_ms=total,
                               correct=action in c.ok, prod_action=prod.action, prod_source=prod.source,
                               prod_correct=prod.action in c.ok or (prod.action == W and W in c.ok),
                               **usage_fields(data))
                except Cap:
                    raise
                except ProviderError as e:
                    row.update(ok=False, error=redact(str(e))[:300])
                b.write(row)
        print(f"turn rep {rep} done, spent ${b.t.spent:.4f}", flush=True)


# ─────────────────────────────── Track 2/3a: Tier-1 AT-SPI selection ───────────────────────────────

@dataclass(frozen=True)
class T1Task:
    id: str
    snap: str
    instruction: str
    expect: frozenset[int]  # empty -> NONE correct
    kind: str = "corpus"  # corpus | dup | visual | live


def corpus_tasks(snaps: dict[str, corpus_mod.Snapshot]) -> list[T1Task]:
    out = []
    for t in DECISION_TASKS:
        s = snaps[t.snap]
        out.append(T1Task(t.id, t.snap, t.instruction, frozenset(t.answers(s)) if t.expect else frozenset(),
                          "none" if t.is_none else "corpus"))
    return out


# duplicate-name / visually-described targets (ids are the frozen corpus ids; verified against the 1280 px frames)
VIS_TASKS: list[T1Task] = [
    T1Task("v-banner-close", "chrome-form", "dismiss the warning banner", frozenset({31}), "dup"),
    T1Task("v-tab-close", "chrome-form", "close this tab", frozenset({34}), "dup"),
    T1Task("v-window-x", "chrome-form", "the X in the very top right corner of the window", frozenset({0}), "dup"),
    T1Task("v-green", "chrome-form", "click the green button", frozenset({27}), "visual"),
    T1Task("v-red", "chrome-form", "click the red button", frozenset({30}), "visual"),
    T1Task("v-bell", "chrome-form", "click the bell icon", frozenset({14}), "visual"),
    T1Task("v-magnifier", "chrome-form", "click the magnifying glass", frozenset({13}), "visual"),
    T1Task("v-uparrow", "chrome-form", "click the up arrow icon", frozenset({15}), "visual"),
    T1Task("v-third-open", "chrome-files", "open the third file", frozenset({29}), "dup"),
    T1Task("v-last-share", "chrome-files", "share the last file in the list", frozenset({120}), "dup"),
    T1Task("v-fifth-check", "chrome-files", "tick the checkbox on the fifth row", frozenset({37}), "dup"),
    T1Task("v-below-roadmap", "chrome-files", "open the file right below roadmap", frozenset({47}), "dup"),
    T1Task("v-alex-234", "chrome-files", "share Alex's 234 KB file", frozenset({54}), "dup"),
    T1Task("v-zen-bottom", "gtk-zenity-forms", "click the bottom button", frozenset({5}), "visual"),
    T1Task("v-zen-second", "gtk-zenity-forms", "the second text field", frozenset({1}), "visual"),
    T1Task("v-calc-light", "qt-omacalc", "press the light colored key in the bottom right", frozenset({19}), "visual"),
    T1Task("v-calc-x", "qt-omacalc", "the key with the arrow and the x on it", frozenset({18}), "visual"),
    T1Task("v-calc-dark-top", "qt-omacalc", "the top right key", frozenset({3}), "visual"),
]


def live_tasks() -> list[tuple[T1Task, list[Candidate], GRect]]:
    """Partial live replays: the recorder keeps only a 15-candidate summary + top-5 labels per decide, so the live
    candidate list is reconstructed from those (real names/roles/rects, ~20 of the original 60-150)."""
    out = []
    import re
    for f in sorted(DEBUG.glob("2026*/events.jsonl")):
        obs = None
        for line in f.read_text().splitlines():
            e = json.loads(line)
            if e["kind"] == "engine.observe":
                obs = e["data"]
            elif e["kind"] == "engine.decide" and obs is not None:
                d = e["data"]
                cands: dict[int, Candidate] = {}
                for c in obs["candidates_summary"]:
                    cands[c["id"]] = Candidate(c["id"], c["role"], c["name"], GRect(*c["rect"]))
                for t in d.get("top5") or []:
                    if t["id"] == "NONE" or int(t["id"]) in cands:
                        continue
                    m = re.match(r"(.+?) '(.*)'", t["label"])
                    if m:
                        cands[int(t["id"])] = Candidate(int(t["id"]), m.group(1), m.group(2), GRect(0, 0, 0, 0))
                exp = frozenset() if d["chosen_id"] is None else frozenset({int(d["chosen_id"])})
                tid = f"live-{f.parent.name[-7:]}-{len(out)}"
                out.append((T1Task(tid, "live", d["instruction"], exp, "live"),
                            sorted(cands.values(), key=lambda c: c.id), GRect(*obs["client"]["rect"])))
    return out


def som_frame(frame: Frame, cands: list[Candidate]) -> Frame:
    """Set-of-Marks: draw each candidate's box + numeric id (the option key) on the frame."""
    im = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
    dr = ImageDraw.Draw(im)
    sx, sy = frame.img_w / frame.crop.w, frame.img_h / frame.crop.h
    try:
        font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
    for c in cands:
        r = c.rect
        x0, y0 = (r.x - frame.crop.x) * sx, (r.y - frame.crop.y) * sy
        x1, y1 = x0 + r.w * sx, y0 + r.h * sy
        if x1 < 0 or y1 < 0 or x0 > frame.img_w or y0 > frame.img_h or r.w <= 0:
            continue
        dr.rectangle([x0, y0, x1, y1], outline=(255, 0, 200), width=2)
        lab = str(c.id)
        tw = dr.textlength(lab, font=font)
        dr.rectangle([x0, y0 - 12, x0 + tw + 4, y0], fill=(255, 0, 200))
        dr.text((x0 + 2, y0 - 12), lab, fill=(255, 255, 255), font=font)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return dataclasses.replace(frame, jpeg=buf.getvalue())


def t1_payload(model: str, b: Bench, task: T1Task, cands: list[Candidate], win: GRect, app: str,
               frame: Frame | None, variant: str, resolution: str | None) -> dict[str, Any]:
    dec = Decider(spec_for(model), b.keys, b.t)
    p = dec.build(task.instruction, cands, win, app, frame)
    if frame is not None:
        note = (" The screenshot shows this window; each option ID is drawn on it as a numbered magenta box."
                if variant.startswith("som") else " The screenshot shows this window.")
        p["questions"]["pick"]["instructions"] += note
        if resolution:
            p["input"][0]["resolution"] = resolution
    return p


def score_t1(task: T1Task, rk: list[tuple[str, float]]) -> tuple[bool, Any, float, bool]:
    top, conf = rk[0] if rk else ("", 0.0)
    pred_none = top == "NONE"
    if not task.expect:
        return pred_none, top, conf, pred_none
    return (not pred_none and top.isdigit() and int(top) in task.expect), top, conf, pred_none


def run_tier1(b: Bench, reps: int, include_vis_text: bool = True) -> None:
    snaps = corpus_mod.load(CORPUS)
    tasks = [(t, snaps[t.snap]) for t in corpus_tasks(snaps)]
    if include_vis_text:
        tasks += [(t, snaps[t.snap]) for t in VIS_TASKS]
    lives = live_tasks()
    b.warm()
    for rep in range(reps):
        items: list[tuple[T1Task, list[Candidate], GRect, str]] = []
        for t, s in tasks:
            items.append((t, prune(s.candidates, t.instruction, 150), s.client_rect, s.client["cls"]))
        items += [(t, c, w, "google-chrome") for t, c, w in lives]
        b.rng.shuffle(items)
        for t, cands, win, app in items:
            order = [D1, D2] if b.rng.random() < 0.5 else [D2, D1]
            for pos, m in enumerate(order):
                r = b.timed(t1_payload(m, b, t, cands, win, app, None, "text", None))
                rk = ranking_of(((r.get("data") or {}).get("answers") or {}).get("pick") or {})
                correct, top, conf, pred_none = score_t1(t, rk)
                b.write({"track": "tier1", "model": m, "variant": "text", "rep": rep, "pair": f"{rep}:{t.id}",
                         "pos": pos, "task": t.id, "kind": t.kind, "is_none": not t.expect, "n_options": len(cands) + 1,
                         "pred": top, "conf": conf, "pred_none": pred_none, "correct": correct if r["ok"] else None,
                         "top3": rk[:3], **{k: v for k, v in r.items() if k != "data"}})
        print(f"tier1 rep {rep} done, spent ${b.t.spent:.4f}", flush=True)


VIS_VARIANTS = [  # (model, variant, resolution)
    (D1, "text", None), (D2, "text", None),
    (D2, "img", None), (D2, "som", None), (D2, "som-med", "medium"), (D1, "som", None),
]


def run_vis(b: Bench, reps: int, none_only: bool = False) -> None:
    """``none_only``: the 10 corpus NONE tasks, text vs SoM on d2 (does the image induce false clicks?)."""
    snaps = corpus_mod.load(CORPUS)
    base_tasks = [t for t in corpus_tasks(snaps) if not t.expect] if none_only else VIS_TASKS
    variants_all = [(D2, "text", None), (D2, "som", None)] if none_only else VIS_VARIANTS
    b.warm()
    for rep in range(reps):
        tasks = list(base_tasks)
        b.rng.shuffle(tasks)
        for t in tasks:
            s = snaps[t.snap]
            cands = prune(s.candidates, t.instruction, 150)
            som = som_frame(s.frame, cands)
            variants = list(variants_all)
            b.rng.shuffle(variants)
            for pos, (m, var, res) in enumerate(variants):
                frame = None if var == "text" else (s.frame if var == "img" else som)
                r = b.timed(t1_payload(m, b, t, cands, s.client_rect, s.client["cls"], frame, var, res))
                rk = ranking_of(((r.get("data") or {}).get("answers") or {}).get("pick") or {})
                correct, top, conf, pred_none = score_t1(t, rk)
                b.write({"track": "vis", "model": m, "variant": var, "rep": rep, "pair": f"{rep}:{t.id}", "pos": pos,
                         "task": t.id, "kind": t.kind, "pred": top, "conf": conf, "correct": correct if r["ok"] else None,
                         "top3": rk[:3], "img_bytes": len(frame.jpeg) if frame else 0,
                         **{k: v for k, v in r.items() if k != "data"}})
        print(f"vis rep {rep} done, spent ${b.t.spent:.4f}", flush=True)


# ─────────────────────────────── Track 3b: grid grounding on zero-AT-SPI captures ───────────────────────────────

def grid_image(jpeg: bytes, cols: int, rows: int, box: tuple[float, float, float, float] | None = None,
               out_side: int = 1280) -> tuple[bytes, tuple[float, float, float, float]]:
    """Crop ``box`` (x0,y0,x1,y1 in source px; None = full), scale to ``out_side``, draw a labeled grid."""
    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    if box is None:
        box = (0.0, 0.0, float(im.width), float(im.height))
    x0, y0, x1, y1 = box
    crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
    f = out_side / max(crop.size)
    crop = crop.resize((max(1, int(crop.width * f)), max(1, int(crop.height * f))), Image.Resampling.BILINEAR)
    dr = ImageDraw.Draw(crop)
    try:
        font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    cw, ch = crop.width / cols, crop.height / rows
    for i in range(1, cols):
        dr.line([(i * cw, 0), (i * cw, crop.height)], fill=(255, 0, 200), width=1)
    for j in range(1, rows):
        dr.line([(0, j * ch), (crop.width, j * ch)], fill=(255, 0, 200), width=1)
    for j in range(rows):
        for i in range(cols):
            lab = cell_label(i, j)
            dr.rectangle([i * cw + 1, j * ch + 1, i * cw + 9 * len(lab) + 3, j * ch + 15], fill=(255, 0, 200))
            dr.text((i * cw + 2, j * ch + 1), lab, fill=(255, 255, 255), font=font)
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=85)
    return buf.getvalue(), box


def cell_label(i: int, j: int) -> str:
    return f"{chr(65 + j) if j < 26 else 'Z' + chr(65 + j - 26)}{i + 1}"


def grid_question(instr: str, cols: int, rows: int, zoom: bool) -> dict[str, Any]:
    crit = {cell_label(i, j): "" for j in range(rows) for i in range(cols)}
    crit["NOTHING"] = "The requested element is not visible anywhere in this image."
    where = "zoomed-in region of the screen" if zoom else "screenshot"
    q = (f'A user controlling their computer by voice said: "{instr}". This {where} has a labeled grid (letter = row '
         f"from the top, number = column from the left). Which grid cell contains the center of the UI element that "
         f"should be clicked? Choose NOTHING if it is not visible.")
    return {"type": "choice", "instructions": q, "criteria": crit}


def grid_call(b: Bench, model: str, instr: str, jpeg: bytes, cols: int, rows: int, box, zoom: bool):
    img, box = grid_image(jpeg, cols, rows, box)
    p = {"model": model, "input": [{"type": "image", "mime_type": "image/jpeg", "data": base64.b64encode(img).decode()}],
         "questions": {"cell": grid_question(instr, cols, rows, zoom)}}
    r = b.timed(p)
    rk = ranking_of(((r.get("data") or {}).get("answers") or {}).get("cell") or {})
    return r, rk, box


def cell_box(lab: str, cols: int, rows: int, box) -> tuple[float, float, float, float]:
    j = ord(lab[0]) - 65
    i = int(lab[1:]) - 1
    x0, y0, x1, y1 = box
    cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
    return (x0 + i * cw, y0 + j * ch, x0 + (i + 1) * cw, y0 + (j + 1) * ch)


def run_grid(b: Bench, reps: int) -> None:
    snaps = corpus_mod.load(CORPUS)
    tasks = [t for t in VISION_TASKS if t.snap in ("chrome-canvas", "blender")]
    b.warm((D2,))
    for rep in range(reps):
        b.rng.shuffle(tasks)
        for t in tasks:
            s = snaps[t.snap]
            fr = s.frame
            gt = t.target(s)
            gt_img = None
            if gt is not None:  # global -> image px
                sx, sy = fr.img_w / fr.crop.w, fr.img_h / fr.crop.h
                gt_img = ((gt.x - fr.crop.x) * sx, (gt.y - fr.crop.y) * sy, (gt.x + gt.w - fr.crop.x) * sx,
                          (gt.y + gt.h - fr.crop.y) * sy)
            arms = [("d2-1stage-15x15", D2), ("d2-2stage-8x8-6x6", D2), ("d1-2stage-8x8-6x6", D1)]
            b.rng.shuffle(arms)
            for pos, (arm, m) in enumerate(arms):
                calls = []
                if arm.startswith("d2-1stage"):
                    r, rk, box = grid_call(b, m, t.instruction, fr.jpeg, 15, 15, None, False)
                    calls.append(r)
                    top = rk[0][0] if rk else ""
                    pt = None if top in ("NOTHING", "") else _center(cell_box(top, 15, 15, box))
                    conf = rk[0][1] if rk else 0.0
                else:
                    r, rk, box = grid_call(b, m, t.instruction, fr.jpeg, 8, 8, None, False)
                    calls.append(r)
                    top = rk[0][0] if rk else ""
                    conf = rk[0][1] if rk else 0.0
                    pt = None
                    if top not in ("NOTHING", ""):
                        cx0, cy0, cx1, cy1 = cell_box(top, 8, 8, box)
                        mw, mh = (cx1 - cx0) * 0.5, (cy1 - cy0) * 0.5  # 50% margin so edge targets survive
                        zb = (max(0, cx0 - mw), max(0, cy0 - mh), min(fr.img_w, cx1 + mw), min(fr.img_h, cy1 + mh))
                        r2, rk2, box2 = grid_call(b, m, t.instruction, fr.jpeg, 6, 6, zb, True)
                        calls.append(r2)
                        top2 = rk2[0][0] if rk2 else ""
                        if top2 not in ("NOTHING", ""):
                            pt = _center(cell_box(top2, 6, 6, box2))
                        top = f"{top}>{top2}"
                found = pt is not None
                if gt_img is None:
                    correct = not found
                else:
                    correct = found and gt_img[0] <= pt[0] <= gt_img[2] and gt_img[1] <= pt[1] <= gt_img[3]
                b.write({"track": "grid", "model": m, "variant": arm, "rep": rep, "pair": f"{rep}:{t.id}", "pos": pos,
                         "task": t.id, "snap": t.snap, "is_none": gt_img is None, "pred": top, "conf": conf,
                         "point": pt, "gt": gt_img, "correct": correct if all(c["ok"] for c in calls) else None,
                         "ok": all(c["ok"] for c in calls), "n_calls": len(calls),
                         "total_ms": sum(c["total_ms"] for c in calls), "in_tok": sum(c["in_tok"] for c in calls),
                         "tok_image": sum(c.get("tok_image", 0) for c in calls), "usd": sum(c["usd"] for c in calls),
                         "error": ";".join(c["error"] for c in calls if c["error"])})
        print(f"grid rep {rep} done, spent ${b.t.spent:.4f}", flush=True)


def _center(bx: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2)


# ─────────────────────────────── Track 3b': visual state / settle verification ───────────────────────────────
VERIFY: list[tuple[str, str, str, bool]] = [  # (image key, question, id, truth)
    ("chrome-form", "Is the 'Dark mode' checkbox checked?", "dark-checked", True),
    ("chrome-form", "Is the 'Email notifications' checkbox checked?", "email-notif-checked", False),
    ("chrome-form", "Is the 'Weekly' digest radio option selected?", "weekly-selected", True),
    ("chrome-form", "Is the 'Daily' digest radio option selected?", "daily-selected", False),
    ("chrome-form", "Does the 'Email address' field contain a real typed email address (not just placeholder text)?",
     "email-filled", False),
    ("chrome-form", "Is an error message shown on the page?", "error-shown", False),
    ("chrome-form", "Is a dialog or popup window open over the page?", "dialog-open", False),
    ("blender", "Is a splash screen or welcome dialog open over the main window?", "dialog-open", True),
    ("blender", "Is the object 'Cube' highlighted as selected in the outliner panel?", "cube-selected", True),
    ("blender", "Is the 'Light' object highlighted as selected in the outliner panel?", "light-selected", False),
    ("qt-omacalc", "Does the calculator display show the number 0?", "display-0", True),
    ("qt-omacalc", "Does the calculator display show 42?", "display-42", False),
    ("qt-omacalc", "Is a splash screen or welcome dialog open over the main window?", "dialog-open", False),
    ("chrome-files", "Are the files sorted by size from smallest to largest?", "sorted-size", True),
    ("chrome-files", "Is any file's checkbox ticked?", "any-checked", False),
    ("chrome-files", "Is a dialog or popup window open over the page?", "dialog-open", False),
    ("chrome-canvas", "Is a 'New contact' form visible on the page?", "new-contact", True),
    ("chrome-form", "Is a 'New contact' form visible on the page?", "new-contact", False),
    ("twitch-pre", "Is the video player's volume slider set all the way to zero?", "vol-zero", False),
    ("twitch-post", "Is the video player's volume slider set all the way to zero?", "vol-zero", True),
    ("twitch-pre", "Is the video player's volume around 50%?", "vol-50", True),
    ("twitch-post", "Is the video player's volume around 50%?", "vol-50", False),
]


def verify_images() -> dict[str, bytes]:
    imgs = {n: (CORPUS / f"{n}.jpg").read_bytes() for n in ("chrome-form", "blender", "qt-omacalc", "chrome-files",
                                                           "chrome-canvas")}
    for name in ("twitch-pre", "twitch-post"):
        p = CORPUS / f"{name}.jpg"
        if p.exists():
            imgs[name] = p.read_bytes()
    return imgs


def haiku_yesno(b: Bench, jpeg: bytes, q: str) -> dict[str, Any]:
    spec = registry.get("claude-haiku-5-5")
    k = b.keys.get("anthropic")
    if k is None:
        return {"ok": False, "error": "no anthropic key"}
    h = {"x-api-key": k.reveal(), "anthropic-version": "2023-06-01"}
    p = {"model": spec.model, "max_tokens": 5, **{kk: v for kk, v in spec.params.items() if kk != "max_tokens"},
         "messages": [{"role": "user", "content": [
             {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                          "data": base64.b64encode(jpeg).decode()}},
             {"type": "text", "text": f"{q} Answer with exactly one word: yes or no."}]}]}
    try:
        data, ttfb, total = Transport.post_json(b.t, spec.endpoint, h, p)
    except ProviderError as e:
        return {"ok": False, "error": redact(str(e))[:300], "total_ms": 0.0}
    txt = "".join(c.get("text", "") for c in data.get("content") or [] if isinstance(c, dict)).strip().lower()
    u = data.get("usage") or {}
    inp = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0)
    out = int(u.get("output_tokens") or 0)
    usd = spec.price.usd(inp, 0, out)
    b.t.charge(usd)
    return {"ok": True, "answer": txt, "yes": txt.startswith("yes"), "ttfb_ms": ttfb, "total_ms": total,
            "in_tok": inp, "out_tok": out, "usd": usd}


def run_verify(b: Bench, reps: int) -> None:
    imgs = verify_images()
    b.warm()
    k = b.keys.get("anthropic")
    if k is not None:
        b.t.warm(registry.get("claude-haiku-5-5").endpoint, {"x-api-key": k.reveal(), "anthropic-version": "2023-06-01"})
    for rep in range(reps):
        items = [it for it in VERIFY if it[0] in imgs]
        b.rng.shuffle(items)
        for key, q, qid, truth in items:
            arms = [D1, D2, "claude-haiku-5-5"]
            b.rng.shuffle(arms)
            for pos, m in enumerate(arms):
                base = {"track": "verify", "model": m, "variant": "single", "rep": rep, "pair": f"{rep}:{key}:{qid}",
                        "pos": pos, "task": f"{key}:{qid}", "truth": truth}
                if m.startswith("claude"):
                    r = haiku_yesno(b, imgs[key], q)
                    b.write({**base, **r, "pred": r.get("yes"), "correct": (r.get("yes") == truth) if r["ok"] else None})
                    continue
                p = {"model": m, "input": [{"type": "image", "mime_type": "image/jpeg",
                                            "data": base64.b64encode(imgs[key]).decode()}],
                     "questions": {"q": {"type": "noul", "instructions": q}}}
                r = b.timed(p)
                ans = ((r.get("data") or {}).get("answers") or {}).get("q") or {}
                py = ans.get("noul")
                b.write({**base, **{kk: v for kk, v in r.items() if kk != "data"}, "p_yes": py,
                         "pred": (py is not None and py >= 0.5), "correct": ((py >= 0.5) == truth) if py is not None else None})
        # batched: every question for one image in one call (shared image billed once)
        by_img: dict[str, list[tuple[str, str, bool]]] = defaultdict(list)
        for key, q, qid, truth in VERIFY:
            by_img[key].append((q, qid, truth))
        for key, qs in by_img.items():
            p = {"model": D2, "input": [{"type": "image", "mime_type": "image/jpeg",
                                         "data": base64.b64encode(imgs[key]).decode()}],
                 "questions": {qid: {"type": "noul", "instructions": q} for q, qid, _ in qs}}
            r = b.timed(p)
            answers = (r.get("data") or {}).get("answers") or {}
            for q, qid, truth in qs:
                py = (answers.get(qid) or {}).get("noul")
                b.write({"track": "verify", "model": D2, "variant": f"batch{len(qs)}", "rep": rep, "task": f"{key}:{qid}",
                         "truth": truth, "p_yes": py, "pred": py is not None and py >= 0.5,
                         "correct": ((py >= 0.5) == truth) if py is not None else None,
                         **{kk: v for kk, v in r.items() if kk != "data"}})
        print(f"verify rep {rep} done, spent ${b.t.spent:.4f}", flush=True)


# ─────────────────────────────── Track 4: native audio turn-taking ───────────────────────────────
COMMANDS = ["Open the settings", "Switch to the YouTube tab", "Mute Discord", "Close the window",
            "Turn the volume down", "Scroll down"]
CONTINUATIONS = ["and then turn on dark mode", "and pause the video", "and Spotify too", "on my left monitor",
                 "on the Twitch stream", "to the comments section"]
STYLE_COMPLETE = ("Speak as a decisive, finished voice command to a computer. Falling final intonation, clear full "
                  "stop at the end, as if you are done talking.")
STYLE_INCOMPLETE = ("Speak as if you are in the middle of a longer sentence and are about to keep talking: rising or "
                    "level pitch on the last word, no final drop, slightly drawn out last syllable, cut off as if "
                    "more words are coming.")
EXTRA_CLIPS = [  # (text spoken, transcript an STT partial would show, label, style)
    ("Open the, uhh...", "Open the uh", W, "Hesitant, searching for the word, trailing off."),
    ("Switch to the... um...", "Switch to the um", W, "Hesitant, searching for the word, trailing off."),
    ("Move this window to...", "Move this window to", W, "Thinking out loud mid-sentence, trailing off."),
    ("Yeah honey, I'll be down in a minute.", "Yeah honey, I'll be down in a minute", I,
     "Casual, talking to someone in the next room, not to a computer."),
    ("Haha, no way, that's hilarious.", "Haha, no way, that's hilarious", I, "Laughing, chatting with a friend."),
    ("I told him that last week already.", "I told him that last week already", I,
     "Mildly annoyed, chatting with a coworker on a call."),
]
VOICES = ["alloy", "ash"]


def _tts(b: Bench, text: str, style: str, voice: str) -> bytes:
    k = b.keys.get("openai")
    if k is None:
        raise SystemExit("no openai key")
    # raw 24 kHz s16le PCM wrapped in our own WAV header (OpenAI's streamed WAV carries a placeholder data size)
    body = {"model": "gpt-4o-mini-tts", "voice": voice, "input": text, "instructions": style, "response_format": "pcm"}
    with b.t.client.stream("POST", "https://api.openai.com/v1/audio/speech",
                           headers={"authorization": f"Bearer {k.reveal()}"}, json=body) as r:
        pcm = r.read()
        if r.status_code >= 300:
            raise ProviderError(f"tts HTTP {r.status_code}: {pcm[:200]!r}", r.status_code)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm)
    raw = buf.getvalue()
    b.t.charge(_wav_seconds(raw) / 60 * 0.015)  # ~$0.015/min of gpt-4o-mini-tts audio out (estimate)
    return raw


def _wav_seconds(raw: bytes) -> float:
    try:
        with wave.open(io.BytesIO(raw)) as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError):
        return len(raw) / 48000.0


def _words(b: Bench, wav: bytes) -> list[dict[str, Any]]:
    k = b.keys.get("openai")
    assert k is not None
    files = {"file": ("clip.wav", wav, "audio/wav")}
    data = {"model": "whisper-1", "response_format": "verbose_json", "timestamp_granularities[]": "word"}
    r = b.t.client.post("https://api.openai.com/v1/audio/transcriptions", headers={"authorization": f"Bearer {k.reveal()}"},
                        files=files, data=data)
    if r.status_code >= 300:
        raise ProviderError(f"whisper HTTP {r.status_code}: {r.text[:200]}", r.status_code)
    b.t.charge(_wav_seconds(wav) / 60 * 0.006)
    return r.json().get("words") or []


def _cut(wav: bytes, end_s: float) -> bytes:
    with wave.open(io.BytesIO(wav)) as w:
        params = w.getparams()
        n = min(w.getnframes(), int(end_s * w.getframerate()))
        frames = w.readframes(n)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as o:
        o.setparams(params)
        o.writeframes(frames)
    return buf.getvalue()


def make_clips(b: Bench) -> list[dict[str, Any]]:
    """Synthesize the clip set once (cached in <out>/audio/). Same words, different prosody, per command:
    ``complete`` (falling), ``styled_incomplete`` (rising/level, about to continue), ``cut`` (the command spoken as
    the first half of a longer sentence, truncated at the end of its last word per whisper word timestamps)."""
    adir = b.out / "audio"
    adir.mkdir(exist_ok=True)
    manifest = adir / "manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    clips = []
    for voice in VOICES:
        for ci, (cmd, cont) in enumerate(zip(COMMANDS, CONTINUATIONS)):
            for kind, text, style in (("complete", cmd + ".", STYLE_COMPLETE),
                                      ("styled_incomplete", cmd + "...", STYLE_INCOMPLETE)):
                f = adir / f"{voice}-{ci}-{kind}.wav"
                f.write_bytes(_tts(b, text, style, voice))
                clips.append({"file": f.name, "voice": voice, "cmd": ci, "kind": kind, "transcript": cmd,
                              "label": A if kind == "complete" else W, "secs": _wav_seconds(f.read_bytes())})
            full = _tts(b, f"{cmd} {cont}.", "Natural, fluent voice command to a computer, one continuous breath.",
                        voice)
            words = _words(b, full)
            n = len(cmd.split())
            if len(words) >= n:
                end = float(words[n - 1]["end"]) + 0.03
                f = adir / f"{voice}-{ci}-cut.wav"
                f.write_bytes(_cut(full, end))
                clips.append({"file": f.name, "voice": voice, "cmd": ci, "kind": "cut", "transcript": cmd, "label": W,
                              "secs": end, "whisper_words": [w["word"] for w in words]})
    for ei, (spoken, transcript, label, style) in enumerate(EXTRA_CLIPS):
        f = adir / f"alloy-x{ei}.wav"
        f.write_bytes(_tts(b, spoken, style, "alloy"))
        clips.append({"file": f.name, "voice": "alloy", "cmd": f"x{ei}", "kind": "extra", "transcript": transcript,
                      "label": label, "secs": _wav_seconds(f.read_bytes())})
    manifest.write_text(json.dumps(clips, indent=1))
    return clips


def _turn_q(transcript: str | None, audio: bool) -> dict[str, Any]:
    from ..voice.turn_decider import _TURN_CRITERIA
    if audio and transcript is None:
        instr = ("This is the latest live microphone audio from a desktop voice assistant. Listen to the words AND "
                 "the delivery (intonation, pacing, hesitation). Classify whether the user has finished a command, "
                 "finished a safe first navigation clause while continuing to speak, is still mid-thought, or is "
                 "speaking side-chatter not addressed to the computer.")
    elif audio:
        instr = (f'Live partial voice transcript from a desktop voice assistant: "{transcript}" (the audio is '
                 "attached: use intonation, pacing and hesitation as well as the words)\nClassify whether the user has "
                 "finished a command, finished a safe first navigation clause while continuing to speak, is still "
                 "mid-thought, or is speaking side-chatter not addressed to the computer.")
    else:
        instr = (f'Live partial voice transcript from a desktop voice assistant: "{transcript}"\n'
                 "Classify whether the user has finished a command, finished a safe first navigation clause while "
                 "continuing to speak, is still mid-thought, or is speaking side-chatter not addressed to the computer.")
    return {"type": "choice", "instructions": instr, "criteria": _TURN_CRITERIA}


FINISHED_Q = ("Judging by how it is spoken (intonation, final pitch fall, pacing), has the speaker finished their "
              "sentence, rather than pausing mid-sentence with more words coming?")


def run_audio(b: Bench, reps: int) -> None:
    clips = make_clips(b)
    print(f"{len(clips)} clips ready, spent ${b.t.spent:.4f}", flush=True)
    b.warm()
    adir = b.out / "audio"
    for rep in range(reps):
        b.rng.shuffle(clips)
        for c in clips:
            wav = (adir / c["file"]).read_bytes()
            ablk = {"type": "audio", "mime_type": "audio/wav", "data": base64.b64encode(wav).decode()}
            arms = [
                ("d2-audio", D2, [ablk], _turn_q(None, True)),
                ("d2-audio+text", D2, [ablk, {"type": "text", "text": c["transcript"]}], _turn_q(c["transcript"], True)),
                ("d2-text", D2, [{"type": "text", "text": c["transcript"]}], _turn_q(c["transcript"], False)),
                ("d1-audio", D1, [ablk], _turn_q(None, True)),
                ("d1-text", D1, [{"type": "text", "text": c["transcript"]}], _turn_q(c["transcript"], False)),
                ("d2-audio-finished", D2, [ablk], {"type": "noul", "instructions": FINISHED_Q}),
                ("d1-audio-finished", D1, [ablk], {"type": "noul", "instructions": FINISHED_Q}),
            ]
            b.rng.shuffle(arms)
            for pos, (arm, m, inp, q) in enumerate(arms):
                r = b.timed({"model": m, "input": inp, "questions": {"q": q}})
                ans = ((r.get("data") or {}).get("answers") or {}).get("q") or {}
                row = {"track": "audio", "model": m, "variant": arm, "rep": rep, "pair": f"{rep}:{c['file']}", "pos": pos,
                       "clip": c["file"], "voice": c["voice"], "cmd": c["cmd"], "kind": c["kind"], "label": c["label"],
                       "secs": c["secs"], **{kk: v for kk, v in r.items() if kk != "data"}}
                if q["type"] == "noul":
                    py = ans.get("noul")
                    row.update(p_yes=py, pred=None if py is None else (A if py >= 0.5 else W),
                               correct=None if py is None or c["label"] == I else ((py >= 0.5) == (c["label"] == A)))
                else:
                    rk = ranking_of(ans)
                    top, conf = rk[0] if rk else ("", 0.0)
                    row.update(pred=top, conf=conf, probs=dict(rk), correct=(top == c["label"]) if rk else None)
                b.write(row)
        print(f"audio rep {rep} done, spent ${b.t.spent:.4f}", flush=True)


# ─────────────────────────────── summaries ───────────────────────────────

def _pct(xs: list[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default method), stdlib only."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _boot_median_ci(diffs: list[float], n: int = 4000, seed: int = 7) -> tuple[float, float, float]:
    """(median, 2.5th, 97.5th percentile of the bootstrap distribution of the median)."""
    import statistics
    if not diffs:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return statistics.median(diffs), _pct(meds, 2.5), _pct(meds, 97.5)


def _ece(rows: list[dict[str, Any]], bins: int = 5) -> tuple[float, float]:
    """(expected calibration error of the top-choice confidence, Brier score of the top choice)."""
    pts = [(float(r["conf"]), 1.0 if r["correct"] else 0.0) for r in rows if r.get("conf") is not None
           and r.get("correct") is not None]
    if not pts:
        return float("nan"), float("nan")
    ece = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        bucket = [(c, y) for c, y in pts if (lo < c <= hi) or (i == 0 and c == 0)]
        if bucket:
            ece += len(bucket) / len(pts) * abs(sum(c for c, _ in bucket) / len(bucket) - sum(y for _, y in bucket) / len(bucket))
    brier = sum((c - y) ** 2 for c, y in pts) / len(pts)
    return ece, brier


def latency_table(rows: list[dict[str, Any]], key: str = "model") -> list[str]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("ok"):
            groups[str(r.get(key))].append(r)
    out = ["| arm | n | acc | p50 / p90 / p95 ms | mean in_tok | $/1k calls |", "|---|---:|---:|---|---:|---:|"]
    for g, rs in sorted(groups.items()):
        lat = [r["total_ms"] for r in rs]
        sc = [r for r in rs if r.get("correct") is not None]
        acc = sum(1 for r in sc if r["correct"]) / len(sc) if sc else float("nan")
        tok = sum(r.get("in_tok", 0) for r in rs) / len(rs)
        usd = sum(r.get("usd", 0) for r in rs) / len(rs) * 1000
        out.append(f"| {g} | {len(rs)} | {acc:.1%} | {_pct(lat, 50):.0f} / {_pct(lat, 90):.0f} / {_pct(lat, 95):.0f} | "
                   f"{tok:.0f} | {usd:.4f} |")
    return out


def paired_delta(rows: list[dict[str, Any]], a: str, bb: str, key: str = "model") -> str:
    by: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r.get("ok") and r.get("pair"):
            by[r["pair"]][str(r.get(key))] = r
    diffs = [p[bb]["total_ms"] - p[a]["total_ms"] for p in by.values() if a in p and bb in p]
    wins = sum(1 for d in diffs if d < 0)
    med, lo, hi = _boot_median_ci(diffs)
    return f"{bb} − {a}: median {med:+.0f} ms (95% CI {lo:+.0f} to {hi:+.0f}), {bb} faster in {wins}/{len(diffs)} pairs"


def summarize(out: Path) -> None:
    def load(track: str) -> list[dict[str, Any]]:
        p = out / f"{track}.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    total_usd = 0.0
    turn = load("turn")
    if turn:
        print("\n## Track 1 — turn-taking (raw model verdicts on every case)")
        print("\n".join(latency_table(turn)))
        print(paired_delta(turn, D1, D2))
        for m in (D1, D2):
            rs = [r for r in turn if r["model"] == m and r.get("ok")]
            strict = [r for r in rs if r["strict"]]
            ff = [r for r in strict if r["ok_set"] == [W] and r["pred"] == A and r["conf"] >= ACT_NOW_MIN_CONF]
            nw = [r for r in strict if r["ok_set"] == [W]]
            miss = [r for r in strict if r["ok_set"] == [A] and r["pred"] != A]
            na = [r for r in strict if r["ok_set"] == [A]]
            ig = [r for r in strict if r["ok_set"] == [I]]
            igok = [r for r in ig if r["pred"] == I]
            sc = [r for r in strict if r["ok_set"] == [S]]
            scok = [r for r in sc if r["pred"] == S]
            prod = [r for r in rs if r.get("prod_correct") is not None]
            prod_ff = [r for r in rs if r["ok_set"] == [W] and r.get("prod_action") == A]
            ece, brier = _ece(rs)
            print(f"- {m}: strict acc {sum(r['correct'] for r in strict)}/{len(strict)}; "
                  f"FALSE-FIRE (ACT_NOW≥{ACT_NOW_MIN_CONF} on WAIT-only) {len(ff)}/{len(nw)}; "
                  f"missed ACT_NOW {len(miss)}/{len(na)}; IGNORE recall {len(igok)}/{len(ig)}; "
                  f"START_CLAUSE recall {len(scok)}/{len(sc)}; production-pipeline acc "
                  f"{sum(r['prod_correct'] for r in prod)}/{len(prod)}, pipeline false-fires {len(prod_ff)}; "
                  f"ECE {ece:.3f} Brier {brier:.3f}")
            cats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for r in rs:
                cats[r["cat"]][0] += int(r["correct"])
                cats[r["cat"]][1] += 1
            print("  by category: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(cats.items())))
        total_usd += sum(r.get("usd", 0) for r in turn)
    t1 = load("tier1")
    if t1:
        print("\n## Track 2 — Tier-1 AT-SPI selection (text-only, production Decider payload)")
        print("\n".join(latency_table(t1)))
        print(paired_delta(t1, D1, D2))
        for m in (D1, D2):
            rs = [r for r in t1 if r["model"] == m and r.get("ok")]
            ece, brier = _ece(rs)
            kinds: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for r in rs:
                kinds[r["kind"]][0] += int(bool(r["correct"]))
                kinds[r["kind"]][1] += 1
            fr = [r for r in rs if not r["is_none"] and r["pred_none"]]
            pos = [r for r in rs if not r["is_none"]]
            print(f"- {m}: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(kinds.items())) +
                  f"; false NONE refusals {len(fr)}/{len(pos)}; ECE {ece:.3f} Brier {brier:.3f}")
            big = [r["total_ms"] for r in rs if r["n_options"] > 100]
            small = [r["total_ms"] for r in rs if r["n_options"] <= 40]
            print(f"  latency p50 by size: >100 options {_pct(big, 50):.0f} ms (n={len(big)}), "
                  f"≤40 options {_pct(small, 50):.0f} ms (n={len(small)})")
        errs = [r for r in t1 if not r.get("ok")]
        print(f"errors: {len(errs)}")
        total_usd += sum(r.get("usd", 0) for r in t1)
    vn = load("visnone")
    if vn:
        print("\n## Track 3a' — corpus NONE tasks with SoM image (false-click check)")
        for r in vn:
            r["arm"] = f"{r['model']}:{r['variant']}"
        print("\n".join(latency_table(vn, "arm")))
        total_usd += sum(r.get("usd", 0) for r in vn)
    vis = load("vis")
    if vis:
        print("\n## Track 3a — screenshot / SoM disambiguation (18 duplicate/visual tasks)")
        for r in vis:
            r["arm"] = f"{r['model']}:{r['variant']}"
        print("\n".join(latency_table(vis, "arm")))
        print(paired_delta(vis, f"{D2}:text", f"{D2}:som", "arm"))
        print(paired_delta(vis, f"{D2}:text", f"{D2}:som-med", "arm"))
        tasks = sorted({r["task"] for r in vis})
        arms = sorted({r["arm"] for r in vis})
        print("| task | " + " | ".join(arms) + " |")
        print("|---|" + "---|" * len(arms))
        for t in tasks:
            cells = []
            for a in arms:
                rs = [r for r in vis if r["task"] == t and r["arm"] == a and r.get("correct") is not None]
                cells.append(f"{sum(r['correct'] for r in rs)}/{len(rs)}")
            print(f"| {t} | " + " | ".join(cells) + " |")
        total_usd += sum(r.get("usd", 0) for r in vis)
    grid = load("grid")
    if grid:
        print("\n## Track 3b — grid grounding on zero-AT-SPI frames (chrome-canvas + blender)")
        print("\n".join(latency_table(grid, "variant")))
        for v in sorted({r["variant"] for r in grid}):
            for snap in ("chrome-canvas", "blender"):
                rs = [r for r in grid if r["variant"] == v and r["snap"] == snap and r.get("correct") is not None]
                print(f"- {v} {snap}: {sum(r['correct'] for r in rs)}/{len(rs)}")
        total_usd += sum(r.get("usd", 0) for r in grid)
    ver = load("verify")
    if ver:
        print("\n## Track 3b' — visual state verification (yes/no)")
        for r in ver:
            r["arm"] = f"{r['model']}:{r['variant']}"
        print("\n".join(latency_table(ver, "arm")))
        print(paired_delta([r for r in ver if r["variant"] == "single"], "claude-haiku-5-5", D2))
        print(paired_delta([r for r in ver if r["variant"] == "single"], D1, D2))
        for a in sorted({r["arm"] for r in ver}):
            wrong = sorted({r["task"] for r in ver if r["arm"] == a and r.get("correct") is False})
            print(f"- {a} wrong on: {', '.join(wrong) or '—'}")
        total_usd += sum(r.get("usd", 0) or 0 for r in ver)
    au = load("audio")
    if au:
        print("\n## Track 4 — audio turn-taking")
        print("\n".join(latency_table(au, "variant")))
        for v in sorted({r["variant"] for r in au}):
            rs = [r for r in au if r["variant"] == v and r.get("ok")]
            kinds: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for r in rs:
                if r.get("correct") is not None:
                    kinds[r["kind"]][0] += int(r["correct"])
                    kinds[r["kind"]][1] += 1
            # paired prosody separation: same words, complete vs cut/styled -> does P(complete) / ACT_NOW rank higher?
            sep = []
            for (voice, cmd, rep) in {(r["voice"], r["cmd"], r["rep"]) for r in rs if r["kind"] == "complete"}:
                comp = [r for r in rs if (r["voice"], r["cmd"], r["rep"], r["kind"]) == (voice, cmd, rep, "complete")]
                for k2 in ("styled_incomplete", "cut"):
                    inc = [r for r in rs if (r["voice"], r["cmd"], r["rep"], r["kind"]) == (voice, cmd, rep, k2)]
                    if comp and inc:
                        pc = comp[0].get("p_yes") if comp[0].get("p_yes") is not None else (comp[0].get("probs") or {}).get(A, 0.0)
                        pi = inc[0].get("p_yes") if inc[0].get("p_yes") is not None else (inc[0].get("probs") or {}).get(A, 0.0)
                        sep.append((k2, pc > pi + 1e-6, pc - pi))
            s_txt = "; ".join(
                f"{k2}: complete>incomplete in {sum(1 for k, w, _ in sep if k == k2 and w)}/"
                f"{sum(1 for k, _, _ in sep if k == k2)} pairs, mean ΔP {sum(d for k, _, d in sep if k == k2) / max(1, sum(1 for k, _, _ in sep if k == k2)):+.3f}"
                for k2 in ("styled_incomplete", "cut"))
            print(f"- {v}: " + ", ".join(f"{k} {a}/{n}" for k, (a, n) in sorted(kinds.items())) + f" | {s_txt}")
        secs = [r["secs"] for r in au if r.get("ok") and r.get("tok_audio")]
        toks = [r["tok_audio"] for r in au if r.get("ok") and r.get("tok_audio")]
        if secs:
            print(f"audio tokens/sec ≈ {sum(toks) / sum(secs):.1f} (clips {min(secs):.2f}–{max(secs):.2f} s)")
        total_usd += sum(r.get("usd", 0) for r in au)
    print(f"\ndecision-API spend in rows: ${total_usd:.4f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="popoff.bench.decision2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--track", required=True, choices=["turn", "tier1", "vis", "visnone", "grid", "verify", "audio"])
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--cap", type=float, default=0.06, help="per-track USD cap")
    r.add_argument("--out", type=Path, default=Path("work/bench/decision2"))
    s = sub.add_parser("summarize")
    s.add_argument("--out", type=Path, default=Path("work/bench/decision2"))
    a = ap.parse_args(argv)
    if a.cmd == "summarize":
        summarize(a.out)
        return
    b = Bench(a.out, a.track, a.cap)
    t0 = time.time()
    try:
        {"turn": run_turn, "tier1": run_tier1, "vis": run_vis, "grid": run_grid, "verify": run_verify,
         "audio": run_audio, "visnone": lambda bb, n: run_vis(bb, n, none_only=True)}[a.track](b, a.reps)
    except Cap as e:
        print(f"STOPPED: {e}")
    finally:
        b.t.close()
    print(f"{a.track}: spent ${b.t.spent:.4f} in {time.time() - t0:.0f}s -> {b.path}")


if __name__ == "__main__":
    main()
