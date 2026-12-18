"""Lane A bake-off: every model answers the same frozen tasks, round-robin, with a hard spend cap.

Methodology (critique #7): no decision cache anywhere in the path (each call is a fresh request; provider-side
prompt caching is reported separately as ``cached_tok``); warm-up calls per model are made and discarded; model order
rotates per task so no model always goes first; tasks are shuffled with a fixed seed; n >= 30 per cell incl. NONE
cases. ``ttfb_ms`` = request written -> response headers received; ``total_ms`` = -> body fully read (non-streaming
APIs send headers only when the answer is ready, so the two are near-identical; both are reported).
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..a11y.reader import prune
from ..capture.grim import downscale
from ..core.types import GRect
from ..models import registry
from ..models.creds import KeyStore, loaded_secret_values
from ..models.deciders import Decider
from ..models.grounders import Grounder
from ..models.http import ProviderError, Transport
from ..models.registry import ModelSpec
from .corpus import Snapshot
from .tasks import DECISION_TASKS, VISION_TASKS, DecisionTask, VisionTask

WARMUP_DECISION = DecisionTask("warmup", "qt-omacalc", "press eight")
WARMUP_VISION = VisionTask("warmup", "qt-omacalc", "press 8")


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    cap_usd: float
    spent: float = 0.0
    calls: int = 0

    def reserve(self, worst_case: float) -> None:
        if self.spent + worst_case > self.cap_usd:
            raise BudgetExceeded(f"next call could exceed the ${self.cap_usd:.2f} cap (spent ${self.spent:.4f})")

    def charge(self, usd: float) -> None:
        self.spent += usd
        self.calls += 1


def error_cost(e: ProviderError, spec: ModelSpec) -> tuple[float, str]:
    """What a failed call costs against the cap: its real usage if the reply had readable counts; the worst case
    if it was billed (HTTP 200, unusable reply) or the outcome is unknown (timeout / connection error); nothing for
    an HTTP error status (rejected before any model work)."""
    if e.usage is not None:
        return e.usage.usd, "usage"
    if e.billed or e.status is None:
        return worst_case_usd(spec), "worst_case"
    return 0.0, "http_error"


def check_no_secrets(line: str) -> None:
    """Never persist key material. Reads the loaded secrets at call time: keys load lazily, after run() starts."""
    if any(v in line for v in loaded_secret_values() if len(v) >= 8):
        raise RuntimeError("secret material in a bench row; aborting")


def worst_case_usd(spec: ModelSpec) -> float:
    """Upper bound for one call: 4k input tokens (a 1280px image is ~1.2-1.7k) + the configured output cap."""
    out_cap = int(spec.params.get("max_tokens") or spec.params.get("max_output_tokens") or
                  spec.params.get("maxOutputTokens") or 0)
    return spec.price.usd(4000, 0, out_cap)


@dataclass
class Row:
    lane: str
    kind: str
    model: str
    task: str
    snap: str
    rep: int
    is_none: bool
    ok: bool = False  # request succeeded and parsed
    correct: bool = False
    pred_none: bool = False
    pred: Any = None
    confidence: float | None = None
    ttfb_ms: float = 0.0
    total_ms: float = 0.0
    in_tok: int = 0
    out_tok: int = 0
    cached_tok: int = 0
    usd: float = 0.0
    n_options: int = 0
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _score_decision(task: DecisionTask, snap: Snapshot, row: Row, chosen: int | None) -> None:
    row.pred_none = chosen is None
    row.pred = chosen
    row.correct = row.pred_none if task.is_none else (chosen in task.answers(snap))


def _score_vision(task: VisionTask, snap: Snapshot, row: Row, found: bool, box: GRect | None) -> None:
    row.pred_none = not found
    row.pred = box.as_list() if box else None
    if task.is_none:
        row.correct = not found
        return
    gt = task.target(snap)
    assert gt is not None
    row.extra["gt"] = gt.as_list()
    if found and box is not None:
        c = box.center
        row.correct = gt.contains(c)
        g = gt.center
        row.extra["center_err_px"] = round(((c.x - g.x) ** 2 + (c.y - g.y) ** 2) ** 0.5, 1)


def run(snaps: dict[str, Snapshot], out: Path, models: list[str] | None = None, reps: int = 2,
        cap_usd: float = 5.0, warmups: int = 2, seed: int = 7, log: Callable[[str], None] = print) -> list[Row]:
    out.mkdir(parents=True, exist_ok=True)
    keys = KeyStore()
    transport = Transport(timeout=30.0)
    budget = Budget(cap_usd)
    specs = [registry.get(m) for m in models] if models else list(registry.SPECS)
    deciders = {s.id: Decider(s, keys, transport) for s in specs if s.kind == "decider"}
    # raw grounder accuracy: the runtime low-confidence refusal must not change what the bake-off scores
    grounders = {s.id: Grounder(s, keys, transport, min_confidence=0.0) for s in specs if s.kind == "grounder"}
    rows: list[Row] = []
    raw = (out / "raw.jsonl").open("w")
    for s in specs:
        keys.get(s.provider)  # load every key up front (host keyring), so the leak check knows them all

    def emit(row: Row) -> None:
        line = json.dumps(asdict(row))
        check_no_secrets(line)
        raw.write(line + "\n")
        raw.flush()
        rows.append(row)

    def call_decider(mid: str, task: DecisionTask, rep: int, lane: str = "A") -> Row:
        snap = snaps[task.snap]
        d = deciders[mid]
        # the exact candidate list the engine would send (DesktopEngine.observe: prune to the model's choice cap)
        cands = prune(snap.candidates, task.instruction, min(150, d.spec.max_choices - 1))
        row = Row(lane, "decider", mid, task.id, task.snap, rep, task.is_none, n_options=len(cands) + 1)
        if not task.is_none and not task.answers(snap) & {c.id for c in cands}:
            row.extra["target_pruned"] = True
        budget.reserve(worst_case_usd(d.spec))
        try:
            ch = d.choose(task.instruction, cands, snap.client_rect, _app(snap))
            u = ch.usage
            row.ok, row.confidence = True, ch.confidence
            row.ttfb_ms, row.total_ms, row.in_tok, row.out_tok, row.cached_tok, row.usd = (
                u.ttfb_ms, u.total_ms, u.in_tok, u.out_tok, u.cached_tok, u.usd)
            row.extra["top3"] = ch.ranking[:3]
            _score_decision(task, snap, row, ch.id)
        except ProviderError as e:
            row.error = str(e)[:300]
            row.usd, row.extra["charged"] = error_cost(e, d.spec)
        budget.charge(row.usd)
        return row

    def call_grounder(mid: str, task: VisionTask, rep: int, lane: str = "A") -> Row:
        snap = snaps[task.snap]
        g = grounders[mid]
        row = Row(lane, "grounder", mid, task.id, task.snap, rep, task.is_none)
        budget.reserve(worst_case_usd(g.spec))
        try:
            res = g.locate(task.instruction, downscale(snap.frame, g.spec.max_side))
            u = res.usage
            row.ok, row.confidence = True, res.confidence
            row.ttfb_ms, row.total_ms, row.in_tok, row.out_tok, row.cached_tok, row.usd = (
                u.ttfb_ms, u.total_ms, u.in_tok, u.out_tok, u.cached_tok, u.usd)
            row.extra["label"] = res.label
            _score_vision(task, snap, row, res.found, res.bbox)
        except ProviderError as e:
            row.error = str(e)[:300]
            row.usd, row.extra["charged"] = error_cost(e, g.spec)
        budget.charge(row.usd)
        return row

    rng = random.Random(seed)
    t_start = time.time()
    try:
        # warm-ups: open pooled HTTP/2 connections + first-token effects; recorded with lane="warmup", not scored
        for mid in deciders:
            deciders[mid].warm()
            for _ in range(warmups):
                emit(call_decider(mid, WARMUP_DECISION, -1, lane="warmup"))
        for mid in grounders:
            grounders[mid].warm()
            for _ in range(warmups):
                emit(call_grounder(mid, WARMUP_VISION, -1, lane="warmup"))
        log(f"warm-ups done, spent ${budget.spent:.4f}")
        for rep in range(reps):
            dt = DECISION_TASKS[:]
            vt = VISION_TASKS[:]
            rng.shuffle(dt)
            rng.shuffle(vt)
            dmods, gmods = list(deciders), list(grounders)
            for i, task in enumerate(dt):
                k = i % max(1, len(dmods))
                for mid in dmods[k:] + dmods[:k]:
                    emit(call_decider(mid, task, rep))
            log(f"rep {rep}: decision tasks done, spent ${budget.spent:.4f}")
            for i, task in enumerate(vt):
                k = i % max(1, len(gmods))
                for mid in gmods[k:] + gmods[:k]:
                    emit(call_grounder(mid, task, rep))
            log(f"rep {rep}: vision tasks done, spent ${budget.spent:.4f}")
    except BudgetExceeded as e:
        log(f"STOPPED: {e}")
    finally:
        raw.close()
        transport.close()
        (out / "meta.json").write_text(json.dumps({
            "started": t_start, "finished": time.time(), "reps": reps, "cap_usd": cap_usd, "spent_usd": budget.spent,
            "calls": budget.calls, "models": [s.id for s in specs], "seed": seed,
            "roster": {s.id: {"model": s.model, "endpoint": s.endpoint, "params": s.params, "max_side": s.max_side,
                              "price_per_mtok": asdict(s.price), "pool": s.pool} for s in specs},
            "n_decision_tasks": len(DECISION_TASKS), "n_vision_tasks": len(VISION_TASKS)}, indent=1))
    return rows


def _app(snap: Snapshot) -> str:
    cls = snap.client.get("cls", "")
    return {"google-chrome": "Google Chrome"}.get(cls, cls)
