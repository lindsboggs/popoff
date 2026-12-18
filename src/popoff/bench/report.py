"""Aggregate bench rows (raw.jsonl) into the bake-off table (report.md + summary.json)."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def pct(xs: list[float], p: float) -> float | None:
    """Nearest-rank percentile (no interpolation: with n=80, p95 is the 76th value, not one outlier's blend)."""
    if not xs:
        return None
    s = sorted(xs)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(rows: list[dict[str, Any]], lane: str = "A") -> dict[str, dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    warm_usd: dict[str, float] = defaultdict(float)
    for r in rows:
        if r["lane"] == "warmup":
            warm_usd[r["model"]] += r["usd"]
        elif r["lane"] == lane:
            by[r["model"]].append(r)
    out: dict[str, dict[str, Any]] = {}
    for model, rs in by.items():
        ok = [r for r in rs if r["ok"]]
        pos = [r for r in ok if not r["is_none"]]
        neg = [r for r in ok if r["is_none"]]
        lat = [r["total_ms"] for r in ok]
        ttfb = [r["ttfb_ms"] for r in ok]
        errs = [r for r in rs if not r["ok"]]
        per_snap: dict[str, list[bool]] = defaultdict(list)
        for r in ok:
            per_snap[r["snap"]].append(r["correct"])
        cerr = [r["extra"]["center_err_px"] for r in pos if "center_err_px" in r.get("extra", {})]
        out[model] = {
            "kind": rs[0]["kind"], "n": len(rs), "n_ok": len(ok), "errors": len(errs),
            "error_samples": sorted({e["error"][:120] for e in errs})[:3],
            "acc_pos": _rate([r["correct"] for r in pos]), "n_pos": len(pos),
            "acc_none": _rate([r["correct"] for r in neg]), "n_none": len(neg),
            "false_none": _rate([r["pred_none"] for r in pos]),
            "acc_all": _rate([r["correct"] for r in ok]),
            "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "max_ms": max(lat) if lat else None,
            "p50_ttfb_ms": pct(ttfb, 50), "p95_ttfb_ms": pct(ttfb, 95),
            "in_tok": sum(r["in_tok"] for r in ok), "out_tok": sum(r["out_tok"] for r in ok),
            "cached_tok": sum(r["cached_tok"] for r in ok),
            "mean_in_tok": _mean([r["in_tok"] for r in ok]), "mean_out_tok": _mean([r["out_tok"] for r in ok]),
            "usd": sum(r["usd"] for r in rs), "warmup_usd": warm_usd.get(model, 0.0),
            "usd_per_1k": 1000 * sum(r["usd"] for r in ok) / len(ok) if ok else None,
            "median_center_err_px": pct(cerr, 50),
            "per_snap": {k: _rate(v) for k, v in sorted(per_snap.items())},
        }
    return out


def _rate(xs: list[bool]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _f(v: Any, fmt: str = "{:.0f}") -> str:
    return "—" if v is None else fmt.format(v)


def _p(v: float | None) -> str:
    return "—" if v is None else f"{100 * v:.1f}%"


def markdown(summary: dict[str, dict[str, Any]], meta: dict[str, Any], corpus_walk: dict[str, float]) -> str:
    lines = [f"# PopOff Slice 1 bake-off (Lane A, frozen real-PC corpus)\n",
             f"reps={meta.get('reps')} · cap ${meta.get('cap_usd')} · spent ${meta.get('spent_usd', 0):.4f} "
             f"over {meta.get('calls')} calls (incl. warm-ups)\n"]
    for kind, title in (("decider", "Tier 1 decision APIs (AT-SPI candidates → id | NONE)"),
                        ("grounder", "Tier 2 cloud vision grounders (frame → box | not-found)")):
        rows = {m: s for m, s in summary.items() if s["kind"] == kind}
        if not rows:
            continue
        hit = "accuracy (pos)" if kind == "decider" else "click-hit (pos)"
        lines += [f"\n## {title}\n",
                  f"| model | n | {hit} | NONE acc | false NONE | p50 ms | p95 ms | p50/p95 ttfb | in tok (mean) "
                  "| out tok (mean) | cached tok | $ total | $/1k calls | errors |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, s in sorted(rows.items(), key=lambda kv: -(kv[1]["acc_all"] or 0)):
            lines.append(
                f"| {m} | {s['n']} | {_p(s['acc_pos'])} ({s['n_pos']}) | {_p(s['acc_none'])} ({s['n_none']}) | "
                f"{_p(s['false_none'])} | {_f(s['p50_ms'])} | {_f(s['p95_ms'])} | "
                f"{_f(s['p50_ttfb_ms'])}/{_f(s['p95_ttfb_ms'])} | {s['in_tok']} ({_f(s['mean_in_tok'])}) | "
                f"{s['out_tok']} ({_f(s['mean_out_tok'])}) | {s['cached_tok']} | ${s['usd']:.4f} | "
                f"{_f(s['usd_per_1k'], '${:.3f}')} | {s['errors']} |")
        lines += ["", "Per-window accuracy:", ""]
        snaps = sorted({k for s in rows.values() for k in s["per_snap"]})
        lines += ["| model | " + " | ".join(snaps) + " |", "|---|" + "---|" * len(snaps)]
        for m, s in rows.items():
            lines.append(f"| {m} | " + " | ".join(_p(s["per_snap"].get(k)) for k in snaps) + " |")
        if kind == "grounder":
            lines += ["", "Median center error on hits+misses (px, global logical): " +
                      ", ".join(f"{m} {_f(s['median_center_err_px'])}" for m, s in rows.items())]
    if corpus_walk:
        lines += ["", "AT-SPI walk per window (ms, Lane A capture): " +
                  ", ".join(f"{k} {v:.0f}" for k, v in sorted(corpus_walk.items()))]
    return "\n".join(lines) + "\n"


def rescore_decisions(rows: list[dict[str, Any]], snaps: dict[str, Any]) -> None:
    """Re-apply the current decision ground truth (rows keep the raw chosen id, so a task-definition fix such as
    accepting both stars needs no new model calls)."""
    from .tasks import DECISION_TASKS
    by_id = {t.id: t for t in DECISION_TASKS}
    for r in rows:
        t = by_id.get(r["task"])
        if r["kind"] == "decider" and r["ok"] and t is not None and r["snap"] in snaps:
            r["correct"] = r["pred"] is None if t.is_none else r["pred"] in t.answers(snaps[r["snap"]])


def write(out: Path, corpus_walk: dict[str, float] | None = None, snaps: dict[str, Any] | None = None,
          extra_rows: Path | None = None, replace_models: set[str] | None = None) -> dict[str, dict[str, Any]]:
    """``extra_rows``: a supplementary run's raw.jsonl whose models replace ``replace_models`` in this run."""
    rows = load(out / "raw.jsonl")
    if extra_rows is not None:
        rows = [r for r in rows if r["model"] not in (replace_models or set())] + load(extra_rows)
    if snaps:
        rescore_decisions(rows, snaps)
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    s = summarize(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "report.md").write_text(markdown(s, meta, corpus_walk or {}))
    return s


def laneb_markdown(result: dict[str, Any]) -> str:
    cases = result.get("cases", [])
    lines = [f"# Lane B closed loop (nested isolated desktop) — {result.get('passed')}/{result.get('total')} verified",
             f"decider `{result.get('decider')}` · grounder `{result.get('grounder')}` · host at-spi unchanged: "
             f"{result.get('host_atspi_unchanged')}", "",
             "| case | verified | tier | a11y | decide | capture | ground | act | settle | total ms | $ | evidence |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cases:
        t = c.get("timings", {})
        lines.append(f"| {c['name']} | {'✅' if c['verified'] else '❌'} | {c['tier']} | " +
                     " | ".join(_f(t.get(k)) for k in ("a11y_ms", "decide_ms", "capture_ms", "ground_ms", "act_ms",
                                                       "settle_ms", "total_ms")) +
                     f" | {c.get('usd', 0):.4f} | {str(c['detail'])[:90].replace('|', '/')} |")
    return "\n".join(lines) + "\n"
