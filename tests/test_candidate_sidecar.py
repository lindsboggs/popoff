"""Full Tier-1 decider candidate lists persist as flight-recorder sidecars (``candidates/*.json``) referenced from
``events.jsonl``, so live decider calls can be replayed with the exact 60-150 candidates the model saw."""
from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path
from typing import Any

from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, GRect, Intent, Usage
from popoff.debug import FlightRecorder, load_events
from popoff.debug.recorder import CANDIDATES_SCHEMA
from popoff.models.deciders import Choice

WIN = GRect(10, 20, 640, 480)


def _cands(n: int) -> list[Candidate]:
    return [Candidate(i, "push button", f"Button {i}", GRect(20 + i, 40, 80, 30), actions=("click",))
            for i in range(1, n + 1)]


def _sidecar(session: Path, ref: str) -> dict[str, Any]:
    return json.loads((session / ref).read_text())


def test_sidecar_holds_full_list_and_event_references_it(tmp_path: Path) -> None:
    rec = FlightRecorder(tmp_path / "dbg", session_name="s")
    try:
        tid = rec.next_turn()
        ref = rec.save_candidates(_cands(120), tag="step", instruction="click Button 77", model="gemini-decision-2",
                                  app="demo", window=WIN)
        assert ref is not None and ref.startswith("candidates/") and ref.endswith(".json")
        assert rec.flush(timeout=2.0)
    finally:
        rec.close()
    session = tmp_path / "dbg" / "s"
    doc = _sidecar(session, ref)
    assert doc["schema"] == CANDIDATES_SCHEMA and doc["count"] == 120 and len(doc["candidates"]) == 120
    assert doc["candidates"][76] == Candidate.to_json(_cands(120)[76])
    assert (doc["turn_id"], doc["tag"], doc["model"]) == (tid, "step", "gemini-decision-2")
    assert doc["window"] == WIN.as_list()
    assert stat.S_IMODE((session / ref).stat().st_mode) == 0o600
    ev = next(e for e in load_events(session) if e["kind"] == "decider.candidates")
    assert ev["data"]["file"] == ref and ev["data"]["count"] == 120 and ev["turn_id"] == tid
    # events.jsonl stays compact: the candidate list lives only in the sidecar
    assert "Button 77" not in (session / "events.jsonl").read_text()


def test_sidecar_respects_privacy_and_redaction(tmp_path: Path) -> None:
    cands = [Candidate(1, "password text", "Password", GRect(0, 0, 5, 5), value="hunter2hunter2"),
             Candidate(2, "text", "Search", GRect(0, 9, 5, 5), value="cat videos"),
             Candidate(3, "label", "token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123", GRect(0, 19, 5, 5))]
    rec = FlightRecorder(tmp_path / "dbg", session_name="s")
    try:
        normal = rec.save_candidates(cands)
        private = rec.save_candidates(cands, private=True)
        rec.redact_typed_text = True
        typed = rec.save_candidates(cands)
        assert rec.flush(timeout=2.0)
    finally:
        rec.close()
    session = tmp_path / "dbg" / "s"
    raw = (session / normal).read_text()
    assert "hunter2" not in raw and "ghp_ABCDEF" not in raw and "cat videos" in raw
    p = _sidecar(session, private)
    assert p["private"] is True and all("Search" not in json.dumps(c) for c in p["candidates"])
    assert [c["rect"] for c in p["candidates"]] == [c.rect.as_list() for c in cands]
    assert "cat videos" not in (session / typed).read_text()


def test_disabled_closed_and_io_error_are_safe(tmp_path: Path) -> None:
    off = FlightRecorder(tmp_path / "off", enabled=False)
    assert off.save_candidates(_cands(3)) is None and not (tmp_path / "off").exists()

    rec = FlightRecorder(tmp_path / "dbg", session_name="s")
    try:
        assert rec.candidates_dir is not None
        rec.candidates_dir.write_text("not a directory")  # sidecar dir can't be created -> write fails
        ref = rec.save_candidates(_cands(5), tag="step")
        rec.record("after.ok", ok=True)
        assert rec.flush(timeout=2.0)
        assert rec._writer is not None and rec._writer.is_alive() and rec.stats.write_errors >= 1
    finally:
        rec.close()
    assert rec.save_candidates(_cands(3)) is None  # closed
    events = load_events(tmp_path / "dbg" / "s")
    err = next(e for e in events if e["kind"] == "decider.candidates_write_error")
    assert err["data"]["file"] == ref and err["data"]["count"] == 5
    assert any(e["kind"] == "after.ok" for e in events)


class _Reader:
    def __init__(self, cands: list[Candidate]) -> None:
        self.cands = cands

    def read(self, client: Client, wake: bool = True) -> Any:
        return type("RR", (), {"candidates": self.cands, "screen_hash": "h", "walk_ms": 1.0, "wake_rounds": 0,
                               "total_nodes": 400, "geom_ok": True})()

    def node(self, cid: int) -> None:
        return None


class _Decider:
    spec = type("S", (), {"id": "gemini-decision-2", "max_choices": 255})()

    def __init__(self) -> None:
        self.seen: list[int] = []

    def choose(self, instr: str, cands: list[Candidate], rect: GRect, cls: str) -> Choice:
        self.seen.append(len(cands))
        return Choice(None, 0.9, [("NONE", 0.9)], Usage("gemini-decision-2", 900, 0, 0, 0.00009))


def _engine(tmp_path: Path, recorder: Any, cands: list[Candidate]) -> DesktopEngine:
    e = DesktopEngine.__new__(DesktopEngine)
    e.session = Session(env={"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False, label="test")
    e.bus, e.epoch, e.recorder = EventBus(), EpochClock(), recorder
    e.prefer_semantic, e.decision_cap, e.state = True, 150, "idle"
    e._last_obs = e._text_field = None
    e.tier0 = type("T0", (), {"match": lambda self, t, ep: None})()
    e.reader = _Reader(cands)  # type: ignore[assignment]
    e.decider = _Decider()  # type: ignore[assignment]
    e.grounder = None
    client = Client("0x1", 123, "demo", "Demo App", WIN, "1", 0, False, 0)
    e.ipc = type("IPC", (), {"active_client": lambda self: client})()  # type: ignore[assignment]
    return e


def test_engine_tier1_decide_references_full_candidate_sidecar(tmp_path: Path) -> None:
    rec = FlightRecorder(tmp_path / "dbg", session_name="s")
    e = _engine(tmp_path, rec, _cands(90))

    async def go() -> None:
        await e.step(Intent("click the thing", e.epoch.current), mode="highlight", tier0=False)
        # a pre-resolved Step 1 choice is consumed later: its engine.decide links the pre-resolve sidecar
        assert await e.pre_resolve_step1("press it", e.epoch.current)
        await e.step(Intent("press it", e.epoch.current), mode="highlight", tier0=False)
        rec.flush(timeout=2.0)

    try:
        asyncio.run(go())
    finally:
        rec.close()
    session = tmp_path / "dbg" / "s"
    assert e.decider.seen == [90, 90]  # type: ignore[attr-defined]  (the step reused the pre-resolved call)
    decides = [ev["data"] for ev in load_events(session) if ev["kind"] == "engine.decide"]
    assert len(decides) == 2
    for d, tag in zip(decides, ("step", "pre_resolve")):
        assert d["candidates_count"] == 90
        doc = _sidecar(session, d["candidates_ref"])
        assert doc["tag"] == tag and doc["count"] == 90 and doc["model"] == "gemini-decision-2"
        assert {c["id"] for c in doc["candidates"]} == set(range(1, 91))


def test_engine_with_recorder_lacking_sidecar_support_still_decides(tmp_path: Path) -> None:
    class _MinimalRecorder:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, Any]]] = []

        def record(self, kind: str, **data: Any) -> bool:
            self.events.append((kind, data))
            return True

    rec = _MinimalRecorder()
    e = _engine(tmp_path, rec, _cands(20))
    asyncio.run(e.step(Intent("click the thing", e.epoch.current), mode="highlight", tier0=False))
    decide = next(d for k, d in rec.events if k == "engine.decide")
    assert decide["candidates_ref"] is None and decide["candidates_count"] == 20


def test_sidecar_redacts_values_of_fields_labelled_sensitive_only_by_context(tmp_path: Path) -> None:
    # A11yReader puts the row/form label in ``context``; the entry itself is often unnamed but holds the secret
    secrets = {"API Key": "MySuperSecretValue99!", "PIN": "48151623", "2FA": "993311", "Passphrase": "horse-staple"}
    cands = [Candidate(i, "entry", "", GRect(0, 10 * i, 100, 30), value=v, context=label)
             for i, (label, v) in enumerate(secrets.items(), 1)]
    cands.append(Candidate(9, "entry", "", GRect(0, 90, 100, 30), value="Springfield", context="City"))
    rec = FlightRecorder(tmp_path / "dbg", session_name="s")
    try:
        ref = rec.save_candidates(cands)
        assert rec.flush(timeout=2.0)
    finally:
        rec.close()
    raw = (tmp_path / "dbg" / "s" / ref).read_text()
    assert not [v for v in secrets.values() if v in raw]
    assert "Springfield" in raw and "API Key" in raw  # non-sensitive values and the labels themselves survive
