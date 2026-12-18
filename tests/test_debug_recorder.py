"""Focused tests for PopOff's always-on Debug Flight Recorder, annotation, rolling pruning, and ``popoff debug`` CLI."""
from __future__ import annotations

import asyncio
import io
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

from popoff.brain.brain import DeskContext, VoiceBrain, Win
from popoff.brain.llm import BrainLLM
from popoff.brain.spend import SpendMeter
from popoff.cli import daemon_config, main as cli_main, parser
from popoff.core.bus import EventBus
from popoff.core.control import send
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, Frame, GPoint, GRect, Intent, Usage
from popoff.daemon import Daemon
from popoff.debug import (
    FlightRecorder,
    annotate_frame,
    clean_sessions,
    latest_session,
    load_events,
    prune_sessions,
    summarize_timeline,
)
from popoff.models.creds import Secret
from popoff.models.deciders import Choice
from popoff.models.grounders import Grounding
from popoff.voice.audio import PcmSource
from popoff.voice.gate import LoudnessGate
from popoff.voice.pipeline import VoicePipeline
from popoff.voice.stt import Utterance
from .test_brain import REPLY, FakeDesk, FakeTransport, Keys, plan, step, until
from .test_daemon_hud import EngineBackedDesk, FakeEngine
from .test_voice import FakeStt, quiet, tone


def _make_frame(w: int = 400, h: int = 300, crop: GRect | None = None,
                color: tuple[int, int, int] = (32, 36, 44)) -> Frame:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return Frame(buf.getvalue(), crop or GRect(100, 200, w * 2, h * 2), w, h, 12.0, 4.0)


# ── CLI config & disabled mode ──

def test_daemon_debug_flags_default_on_and_overrides() -> None:
    cfg = daemon_config(parser().parse_args(["daemon"]))
    assert cfg.debug_log is True and cfg.debug_dir is None and cfg.debug_max_mb == 500.0
    cfg2 = daemon_config(parser().parse_args([
        "daemon", "--no-debug-log", "--debug-dir", "/tmp/popoff-dbg-test", "--debug-max-mb", "123.5",
    ]))
    assert cfg2.debug_log is False and cfg2.debug_dir == "/tmp/popoff-dbg-test" and cfg2.debug_max_mb == 123.5


def test_disabled_recorder_is_noop(tmp_path: Path) -> None:
    root = tmp_path / "dbg"
    rec = FlightRecorder(root, enabled=False)
    assert not root.exists()
    assert rec.record("test.ev", x=1) is False
    assert rec.save_frame("tier2", _make_frame()) == (None, None)
    assert rec.capture_async("turn_start") is False
    rec.close()
    assert not root.exists()


# ── Layout, permissions, latest symlink, deferred start ──

def test_session_layout_permissions_and_latest_symlink(tmp_path: Path) -> None:
    root = tmp_path / "debug"
    rec1 = FlightRecorder(root, session_name="20261215-000001-1001")
    try:
        assert rec1.session_dir == root / "20261215-000001-1001"
        assert stat.S_IMODE(root.stat().st_mode) == 0o700
        assert stat.S_IMODE(rec1.session_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE((rec1.session_dir / "frames").stat().st_mode) == 0o700
        assert stat.S_IMODE((rec1.session_dir / "events.jsonl").stat().st_mode) == 0o600
        assert (root / "latest").is_symlink()
        assert latest_session(root) == rec1.session_dir.resolve()
    finally:
        rec1.close()

    # auto_start=False (AlreadyRunning path) must not clobber latest before start()
    rec_deferred = FlightRecorder(root, session_name="20261215-000002-1002", auto_start=False)
    assert latest_session(root) == (root / "20261215-000001-1001").resolve()
    assert not (root / "20261215-000002-1002").exists()
    rec_deferred.close()
    assert latest_session(root) == (root / "20261215-000001-1001").resolve()

    rec2 = FlightRecorder(root, session_name="20261215-000003-1003")
    try:
        assert latest_session(root) == rec2.session_dir.resolve()
    finally:
        rec2.close()


# ── Async non-blocking & bounded queue drop/coalesce safety ──

def test_async_nonblocking_queue_drop_and_capture_coalescing(tmp_path: Path) -> None:
    root = tmp_path / "debug"
    rec = FlightRecorder(root, event_queue_size=4, frame_queue_size=2, auto_start=False)
    # Manually mark started without launching writer thread so queues fill deterministically
    rec._started = True
    rec.session_dir = root / "s1"
    rec.frames_dir = rec.session_dir / "frames"
    rec.events_path = rec.session_dir / "events.jsonl"
    rec.daemon_log_path = rec.session_dir / "daemon.log"

    t0 = time.monotonic()
    for i in range(30):
        rec.record("custom.ev", i=i)
    for _ in range(8):
        rec.save_frame("tier2", _make_frame(40, 30))
    elapsed_ms = (time.monotonic() - t0) * 1000
    assert elapsed_ms < 50.0  # never blocks
    assert rec.stats.events_dropped == 26
    assert rec.stats.frames_dropped == 6

    # Coalescing rapid voice.partial events for the same utterance
    rec._event_q.clear()
    rec.record("voice.partial", utt_id=7, text="cl")
    rec.record("voice.partial", utt_id=7, text="click")
    rec.record("voice.partial", utt_id=7, text="click submit")
    assert len(rec._event_q) == 1
    assert rec._event_q[0][1]["data"]["text"] == "click submit"
    assert rec.stats.events_coalesced == 2
    rec._started = False
    rec.close()

    # In-flight background capture skips new capture requests cleanly without blocking
    gate_started = threading.Event()
    gate_release = threading.Event()
    calls = 0

    def slow_capture(rect: GRect, max_side: int) -> Frame:
        nonlocal calls
        calls += 1
        gate_started.set()
        gate_release.wait(timeout=2.0)
        return _make_frame(80, 60, crop=rect)

    rec2 = FlightRecorder(root, capture_fn=slow_capture, session_name="cap-test")
    try:
        r = GRect(0, 0, 800, 600)
        assert rec2.capture_async("turn_start", r) is True
        assert gate_started.wait(timeout=1.0)
        t1 = time.monotonic()
        assert rec2.capture_async("preclick", r) is False
        assert rec2.capture_async("post", r) is False
        assert (time.monotonic() - t1) * 1000 < 20.0
        assert rec2.stats.captures_skipped == 2
        gate_release.set()
        assert rec2.flush(timeout=2.0)
        assert calls == 1
        assert rec2.stats.frames_written == 1
    finally:
        gate_release.set()
        rec2.close()


# ── Schema & strict secret redaction ──

def test_events_schema_and_strict_secret_redaction(tmp_path: Path) -> None:
    root = tmp_path / "debug"
    s = Secret("TOP_SECRET_REGISTERED_VAL_998877", "test:secret")
    epoch_val = 4
    rec = FlightRecorder(root, epoch_fn=lambda: epoch_val, session_name="redact-test")
    try:
        tid = rec.next_turn()
        rec.record(
            "brain.plan",
            prompt=f"header x-api-key: sk-ant-FAKEKEY1234567890abcdef and {s.reveal()}",
            nested={"authorization": "Bearer eySecretToken99999", "url": "https://x.test?key=AIzaFAKEKEY123456789012345"},
            xai="xai-FAKEKEY1234567890abcdef",
        )
        rec.log_stderr(f"oops leaked {s.reveal()} and sk-proj-ANOTHERFAKEKEY1234567890")
        rec.flush(timeout=2.0)
    finally:
        rec.close()

    assert rec.events_path is not None and rec.daemon_log_path is not None
    raw_events = rec.events_path.read_text()
    raw_log = rec.daemon_log_path.read_text()
    for leak in (
        "TOP_SECRET_REGISTERED_VAL_998877",
        "sk-ant-FAKEKEY1234567890abcdef",
        "eySecretToken99999",
        "AIzaFAKEKEY123456789012345",
        "xai-FAKEKEY1234567890abcdef",
        "sk-proj-ANOTHERFAKEKEY1234567890",
    ):
        assert leak not in raw_events
        assert leak not in raw_log

    events = load_events(rec.session_dir)  # type: ignore[arg-type]
    assert len(events) == 2
    ev = events[0]
    assert set(ev.keys()) == {"ts", "mono_ms", "epoch", "turn_id", "kind", "data"}
    assert "T" in ev["ts"] and isinstance(ev["mono_ms"], float) and ev["mono_ms"] >= 0
    assert ev["epoch"] == 4 and ev["turn_id"] == tid and ev["kind"] == "brain.plan"
    assert "[REDACTED]" in ev["data"]["prompt"]
    assert "[REDACTED]" in ev["data"]["nested"]["authorization"]
    assert "[REDACTED]" in ev["data"]["nested"]["url"]
    assert ev["data"]["xai"] == "[REDACTED]"


# ── Annotated JPEG generation (bbox + crosshair) ──

def test_annotated_jpeg_draws_bbox_and_crosshair_and_preserves_raw(tmp_path: Path) -> None:
    frame = _make_frame(400, 300, crop=GRect(100, 200, 800, 600), color=(30, 30, 35))
    bbox = GRect(300, 350, 200, 100)  # maps to image x=[100..200], y=[75..125]
    pt = GPoint(400, 400)  # maps to image (150, 100)
    ann_bytes = annotate_frame(frame, bbox=bbox, point=pt, label="push button 'Submit'")
    im_raw = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
    im_ann = Image.open(io.BytesIO(ann_bytes)).convert("RGB")
    assert im_ann.size == im_raw.size == (400, 300)

    # Center crosshair pixel should have high red channel
    r_c, g_c, b_c = im_ann.getpixel((150, 100))
    assert r_c > 180 and r_c > g_c + 80
    # Top bbox border pixel (150, 75) should have bright green channel
    r_b, g_b, b_b = im_ann.getpixel((150, 75))
    assert g_b > 170 and g_b > r_b + 80
    # Far corner stays background dark
    r_bg, g_bg, b_bg = im_ann.getpixel((10, 10))
    assert max(r_bg, g_bg, b_bg) < 55

    # Verify save_frame writes byte-exact raw JPEG and annotated JPEG asynchronously
    rec = FlightRecorder(tmp_path / "debug", session_name="ann-test")
    try:
        raw_name, ann_name = rec.save_frame("tier2", frame, bbox=bbox, point=pt, label="Submit")
        assert raw_name and ann_name and ann_name.endswith("-annotated.jpg")
        assert rec.flush(timeout=2.0)
        assert rec.frames_dir is not None
        assert (rec.frames_dir / raw_name).read_bytes() == frame.jpeg  # exact zero-reencode bytes
        assert (rec.frames_dir / ann_name).is_file()
        assert Image.open(rec.frames_dir / ann_name).size == (400, 300)
    finally:
        rec.close()


# ── Rolling size pruning ──

def test_rolling_size_pruning_keeps_active_session_and_trims_excess(tmp_path: Path) -> None:
    root = tmp_path / "debug"
    root.mkdir()
    sessions: list[Path] = []
    for i in range(4):
        s = root / f"2026121{i}-000000-{1000 + i}"
        (s / "frames").mkdir(parents=True)
        (s / "events.jsonl").write_bytes(b"x" * (120 * 1024))
        (s / "frames" / "f1.jpg").write_bytes(b"y" * (200 * 1024))
        ts = 1_700_000_000 + i * 100
        os.utime(s, (ts, ts))
        sessions.append(s)

    active = sessions[-1]
    # Total is 4 * 320 KB = 1280 KB (~1.25 MB). Cap at 0.5 MB (~512 KB) -> oldest 3 removed, active kept.
    rep = prune_sessions(root, max_mb=0.5, keep=active)
    assert len(rep.removed_sessions) == 3
    assert active.is_dir()
    assert not sessions[0].exists() and not sessions[1].exists() and not sessions[2].exists()
    assert rep.remaining_bytes <= int(0.5 * 1024 * 1024)

    # If the active session alone exceeds max_mb, oldest frames inside it are trimmed while events.jsonl survives
    for j in range(5):
        fp = active / "frames" / f"extra-{j:02d}.jpg"
        fp.write_bytes(b"z" * (150 * 1024))
        os.utime(fp, (1_700_000_500 + j, 1_700_000_500 + j))
    rep2 = prune_sessions(root, max_mb=0.35, keep=active)
    assert active.is_dir() and (active / "events.jsonl").is_file()
    assert rep2.removed_frames >= 3
    assert rep2.remaining_bytes <= int(0.35 * 1024 * 1024)


# ── End-to-end daemon + voice + brain + engine + stderr mirroring + CLI ──

def test_daemon_voice_brain_and_cli_inspection_end_to_end(tmp_path: Path, capsys: Any) -> None:
    dbg_root = tmp_path / "debug"
    rec = FlightRecorder(
        dbg_root,
        capture_fn=lambda rect, _ms: _make_frame(160, 120, crop=rect),
        rect_fn=lambda: GRect(0, 0, 1280, 720),
        session_name="20261215-010203-9999",
    )

    async def go() -> None:
        eng = FakeEngine(EpochClock())
        rec.epoch_fn = lambda: eng.epoch.current
        desk = EngineBackedDesk(
            eng,
            ctx=DeskContext(
                active=Win("chromium", "Inbox - Gmail", "1", "0xabc", [0, 0, 1280, 720]),
                monitor="DP-3",
                windows=[Win("chromium", "Inbox - Gmail", "1", "0xabc", [0, 0, 1280, 720])],
                cursor=[640, 360],
            ),
        )
        brain = VoiceBrain(
            desk,
            BrainLLM(Keys(), FakeTransport([REPLY])),  # type: ignore[arg-type]
            eng.bus,
            SpendMeter(1.0),
            confirm_timeout_s=3.0,
            recorder=rec,
        )
        stt = FakeStt()
        src = PcmSource(quiet(60_000), speed=1.0)
        voice = VoicePipeline(src, LoudnessGate(), stt)  # type: ignore[arg-type]
        d = Daemon(eng, voice, brain, brain.spend, tmp_path / "rt", recorder=rec)

        rec.install_hooks(stderr=True)
        await d.start()
        try:
            await send(tmp_path / "rt", "toggle")  # unmute -> Listening
            # Feed loud speech + trailing silence through the gate directly to trigger gate_start + gate_end
            for chunk in (quiet(400), tone(240, -18.0), quiet(900)):
                voice.feed(chunk)
            # Trigger a live partial then final transcript that enters Confirm
            u = Utterance(1)
            u.interim = "reply sounds"
            voice._partial(u)
            u.finals = ["reply sounds good to Sam"]
            u.interim = ""
            u.ended = time.monotonic()
            u.final_at = u.ended + 0.08
            voice._final(u)
            await until(lambda: eng.state == "confirm")
            # Approve confirmation via voice
            u2 = Utterance(2)
            u2.finals = ["yes, send it"]
            u2.began = time.monotonic() + 0.01
            voice._final(u2)
            await brain.drain()

            # Write to stderr and verify it mirrors into daemon.log & events.jsonl (with redaction)
            print("stderr test failure sk-ant-SUPERSECRETKEY1234567890", file=sys.stderr, flush=True)
            rec.flush(timeout=2.0)
        finally:
            await d.shutdown()
            rec.close()

    asyncio.run(go())

    events = load_events(dbg_root / "20261215-010203-9999")
    kinds = {e["kind"] for e in events}
    for expected in (
        "daemon.start", "ctl.toggle", "voice.gate_start", "voice.gate_end",
        "voice.partial", "voice.final", "turn.start", "brain.plan", "brain.decision",
        "brain.confirm", "brain.confirm_reply", "brain.confirm_done", "turn.end",
        "frame.saved", "daemon.stderr", "daemon.stop",
    ):
        assert expected in kinds, f"missing event kind {expected!r}; saw {sorted(kinds)}"

    gate_end = next(e for e in events if e["kind"] == "voice.gate_end")
    assert gate_end["data"]["duration_ms"] > 0 and gate_end["data"]["peak_db"] > -30 and gate_end["data"]["rms_db"] > -60

    turn_start = next(e for e in events if e["kind"] == "turn.start")
    assert turn_start["data"]["monitor"] == "DP-3" and turn_start["data"]["cursor"] == [640, 360]
    assert turn_start["data"]["active_window"]["cls"] == "chromium"

    plan_ev = next(e for e in events if e["kind"] == "brain.plan")
    assert plan_ev["data"]["model"] == "claude-haiku-5-5" and plan_ev["data"]["latency_ms"] >= 0
    assert len(plan_ev["data"]["plan"]["steps"]) == 4

    # Verify daemon.log mirrored stderr and redacted the secret
    dlog = (dbg_root / "20261215-010203-9999" / "daemon.log").read_text()
    assert "stderr test failure" in dlog and "sk-ant-SUPERSECRETKEY1234567890" not in dlog

    # Test `popoff debug path`, `popoff debug last`, `popoff debug last --json`, `popoff debug clean`
    capsys.readouterr()
    assert cli_main(["debug", "path", "--debug-dir", str(dbg_root)]) == 0
    out_path = capsys.readouterr().out.strip()
    assert out_path == str((dbg_root / "20261215-010203-9999").resolve())

    assert cli_main(["debug", "last", "--n", "10", "--debug-dir", str(dbg_root)]) == 0
    out_human = capsys.readouterr().out
    assert "TURN #1" in out_human and "reply sounds good to Sam" in out_human
    assert "claude-haiku-5-5" in out_human and "outcome=done" in out_human and "frames=" in out_human

    assert cli_main(["debug", "last", "--n", "10", "--json", "--debug-dir", str(dbg_root)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["session"] == out_path and payload["total_events"] == len(events)
    assert any(e["type"] == "turn" and e["outcome"] == "done" for e in payload["entries"])

    # Add an older session and test `popoff debug clean`
    old = dbg_root / "20261214-000000-1111"
    old.mkdir()
    (old / "events.jsonl").write_text("{}\n")
    os.utime(old, (1_700_000_000, 1_700_000_000))
    assert cli_main(["debug", "clean", "--debug-dir", str(dbg_root)]) == 0
    clean_out = capsys.readouterr().out
    assert "removed 1 session(s)" in clean_out
    assert not old.exists() and (dbg_root / "20261215-010203-9999").is_dir()


# ── DesktopEngine Tier 1 + Tier 2 zero-extra-capture recording ──

def test_engine_records_tier1_top5_and_tier2_zero_extra_capture(tmp_path: Path) -> None:
    dbg_root = tmp_path / "debug"
    rec = FlightRecorder(dbg_root, session_name="engine-test")
    tier2_frame = _make_frame(320, 240, crop=GRect(10, 20, 640, 480))
    capture_calls = 0

    class _FakeCapture:
        async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
            nonlocal capture_calls
            capture_calls += 1
            return tier2_frame

        def capture_sync(self, rect: GRect, max_side: int = 1280) -> Frame:
            nonlocal capture_calls
            capture_calls += 1
            return tier2_frame

    class _FakeReader:
        def read(self, client: Client, wake: bool = True) -> Any:
            cands = [
                Candidate(1, "push button", "Cancel", GRect(20, 40, 80, 30), actions=("click",)),
                Candidate(2, "push button", "Launch", GRect(120, 40, 80, 30), actions=("click",)),
            ]
            return type("RR", (), {
                "candidates": cands, "screen_hash": "hash-before", "walk_ms": 5.0,
                "wake_rounds": 0, "total_nodes": 12, "geom_ok": True,
            })()

        def node(self, cid: int) -> None:
            return None

    class _FakeDecider:
        spec = type("S", (), {"id": "gemini-decision-1", "max_choices": 64})()

        def choose(self, instr: str, cands: list[Candidate], rect: GRect, cls: str) -> Choice:
            return Choice(None, 0.85, [("NONE", 0.85), ("2", 0.10), ("1", 0.05)], Usage("gemini-decision-1", 100, 1, 0, 0.0001))

    class _FakeGrounder:
        spec = type("S", (), {"id": "claude-haiku-5-5", "max_side": 1024})()

        def locate(self, text: str, frame: Frame) -> Grounding:
            return Grounding(True, GPoint(330, 260), GRect(290, 240, 80, 40), "Purple Launch", 0.96,
                             Usage("claude-haiku-5-5", 500, 30, 0, 0.0005), '{"found":true}')

    e = DesktopEngine.__new__(DesktopEngine)
    e.session = Session(env={"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False, label="test")
    e.bus = EventBus()
    e.epoch = EpochClock()
    e.recorder = rec
    e.prefer_semantic = True
    e.decision_cap = 150
    e.state = "idle"
    e._last_obs = None
    e._text_field = None
    e.tier0 = type("T0", (), {"match": lambda self, t, ep: None})()
    e.reader = _FakeReader()  # type: ignore[assignment]
    e.capture = _FakeCapture()  # type: ignore[assignment]
    e.decider = _FakeDecider()  # type: ignore[assignment]
    e.grounder = _FakeGrounder()  # type: ignore[assignment]
    client = Client("0x1", 123, "demo", "Demo App", GRect(10, 20, 640, 480), "1", 0, False, 0)
    e.ipc = type("IPC", (), {"active_client": lambda self: client})()  # type: ignore[assignment]

    async def go() -> None:
        tid = rec.next_turn()
        res = await e.step(Intent("click Purple Launch", e.epoch.current), mode="highlight", tier0=False)
        assert res.ok and res.tier == "tier2"
        rec.clear_turn(tid)
        rec.flush(timeout=2.0)

    try:
        asyncio.run(go())
    finally:
        rec.close()

    # Zero extra capture for Tier 2 vision: exactly 1 capture call total!
    assert capture_calls == 1
    events = load_events(dbg_root / "engine-test")
    decide = next(ev for ev in events if ev["kind"] == "engine.decide")
    assert decide["data"]["top5"][0]["id"] == "NONE" and len(decide["data"]["top5"]) == 3
    ground = next(ev for ev in events if ev["kind"] == "engine.ground")
    assert ground["data"]["found"] is True and ground["data"]["point"] == [330, 260]
    assert ground["data"]["frame"] and ground["data"]["annotated_frame"]
    frames_dir = dbg_root / "engine-test" / "frames"
    assert (frames_dir / ground["data"]["frame"]).read_bytes() == tier2_frame.jpeg
    assert (frames_dir / ground["data"]["annotated_frame"]).is_file()

    # Timeline summary includes both Tier 2 target and frame names
    entries = summarize_timeline(events, n=10)
    assert len(entries) == 1 and entries[0]["type"] == "turn"
    assert ground["data"]["annotated_frame"] in entries[0]["frames"]


def test_brain_error_records_full_traceback_and_shows_in_debug_last(tmp_path: Path, capsys: Any) -> None:
    dbg_root = tmp_path / "debug"
    rec = FlightRecorder(dbg_root, session_name="err-test")

    class _ExplodingTransport:
        def post_json(self, *args: Any, **kw: Any) -> Any:
            raise RuntimeError("boom with sk-ant-SECRETLEAK1234567890abcdef")

    async def go() -> None:
        bus = EventBus()
        desk = FakeDesk()
        brain = VoiceBrain(
            desk,
            BrainLLM(Keys(), _ExplodingTransport()),  # type: ignore[arg-type]
            bus,
            SpendMeter(1.0),
            recorder=rec,
        )
        brain.hear("click submit")
        await brain.drain()
        rec.flush(timeout=2.0)

    try:
        asyncio.run(go())
    finally:
        rec.close()

    events = load_events(dbg_root / "err-test")
    err_ev = next(e for e in events if e["kind"] == "brain.error")
    assert "Traceback (most recent call last):" in err_ev["data"]["traceback"]
    assert "sk-ant-SECRETLEAK1234567890abcdef" not in err_ev["data"]["traceback"]
    assert "[REDACTED]" in err_ev["data"]["error"]

    capsys.readouterr()
    assert cli_main(["debug", "last", "--n", "5", "--debug-dir", str(dbg_root)]) == 0
    out = capsys.readouterr().out
    assert "ERROR:" in out and "boom with [REDACTED]" in out


def test_debug_clean_max_mb_and_all(tmp_path: Path) -> None:
    root = tmp_path / "debug"
    root.mkdir()
    for i in range(3):
        s = root / f"2026121{i}-000000-{i}"
        s.mkdir()
        (s / "events.jsonl").write_bytes(b"a" * (300 * 1024))
        os.utime(s, (1_700_000_000 + i * 100, 1_700_000_000 + i * 100))
    os.symlink("20261212-000000-2", root / "latest")

    # --max-mb 0.4 keeps latest (~300 KB) and removes the two older ones
    rep = clean_sessions(root, max_mb=0.4)
    assert len(rep.removed_sessions) == 2 and (root / "20261212-000000-2").is_dir()
    assert latest_session(root) == (root / "20261212-000000-2").resolve()

    # --all removes everything including latest and cleans dangling symlink
    rep2 = clean_sessions(root, remove_all=True)
    assert len(rep2.removed_sessions) == 1
    assert latest_session(root) is None
    assert not (root / "latest").is_symlink()


def test_clean_keep_zero_without_all_protects_latest_session(tmp_path: Path) -> None:
    root = tmp_path / "debug"
    root.mkdir()
    for i in range(2):
        s = root / f"2026121{i}-000000-{i}"
        s.mkdir()
        (s / "events.jsonl").write_text("{}\n")
        os.utime(s, (1_700_000_000 + i * 100, 1_700_000_000 + i * 100))
    os.symlink("20261211-000000-1", root / "latest")

    rep = clean_sessions(root, keep_count=0, remove_all=False)
    assert rep.removed_sessions == ["20261210-000000-0"]
    assert (root / "20261211-000000-1").is_dir()


def test_writer_survives_lone_surrogate_bad_object_and_transient_io_error(tmp_path: Path, monkeypatch: Any) -> None:
    import popoff.debug.recorder as rec_mod

    class _ExplodingStr:
        def __str__(self) -> str:
            raise RuntimeError("unserializable boom")

    # 1) Lone surrogate + unserializable object must never kill the writer thread or stall flush()
    root = tmp_path / "debug1"
    rec = FlightRecorder(root, session_name="surrogate-test")
    try:
        rec.record("bad.surrogate", text="bad \udcff surrogate")
        rec.log_stderr("stderr \udcff surrogate")
        rec.record("bad.object", payload=_ExplodingStr())
        rec.record("after.ok", ok=True)
        t0 = time.monotonic()
        assert rec.flush(timeout=1.5) is True
        assert (time.monotonic() - t0) < 1.0
        assert rec._writer is not None and rec._writer.is_alive()
        assert rec.stats.write_errors >= 1
    finally:
        rec.close()

    events = load_events(root / "surrogate-test")
    kinds = [e["kind"] for e in events]
    assert "bad.surrogate" in kinds and "daemon.stderr" in kinds and "after.ok" in kinds
    assert (root / "surrogate-test" / "daemon.log").read_text().strip()

    # 2) Forced transient I/O failure on writelines() must be counted and skipped without killing the writer
    root2 = tmp_path / "debug2"
    orig_open = rec_mod._open_0600
    fail_once = {"armed": True}

    class _FlakyWriter:
        def __init__(self, real: Any) -> None:
            self._real = real

        def writelines(self, lines: list[str]) -> None:
            if fail_once["armed"]:
                fail_once["armed"] = False
                raise OSError("transient disk error")
            self._real.writelines(lines)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._real, name)

    def _patched_open(path: Path, mode: str = "a") -> Any:
        f = orig_open(path, mode)
        if path.name == "events.jsonl" and "a" in mode:
            return _FlakyWriter(f)
        return f

    monkeypatch.setattr(rec_mod, "_open_0600", _patched_open)
    rec2 = FlightRecorder(root2, session_name="io-err-test")
    try:
        rec2.record("first.fails", n=1)
        assert rec2.flush(timeout=1.5) is True
        assert rec2._writer is not None and rec2._writer.is_alive()
        assert rec2.stats.write_errors >= 1

        rec2.record("second.succeeds", n=2)
        assert rec2.flush(timeout=1.5) is True
        assert rec2._writer is not None and rec2._writer.is_alive()
    finally:
        rec2.close()

    events2 = load_events(root2 / "io-err-test")
    assert [e["kind"] for e in events2] == ["second.succeeds"]


