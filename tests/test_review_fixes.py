"""Regression tests for the five High findings of the independent review (2026-12-14)."""
import asyncio
import os
import stat
import threading
import time
from pathlib import Path

import pytest

from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.clipboard import Clipboard
from popoff.actuate.takeover import TakeoverWatch
from popoff.bench import bakeoff
from popoff.bench.corpus import Snapshot
from popoff.bench.tasks import VisionTask
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Click, FastPath, Frame, GPoint, GRect, Intent
from popoff.hypr.events import HyprEvent
from popoff.models.creds import Secret
from popoff.tier0.router import Tier0Router

from .conftest import WIN, FakeHypr

NESTED = Session({"XDG_RUNTIME_DIR": "/tmp/pp-test", "HYPRLAND_INSTANCE_SIGNATURE": "nested",
                  "PATH": os.environ["PATH"]}, False, "nested")


def engine(hypr: FakeHypr) -> DesktopEngine:
    """The real DesktopEngine control flow over fakes at the compositor boundary only."""
    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = NESTED, hypr, EventBus(), EpochClock()
    e.actuator = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(NESTED, hypr)  # type: ignore[arg-type]
    e.decider = e.grounder = None
    e.state, e._last_obs, e._text_field = "idle", None, None
    return e


# ── 1. paused means nothing runs, Tier 0 included, and the paused state survives ──
def test_tier0_does_not_run_after_panic(hypr: FakeHypr) -> None:
    e = engine(hypr)
    e.panic()
    res = asyncio.run(e.step(Intent("switch to workspace 2", e.epoch.current)))
    e.watch.close()
    assert not getattr(hypr, "dispatched", []) and not res.ok
    assert e.state == "paused_by_human"


def test_paused_click_keeps_paused_state(hypr: FakeHypr) -> None:
    e = engine(hypr)
    e.pause()
    with pytest.raises(RuntimeError):
        asyncio.run(e.act(Click(GPoint(5300, 800), e.epoch.current)))
    e.watch.close()
    assert e.state == "paused_by_human" and e.actuator.paused


# ── 2. wl-copy forks a daemon that keeps stderr open: restore / Tier 0 copy must not wait on it ──
@pytest.fixture
def forking_wl_copy(tmp_path: Path) -> Session:
    exe = tmp_path / "wl-copy"
    exe.write_text("#!/bin/sh\ncat >/dev/null\n( sleep 5 ) &\nexit 0\n")  # like wl-clipboard 2.3: child keeps stderr
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return Session({**NESTED.env, "PATH": f"{tmp_path}:{os.environ['PATH']}"}, False, "nested")


def test_clipboard_restore_returns_promptly(forking_wl_copy: Session) -> None:
    t = time.monotonic()
    Clipboard(forking_wl_copy).restore(("text/plain", b"what the user had copied"))
    assert time.monotonic() - t < 1.0


def test_tier0_copy_returns_promptly(forking_wl_copy: Session) -> None:
    r = Tier0Router(forking_wl_copy, None)  # type: ignore[arg-type]
    t = time.monotonic()
    res = r.run(FastPath("copy_text", {"text": "hello"}, 0))
    assert res.ok and time.monotonic() - t < 1.0


# ── 3. PopOff's own focus/workspace changes are not a human takeover ──
def test_own_workspace_switch_is_not_takeover(hypr: FakeHypr) -> None:
    e = engine(hypr)
    # Hyprland reports the focus change on socket2 while the dispatch is in flight; last_emit_t is 0 (first step)
    hypr.on_dispatch = lambda arg: (time.sleep(0.02), e.watch._on_event(HyprEvent("activewindowv2", "x",
                                                                                    time.monotonic())))
    res = asyncio.run(e.act(FastPath("workspace", {"id": 2}, e.epoch.current)))
    time.sleep(0.03)
    e.watch.close()
    assert res == "workspace 2" and e.state == "idle" and not e.actuator.paused


def test_human_move_still_detected_without_expected_transition(hypr: FakeHypr) -> None:
    e = engine(hypr)
    e.watch.arm()
    hypr.human_moves_to(GPoint(hypr.cursor().x + 60, hypr.cursor().y))
    t = time.monotonic()
    while not e.actuator.paused and time.monotonic() - t < 1:
        time.sleep(0.002)
    e.watch.close()
    assert e.state == "paused_by_human"


# ── 4. bake-off: billed-but-unusable replies count against the cap; the key leak check sees lazily loaded keys ──
class FakeKeys:
    def __init__(self) -> None:
        self.calls = 0

    def get(self, provider: str) -> Secret:
        return Secret("sk-ant-FAKE-REGRESSION-KEY-0123456789", "fake")


class FakeTransport:
    reply = ""

    def __init__(self, **kw: object) -> None:
        pass

    def warm(self, url: str, headers: dict) -> float:
        return 0.0

    def post_json(self, url: str, headers: dict, payload: dict) -> tuple[dict, float, float]:
        return ({"content": [{"type": "text", "text": FakeTransport.reply}],
                 "usage": {"input_tokens": 1500, "output_tokens": 40}}, 300.0, 300.0)

    def close(self) -> None:
        pass


@pytest.fixture
def fake_bakeoff(monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setattr(bakeoff, "KeyStore", FakeKeys)
    monkeypatch.setattr(bakeoff, "Transport", FakeTransport)
    monkeypatch.setattr(bakeoff, "DECISION_TASKS", [])
    monkeypatch.setattr(bakeoff, "VISION_TASKS", [VisionTask("t", "s", "press 7", img_rect=(0, 0, 5, 5))])
    frame = Frame(b"\xff\xd8", GRect(0, 0, 10, 10), 10, 10)
    return {"s": Snapshot("s", {"rect": [0, 0, 10, 10]}, [], frame, 0, 0.0, "", {})}


def test_malformed_billed_reply_is_charged(fake_bakeoff: dict, tmp_path: Path) -> None:
    FakeTransport.reply = "I think it is the seven button"
    rows = bakeoff.run(fake_bakeoff, tmp_path, models=["claude-haiku-5-5"], reps=1, warmups=0, log=lambda m: None)
    assert rows[0].error and rows[0].usd > 0


def test_lazily_loaded_key_in_a_row_aborts_the_run(fake_bakeoff: dict, tmp_path: Path) -> None:
    FakeTransport.reply = '{"found": true, "label": "sk-ant-FAKE-REGRESSION-KEY-0123456789", "box": [0, 0, 5, 5]}'
    with pytest.raises(RuntimeError, match="secret material"):
        bakeoff.run(fake_bakeoff, tmp_path, models=["claude-haiku-5-5"], reps=1, warmups=0, log=lambda m: None)
    assert "FAKE-REGRESSION" not in (tmp_path / "raw.jsonl").read_text()


# ── 5. a closing subscriber loop or a failing takeover handler must not break takeover handling ──
class ClosingLoop:
    """A subscriber loop that closes between publish's checks and its call (the race)."""

    def is_closed(self) -> bool:
        return False

    def call_soon_threadsafe(self, *a: object) -> None:
        raise RuntimeError("Event loop is closed")


def test_publish_survives_a_closed_subscriber_loop() -> None:
    bus = EventBus()
    bus._subs[asyncio.Queue()] = ClosingLoop()  # type: ignore[assignment]  # iterated first
    got: list = []
    raised: list = []

    def publisher() -> None:  # e.g. the takeover watcher thread
        try:
            bus.emit("takeover", reason="x")
        except Exception as e:  # noqa: BLE001
            raised.append(e)

    async def live() -> None:
        q = bus.subscribe()
        threading.Thread(target=publisher).start()
        got.append(await asyncio.wait_for(q.get(), 1.0))
    try:
        asyncio.run(live())
    except asyncio.TimeoutError:
        pass
    assert not raised and got and got[0].kind == "takeover"
    assert len(bus._subs) == 1  # the dead subscriber was dropped


def test_watch_thread_survives_a_failing_handler(hypr: FakeHypr) -> None:
    calls: list[str] = []

    def handler(reason: str) -> None:
        calls.append(reason)
        if len(calls) == 1:
            raise RuntimeError("Event loop is closed")

    a = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, EpochClock())  # type: ignore[arg-type]
    w = TakeoverWatch(hypr, a, handler, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    for _ in range(2):
        w.arm()
        hypr.human_moves_to(GPoint(hypr.cursor().x + 60, hypr.cursor().y))
        t = time.monotonic()
        n = len(calls)
        while len(calls) == n and time.monotonic() - t < 1:
            time.sleep(0.002)
    w.close()
    assert len(calls) == 2


def test_brain_click_target_never_routes_through_tier0(hypr: FakeHypr) -> None:
    """A voice-brain click whose target text happens to match a Tier-0 phrase must not fast-path past the gate."""
    e = engine(hypr)
    gated: list[str] = []

    async def gate(res) -> bool:  # noqa: ANN001
        gated.append(res.tier)
        return False

    from types import SimpleNamespace
    e.reader = SimpleNamespace(read=lambda c, wake=True: SimpleNamespace(  # an empty accessibility tree
        candidates=[], walk_ms=0.0, wake_rounds=0, screen_hash="", total_nodes=0, geom_ok=True))
    e.decision_cap = 40
    res = asyncio.run(e.step(Intent("switch to workspace 2", e.epoch.current), gate=gate, tier0=False))
    e.watch.close()
    assert not getattr(hypr, "dispatched", [])
    assert getattr(res, "tier", "") != "tier0"
    e2 = engine(hypr)
    with_tier0 = asyncio.run(e2.step(Intent("switch to workspace 2", e2.epoch.current), mode="highlight"))
    e2.watch.close()
    assert with_tier0.tier == "tier0"  # the same text does hit Tier 0 when the caller allows it
