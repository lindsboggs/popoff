"""Regressions for Group 2 fixes and visual pre-warm removal.

All tests run strictly in-memory / against private temp dirs and pipes — never touching the host desktop,
Chrome, audio, or daemon.
"""
from __future__ import annotations

import asyncio
import dataclasses
import os
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.a11y.reader import A11yReader, ReadResult, ScreenText
from popoff.actuate.actuator import Actuator, GuardFailed
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.clipboard import Clipboard
from popoff.actuate.takeover import EvdevKeyboardWatcher, TakeoverWatch
from popoff.brain.brain import EngineDesk, Perception, VoiceBrain
from popoff.brain.llm import HAIKU, BrainLLM
from popoff.brain.spend import SpendMeter
from popoff.capture.redact import FrameRedactor, PrivacyPolicy
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Candidate, Click, Client, FastPath, Frame, GPoint, GRect, Intent, Usage
from popoff.core.verify import layout_snapshot
from popoff.debug import FlightRecorder, load_events
from popoff.hud.model import HudModel
from popoff.hypr.geometry import Layout
from popoff.hypr.ipc import _client as parse_hypr_client
from popoff.models.deciders import Choice
from popoff.models.grounders import Grounding
from popoff.models.http import ProviderError
from popoff.tier0.chrome import ChromeTab
from popoff.tier0.router import Tier0Router
from popoff.voice.audio import MicCapture, MicDiedError, PcmSource
from popoff.voice.gate import LoudnessGate
from popoff.voice.pipeline import VoicePipeline
from popoff.voice.stt import CHUNK_BYTES, GeminiLiveStt, Utterance

from .conftest import FakeHypr
from .test_brain import FakeDesk, FakeTransport, Keys, plan, step
from .test_voice import FakeStt, FakeWS, tone


# ── 1. G2.1: Privacy (AT-SPI, flight-recorder candidates_summary, FrameRedactor fail-closed) ──

def test_privacy_a11y_reader_skips_private_windows() -> None:
    pol = PrivacyPolicy.load(Path("/nonexistent/privacy.json"), env={})
    reader = A11yReader.__new__(A11yReader)
    reader._lock = __import__("threading").Lock()
    reader._refs = {0: object()}
    reader._read_gen = 5
    reader._zero_cache = {}
    reader._zero_strikes = {}
    reader.zero_cache_ttl_s = 0.0
    reader._is_private = pol.is_private
    reader._apps_for = lambda _c: (_ for _ in ()).throw(AssertionError("must never touch AT-SPI on private window"))

    priv = Client("0x1p", 42, "1Password", "All Items", GRect(0, 0, 800, 600), "1", 0, False, 0)
    rr = reader._read(priv, wake=True)
    assert rr.candidates == [] and rr.total_nodes == 0 and reader._refs == {}
    st = reader._read_text(priv, 4000)
    assert st.items == [] and st.chars == 0


def test_privacy_observe_and_perceive_never_leak_private_window_plaintext(tmp_path: Path, layout: Layout) -> None:
    priv = Client("0x1p", 42, "1Password", "Vault", GRect(100, 700, 800, 500), "21", 0, False, 0)
    norm = Client("0xok", 43, "google-chrome", "Docs", GRect(100, 700, 800, 500), "21", 0, False, 1)
    hypr = FakeHypr(layout, [priv, norm])
    pol = PrivacyPolicy.load(tmp_path / "none.json", env={})
    redactor = FrameRedactor(hypr, policy=pol)

    read_calls: list[str] = []
    text_calls: list[str] = []

    class _FakeReader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True, *, commit_if: Any = None) -> ReadResult:
            read_calls.append(client.address)
            return ReadResult([Candidate(1, "text", "MyMasterSecret99", GRect(110, 710, 100, 30))], 5, "h", 1.0, 0)

        def read_text(self, client: Client, max_chars: int = 6000) -> ScreenText:
            text_calls.append(client.address)
            return ScreenText([("paragraph", f"Secret body of {client.cls}")], 20, False, 1.0, 2)

    rec = FlightRecorder(tmp_path / "dbg", session_name="priv")
    e = DesktopEngine.__new__(DesktopEngine)
    e.session = Session(env={"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False, label="test")
    e.ipc = hypr  # type: ignore[assignment]
    e.bus, e.epoch, e.recorder, e.redactor = EventBus(), EpochClock(), rec, redactor
    e.reader = _FakeReader()  # type: ignore[assignment]
    e.decider = None
    e.grounder = None
    e.warm = None
    e.decision_cap = 100
    e.state = "idle"
    e._last_obs = None

    async def go() -> None:
        obs = await e.observe(priv, instruction="click secret")
        assert obs.candidates == [] and obs.all_candidates == []
        assert read_calls == []
        assert e._content_sig(priv, use_a11y=True) == ""
        assert read_calls == []

        desk = EngineDesk(e)
        from popoff.brain.perceive import ScreenNeed
        p = await desk.perceive(ScreenNeed(ui=True, text=True, fresh=True))
        assert p.ui == [] and p.text == ""
        assert read_calls == [] and text_calls == []

        # Normal window still reads cleanly.
        hypr._clients = [norm]
        p_ok = await desk.perceive(ScreenNeed(ui=True, text=True, fresh=True))
        assert p_ok.ui and "Secret body of google-chrome" in p_ok.text
        assert read_calls == [norm.address] and text_calls == [norm.address]
        rec.flush(timeout=2.0)

    try:
        asyncio.run(go())
    finally:
        rec.close()

    obs_evs = [ev for ev in load_events(tmp_path / "dbg" / "priv") if ev["kind"] == "engine.observe"]
    assert len(obs_evs) == 1
    assert obs_evs[0]["data"]["candidates_summary"] == []
    assert "MyMasterSecret99" not in (tmp_path / "dbg" / "priv" / "events.jsonl").read_text()


def test_frame_redactor_fails_closed_on_ipc_clients_error(tmp_path: Path, layout: Layout) -> None:
    class _BrokenIPC:
        def clients(self) -> list[Client]:
            raise RuntimeError("hyprland ipc socket reset")

        def monitors(self) -> list[Any]:
            return list(layout.monitors)

    crop = GRect(0, 600, 1200, 800)
    red = FrameRedactor(_BrokenIPC(), policy=PrivacyPolicy.load(tmp_path / "none.json", env={}))
    assert red.visible_private_rects(crop, layout) == [crop]
    assert red.last_redacted_rects == [crop]


# ── 3. G2.2: Multi-round repeatable steps ──

def test_multi_round_repeatable_steps_continue_while_no_change_loops_stop() -> None:
    async def go() -> None:
        # 1) Legitimate repeated scroll across 3 rounds (each changes screen) runs all 3 rounds!
        sc = plan(step("scroll", amount=-5), done=False)
        done = plan(done=True)
        desk = FakeDesk()
        bus = EventBus()
        t = FakeTransport([sc, sc, sc, done])
        b = VoiceBrain(desk, BrainLLM(Keys(), t), bus, SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        await b.hear("scroll down until you find the pricing section")  # type: ignore[misc]
        assert desk.calls == [("scroll", -5), ("scroll", -5), ("scroll", -5)]
        assert b.metrics[-1].outcome == "done"

        # 2) Repeating a step that produces no_change is still caught by seen_stuck!
        desk2 = FakeDesk()
        from popoff.brain.brain import Outcome
        desk2.scroll = lambda amt, ep, target="", bill=None: asyncio.sleep(0, result=Outcome(True, "ok", settle="no_change"))  # type: ignore[method-assign]
        t2 = FakeTransport([sc, sc, sc, sc])
        b2 = VoiceBrain(desk2, BrainLLM(Keys(), t2), EventBus(), SpendMeter(2.0), fast_lane=False)  # type: ignore[arg-type]
        await b2.hear("scroll down")  # type: ignore[misc]
        assert b2.metrics[-1].outcome in ("stuck", "failed")
    asyncio.run(go())


# ── 4. G2.3: Mic & STT resilience ──

def test_mic_capture_unexpected_exit_raises_and_voice_pipeline_recovers_then_surfaces(tmp_path: Path) -> None:
    async def go() -> None:
        # 1) Real MicCapture raises MicDiedError when subprocess dies unexpectedly (without stop())
        mc = MicCapture(env={"PATH": os.environ.get("PATH", "/usr/bin")}, frame_bytes=640)
        mc.argv = lambda: [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'\\x00'*640); sys.stdout.buffer.flush(); sys.exit(2)"]  # type: ignore[method-assign]
        await mc.start()
        got: list[bytes] = []
        with pytest.raises(MicDiedError):
            async for f in mc.frames():
                got.append(f)
        assert len(got) == 1 and not mc.running

        # 2) VoicePipeline clears open_utts, retries transient mic death, and calls on_source_error when exhausted
        class _DyingSource:
            def __init__(self, die_times: int) -> None:
                self.die_times = die_times
                self.starts = 0
                self.running = False

            async def start(self) -> None:
                self.starts += 1
                self.running = True

            async def stop(self) -> None:
                self.running = False

            async def frames(self) -> Any:
                if self.starts <= self.die_times:
                    self.running = False
                    raise MicDiedError("pw-record exited unexpectedly (code=1)")
                yield b"\x00" * 640
                self.running = False

        # Transient death (1st dies, 2nd succeeds) -> drops only actively recording utterance & recovers cleanly
        stt1 = FakeStt()
        errs1: list[str] = []
        src1 = _DyingSource(die_times=1)
        vp1 = VoicePipeline(src1, LoudnessGate(), stt1, on_source_error=errs1.append, max_restarts=2, restart_delay_s=0.01)  # type: ignore[arg-type]
        vp1.open_utts.add(99)
        vp1._cur_utt_id = 99
        await vp1.unmute()
        assert vp1._task is not None
        await vp1._task
        assert src1.starts == 2 and errs1 == [] and vp1.open_utts == set()

        # Persistent death -> exhausts retries, clears open_utts, calls on_source_error -> Daemon mutes!
        from .test_daemon_hud import make_daemon
        d, eng, _, _, _ = make_daemon(tmp_path, [])
        src2 = _DyingSource(die_times=10)
        vp2 = VoicePipeline(src2, LoudnessGate(), FakeStt(), on_source_error=d._mic_error, max_restarts=1, restart_delay_s=0.01)  # type: ignore[arg-type]
        d.voice = vp2
        await d.start(start_unmuted=True)
        try:
            vp2.open_utts.add(77)
            await asyncio.sleep(0.15)
            assert d.muted is True
            assert eng.state == "muted"
            assert vp2.open_utts == set()
            assert any("Microphone stopped" in e.data.get("text", "") for e in eng.bus.history if e.kind == "say")
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_stt_replay_clears_finals_timeout_closes_socket_and_grace_task_tracked() -> None:
    async def go() -> None:
        # 1) Replay clears partial/final text accumulated before the drop (zero word duplication!)
        sockets: list[FakeWS] = []

        async def drop_after_partial(ws: FakeWS, m: dict[str, Any]) -> None:
            if "setup" in m:
                ws.push({"setupComplete": {}})
            elif "audio" in (m.get("realtimeInput") or {}) and len(ws.sent) == 3:
                ws.push({"serverContent": {"inputTranscription": {"text": "open"}}})
                ws.push({"serverContent": {"interimInputTranscription": {"text": "chro"}}})
                await asyncio.sleep(0.01)
                ws.push(None)  # drop mid-utterance

        async def clean_server(ws: FakeWS, m: dict[str, Any]) -> None:
            if "setup" in m:
                ws.push({"setupComplete": {}})
            elif "activityEnd" in (m.get("realtimeInput") or {}):
                ws.push({"serverContent": {"inputTranscription": {"text": "open Chrome"}, "generationComplete": True}})

        async def connect_replay(url: str, headers: dict[str, str]) -> FakeWS:
            sockets.append(FakeWS(drop_after_partial if not sockets else clean_server))
            return sockets[-1]

        stt = GeminiLiveStt(Keys(), connect=connect_replay)  # type: ignore[arg-type]
        finals: list[Utterance] = []
        stt.on_final = finals.append
        stt.begin()
        pcm = tone(500, -20.0)
        for i in range(0, len(pcm), CHUNK_BYTES):
            stt.send(pcm[i:i + CHUNK_BYTES])
            await asyncio.sleep(0.01)
        stt.end()
        for _ in range(200):
            if finals:
                break
            await asyncio.sleep(0.01)
        assert len(sockets) == 2
        assert [u.text for u in finals] == ["open Chrome"]
        await stt.close()

        # 2) Timeout closes the timed-out socket so late u1 messages cannot hijack u2!
        sockets2: list[FakeWS] = []

        async def hanging_first(ws: FakeWS, m: dict[str, Any]) -> None:
            if "setup" in m:
                ws.push({"setupComplete": {}})
            # Never answers generationComplete for u1!

        async def connect_timeout(url: str, headers: dict[str, str]) -> FakeWS:
            sockets2.append(FakeWS(hanging_first if not sockets2 else clean_server))
            return sockets2[-1]

        stt2 = GeminiLiveStt(Keys(), connect=connect_timeout, final_timeout_s=0.1)  # type: ignore[arg-type]
        finals2: list[Utterance] = []
        stt2.on_final = finals2.append
        stt2.begin()
        stt2.send(tone(200, -20.0))
        stt2.end()
        # Start u2 before u1 resolves -> _wait_turn_free times out u1 and MUST close socket 0!
        stt2.begin()
        stt2.send(tone(200, -20.0))
        stt2.end()
        for _ in range(200):
            if len(finals2) >= 2:
                break
            await asyncio.sleep(0.01)
        assert len(finals2) == 2
        assert finals2[0].error == "final transcript timed out"
        assert len(sockets2) == 2  # u2 ran on a brand new socket
        # Pushing a late message onto socket 0 cannot affect anything
        sockets2[0].push({"serverContent": {"inputTranscription": {"text": "STALE U1"}}})
        assert finals2[1].text == "open Chrome" and not finals2[1].error

        # 3) _grace task is strongly referenced in _bg_tasks and cancelled cleanly on abort()
        u3 = Utterance(99)
        u3.end_sent = True
        u3.server_start = 0.0
        s_dummy = SimpleNamespace(draining=False)
        u3.sess = s_dummy  # type: ignore[assignment]
        stt2._pending.append(u3)
        stt2._activity(s_dummy, {"type": "ACTIVITY_END", "audioOffset": "1.0s"})  # type: ignore[arg-type]
        assert len(stt2._bg_tasks) == 1
        t_grace = next(iter(stt2._bg_tasks))
        stt2.abort()
        await asyncio.sleep(0.01)
        assert t_grace.cancelled() and len(stt2._bg_tasks) == 0
        await stt2.close()
    asyncio.run(go())


def test_errored_stt_partial_never_executes_as_command_but_stop_word_still_interrupts(tmp_path: Path) -> None:
    from .test_daemon_hud import make_daemon

    async def go() -> None:
        # 1) Errored utterance with truncated partial text is NEVER executed as a command
        d, eng, desk, _, _ = make_daemon(tmp_path, [plan(step("click", target="Delete"))])
        await d.start(start_unmuted=True)
        try:
            u = Utterance(11)
            u.interim = "delete all"
            u.error = "final transcript timed out"
            d.voice._final(u)
            await asyncio.sleep(0.05)
            assert desk.calls == []
            assert any("speech service error" in e.data.get("text", "") for e in eng.bus.history if e.kind == "say")
        finally:
            await d.shutdown()

        # 2) Errored utterance whose text IS a stop word still triggers on_interrupt while active
        stt = FakeStt()
        interrupts: list[str] = []
        finals: list[Utterance] = []
        vp = VoicePipeline(PcmSource(b""), LoudnessGate(), stt, on_final=finals.append,  # type: ignore[arg-type]
                           on_interrupt=lambda w, _u: interrupts.append(w), is_active=lambda: True)
        u_stop = Utterance(12)
        u_stop.interim = "stop"
        u_stop.error = "final transcript timed out"
        vp._final(u_stop)
        assert interrupts == ["stop"] and finals == []
    asyncio.run(go())


# ── 5. G2.4 + trimmed G2.5: A11y _activate, Actuator move_to, open_path, evdev, _classify_frames, _switch_tab, toggles, Clipboard ──

def test_a11y_activate_raises_lookup_error_and_step_never_uses_it_for_a_click(tmp_path: Path, layout: Layout) -> None:
    reader = A11yReader.__new__(A11yReader)
    reader._lock = __import__("threading").Lock()
    reader._read_gen = 3

    class _FalseAction:
        def get_action_iface(self) -> Any:
            return SimpleNamespace(get_n_actions=lambda: 1, get_action_name=lambda _i: "click", do_action=lambda _i: False)

    class _BoomAction:
        def get_action_iface(self) -> Any:
            raise RuntimeError("GError: D-Bus timeout")

    reader._refs = {1: _FalseAction(), 2: _BoomAction()}
    with pytest.raises(LookupError):
        reader._activate(1, "", expected_gen=3)
    with pytest.raises(LookupError):
        reader._activate(2, "", expected_gen=3)

    # End-to-end DesktopEngine.step(): AT-SPI is a read-only map, a click is a real pointer click at the rect
    # (the widget's Activate hook is never invoked, even though it advertises a "click" action)
    win = Client("0xw", 10, "demo", "Demo", GRect(100, 700, 600, 400), "21", 0, False, 0)
    hypr = FakeHypr(layout, [win])
    cand = Candidate(1, "push button", "Save", GRect(200, 800, 80, 30), actions=("click",))
    backend = RecordingBackend(hypr)
    e = DesktopEngine.__new__(DesktopEngine)
    e.session = Session(env={"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False, label="test")
    e.ipc = hypr  # type: ignore[assignment]
    e.bus, e.epoch, e.recorder, e.redactor = EventBus(), EpochClock(), None, None
    e.events = SimpleNamespace(wait_quiet=lambda *a, **k: (0.0, False), since=lambda _t: [], connected=True)  # type: ignore[assignment]
    e.actuator = Actuator(backend, hypr, lambda: layout, e.epoch, readback=False)  # type: ignore[arg-type]
    e.watch = SimpleNamespace(arm=lambda: None, disarm=lambda: None, expect_transition=lambda: None,
                              mark_synthetic=lambda: None, begin_turn=lambda: 1, end_turn=lambda _t=None: None)  # type: ignore[assignment]
    e.tier0 = SimpleNamespace(match=lambda _t, _ep: None)  # type: ignore[assignment]
    e.reader = SimpleNamespace(
        read_gen=3,
        read=lambda c, wake=True, **k: ReadResult([cand], 5, "h", 1.0, 0, read_gen=3),
        activate=lambda *a, **k: (_ for _ in ()).throw(AssertionError("AT-SPI Activate used for a click")),
        node=lambda _cid, expected_gen=None: None,
    )  # type: ignore[assignment]
    e.decider = None
    e.grounder = None
    e.warm = None
    e.prefer_semantic = True
    e.decision_cap = 100
    e.state = "idle"
    e._last_obs = None
    e._text_field = None
    e._text_field_sensitive = False

    res = asyncio.run(e.step(Intent("Save", e.epoch.current), tier0=False, settle_mode="none"))
    assert res.ok and res.tier == "tier1" and res.reason == "click"
    assert isinstance(res.action, Click) and res.action.point == cand.rect.center
    assert any(ev[0] == "button" for ev in backend.log)


def test_actuator_move_to_clamped_readback_does_not_false_trip_takeover(layout: Layout) -> None:
    # L-shaped dead-zone clamp: requesting (100, 100) clamps cursor to (100, 600)
    hypr = FakeHypr(layout, [])
    hypr._cursor = GPoint(500, 800)

    class _ClampingBackend(RecordingBackend):
        def move(self, p: GPoint) -> None:
            hypr._cursor = GPoint(p.x, max(600, p.y))

    epoch = EpochClock()
    act = Actuator(_ClampingBackend(hypr), hypr, lambda: layout, epoch, readback=True)  # type: ignore[arg-type]
    act.last_commanded = GPoint(500, 800)
    tripped: list[str] = []
    watch = TakeoverWatch(hypr, act, tripped.append, poll_ms=1000.0, enable_evdev=False)  # type: ignore[arg-type]
    try:
        with pytest.raises(GuardFailed):
            act.move_to(GPoint(100, 100), epoch.current)
        assert act.last_commanded == GPoint(100, 600)  # tracks actual clamped position, not unreachable (100, 100)
        watch.arm()
        watch.check_now()
        assert tripped == []  # NO false paused_by_human!

        # Backend error before cursor moves restores previous last_commanded
        class _BoomBackend(RecordingBackend):
            def move(self, p: GPoint) -> None:
                raise OSError("uinput gone")

        act2 = Actuator(_BoomBackend(hypr), hypr, lambda: layout, epoch, readback=True)  # type: ignore[arg-type]
        act2.last_commanded = GPoint(500, 800)
        with pytest.raises(OSError):
            act2.move_to(GPoint(900, 900), epoch.current)
        assert act2.last_commanded == GPoint(500, 800)
    finally:
        watch.close()


def test_open_path_calls_watch_expect_launch(tmp_path: Path, layout: Layout) -> None:
    hypr = FakeHypr(layout, [])
    launch_calls = 0

    class _Watch:
        is_active = False
        def arm(self) -> None: pass
        def disarm(self) -> None: pass
        def expect_transition(self) -> None: pass
        def expect_launch(self) -> None:
            nonlocal launch_calls
            launch_calls += 1

    e = DesktopEngine.__new__(DesktopEngine)
    e.session = Session(env={"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False, label="test")
    e.ipc = hypr  # type: ignore[assignment]
    e.bus, e.epoch, e.recorder = EventBus(), EpochClock(), None
    e.actuator = SimpleNamespace(paused=False)  # type: ignore[assignment]
    e.watch = _Watch()  # type: ignore[assignment]
    e.tier0 = SimpleNamespace(run=lambda fp: SimpleNamespace(ok=True, detail="opened", spawned=[]))  # type: ignore[assignment]
    e.warm = None
    e.state = "idle"
    e._text_field = None
    e._text_field_sensitive = False
    asyncio.run(e.act(FastPath("open_path", {"path": "~/Downloads"}, e.epoch.current)))
    assert launch_calls == 2  # armed both pre- and post-run just like launch_app/open_url


def test_evdev_keyboard_watcher_sets_active_false_when_run_exits() -> None:
    r_fd, w_fd = os.pipe()
    w = EvdevKeyboardWatcher(lambda _d, _c: None, devices=[("Test Keyboard", r_fd)])
    try:
        assert w.active is True
        os.close(w_fd)  # simulate keyboard unplug / EOF
        deadline = time.monotonic() + 2.0
        while w.active and time.monotonic() < deadline:
            time.sleep(0.01)
        assert w.active is False
    finally:
        w.close()
        with __import__("contextlib").suppress(OSError):
            os.close(r_fd)


def test_a11y_classify_frames_disambiguates_same_pid_windows_and_excludes_siblings() -> None:
    class _St:
        def __init__(self, s: set[str]) -> None:
            self._s = s
        def contains(self, k: str) -> bool:
            return k in self._s

    class _Frame:
        def __init__(self, role: str, name: str, st: set[str], rect: tuple[int, int, int, int]) -> None:
            self._r, self._n, self._st, self._rect = role, name, _St(st), rect
        def get_role_name(self) -> str:
            return self._r
        def get_name(self) -> str:
            return self._n
        def get_state_set(self) -> _St:
            return self._st
        def get_component_iface(self) -> Any:
            x, y, w, h = self._rect
            return SimpleNamespace(get_extents=lambda _c: SimpleNamespace(x=x, y=y, width=w, height=h))

    class _App:
        def __init__(self, kids: list[_Frame]) -> None:
            self._kids = kids
        def get_child_count(self) -> int:
            return len(self._kids)
        def get_child_at_index(self, i: int) -> _Frame:
            return self._kids[i]

    reader = A11yReader.__new__(A11yReader)
    reader.Atspi = SimpleNamespace(
        StateType=SimpleNamespace(SHOWING="SHOW", VISIBLE="VIS", ACTIVE="ACT"),
        CoordType=SimpleNamespace(WINDOW="W", SCREEN="S"),
    )

    # Case 1: two same-size same-title Chrome windows; win_b is ACTIVE -> picks win_b, win_a NOT in popups!
    win_a = _Frame("frame", "New Tab - Google Chrome", {"SHOW", "VIS"}, (0, 0, 1280, 1440))
    win_b = _Frame("frame", "New Tab - Google Chrome", {"SHOW", "VIS", "ACT"}, (0, 0, 1280, 1440))
    menu = _Frame("frame", "", {"SHOW", "VIS", "ACT"}, (200, 200, 260, 320))
    c_b = Client("0xb", 1, "google-chrome", "New Tab - Google Chrome", GRect(1280, 600, 1280, 1440), "21", 0, False, 0)
    popups, main = reader._classify_frames([_App([win_a, win_b, menu])], c_b)
    assert main == [win_b] and popups == [menu]

    # Case 2: two same-title windows of DIFFERENT sizes; reading inactive win_small (600x800) while win_big is ACTIVE
    win_big = _Frame("frame", "New Tab - Google Chrome", {"SHOW", "VIS", "ACT"}, (0, 0, 1920, 1080))
    win_small = _Frame("frame", "New Tab - Google Chrome", {"SHOW", "VIS"}, (0, 0, 600, 800))
    c_small = Client("0xs", 1, "google-chrome", "New Tab - Google Chrome", GRect(100, 700, 600, 800), "21", 0, False, 1)
    popups2, main2 = reader._classify_frames([_App([win_big, win_small])], c_small)
    assert main2 == [win_small] and popups2 == []  # active sibling win_big is NOT swept into popups!


def test_switch_tab_focuses_destination_chrome_window_when_multiple_exist(tmp_path: Path, layout: Layout) -> None:
    c1 = Client("0xchr1", 10, "google-chrome", "Docs - Google Chrome", GRect(0, 600, 1280, 1440), "21", 0, False, 0)
    c2 = Client("0xchr2", 10, "google-chrome", "Dashboard - Google Chrome", GRect(1280, 600, 1280, 1440), "21", 0, False, 1)
    hypr = FakeHypr(layout, [c1, c2])
    order: list[str] = []

    class _FakeChrome:
        def cached_tabs(self) -> None:
            return None

        def list_tabs(self, use_cache: bool = True) -> tuple[list[ChromeTab], int]:
            return [
                ChromeTab(1, 100, 0, True, "Docs", "https://docs.example"),
                ChromeTab(2, 200, 0, True, "Dashboard", "https://dashboard.example.com"),
                ChromeTab(3, 200, 1, False, "GitHub", "https://github.com"),
            ], 100

        def switch_tab(self, tab_id: int) -> None:
            order.append(f"switch:{tab_id}")

    orig_dispatch = hypr.dispatch
    def _track_dispatch(cmd: str) -> None:
        order.append(f"dispatch:{cmd}")
        orig_dispatch(cmd)
    hypr.dispatch = _track_dispatch  # type: ignore[method-assign]

    sess = Session(env={"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=True, label="test")
    router = Tier0Router(sess, hypr, allow_external=True, chrome=_FakeChrome())  # type: ignore[arg-type]
    r = router.run(FastPath("switch_tab", {"query": "GitHub"}, 0))
    assert r.ok
    # Even while c1 (Chrome window 1) was active and c2's title hadn't updated from "Dashboard" yet,
    # switch_tab runs first and then focuses c2 (0xchr2)!
    assert order[0] == "switch:3"
    assert any("0xchr2" in item for item in order[1:])


def test_window_toggles_check_current_state_before_toggling(tmp_path: Path, layout: Layout) -> None:
    sess = Session(env={"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False, label="test")
    tiled = Client("0xw", 10, "kitty", "~", GRect(0, 600, 800, 600), "21", 0, False, 0,
                   floating=False, fullscreen=False, pinned=False)
    hypr = FakeHypr(layout, [tiled])
    hypr.dispatched = []
    r = Tier0Router(sess, hypr, allow_external=False)  # type: ignore[arg-type]

    # Matchers preserve unfloat / unpin / toggle cleanly
    assert r.match("unfloat this window", 0) == FastPath("window_action", {"action": "unfloat"}, 0)
    assert r.match("toggle float", 0) == FastPath("window_action", {"action": "toggle_float"}, 0)
    assert r.match_os("unpin this window", 0) == FastPath("window_action", {"action": "unpin"}, 0)
    assert r.match_os("pin this window", 0) == FastPath("window_action", {"action": "pin"}, 0)

    # unfloat / unpin on already tiled & unpinned window -> NO toggle dispatched, satisfied=True!
    res_unfloat = r.run(FastPath("window_action", {"action": "unfloat"}, 0))
    res_unpin = r.run(FastPath("window_action", {"action": "unpin"}, 0))
    assert res_unfloat.ok and res_unfloat.expect.get("satisfied") is True
    assert res_unpin.ok and res_unpin.expect.get("satisfied") is True
    assert hypr.dispatched == []

    # Already fullscreen & floating & pinned -> fullscreen / float / pin do NOT invert!
    fs_win = dataclasses.replace(tiled, floating=True, fullscreen=True, pinned=True)
    hypr._clients = [fs_win]
    assert r.run(FastPath("window_action", {"action": "fullscreen"}, 0)).expect.get("satisfied") is True
    assert r.run(FastPath("window_action", {"action": "float"}, 0)).expect.get("satisfied") is True
    assert r.run(FastPath("window_action", {"action": "pin"}, 0)).expect.get("satisfied") is True
    assert hypr.dispatched == []

    # Explicit unpin on pinned window DOES dispatch pin (and does not re-float)
    assert r.run(FastPath("window_action", {"action": "unpin"}, 0)).ok
    assert hypr.dispatched == ['hl.dsp.window.pin({ window = "address:0xw" })']


def test_clipboard_snapshot_caps_size_and_handles_timeout_gracefully(tmp_path: Path) -> None:
    def _make_clip(name: str, mime: str, body_cmd: str, *, max_bytes: int = 1024, timeout_s: float = 0.5) -> Clipboard:
        bdir = tmp_path / f"bin_{name}"
        bdir.mkdir()
        script = bdir / "wl-paste"
        script.write_text(
            "#!/bin/sh\n"
            f'if [ "$1" = "--list-types" ]; then echo "{mime}"; exit 0; fi\n'
            f"{body_cmd}\n"
        )
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        s = Session(env={"PATH": f"{bdir}:/usr/bin:/bin"}, is_host=False, label="test")
        return Clipboard(s, snapshot_max_bytes=max_bytes, snapshot_timeout_s=timeout_s)

    # 1) Huge payload exceeds cap -> returns None cleanly instead of unbounded read
    cb_huge = _make_clip("huge", "image/png", "head -c 200000 /dev/zero; exit 0")
    assert cb_huge.snapshot() is None

    # 2) Hung wl-paste times out gracefully -> returns None instead of raising TimeoutExpired
    cb_hang = _make_clip("hang", "text/plain", "sleep 5; exit 0", timeout_s=0.15)
    t0 = time.monotonic()
    assert cb_hang.snapshot() is None
    assert (time.monotonic() - t0) < 1.0

    # 3) Normal small clipboard succeeds
    cb_ok = _make_clip("ok", "text/plain", 'printf "hello"; exit 0')
    assert cb_ok.snapshot() == ("text/plain", b"hello")


# ── 6. Trimmed G2.5: Dictation, HUD & Model Resilience ──

def test_dictation_stop_word_guard_not_bypassed_while_typing(tmp_path: Path) -> None:
    from .test_daemon_hud import make_daemon

    async def go() -> None:
        d, eng, _, _, _ = make_daemon(tmp_path, [])
        await d.start(start_unmuted=True)
        try:
            d._set_dictation(True)
            # Simulate engine.act(TypeText) setting engine.state = "acting" mid-dictation
            eng.set_state("acting")
            assert d._interrupts("wait") is False
            assert d._interrupts("no") is False
            assert d._interrupts("pause") is False
            assert d._interrupts("stop") is True
            assert d._interrupts("cancel") is True
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_muted_typed_command_shows_active_phase_and_stop_then_returns_to_muted(tmp_path: Path) -> None:
    from .test_daemon_hud import make_daemon

    async def go() -> None:
        d, eng, _, _, _ = make_daemon(tmp_path, [])
        await d.start(start_unmuted=False)
        try:
            assert d.muted is True and d.rest_state() == "muted"
            h = HudModel()
            for phase in ("thinking", "acting", "confirm"):
                d.brain.phase = phase
                d.refresh()
                assert d.rest_state() == phase and eng.state == phase
                h.apply({"kind": "state", "data": {"state": eng.state}}, now=1.0)
                assert h.view(now=1.0).show_stop is True
            d.brain.phase = "idle"
            d.refresh()
            assert d.rest_state() == "muted" and eng.state == "muted"
            h.apply({"kind": "state", "data": {"state": eng.state}}, now=2.0)
            assert h.view(now=2.0).show_stop is False
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_stale_hud_partial_cleared_on_echo_ignore_and_tts_interrupt(tmp_path: Path) -> None:
    from .test_daemon_hud import make_daemon

    async def go() -> None:
        d, eng, _, _, _ = make_daemon(tmp_path, [])
        h = HudModel()
        seen = 0

        def _sync() -> None:
            nonlocal seen
            for ev in eng.bus.history[seen:]:
                h.apply({"kind": ev.kind, "data": ev.data}, now=1.0)
            seen = len(eng.bus.history)

        class _FakeTts:
            speaking = True
            enabled = True
            cancelled: list[str] = []
            def cancel(self, reason: str) -> None:
                self.speaking = False
                self.cancelled.append(reason)
            def looks_like_echo(self, text: str, _tail_s: float) -> bool:
                return "done switching" in text.lower()

        d.tts = _FakeTts()  # type: ignore[assignment]
        await d.start(start_unmuted=True)
        try:
            # 1) Interrupting TTS-only clears stale partial
            eng.bus.emit("partial", text="stop")
            _sync()
            assert h.partial == "stop"
            d._interrupt("stop", Utterance(1))
            _sync()
            assert h.partial == ""

            # 2) Early-ignored final drop clears stale partial
            eng.bus.emit("partial", text="just talking to myself")
            _sync()
            assert h.partial == "just talking to myself"
            d._early_ignored[2] = "just talking to myself"
            u2 = Utterance(2)
            u2.finals = ["just talking to myself"]
            d._final(u2)
            _sync()
            assert h.partial == ""

            # 3) Echo-filtered final clears stale partial
            eng.bus.emit("partial", text="done switching")
            _sync()
            assert h.partial == "done switching"
            u3 = Utterance(3)
            u3.finals = ["Done switching windows"]
            d._final(u3)
            _sync()
            assert h.partial == ""
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_perceive_copies_hud_blocked_image_on_zero_atspi_second_pass() -> None:
    async def go() -> None:
        calls = 0

        class _Desk(FakeDesk):
            async def perceive(self, need: Any, *, read_only: bool = False) -> Perception:
                nonlocal calls
                calls += 1
                if calls == 1:
                    return Perception(ui_count=0)
                return Perception(hud_blocked_image=True)

        b = VoiceBrain(_Desk(), BrainLLM(Keys(), FakeTransport([])), EventBus(), SpendMeter(1.0))  # type: ignore[arg-type]
        p = await b._perceive("click play", 1, [], None, read_only=True)
        assert p is not None and calls == 2 and p.hud_blocked_image is True
    asyncio.run(go())


def test_anthropic_sse_inband_overloaded_and_api_errors_are_retryable() -> None:
    class _SseTransport:
        def __init__(self, err_type: str) -> None:
            self.err_type = err_type

        def post_sse(self, url: str, headers: dict[str, str], payload: dict[str, Any], *, on_event: Any,
                     timeout: Any = None) -> tuple[list[Any], float, float]:
            on_event("error", {"type": "error", "error": {"type": self.err_type, "message": "boom"}})
            return [], 10.0, 12.0

    for etype, want_retry, want_status in (
        ("overloaded_error", True, 529),
        ("api_error", True, 500),
        ("invalid_request_error", False, None),
    ):
        llm = BrainLLM(Keys(), _SseTransport(etype))  # type: ignore[arg-type]
        with pytest.raises(ProviderError) as exc_info:
            llm.plan(HAIKU, 'User says: "hi"')
        assert exc_info.value.retryable is want_retry
        assert exc_info.value.status == want_status


def test_engine_decider_and_grounder_retry_transient_errors_and_fallback_to_tier2(tmp_path: Path, layout: Layout) -> None:
    win = Client("0xw", 10, "demo", "Demo", GRect(100, 700, 600, 400), "21", 0, False, 0)
    cand = Candidate(1, "push button", "Submit", GRect(200, 800, 80, 30), actions=("click",))
    frame = Frame(b"\xff\xd8\xff", win.rect, 600, 400)

    def _make(decider: Any, grounder: Any) -> DesktopEngine:
        hypr = FakeHypr(layout, [win])
        e = DesktopEngine.__new__(DesktopEngine)
        e.session = Session(env={"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False, label="test")
        e.ipc = hypr  # type: ignore[assignment]
        e.bus, e.epoch, e.recorder, e.redactor = EventBus(), EpochClock(), None, None
        e.actuator = SimpleNamespace(paused=False)  # type: ignore[assignment]
        e.watch = SimpleNamespace(begin_turn=lambda: 1, end_turn=lambda _t=None: None)  # type: ignore[assignment]
        e.tier0 = SimpleNamespace(match=lambda _t, _ep: None)  # type: ignore[assignment]
        e.reader = SimpleNamespace(
            read_gen=1,
            read=lambda c, wake=True, **k: ReadResult([cand], 5, "h", 1.0, 0, read_gen=1),
            node=lambda _cid, expected_gen=None: None,
        )  # type: ignore[assignment]
        e.capture = SimpleNamespace(capture=lambda rect, side: asyncio.sleep(0, result=frame))  # type: ignore[assignment]
        e.decider = decider
        e.grounder = grounder
        e.warm = None
        e.prefer_semantic = True
        e.decision_cap = 100
        e.state = "idle"
        e._last_obs = None
        return e

    # 1) Decider transient timeout fails once -> retries once and succeeds!
    class _FlakyDecider:
        spec = SimpleNamespace(id="dec-1", max_choices=64)
        calls = 0
        def choose(self, *_a: Any) -> Choice:
            self.calls += 1
            if self.calls == 1:
                raise ProviderError("stalled", kind="timeout")
            return Choice(1, 0.95, [("1", 0.95)], Usage("dec-1", 10, 1, 0, 0.0001))

    dec1 = _FlakyDecider()
    e1 = _make(dec1, None)
    r1 = asyncio.run(e1.step(Intent("press the confirm button", e1.epoch.current), mode="highlight", tier0=False))
    assert r1.ok and r1.tier == "tier1" and dec1.calls == 2

    # 2) Decider fails twice with retryable 503 -> falls back to Tier-2 grounder!
    #    Grounder also fails once with transport error -> retries once and succeeds!
    class _DownDecider:
        spec = SimpleNamespace(id="dec-down", max_choices=64)
        calls = 0
        def choose(self, *_a: Any) -> Choice:
            self.calls += 1
            raise ProviderError("503", status=503, kind="http")

    class _FlakyGrounder:
        spec = SimpleNamespace(id="gnd-1", max_side=1280)
        calls = 0
        def locate(self, *_a: Any) -> Grounding:
            self.calls += 1
            if self.calls == 1:
                raise ProviderError("reset", kind="transport")
            return Grounding(True, GPoint(240, 815), GRect(200, 800, 80, 30), "Submit", 0.92,
                             Usage("gnd-1", 100, 10, 0, 0.001))

    dec2, gnd2 = _DownDecider(), _FlakyGrounder()
    e2 = _make(dec2, gnd2)
    r2 = asyncio.run(e2.step(Intent("press the confirm button", e2.epoch.current), mode="highlight", tier0=False))
    assert r2.ok and r2.tier == "tier2" and dec2.calls == 2 and gnd2.calls == 2

    # 3) Non-retryable Decider 401 raises immediately without retrying or masking!
    class _AuthDecider:
        spec = SimpleNamespace(id="dec-auth", max_choices=64)
        calls = 0
        def choose(self, *_a: Any) -> Choice:
            self.calls += 1
            raise ProviderError("401 unauthorized", status=401, kind="http")

    dec3 = _AuthDecider()
    e3 = _make(dec3, _FlakyGrounder())
    with pytest.raises(ProviderError):
        asyncio.run(e3.step(Intent("press the confirm button", e3.epoch.current), mode="highlight", tier0=False))
    assert dec3.calls == 1


# ── 7. Opposite-model review fixes (fullscreen modes, clipboard skip-clear, early-commit error, mic restart) ──

def test_hypr_fullscreen_integer_modes_distinguish_maximized_from_fullscreen(tmp_path: Path, layout: Layout) -> None:
    def _raw(mode: int) -> dict[str, Any]:
        return {
            "address": "0xwin", "pid": 10, "class": "kitty", "title": "~",
            "at": [0, 600], "size": [1200, 800], "workspace": {"name": "21"},
            "monitor": 0, "xwayland": False, "focusHistoryID": 0,
            "floating": False, "fullscreen": mode, "pinned": False,
        }

    c_norm = parse_hypr_client(_raw(0))
    c_max = parse_hypr_client(_raw(1))
    c_fs = parse_hypr_client(_raw(2))
    c_both = parse_hypr_client(_raw(3))
    assert (c_norm.fullscreen, c_norm.fullscreen_mode) == (False, 0)
    assert (c_max.fullscreen, c_max.fullscreen_mode) == (False, 1)
    assert (c_fs.fullscreen, c_fs.fullscreen_mode) == (True, 2)
    assert (c_both.fullscreen, c_both.fullscreen_mode) == (True, 3)

    # layout_snapshot distinguishes normal (0) vs maximized (1) vs fullscreen (2)
    assert layout_snapshot([c_norm]) != layout_snapshot([c_max])
    assert layout_snapshot([c_max]) != layout_snapshot([c_fs])

    sess = Session(env={"XDG_RUNTIME_DIR": str(tmp_path)}, is_host=False, label="test")
    hypr = FakeHypr(layout, [c_max])
    hypr.dispatched = []
    r = Tier0Router(sess, hypr, allow_external=False)  # type: ignore[arg-type]

    # On a maximized window (mode 1): "fullscreen" MUST dispatch fullscreen (not return "already fullscreen"!)
    res_fs = r.run(FastPath("window_action", {"action": "fullscreen"}, 0))
    assert res_fs.ok and not res_fs.expect.get("satisfied")
    assert hypr.dispatched == ['hl.dsp.window.fullscreen({ mode = "fullscreen" })']

    # On a maximized window (mode 1): "unfullscreen" MUST NOT dispatch and toggle into fullscreen!
    hypr._clients = [c_max]
    hypr.dispatched = []
    res_unfs = r.run(FastPath("window_action", {"action": "unfullscreen"}, 0))
    assert res_unfs.ok and res_unfs.expect.get("satisfied") is True
    assert hypr.dispatched == []

    # On a maximized window (mode 1): "maximize" returns already maximized without toggling off
    res_max = r.run(FastPath("window_action", {"action": "maximize"}, 0))
    assert res_max.ok and res_max.expect.get("satisfied") is True
    assert hypr.dispatched == []

    # On a true fullscreen window (mode 2): "fullscreen" is already satisfied, "unfullscreen" dispatches
    hypr._clients = [c_fs]
    hypr.dispatched = []
    assert r.run(FastPath("window_action", {"action": "fullscreen"}, 0)).expect.get("satisfied") is True
    assert hypr.dispatched == []
    assert r.run(FastPath("window_action", {"action": "unfullscreen"}, 0)).ok
    assert hypr.dispatched == ['hl.dsp.window.fullscreen({ mode = "fullscreen" })']


def test_clipboard_oversize_or_timeout_snapshot_never_calls_wl_copy_clear(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    def _make_clip(name: str, list_cmd: str, body_cmd: str, *, max_bytes: int = 1024,
                   timeout_s: float = 0.5) -> tuple[Clipboard, list[Any]]:
        bdir = tmp_path / f"bin_noclear_{name}"
        bdir.mkdir()
        script = bdir / "wl-paste"
        script.write_text(
            "#!/bin/sh\n"
            f'if [ "$1" = "--list-types" ]; then {list_cmd}; fi\n'
            f"{body_cmd}\n"
        )
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        s = Session(env={"PATH": f"{bdir}:/usr/bin:/bin"}, is_host=False, label="test")
        cb = Clipboard(s, restore_delay_s=0.0, snapshot_max_bytes=max_bytes, snapshot_timeout_s=timeout_s)
        restored: list[Any] = []
        monkeypatch.setattr(cb, "_serve", lambda data, mime: object())
        monkeypatch.setattr(cb, "_stop_proc", lambda _p: None)
        monkeypatch.setattr(cb, "read_text", lambda: "pasted")
        monkeypatch.setattr(cb, "restore", lambda snap: restored.append(snap))
        return cb, restored

    # 1) Oversize (> cap) clipboard: neither paste_async_restore nor holding may call restore(None) / --clear
    cb_big, res_big = _make_clip("big", 'echo "image/png"; exit 0', "head -c 200000 /dev/zero; exit 0")
    cb_big.paste_async_restore("pasted", lambda: None, restore_delay_s=0.0)
    with cb_big.holding("pasted"):
        pass
    assert res_big == []

    # 2) Timed-out clipboard: neither paste_async_restore nor holding may call restore(None) / --clear
    cb_slow, res_slow = _make_clip("slow", 'echo "text/plain"; exit 0', "sleep 5; exit 0", timeout_s=0.12)
    cb_slow.paste_async_restore("pasted", lambda: None, restore_delay_s=0.0)
    with cb_slow.holding("pasted"):
        pass
    assert res_slow == []

    # 3) Genuinely empty clipboard (wl-paste --list-types exits 1): restore(None) IS still called to clear
    cb_empty, res_empty = _make_clip("empty", "exit 1", "exit 1")
    cb_empty.paste_async_restore("pasted", lambda: None, restore_delay_s=0.0)
    with cb_empty.holding("pasted"):
        pass
    assert res_empty == [None, None]


def test_errored_final_after_early_commit_or_speculative_clause_suppresses_false_error_card(tmp_path: Path) -> None:
    from .test_daemon_hud import make_daemon

    async def go() -> None:
        d, eng, desk, _, _ = make_daemon(tmp_path, [plan(step("click", target="Delete"))])
        await d.start(start_unmuted=True)
        try:
            # 1) ACT_NOW already ran "switch to workspace 2" -> trailing final times out: NO false error card!
            d._early_committed[21] = "switch to workspace 2"
            u_early = Utterance(21)
            u_early.interim = "switch to workspace 2"
            u_early.error = "final transcript timed out"
            d._final(u_early)
            await asyncio.sleep(0.02)
            assert desk.calls == []
            assert not any("speech service error" in e.data.get("text", "") for e in eng.bus.history if e.kind == "say")

            # 2) START_CLAUSE already verified "switch to workspace 2" -> matching final errors: NO false error card!
            d._speculative_done[22] = ["workspace 2: ok"]
            d._speculative_clauses[22] = "switch to workspace 2"
            u_spec = Utterance(22)
            u_spec.interim = "switch to workspace 2"
            u_spec.error = "final transcript timed out"
            d._final(u_spec)
            await asyncio.sleep(0.02)
            assert desk.calls == []
            assert not any("speech service error" in e.data.get("text", "") for e in eng.bus.history if e.kind == "say")

            # 3) ACT_NOW utterance was EXTENDED before STT failed -> never executes truncated tail, DOES show error!
            d._early_committed[23] = "switch to workspace 2"
            u_ext = Utterance(23)
            u_ext.interim = "switch to workspace 2 and delete the"
            u_ext.error = "final transcript timed out"
            d._final(u_ext)
            await asyncio.sleep(0.02)
            assert desk.calls == []
            assert any("speech service error" in e.data.get("text", "") for e in eng.bus.history if e.kind == "say")
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_mic_restart_preserves_already_ended_utterance_and_handles_concurrent_mute() -> None:
    async def go() -> None:
        # 1) Already-ended u1 waiting on STT final survives pw-record death + restart, while active u2 is dropped!
        sockets: list[FakeWS] = []
        release_u1 = asyncio.Event()

        async def slow_final_server(ws: FakeWS, m: dict[str, Any]) -> None:
            if "setup" in m:
                ws.push({"setupComplete": {}})
            elif "activityEnd" in (m.get("realtimeInput") or {}):
                async def _reply_later() -> None:
                    await release_u1.wait()
                    ws.push({"serverContent": {"inputTranscription": {"text": "open terminal"}, "generationComplete": True}})
                asyncio.get_running_loop().create_task(_reply_later())

        async def connect(url: str, headers: dict[str, str]) -> FakeWS:
            sockets.append(FakeWS(slow_final_server))
            return sockets[-1]

        stt = GeminiLiveStt(Keys(), connect=connect)  # type: ignore[arg-type]
        finals: list[Utterance] = []
        die_now = asyncio.Event()

        class _FlakyMic:
            starts = 0
            stops = 0
            running = False

            async def start(self) -> None:
                self.starts += 1
                self.running = True

            async def stop(self) -> None:
                self.stops += 1
                self.running = False

            async def frames(self) -> Any:
                if self.starts == 1:
                    await die_now.wait()
                    self.running = False
                    raise MicDiedError("pw-record died")
                yield b"\x00" * 640
                self.running = False

        src = _FlakyMic()
        vp = VoicePipeline(src, LoudnessGate(), stt, on_final=finals.append, max_restarts=2, restart_delay_s=0.01)  # type: ignore[arg-type]
        await vp.unmute()

        # Utterance 1 already finished speaking (gate emitted end; waiting for cloud final)
        u1_id = stt.begin()
        vp.open_utts.add(u1_id)
        stt.send(tone(120, -20.0))
        stt.end()
        # Utterance 2 is still actively recording from the mic when pw-record dies
        u2_id = stt.begin()
        vp.open_utts.add(u2_id)
        vp._cur_utt_id = u2_id
        stt.send(tone(60, -20.0))

        # Trigger mic crash -> restarts cleanly
        die_now.set()
        assert vp._task is not None
        await vp._task
        assert src.starts == 2
        assert u2_id not in vp.open_utts  # interrupted recording utterance was dropped
        assert u1_id in vp.open_utts  # already-ended utterance was preserved!

        # Release u1's cloud final -> still arrives and resolves u1 cleanly!
        release_u1.set()
        for _ in range(100):
            if finals:
                break
            await asyncio.sleep(0.01)
        assert [u.text for u in finals] == ["open terminal"]
        assert vp.open_utts == set()
        await stt.close()

        # 2) Concurrent mute() racing with restart inside source.start() never leaves mic running!
        start_entered = asyncio.Event()
        finish_start = asyncio.Event()

        class _SlowRestartMic:
            starts = 0
            stops = 0
            running = False

            async def start(self) -> None:
                self.starts += 1
                if self.starts == 2:
                    start_entered.set()
                    await finish_start.wait()
                self.running = True

            async def stop(self) -> None:
                self.stops += 1
                self.running = False

            async def frames(self) -> Any:
                if self.starts == 1:
                    self.running = False
                    raise MicDiedError("pw-record died")
                await asyncio.sleep(10)
                yield b"\x00" * 640

        src2 = _SlowRestartMic()
        vp2 = VoicePipeline(src2, LoudnessGate(), FakeStt(), max_restarts=2, restart_delay_s=0.0)  # type: ignore[arg-type]
        await vp2.unmute()
        await asyncio.wait_for(start_entered.wait(), timeout=1.0)
        # User hits mute right while restart is inside source.start()
        mute_task = asyncio.create_task(vp2.mute())
        await asyncio.sleep(0.01)
        finish_start.set()
        await asyncio.wait_for(mute_task, timeout=1.0)
        assert vp2.listening is False
        assert src2.running is False  # stopped cleanly — never left orphaned running!
        assert src2.stops >= 1
    asyncio.run(go())
