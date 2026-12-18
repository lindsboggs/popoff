"""``popoff ctl`` mute/abort state machine over the real control.sock, and the HUD protocol: view-model copy and the
screenshot-suppression handshake (a fake HUD client on a real socket). The desktop engine and the STT socket are the
faked boundaries."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from popoff.brain.brain import VoiceBrain
from popoff.brain.llm import BrainLLM
from popoff.brain.spend import SpendMeter
from popoff.core.bus import EngineEvent, EventBus
from popoff.core.control import ControlServer, send
from popoff.core.epoch import EpochClock
from popoff.daemon import Daemon
from popoff.hud.model import HudModel, confirm_text
from popoff.hud.process import HudProcess
from popoff.voice.audio import PcmSource
from popoff.voice.gate import LoudnessGate
from popoff.voice.pipeline import VoicePipeline
from popoff.voice.stt import Utterance
from .test_brain import REPLY, FakeDesk, FakeTransport, Keys, until
from .test_voice import FakeStt, quiet


class FakeActuator:
    def __init__(self) -> None:
        self.paused = False
        self.keys_up = 0


class FakeEngine:
    """Stand-in for ``DesktopEngine``'s control plane (the real one needs a live Hyprland)."""

    def __init__(self, epoch: EpochClock) -> None:
        self.bus = EventBus()
        self.epoch = epoch
        self.actuator = FakeActuator()
        self.state = "idle"
        self.rest_fn = None

    def rest_state(self) -> str:
        return self.rest_fn() if self.rest_fn else "idle"

    def set_state(self, s: str) -> None:
        if s != self.state:
            self.state = s
            self.bus.emit("state", state=s)

    def cancel(self, reason: str = "cancel") -> int:
        e = self.epoch.bump(reason)
        self.actuator.keys_up += 1
        self.bus.emit("cancelled", epoch=e, reason=reason)
        if self.state in ("acting", "thinking", "confirm"):
            self.set_state(self.rest_state())
        return e

    def pause(self, reason: str = "") -> None:
        self.actuator.paused = True
        self.set_state("paused_by_human")

    def panic(self) -> int:
        e = self.cancel("panic")
        self.pause("panic")
        return e

    def resume(self) -> None:
        self.actuator.paused = False
        self.set_state(self.rest_state())


class EngineBackedDesk(FakeDesk):
    def __init__(self, engine: FakeEngine, **kw: Any) -> None:
        super().__init__(**kw)
        self.engine = engine
        self.epoch = engine.epoch

    def cancel(self, reason: str) -> int:
        self.cancels.append(reason)
        return self.engine.cancel(reason)


def make_daemon(tmp: Path, plans: list[dict[str, Any]] | None = None, desk_delay: float = 0.0):  # noqa: ANN201
    eng = FakeEngine(EpochClock())
    desk = EngineBackedDesk(eng, delay=desk_delay)
    brain = VoiceBrain(desk, BrainLLM(Keys(), FakeTransport(plans or [])), eng.bus, SpendMeter(1.0),  # type: ignore[arg-type]
                       confirm_timeout_s=3)
    stt = FakeStt()
    src = PcmSource(quiet(60_000), speed=1.0)
    voice = VoicePipeline(src, LoudnessGate(), stt)  # type: ignore[arg-type]
    d = Daemon(eng, voice, brain, brain.spend, tmp)
    return d, eng, desk, src, stt


def test_toggle_mute_unmute_and_abort(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, stt = make_daemon(tmp_path, [REPLY])
        await d.start()
        try:
            assert eng.state == "muted" and not src.running  # launch never opens the mic
            r = await send(tmp_path, "toggle")
            assert r["state"] == "listening" and src.running and stt.warmed == 1
            d._final(_utt("reply sounds good to Sam"))  # a final transcript arrives
            await until(lambda: eng.state == "confirm")
            keys_up, epoch = eng.actuator.keys_up, eng.epoch.current
            r = await send(tmp_path, "toggle")  # Super+KP_Enter while confirming = cancel that action
            assert r.get("declined") is True and r["state"] == "listening" and src.running
            await d.brain.drain()
            assert ("key", "enter") not in desk.calls
            d._final(_utt("reply sounds good to Sam"))
            await asyncio.sleep(0.05)
            r = await send(tmp_path, "mute")  # mute aborts: epoch bump + keys up, mic closed, socket closed
            assert r["state"] == "muted" and not src.running and stt.aborted >= 1 and stt.closed >= 1
            assert eng.epoch.current > epoch and eng.actuator.keys_up > keys_up
            st = await send(tmp_path, "status")
            assert st["muted"] is True and st["mic_open"] is False and "spent_usd" in st
        finally:
            await d.shutdown()
    asyncio.run(go())


def _utt(text: str) -> Utterance:
    u = Utterance(1)
    u.finals = [text]
    return u


def test_mute_mid_action_cancels_the_turn(tmp_path: Path) -> None:
    async def go() -> None:
        from .test_brain import plan, step
        d, eng, desk, src, _ = make_daemon(tmp_path, [plan(step("scroll", amount=5), step("scroll", amount=5))],
                                           desk_delay=0.3)
        await d.start(start_unmuted=True)
        try:
            d._final(_utt("scroll down"))
            await until(lambda: eng.state == "acting")
            await send(tmp_path, "toggle")
            await asyncio.sleep(0.4)
            assert eng.state == "muted" and desk.calls == [] and desk.cancels == ["mute"]
            assert not d.brain.busy
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_stop_word_interrupt_aborts_without_muting(tmp_path: Path) -> None:
    async def go() -> None:
        from .test_brain import plan, step
        d, eng, desk, src, _ = make_daemon(tmp_path, [plan(step("scroll", amount=5))], desk_delay=0.3)
        await d.start(start_unmuted=True)
        try:
            d._final(_utt("scroll down"))
            await until(lambda: eng.state == "acting")
            u = Utterance(2)
            u.interim = "stop"
            d.voice._partial(u)  # live partial: the instant path
            assert desk.cancels == ["voice: stop"] and eng.state == "listening" and src.running
            await asyncio.sleep(0.35)
            assert desk.calls == []
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_one_toggle_mutes_out_of_takeover_pause_and_the_next_unmutes(tmp_path: Path) -> None:
    """Regression: Super+KP_Enter in "You have control" muted the mic but the HUD
    stayed on paused_by_human, so the user pressed it again and again. One press must show Muted."""
    async def go() -> None:
        d, eng, _, src, _ = make_daemon(tmp_path)
        await d.start(start_unmuted=True)
        try:
            eng.pause("human takeover")
            assert eng.state == "paused_by_human"
            r = await send(tmp_path, "toggle")
            assert r["state"] == "muted" and eng.state == "muted" and d.muted and not src.running
            assert not eng.actuator.paused
            r = await send(tmp_path, "toggle")
            assert r["state"] == "listening" and not d.muted and src.running and not eng.actuator.paused
            r = await send(tmp_path, "panic")  # panic still mutes *and* keeps PopOff paused
            assert r["state"] == "paused_by_human" and d.muted and eng.actuator.paused
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_muting_clears_the_answer_card_but_keeps_pinned_overlays(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, _, _, _ = make_daemon(tmp_path)
        await d.start(start_unmuted=True)
        try:
            d.brain.say("GIMP and Krita are installed. Pinta is not.")  # multi-sentence: the rich answer card
            eng.bus.publish(EngineEvent("overlay_add", {"id": "pin", "kind": "card", "text": "Pinned note",
                                                        "duration_ms": 0}))
            m = HudModel()
            for ev in eng.bus.history:
                m.apply(ev.to_json(), now=0.0)
            assert {a.id for a in m.view(0.0).annotations} == {"say-card", "pin"}
            await send(tmp_path, "toggle")
            assert eng.state == "muted"
            m = HudModel()
            for ev in eng.bus.history:
                m.apply(ev.to_json(), now=0.0)
            assert {a.id for a in m.view(0.0).annotations} == {"pin"}
            assert "say-card" not in d.brain.overlays
        finally:
            await d.shutdown()
    asyncio.run(go())


# ── HUD view model copy ──

def test_hud_copy_follows_events() -> None:
    m = HudModel()
    v = m.view(0)
    assert (v.badge, v.subtitle) == ("Muted", "")  # the subtitle never repeats the badge
    m.apply({"kind": "state", "data": {"state": "listening"}}, 0)
    assert (m.view(0).badge, m.view(0).subtitle) == ("Listening", "")
    m.apply({"kind": "partial", "data": {"text": "switch to disc"}}, 0)
    assert m.view(0).subtitle == "switch to disc"
    m.apply({"kind": "heard", "data": {"text": "switch to Discord"}}, 0)
    m.apply({"kind": "state", "data": {"state": "thinking"}}, 0)
    assert (m.view(0).badge, m.view(0).subtitle) == ("Thinking", "switch to Discord")
    m.apply({"kind": "state", "data": {"state": "acting"}}, 0)
    m.apply({"kind": "action", "data": {"phrase": "Switching to Discord"}}, 0)
    assert (m.view(0).badge, m.view(0).subtitle) == ("Acting", "Switching to Discord")
    m.apply({"kind": "metrics", "data": {"ms": 340.2, "session_usd": 0.0021}}, 0)
    assert m.view(0).metrics == "340 ms · $0.002"
    m.apply({"kind": "confirm", "data": {"action": "Send reply", "rect": [10, 20, 30, 40]}}, 0)
    v = m.view(5)
    assert v.badge == "Confirm"
    assert v.subtitle == 'Send reply — say "yes" or press Super+KP_Enter to cancel' == confirm_text("Send reply")
    assert v.ring is not None and v.ring.kind == "confirm"  # stays lit while waiting
    m.apply({"kind": "confirm_done", "data": {"ok": False}}, 5)
    assert m.view(5).ring is not None and m.view(5.5).ring is None  # then fades
    m.apply({"kind": "state", "data": {"state": "paused_by_human"}}, 6)
    assert (m.view(6).badge, m.view(6).subtitle) == ("Paused", "You have control")


def test_target_ring_fades_after_600ms() -> None:
    m = HudModel()
    m.apply({"kind": "target", "data": {"rect": [1, 2, 3, 4], "label": "Reply"}}, 10.0)
    assert m.view(10.55).ring is not None and m.view(10.55).ring.alpha(10.55) == 1.0  # type: ignore[union-attr]
    assert 0 < m.view(10.75).ring.alpha(10.75) < 1  # type: ignore[union-attr]
    assert m.view(10.95).ring is None


# ── suppression handshake over control.sock ──

class _Proc:
    returncode = None


async def _hud_client(path: Path, ack: bool, seen: list[str]) -> None:
    r, w = await asyncio.open_unix_connection(str(path / "popoff" / "control.sock"))
    w.write(b'{"cmd": "subscribe"}\n')
    await w.drain()
    await r.readline()
    w.write(json.dumps({"cmd": "hud_ack", "op": "hello"}).encode() + b"\n")
    await w.drain()
    while line := await r.readline():
        ev = json.loads(line)
        if ev["kind"] == "hud":
            seen.append(ev["data"]["op"])
            if ev["data"]["op"] == "hide" and ack:
                await asyncio.sleep(0.03)  # "two frames"
                seen.append("acked")
                w.write(json.dumps({"cmd": "hud_ack", "op": "hidden", "id": ev["data"]["id"]}).encode() + b"\n")
                await w.drain()


@pytest.mark.parametrize("ack", [True, False])
def test_capture_waits_for_hud_hidden_ack(tmp_path: Path, ack: bool) -> None:
    async def go() -> None:
        eng = FakeEngine(EpochClock())
        hp = HudProcess.__new__(HudProcess)
        HudProcess.__init__(hp, None, eng.bus, ack_timeout_s=0.2)  # type: ignore[arg-type]
        hp.proc = _Proc()  # type: ignore[assignment]
        srv = ControlServer(eng, tmp_path, on_ack=hp.on_ack)  # type: ignore[arg-type]
        await srv.start()
        seen: list[str] = []
        client = asyncio.get_running_loop().create_task(_hud_client(tmp_path, ack, seen))
        try:
            await until(lambda: hp.alive_and_connected)
            async with hp.suppressed():
                seen.append("capture")
            await until(lambda: seen[-1] == "show")
            if ack:
                assert seen == ["hide", "acked", "capture", "show"] and hp.timeouts == 0
            else:
                assert seen == ["hide", "capture", "show"] and hp.timeouts == 1
        finally:
            client.cancel()
            await srv.close()
    asyncio.run(go())


def test_no_hud_attached_is_a_noop() -> None:
    async def go() -> None:
        hp = HudProcess.__new__(HudProcess)
        HudProcess.__init__(hp, None, EventBus())  # type: ignore[arg-type]
        async with hp.suppressed():
            pass
        assert not [e for e in hp.bus.history if e.kind == "hud"]
    asyncio.run(go())


def test_hud_bounds_long_subtitles_and_keeps_newest_partial_words() -> None:
    from popoff.hud.model import SUB_MAX, HudModel, metrics_text
    m = HudModel()
    m.apply({"kind": "state", "data": {"state": "listening"}}, now=0)
    m.apply({"kind": "partial", "data": {"text": "please " * 30 + "open the settings page"}}, now=0)
    sub = m.view(now=0).subtitle
    assert len(sub) <= SUB_MAX and sub.startswith("…") and sub.endswith("open the settings page")
    m.apply({"kind": "confirm", "data": {"action": "Delete every file in the downloads folder forever", "rect": None}}, now=0)
    assert len(m.view(now=0).subtitle) <= SUB_MAX + 60 and "…" in m.view(now=0).subtitle
    assert metrics_text(340, 0.002) == "340 ms · $0.002" and metrics_text(1850, 0.00026) == "1850 ms · $0.0003"


class SlowMic(PcmSource):
    """A mic whose process takes a moment to spawn (pw-record start), counting live starts."""

    def __init__(self) -> None:
        super().__init__(quiet(60_000), speed=1.0)
        self.starts = 0

    async def start(self) -> None:
        await asyncio.sleep(0.05)
        if not self._running:
            self.starts += 1
        self._running = True


@pytest.mark.parametrize("race", ["mute-during-unmute", "double-unmute", "double-toggle"])
def test_mute_unmute_races_never_leave_the_mic_open_while_muted(tmp_path: Path, race: str) -> None:
    async def go() -> None:
        d, eng, desk, _, stt = make_daemon(tmp_path)
        mic = SlowMic()
        d.voice.source = mic
        if race == "mute-during-unmute":
            await asyncio.gather(d.unmute(), d.mute())
            assert d.muted and not mic.running and eng.state == "muted"
        elif race == "double-unmute":
            await asyncio.gather(d.unmute(), d.unmute())
            assert not d.muted and mic.running and mic.starts == 1
        else:
            await asyncio.gather(d.toggle(), d.toggle())  # muted -> listening -> muted
            assert d.muted and not mic.running
        await d.voice.mute()
    asyncio.run(go())


def test_hud_quits_when_the_daemon_socket_resets(tmp_path: Path) -> None:
    """A daemon crash can surface as ECONNRESET (not EOF) on the HUD's control.sock: the HUD must still exit."""
    import socket
    import threading

    pytest.importorskip("gi")
    try:
        from gi.repository import GLib

        from popoff.hud import app as hud_app
    except (ImportError, ValueError) as e:  # no GTK4 / layer-shell typelib on this machine
        pytest.skip(str(e))
    path = tmp_path / "popoff" / "control.sock"
    path.parent.mkdir()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(path))
    srv.listen(1)

    def crash() -> None:
        c, _ = srv.accept()
        c.recv(1)  # leave the rest of the subscribe line unread, then die: the peer sees ECONNRESET
        c.close()

    threading.Thread(target=crash, daemon=True).start()
    quits: list[bool] = []
    h = hud_app.Hud.__new__(hud_app.Hud)
    h.sock_path, h.sock, h.app = path, None, type("App", (), {"quit": lambda self: quits.append(True)})()
    t = threading.Thread(target=h._reader)
    t.start()
    t.join(5)
    ctx = GLib.MainContext.default()
    for _ in range(20):
        ctx.iteration(False)
    srv.close()
    assert not t.is_alive() and quits == [True]


def test_desktop_entry_execs_an_absolute_popoff(tmp_path: Path) -> None:
    import os
    import shlex

    from popoff.cli import install_desktop
    assert install_desktop(str(tmp_path), None, False) == 0
    line = next(x for x in (tmp_path / "popoff.desktop").read_text().splitlines() if x.startswith("Exec="))
    argv = shlex.split(line[len("Exec="):])
    assert os.path.isabs(argv[0]) and os.access(argv[0], os.X_OK) and argv[1:] == ["daemon", "--live-host"]
