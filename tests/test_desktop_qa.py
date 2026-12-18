"""Regression tests for live voice QA findings and NestedDesktop startup cleanup.

Fakes stand only at boundaries: the AT-SPI tree / libatspi, the model APIs, the compositor, the STT socket, and the
external binaries a nested desktop launches."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.a11y.reader import A11yReader
from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.brain.spend import SpendMeter, open_tab
from popoff.core.types import Candidate, Click, Client, GRect, Intent, Key, TypeText, Usage
from popoff.hud.model import HudModel
from popoff.models.deciders import Choice
from popoff.voice.gate import LoudnessGate
from popoff.voice.stt import Utterance

from .conftest import WIN, FakeHypr
from .test_brain import FakeDesk, kinds, make, plan, step, until
from .test_review_fixes import engine
from .test_voice import quiet, tone

SRC = str(Path(__file__).resolve().parents[1] / "src")


# ── High #1: typing into a pre-filled field replaces (or appends), never prepends ──

class FakeAtspiText:
    """libatspi's ``Atspi.Text``, called unbound (``T.get_character_count(node)``) as the reader does."""

    @staticmethod
    def get_character_count(n: Any) -> int:
        return len(n.value)

    @staticmethod
    def set_caret_offset(n: Any, k: int) -> bool:
        n.caret, n.sel = k, None
        return True

    @staticmethod
    def get_caret_offset(n: Any) -> int:
        return n.caret

    @staticmethod
    def get_n_selections(n: Any) -> int:
        return 1 if n.sel else 0

    @staticmethod
    def set_selection(n: Any, i: int, a: int, b: int) -> bool:
        n.sel, n.sel_at = (a, b), time.monotonic() + n.lag_s
        return n.selectable

    @staticmethod
    def add_selection(n: Any, a: int, b: int) -> bool:
        n.sel, n.sel_at = (a, b), time.monotonic() + n.lag_s
        return n.selectable

    @staticmethod
    def get_selection(n: Any, i: int) -> Any:
        if n.sel_at and time.monotonic() < n.sel_at:  # not applied yet (Chromium is asynchronous)
            return SimpleNamespace(start_offset=n.caret, end_offset=n.caret)
        a, b = n.sel or (n.caret, n.caret)
        return SimpleNamespace(start_offset=a, end_offset=b)


class FakeField:
    """A text field as an app exposes it. Focus over AT-SPI leaves the caret at 0 (what Chromium did in the QA)."""

    def __init__(self, value: str, states: set[str], selectable: bool = True, lag_s: float = 0.0) -> None:
        self.value, self.states, self.selectable, self.lag_s = value, states, selectable, lag_s
        self.caret, self.sel, self.sel_at = 0, None, 0.0

    def get_state_set(self) -> Any:
        return SimpleNamespace(contains=lambda s: s in self.states)

    def get_text_iface(self) -> Any:
        return self

    def get_role_name(self) -> str:
        return getattr(self, "role", "entry")

    def type(self, text: str) -> None:  # the app receiving key presses
        a, b = self.sel or (self.caret, self.caret)
        self.value = self.value[:a] + text + self.value[b:]
        self.caret, self.sel = a + len(text), None


def reader() -> A11yReader:
    r = A11yReader.__new__(A11yReader)
    r.Atspi = SimpleNamespace(StateType=SimpleNamespace(MULTI_LINE="multi line", EDITABLE="editable",
                                                            FOCUSED="focused"),
                              Text=FakeAtspiText)
    return r


@pytest.mark.parametrize("mode,want", [("replace", "Alex Johnson"), ("append", "SamAlex Johnson")])
def test_reader_prepares_a_prefilled_single_line_field(mode: str, want: str) -> None:
    f = FakeField("Sam", {"editable", "single line", "focused"})
    reader()._prepare_typing(f, mode)
    f.type("Alex Johnson")
    assert f.value == want  # not "Alex JohnsonSam"


@pytest.mark.parametrize("states,role", [({"editable", "multi line", "focused"}, "terminal"),
                                         ({"single line", "focused"}, "entry"), ({"editable", "single line"}, "entry")])
def test_reader_never_touches_terminals_or_read_only_text(states: set[str], role: str) -> None:
    f = FakeField("Dear Sam, ...", states)
    f.role = role
    assert reader()._prepare_typing(f, "replace") == "skip"
    assert f.sel is None and f.caret == 0


def test_reader_waits_for_an_asynchronously_applied_selection() -> None:
    f = FakeField("Sam", {"editable", "single line", "focused"}, lag_s=0.05)  # Chromium: ~50 ms on the form fixture
    assert reader()._prepare_typing(f, "replace") == "selected"


def test_reader_reports_a_refused_selection() -> None:
    f = FakeField("Sam", {"editable", "focused"}, selectable=False)
    assert reader()._prepare_typing(f, "replace") == "failed"


class FakeReader:
    """The accessibility boundary (libatspi + the app's tree) as the engine sees it."""

    def __init__(self, cands: list[Candidate], prep: str = "selected") -> None:
        self.cands, self.prep = cands, prep
        self.prepared: list[tuple[Any, str]] = []
        self.activated: list[tuple[int, str]] = []

    def read(self, client: Any, wake: bool = True) -> Any:
        return SimpleNamespace(candidates=list(self.cands), walk_ms=0.0, wake_rounds=0, screen_hash="h",
                               total_nodes=len(self.cands), geom_ok=True)

    def node(self, cid: int) -> Any:
        return f"node-{cid}"

    def activate(self, cid: int, action_name: str = "") -> str:
        self.activated.append((cid, action_name))
        return action_name or "press"

    def prepare_typing(self, node: Any, mode: str) -> str:
        self.prepared.append((node, mode))
        return self.prep


class FakeDecider:
    """The decision-model API: picks one candidate id, reports what the call cost."""

    spec = SimpleNamespace(max_choices=64)

    def __init__(self, pick: int, usd: float = 0.0007, delay: float = 0.0) -> None:
        self.pick, self.usd, self.delay = pick, usd, delay

    def choose(self, instruction: str, cands: list[Candidate], win: Any = None, app: str = "") -> Choice:
        time.sleep(self.delay)
        return Choice(self.pick, 0.9, usage=Usage("fake-decider", usd=self.usd))


NAME = Candidate(0, "entry", "Display name", GRect(5200, 300, 320, 30), "Sam")
SAVE = Candidate(1, "push button", "Save changes", GRect(5200, 400, 120, 30), actions=("press",))


def text_engine(hypr: FakeHypr, prep: str = "selected", decider: FakeDecider | None = None):  # noqa: ANN201
    e = engine(hypr)
    e.reader = FakeReader([NAME, SAVE], prep)
    e.decider = decider or FakeDecider(0)
    e.decision_cap, e.prefer_semantic = 40, True
    e.events = SimpleNamespace(wait_quiet=lambda *a, **k: (0.0, True))
    return e


def typed(e: Any) -> list[tuple]:
    return [x for x in e.actuator.backend.log if x[0] == "key"]


def test_typing_after_focusing_a_prefilled_field_replaces_its_text(hypr: FakeHypr) -> None:
    e = text_engine(hypr)
    try:
        r = asyncio.run(e.step(Intent("the name field", e.epoch.current)))
        # focused by a real pointer click on the field (never an AT-SPI focus hook)
        assert r.ok and r.reason == "click" and e.reader.activated == []
        assert isinstance(r.action, Click) and r.action.point == NAME.rect.center
        how = asyncio.run(e.act(TypeText("Alex Johnson", e.epoch.current, "replace")))
        assert e.reader.prepared == [("node-0", "replace")] and how == "keys (selected)"
        asyncio.run(e.act(TypeText(" Jr", e.epoch.current, "replace")))  # the field was prepared once: append
        assert len(e.reader.prepared) == 1
    finally:
        e.watch.close()


def test_refused_selection_falls_back_to_select_all_in_that_field(hypr: FakeHypr) -> None:
    from popoff.actuate import keys as K
    e = text_engine(hypr, prep="failed")
    try:
        asyncio.run(e.step(Intent("the name field", e.epoch.current)))
        e.actuator.backend.log.clear()
        how = asyncio.run(e.act(TypeText("Alex", e.epoch.current, "replace")))
        ctrl, a = K.code("ctrl"), K.code("a")
        assert typed(e)[:4] == [("key", ctrl, True), ("key", a, True), ("key", a, False), ("key", ctrl, False)]
        assert how == "keys (replace via ctrl+a)"
    finally:
        e.watch.close()


def test_typing_without_a_freshly_focused_field_is_left_alone(layout: Any) -> None:
    kitty = Client("0xk", 7, "kitty", "~", WIN.rect, "2", 1, False, 0)
    for hypr, between in ((FakeHypr(layout, [kitty]), None), (FakeHypr(layout, [WIN]), Key(("tab",), 0))):
        e = text_engine(hypr)
        try:
            asyncio.run(e.step(Intent("the name field", e.epoch.current)))
            if between is not None:  # focus moved on: the remembered field is stale
                asyncio.run(e.act(Key(between.chord, e.epoch.current)))
            asyncio.run(e.act(TypeText("ls", e.epoch.current, "replace")))
            assert e.reader.prepared == []
        finally:
            e.watch.close()


@pytest.mark.parametrize("said,flag,want", [
    ("Click the name field, type Alex Johnson, and click Save changes", False, "replace"),
    ("set the display name to Alex", False, "replace"),
    ("add Johnson to the end of the name field", False, "append"),
    ("put Jr after the name", True, "append"),
])
def test_brain_types_replace_by_default_and_append_when_asked(said: str, flag: bool, want: str) -> None:
    async def go() -> None:
        b, desk, _, _ = make([plan(step("click", target="the name field"),
                                   step("type", text="Alex Johnson", append=flag),
                                   step("click", target="the Save changes button"))])
        await b.hear(said)
        assert desk.type_modes == [want]
    asyncio.run(go())


# ── High #2: approving one destructive step never raises a phantom second confirm ──

DELETE = step("click", target="the Delete account button", label="Delete account", destructive=True)
SPECULATIVE = step("click", target="the confirmation button to permanently delete", label="Delete permanently",
                   destructive=True)
SAME = {"the confirmation button to permanently delete": "push button 'Delete account'",
        "the Delete account button": "push button 'Delete account'"}


@pytest.mark.parametrize("plans", [
    [plan(DELETE, SPECULATIVE)],  # bundled in the same reply (the QA run): dropped, then re-planned
    [plan(DELETE, done=False), plan(SPECULATIVE)],  # asked for in the next round: resolves to the same button
])
def test_no_phantom_confirm_after_approving_a_destructive_click(plans: list[dict[str, Any]]) -> None:
    async def go() -> None:
        b, desk, t, bus = make([*plans, plan(SPECULATIVE)], FakeDesk(labels=SAME))
        task = b.hear("Delete my account")
        await until(lambda: b.confirming)
        b.hear("yes")
        await asyncio.wait_for(task, 2)
        assert len(kinds(bus, "confirm")) == 1
        assert desk.calls == [("click", "the Delete account button")]
        assert kinds(bus, "metrics")[-1]["outcome"] == "done"
        assert len(t.payloads) >= 2  # it re-planned after the destructive step instead of running the guess
    asyncio.run(go())


def test_two_different_destructive_clicks_are_each_confirmed_and_run() -> None:
    async def go() -> None:
        desk = FakeDesk()
        desk.rects = {"the Delete A button": GRect(100, 200, 80, 30), "the Delete B button": GRect(100, 300, 80, 30)}
        a = step("click", target="the Delete A button", destructive=True)
        bb = step("click", target="the Delete B button", destructive=True)
        b, desk, _, bus = make([plan(a, bb), plan(bb)], desk)
        task = b.hear("delete A and B")
        await until(lambda: b.confirming)
        b.hear("yes")
        await until(lambda: len(kinds(bus, "confirm")) == 2 and b.confirming)
        b.hear("yes")
        await asyncio.wait_for(task, 2)
        assert desk.calls == [("click", "the Delete A button"), ("click", "the Delete B button")]
    asyncio.run(go())


# ── cosmetics & telemetry: the spend chip shows billed spend, not the $0.01 reservation ──

def test_cancelled_engine_step_bills_its_late_model_call_not_the_reservation(hypr: FakeHypr) -> None:
    async def go() -> None:
        e = text_engine(hypr, decider=FakeDecider(1, usd=0.0007, delay=0.3))
        meter = SpendMeter(1.0)
        tab = open_tab(meter, 0.01, "engine step")
        task = asyncio.get_running_loop().create_task(e.step(Intent("save", e.epoch.current), bill=tab))
        await asyncio.sleep(0.1)
        task.cancel()  # user said "stop" while the decider was still thinking
        with pytest.raises(asyncio.CancelledError):
            await task
        tab.close()
        assert meter.spent == 0 and meter.remaining == pytest.approx(0.99)  # still held: the call is in flight
        await asyncio.sleep(0.4)
        assert meter.spent == pytest.approx(0.0007) and meter.remaining == pytest.approx(1.0 - 0.0007)
        e.watch.close()
    asyncio.run(go())


class BillingDesk(FakeDesk):
    """An engine whose decider call takes 0.2 s and is billed $0.0007 whether or not the step is cancelled."""

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None) -> Any:
        bill.begin()
        threading.Timer(0.2, bill.done, (0.0007,)).start()
        await asyncio.sleep(5)


def test_spend_meter_reflects_billed_spend_after_a_stop() -> None:
    async def go() -> None:
        b, _, _, _ = make([plan(step("click", target="the bell"))], BillingDesk())
        b.hear("click the bell")
        await until(lambda: b.phase == "acting")
        b.cancel("voice: stop")
        await asyncio.sleep(0.4)
        assert b.spend.by_source["engine step"] == pytest.approx(0.0007)  # was the flat 0.01 reservation
        assert b.spend.remaining == pytest.approx(1.0 - b.spend.spent)
    asyncio.run(go())


def test_tab_charges_the_reservation_when_a_billed_call_cost_is_unknown() -> None:
    m = SpendMeter(1.0)
    t = open_tab(m, 0.01, "engine step")
    t.begin()
    t.close()
    t.done(None)
    assert m.spent == pytest.approx(0.01) and m.remaining == pytest.approx(0.99)


# ── cosmetics: "Stopped" stays readable ──

def test_stopped_card_is_not_buried_by_the_trailing_stop_partial() -> None:
    m = HudModel()
    m.apply({"kind": "state", "data": {"state": "listening"}}, 0)
    m.apply({"kind": "partial", "data": {"text": "stop"}}, 0)
    m.apply({"kind": "say", "data": {"text": "Stopped"}}, 0.0)
    m.apply({"kind": "partial", "data": {"text": "Stop."}}, 0.2)
    assert m.view(0.3).subtitle == "Stopped"
    m.apply({"kind": "partial", "data": {"text": "click the bell"}}, 1.2)
    assert m.view(1.2).subtitle == "click the bell"  # a new command takes over after the hold


def test_daemon_drops_partials_of_the_utterance_that_stopped_it(tmp_path: Path) -> None:
    from .test_daemon_hud import make_daemon

    async def go() -> None:
        d, eng, _, _, _ = make_daemon(tmp_path, [plan(step("scroll", amount=5))], desk_delay=0.3)
        await d.start(start_unmuted=True)
        try:
            d.brain.hear("scroll down")
            await until(lambda: eng.state == "acting")
            u = Utterance(7)
            u.interim = "stop"
            d.voice._partial(u)
            u.interim = "Stop."
            d.voice._partial(u)
            texts = [e.data["text"] for e in eng.bus.history if e.kind == "partial"]
            assert texts == [] and [e.data["text"] for e in eng.bus.history if e.kind == "say"] == ["Stopped"]
            nxt = Utterance(8)
            nxt.interim = "click"
            d.voice._partial(nxt)
            assert [e.data["text"] for e in eng.bus.history if e.kind == "partial"] == ["click"]
        finally:
            await d.shutdown()
    asyncio.run(go())


# ── Medium #3/#4: end-of-speech window and loudness gate ──

def test_default_gate_keeps_a_clause_breath_and_quiet_speech_in_one_utterance() -> None:
    g = LoudnessGate()
    ev = g.push(quiet(500) + tone(800, -44.0) + quiet(650) + tone(600, -44.0) + quiet(1000))
    kinds_ = [k for k, _ in ev]
    assert kinds_.count("start") == 1 and kinds_.count("end") == 1  # one turn, not split mid-breath
    assert g.push(quiet(3000)) == []  # the room floor (-70 dBFS) still never opens it


def test_daemon_cli_exposes_the_gate(tmp_path: Path) -> None:
    from popoff.cli import daemon_config, parser
    cfg = daemon_config(parser().parse_args(["daemon"]))
    assert (cfg.threshold_db, cfg.silence_ms, cfg.gate_adaptive) == (-48.0, 700, True)
    cfg = daemon_config(parser().parse_args(["daemon", "--gate-db", "-45", "--silence-ms", "800",
                                             "--no-gate-adaptive"]))
    assert (cfg.threshold_db, cfg.silence_ms, cfg.gate_adaptive) == (-45.0, 800, False)
    assert daemon_config(parser().parse_args(["daemon", "--threshold-db", "-50"])).threshold_db == -50.0


# ── Medium #5: ctl toggle --autostart ──

FAKE_DAEMON = """
import asyncio, sys
from pathlib import Path
sys.path.insert(0, {src!r})
from popoff.core.bus import EventBus
from popoff.core.control import ControlServer

class Engine:
    state = "listening"
    bus = EventBus()

async def main():
    rt = Path(sys.argv[1])
    st = {{"muted": False}}
    stop = asyncio.Event()
    async def status():
        return {{"ok": True, "state": "muted" if st["muted"] else "listening", "muted": st["muted"]}}
    async def toggle():
        st["muted"] = not st["muted"]
        return await status()
    async def quit():
        stop.set()
        return {{"ok": True}}
    await asyncio.sleep(0.4)  # boot time: the socket is not there yet
    srv = ControlServer(Engine(), rt, commands={{"status": status, "toggle": toggle, "quit": quit}})
    await srv.start()
    await stop.wait()
    await srv.close()

asyncio.run(main())
"""


def test_ctl_toggle_autostarts_a_missing_daemon(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from popoff.cli import ctl
    rt = tmp_path / "rt"
    rt.mkdir(mode=0o700)
    script = tmp_path / "fake_daemon.py"
    script.write_text(FAKE_DAEMON.format(src=SRC))
    argv = [sys.executable, str(script), str(rt)]
    assert ctl("toggle", runtime_dir=rt) == 1  # plain toggle with nothing running: unchanged (exit 1)
    assert not (rt / "popoff" / "control.sock").exists()
    pid = None
    try:
        assert ctl("toggle", autostart=True, runtime_dir=rt, daemon_argv=argv, wait_s=10) == 0
        first = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        pid = first["pid"]
        assert first["autostarted"] and first["state"] == "listening"  # the first press: Listening
        assert ctl("toggle", autostart=True, runtime_dir=rt, daemon_argv=argv) == 0  # the next press toggles it
        second = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert second["muted"] is True and "autostarted" not in second
    finally:
        ctl("quit", runtime_dir=rt)
        for _ in range(100):  # reap the detached fake daemon
            if pid is None or os.waitpid(pid, os.WNOHANG) != (0, 0):
                break
            time.sleep(0.05)


# ── NestedDesktop.start() retries a not-yet-ready hyprctl and never leaks on failure ──

FAKES = {
    "dbus-daemon": 'echo $$ >> "$PP_PIDS"; for a in "$@"; do case "$a" in --address=unix:path=*) '
                   ': > "${a#--address=unix:path=}";; esac; done; exec sleep 60',
    "sway": 'echo $$ >> "$PP_PIDS"; : > "$XDG_RUNTIME_DIR/wayland-1"; exec sleep 60',
    "Hyprland": 'echo $$ >> "$PP_PIDS"; mkdir -p "$XDG_RUNTIME_DIR/hypr/fakesig"; '
                ': > "$XDG_RUNTIME_DIR/hypr/fakesig/.socket.sock"; exec sleep 60',
    # right after .socket.sock appears: empty output, then a partial reply, then the real instance list
    "hyprctl": 'n=$(cat "$PP_N" 2>/dev/null || echo 0); case "$*" in "-j instances") n=$((n+1)); echo $n > "$PP_N"; '
               'if [ $n -eq 1 ]; then printf ""; elif [ $n -eq 2 ]; then printf "[{\\"inst"; else '
               'printf "[{\\"instance\\": \\"fakesig\\", \\"wl_socket\\": \\"wayland-2\\"}]"; fi;; '
               '"-j monitors") printf "[{},{},{}]";; *) echo ok;; esac',
    "busctl": 'echo "forced failure" >&2; exit 1',  # the a11y bus step fails: start() must clean up everything
}


def test_nested_start_retries_hyprctl_and_cleans_up_on_failure(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from popoff.bench.nested import NestedDesktop
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in FAKES.items():
        (bindir / name).write_text("#!/bin/sh\n" + body + "\n")
        (bindir / name).chmod(0o755)
    pids, n = tmp_path / "pids", tmp_path / "hyprctl-instances-calls"
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.setenv("PP_PIDS", str(pids))
    monkeypatch.setenv("PP_N", str(n))
    nd = NestedDesktop()
    nd.env.update(PP_PIDS=str(pids), PP_N=str(n))
    with pytest.raises(subprocess.CalledProcessError):  # got past the instance list, failed at busctl
        nd.start()
    assert int(n.read_text()) == 3  # empty and partial replies were retried, not a JSONDecodeError
    assert not nd.rt.exists()  # no /tmp/pp-* left behind
    alive = []
    for pid in map(int, pids.read_text().split()):
        try:
            os.kill(pid, 0)
            alive.append(pid)
        except ProcessLookupError:
            pass
    for pid in alive:  # don't leak them from the test either
        os.kill(pid, signal.SIGKILL)
    assert alive == []  # dbus / sway / Hyprland stand-ins were all stopped
