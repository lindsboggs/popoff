"""Regression tests for desktop-session follow-ups:

1. HUD Quit button -> ``{"type": "quit"}`` -> the daemon's clean ``ctl quit`` shutdown (and never during passthrough).
2. Overlay ``X`` dismiss works on the first click on a freshly shown static card (nested Hyprland, see bottom).
3. Typing ``replace`` into an editable ``combo box`` (Google's search box) selects all first; a dropdown is untouched.
4. A revised ``voice.final`` replaces an early-committed turn that has not acted yet; never once it has acted.

Fakes stand only at boundaries (libatspi, the model APIs, the compositor, the STT stream)."""
from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.brain.brain import Outcome, VoiceBrain
from popoff.brain.plan import Plan, Step
from popoff.brain.spend import SpendMeter
from popoff.core.epoch import EpochClock
from popoff.core.types import Candidate, GRect, Intent, TypeText, Usage
from popoff.daemon import Daemon
from popoff.voice.audio import PcmSource
from popoff.voice.gate import LoudnessGate
from popoff.voice.pipeline import VoicePipeline
from popoff.voice.stt import Utterance
from popoff.voice.turn_decider import TurnDecider, is_trivial_revision

from .conftest import FakeHypr
from .test_desktop_qa import FakeDecider, FakeField, reader, text_engine, typed
from .test_council_speed_pass import _SpecDesk
from .test_daemon_hud import FakeEngine
from .test_daemon_hud import FakeStt as _DaemonFakeStt
from .test_hud_pointer_passthrough import (
    _UNDERNEATH_APP_SCRIPT,
    _find_layer,
    _hypr_layers,
    _nested_prereqs_ok,
)

# ── 1. HUD Quit button ──


def test_hud_quit_button_emits_quit_only_outside_pointer_passthrough() -> None:
    from popoff.hud import app as hud_app

    out: list[dict[str, Any]] = []
    fake = SimpleNamespace(view=None, emit_upward=out.append)
    fake._pointer_passthrough_active = lambda: hud_app.Hud._pointer_passthrough_active(fake)

    # PopOff's own synthetic click (HUD in passthrough) or a screenshot hide of the bar: the button never fires
    for pill_hidden, passthrough in ((False, True), (True, False), (True, True)):
        fake.view = SimpleNamespace(hidden=pill_hidden, pill_hidden=pill_hidden, passthrough=passthrough)
        hud_app.Hud._on_quit_clicked(fake, None)
    assert out == []

    # an overlays-only hide (a capture over a ring / card, not the bar) leaves the bar clickable
    fake.view = SimpleNamespace(hidden=True, pill_hidden=False, passthrough=False)
    hud_app.Hud._on_quit_clicked(fake, None)
    assert out == [{"type": "quit"}]
    out.clear()

    fake.view = SimpleNamespace(hidden=False, pill_hidden=False, passthrough=False)  # user's own click
    hud_app.Hud._on_quit_clicked(fake, None)
    assert out == [{"type": "quit"}]


def test_daemon_quits_cleanly_on_hud_quit_event(tmp_path: Path) -> None:
    """The HUD ``quit`` event runs the same clean shutdown as ``popoff ctl quit``: ``run()`` returns and the HUD,
    mic and control socket are closed."""

    class _Hud:
        def __init__(self) -> None:
            self.cbs: list[Any] = []
            self.started = self.stopped = False

        def on_event(self, cb: Any) -> None:
            self.cbs.append(cb)

        def on_ack(self, _msg: dict[str, Any]) -> None:
            pass

        async def start(self) -> None:
            self.started = True

        async def stop(self) -> None:
            self.stopped = True

    async def go() -> None:
        eng = FakeEngine(EpochClock())
        stt = _DaemonFakeStt()
        voice = VoicePipeline(PcmSource(b""), LoudnessGate(), stt)  # type: ignore[arg-type]
        brain = VoiceBrain(_SpecDesk(), SimpleNamespace(), eng.bus, SpendMeter(5.0))  # type: ignore[arg-type]
        hud = _Hud()
        d = Daemon(eng, voice, brain, SpendMeter(5.0), tmp_path, hud=hud)  # type: ignore[arg-type]
        runner = asyncio.create_task(d.run())
        for _ in range(100):
            if hud.started:
                break
            await asyncio.sleep(0.01)
        assert hud.started and not d.stopping.is_set()
        for cb in hud.cbs:
            cb({"type": "quit"})
        await asyncio.wait_for(runner, 3.0)
        assert d.stopping.is_set() and hud.stopped
        assert not (tmp_path / "popoff" / "control.sock").exists()

    asyncio.run(go())


# ── 3. Editable combo box replace ──


class _ComboReader:
    """The accessibility boundary: ``node()`` hands out the app's live nodes, ``prepare_typing`` is the real
    reader logic running against them."""

    def __init__(self, cands: list[Candidate], nodes: dict[int, Any]) -> None:
        self.cands, self.nodes = cands, nodes
        self.prepared: list[tuple[Any, str, str]] = []
        self.activated: list[Any] = []

    def read(self, client: Any, wake: bool = True) -> Any:
        return SimpleNamespace(candidates=list(self.cands), walk_ms=0.0, wake_rounds=0, screen_hash="h",
                               total_nodes=len(self.cands), geom_ok=True)

    def node(self, cid: int) -> Any:
        return self.nodes[cid]

    def prepare_typing(self, node: Any, mode: str) -> str:
        r = reader()._prepare_typing(node, mode)
        self.prepared.append((node, mode, r))
        return r


class _Combo(FakeField):
    role = "combo box"

    def __init__(self, value: str, states: set[str], children: list[Any] | None = None, text: bool = True) -> None:
        super().__init__(value, states)
        self.children = children or []
        self.text = text

    def get_text_iface(self) -> Any:
        return self if self.text else None

    def get_child_count(self) -> int:
        return len(self.children)

    def get_child_at_index(self, i: int) -> Any:
        return self.children[i]


SEARCH = Candidate(0, "combo box", "Search", GRect(5200, 300, 600, 40), "Robocraft")


def _combo_engine(hypr: FakeHypr, node: Any) -> Any:
    e = text_engine(hypr, decider=FakeDecider(0))
    e.reader = _ComboReader([SEARCH], {0: node})
    return e


def test_editable_combo_box_search_field_is_selected_before_replace(hypr: FakeHypr) -> None:
    """Turn #29: clicking Google's ``combo box 'Search'`` then ``TypeText(mode="replace")`` must select the old
    query first instead of pasting into the middle of it."""
    box = _Combo("how to make Robocraft work on Linux", {"editable", "focused", "single line"})
    e = _combo_engine(hypr, box)
    try:
        r = asyncio.run(e.step(Intent("the search box", e.epoch.current)))
        assert r.ok and r.reason == "click"
        how = asyncio.run(e.act(TypeText("Roborun", e.epoch.current, "replace")))
        assert e.reader.prepared == [(box, "replace", "selected")] and how == "keys (selected)"
        box.type("Roborun")  # what the app does with the keys that follow
        assert box.value == "Roborun"
    finally:
        e.watch.close()


def test_gtk_style_editable_combo_selects_its_entry_child(hypr: FakeHypr) -> None:
    entry = FakeField("Documents", {"editable", "focused", "single line"})
    combo = _Combo("", {"focused"}, children=[entry], text=False)
    e = _combo_engine(hypr, combo)
    try:
        asyncio.run(e.step(Intent("the folder box", e.epoch.current)))
        how = asyncio.run(e.act(TypeText("Downloads", e.epoch.current, "replace")))
        assert e.reader.prepared == [(combo, "replace", "selected")] and how == "keys (selected)"
        assert entry.sel == (0, len("Documents"))
    finally:
        e.watch.close()


def test_non_editable_dropdown_combo_box_is_never_touched(hypr: FakeHypr) -> None:
    """A plain dropdown (no editable text, no editable child): no AT-SPI selection and no Ctrl+A fallback."""
    from popoff.actuate import keys as K

    label = SimpleNamespace(get_role_name=lambda: "label", get_state_set=lambda: SimpleNamespace(contains=lambda s: False),
                            get_text_iface=lambda: None)
    dropdown = _Combo("Medium", {"focused"}, children=[label], text=True)
    e = _combo_engine(hypr, dropdown)
    try:
        asyncio.run(e.step(Intent("the quality dropdown", e.epoch.current)))
        e.actuator.backend.log.clear()
        how = asyncio.run(e.act(TypeText("High", e.epoch.current, "replace")))
        assert e.reader.prepared == [(dropdown, "replace", "skip")]
        assert dropdown.sel is None and dropdown.caret == 0
        ctrl = K.code("ctrl")
        assert not any(k[1] == ctrl for k in typed(e))  # no Ctrl+A
        assert how == "keys (skip)"
    finally:
        e.watch.close()


# ── 4. Revised voice.final vs an early-committed turn ──


class _GatedLLM:
    """The planner API: each call blocks until released (the turn is 'thinking'), then clicks what was said."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.release = threading.Event()

    def plan(self, model: Any, prompt: str, images: Any = None, cached_prefix: Any = None) -> tuple[Plan, Usage]:
        said = prompt.rsplit("User says:", 1)[-1]
        target = "Roborun" if "Roborun" in said else ("Rob run" if "Rob run" in said else "workspace 3")
        self.calls.append(target)
        self.release.wait(5.0)
        return Plan(steps=(Step("click", target=target),), say="", done=True), Usage(model.id, 10, 5, 0, 0.0)


class _BlockingDesk(_SpecDesk):
    """The desktop: a click can be held mid-action (the turn has started acting)."""

    def __init__(self) -> None:
        super().__init__()
        self.hold_click = False
        self.click_started = asyncio.Event()
        self.click_go = asyncio.Event()

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None,
                    **_kw: Any) -> Any:
        self.clicks.append(target)
        self.click_started.set()
        if self.hold_click:
            await self.click_go.wait()
        return Outcome(True, "clicked", GRect(10, 10, 80, 30), target, "changed", 0.0, acted=True)


async def _until(pred: Any, timeout: float = 3.0) -> None:
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        await asyncio.sleep(0.01)


def _rig(tmp_path: Path) -> tuple[Daemon, VoiceBrain, _BlockingDesk, _GatedLLM, VoicePipeline, list[str]]:
    eng = FakeEngine(EpochClock())
    voice = VoicePipeline(PcmSource(b""), LoudnessGate(), _DaemonFakeStt())  # type: ignore[arg-type]
    desk = _BlockingDesk()
    llm = _GatedLLM()
    brain = VoiceBrain(desk, llm, eng.bus, SpendMeter(5.0), fast_lane=False,  # type: ignore[arg-type]
                       speculative_planning=False)
    recs: list[str] = []
    td = TurnDecider(decide_fn=lambda _p, _a: ("ACT_NOW", 0.97, Usage("fake", 10, 0, 0, 0.0)))
    d = Daemon(eng, voice, brain, SpendMeter(5.0), tmp_path, turn_decider=td)  # type: ignore[arg-type]
    d._rec = lambda kind, **_data: recs.append(kind)  # type: ignore[method-assign]
    d.muted = False
    d.turn_debounce_ms = 5
    return d, brain, desk, llm, voice, recs


async def _early_commit(d: Daemon, voice: VoicePipeline, brain: VoiceBrain, uid: int, text: str) -> Utterance:
    voice.open_utts.add(uid)
    u = Utterance(uid)
    u.interim = text
    d._partial(u)
    await _until(lambda: uid in d._early_tasks)
    return u


def _final(d: Daemon, voice: VoicePipeline, u: Utterance, text: str) -> None:
    u.finals, u.interim = [text], ""
    voice.open_utts.discard(u.id)
    d._final(u)


def test_revised_final_replaces_an_unacted_thinking_early_turn(tmp_path: Path) -> None:
    """Turn #29: early commit on "... Rob run", the final "... Roborun" lands while the turn is still planning
    (0 steps run): the stale turn is dropped and only the corrected command runs."""
    async def go() -> None:
        d, brain, desk, llm, voice, recs = _rig(tmp_path)
        u = await _early_commit(d, voice, brain, 36, "change it to Rob run")
        early = d._early_tasks[36]
        await _until(lambda: llm.calls == ["Rob run"])  # thinking: the planner call is in flight
        assert brain.revisable_turn(early) == "running"

        _final(d, voice, u, "Change it to Roborun.")
        assert "voice.early_revised" in recs and "voice.early_dedup" not in recs
        await asyncio.sleep(0)
        assert early.cancelled() or early.done()
        llm.release.set()
        await _until(lambda: desk.clicks == ["Roborun"])
        await brain.drain()
        await asyncio.sleep(0.05)
        assert desk.clicks == ["Roborun"]  # "Rob run" never executed
        assert [t.said for t in brain.history] == ["Change it to Roborun."]

    asyncio.run(go())


def test_revised_final_never_replaces_an_early_turn_that_already_acted(tmp_path: Path) -> None:
    async def go() -> None:
        d, brain, desk, llm, voice, recs = _rig(tmp_path)
        desk.hold_click = True
        llm.release.set()
        u = await _early_commit(d, voice, brain, 37, "change it to Rob run")
        early = d._early_tasks[37]
        await asyncio.wait_for(desk.click_started.wait(), 3.0)  # the click step is executing
        assert brain.revisable_turn(early) is None

        _final(d, voice, u, "Change it to Roborun.")
        assert "voice.early_dedup" in recs and "voice.early_revised" not in recs
        desk.click_go.set()
        await brain.drain()
        await asyncio.sleep(0.05)
        assert desk.clicks == ["Rob run"] and llm.calls == ["Rob run"]  # never a second run
        assert not early.cancelled()

    asyncio.run(go())


def test_trivial_final_reformat_keeps_dedup_while_thinking(tmp_path: Path) -> None:
    async def go() -> None:
        d, brain, desk, llm, voice, recs = _rig(tmp_path)
        u = await _early_commit(d, voice, brain, 38, "switch to workspace 3")
        await _until(lambda: len(llm.calls) == 1)
        _final(d, voice, u, "Switch to workspace three.")
        assert "voice.early_dedup" in recs and "voice.early_revised" not in recs
        llm.release.set()
        await brain.drain()
        await asyncio.sleep(0.05)
        assert llm.calls == ["workspace 3"] and desk.clicks == ["workspace 3"]

    asyncio.run(go())


def test_revised_final_replaces_a_still_queued_early_turn_in_place(tmp_path: Path) -> None:
    """The early commit is waiting behind a running turn (A-then-B): its revised final takes its queue slot."""
    async def go() -> None:
        d, brain, desk, llm, voice, recs = _rig(tmp_path)
        first = brain.hear("open the workspace 3 thing")  # a running turn that holds the queue
        assert first is not None
        await _until(lambda: len(llm.calls) == 1)
        u = await _early_commit(d, voice, brain, 39, "change it to Rob run")
        early = d._early_tasks[39]
        assert brain.revisable_turn(early) == "queued"

        _final(d, voice, u, "Change it to Roborun.")
        assert "voice.early_revised" in recs
        assert [q.text for q in brain._queue] == ["Change it to Roborun."]  # took the stale entry's slot
        await asyncio.sleep(0)
        assert early.cancelled() or early.done()
        assert not first.done()  # the running turn ahead is untouched
        llm.release.set()
        await _until(lambda: len(desk.clicks) == 2)
        await brain.drain()
        assert desk.clicks == ["workspace 3", "Roborun"]

    asyncio.run(go())


@pytest.mark.parametrize("early,final,trivial", [
    ("switch to workspace 3", "Switch to workspace three.", True),
    ("open the second tab", "Open the 2nd tab", True),
    ("go to page twenty one", "go to page 21", True),
    ("Toggle full-screen", "toggle fullscreen", True),
    ("change it to Rob run.", "change it to Roborun.", False),
    ("switch to workspace 3", "switch to workspace 4", False),
])
def test_trivial_revision_only_ignores_formatting(early: str, final: str, trivial: bool) -> None:
    assert is_trivial_revision(early, final) is trivial


# ── 2 + 1. Real GTK4 + gtk4-layer-shell HUD in an isolated nested Hyprland ──


@pytest.mark.skipif(not _nested_prereqs_ok(), reason="NestedDesktop prerequisites (sway/Hyprland/grim/layer-shell) missing")
def test_nested_static_card_x_dismisses_on_first_click_and_quit_button_is_guarded(tmp_path: Path) -> None:
    """A freshly shown static (persistent) card's ``X`` dismisses on the very first real click (no passthrough
    toggle or redraw before it: the double-buffered input region must have been committed), and the HUD Quit button
    emits ``quit`` for a human click but never for PopOff's own click under passthrough, including at the widest
    pill (the conservative passthrough rect covers it)."""
    import cairo

    from popoff.actuate.backends.virtual import VirtualBackend
    from popoff.bench.nested import NestedDesktop
    from popoff.core.control import ControlServer
    from popoff.core.types import GPoint
    from popoff.hud.canvas import render_monitor_overlay
    from popoff.hud.process import HudProcess
    from popoff.hypr.geometry import Layout
    from popoff.hypr.ipc import HyprIPC

    BTN_LEFT = 0x110

    def _click(vb: VirtualBackend, p: GPoint) -> None:
        vb.move(p)
        vb.sync()
        vb.button(BTN_LEFT, True)
        vb.sync()
        time.sleep(0.03)
        vb.button(BTN_LEFT, False)
        vb.sync()

    class _MinEngine:
        def __init__(self) -> None:
            from popoff.core.bus import EventBus
            self.bus = EventBus()
            self.state = "listening"

        def cancel(self, reason: str = "cancel") -> int:
            return 1

        def panic(self) -> int:
            return 1

        def pause(self, reason: str = "paused") -> None:
            pass

        def resume(self) -> None:
            pass

        def set_state(self, s: str) -> None:
            self.state = s
            self.bus.emit("state", state=s)

    async def go() -> None:
        nd = NestedDesktop()
        srv = hp = vb = target_proc = reader_task = None
        target_clicks: list[tuple[int, int]] = []
        target_ready = asyncio.Event()

        async def _read_target(proc: asyncio.subprocess.Process) -> None:
            assert proc.stdout is not None
            while line := await proc.stdout.readline():
                txt = line.decode("utf-8", errors="replace").strip()
                if txt == "READY":
                    target_ready.set()
                elif txt.startswith("CLICK "):
                    _c, x, y = txt.split()
                    target_clicks.append((int(x), int(y)))

        try:
            session = nd.start()
            env = session.child_env()
            ipc = HyprIPC(session)
            vb = VirtualBackend(session, ipc)
            m2 = {m.name: m for m in ipc.monitors()}["HEADLESS-2"]
            target_proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", _UNDERNEATH_APP_SCRIPT, env=session.child_env(GDK_BACKEND="wayland"),
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            reader_task = asyncio.create_task(_read_target(target_proc))
            await asyncio.wait_for(target_ready.wait(), timeout=8.0)
            await _until(lambda: any("UnderneathTarget" in c.title for c in ipc.clients()), timeout=6.0)

            eng = _MinEngine()
            hp = HudProcess(session, eng.bus, monitor="HEADLESS-2", log_path=tmp_path / "hud.log",
                            layout_fn=lambda: Layout(tuple(ipc.monitors())))
            srv = ControlServer(eng, session.runtime_dir, on_ack=hp.on_ack)  # type: ignore[arg-type]
            await srv.start()
            hud_events: list[dict[str, Any]] = []
            hp.on_event(hud_events.append)
            await hp.start()
            assert await hp.wait_connected(10.0)
            await asyncio.sleep(0.4)

            # ── A. fresh static card: the very first click on X dismisses it ──
            hp.add_annotation("fresh", "card", title="Answer", text="Roborun is a racing game.",
                              anchor="top_left", persistent=True)
            await asyncio.sleep(0.6)  # static: nothing animates or redraws after the first frames
            probe = cairo.ImageSurface(cairo.FORMAT_ARGB32, m2.rect.w, m2.rect.h)
            hits = render_monitor_overlay(cairo.Context(probe), "HEADLESS-2",
                                          (m2.rect.x, m2.rect.y, m2.rect.w, m2.rect.h), hp._mirror.view(),
                                          now=time.monotonic(), fallback_monitor=True)
            xhit = next(h for h in hits if h.ann_id == "fresh" and h.action == "dismiss")
            x_pt = GPoint(m2.rect.x + xhit.x + xhit.w // 2, m2.rect.y + xhit.y + xhit.h // 2)
            target_clicks.clear()
            _click(vb, x_pt)
            await _until(lambda: any(e.get("type") == "overlay_dismissed" and e.get("id") == "fresh"
                                     for e in hud_events) or bool(target_clicks), timeout=3.0)
            assert target_clicks == [], "click on the X passed through to the window underneath"
            assert any(e.get("type") == "overlay_dismissed" and e.get("id") == "fresh" for e in hud_events)

            # A static card whose X moves with no animation running (an answer card restyled / re-texted: no fade-in
            # redraw after it) must take the very first click at its new X: the region update needs its own commit
            def _x_point(ann_id: str) -> GPoint:
                surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, m2.rect.w, m2.rect.h)
                hs = render_monitor_overlay(cairo.Context(surf), "HEADLESS-2",
                                            (m2.rect.x, m2.rect.y, m2.rect.w, m2.rect.h), hp._mirror.view(),
                                            now=time.monotonic(), fallback_monitor=True)
                h = next(h for h in hs if h.ann_id == ann_id and h.action == "dismiss")
                return GPoint(m2.rect.x + h.x + h.w // 2, m2.rect.y + h.y + h.h // 2)

            hp.add_annotation("moved", "card", title="Answer", text="Short.", anchor="top_left", persistent=True)
            await asyncio.sleep(0.6)
            old_x = _x_point("moved")
            hp.style_annotation("moved", anchor="bottom_right")  # same card, no new t0: nothing animates
            await asyncio.sleep(0.6)
            new_x = _x_point("moved")
            assert abs(new_x.x - old_x.x) > 500
            hud_events.clear()
            target_clicks.clear()
            _click(vb, new_x)
            await _until(lambda: any(e.get("type") == "overlay_dismissed" and e.get("id") == "moved"
                                     for e in hud_events) or bool(target_clicks), timeout=3.0)
            assert target_clicks == [], "click on the moved X passed through (stale Wayland input region)"

            # ── B. Quit button with every optional control shown (TTS on, long action, metrics): passthrough-guarded ──
            eng.set_state("acting")
            eng.bus.emit("action", phrase="W" * 200)
            eng.bus.emit("metrics", text="x", ms=1234, first_action_ms=1234.5)
            hp.set_tts(True)
            await asyncio.sleep(0.5)
            from .test_hud_p3 import _hud_widget_center

            qx, qy = await _hud_widget_center(hp, env, "quit")
            quit_rect = GRect(qx - 2, qy - 2, 5, 5)
            assert hp.overlaps_interactive_rect(quit_rect) is True

            # PopOff's own click (passthrough): reaches the app underneath, never quits PopOff
            hud_events.clear()
            target_clicks.clear()
            async with hp.passthrough(quit_rect):
                assert hp.passthrough_timeouts == 0
                _click(vb, GPoint(qx, qy))
                await _until(lambda: len(target_clicks) == 1, timeout=3.0)
            await asyncio.sleep(0.2)
            assert not any(e.get("type") == "quit" for e in hud_events)

            # User's click on the same spot: the HUD asks the daemon to quit
            target_clicks.clear()
            _click(vb, GPoint(qx, qy))
            await _until(lambda: any(e.get("type") == "quit" for e in hud_events), timeout=4.0)
            assert target_clicks == []
        finally:
            if reader_task is not None:
                reader_task.cancel()
            if target_proc is not None and target_proc.returncode is None:
                target_proc.terminate()
                try:
                    await asyncio.wait_for(target_proc.wait(), 2.0)
                except TimeoutError:
                    target_proc.kill()
            if vb is not None:
                vb.close()
            if hp is not None:
                await hp.stop()
            if srv is not None:
                await srv.close()
            nd.stop()

    asyncio.run(go())


# ── Review follow-ups on e52a971 ──


@pytest.mark.parametrize("blank", ["", "   ", "...", " ?! "])
def test_blank_or_punctuation_final_keeps_the_early_turn(tmp_path: Path, blank: str) -> None:
    """A final with no words (no STT error) is not a correction: the early turn keeps running and finishes."""
    async def go() -> None:
        d, brain, desk, llm, voice, recs = _rig(tmp_path)
        u = await _early_commit(d, voice, brain, 40, "change it to Rob run")
        early = d._early_tasks[40]
        await _until(lambda: llm.calls == ["Rob run"])
        _final(d, voice, u, blank)
        assert "voice.early_revised" not in recs and "voice.early_dedup" in recs
        assert not early.cancelled()
        llm.release.set()
        await brain.drain()
        await asyncio.sleep(0.05)
        assert desk.clicks == ["Rob run"] and llm.calls == ["Rob run"]

    asyncio.run(go())


class _PerceiveHoldDesk(_BlockingDesk):
    """The desktop's screen read takes a while (the turn is suspended inside ``_call_perceive``)."""

    def __init__(self) -> None:
        super().__init__()
        self.perceiving = asyncio.Event()
        self.perceive_go = asyncio.Event()

    async def perceive(self, need: Any, *, read_only: bool = False) -> Any:
        if not read_only and not self.perceive_go.is_set():
            self.perceiving.set()
            await asyncio.shield(asyncio.ensure_future(self.perceive_go.wait()))  # extra unwind ticks on cancel
        return await super().perceive(need, read_only=read_only)


def test_revised_turn_leaves_history_synchronously_when_cancelled_mid_perceive(tmp_path: Path) -> None:
    """The stale early Turn is gone from the planner's memory the moment the revision is accepted (before the
    cancelled task unwinds), and an earlier identical request in history is kept (removal is by identity)."""
    async def go() -> None:
        from popoff.brain.brain import Turn

        d, brain, _desk, llm, voice, recs = _rig(tmp_path)
        desk = _PerceiveHoldDesk()
        brain.desk = desk
        # an earlier request value-equal to the stale turn as it stands when cancelled mid-perceive
        earlier = Turn("change it to Rob run", app="google-chrome Inbox")
        brain.history.append(earlier)
        u = await _early_commit(d, voice, brain, 41, "change it to Rob run")
        early = d._early_tasks[41]
        await asyncio.wait_for(desk.perceiving.wait(), 3.0)
        assert len(brain.history) == 2 and llm.calls == []
        assert brain.history[1] == earlier and brain.history[1] is not earlier  # equal, not the same object

        _final(d, voice, u, "Change it to Roborun.")
        assert "voice.early_revised" in recs
        assert not early.done()  # still unwinding
        assert list(brain.history) == [earlier] and brain.history[0] is earlier
        desk.perceive_go.set()
        llm.release.set()
        await _until(lambda: desk.clicks == ["Roborun"])
        await brain.drain()
        assert [t.said for t in brain.history] == ["change it to Rob run", "Change it to Roborun."]
        assert brain.history[0] is earlier

    asyncio.run(go())


def test_wait_focused_sees_focus_on_a_gtk_combo_entry_child() -> None:
    """GTK / Qt editable combo: FOCUSED lands on the entry child, not the combo container."""
    entry = FakeField("Documents", {"editable", "focused", "single line"})
    combo = _Combo("", set(), children=[entry], text=False)
    t0 = time.monotonic()
    assert reader()._wait_focused(combo, 0.12) is True
    assert time.monotonic() - t0 < 0.05

    dropdown = _Combo("Medium", set(), children=[], text=True)  # unfocused plain dropdown: still times out False
    assert reader()._wait_focused(dropdown, 0.03) is False
