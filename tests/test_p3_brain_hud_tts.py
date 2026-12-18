"""P3.1–P3.5 integration: the brain drives the overlay canvas (point / annotate / checklist / verbal styling and
clearing / rich answer cards), teaching turns never emit input, the daemon consumes the HUD's upward events
(typed commands, Stop, Mic, TTS toggle, overlay dismiss) and Hyprland ``focusedmon``, and opt-in cloud TTS speaks
replies and stops on barge-in / mute / Stop.

Faked boundaries only: the desktop (``FakeDesk``), the Anthropic transport, the HUD child process (its upward events
are injected, its downward protocol is the real ``EventBus`` folded by the real ``HudModel``), the TTS network stream
and the ``pw-play`` player process. No audio plays and no API is hit.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from popoff.brain.brain import Outcome, VoiceBrain
from popoff.brain.llm import BrainLLM
from popoff.brain.plan import PlanError, parse_plan
from popoff.brain.spend import SpendMeter
from popoff.core.bus import EventBus
from popoff.core.control import send
from popoff.core.types import GRect, StepResult
from popoff.hud.model import HudModel
from popoff.hypr.events import HyprEvent
from popoff.voice.tts import CloudTts
from .test_brain import FakeDesk, FakeTransport, Keys, kinds, plan, until
from .test_daemon_hud import _utt, make_daemon


# ── fakes ──
class HighlightDesk(FakeDesk):
    """Records whether each click resolution was highlight-only (perception) or a real click (input)."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.resolved: list[tuple[str, bool]] = []

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None,
                    **kw: Any) -> Outcome:
        self.epoch.check(epoch)
        self.resolved.append((target, highlight_only))
        rect = self.rects.get(target, GRect(400, 500, 120, 40))
        res = StepResult(epoch, True, "tier1", target=rect, target_label=f"push button '{target}'")
        if highlight_only:
            return Outcome(True, "highlighted", rect, res.target_label)
        if gate is not None and not await gate(res):
            return Outcome(False, "declined", declined=True)
        out = await self._emit(epoch, ("click", target))
        out.rect, out.label = rect, res.target_label
        return out


def mk(plans: list[dict[str, Any]], desk: FakeDesk | None = None) -> tuple[VoiceBrain, FakeDesk, FakeTransport,
                                                                           EventBus]:
    desk = desk or HighlightDesk()
    t = FakeTransport(plans)
    bus = EventBus()
    b = VoiceBrain(desk, BrainLLM(Keys(), t), bus, SpendMeter(1.0), confirm_timeout_s=2)  # type: ignore[arg-type]
    return b, desk, t, bus


def hud_of(bus: EventBus) -> HudModel:
    """Fold everything the brain published through the real HUD view model (what the overlay would draw)."""
    m = HudModel()
    for ev in bus.history:
        m.apply(ev.to_json(), now=0.0)
    return m


def s(op: str, **kw: Any) -> dict[str, Any]:
    return {"op": op, **kw}


# ── P3.1 / P3.2: overlay canvas + teaching mode ──
def test_teaching_question_marks_targets_and_never_clicks() -> None:
    async def go() -> None:
        # the model (wrongly) plans a click + typing for a "where do I" question: teaching mode converts / skips
        b, desk, t, bus = mk([plan(
            s("annotate", kind="step", number=1, target="the Appearance item", text="Appearance"),
            s("click", target="the Dark style option"),
            s("type", text="dark"),
            say="Appearance, then the Dark style switch.")])
        await b.hear("Where do I turn on dark mode?")
        assert desk.calls == []  # no click, no typing: nothing emitted
        assert desk.resolved == [("the Appearance item", True), ("the Dark style option", True)]
        adds = kinds(bus, "overlay_add")
        assert [a["kind"] for a in adds] == ["step", "ring"]
        assert all(a["duration_ms"] == 0 for a in adds)  # persistent until cleared / dismissed
        assert adds[0]["step"] == 1 and adds[0]["label"] == "Appearance" and adds[0]["rect"] == [400, 500, 120, 40]
        view = hud_of(bus).view(now=1000.0)  # still on screen long after any timed overlay would have faded
        assert {a.kind for a in view.annotations} >= {"step", "ring"}
        assert any(a.label == "Dark style" for a in view.annotations)
        assert b.history[-1].did[-1].startswith("type 'dark': skipped (teaching mode")
    asyncio.run(go())


def test_plain_command_still_clicks_and_point_draws_labeled_ring() -> None:
    async def go() -> None:
        b, desk, t, bus = mk([plan(s("click", target="the Reply button")),
                              plan(s("point", target="the Settings gear", text="Settings is here"),
                                   say="Top right.")])
        await b.hear("click the reply button and then type nothing")  # not a teaching turn
        assert desk.calls == [("click", "the Reply button")]
        await b.hear("show the settings")
        ring = kinds(bus, "overlay_add")[-1]
        assert ring["kind"] == "ring" and ring["label"] == "Settings is here" and ring["duration_ms"] == 0
        assert desk.resolved[-1] == ("the Settings gear", True) and len(desk.calls) == 1
    asyncio.run(go())


def test_arrow_and_circle_geometry_target_the_resolved_element() -> None:
    async def go() -> None:
        desk = HighlightDesk()
        desk.rects["the star"] = GRect(1000, 900, 40, 40)
        b, desk, t, bus = mk([plan(s("annotate", kind="arrow", target="the star", text="Click here"),
                                   s("annotate", kind="circle", target="the star", color="red"))], desk)
        await b.hear("show me where the bookmark star is")
        arrow, circle = kinds(bus, "overlay_add")[-2:]
        assert arrow["to_pt"] == [1020, 920] and arrow["from_pt"] == [800, 760] and arrow["label"] == "Click here"
        assert circle["point"] == [1020, 920] and circle["radius"] == 32 and circle["color"] == "red"
        view = hud_of(bus).view(now=5.0)
        drawn = {a.kind: a for a in view.annotations}
        assert drawn["arrow"].to_pt == (1020, 920)
        assert drawn["circle"].style.fg == "red"
    asyncio.run(go())


def test_checklist_is_created_and_ticked_live() -> None:
    async def go() -> None:
        b, desk, t, bus = mk([
            plan(s("checklist", text="Add a bookmark", items=["Click the star icon", "Pick a folder", "Click Done"])),
            plan(s("check", target="1"), s("check", target="pick a folder", status="active")),
        ])
        await b.hear("show me how to add a bookmark")
        await b.hear("ok next")
        view = hud_of(bus).view(now=1.0)
        cl = next(a for a in view.annotations if a.kind == "checklist")
        assert cl.title == "Add a bookmark"
        assert [(i.text, i.status) for i in cl.items] == [("Click the star icon", "done"), ("Pick a folder", "active"),
                                                          ("Click Done", "pending")]
        # the planner sees the list (with live statuses — Step 1 immediately active per Blueprint #3) in its next prompt
        prompt = t.prompts()[-1]
        assert "Overlays on screen:" in prompt and "1) Click the star icon [active]" in prompt
    asyncio.run(go())


def test_check_without_checklist_fails_cleanly() -> None:
    async def go() -> None:
        b, desk, t, bus = mk([plan(s("check", target="2")), plan()])
        await b.hear("tick off step two")
        assert "FAILED (no checklist on screen)" in b.history[-1].did[0]
    asyncio.run(go())


# ── P3.3: verbal styling and clearing ──
def test_verbal_styling_restyles_the_latest_overlay_and_clear_removes_all() -> None:
    async def go() -> None:
        b, desk, t, bus = mk([
            plan(s("annotate", kind="card", text="Battery is at 80%", id="note")),
            plan(s("overlay_style", color="red", size="bigger", bg="navy")),
            plan(s("clear_overlay")),
        ])
        await b.hear("put a note saying battery is at 80 percent")
        await b.hear("write that in red and make it bigger")
        card = hud_of(bus).annotations["note"]
        assert card.style.fg == "red" and card.style.bg == "navy" and card.style.font_scale == 1.25
        await b.hear("get rid of that")
        assert hud_of(bus).view(now=1.0).annotations == ()
        assert b.overlays == {} and b.checklist is None
    asyncio.run(go())


def test_restyling_a_short_reply_promotes_it_to_a_styled_card() -> None:
    async def go() -> None:
        b, desk, t, bus = mk([plan(say="It's 3:40 PM."), plan(s("overlay_style", color="red"))])
        await b.hear("what time is it")
        assert hud_of(bus).view(now=0.5).annotations == ()  # a one-liner is a pill subtitle, not a card
        await b.hear("write that in red")
        card = hud_of(bus).annotations["say-card"]
        assert card.text == "It's 3:40 PM." and card.style.fg == "red" and card.duration_ms >= 14_000
    asyncio.run(go())


def test_clear_one_overlay_by_id_keeps_the_rest() -> None:
    async def go() -> None:
        b, desk, t, bus = mk([plan(s("annotate", target="the A button", id="a"), s("annotate", target="the B button",
                                                                                     id="b")),
                              plan(s("clear_overlay", id="a"))])
        await b.hear("mark buttons a and b")
        await b.hear("hide the first one")
        assert set(hud_of(bus).annotations) == {"b"} and set(b.overlays) == {"b"}
    asyncio.run(go())


def test_multi_sentence_answer_goes_to_an_untruncated_card() -> None:
    async def go() -> None:
        answer = ("Your screen shows the PopOff design doc. It lists six milestones. The first two are done, and "
                  "P3 is the visual overlay canvas with teaching mode.")
        b, desk, t, bus = mk([plan(say=answer)])
        await b.hear("what's on my screen?")
        card = hud_of(bus).annotations["say-card"]
        assert card.text == answer and card.duration_ms >= 14_000  # whole answer, no 80-char clip, long TTL
        assert kinds(bus, "say")[-1]["card"] is True
    asyncio.run(go())


def test_overlay_plan_validation() -> None:
    with pytest.raises(PlanError, match="checklist needs"):
        parse_plan({"steps": [{"op": "checklist", "items": []}], "done": True})
    with pytest.raises(PlanError, match="needs an on-screen target"):
        parse_plan({"steps": [{"op": "annotate", "kind": "arrow", "text": "here"}], "done": True})
    with pytest.raises(PlanError, match="overlay_style needs"):
        parse_plan({"steps": [{"op": "overlay_style"}], "done": True})
    p = parse_plan({"steps": [{"op": "annotate", "target": "x", "destructive": True}], "done": True})
    assert p.steps[0].destructive is False  # drawing on the overlay is never gated


def test_hud_dismiss_forgets_the_overlay_in_planner_context() -> None:
    async def go() -> None:
        b, desk, t, bus = mk([plan(s("annotate", target="the Save button", id="save")), plan()])
        await b.hear("where is the save button")
        assert "save" in b.overlays
        b.overlay_dismissed("save")
        await b.hear("thanks")
        assert "Overlays on screen" not in t.prompts()[-1]
    asyncio.run(go())


# ── P3.4: daemon <-> HUD upward events ──
class FakeHud:
    """The HUD child's daemon-side surface (``HudProcess``): upward events are injected via ``fire``."""

    def __init__(self) -> None:
        self._cbs: list[Any] = []
        self.monitor = "DP-3"
        self.alive_and_connected = True
        self.focused: list[str] = []
        self.text_toggles = 0
        self.tts_set: list[bool] = []

    def on_event(self, cb: Any) -> Any:
        self._cbs.append(cb)
        return lambda: None

    def fire(self, ev: dict[str, Any]) -> None:
        for cb in self._cbs:
            cb(ev)

    def on_ack(self, msg: dict[str, Any]) -> None:
        pass

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def set_focused_monitor(self, name: str) -> None:
        self.monitor = name
        self.focused.append(name)

    def toggle_text_input(self, open: bool | None = None) -> None:  # noqa: A002
        self.text_toggles += 1

    def set_tts(self, enabled: bool) -> None:
        self.tts_set.append(enabled)


class FakeEvents:
    def __init__(self) -> None:
        self.listeners: list[Any] = []

    def on_event(self, fn: Any) -> None:
        self.listeners.append(fn)


class FakeProc:
    def __init__(self) -> None:
        self.data = bytearray()
        self.killed = False
        self.closed = False
        self._done = asyncio.Event()
        outer = self

        class Stdin:
            def write(self, b: bytes) -> None:
                outer.data.extend(b)

            async def drain(self) -> None:
                await asyncio.sleep(0)

            def close(self) -> None:
                outer.closed = True
                outer._done.set()

        self.stdin = Stdin()

    def kill(self) -> None:
        self.killed = True
        self._done.set()

    async def wait(self) -> int:
        await self._done.wait()
        return -9 if self.killed else 0


class FakeSpeech:
    """The OpenAI speech stream + pw-play boundary. ``hold`` keeps the stream open (a long reply mid-playback)."""

    def __init__(self, hold: bool = False) -> None:
        self.hold = hold
        self.texts: list[str] = []
        self.procs: list[FakeProc] = []
        self.argv: list[tuple[str, ...]] = []

    async def fetch(self, text: str):  # noqa: ANN201
        self.texts.append(text)
        yield b"\x01\x02" * 100
        if self.hold:
            await asyncio.sleep(30)
        yield b"\x03\x04" * 100

    async def spawn(self, argv: tuple[str, ...]) -> FakeProc:
        self.argv.append(argv)
        p = FakeProc()
        self.procs.append(p)
        return p


class _OpenAIKeys:
    def get(self, provider: str) -> Any:
        from popoff.models.creds import Secret
        return Secret("sk-proj-test-0000000000000000", "test") if provider == "openai" else None


def make_tts(speech: FakeSpeech, spend: SpendMeter | None = None) -> CloudTts:
    tts = CloudTts(_OpenAIKeys(), fetch=speech.fetch, spawn=speech.spawn)  # type: ignore[arg-type]
    if spend is not None:
        tts.on_usage = lambda usd: spend.charge(usd, "tts")
    return tts


def daemon_with_hud(tmp: Path, plans: list[dict[str, Any]], tts: CloudTts | None = None):  # noqa: ANN201
    d, eng, desk, src, stt = make_daemon(tmp, plans)
    hud = FakeHud()
    eng.events = FakeEvents()
    d2 = type(d)(eng, d.voice, d.brain, d.spend, tmp, hud=hud, tts=tts)
    return d2, eng, desk, src, hud


def test_hud_text_submit_drives_the_brain_even_while_muted(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, hud = daemon_with_hud(tmp_path, [plan(s("key", keys=["ctrl", "t"]))])
        await d.start()
        try:
            assert d.muted and not src.running
            hud.fire({"type": "text_submit", "text": "open a new tab"})
            await until(lambda: ("key", "ctrl+t") in desk.calls)
            assert d.muted and not src.running  # typing never opened the mic
            assert 'User says: "open a new tab"' in d.brain.llm.t.prompts()[-1]  # type: ignore[attr-defined]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_hud_stop_mic_and_tts_buttons(tmp_path: Path) -> None:
    async def go() -> None:
        speech = FakeSpeech(hold=True)
        tts = make_tts(speech)
        d, eng, desk, src, hud = daemon_with_hud(tmp_path, [], tts=tts)
        await d.start()
        try:
            hud.fire({"type": "toggle_mute_clicked"})
            await until(lambda: not d.muted and src.running)
            hud.fire({"type": "tts_toggled", "enabled": True})
            assert tts.enabled
            d.brain.say("Here is a long spoken answer.")
            await until(lambda: speech.procs and len(speech.procs[0].data) > 0)
            epoch = eng.epoch.current
            hud.fire({"type": "stop_clicked"})
            assert eng.epoch.current > epoch  # brain.cancel + engine.cancel: input released, turn aborted
            assert speech.procs[0].killed and not tts.speaking  # the reply stopped mid-sentence
            assert kinds(eng.bus, "say")[-1]["text"] == "Stopped"
            hud.fire({"type": "tts_toggled", "enabled": False})
            assert not tts.enabled
            hud.fire({"type": "toggle_mute_clicked"})
            await until(lambda: d.muted and not src.running)
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_ctl_text_input_and_focusedmon_follow(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, hud = daemon_with_hud(tmp_path, [])
        await d.start()
        try:
            r = await send(tmp_path, "text-input")
            assert r["ok"] and hud.text_toggles == 1
            # the socket2 reader thread delivers focusedmon: the bar follows on the daemon loop
            (listener,) = eng.events.listeners
            await asyncio.to_thread(listener, HyprEvent("focusedmon", "DP-1,5", 0.0))
            await until(lambda: hud.focused == ["DP-1"])
            await asyncio.to_thread(listener, HyprEvent("focusedmon", "DP-1,6", 0.0))  # same monitor: no churn
            await asyncio.to_thread(listener, HyprEvent("activewindow", "foot,x", 0.0))
            await asyncio.sleep(0.05)
            assert hud.focused == ["DP-1"]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_hud_dismiss_reaches_the_brain(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, hud = daemon_with_hud(tmp_path, [])
        d.brain.overlays["ring-1"] = "ring 'x'"
        hud.fire({"type": "overlay_dismissed", "id": "ring-1"})
        assert "ring-1" not in d.brain.overlays
    asyncio.run(go())


# ── P3.5: opt-in cloud TTS ──
def test_tts_is_off_by_default_and_never_fetches() -> None:
    async def go() -> None:
        speech = FakeSpeech()
        tts = make_tts(speech)
        assert tts.speak("hello") is None
        assert speech.texts == [] and speech.procs == []
    asyncio.run(go())


def test_tts_streams_pcm_into_the_player_and_charges_spend() -> None:
    async def go() -> None:
        speech = FakeSpeech()
        spend = SpendMeter(1.0)
        tts = make_tts(speech, spend)
        tts.set_enabled(True)
        task = tts.speak("The build passed.")
        assert task is not None
        await task
        (proc,) = speech.procs
        assert bytes(proc.data) == b"\x01\x02" * 100 + b"\x03\x04" * 100 and proc.closed and not proc.killed
        assert speech.argv[0][:2] == ("pw-play", "--raw") and "24000" in speech.argv[0]
        assert spend.by_source["tts"] == pytest.approx(len("The build passed.") * 1.8e-5)
        assert tts.spoken == 1
    asyncio.run(go())


def test_new_reply_supersedes_and_cancel_kills_immediately() -> None:
    async def go() -> None:
        speech = FakeSpeech(hold=True)
        tts = make_tts(speech)
        tts.set_enabled(True)
        tts.speak("first answer")
        await until(lambda: speech.procs and speech.procs[0].data)
        tts.speak("second answer")
        assert speech.procs[0].killed
        await until(lambda: len(speech.procs) == 2 and speech.procs[1].data)
        assert tts.cancel("barge-in") is True and speech.procs[1].killed and not tts.speaking
    asyncio.run(go())


def test_daemon_speaks_replies_only_when_enabled_and_barge_in_mute_stop_it(tmp_path: Path) -> None:
    async def go() -> None:
        speech = FakeSpeech(hold=True)
        tts = make_tts(speech)
        d, eng, desk, src, hud = daemon_with_hud(tmp_path, [plan(say="It is sunny."), plan(say="Still sunny.")],
                                                 tts=tts)
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("what's the weather"))
            await d.brain.drain()
            assert speech.texts == []  # silent visual overlay is the default
            d._final(_utt("read answers out loud"))  # local command: no planner call
            await until(lambda: tts.enabled)
            assert hud.tts_set == [True]
            await until(lambda: speech.texts == ["Voice replies on"])
            d._final(_utt("and now?"))
            await until(lambda: "Still sunny." in speech.texts)
            await until(lambda: speech.procs[-1].data)
            u = _utt("wait")
            u.finals = []
            u.interim = "hey can you"  # user starts talking over the reply
            d._partial(u)
            assert speech.procs[-1].killed and not tts.speaking
            d.brain.say("One more answer here.")
            await until(lambda: speech.procs[-1].data and not speech.procs[-1].killed)
            await d.mute()
            assert speech.procs[-1].killed
            d._command("be quiet", typed=True)
            await until(lambda: not tts.enabled)
            assert len(d.brain.llm.t.payloads) == 2  # type: ignore[attr-defined]  # only the two real questions
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_tts_toggle_without_a_key_flips_the_hud_back(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, hud = daemon_with_hud(tmp_path, [], tts=None)
        hud.fire({"type": "tts_toggled", "enabled": True})
        assert hud.tts_set == [False]
        assert "unavailable" in kinds(eng.bus, "say")[-1]["text"]
    asyncio.run(go())


def test_ctl_tts_commands(tmp_path: Path) -> None:
    async def go() -> None:
        tts = make_tts(FakeSpeech())
        d, eng, desk, src, hud = daemon_with_hud(tmp_path, [], tts=tts)
        await d.start()
        try:
            assert (await send(tmp_path, "tts-on"))["tts"] is True and tts.enabled
            assert (await send(tmp_path, "tts-toggle"))["tts"] is False and not tts.enabled
            st = await send(tmp_path, "status")
            assert st["tts"] == {"available": True, "enabled": False, "speaking": False}
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_json_roundtrip_of_overlay_events_survives_control_socket() -> None:
    # the HUD child receives bus events as JSON over control.sock: overlay payloads must stay serializable
    async def go() -> None:
        b, desk, t, bus = mk([plan(s("annotate", kind="step", number=2, target="the OK button", text="OK"),
                                   s("checklist", items=["a", "b"]))])
        await b.hear("where is ok")
        for ev in bus.history:
            json.dumps(ev.to_json())
    asyncio.run(go())
