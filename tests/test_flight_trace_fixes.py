"""Regressions from an early live flight-recorder trace.

* Step-1 pre-resolution must hand its in-flight decider call to Step 1 (the trace cancelled it at 0.35 s and then
  re-ran the same ``gemini-decision-1`` call: +350 ms dead wait, double bill).
* The loudness gate must learn the room: a static -48 dBFS onset opened on -46..-47 dBFS ambient bursts and churned
  six Gemini Live sessions in 40 s, while speech onsets were -34.4 (normal) and -39.7 (soft) dBFS.
"""
from __future__ import annotations

import array
import asyncio
import math
import random
import time
from typing import Any

from popoff.brain.brain import Outcome, VoiceBrain
from popoff.brain.plan import Plan, Step
from popoff.brain.spend import SpendMeter
from popoff.core.bus import EventBus
from popoff.core.types import Candidate, Intent, Usage
from popoff.hypr.geometry import GRect
from popoff.models.deciders import Choice
from popoff.voice.gate import FRAME_BYTES, RATE, GateConfig, LoudnessGate, rms_dbfs

from .test_council_speed_pass import _FakeDecider, _make_engine_for_direct_click, _SpecDesk

# ── Step-1 pre-resolution hands its in-flight decider call to Step 1 ──


class _SlowDecider(_FakeDecider):
    """The trace's ``gemini-decision-1`` took 330 ms; 0.5 s here is past the old 0.35 s cancel timer."""

    def choose(self, instruction: str, candidates: list[Candidate], _rect: GRect, _cls: str = "") -> Choice:
        self.calls.append(instruction)
        time.sleep(0.5)
        return Choice(self.pick_id, 0.95, "", Usage(model="gemini-decision-1", usd=0.0001))


class _EngineBackedDesk(_SpecDesk):
    """``_SpecDesk`` perception, but Step-1 pre-resolution and clicks go through a real ``DesktopEngine``."""

    def __init__(self, eng: Any) -> None:
        super().__init__()
        self.eng = eng
        self.epoch = eng.epoch
        self.results: list[Any] = []

    async def pre_resolve_step1(self, target: str, epoch: int, **kw: Any) -> bool:
        return bool(await self.eng.pre_resolve_step1(target, epoch, **kw))

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None,
                    **_kw: Any) -> Any:
        res = await self.eng.step(Intent(target, epoch), tier0=False, settle_mode="none", bill=bill)
        self.results.append(res)
        self.clicks.append(target)
        return Outcome(res.ok, res.reason, res.target, res.target_label, "changed", 0.0, acted=res.ok)


def test_step1_consumes_the_inflight_pre_resolution_with_one_decider_call() -> None:
    target = "the archive control in the toolbar"  # no #cid / exact-name hit: the decider must resolve it
    cands = [Candidate(4, "push button", "Archive", GRect(120, 720, 80, 32), actions=("click",)),
             Candidate(5, "push button", "Reply", GRect(220, 720, 80, 32), actions=("click",))]

    async def go() -> None:
        eng, _dec, activated = _make_engine_for_direct_click(cands, read_gen=7)
        dec = _SlowDecider(pick_id=4)
        eng.decider = dec
        desk = _EngineBackedDesk(eng)

        class _StreamingLLM:
            def plan(self, model: Any, _p: str, _i: Any = None, _cp: Any = None, *,
                     on_say: Any = None, on_first_step: Any = None) -> tuple[Plan, Usage]:
                if on_first_step:
                    on_first_step({"op": "click", "target": target})
                time.sleep(0.05)  # the rest of the plan streams while Step 1 pre-resolves
                return Plan(steps=(Step("click", target=target),), say="", done=True), Usage(model.id, 10, 10, 0, 0.0001)

        brain = VoiceBrain(desk, _StreamingLLM(), EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        t = brain.hear("archive this thread")
        assert t is not None
        await t
        await asyncio.sleep(0.6)  # a cancelled pre-resolve's worker thread would still land its call by now
        assert dec.calls == [target]  # ONE paid decider call, not two
        assert len(desk.results) == 1 and desk.results[0].ok
        assert desk.results[0].timings.get("pre_resolved") == 1.0
        assert desk.results[0].timings["decide_ms"] == 0.0
        assert activated == [4]

    asyncio.run(go())


def test_step1_reuses_pre_resolution_across_an_identical_background_reread() -> None:
    """A WarmCache refresh between pre-resolve and Step 1 bumps ``read_gen``; an identical candidate list keeps the
    choice valid (ids/labels/rects unchanged), a changed one does not."""
    cands = [Candidate(4, "push button", "Archive", GRect(120, 720, 80, 32), actions=("click",))]

    async def go() -> None:
        eng, dec, activated = _make_engine_for_direct_click(cands, read_gen=7, decider_pick=4)
        target = "the archive control in the toolbar"
        assert await eng.pre_resolve_step1(target, eng.epoch.current)
        eng.reader.read_gen = 8  # identical re-read
        res = await eng.step(Intent(target, eng.epoch.current), tier0=False, settle_mode="none")
        assert res.ok and res.timings.get("pre_resolved") == 1.0 and dec.calls == [target]
        assert activated == [4]

        dec.calls.clear()
        assert await eng.pre_resolve_step1(target, eng.epoch.current)
        cands[0] = Candidate(4, "push button", "Archive", GRect(400, 720, 80, 32), actions=("click",))  # moved
        eng.reader.read_gen = 9
        res = await eng.step(Intent(target, eng.epoch.current), tier0=False, settle_mode="none")
        assert res.ok and res.timings.get("pre_resolved") is None and dec.calls == [target, target]

    asyncio.run(go())


# ── Adaptive loudness gate vs the trace's room noise ──

def _frame(db: float) -> bytes:
    """One 20 ms frame whose RMS is exactly ``db`` dBFS (250 Hz = 5 whole cycles per frame)."""
    amp = 32768 * 10 ** (db / 20) * math.sqrt(2)
    n = FRAME_BYTES // 2
    return array.array("h", (int(amp * math.sin(2 * math.pi * 250 * i / RATE)) for i in range(n))).tobytes()


def _feed(g: LoudnessGate, levels: list[float]) -> list[str]:
    cache: dict[float, bytes] = {}
    kinds: list[str] = []
    for db in levels:
        f = cache.get(db)
        if f is None:
            f = cache[db] = _frame(db)
        kinds.extend(k for k, _ in g.push(f))
    return kinds


def _trace_room(seconds: float, seed: int = 7) -> list[float]:
    """Room tone like the trace: idle around -54 dBFS, plus 100-240 ms ambient bursts at the onsets the trace
    logged (-47.4 / -46.9 / -46.4 dBFS) peaking at -42.7 dBFS (utt 5's peak), every ~1-3 s."""
    rnd = random.Random(seed)
    out: list[float] = []
    n = int(seconds * 1000 / 20)
    while len(out) < n:
        out += [round(rnd.gauss(-54.0, 1.5), 1) for _ in range(rnd.randint(50, 150))]
        burst = [rnd.choice((-47.4, -46.9, -46.4)) for _ in range(rnd.randint(5, 12))]
        burst[len(burst) // 2] = -42.7
        out += burst
    return out[:n]


def test_adaptive_gate_ignores_trace_room_noise_but_opens_on_normal_and_soft_speech() -> None:
    g = LoudnessGate(GateConfig(threshold_db=-48.0))  # the daemon defaults (adaptive on)
    assert _feed(g, _trace_room(40)) == []
    assert -45.0 < g.threshold <= -38.0
    kinds = _feed(g, [-34.4] * 75 + [-60.0] * 50)  # "Close this YouTube tab." normal speech onset level
    assert kinds.count("start") == 1 and kinds.count("end") == 1
    assert g.last_onset["preroll_ms"] == 400  # nothing clipped
    assert _feed(g, _trace_room(5, seed=8)) == []
    kinds = _feed(g, [-39.7] * 40 + [-60.0] * 50)  # utt 4's soft "YouTube tab." onset
    assert kinds.count("start") == 1


def test_adaptive_gate_converges_on_steady_hum_from_the_first_frame() -> None:
    g = LoudnessGate(GateConfig(threshold_db=-48.0))
    assert _feed(g, [-46.4] * 500) == []  # 10 s of steady hum right after unmute: never opens
    assert abs(g.noise_floor - -46.4) < 0.5
    kinds = _feed(g, [-34.4] * 50 + [-46.4] * 50)
    assert kinds.count("start") == 1 and kinds.count("end") == 1
    kinds = _feed(g, [-36.0] * 50 + [-46.4] * 50)  # softer speech over the same hum still opens (capped onset)
    assert kinds.count("start") == 1


def test_adaptive_gate_learns_a_steady_noise_that_rose_over_the_onset() -> None:
    g = LoudnessGate(GateConfig(threshold_db=-48.0))
    _feed(g, [-64.0] * 100)
    kinds = _feed(g, [-42.0] * 3500)  # a fan at -42 dBFS starts and runs for 70 s
    assert kinds.count("start") == 1 and kinds.count("end") == 1  # one max_len cut, then learned as the floor
    assert "max_len" in g.last_summary["reason"]
    kinds = _feed(g, [-30.0] * 50 + [-42.0] * 50)  # speech over the fan still opens
    assert kinds.count("start") == 1



# ── Closing one browser tab runs at once; closing the window still asks ──

class _KeyDesk(_SpecDesk):
    def __init__(self) -> None:
        super().__init__(win_title="AI Coding Will Prevent Expertise - YouTube")
        self.keys: list[list[str]] = []
        self.fasts: list[tuple[str, dict[str, Any]]] = []

    async def key(self, keys: list[str], epoch: int, **_kw: Any) -> Any:
        self.keys.append(list(keys))
        return Outcome(True, "pressed", acted=True)


def test_close_tab_and_close_window_in_chrome_never_pop_a_confirm_card() -> None:
    class _LLM:
        def __init__(self, step: Step) -> None:
            self.step = step

        def plan(self, model: Any, _p: str, _i: Any = None, _cp: Any = None) -> tuple[Plan, Usage]:
            return Plan(steps=(self.step,), say="", done=True), Usage(model.id, 10, 10, 0, 0.0001)

    async def go() -> None:
        # what Haiku emitted in the live replay: ctrl+w flagged destructive — must still run without asking
        desk = _KeyDesk()
        bus = EventBus()
        tab = Step("key", keys=["ctrl", "w"], destructive=True, label="Close tab")
        brain = VoiceBrain(desk, _LLM(tab), bus, SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        t = brain.hear("close this tab")
        assert t is not None
        await t
        assert desk.keys == [["ctrl", "w"]]
        assert not [e for e in bus.history if e.kind == "confirm"]

        # closing the whole browser window via Ctrl+Shift+W runs at once too
        desk2 = _KeyDesk()
        bus2 = EventBus()
        brain2 = VoiceBrain(desk2, _LLM(Step("key", keys=["ctrl", "shift", "w"], destructive=True)), bus2,
                            SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        t2 = brain2.hear("close the whole browser window")
        assert t2 is not None
        await t2
        assert desk2.keys == [["ctrl", "shift", "w"]]
        assert not [e for e in bus2.history if e.kind == "confirm"]

    asyncio.run(asyncio.wait_for(go(), 10))


# ── Review regression fixes ──

def test_unmute_never_lets_the_first_word_overwrite_the_learned_floor() -> None:
    g = LoudnessGate(GateConfig(threshold_db=-48.0))
    assert _feed(g, [-64.0] * 200) == []  # quiet room learned
    g.reset()  # mute / unmute
    kinds = _feed(g, [-39.7] * 40 + [-64.0] * 50)  # utt 4's soft onset as the very first frames after unmute
    assert kinds.count("start") == 1
    assert g.noise_floor < -60.0
    g.reset()
    # normal speech that dips to -40 dBFS for 0.8 s mid-sentence stays ONE utterance after unmute
    kinds = _feed(g, [-34.4] * 10 + [-40.0] * 40 + [-34.0] * 10 + [-64.0] * 50)
    assert kinds.count("start") == 1 and kinds.count("end") == 1


def test_never_reuses_a_stale_pre_resolution_on_an_unversioned_reader() -> None:
    cands = [Candidate(4, "push button", "Archive", GRect(120, 720, 80, 32), actions=("click",)),
             Candidate(5, "push button", "Delete", GRect(220, 720, 80, 32), actions=("click",))]

    async def go() -> None:
        eng, dec, activated = _make_engine_for_direct_click(cands, read_gen=-1, decider_pick=4)
        target = "the archive control in the toolbar"
        assert await eng.pre_resolve_step1(target, eng.epoch.current)
        # ids now mean different controls; the reader still reports read_gen -1
        cands[:] = [Candidate(4, "push button", "Delete", GRect(220, 720, 80, 32), actions=("click",)),
                    Candidate(5, "push button", "Archive", GRect(120, 720, 80, 32), actions=("click",))]
        dec.pick_id = 5
        res = await eng.step(Intent(target, eng.epoch.current), tier0=False, settle_mode="none")
        assert res.ok and res.timings.get("pre_resolved") is None and dec.calls == [target, target]
        assert activated == [5]  # the fresh choice (Archive), never the stale id 4 (now Delete)

    asyncio.run(go())


class _SliderDesk(_EngineBackedDesk):
    async def set_slider(self, target: str, percent: int | None, epoch: int, gate: Any = None, bill: Any = None,
                         *, delta: int | None = None) -> Any:
        res = await self.eng.set_slider(target, percent, epoch, gate=gate, bill=bill, settle_mode="none", delta=delta)
        self.results.append(res)
        return Outcome(res.ok, res.reason, res.target, res.target_label, "changed", 0.0, acted=res.ok)


def test_slider_step1_consumes_its_pre_resolution_with_one_decider_call() -> None:
    target = "the volume control"
    cands = [Candidate(4, "slider", "Master", GRect(120, 720, 300, 20), value="50%"),
             Candidate(5, "push button", "Mute", GRect(440, 720, 40, 20), actions=("click",))]

    async def go() -> None:
        eng, _dec, _activated = _make_engine_for_direct_click(cands, read_gen=7)
        set_to: list[tuple[int, float]] = []
        eng.reader.set_value = lambda cid, pct: set_to.append((cid, pct)) or "set"  # AT-SPI Value boundary
        dec = _SlowDecider(pick_id=4)
        eng.decider = dec
        desk = _SliderDesk(eng)

        class _StreamingLLM:
            def plan(self, model: Any, _p: str, _i: Any = None, _cp: Any = None, *,
                     on_say: Any = None, on_first_step: Any = None) -> tuple[Plan, Usage]:
                if on_first_step:
                    on_first_step({"op": "slider", "target": target, "amount": 30})
                time.sleep(0.05)
                return Plan(steps=(Step("slider", target=target, amount=30),), say="", done=True), Usage(
                    model.id, 10, 10, 0, 0.0001)

        brain = VoiceBrain(desk, _StreamingLLM(), EventBus(), SpendMeter(5.0), fast_lane=False)  # type: ignore[arg-type]
        t = brain.hear("set the volume to 30 percent")
        assert t is not None
        await t
        await asyncio.sleep(0.6)
        assert dec.calls == [target]  # paid once: the slider step consumed the pre-resolution
        assert len(desk.results) == 1 and desk.results[0].ok
        assert desk.results[0].timings.get("pre_resolved") == 1.0
        assert set_to == [(4, 30.0)]

    asyncio.run(go())


def test_held_ctrl_w_in_a_browser_still_asks() -> None:
    from popoff.brain.plan import needs_confirm
    assert needs_confirm(Step("key", keys=["ctrl", "w"]), "google-chrome", "") is None
    assert needs_confirm(Step("key", keys=["ctrl", "w"], hold_ms=1500), "google-chrome", "") is not None
