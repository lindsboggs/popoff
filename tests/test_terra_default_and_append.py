"""Regression tests for Terra Fast default planner, escalation policy, and multi-field wants_append().

Covers:
1. Default planner = ``terra-priority`` (Terra Fast, ``effort="low"``) across config, VoiceBrain, Daemon, and doctor.
2. Missing-OpenAI-key fallback cleanly degrades to ``haiku`` + ``SONNET`` escalation without failing startup or
   breaking explicit HUD/CLI switching.
3. Escalation policy:
   - ``HAIKU`` + OpenAI key -> upfront complex routing and stuck recovery escalate to ``TERRA_PRIORITY`` (``low``).
   - ``HAIKU`` without OpenAI key -> falls back to ``SONNET``.
   - ``TERRA_PRIORITY`` / ``TERRA`` -> upfront complex turns stay on Terra (never downgrade to ``SONNET`` or bump to
     ``medium`` upfront) while preserving ``prefer_vision`` and ``complex_workflow``; true stuck recovery escalates
     to ``TERRA_PRIORITY_MED`` (``effort="medium"``, ``service_tier="priority"``, never ``ultra``).
4. Multi-field ``wants_append()`` fix (live CL A2 regression): replace steps on one field never inherit ``append``
   from a different clause in the same utterance, while single-step append/continue-typing utterances still append.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from popoff.brain.brain import DeskContext, SpeculativePlan, VoiceBrain, Win
from popoff.brain.llm import (
    HAIKU,
    SONNET,
    TERRA,
    TERRA_PRIORITY,
    TERRA_PRIORITY_MED,
    BrainLLM,
    default_escalation_model,
)
from popoff.brain.perceive import Perception
from popoff.brain.plan import Step, wants_append
from popoff.brain.router import route_initial_model
from popoff.brain.spend import SpendMeter
from popoff.config import DEFAULT_PLANNER, SettingsStore
from popoff.core.bus import EventBus
from popoff.core.session import Session
from popoff.core.types import Frame, GPoint, GRect, Monitor, Usage
from popoff.doctor import format_doctor_table, run_doctor
from popoff.models.creds import KeyStatus, Secret

from .test_brain import FakeDesk, FakeTransport, Keys, kinds, plan, step
from .test_terra_planner_toggle import DualKeys, FakeWS, _make_daemon, _openai_events


def _frame() -> Frame:
    return Frame(b"\xff\xd8\xff\xe0" + b"\x00" * 32, GRect(0, 0, 1280, 720), 1280, 720, "test")


class _PerceivingDesk(FakeDesk):
    def __init__(self, ctx: DeskContext, percept: Perception) -> None:
        super().__init__(ctx=ctx)
        self._percept = percept
        self.needs: list[Any] = []

    async def perceive(self, need: Any) -> Perception:
        self.needs.append(need)
        return self._percept


# ── 1. Default planner & missing-OpenAI-key fallback ──

def test_default_planner_is_terra_priority_and_falls_back_without_openai_key(tmp_path: Path) -> None:
    assert DEFAULT_PLANNER == "terra-priority"

    # VoiceBrain defaults to TERRA_PRIORITY + TERRA_PRIORITY_MED when OpenAI key is present
    llm_dual = BrainLLM(DualKeys(anthropic=True, openai=True), FakeTransport([]))  # type: ignore[arg-type]
    b_dual = VoiceBrain(FakeDesk(), llm_dual, EventBus(), SpendMeter(2.0), fast_lane=False)
    assert b_dual.fast_model == TERRA_PRIORITY
    assert b_dual.fast_model.effort == "low"
    assert b_dual.fast_model.service_tier == "priority"
    assert b_dual.escalation_model == TERRA_PRIORITY_MED

    # VoiceBrain falls back to HAIKU + SONNET when OpenAI key is absent
    llm_ant = BrainLLM(DualKeys(anthropic=True, openai=False), FakeTransport([]))  # type: ignore[arg-type]
    b_ant = VoiceBrain(FakeDesk(), llm_ant, EventBus(), SpendMeter(2.0), fast_lane=False)
    assert b_ant.fast_model == HAIKU
    assert b_ant.escalation_model == SONNET

    # Daemon startup with explicit fast=TERRA_PRIORITY + missing OpenAI key degrades cleanly to haiku and syncs HUD
    async def go() -> None:
        d, _eng, _desk, hud, _rec, _llm = _make_daemon(tmp_path / "no-key", openai_key=False, settings=None)
        d.brain.fast_model = TERRA_PRIORITY  # simulate caller passing Terra without key
        # Re-construct Daemon to exercise startup fallback directly
        from popoff.daemon import Daemon

        d2 = Daemon(d.engine, d.voice, d.brain, d.spend, tmp_path / "no-key-2", hud=hud)
        assert d2.planner == "haiku"
        assert d2.brain.fast_model == HAIKU
        assert d2.brain.escalation_model == SONNET
        assert hud is not None and hud.planners[-1] == "haiku"

    asyncio.run(go())


# ── 2. Escalation policy: Haiku -> Terra Fast, Terra Fast -> never Sonnet upfront / Terra Med on stuck ──

def test_default_escalation_model_matrix() -> None:
    assert default_escalation_model(HAIKU, has_openai=True) == TERRA_PRIORITY
    assert default_escalation_model(HAIKU, has_openai=False) == SONNET
    assert default_escalation_model(TERRA_PRIORITY, has_openai=True) == TERRA_PRIORITY_MED
    assert default_escalation_model(TERRA, has_openai=True) == TERRA_PRIORITY_MED
    assert default_escalation_model(TERRA_PRIORITY, has_openai=False) == SONNET
    assert TERRA_PRIORITY_MED.service_tier == "priority"
    assert TERRA_PRIORITY_MED.effort == "medium"


def test_haiku_with_openai_key_escalates_upfront_and_on_stuck_to_terra_priority() -> None:
    ctx = DeskContext(
        Win("code", "app.py - VS Code", "1", "0x1"),
        "DP-3",
        [Win("code", "app.py - VS Code", "1", "0x1"), Win("discord", "Discord", "2", "0x2")],
    )

    # 1) Upfront complex routing: Haiku -> TERRA_PRIORITY (not Sonnet!) when OpenAI key is available
    async def go_upfront() -> None:
        ws_sent: list[dict[str, Any]] = []

        def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
            ws = FakeWS([
                _openai_events({"steps": [], "say": "Line 42 dereferences None.", "done": True}, service_tier="fast"),
            ])
            orig_send = ws.send

            def _rec_send(raw: str) -> None:
                ws_sent.append(json.loads(raw))
                orig_send(raw)

            ws.send = _rec_send  # type: ignore[method-assign]
            return ws

        desk = _PerceivingDesk(ctx, Perception(ui=[], ui_count=0, text="TypeError: NoneType", images=[("win", _frame())]))
        t = FakeTransport([])
        llm = BrainLLM(DualKeys(anthropic=True, openai=True), t, ws_connect=_connect)  # type: ignore[arg-type]
        b = VoiceBrain(desk, llm, EventBus(), SpendMeter(2.0), fast=HAIKU, fast_lane=False)
        assert b.escalation_model == TERRA_PRIORITY

        await b.hear("what's wrong with this traceback?")  # type: ignore[misc]
        assert t.payloads == []  # zero Anthropic/Sonnet calls
        assert len(ws_sent) == 1
        assert ws_sent[0]["model"] == "gpt-6.1-terra"
        assert ws_sent[0]["service_tier"] == "priority"
        assert ws_sent[0]["reasoning"]["effort"] == "low"
        assert b.metrics[-1].models == [TERRA_PRIORITY.id]

    asyncio.run(go_upfront())

    # 2) Reactive 2-failure stuck recovery: Haiku (2 rounds) -> TERRA_PRIORITY (round 3)
    async def go_reactive() -> None:
        ws_sent: list[dict[str, Any]] = []

        def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
            ws = FakeWS([
                _openai_events({"steps": [{"op": "key", "keys": ["ctrl", "comma"]}], "done": True}, service_tier="fast"),
            ])
            orig_send = ws.send

            def _rec_send(raw: str) -> None:
                ws_sent.append(json.loads(raw))
                orig_send(raw)

            ws.send = _rec_send  # type: ignore[method-assign]
            return ws

        desk = FakeDesk(fail={"the Settings gear"})
        t = FakeTransport([
            plan(step("click", target="the Settings gear")),
            plan(step("click", target="the Settings gear")),
        ])
        llm = BrainLLM(DualKeys(anthropic=True, openai=True), t, ws_connect=_connect)  # type: ignore[arg-type]
        b = VoiceBrain(desk, llm, EventBus(), SpendMeter(2.0), fast=HAIKU, fast_lane=False)
        await b.hear("open settings")  # type: ignore[misc]
        assert [p["model"] for p in t.payloads] == [HAIKU.id, HAIKU.id]
        assert len(ws_sent) == 1
        assert ws_sent[0]["model"] == "gpt-6.1-terra"
        assert ws_sent[0]["service_tier"] == "priority"
        assert ws_sent[0]["reasoning"]["effort"] == "low"
        assert b.metrics[-1].models == [HAIKU.id, HAIKU.id, TERRA_PRIORITY.id]
        assert desk.calls == [("key", "ctrl+comma")]

    asyncio.run(go_reactive())


def test_terra_priority_never_downgrades_to_sonnet_upfront_and_bumps_to_medium_only_on_stuck() -> None:
    ctx = DeskContext(
        Win("code", "app.py - VS Code", "1", "0x1"),
        "DP-3",
        [Win("code", "app.py - VS Code", "1", "0x1"), Win("discord", "Discord", "2", "0x2")],
    )

    # Even if frontier=SONNET or frontier=TERRA_PRIORITY_MED is passed, route_initial_model keeps TERRA_PRIORITY
    # on Round 1 (no Sonnet downgrade, no upfront medium bump) while preserving prefer_vision + complex_workflow.
    for frontier in (SONNET, TERRA_PRIORITY_MED, TERRA_PRIORITY):
        rd = route_initial_model("what's wrong with this traceback?", ctx, fast=TERRA_PRIORITY, frontier=frontier)
        assert not rd.use_frontier
        assert rd.model == TERRA_PRIORITY
        assert rd.reason == "diagnosis"
        assert rd.prefer_vision is True
        assert rd.complex_workflow is True

        rd_std = route_initial_model("summarize this page", ctx, fast=TERRA, frontier=frontier)
        assert not rd_std.use_frontier
        assert rd_std.model == TERRA
        assert rd_std.prefer_vision is True
        assert rd_std.complex_workflow is True

    # End-to-end upfront complex turn on TERRA_PRIORITY: stays on effort="low" AND attaches Round-1 screenshot!
    async def go_upfront() -> None:
        ws_sent: list[dict[str, Any]] = []

        def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
            ws = FakeWS([
                _openai_events({"steps": [], "say": "Cleaned up.", "done": True}, service_tier="fast"),
            ])
            orig_send = ws.send

            def _rec_send(raw: str) -> None:
                ws_sent.append(json.loads(raw))
                orig_send(raw)

            ws.send = _rec_send  # type: ignore[method-assign]
            return ws

        desk = _PerceivingDesk(ctx, Perception(ui=["#1 entry 'Body'"], ui_count=1, text="draft text",
                                               images=[("win", _frame())]))
        llm = BrainLLM(DualKeys(anthropic=True, openai=True), FakeTransport([]), ws_connect=_connect)  # type: ignore[arg-type]
        b = VoiceBrain(desk, llm, EventBus(), SpendMeter(2.0), fast=TERRA_PRIORITY, fast_lane=False)
        await b.hear("rewrite this paragraph to sound more concise")  # type: ignore[misc]
        assert len(ws_sent) == 1
        assert ws_sent[0]["reasoning"]["effort"] == "low"
        assert ws_sent[0]["service_tier"] == "priority"
        assert b.metrics[-1].models == [TERRA_PRIORITY.id]
        # Round-1 visual capture was still forced for rich_editing even without frontier model switch
        assert desk.needs and desk.needs[0].image is True

    asyncio.run(go_upfront())

    # True stuck recovery on TERRA_PRIORITY: 2 failed rounds -> round 3 escalates to TERRA_PRIORITY_MED (effort="medium")
    async def go_stuck() -> None:
        ws_sent: list[dict[str, Any]] = []

        def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
            ws = FakeWS([
                _openai_events({"steps": [{"op": "click", "target": "the Save button"}], "done": False}, service_tier="fast"),
                _openai_events({"steps": [{"op": "click", "target": "the Save button"}], "done": False}, service_tier="fast"),
                _openai_events({"steps": [{"op": "key", "keys": ["ctrl", "s"]}], "done": True}, service_tier="fast"),
            ])
            orig_send = ws.send

            def _rec_send(raw: str) -> None:
                ws_sent.append(json.loads(raw))
                orig_send(raw)

            ws.send = _rec_send  # type: ignore[method-assign]
            return ws

        desk = FakeDesk(fail={"the Save button"})
        llm = BrainLLM(DualKeys(anthropic=True, openai=True), FakeTransport([]), ws_connect=_connect)  # type: ignore[arg-type]
        b = VoiceBrain(desk, llm, EventBus(), SpendMeter(2.0), fast=TERRA_PRIORITY, fast_lane=False)
        await b.hear("click the Save button")  # type: ignore[misc]
        assert len(ws_sent) == 3
        assert [ev["reasoning"]["effort"] for ev in ws_sent] == ["low", "low", "medium"]
        assert all(ev["service_tier"] == "priority" for ev in ws_sent)
        assert b.metrics[-1].models == [TERRA_PRIORITY.id, TERRA_PRIORITY.id, TERRA_PRIORITY_MED.id]
        assert desk.calls == [("key", "ctrl+s")]

    asyncio.run(go_stuck())


def test_doctor_reports_terra_default_and_haiku_fallback(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    sess = Session({"HYPRLAND_INSTANCE_SIGNATURE": "sig", "XDG_RUNTIME_DIR": str(tmp_path)}, False, "test")

    class _FakeIPC:
        lua_mode = True
        def json(self, what: str) -> Any:
            return {"tag": "v0.56.2"}
        def option(self, name: str) -> Any:
            return {"int": 1}
        def monitors(self) -> list[Monitor]:
            return [Monitor("DP-3", GRect(0, 0, 2560, 1440), 0, 1.0, True, "1")]
        def cursor(self) -> GPoint:
            return GPoint(10, 10)
        def clients(self) -> list[Any]:
            return []

    class _KeysWithStatus:
        def __init__(self, *, openai: bool) -> None:
            self._openai = openai
        def status(self) -> list[KeyStatus]:
            return [
                KeyStatus("google", True, "fake:google"),
                KeyStatus("anthropic", True, "fake:anthropic"),
                KeyStatus("openai", self._openai, "fake:openai" if self._openai else ""),
            ]
        def get(self, p: str) -> Secret | None:
            if p == "openai" and not self._openai:
                return None
            return Secret("sk-fake-000000000000", f"fake:{p}")

    def _run(openai: bool) -> dict[str, Any]:
        return run_doctor(
            sess,
            config_root=cfg_dir,
            home=tmp_path,
            probe_wayland=lambda _e: ({"zwlr_screencopy_manager_v1"}, ""),
            probe_gtk=lambda: (True, True, "ok"),
            probe_cmd=lambda _a, _e, _t: (True, "ok"),
            which_fn=lambda tool: f"/usr/bin/{tool}",
            access_fn=lambda _p, _m: True,
            key_store=_KeysWithStatus(openai=openai),
            ipc_factory=lambda _s: _FakeIPC(),
            a11y_enabled_fn=lambda _s: True,
            discover_keyboards_fn=lambda: [],
        )

    # 1) With OpenAI key: default planner is terra-priority, escalation is TERRA_PRIORITY_MED
    rep_oai = _run(openai=True)
    assert rep_oai["config_files"]["planner"] == "terra-priority"
    assert rep_oai["config_files"]["effective_planner"] == "terra-priority"
    assert rep_oai["config_files"]["planner_model"] == TERRA_PRIORITY.id
    assert rep_oai["config_files"]["escalation_model"] == TERRA_PRIORITY_MED.id
    table_oai = format_doctor_table(rep_oai)
    assert TERRA_PRIORITY.id in table_oai and TERRA_PRIORITY_MED.id in table_oai

    # 2) Without OpenAI key: cleanly reports fallback to haiku + SONNET escalation
    rep_no_oai = _run(openai=False)
    assert rep_no_oai["config_files"]["planner"] == "terra-priority"
    assert rep_no_oai["config_files"]["effective_planner"] == "haiku"
    assert rep_no_oai["config_files"]["planner_model"] == HAIKU.id
    assert rep_no_oai["config_files"]["escalation_model"] == SONNET.id
    table_no_oai = format_doctor_table(rep_no_oai)
    assert "fallback" in table_no_oai and SONNET.id in table_no_oai

    # 3) Explicit haiku config with OpenAI key: reports haiku + TERRA_PRIORITY escalation
    SettingsStore(cfg_dir / "config.json").set_planner("haiku")
    rep_haiku = _run(openai=True)
    assert rep_haiku["config_files"]["effective_planner"] == "haiku"
    assert rep_haiku["config_files"]["escalation_model"] == TERRA_PRIORITY.id


# ── 3. Multi-field wants_append() bug fix (CL A2) ──

@pytest.mark.parametrize("said,step_obj,target,want", [
    # Exact CL A2 utterance: Title replaces, Notes appends (even when model leaves append=False on both!)
    (
        "Set the title to Q3 roadmap and add 'call mom at six' to the end of the notes. Don't save yet.",
        Step("type", text="Q3 roadmap", append=False),
        "entry 'Title'",
        False,
    ),
    (
        "Set the title to Q3 roadmap and add 'call mom at six' to the end of the notes. Don't save yet.",
        Step("type", text="call mom at six", append=False),
        "entry 'Notes'",
        True,
    ),
    # Even without target hint, clause matching separates Title from Notes cleanly
    (
        "Set the title to Q3 roadmap and add 'call mom at six' to the end of the notes. Don't save yet.",
        Step("type", text="Q3 roadmap", append=False),
        "",
        False,
    ),
    (
        "Set the title to Q3 roadmap and add 'call mom at six' to the end of the notes. Don't save yet.",
        Step("type", text="call mom at six", append=False),
        "",
        True,
    ),
    # Reversed clause order: Notes append first, Title replace second
    (
        "Add 'call mom at six' to the end of the notes and set the title to Q3 roadmap.",
        Step("type", text="call mom at six", append=False),
        "entry 'Notes'",
        True,
    ),
    (
        "Add 'call mom at six' to the end of the notes and set the title to Q3 roadmap.",
        Step("type", text="Q3 roadmap", append=False),
        "entry 'Title'",
        False,
    ),
    # Comma-separated multi-field command
    (
        "Set the title to Q3 roadmap, add 'call mom at six' to the end of the notes",
        Step("type", text="Q3 roadmap", append=False),
        "entry 'Title'",
        False,
    ),
    (
        "Set the title to Q3 roadmap, add 'call mom at six' to the end of the notes",
        Step("type", text="call mom at six", append=False),
        "entry 'Notes'",
        True,
    ),
    # LLM-normalized text ("6" vs spoken "six") still scopes cleanly via token + target overlap
    (
        "Set the title to Q3 roadmap and add 'call mom at six' to the end of the notes.",
        Step("type", text="\ncall mom at 6", append=False),
        "entry 'Notes'",
        True,
    ),
    (
        "Set the title to Q3 roadmap and add 'call mom at six' to the end of the notes.",
        Step("type", text="Q3 Roadmap!", append=False),
        "entry 'Title'",
        False,
    ),
    # Identical text typed into two different fields disambiguated by target
    (
        "Set the title to hello and append hello to the notes",
        Step("type", text="hello", append=False),
        "entry 'Title'",
        False,
    ),
    (
        "Set the title to hello and append hello to the notes",
        Step("type", text="hello", append=False),
        "entry 'Notes'",
        True,
    ),
    # Single-step append / continue-typing utterances still append properly
    ("add 'call mom at six' to the end", Step("type", text="call mom at six"), "", True),
    ("append 'call mom at six'", Step("type", text="call mom at six"), "", True),
    ("continue typing hello world", Step("type", text="hello world"), "", True),
    ("keep typing hello world", Step("type", text="hello world"), "", True),
    ("click Notes and continue typing hello world", Step("type", text="hello world"), "entry 'Notes'", True),
    ("add bread and milk to the end of the notes", Step("type", text="bread and milk"), "entry 'Notes'", True),
    ("keep what's in the notes and type call mom at six", Step("type", text="call mom at six"), "entry 'Notes'", True),
    ("go to the end of the notes and type call mom at six", Step("type", text="call mom at six"), "entry 'Notes'", True),
    ("at the end of the notes, add call mom at six", Step("type", text="call mom at six"), "entry 'Notes'", True),
    # Review repros: single-field append with "and"/"then"/"," in payload + non-verbatim punctuation/formatting
    ("append eggs and bacon", Step("type", text=", eggs and bacon"), "", True),
    ("append eggs and bacon", Step("type", text="eggs and bacon."), "", True),
    ("add eggs and bacon to the list", Step("type", text="eggs, bacon"), "entry 'List'", True),
    ("add milk and eggs to my shopping list", Step("type", text="milk, eggs"), "entry 'Shopping list'", True),
    ("append buy milk then call mom", Step("type", text="Buy milk, then call mom."), "", True),
    ("add thanks and regards at the end", Step("type", text="Thanks and regards,"), "", True),
    ("continue typing and then we went home", Step("type", text="And then we went home."), "", True),
    # Word-boundary guard + prepositional lead-in multi-field clause
    ("append a", Step("type", text="a"), "", True),
    ("Set the title to Q3 roadmap and in the notes add call mom at six to the end", Step("type", text="Q3 roadmap"), "entry 'Title'", False),
    ("Set the title to Q3 roadmap and in the notes add call mom at six to the end", Step("type", text="call mom at six"), "entry 'Notes'", True),
    # Explicit step.append=True always wins
    ("set the title to Q3 roadmap", Step("type", text="Q3 roadmap", append=True), "entry 'Title'", True),
    # Append words inside the typed text itself never trigger false append
    ("set the title to add to cart", Step("type", text="add to cart"), "entry 'Title'", False),
    ("click Search and type append mode", Step("type", text="append mode"), "entry 'Search'", False),
])
def test_wants_append_multi_field_and_single_step_cases(
    said: str, step_obj: Step, target: str, want: bool
) -> None:
    assert wants_append(step_obj, said, target=target) is want


def test_brain_cl_a2_multi_field_replace_then_append_end_to_end() -> None:
    """End-to-end VoiceBrain verification of live CL A2: Title gets 'replace', Notes gets 'append'."""
    async def go() -> None:
        utterance = "Set the title to Q3 roadmap and add 'call mom at six' to the end of the notes. Don't save yet."

        # Even if the planner omits append=True on the second step, Title must still replace and Notes must append
        p_both_false = plan(
            step("click", target="#5 Title"),
            step("type", text="Q3 roadmap"),
            step("click", target="#7 Notes"),
            step("type", text="call mom at six"),
        )
        desk = FakeDesk(labels={"#5 Title": "entry 'Title'", "#7 Notes": "entry 'Notes'"})
        t = FakeTransport([p_both_false])
        b = VoiceBrain(desk, BrainLLM(Keys(), t), EventBus(), SpendMeter(1.0), fast_lane=False)  # type: ignore[arg-type]
        await b.hear(utterance)  # type: ignore[misc]
        assert desk.calls == [
            ("click", "#5 Title"),
            ("type", "Q3 roadmap"),
            ("click", "#7 Notes"),
            ("type", "call mom at six"),
        ]
        assert desk.type_modes == ["replace", "append"]

        # Reversed order (append Notes, then replace Title) also preserves per-field mode
        p_rev = plan(
            step("click", target="#7 Notes"),
            step("type", text="call mom at six", append=True),
            step("click", target="#5 Title"),
            step("type", text="Q3 roadmap"),
        )
        desk2 = FakeDesk(labels={"#5 Title": "entry 'Title'", "#7 Notes": "entry 'Notes'"})
        t2 = FakeTransport([p_rev])
        b2 = VoiceBrain(desk2, BrainLLM(Keys(), t2), EventBus(), SpendMeter(1.0), fast_lane=False)  # type: ignore[arg-type]
        await b2.hear("Add 'call mom at six' to the end of the notes and set the title to Q3 roadmap.")  # type: ignore[misc]
        assert desk2.type_modes == ["append", "replace"]

    asyncio.run(go())


# ── 4. Review fix regressions (speculative prefer_vision + silent default fallback) ──

def test_terra_speculate_never_bypasses_prefer_vision_round1_screenshot() -> None:
    """On Terra Fast, prefer_vision turns (e.g. rich_editing) must not speculate text-only or skip the Round-1 image."""
    ctx = DeskContext(Win("google-chrome", "Application Form", "1", "0x1"), "DP-3",
                      [Win("google-chrome", "Application Form", "1", "0x1")])
    utterance = "fill out this form with my name and address"

    async def go() -> None:
        ws_sent: list[dict[str, Any]] = []

        def _connect(_u: str, _h: dict[str, str], _t: float) -> FakeWS:
            ws = FakeWS([
                _openai_events({"steps": [], "say": "Filled.", "done": True}, service_tier="fast"),
                _openai_events({"steps": [], "say": "Filled again.", "done": True}, service_tier="fast"),
            ])
            orig_send = ws.send

            def _rec_send(raw: str) -> None:
                ws_sent.append(json.loads(raw))
                orig_send(raw)

            ws.send = _rec_send  # type: ignore[method-assign]
            return ws

        class _VisionAwareDesk(FakeDesk):
            read_gen = 7

            def __init__(self) -> None:
                super().__init__(ctx=ctx)
                self.needs: list[Any] = []

            async def perceive(self, need: Any, *, read_only: bool = False) -> Perception:
                self.needs.append((need, read_only))
                imgs = [("win", _frame())] if need.image else []
                return Perception(
                    ui=["#1 entry 'Name'"], ui_count=1, ui_read_gen=self.read_gen, ui_window="0x1",
                    text="Name / Address" if need.text else "", images=imgs,
                )

        desk = _VisionAwareDesk()
        llm = BrainLLM(DualKeys(anthropic=True, openai=True), FakeTransport([]), ws_connect=_connect)  # type: ignore[arg-type]
        b = VoiceBrain(desk, llm, EventBus(), SpendMeter(2.0), fast_lane=False, speculative_planning=True)
        assert b.fast_model == TERRA_PRIORITY

        # 1) speculate() refuses to run a blind text-only call on prefer_vision turns
        spec = await b.speculate(utterance)
        assert spec is None
        assert ws_sent == []

        # 2) hear() forces Round-1 visual perception and attaches the screenshot to the planner request
        await b.hear(utterance)  # type: ignore[misc]
        assert len(ws_sent) == 1
        content = ws_sent[0]["input"][0]["content"]
        assert any(part.get("type") == "input_image" for part in content), content
        assert desk.needs and desk.needs[-1][0].image is True

        # 3) Defense-in-depth: even if a text-only speculative plan was somehow cached, _turn() discards it for prefer_vision
        import time as _time
        from popoff.brain.plan import Plan
        from popoff.voice.turn_decider import normalize_turn_text

        b._spec_plan = SpeculativePlan(
            norm_text=normalize_turn_text(utterance),
            raw_text=utterance,
            model_id=TERRA_PRIORITY.id,
            plan=Plan("stale blind", [], True),
            usage=Usage(),
            percept=Perception(ui=["#1 entry 'Name'"], ui_count=1, ui_read_gen=7, ui_window="0x1", images=[]),
            ctx=ctx,
            window_address="0x1",
            window_title="Application Form",
            read_gen=7,
            created_at=_time.monotonic(),
        )
        await b.hear(utterance)  # type: ignore[misc]
        assert len(ws_sent) == 2
        content2 = ws_sent[1]["input"][0]["content"]
        assert any(part.get("type") == "input_image" for part in content2), content2

    asyncio.run(go())


def test_missing_openai_key_startup_silent_without_explicit_config_but_warns_when_explicit(tmp_path: Path) -> None:
    """Missing OpenAI key with no config.json (or no planner key) falls back silently to Haiku; explicit Terra warns."""
    # 1) No config.json at all -> silent fallback to haiku, zero say cards, zero failed daemon.planner records
    store_missing = SettingsStore(tmp_path / "missing" / "config.json")
    d1, eng1, _desk1, hud1, rec1, _llm1 = _make_daemon(tmp_path / "r1", openai_key=False, settings=store_missing)
    assert d1.planner == "haiku" and d1.brain.fast_model == HAIKU and d1.brain.escalation_model == SONNET
    assert hud1 is not None and hud1.planners[-1] == "haiku"
    assert kinds(eng1.bus, "say") == []
    assert not any(k == "daemon.planner" and ev.get("ok") is False for k, ev in rec1.events)

    # 2) config.json exists with action_speed only (no explicit "planner" key) -> still silent fallback
    cfg_no_planner = tmp_path / "no-planner" / "config.json"
    cfg_no_planner.parent.mkdir(parents=True, exist_ok=True)
    cfg_no_planner.write_text(json.dumps({"action_speed": "fast"}))
    store_no_planner = SettingsStore(cfg_no_planner)
    d2, eng2, _desk2, hud2, rec2, _llm2 = _make_daemon(tmp_path / "r2", openai_key=False, settings=store_no_planner)
    assert d2.planner == "haiku" and d2.action_speed == "fast"
    assert hud2 is not None and hud2.planners[-1] == "haiku"
    assert kinds(eng2.bus, "say") == []
    assert not any(k == "daemon.planner" and ev.get("ok") is False for k, ev in rec2.events)

    # 3) config.json explicitly saved "terra-priority" (or "terra") -> degrades to haiku AND notifies clearly
    for explicit in ("terra", "terra-priority"):
        store_exp = SettingsStore(tmp_path / f"exp-{explicit}" / "config.json")
        store_exp.set_planner(explicit)
        d3, eng3, _desk3, hud3, rec3, _llm3 = _make_daemon(tmp_path / f"r3-{explicit}", openai_key=False, settings=store_exp)
        assert d3.planner == "haiku" and d3.brain.fast_model == HAIKU
        assert hud3 is not None and hud3.planners[-1] == "haiku"
        assert any("no OpenAI key" in ev["text"] for ev in kinds(eng3.bus, "say"))
        assert any(k == "daemon.planner" and ev.get("reason") == "no_openai_key" for k, ev in rec3.events)
