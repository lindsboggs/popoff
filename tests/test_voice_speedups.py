"""Unit & safety regression tests for the 4 low-latency voice speedups:
1. Direct Tier 0 & Direct Tier 1 Click fast-lanes (with strict safety, multi-clause, chatter & state guards)
2. Warm active-window observation cache (hit, TTL, window/rect/act/socket2 invalidation, zero CPU while muted)
3. Early async pre-warm on live partial speech (coalescing, non-blocking, Chrome tab cache, 700 ms silence window)
4. Compound action fast-settle (focus readiness, barge-in hold & epoch cancel between chained steps, GrimSource)
"""
from __future__ import annotations

import asyncio
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from popoff.a11y.reader import ReadResult
from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.takeover import TakeoverWatch
from popoff.brain.brain import DeskContext, EngineDesk, Outcome, VoiceBrain, Win
from popoff.brain.fastlane import fast_settle_mode, match_direct_click
from popoff.brain.llm import BrainLLM
from popoff.brain.plan import Step
from popoff.brain.spend import SpendMeter
from popoff.capture.grim import GrimSource
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, FastPath, GPoint, GRect, Intent, Monitor, TypeText, Usage
from popoff.core.warm import WarmCache
from popoff.daemon import Daemon, DaemonConfig
from popoff.hypr.events import HyprEvent
from popoff.hypr.geometry import Layout
from popoff.models.deciders import Choice
from popoff.tier0.chrome import ChromeBridge
from popoff.tier0.router import Tier0Router
from popoff.voice.audio import PcmSource
from popoff.voice.gate import LoudnessGate
from popoff.voice.pipeline import VoicePipeline
from popoff.voice.stt import Utterance

from .conftest import SAMPLE_MONITORS, FakeHypr
from .test_brain import FakeDesk, FakeTransport, Keys, kinds, make, plan, step, until
from .test_desktop_qa import FakeField, reader, text_engine
from .test_daemon_hud import FakeEngine, make_daemon
from .test_omarchy_controls import _make_desktop_dir
from .test_voice import FakeStt, quiet

NESTED = Session({"XDG_RUNTIME_DIR": "/tmp/pp-test", "HYPRLAND_INSTANCE_SIGNATURE": "nested"}, False, "nested")
HOST = Session({"XDG_RUNTIME_DIR": "/run/user/1000", "HYPRLAND_INSTANCE_SIGNATURE": "host"}, True, "host")


# ══════════════════════════════════════════════════════════════════════════════
# 1. DIRECT TIER 0 FAST-LANE (positive matches + strict negative guards)
# ══════════════════════════════════════════════════════════════════════════════

def _tier0_fixture(tmp_path: Path, layout: Layout) -> tuple[Tier0Router, FakeHypr]:
    app_dir = _make_desktop_dir(tmp_path)
    clients = [
        Client("0xchr", 10, "google-chrome", "GitHub - Google Chrome", GRect(0, 600, 2000, 1200), "1", 0, False, 0),
        Client("0xcalc", 11, "omacalc", "Omacalc", GRect(5200, 100, 400, 500), "11", 1, False, 1),
    ]
    hypr = FakeHypr(layout, clients)
    router = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[app_dir])  # type: ignore[arg-type]
    return router, hypr


@pytest.mark.parametrize("text,want_name,want_subset", [
    ("switch to workspace 2", "workspace", {"id": 2}),
    ("Hey PopOff, switch to workspace 3.", "workspace", {"id": 3}),
    ("focus Chrome", "focus_window", {"address": "0xchr"}),
    ("switch to calculator", "focus_window", {"address": "0xcalc"}),
    ("move calculator to the left monitor", "move_window", {"app": "calculator", "monitor": "left monitor"}),
    ("move this window to workspace 4", "move_window", {"workspace": 4}),
    ("open calculator on the ultrawide", "launch_app", {"app": "calculator", "monitor": "ultrawide"}),
    ("switch to the Docs tab in Chrome", "switch_tab", {"query": "Docs"}),
    ("switch to the third tab in Chrome", "switch_tab", {"query": "third"}),
    ("switch to tab 2", "switch_tab", {"index": 2}),
    ("switch to the next tab", "switch_tab", {"query": "next"}),
    ("volume 50", "set_volume", {"percent": 50}),
    ("set volume to 80 percent", "set_volume", {"percent": 80}),
    ("mute", "mute", {"mute": True}),
    ("please unmute", "mute", {"mute": False}),
    ("fullscreen", "window_action", {"action": "fullscreen"}),
    ("float this window", "window_action", {"action": "float"}),
    ("split", "window_action", {"action": "split"}),
])
def test_tier0_direct_matches_unambiguous_single_clause_commands(
    tmp_path: Path, layout: Layout, text: str, want_name: str, want_subset: dict[str, Any]
) -> None:
    router, _ = _tier0_fixture(tmp_path, layout)
    fp = router.match_direct(text, epoch=7)
    assert fp is not None, f"expected direct match for {text!r}"
    assert fp.name == want_name and fp.epoch == 7
    for k, v in want_subset.items():
        assert fp.args.get(k) == v


@pytest.mark.parametrize("text", [
    # Conversational / side chatter
    "I told him to switch to Chrome yesterday",
    "he set the volume to 50 earlier",
    "can you switch to workspace 2?",
    "she asked me to switch to the Docs tab",
    "we should move calculator to the left monitor",
    "I think I'll mute the audio",
    "did you open calculator?",
    # Multi-clause utterances
    "switch to workspace 2 and open Chrome",
    "switch to Chrome, then click Save",
    "move calculator to left monitor and fullscreen",
    "volume 50 and mute",
    "focus Chrome, type hello",
    # Destructive / close
    "close this window",
    "close calculator",
    "kill Chrome",
    "send calculator to workspace 2",
    "delete workspace 2",
    # Steering / corrections
    "actually switch to Chrome",
    "no, switch to workspace 2",
    # Unresolved window / monitor / generic UI nouns
    "focus nonexistentapp",
    "move nonexistentapp to left monitor",
    "move calculator to projector",
    "open settings",
])
def test_tier0_direct_rejects_chatter_multiclause_destructive_and_ambiguous(
    tmp_path: Path, layout: Layout, text: str
) -> None:
    router, _ = _tier0_fixture(tmp_path, layout)
    assert router.match_direct(text, epoch=1) is None, f"must NOT direct-match {text!r}"


def test_brain_executes_tier0_direct_without_calling_haiku_and_records_history(
    tmp_path: Path, layout: Layout
) -> None:
    router, hypr = _tier0_fixture(tmp_path, layout)

    class _FakeEv:
        def wait_quiet(self, *a: Any, **k: Any) -> tuple[float, bool]:
            return 0.0, True

    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = HOST, hypr, EventBus(), EpochClock()
    e.events = _FakeEv()  # type: ignore[assignment]
    e.actuator = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = router
    e.state, e._last_obs, e._text_field = "idle", None, None

    async def go() -> None:
        desk = EngineDesk(e, dry=False)
        t = FakeTransport([plan(step("ask", text="should not be called"))])
        b = VoiceBrain(desk, BrainLLM(Keys(), t), e.bus, SpendMeter(1.0))  # type: ignore[arg-type]
        await b.hear("switch to workspace 2")  # type: ignore[misc]
        assert t.payloads == []  # Haiku NEVER called!
        assert any("workspace" in d and "2" in d for d in hypr.dispatched)
        assert len(b.history) == 1 and b.history[0].said == "switch to workspace 2"
        assert b.metrics[-1].outcome == "done" and b.metrics[-1].models == ["tier0-fast"]
        assert b.metrics[-1].first_action_ms is not None and b.metrics[-1].first_action_ms < 200
        assert any(ev["phrase"] == "Switching to workspace 2" for ev in kinds(e.bus, "action"))
    try:
        asyncio.run(go())
    finally:
        e.watch.close()


# ══════════════════════════════════════════════════════════════════════════════
# 1B. DIRECT TIER 1 CLICK FAST-LANE (positive, negative, gate, fallback, history)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("text,want", [
    ("click Save changes", "Save changes"),
    ("Click the Save changes button.", "the Save changes button"),
    ("click on Export my data", "Export my data"),
    ("press Cancel", "Cancel"),
    ("hit 7", "7"),
    ("Hey PopOff, click Notifications!", "Notifications"),
    ("please click the bell", "the bell"),
])
def test_direct_click_matches_clean_single_clicks(text: str, want: str) -> None:
    assert match_direct_click(text) == want


@pytest.mark.parametrize("text", [
    # Side chatter
    "I told him to click Save",
    "can you click Save?",
    "click Save?",
    "don't click Save",
    "yeah click Save",
    # Multi-clause / compound
    "click Save and close",
    "Click the name field, type Alex Johnson, and click Save changes",
    "click Save then Cancel",
    "click Save, click Cancel",
    "click Save... no wait, actually click Cancel",
    # Destructive
    "click Delete account",
    "click Send",
    "click Submit",
    "click Reset all preferences",
    "click Log out",
    "click Buy now",
    "click Close tab",
    "click Nuke account",
    # Relative / steering / pronouns
    "no, click the one below it",
    "click the one below it",
    "click the other Save button",
    "click Export instead",
    "click it",
    "click that",
    "click the third one",
    "click Save above",
    "click the tiny gray dot in the bottom right corner",
    # Keyboard keys after press/hit
    "press enter",
    "hit escape",
    "press space",
    "press ctrl c",
    "press the enter key",
    "hit tab",
    "press F5",
])
def test_direct_click_rejects_unsafe_relative_chatter_multiclause_and_keys(text: str) -> None:
    assert match_direct_click(text) is None, f"must NOT direct-click {text!r}"


def test_direct_click_rejects_reply_in_chat_and_press_in_terminal() -> None:
    assert match_direct_click("click Reply", app="discord", title="Discord | #general") is None
    assert match_direct_click("click Settings", app="discord", title="Discord | #general") == "Settings"
    assert match_direct_click("press 7", app="ghostty", title="zsh") is None


def test_brain_direct_click_skips_haiku_records_history_and_enables_followup_steer() -> None:
    async def go() -> None:
        b, desk, t, bus = make([plan(step("click", target="the button below Save changes"))])
        await b.hear("click Save changes")  # type: ignore[misc]
        assert t.payloads == []  # zero Haiku calls!
        assert desk.calls == [("click", "Save changes")]
        assert b.last_target is not None and "Save changes" in b.last_target[0]
        assert b.metrics[-1].models == ["fast-click"] and b.metrics[-1].outcome == "done"
        # Follow-up relative steer MUST go to Haiku AND see the fast-lane click in Recent history + Last target!
        await b.hear("no, the one below it")  # type: ignore[misc]
        assert len(t.payloads) == 1
        assert "click Save changes" in t.prompts()[0] and "Last target:" in t.prompts()[0]
    asyncio.run(go())


def test_brain_direct_click_still_gates_disguised_destructive_element_and_respects_budget() -> None:
    async def go() -> None:
        # Resolved-element destructive gate still triggers even when Haiku was skipped!
        desk = FakeDesk(labels={"the blue arrow": "push button 'Send'"})
        b, desk, t, bus = make([], desk)
        task = b.hear("click the blue arrow")
        await until(lambda: b.confirming)
        assert t.payloads == [] and desk.calls == []
        assert kinds(bus, "confirm")[0]["action"] == "Send"
        b.hear("yes")
        await task
        assert desk.calls == [("click", "the blue arrow")]

        # Spend cap still blocks engine step and mutes in fast-lane with 0 Haiku calls!
        b2, desk2, t2, bus2 = make([], cap=0.005)
        muted: list[bool] = []
        b2.on_budget = lambda: muted.append(True)
        await b2.hear("click Save changes")  # type: ignore[misc]
        assert muted == [True] and t2.payloads == [] and desk2.calls == []
        assert kinds(bus2, "metrics")[-1]["outcome"] == "budget"
    asyncio.run(go())


def test_brain_direct_click_falls_back_to_haiku_once_on_miss() -> None:
    async def go() -> None:
        desk = FakeDesk(fail={"Save changes"})
        b, desk, t, bus = make([plan(step("key", keys=["ctrl", "s"]))], desk)
        await b.hear("click Save changes")  # type: ignore[misc]
        assert len(t.payloads) == 1
        assert "FAILED (target not found)" in t.prompts()[0]
        assert desk.calls == [("key", "ctrl+s")]
        assert b.metrics[-1].outcome == "done"
    asyncio.run(go())


def test_confirm_active_and_mid_turn_steer_never_bypass_brain() -> None:
    async def go() -> None:
        # While confirming: "click Export my data" declines confirm and routes through Haiku (NOT fast-lane).
        b, desk, t, _ = make([
            plan(step("click", target="the Delete account button", destructive=True)),
            plan(step("click", target="Export via planner")),
        ])
        b.hear("delete my account")
        await until(lambda: b.confirming)
        t2 = b.hear("click Export my data")
        assert t2 is not None
        await t2
        assert len(t.payloads) == 2
        assert desk.calls == [("click", "Export via planner")]

        # Mid-turn follow-up: while busy, "click Cancel" never runs on top of the running turn (fast lane or not):
        # it is queued and only runs once that turn has finished.
        desk_slow = FakeDesk(delay=0.25)
        b2, desk_slow, t_steer, _ = make([
            plan(step("scroll", amount=5), step("scroll", amount=5)),
            plan(step("click", target="Cancel via planner")),
        ], desk_slow)
        first = b2.hear("scroll down a lot")
        await asyncio.sleep(0.05)
        second = b2.hear("click Cancel")
        assert second is not None and first is not None
        await asyncio.sleep(0.1)
        assert desk_slow.calls == []  # A still on its first step; B has not jumped in
        await second
        assert desk_slow.calls[:2] == [("scroll", 5), ("scroll", 5)]
        assert desk_slow.calls[2] == ("click", "Cancel")  # then B, on a fresh turn (its own fast lane)
    asyncio.run(go())


# ══════════════════════════════════════════════════════════════════════════════
# 2. WARM ACTIVE-WINDOW CACHE
# ══════════════════════════════════════════════════════════════════════════════

class _CountingReader:
    def __init__(self, cands: list[Candidate] | None = None, delay_s: float = 0.0) -> None:
        self.cands = cands or [Candidate(0, "push button", "Save changes", GRect(5200, 700, 120, 32), actions=("click",))]
        self.delay_s = delay_s
        self.calls = 0
        self.read_gen = 0
        self.focused_checks = 0
        self._node = object()

    def read(self, client: Client, wake: bool = True) -> ReadResult:
        if self.delay_s:
            time.sleep(self.delay_s)
        self.calls += 1
        self.read_gen += 1
        return ReadResult(list(self.cands), len(self.cands), f"h-{client.address}-{self.calls}", 45.0, 1)

    def node(self, cid: int) -> Any:
        return self._node

    def wait_focused(self, node: Any, timeout_s: float = 0.12) -> bool:
        self.focused_checks += 1
        return True

    def activate(self, cid: int, action: str = "") -> str:
        return action or "click"


def test_warm_cache_hit_ttl_window_change_act_invalidation_and_zero_cpu_when_muted(layout: Layout) -> None:
    c1 = Client("0x1", 100, "google-chrome", "Form", GRect(0, 600, 1200, 900), "1", 0, False, 0)
    c2 = Client("0x2", 101, "omacalc", "Omacalc", GRect(5200, 100, 400, 500), "11", 1, False, 1)
    hypr = FakeHypr(layout, [c1, c2])
    rdr = _CountingReader()
    now = [100.0]
    warm = WarmCache(hypr, rdr, ttl_s=2.0, debounce_s=0.02, clock=lambda: now[0])
    try:
        # Muted by default: socket2 events do ZERO work!
        assert not warm.enabled
        warm.on_hypr_event(HyprEvent("activewindowv2", "0x1", now[0]))
        time.sleep(0.05)
        assert rdr.calls == 0 and warm.get(c1) is None

        # Unmute -> start() warms active window immediately
        warm.start()
        end = time.monotonic() + 1.0
        while warm.get(c1) is None and time.monotonic() < end:
            time.sleep(0.005)
        assert rdr.calls == 1
        hit = warm.get(c1)
        assert hit is not None and hit[1] == 0.0

        # Never serve stale observation for a different window or moved/resized rect!
        assert warm.get(c2) is None
        c1_moved = Client("0x1", 100, "google-chrome", "Form", GRect(50, 600, 1200, 900), "1", 0, False, 0)
        assert warm.get(c1_moved) is None

        # TTL expiry (> 2.0 s) invalidates
        now[0] = 102.5
        assert warm.get(c1) is None

        # Explicit refresh -> cache hit again
        assert warm.trigger_refresh(immediate=True)
        end = time.monotonic() + 1.0
        while warm.get(c1) is None and time.monotonic() < end:
            time.sleep(0.005)
        assert rdr.calls == 2 and warm.get(c1) is not None

        # Post-act invalidation clears immediately
        warm.invalidate("act_pre")
        assert warm.get(c1) is None

        # Socket2 window change invalidates and schedules debounced refresh
        hypr._clients = [c2, c1]
        warm.on_hypr_event(HyprEvent("activewindowv2", "0x2", now[0]))
        end = time.monotonic() + 1.0
        while warm.get(c2) is None and time.monotonic() < end:
            time.sleep(0.005)
        assert rdr.calls == 3 and warm.get(c2) is not None

        # Mute -> stop(): clears entry and ignores subsequent socket2 events (zero CPU while muted!)
        warm.stop()
        assert warm.get(c2) is None
        before = rdr.calls
        warm.on_hypr_event(HyprEvent("activewindowv2", "0x1", now[0]))
        time.sleep(0.05)
        assert rdr.calls == before
    finally:
        warm.close()


def test_engine_observe_uses_warm_cache_in_under_1ms_and_act_invalidates(layout: Layout) -> None:
    c1 = Client("0x1", 100, "google-chrome", "Form", GRect(5200, 100, 800, 600), "11", 1, False, 0)
    hypr = FakeHypr(layout, [c1])
    rdr = _CountingReader()
    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = NESTED, hypr, EventBus(), EpochClock()
    e.actuator = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(NESTED, hypr)  # type: ignore[arg-type]
    e.reader = rdr  # type: ignore[assignment]
    e.decider = e.grounder = None
    e.decision_cap, e.prefer_semantic = 150, True
    e.state, e._last_obs, e._text_field, e._refs_pinned = "idle", None, None, 0
    e.warm = WarmCache(hypr, rdr, ttl_s=2.0, busy_fn=lambda: e._refs_pinned > 0 or e.state == "acting")

    async def go() -> None:
        e.warm.start()
        await until(lambda: e.warm.get(c1) is not None)
        before = rdr.calls
        obs = await e.observe(instruction="click Save changes")
        assert rdr.calls == before  # zero fresh AT-SPI walks!
        assert obs.timings["cache_hit"] == 1.0 and obs.timings["a11y_ms"] == 0.0
        assert len(obs.candidates) == 1
        # Any actuation invalidates the warm cache immediately
        await e.act(FastPath("workspace", {"id": 2}, e.epoch.current))
        assert e.warm.get(c1) is None
        obs2 = await e.observe(instruction="click Save changes")
        assert obs2.timings["cache_hit"] == 0.0 and rdr.calls == before + 1
    try:
        asyncio.run(go())
    finally:
        e.warm.close()
        e.watch.close()


# ══════════════════════════════════════════════════════════════════════════════
# 3. EARLY ASYNC PRE-WARM ON LIVE PARTIAL SPEECH + CHROME TAB CACHE
# ══════════════════════════════════════════════════════════════════════════════

def test_partial_prewarm_coalesces_once_per_utterance_and_never_blocks(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, _, _, _ = make_daemon(tmp_path)
        refreshes: list[bool] = []
        http_warms: list[bool] = []
        chrome_warms: list[bool] = []

        class _FakeWarm:
            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def age_s(self) -> float | None:
                return 0.1

            def trigger_refresh(self, immediate: bool = False) -> bool:
                refreshes.append(immediate)
                return True

        eng.warm = _FakeWarm()  # type: ignore[attr-defined]
        eng.tier0 = SimpleNamespace(  # type: ignore[attr-defined]
            allow_external=True,
            chrome=SimpleNamespace(prewarm_tabs=lambda: chrome_warms.append(True)),
        )
        d.warm_http = lambda: (time.sleep(0.05), http_warms.append(True))
        await d.start(start_unmuted=True)
        try:
            u = Utterance(42)
            u.interim = "switch to"
            t0 = time.perf_counter()
            d._partial(u)
            dt_ms = (time.perf_counter() - t0) * 1000
            assert dt_ms < 20.0  # never blocks _partial delivery!
            # Second partial of same utterance with "tab" triggers Chrome pre-warm once, does NOT re-trigger obs/HTTP!
            u.interim = "switch to the Docs tab"
            d._partial(u)
            u.interim = "switch to the Docs tab in Chrome"
            d._partial(u)
            await asyncio.sleep(0.12)
            assert len(refreshes) == 1
            assert len(http_warms) == 1
            assert len(chrome_warms) == 1
            # Next utterance gets its own single pre-warm
            u2 = Utterance(43)
            u2.interim = "click Save"
            d._partial(u2)
            await asyncio.sleep(0.12)
            assert len(refreshes) == 2 and len(http_warms) == 2 and len(chrome_warms) == 1
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_partial_chrome_prewarm_refused_when_allow_external_false_and_silence_window_kept(tmp_path: Path) -> None:
    assert DaemonConfig().silence_ms == 700  # 700 ms silence window preserved!

    async def go() -> None:
        d, eng, _, _, _ = make_daemon(tmp_path)
        chrome_warms: list[bool] = []
        eng.tier0 = SimpleNamespace(  # type: ignore[attr-defined]
            allow_external=False,
            chrome=SimpleNamespace(prewarm_tabs=lambda: chrome_warms.append(True)),
        )
        await d.start(start_unmuted=True)
        try:
            u = Utterance(1)
            u.interim = "switch to the Docs tab in Chrome"
            d._partial(u)
            await asyncio.sleep(0.05)
            assert chrome_warms == []  # isolated session never touches Chrome bridge!
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_chrome_bridge_tab_cache_hit_invalidation_and_fresh_miss_retry(layout: Layout) -> None:
    list_calls: list[int] = []
    switched: list[int] = []
    tabs_payload: dict[str, Any] = {
        "focused_window_id": 1,
        "tabs": [{"tab_id": 10, "window_id": 1, "index": 0, "active": True, "title": "GitHub", "url": "https://github.com"}],
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            req = json.loads(raw.decode())
            m = req.get("method")
            if m == "initialize":
                rpc = {"jsonrpc": "2.0", "id": req["id"], "result": {"protocolVersion": "2025-03-26"}}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", "s1")
                self.end_headers()
                self.wfile.write(json.dumps(rpc).encode())
                return
            if m == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            name = req["params"]["name"]
            if name == "chrome_list_tabs":
                list_calls.append(1)
                payload = tabs_payload
            else:
                switched.append(int(req["params"]["arguments"]["tab_id"]))
                payload = {"ok": True}
            rpc = {"jsonrpc": "2.0", "id": req["id"], "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(rpc).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        bridge = ChromeBridge(url=f"http://127.0.0.1:{srv.server_address[1]}/mcp", timeout=2.0, cache_ttl_s=2.0)
        hypr = FakeHypr(layout, [Client("0xchr", 20, "google-chrome", "GitHub", GRect(0, 600, 1200, 900), "1", 0, False, 0)])
        router = Tier0Router(HOST, hypr, allow_external=True, chrome=bridge)  # type: ignore[arg-type]

        # Pre-warm populates cache (1 call); _switch_tab uses cached list (still 1 list_tabs call!)
        assert bridge.prewarm_tabs() is True
        assert len(list_calls) == 1
        r = router.run(FastPath("switch_tab", {"query": "GitHub"}, 0))
        assert r.ok and len(list_calls) == 1 and switched == [10]
        # switch_tab invalidated the cache
        assert bridge.cached_tabs() is None

        # Pre-warm again, then a brand-new tab appears: cached miss automatically retries fresh!
        assert bridge.prewarm_tabs() is True
        assert len(list_calls) == 2
        tabs_payload["tabs"].append(
            {"tab_id": 20, "window_id": 1, "index": 1, "active": False, "title": "Docs Dashboard", "url": "https://dashboard.example.com"}
        )
        r2 = router.run(FastPath("switch_tab", {"query": "Docs"}, 0))
        assert r2.ok and len(list_calls) == 3 and switched[-1] == 20
    finally:
        srv.shutdown()
        srv.server_close()


# ══════════════════════════════════════════════════════════════════════════════
# 4. COMPOUND ACTION BATCHING, TIGHTER SETTLE, BARGE-IN & GRIMSOURCE
# ══════════════════════════════════════════════════════════════════════════════

def test_fast_settle_mode_policy_for_chained_and_terminal_steps() -> None:
    form = [Step("click", target="the name field"), Step("type", text="Alex Johnson"), Step("click", target="Save")]
    assert fast_settle_mode(form, 0, True) == "focus"
    assert fast_settle_mode(form, 1, True) == "none"
    assert fast_settle_mode(form, 2, True) == "full"

    # Multi-round (done=False) or click -> click keeps full settle so UI changes land before re-observe
    two_clicks = [Step("click", target="message from Sam"), Step("click", target="Reply")]
    assert fast_settle_mode(two_clicks, 0, True) == "full"
    assert fast_settle_mode(two_clicks, 1, False) == "full"

    # Repeated scrolls / keys & focus_monitor -> launch_app use fast settle; the terminal step of a done plan is
    # always verified closed-loop ("full"), whatever its op
    assert fast_settle_mode([Step("scroll", amount=5), Step("scroll", amount=5)], 0, True) == "fast"
    assert fast_settle_mode([Step("scroll", amount=5), Step("scroll", amount=5)], 1, True) == "full"
    assert fast_settle_mode([Step("fast", fast="focus_monitor", args={"monitor": "left"}),
                             Step("fast", fast="launch_app", args={"app": "calc"})], 0, True) == "fast"
    assert fast_settle_mode([Step("fast", fast="workspace", args={"id": 2})], 0, True) == "full"
    assert fast_settle_mode([Step("key", keys=["enter"])], 0, True) == "full"
    assert fast_settle_mode([Step("hover", target="the player")], 0, True) == "fast"  # hover may change nothing


def test_engine_focus_settle_uses_wait_focused_and_preserves_replace_typing(hypr: FakeHypr) -> None:
    e = text_engine(hypr)
    focused_called: list[bool] = []
    e.reader.wait_focused = lambda node, timeout_s=0.12: (focused_called.append(True), True)[1]  # type: ignore[attr-defined]
    try:
        res = asyncio.run(e.step(Intent("the name field", e.epoch.current), settle_mode="focus"))
        assert res.ok and res.settle_reason == "focused" and focused_called == [True]
        # Replace-type still prepares the focused field over AT-SPI (no "Alex JohnsonSam"!)
        how = asyncio.run(e.act(TypeText("Alex Johnson", e.epoch.current, "replace")))
        assert "selected" in how and e.reader.prepared == [("node-0", "replace")]
    finally:
        e.watch.close()


def test_barge_in_hold_and_epoch_cancel_still_fire_between_fast_settled_chained_steps() -> None:
    async def go() -> None:
        held = [False]
        settle_seen: list[str | None] = []

        class _TrackedDesk(FakeDesk):
            def set_settle_mode(self, mode: str | None) -> None:
                if mode is not None:
                    settle_seen.append(mode)

        desk = _TrackedDesk(delay=0.02)
        b, desk, _, _ = make([plan(
            step("click", target="the name field"),
            step("type", text="Alex Johnson"),
            step("click", target="Save changes"),
        )], desk)
        b.hold_fn = lambda: held[0]

        # Flip hold_fn right after step 1 finishes; step 2 must wait until released or cancelled!
        orig_click = desk.click

        async def _hook_click(*a: Any, **k: Any) -> Outcome:
            out = await orig_click(*a, **k)
            held[0] = True
            return out

        desk.click = _hook_click  # type: ignore[method-assign]
        task = b.hear("Click the name field, type Alex Johnson, and click Save changes")
        await until(lambda: held[0])
        await asyncio.sleep(0.08)
        assert desk.calls == [("click", "the name field")]  # step 2 held!
        assert settle_seen == ["focus"]
        b.cancel("voice: stop")
        await asyncio.sleep(0.05)
        assert task is not None and task.done()
        assert desk.calls == [("click", "the name field")]  # neither type nor Save ran!
    asyncio.run(go())


def test_grim_source_box_downscale_and_fast_encode(monkeypatch: pytest.MonkeyPatch, layout: Layout) -> None:
    # Build a 2560x1440 raw PPM in memory to verify GrimSource BOX downscale + zero-copy RGB JPEG encode
    img = Image.new("RGB", (2560, 1440), (30, 80, 140))
    buf = io.BytesIO()
    img.save(buf, format="PPM")
    ppm_bytes = buf.getvalue()

    monkeypatch.setattr(
        "popoff.capture.grim.subprocess.run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout=ppm_bytes, stderr=b""),
    )
    src = GrimSource(NESTED, lambda: layout)
    frame = src.capture_sync(GRect(0, 600, 2560, 1440), max_side=1280)
    assert frame.img_w == 1280 and frame.img_h == 720
    assert frame.jpeg[:2] == b"\xff\xd8"
    assert frame.encode_ms < 200.0


# ══════════════════════════════════════════════════════════════════════════════
# 5. INDEPENDENT REVIEW REGRESSION TESTS (H1, H2, H3 + DESTRUCTIVE HARDENING)
# ══════════════════════════════════════════════════════════════════════════════

def test_h1_inflight_warm_refresh_never_swaps_refs_under_pinned_step(layout: Layout) -> None:
    """H1: A background warm refresh already mid-walk when a step pins reader._refs must NEVER overwrite
    reader._refs or bump read_gen, and trigger_refresh must clear the old entry before starting."""
    c1 = Client("0x1", 100, "google-chrome", "Form", GRect(0, 600, 1200, 900), "1", 0, False, 0)
    hypr = FakeHypr(layout, [c1])
    entered_walk = threading.Event()
    release_walk = threading.Event()
    pinned = [False]

    class _LockingReader:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._refs: dict[int, str] = {}
            self._read_gen = 0
            self.calls = 0

        @property
        def read_gen(self) -> int:
            with self._lock:
                return self._read_gen

        def read(self, client: Client, wake: bool = True, *, commit_if: Any = None) -> ReadResult:
            self.calls += 1
            call_no = self.calls
            if call_no == 2:
                entered_walk.set()
                release_walk.wait(timeout=2.0)
            new_refs = {0: "btn-save" if call_no == 1 else "btn-delete"}
            with self._lock:
                if commit_if is None or commit_if():
                    self._refs = new_refs
                    self._read_gen += 1
                    rgen = self._read_gen
                else:
                    rgen = -1
            return ReadResult(
                [Candidate(0, "push button", new_refs[0], GRect(10, 10, 80, 30), actions=("click",))],
                1, f"h{call_no}", 10.0, 1, read_gen=rgen,
            )

    rdr = _LockingReader()
    warm = WarmCache(hypr, rdr, ttl_s=2.0, debounce_s=0.01, busy_fn=lambda: pinned[0])
    try:
        # Initial warm read commits gen=1 -> {0: "btn-save"}
        warm.start()
        end = time.monotonic() + 1.0
        while warm.get(c1) is None and time.monotonic() < end:
            time.sleep(0.005)
        assert rdr.read_gen == 1 and rdr._refs == {0: "btn-save"}

        # Start a 2nd background refresh: valid gen-1 entry stays readable (read-through) during refresh
        assert warm.trigger_refresh(immediate=True)
        during = warm.get(c1)
        assert during is not None and during[0].read_gen == 1 and during[0].candidates[0].name == "btn-save"
        assert entered_walk.wait(timeout=1.0)

        # Simulate a step pinning reader._refs while the 2nd background walk is already in flight!
        pinned[0] = True
        release_walk.set()
        end = time.monotonic() + 1.0
        while warm._inflight and time.monotonic() < end:
            time.sleep(0.005)

        # commit_if rejected the write: reader._refs is STILL {0: "btn-save"}, read_gen stayed 1,
        # and the cache never exposes the uncommitted "btn-delete" walk!
        assert rdr._refs == {0: "btn-save"}
        assert rdr.read_gen == 1
        after = warm.get(c1)
        assert after is not None and after[0].read_gen == 1 and after[0].candidates[0].name == "btn-save"
    finally:
        release_walk.set()
        warm.close()


def test_h1_engine_act_refuses_stale_read_gen_activate(layout: Layout) -> None:
    """H1 defense-in-depth: Activate carrying read_gen refuses to activate if reader.read_gen drifted."""
    from popoff.core.types import Activate

    c1 = Client("0x1", 100, "google-chrome", "Form", GRect(5200, 100, 800, 600), "11", 1, False, 0)
    hypr = FakeHypr(layout, [c1])
    activated: list[int] = []

    class _DriftedReader:
        read_gen = 2

        def activate(self, cid: int, action_name: str = "") -> str:
            activated.append(cid)
            return "click"

    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = NESTED, hypr, EventBus(), EpochClock()
    e.actuator = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(NESTED, hypr)  # type: ignore[arg-type]
    e.reader = _DriftedReader()  # type: ignore[assignment]
    e.state, e._last_obs, e._text_field, e._refs_pinned = "idle", None, None, 0
    try:
        with pytest.raises(LookupError, match="stale a11y refs"):
            asyncio.run(e.act(Activate(0, e.epoch.current, read_gen=1)))
        assert activated == []
    finally:
        e.watch.close()


def test_h2_direct_focus_window_preserves_matched_address_across_same_class_windows(
    tmp_path: Path, layout: Layout
) -> None:
    """H2: Two google-chrome windows (0xA GitHub active, 0xB Gmail unfocused): 'switch to gmail' MUST focus 0xB."""
    app_dir = _make_desktop_dir(tmp_path)
    win_gh = Client("0xA", 10, "google-chrome", "GitHub - Google Chrome", GRect(0, 600, 2000, 1200), "1", 0, False, 0)
    win_gm = Client("0xB", 10, "google-chrome", "Inbox - Gmail - Google Chrome", GRect(5200, 100, 1400, 2000), "11", 1, False, 1)
    hypr = FakeHypr(layout, [win_gh, win_gm])
    router = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[app_dir])  # type: ignore[arg-type]

    class _FakeEv:
        def wait_quiet(self, *a: Any, **k: Any) -> tuple[float, bool]:
            return 0.0, True

    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = HOST, hypr, EventBus(), EpochClock()
    e.events = _FakeEv()  # type: ignore[assignment]
    e.actuator = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = router
    e.state, e._last_obs, e._text_field = "idle", None, None

    async def go() -> None:
        desk = EngineDesk(e, dry=False)
        t = FakeTransport([plan(step("ask", text="should not be called"))])
        b = VoiceBrain(desk, BrainLLM(Keys(), t), e.bus, SpendMeter(1.0))  # type: ignore[arg-type]
        await b.hear("switch to gmail")  # type: ignore[misc]
        assert t.payloads == []  # Direct Tier 0 fast-lane!
        assert hypr.dispatched == ['hl.dsp.focus({ window = "address:0xB" })']
        assert any(ev["phrase"] == "Switching to Gmail" for ev in kinds(e.bus, "action"))
    try:
        asyncio.run(go())
    finally:
        e.watch.close()


def test_h3_tab_fastlane_respects_active_app_and_devtools_tabs(tmp_path: Path, layout: Layout) -> None:
    """H3a: Bare/relative tab phrases must NOT steal focus to Chrome from VS Code/Ghostty/T3 Code,
    and DevTools/in-app tab names must not fast-lane into Chrome switch_tab."""
    app_dir = _make_desktop_dir(tmp_path)
    vscode = Client("0xvs", 10, "code", "app.py - Visual Studio Code", GRect(0, 600, 2000, 1200), "1", 0, False, 0)
    ghostty = Client("0xgh", 11, "com.mitchellh.ghostty", "zsh", GRect(0, 600, 1200, 900), "1", 0, False, 0)
    chrome = Client("0xchr", 12, "google-chrome", "DevTools - Google Chrome", GRect(5200, 100, 1400, 2000), "11", 1, False, 1)

    for non_chrome in (vscode, ghostty):
        hypr = FakeHypr(layout, [non_chrome, chrome])
        router = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[app_dir])  # type: ignore[arg-type]
        for phrase in ("go to the next tab", "switch to tab 2", "switch to the previous tab",
                       "switch to the third tab", "switch to the Docs tab"):
            assert router.match_direct(phrase, 1) is None, f"{phrase!r} must NOT hijack {non_chrome.cls}"
        # Explicit Chrome mention STILL fast-lanes from another app!
        fp = router.match_direct("switch to the Docs tab in Chrome", 1)
        assert fp is not None and fp.name == "switch_tab" and fp.args == {"query": "Docs"}
        fp_num = router.match_direct("switch to the third tab in Chrome", 1)
        assert fp_num is not None and fp_num.name == "switch_tab" and fp_num.args == {"query": "third"}

    # When Chrome IS active: browser tabs fast-lane, DevTools / in-app tabs do NOT!
    hypr_chr = FakeHypr(layout, [chrome, vscode])
    router_chr = Tier0Router(HOST, hypr_chr, allow_external=True, desktop_dirs=[app_dir])  # type: ignore[arg-type]
    assert router_chr.match_direct("go to the next tab", 1) == FastPath("switch_tab", {"query": "next"}, 1)
    assert router_chr.match_direct("switch to the Docs tab", 1) == FastPath("switch_tab", {"query": "Docs"}, 1)
    for devtools in ("show the network tab", "switch to the console tab", "switch to the elements tab"):
        assert router_chr.match_direct(devtools, 1) is None, f"{devtools!r} must go to Haiku, not Chrome tab bridge"


def test_h3_focus_fastlane_does_not_hijack_in_app_navigation_on_active_window(tmp_path: Path, layout: Layout) -> None:
    """H3b: 'go to inbox' / 'go to settings' / 'go to billing' on an already-active Chrome window whose title
    contains that word must NOT match focus_window as a no-op."""
    app_dir = _make_desktop_dir(tmp_path)
    gmail = Client("0xgm", 10, "google-chrome", "Inbox (3) - Billing - Account settings - Google Chrome",
                   GRect(0, 600, 2000, 1200), "1", 0, False, 0)
    calc = Client("0xcalc", 11, "omacalc", "Omacalc", GRect(5200, 100, 400, 500), "11", 1, False, 1)
    hypr = FakeHypr(layout, [gmail, calc])
    router = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[app_dir])  # type: ignore[arg-type]

    for in_app in ("go to inbox", "go to settings", "go to billing", "switch to inbox"):
        assert router.match_direct(in_app, 1) is None, f"{in_app!r} must NOT no-op focus the active Chrome window"

    # Explicit app class / unfocused app still fast-lanes cleanly!
    fp_chr = router.match_direct("focus Chrome", 1)
    assert fp_chr is not None and fp_chr.name == "focus_window" and fp_chr.args["address"] == "0xgm"
    fp_calc = router.match_direct("go to calculator", 1)
    assert fp_calc is not None and fp_calc.name == "focus_window" and fp_calc.args["address"] == "0xcalc"


def test_h3_tier0_fastlane_failure_falls_back_to_haiku(tmp_path: Path, layout: Layout) -> None:
    """H3c: When a direct Tier 0 fast-lane fails (e.g. Chrome tab not found), VoiceBrain falls back to Haiku
    with the failure in context rather than dead-ending the turn."""
    app_dir = _make_desktop_dir(tmp_path)
    chrome = Client("0xchr", 10, "google-chrome", "App - Google Chrome", GRect(0, 600, 2000, 1200), "1", 0, False, 0)
    hypr = FakeHypr(layout, [chrome])

    class _MissBridge:
        def cached_tabs(self) -> None:
            return None

        def list_tabs(self, **kw: Any) -> tuple[list[Any], int | None]:
            return [], 1

    router = Tier0Router(HOST, hypr, allow_external=True, chrome=_MissBridge(), desktop_dirs=[app_dir])  # type: ignore[arg-type]

    class _FallbackDesk(FakeDesk):
        def match_fast(self, text: str, epoch: int) -> FastPath | None:
            return router.match_direct(text, epoch)

        async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
            r = router.run(FastPath(name, args, epoch))
            return Outcome(r.ok, r.detail, acted=r.ok)

    async def go() -> None:
        # Case 1: Haiku recovers by clicking the in-app tab!
        desk = _FallbackDesk()
        b, desk, t, _ = make([plan(step("click", target="the Foobar tab"))], desk)
        await b.hear("switch to the Foobar tab")  # type: ignore[misc]
        assert len(t.payloads) == 1
        assert "No Chrome tabs are open" in t.prompts()[0]
        assert desk.calls == [("click", "the Foobar tab")]
        assert b.metrics[-1].outcome == "done"

        # Case 2: Haiku gives up with empty steps + empty say -> HUD still gets the specific Tier 0 error!
        desk2 = _FallbackDesk()
        b2, _, t2, bus2 = make([plan(say="", done=True)], desk2)
        await b2.hear("switch to the Foobar tab")  # type: ignore[misc]
        assert len(t2.payloads) == 1
        assert b2.metrics[-1].outcome == "failed"
        assert [s["text"] for s in kinds(bus2, "say")] == ["No Chrome tabs are open"]
    asyncio.run(go())


def test_destructive_target_catches_leave_server_group_channel() -> None:
    """Bonus hardening: resolved labels like 'Leave server' / 'Leave group' / 'Leave channel' trigger confirm."""
    from popoff.brain.plan import needs_confirm

    for label in ("Leave server", "Leave group", "Leave channel"):
        assert needs_confirm(Step("click", target=label)) is not None

