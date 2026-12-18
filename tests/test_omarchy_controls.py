"""Tests for dynamic monitor awareness, native Hyprland/Omarchy controls, hover-before-scroll,
direct Chrome tab switching + AT-SPI browser-tab priority, and non-silent HUD failure feedback."""
from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.a11y.reader import ReadResult, prune
from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.takeover import TakeoverWatch
from popoff.brain.brain import DeskContext, EngineDesk, Outcome, VoiceBrain, Win
from popoff.brain.llm import SYSTEM
from popoff.brain.plan import Step, is_window_close, needs_confirm, parse_plan
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, FastPath, Frame, GPoint, GRect, Monitor, Usage
from popoff.hud.model import SAY_S, HudModel
from popoff.hypr.events import HyprEvent
from popoff.hypr.geometry import Layout, describe_monitors, resolve_monitor
from popoff.hypr.ipc import _monitor
from popoff.models.deciders import Choice
from popoff.models.grounders import Grounding
from popoff.tier0.apps import parse_desktop_file, resolve_client, resolve_desktop_app, scan_desktop_apps
from popoff.tier0.chrome import ChromeBridge, ChromeBridgeError, ChromeTab, match_tab
from popoff.tier0.router import Tier0Router

from .conftest import SAMPLE_MONITORS, FakeHypr
from .test_brain import FakeDesk, kinds, make, plan, step, until

NESTED = Session({"XDG_RUNTIME_DIR": "/tmp/pp-test", "HYPRLAND_INSTANCE_SIGNATURE": "nested"}, False, "nested")
HOST = Session({"XDG_RUNTIME_DIR": "/run/user/1000", "HYPRLAND_INSTANCE_SIGNATURE": "host"}, True, "host")


# ── 1. Dynamic Monitor Awareness (zero hardcoded monitors) ──

def test_dynamic_monitors_single() -> None:
    mons = [Monitor("eDP-1", GRect(0, 0, 2560, 1440), 0, 1.0, focused=True, active_workspace="1")]
    descs = describe_monitors(mons)
    assert len(descs) == 1
    assert descs[0].is_main and descs[0].orientation == "landscape" and descs[0].position == ""
    assert "main" in descs[0].summary() and "2560x1440" in descs[0].summary() and "ws 1" in descs[0].summary()
    assert resolve_monitor("main", mons) == mons[0]
    assert resolve_monitor("eDP-1", mons) == mons[0]
    assert resolve_monitor("ultrawide", mons) is None
    assert resolve_monitor("right monitor", mons) is None
    assert resolve_monitor("projector", mons) is None


def test_dynamic_monitors_dual_horizontal() -> None:
    mons = [
        Monitor("HDMI-A-1", GRect(0, 0, 1920, 1080), 0, 1.0, focused=False, active_workspace="1"),
        Monitor("DP-1", GRect(1920, 0, 2560, 1440), 0, 1.0, focused=True, active_workspace="2"),
    ]
    descs = describe_monitors(mons)
    assert [d.position for d in descs] == ["left", "right"]
    assert resolve_monitor("left monitor", mons) == mons[0]
    assert resolve_monitor("far left", mons) == mons[0]
    assert resolve_monitor("right", mons) == mons[1]
    assert resolve_monitor("main", mons) == mons[1]  # wider monitor
    assert resolve_monitor("other", mons) == mons[0]
    assert resolve_monitor("projector", mons) is None


def test_dynamic_monitors_stacked_vertical() -> None:
    mons = [
        Monitor("DP-top", GRect(0, 0, 1920, 1080), 0, 1.0, focused=False, active_workspace="2"),
        Monitor("DP-bot", GRect(0, 1080, 3440, 1440), 0, 1.0, focused=True, active_workspace="1"),
    ]
    descs = describe_monitors(mons)
    assert [d.position for d in descs] == ["top", "bottom"]
    assert descs[1].orientation == "ultrawide" and descs[1].is_main
    assert resolve_monitor("top monitor", mons) == mons[0]
    assert resolve_monitor("upper screen", mons) == mons[0]
    assert resolve_monitor("bottom", mons) == mons[1]
    assert resolve_monitor("the ultrawide", mons) == mons[1]


def test_dynamic_monitors_l_shape() -> None:
    raw = [
        {**SAMPLE_MONITORS[0], "activeWorkspace": {"id": 1, "name": "1"}},
        {**SAMPLE_MONITORS[1], "activeWorkspace": {"id": 11, "name": "11"}},
        {**SAMPLE_MONITORS[2], "activeWorkspace": {"id": 21, "name": "21"}},
    ]
    mons = [_monitor(m) for m in raw]
    descs = describe_monitors(mons)
    by_name = {d.monitor.name: d for d in descs}
    assert by_name["DP-3"].position == "left" and by_name["DP-3"].orientation == "ultrawide" and by_name["DP-3"].is_main
    assert by_name["DP-2"].position == "middle" and by_name["DP-2"].orientation == "portrait"
    assert by_name["DP-1"].position == "right" and by_name["DP-1"].orientation == "portrait"

    assert resolve_monitor("the ultrawide", mons).name == "DP-3"  # type: ignore[union-attr]
    assert resolve_monitor("far left monitor", mons).name == "DP-3"  # type: ignore[union-attr]
    assert resolve_monitor("main monitor", mons).name == "DP-3"  # type: ignore[union-attr]
    assert resolve_monitor("middle monitor", mons).name == "DP-2"  # type: ignore[union-attr]
    assert resolve_monitor("center", mons).name == "DP-2"  # type: ignore[union-attr]
    assert resolve_monitor("middle portrait", mons).name == "DP-2"  # type: ignore[union-attr]
    assert resolve_monitor("right monitor", mons).name == "DP-1"  # type: ignore[union-attr]
    assert resolve_monitor("far right", mons).name == "DP-1"  # type: ignore[union-attr]
    assert resolve_monitor("right portrait", mons).name == "DP-1"  # type: ignore[union-attr]
    assert resolve_monitor("dp-2", mons).name == "DP-2"  # type: ignore[union-attr]
    assert resolve_monitor("projector", mons) is None


def test_system_prompt_has_no_hardcoded_monitors_and_brain_prompt_includes_live_monitors() -> None:
    assert "DP-3 wide landscape" not in SYSTEM
    mons = [_monitor({**m, "activeWorkspace": {"name": str(i + 1)}}) for i, m in enumerate(SAMPLE_MONITORS)]
    ctx = DeskContext(
        Win("T3 Code", "PopOff", "3", "0x1"),
        "DP-3",
        [Win("T3 Code", "PopOff", "3", "0x1")],
        monitors=[d.summary() for d in describe_monitors(mons)],
    )
    b, _, _, _ = make([], desk=FakeDesk(ctx))
    p = b.prompt(ctx, "move calculator to the ultrawide", 1, [])
    assert "Monitors:" in p
    assert "DP-3 (left, ultrawide, main, 5120x1440" in p
    assert "DP-2 (middle, portrait, 1440x2560" in p
    assert "DP-1 (right, portrait, 1440x2560" in p


# ── 2. Native Hyprland / Omarchy Window & App Controls ──

def _make_desktop_dir(tmp_path: Path) -> Path:
    d = tmp_path / "apps"
    d.mkdir()
    (d / "omacalc.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Omacalc\n"
        "GenericName=Calculator\n"
        "Keywords=calculator;calc;math;\n"
        "StartupWMClass=omacalc\n"
        "Exec=omacalc\n"
        "Terminal=false\n"
    )
    (d / "google-chrome.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Google Chrome\n"
        "GenericName=Web Browser\n"
        "StartupWMClass=google-chrome\n"
        "Exec=/usr/bin/google-chrome-stable %U\n"
        "Terminal=false\n"
        "[Desktop Action new-window]\n"
        "Name=New Window\n"
        "Exec=/usr/bin/google-chrome-stable --new-window\n"
    )
    (d / "folio.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Files\n"
        "GenericName=File Manager\n"
        "Keywords=folder;files;folio;\n"
        "StartupWMClass=folio\n"
        "Exec=folio %U\n"
    )
    (d / "foot.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Foot\n"
        "GenericName=Terminal\n"
        "Exec=foot\n"
    )
    return d


def test_desktop_entry_parsing_and_alias_resolution(tmp_path: Path) -> None:
    app_dir = _make_desktop_dir(tmp_path)
    chrome = parse_desktop_file(app_dir / "google-chrome.desktop")
    assert chrome is not None
    assert chrome.name == "Google Chrome"
    assert chrome.exec_argv == ("/usr/bin/google-chrome-stable",)  # %U stripped and [Desktop Action] ignored!

    apps = scan_desktop_apps([app_dir])
    assert resolve_desktop_app("calculator", apps=apps).id == "omacalc"  # type: ignore[union-attr]
    assert resolve_desktop_app("files", apps=apps).id == "folio"  # type: ignore[union-attr]
    assert resolve_desktop_app("browser", apps=apps).id == "google-chrome"  # type: ignore[union-attr]
    assert resolve_desktop_app("terminal", apps=apps).id == "foot"  # type: ignore[union-attr]
    assert resolve_desktop_app("nonexistent-xyz-app", apps=apps, allow_path_fallback=False) is None

    # Open window alias matching ("calculator" -> omacalc)
    clients = [
        Client("0x1", 10, "T3 Code", "PopOff", GRect(0, 600, 1200, 1200), "21", 2, False, 0),
        Client("0x2", 11, "omacalc", "Omacalc", GRect(5200, 100, 400, 500), "11", 1, False, 1),
    ]
    assert resolve_client("calculator", clients, apps=apps).address == "0x2"  # type: ignore[union-attr]


def test_focus_monitor_and_move_window_dispatch_and_no_takeover(layout: Layout, tmp_path: Path) -> None:
    calc = Client("0xcalc", 11, "omacalc", "Omacalc", GRect(5200, 100, 400, 500), "11", 1, False, 1)
    t3 = Client("0xt3", 10, "T3 Code", "PopOff", GRect(100, 700, 1200, 1200), "21", 2, False, 0)
    hypr = FakeHypr(layout, [t3, calc])
    app_dir = _make_desktop_dir(tmp_path)

    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = NESTED, hypr, EventBus(), EpochClock()
    e.actuator = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(NESTED, hypr, desktop_dirs=[app_dir])  # type: ignore[arg-type]
    e.decider = e.grounder = None
    e.state, e._last_obs, e._text_field = "idle", None, None

    # Simulate Hyprland firing activewindowv2 + cursor warp during dispatch
    hypr.on_dispatch = lambda _arg: (time.sleep(0.01), e.watch._on_event(HyprEvent("activewindowv2", "calc", time.monotonic())))

    res1 = asyncio.run(e.act(FastPath("focus_monitor", {"monitor": "right"}, e.epoch.current)))
    res2 = asyncio.run(e.act(FastPath("move_window", {"app": "calculator", "monitor": "ultrawide"}, e.epoch.current)))
    res3 = asyncio.run(e.act(FastPath("move_window", {"workspace": 2}, e.epoch.current)))
    time.sleep(0.03)
    e.watch.close()

    assert res1 == "focused monitor DP-1"
    assert res2 == "moved omacalc to DP-3"
    assert res3 == "moved T3 Code to workspace 2"
    assert hypr.dispatched == [
        'hl.dsp.focus({ monitor = "DP-1" })',
        'hl.dsp.window.move({ monitor = "DP-3", window = "address:0xcalc" })',
        'hl.dsp.window.move({ workspace = "2", follow = true, window = "address:0xt3" })',
    ]
    assert not e.actuator.paused and e.state == "idle"


def test_launch_app_with_monitor_focus_and_external_guard(layout: Layout, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    app_dir = _make_desktop_dir(tmp_path)
    hypr = FakeHypr(layout, [])
    spawned: list[list[str]] = []
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: spawned.append(list(argv)))

    # Isolated session MUST refuse launch_app
    r_iso = Tier0Router(NESTED, hypr, allow_external=False, desktop_dirs=[app_dir])  # type: ignore[arg-type]
    fp = r_iso.match("open calculator on the ultrawide", 0)
    assert fp is not None and fp.name == "launch_app"
    res_iso = r_iso.run(fp)
    assert not res_iso.ok and "escape the isolated session" in res_iso.detail
    assert spawned == [] and getattr(hypr, "dispatched", []) == []

    # Host / allow_external=True focuses target monitor first, then spawns resolved .desktop Exec
    r_host = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[app_dir])  # type: ignore[arg-type]
    res_bad_mon = r_host.run(FastPath("launch_app", {"app": "calculator", "monitor": "projector"}, 0))
    assert not res_bad_mon.ok and "Couldn't match monitor 'projector'" in res_bad_mon.detail
    assert spawned == []  # refused BEFORE spawning!

    res_ok = r_host.run(FastPath("launch_app", {"app": "calculator", "monitor": "ultrawide"}, 0))
    assert res_ok.ok and "Omacalc" in res_ok.detail and "DP-3" in res_ok.detail
    assert hypr.dispatched == ['hl.dsp.focus({ monitor = "DP-3" })']
    assert spawned == [["omacalc"]]


def test_window_action_dispatches_and_close_runs_without_confirm(layout: Layout) -> None:
    t3 = Client("0xt3", 10, "T3 Code", "PopOff", GRect(100, 700, 1200, 1200), "21", 2, False, 0)
    hypr = FakeHypr(layout, [t3])
    r = Tier0Router(NESTED, hypr)  # type: ignore[arg-type]

    assert r.run(FastPath("window_action", {"action": "fullscreen"}, 0)).ok
    assert r.run(FastPath("window_action", {"action": "float"}, 0)).ok
    assert r.run(FastPath("window_action", {"action": "split"}, 0)).ok
    assert r.run(FastPath("window_action", {"action": "close"}, 0)).ok
    assert hypr.dispatched == [
        'hl.dsp.window.fullscreen({ mode = "fullscreen" })',
        'hl.dsp.window.float({ action = "toggle" })',
        'hl.dsp.layout("togglesplit")',
        "hl.dsp.window.close()",
    ]

    # Tier 0 match MUST NOT auto-run "close this window" without confirmation
    assert r.match("close this window", 0) is None

    # Closing a window just closes it, even when the planner flags it destructive (only an
    # ambiguous app name is confirmed, by the brain — see the test below)
    close_step = Step("fast", fast="window_action", args={"action": "close"}, destructive=True, label="Close window")
    assert needs_confirm(close_step) is None
    close_calc = Step("fast", fast="window_action", args={"action": "close", "app": "calculator"}, destructive=True)
    assert needs_confirm(close_calc) is None
    assert needs_confirm(Step("fast", fast="window_action", args={"action": "fullscreen"})) is None

    # End-to-end: VoiceBrain closes the active window at once, no confirm prompt
    async def go() -> None:
        close_plan = plan(step("fast", fast="window_action", args='{"action":"close"}', destructive=True))
        b, desk, _, bus = make([close_plan])
        await b.hear("close this window")
        assert kinds(bus, "confirm") == []
        assert desk.calls == [("fast", 'window_action {"action": "close"}')]

    asyncio.run(go())


# ── 3. Hover-Before-Scroll (move pointer WITHOUT clicking, then wheel) ──

def test_hover_before_scroll_vision_moves_and_scrolls_with_zero_clicks(layout: Layout) -> None:
    t3 = Client("0xt3", 10, "T3 Code", "PopOff", GRect(0, 600, 2000, 1400), "21", 2, False, 0)
    hypr = FakeHypr(layout, [t3])
    rec_backend = RecordingBackend(hypr)

    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = NESTED, hypr, EventBus(), EpochClock()
    e.actuator = Actuator(rec_backend, hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(NESTED, hypr)  # type: ignore[arg-type]
    e.prefer_semantic, e.decision_cap = True, 150
    e.state, e._last_obs, e._text_field = "idle", None, None

    activate_calls: list[Any] = []
    # Include a trap "Toggle Sidebar" button in AT-SPI to prove we never click/activate it
    trap_btn = Candidate(0, "push button", "Toggle Sidebar", GRect(10, 610, 40, 30), actions=("click",))
    e.reader = SimpleNamespace(
        read=lambda client, wake=True: ReadResult([trap_btn], 1, "h1", 1.0, 1),
        activate=lambda *a, **k: activate_calls.append(a),
        node=lambda _cid: None,
    )
    e.capture = SimpleNamespace(
        capture=lambda rect, max_side: asyncio.sleep(0, result=Frame(b"\xff\xd8", rect, 1000, 700)),
        capture_sync=lambda rect, max_side: Frame(b"\xff\xd8", rect, 1000, 700),
    )
    e.decider = SimpleNamespace(
        spec=SimpleNamespace(id="fake-dec", max_choices=64),
        choose=lambda *a, **k: Choice(0, 0.99, [("0", 0.99)], Usage()),
    )
    # Tier 2 vision locates the thread list sidebar interior (x=150, y=1100)
    sidebar_box = GRect(20, 700, 260, 800)
    e.grounder = SimpleNamespace(
        spec=SimpleNamespace(id="fake-vis", max_side=1280),
        locate=lambda text, frame: Grounding(True, sidebar_box.center, sidebar_box, "thread list sidebar", 0.95, Usage()),
    )

    desk = EngineDesk(e, dry=False)
    scroll_plan = plan(step("scroll", amount=-5, target="the thread list sidebar"))

    async def go() -> None:
        from .test_brain import FakeTransport, Keys
        from popoff.brain.llm import BrainLLM
        from popoff.brain.spend import SpendMeter
        b = VoiceBrain(desk, BrainLLM(Keys(), FakeTransport([scroll_plan])), e.bus, SpendMeter(1.0))  # type: ignore[arg-type]
        task = b.hear("scroll up in the thread list of T3 Code")
        assert task is not None
        await task

    asyncio.run(go())
    e.watch.close()

    # Pointer moved onto the sidebar interior and scrolled up, with ZERO mouse buttons and ZERO AT-SPI activations!
    assert ("move", sidebar_box.center.x, sidebar_box.center.y) in rec_backend.log
    assert ("wheel", -5, 0) in rec_backend.log
    assert not any(ev[0] == "button" for ev in rec_backend.log)
    assert activate_calls == []
    assert any(ev.kind == "target" and ev.data["rect"] == sidebar_box.as_list() for ev in e.bus.history)


def test_hover_before_scroll_a11y_fallback_when_no_grounder(layout: Layout) -> None:
    t3 = Client("0xt3", 10, "T3 Code", "PopOff", GRect(0, 600, 2000, 1400), "21", 2, False, 0)
    hypr = FakeHypr(layout, [t3])
    rec_backend = RecordingBackend(hypr)

    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = NESTED, hypr, EventBus(), EpochClock()
    e.actuator = Actuator(rec_backend, hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(NESTED, hypr)  # type: ignore[arg-type]
    e.prefer_semantic, e.decision_cap = True, 150
    e.state, e._last_obs, e._text_field = "idle", None, None

    item = Candidate(0, "list item", "PopOff thread", GRect(40, 900, 200, 40), actions=("click",))
    e.reader = SimpleNamespace(
        read=lambda client, wake=True: ReadResult([item], 1, "h1", 1.0, 1),
        activate=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must never activate during scroll")),
        node=lambda _cid: None,
    )
    e.decider = SimpleNamespace(
        spec=SimpleNamespace(id="fake-dec", max_choices=64),
        choose=lambda *a, **k: Choice(0, 0.99, [("0", 0.99)], Usage()),
    )
    e.grounder = None

    res = asyncio.run(e.scroll_at("PopOff thread", 6, e.epoch.current))
    e.watch.close()
    assert res.ok and res.tier == "tier1"
    assert ("move", item.rect.center.x, item.rect.center.y) in rec_backend.log
    assert ("wheel", 6, 0) in rec_backend.log
    assert not any(ev[0] == "button" for ev in rec_backend.log)


# ── 4. Direct Chrome Tab Switching + AT-SPI Browser Tab Priority ──

def test_chrome_tab_matching_exact_word_url_ordinal_and_miss() -> None:
    tabs = [
        ChromeTab(101, 1, 0, False, "Context Engineering Notes", "https://docs.example.com/context"),
        ChromeTab(102, 1, 1, True, "Alex Rivera on X: Great thread", "https://x.com/alexrivera/status/123"),
        ChromeTab(103, 1, 2, False, "Dashboard — Project Overview", "https://dashboard.example.com/"),
        ChromeTab(104, 1, 3, False, "Claude", "https://claude.ai/chat/abc"),
        ChromeTab(105, 2, 0, True, "GitHub - popoff", "https://github.com/lindsboggs/popoff"),
    ]
    # Exact / subdomain / whole-word matches
    assert match_tab(tabs, query="Dashboard", focused_window_id=1)[0].tab_id == 103  # type: ignore[union-attr]
    assert match_tab(tabs, query="Claude", focused_window_id=1)[0].tab_id == 104  # type: ignore[union-attr]
    # "X" must match "Alex Rivera on X" / x.com (NOT "Context"!)
    assert match_tab(tabs, query="X", focused_window_id=1)[0].tab_id == 102  # type: ignore[union-attr]
    assert match_tab(tabs, query="github", focused_window_id=1)[0].tab_id == 105  # type: ignore[union-attr]

    # Ordinal & numeric index (1-based within focused window)
    assert match_tab(tabs, index=3, focused_window_id=1)[0].tab_id == 103  # type: ignore[union-attr]
    assert match_tab(tabs, query="third", focused_window_id=1)[0].tab_id == 103  # type: ignore[union-attr]
    assert match_tab(tabs, query="first", focused_window_id=1)[0].tab_id == 101  # type: ignore[union-attr]
    assert match_tab(tabs, query="next", focused_window_id=1)[0].tab_id == 103  # type: ignore[union-attr]
    assert match_tab(tabs, query="last", focused_window_id=1)[0].tab_id == 104  # type: ignore[union-attr]

    # Misses produce clear plain-English errors
    t_miss, err = match_tab(tabs, query="Notion", focused_window_id=1)
    assert t_miss is None and err == "No Chrome tab matched 'Notion'"
    t_oob, err_oob = match_tab(tabs, index=9, focused_window_id=1)
    assert t_oob is None and "only has 4 tabs" in err_oob


def test_chrome_bridge_mock_server_and_external_guard(layout: Layout) -> None:
    switched: list[int] = []
    calls: list[str] = []
    mock_tabs = {
        "focused_window_id": 10,
        "count": 3,
        "tabs": [
            {"tab_id": 11, "window_id": 10, "index": 0, "active": True, "title": "Claude", "url": "https://claude.ai"},
            {"tab_id": 12, "window_id": 10, "index": 1, "active": False, "title": "Project Dashboard", "url": "https://dashboard.example.com"},
            {"tab_id": 13, "window_id": 10, "index": 2, "active": False, "title": "X / Home", "url": "https://x.com/home"},
        ],
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n).decode())
            method = req.get("method")
            calls.append(str(method))
            if method == "initialize":
                body = f'event: message\ndata: {json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": {}})}\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Mcp-Session-Id", "sess-1")
                self.end_headers()
                self.wfile.write(body.encode())
                return
            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            if method == "tools/call":
                assert self.headers.get("Mcp-Session-Id") == "sess-1"
                name = req["params"]["name"]
                if name == "chrome_list_tabs":
                    payload = mock_tabs
                elif name == "chrome_switch_tab":
                    switched.append(int(req["params"]["arguments"]["tab_id"]))
                    payload = {"ok": True}
                else:
                    payload = {}
                rpc = {"jsonrpc": "2.0", "id": req["id"], "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}}
                body = f"event: message\ndata: {json.dumps(rpc)}\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(body.encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        bridge = ChromeBridge(url=f"http://127.0.0.1:{port}/mcp", timeout=2.0)
        t3 = Client("0xt3", 10, "T3 Code", "PopOff", GRect(0, 600, 1200, 1200), "21", 2, False, 0)
        chrome_win = Client("0xchr", 20, "google-chrome", "Claude - Google Chrome", GRect(5120, 0, 1440, 2560), "11", 1, False, 1)
        hypr = FakeHypr(layout, [t3, chrome_win])

        # Isolated session refuses switch_tab with ZERO HTTP calls!
        r_iso = Tier0Router(NESTED, hypr, allow_external=False, chrome=bridge)  # type: ignore[arg-type]
        fp = r_iso.match("switch to the Dashboard tab in Chrome", 0)
        assert fp is not None and fp.name == "switch_tab" and fp.args == {"query": "Dashboard"}
        res_iso = r_iso.run(fp)
        assert not res_iso.ok and "escape the isolated session" in res_iso.detail
        assert calls == [] and switched == []

        # Host session focuses Chrome first, then switches directly to tab 12!
        r_host = Tier0Router(HOST, hypr, allow_external=True, chrome=bridge)  # type: ignore[arg-type]
        res_ok = r_host.run(fp)
        assert res_ok.ok and "Project Dashboard" in res_ok.detail
        assert switched == [12]
        assert hypr.dispatched == ['hl.dsp.focus({ window = "address:0xchr" })']

        # Ordinal match ("switch to the third tab in Chrome")
        fp3 = r_host.match("switch to the third tab in Chrome", 0)
        assert fp3 is not None and fp3.name == "switch_tab"
        assert r_host.run(fp3).ok and switched[-1] == 13
    finally:
        srv.shutdown()
        srv.server_close()

    # Unreachable bridge fails gracefully with plain-English message
    dead_bridge = ChromeBridge(url="http://127.0.0.1:1/mcp", timeout=0.3)
    with pytest.raises(ChromeBridgeError, match="not reachable|isn't reachable"):
        dead_bridge.list_tabs()


def test_a11y_prune_prioritizes_browser_tabs_over_deep_dom_links() -> None:
    # 250 page DOM links appear BEFORE browser chrome in candidate order
    dom_links = [Candidate(i, "link", f"Read the article {i}", GRect(100, 200 + i, 200, 20)) for i in range(250)]
    tabs = [
        Candidate(250, "page tab", "Docs — Project Dashboard", GRect(10, 10, 120, 30)),
        Candidate(251, "page tab", "Claude", GRect(140, 10, 120, 30)),
        Candidate(252, "page tab", "X / Home", GRect(270, 10, 120, 30)),
        Candidate(253, "entry", "Address and search bar", GRect(100, 45, 600, 28)),
        Candidate(254, "tool bar item", "Reload", GRect(50, 45, 28, 28)),
    ]
    kept = prune(dom_links + tabs, "switch to the dashboard", cap=30)
    kept_ids = {c.id for c in kept}
    assert {250, 251, 252, 253, 254} <= kept_ids

    # Even when 250 DOM links match a word in the instruction, a matching page tab still wins!
    docs_links = [Candidate(i, "link", f"Docs item {i}", GRect(100, 200 + i, 200, 20)) for i in range(250)]
    kept2 = prune(docs_links + tabs, "switch to the Docs tab", cap=20)
    assert 250 in {c.id for c in kept2}


# ── 5. Clear Failure Feedback on HUD Pill (zero silent fails) ──

def test_non_silent_failure_feedback_on_noop_and_step_failures() -> None:
    async def go() -> None:
        # Case 1: Round 1 returns empty steps + empty say (no-op) -> HUD still gets a concise message!
        b1, _, _, bus1 = make([plan(say="", done=True)])
        await b1.hear("move calculator to the ultrawide")
        says1 = [s["text"] for s in kinds(bus1, "say")]
        assert says1 == ["Couldn't do that"]

        # Case 2: Fast-path fails with "Couldn't find Calculator", then planner stops with empty steps ->
        # HUD shows the specific concise failure reason (NOT silent, NOT generic "done")!
        class FailDesk(FakeDesk):
            async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
                return Outcome(False, "RuntimeError: LookupError: Couldn't find Calculator")

        move_plan = plan(step("fast", fast="move_window", args='{"app":"Calculator","monitor":"ultrawide"}'))
        b2, _, _, bus2 = make([move_plan, plan(say="", done=True)], desk=FailDesk())
        await b2.hear("move calculator to the ultrawide")
        assert b2.metrics[-1].outcome == "failed"
        assert [s["text"] for s in kinds(bus2, "say")] == ["Couldn't find Calculator"]

        # Case 3: Monitor miss -> HUD shows "Couldn't match monitor 'projector'"
        class BadMonDesk(FakeDesk):
            async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
                return Outcome(False, "LookupError: Couldn't match monitor 'projector'")

        mon_plan = plan(step("fast", fast="focus_monitor", args='{"monitor":"projector"}'))
        b3, _, _, bus3 = make([mon_plan, plan(say="", done=True)], desk=BadMonDesk())
        await b3.hear("focus the projector")
        assert [s["text"] for s in kinds(bus3, "say")] == ["Couldn't match monitor 'projector'"]

        # Case 4: Ignored background chatter stays completely silent!
        b4, _, _, bus4 = make([{"steps": [], "done": True, "ignore": True}])
        await b4.hear("yeah dinner is ready")
        assert kinds(bus4, "say") == []

    asyncio.run(go())


def test_hud_model_shows_failure_card_for_3_seconds_then_clears() -> None:
    assert SAY_S == 3.0
    m = HudModel()
    m.apply({"kind": "state", "data": {"state": "listening"}}, 0.0)
    m.apply({"kind": "say", "data": {"text": "No Chrome tab matched 'Docs'"}}, 10.0)
    assert m.view(10.5).subtitle == "No Chrome tab matched 'Docs'"
    assert m.view(12.9).subtitle == "No Chrome tab matched 'Docs'"
    assert m.view(13.1).subtitle == ""


def test_parse_plan_accepts_new_fast_paths_and_scroll_target() -> None:
    p = parse_plan({
        "done": True,
        "steps": [
            {"op": "fast", "fast": "focus_monitor", "args": '{"monitor":"ultrawide"}'},
            {"op": "fast", "fast": "move_window", "args": '{"app":"calculator","monitor":"right"}'},
            {"op": "fast", "fast": "launch_app", "args": '{"app":"calculator","monitor":"ultrawide"}'},
            {"op": "fast", "fast": "window_action", "args": '{"action":"float"}'},
            {"op": "fast", "fast": "switch_tab", "args": '{"query":"Docs"}'},
            {"op": "scroll", "amount": -5, "target": "the thread list sidebar"},
        ],
    })
    assert len(p.steps) == 6
    assert p.steps[-1].target == "the thread list sidebar"
    assert "thread list sidebar" in p.steps[-1].describe()


def test_dynamic_monitors_2x2_grid() -> None:
    mons = [
        Monitor("M1", GRect(0, 0, 1920, 1080), 0, 1.0),
        Monitor("M2", GRect(0, 1080, 1920, 1080), 0, 1.0),
        Monitor("M3", GRect(1920, 0, 1920, 1080), 0, 1.0),
        Monitor("M4", GRect(1920, 1080, 1920, 1080), 0, 1.0),
    ]
    descs = {d.monitor.name: d.position for d in describe_monitors(mons)}
    assert descs == {"M1": "top left", "M2": "bottom left", "M3": "top right", "M4": "bottom right"}
    assert resolve_monitor("top right monitor", mons) == mons[2]
    assert resolve_monitor("bottom left", mons) == mons[1]


def test_tier0_router_match_priority_and_legacy_dispatches(layout: Layout, tmp_path: Path) -> None:
    app_dir = _make_desktop_dir(tmp_path)
    discord = Client("0xd", 1, "discord", "Discord | #general", GRect(0, 600, 1200, 1200), "21", 2, False, 0)
    hypr = FakeHypr(layout, [discord])
    r = Tier0Router(NESTED, hypr, desktop_dirs=[app_dir])  # type: ignore[arg-type]

    assert r.match("switch to the Docs tab", 0).name == "switch_tab"  # type: ignore[union-attr]
    assert r.match("switch to discord", 0).name == "focus_window"  # type: ignore[union-attr]
    mv = r.match("move calculator to the ultrawide", 0)
    assert mv is not None and mv.name == "move_window" and mv.args == {"monitor": "ultrawide", "app": "calculator"}
    mv_ws = r.match("move this to workspace 2", 0)
    assert mv_ws is not None and mv_ws.name == "move_window" and mv_ws.args == {"workspace": 2}
    assert r.match("focus the right monitor", 0).name == "focus_monitor"  # type: ignore[union-attr]
    assert r.match("open meeting-notes.md", 0) is None
    assert r.match("close calculator", 0) is None

    # Verify legacy (non-Lua) Hyprland fallback dispatch strings
    hypr.lua_mode = False
    assert r.run(FastPath("focus_monitor", {"monitor": "right"}, 0)).ok
    assert r.run(FastPath("window_action", {"action": "fullscreen"}, 0)).ok
    assert r.run(FastPath("window_action", {"action": "float"}, 0)).ok
    assert r.run(FastPath("window_action", {"action": "split"}, 0)).ok
    assert r.run(FastPath("window_action", {"action": "close"}, 0)).ok
    assert hypr.dispatched == ["focusmonitor DP-1", "fullscreen 0", "togglefloating", "togglesplit", "killactive"]


def test_hover_before_scroll_unfound_target_does_not_scroll_wrong_pane(layout: Layout) -> None:
    t3 = Client("0xt3", 10, "T3 Code", "PopOff", GRect(0, 600, 2000, 1400), "21", 2, False, 0)
    hypr = FakeHypr(layout, [t3])
    rec_backend = RecordingBackend(hypr)

    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = NESTED, hypr, EventBus(), EpochClock()
    e.actuator = Actuator(rec_backend, hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(NESTED, hypr)  # type: ignore[arg-type]
    e.prefer_semantic, e.decision_cap = True, 150
    e.state, e._last_obs, e._text_field = "idle", None, None
    e.reader = SimpleNamespace(read=lambda client, wake=True: ReadResult([], 0, "h0", 1.0, 1))
    e.capture = SimpleNamespace(
        capture=lambda rect, max_side: asyncio.sleep(0, result=Frame(b"\xff\xd8", rect, 1000, 700)),
    )
    e.decider = None
    e.grounder = SimpleNamespace(
        spec=SimpleNamespace(id="fake-vis", max_side=1280),
        locate=lambda text, frame: Grounding(False, None, None, "", 0.0, Usage()),
    )

    res = asyncio.run(e.scroll_at("nonexistent sidebar", -5, e.epoch.current))
    e.watch.close()
    assert not res.ok and "Couldn't find nonexistent sidebar" in res.reason
    assert rec_backend.log == []  # zero pointer moves, zero clicks, zero wheel events!


def test_chrome_bridge_recovers_from_expired_session() -> None:
    inits = 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            nonlocal inits
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n).decode())
            m = req.get("method")
            if m == "initialize":
                inits += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", f"s-{inits}")
                self.end_headers()
                self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": {}}).encode())
                return
            if m == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            if self.headers.get("Mcp-Session-Id") == "s-1":
                self.send_response(404)  # simulate expired session
                self.end_headers()
                return
            payload = {"focused_window_id": 1, "count": 1,
                       "tabs": [{"tab_id": 7, "window_id": 1, "index": 0, "active": True, "title": "Docs", "url": "https://dashboard.example.com"}]}
            rpc = {"jsonrpc": "2.0", "id": req["id"], "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(rpc).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        bridge = ChromeBridge(url=f"http://127.0.0.1:{srv.server_address[1]}/mcp", timeout=2.0)
        tabs, wid = bridge.list_tabs()
        assert inits == 2 and wid == 1 and len(tabs) == 1 and tabs[0].title == "Docs"
    finally:
        srv.shutdown()
        srv.server_close()


# ── 6. Review Regression Tests (strict close resolution, whitespace confirm backstop, polish) ──

def test_resolve_client_rejects_substring_hijacks_like_vscode_on_t3code(tmp_path: Path) -> None:
    app_dir = _make_desktop_dir(tmp_path)
    # Include a .desktop entry whose Keywords contain "code" (like Claude Desktop)
    (app_dir / "com.anthropic.Claude.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Claude\n"
        "GenericName=AI Assistant\n"
        "Keywords=ai;chat;claude;code;\n"
        "StartupWMClass=com.anthropic.Claude\n"
        "Exec=claude-desktop\n"
    )
    apps = scan_desktop_apps([app_dir])
    clients = [
        Client("0xt3", 1, "com.t3tools.T3Code", "PopOff / Workspace", GRect(0, 600, 1400, 1200), "21", 2, False, 0),
        Client("0xdisc", 2, "discord", "#dev-code-chat | Example Community - Discord",
               GRect(5120, 0, 1440, 2560), "11", 1, False, 1),
        Client("0xchr", 3, "google-chrome", "Claude - Google Chrome", GRect(6560, 0, 1440, 2560), "1", 0, False, 2),
    ]

    for bad in ("vs code", "vscode", "code", "a", "the", "calculator"):
        assert resolve_client(bad, clients, apps=apps, strict=False) is None, f"loose matched {bad!r}"
        assert resolve_client(bad, clients, apps=apps, strict=True) is None, f"strict matched {bad!r}"

    assert resolve_client("t3 code", clients, apps=apps, strict=True).address == "0xt3"  # type: ignore[union-attr]
    assert resolve_client("t3code", clients, apps=apps, strict=True).address == "0xt3"  # type: ignore[union-attr]
    assert resolve_client("discord", clients, apps=apps, strict=True).address == "0xdisc"  # type: ignore[union-attr]
    assert resolve_client("chrome", clients, apps=apps, strict=True).address == "0xchr"  # type: ignore[union-attr]

    # When real VS Code IS open, "vs code" / "vscode" / "code" resolve to it cleanly
    vscode = Client("0xvsc", 4, "Code", "main.py - Visual Studio Code", GRect(100, 700, 1200, 900), "21", 2, False, 3)
    for good in ("vs code", "vscode", "code", "Visual Studio Code"):
        assert resolve_client(good, [*clients, vscode], apps=apps, strict=True).address == "0xvsc"  # type: ignore[union-attr]


def test_close_resolves_real_window_confirms_only_when_ambiguous_and_refuses_missing_app(layout: Layout,
                                                                                      tmp_path: Path) -> None:
    app_dir = _make_desktop_dir(tmp_path)
    t3 = Client("0xt3", 1, "com.t3tools.T3Code", "PopOff / Workspace", GRect(0, 600, 1400, 1200), "21", 2, False, 0)
    calc = Client("0xcalc", 2, "omacalc", "Omacalc", GRect(5200, 100, 400, 500), "11", 1, False, 1)
    hypr = FakeHypr(layout, [t3, calc])

    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = NESTED, hypr, EventBus(), EpochClock()
    e.actuator = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(NESTED, hypr, desktop_dirs=[app_dir])  # type: ignore[arg-type]
    e.events = SimpleNamespace(wait_quiet=lambda *a, **k: None)
    e.decider = e.grounder = None
    e.state, e._last_obs, e._text_field = "idle", None, None

    desk = EngineDesk(e, dry=False)

    async def go() -> None:
        from popoff.brain.llm import BrainLLM
        from popoff.brain.spend import SpendMeter
        from .test_brain import FakeTransport, Keys

        # 1. "close VS Code" when VS Code is NOT open -> fails cleanly without prompting or closing T3Code!
        p_miss = plan(step("fast", fast="window_action", args='{"action":"close","app":"VS Code"}', destructive=True))
        b1 = VoiceBrain(desk, BrainLLM(Keys(), FakeTransport([p_miss, plan()])), e.bus, SpendMeter(1.0))  # type: ignore[arg-type]
        await b1.hear("close VS Code")
        assert kinds(e.bus, "confirm") == []
        assert getattr(hypr, "dispatched", []) == []
        assert kinds(e.bus, "say")[-1]["text"] == "Couldn't find VS Code"

        # 2. "close calculator" with exactly one omacalc open -> closes that real window (0xcalc) at once, no prompt
        p_ok = plan(step("fast", fast="window_action", args='{"action":"close","app":"calculator"}', destructive=True))
        b2 = VoiceBrain(desk, BrainLLM(Keys(), FakeTransport([p_ok])), e.bus, SpendMeter(1.0))  # type: ignore[arg-type]
        await b2.hear("close calculator")
        assert kinds(e.bus, "confirm") == []
        assert hypr.dispatched == ['hl.dsp.window.close({ window = "address:0xcalc" })']

        # 3. two omacalc windows: "close calculator" is ambiguous -> confirm naming the one it would close (the most
        #    recently focused, with its rect); declining closes nothing, approving closes exactly that one
        calc2 = Client("0xcalc2", 3, "omacalc", "Omacalc", GRect(5200, 700, 400, 500), "11", 1, False, 0)
        hypr._clients = [t3, calc, calc2]
        hypr.dispatched.clear()
        p_amb = plan(step("fast", fast="window_action", args='{"action":"close","app":"calculator"}'))
        b3 = VoiceBrain(desk, BrainLLM(Keys(), FakeTransport([p_amb, p_amb])), e.bus,  # type: ignore[arg-type]
                        SpendMeter(1.0))
        task = b3.hear("close calculator")
        await until(lambda: b3.confirming)
        ev = kinds(e.bus, "confirm")[-1]
        assert ev["action"] == "Close Omacalc" and ev["rect"] == calc2.rect.as_list()
        b3.answer(False)
        await task
        assert hypr.dispatched == []
        task = b3.hear("close calculator")
        await until(lambda: b3.confirming)
        b3.hear("yes")
        await task
        assert hypr.dispatched == ['hl.dsp.window.close({ window = "address:0xcalc2" })']

        # 4. Tier 0 backstop: a name-only close of an ambiguous app never picks a window by itself
        hypr.dispatched.clear()
        res = e.tier0.run(FastPath("window_action", {"action": "close", "app": "calculator"}, 0))
        assert not res.ok and "Several" in res.detail and hypr.dispatched == []

    asyncio.run(go())
    e.watch.close()


@pytest.mark.parametrize("raw_action", ["close ", " close", "CLOSE\n", "\tClose  "])
def test_close_detection_handles_whitespace(raw_action: str) -> None:
    st = Step("fast", fast="window_action", args={"action": raw_action}, destructive=True)
    assert is_window_close(st) and needs_confirm(st) is None

    parsed = parse_plan({"done": True, "steps": [
        {"op": "fast", "fast": "window_action", "args": json.dumps({"action": raw_action})},
    ]})
    assert parsed.steps[0].args["action"] == "close"
    assert is_window_close(parsed.steps[0])


def test_scroll_at_wraps_unexpected_errors_into_failed_step_result(layout: Layout) -> None:
    t3 = Client("0xt3", 10, "T3 Code", "PopOff", GRect(0, 600, 2000, 1400), "21", 2, False, 0)
    hypr = FakeHypr(layout, [t3])
    e = DesktopEngine.__new__(DesktopEngine)
    e.session, e.ipc, e.bus, e.epoch = NESTED, hypr, EventBus(), EpochClock()
    e.actuator = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
    e.tier0 = Tier0Router(NESTED, hypr)  # type: ignore[arg-type]
    e.prefer_semantic, e.decision_cap = True, 150
    e.state, e._last_obs, e._text_field = "idle", None, None
    e.reader = SimpleNamespace(read=lambda client, wake=True: ReadResult([], 0, "h0", 1.0, 1))
    e.capture = SimpleNamespace(capture=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("grim crashed")))
    e.decider = None
    e.grounder = SimpleNamespace(spec=SimpleNamespace(id="fake-vis", max_side=1280))

    res = asyncio.run(e.scroll_at("left sidebar", -5, e.epoch.current))
    e.watch.close()
    assert not res.ok and "grim crashed" in res.reason


def test_already_focused_noop_does_not_say_couldnt_do_that() -> None:
    async def go() -> None:
        b, _, _, bus = make([plan(say="", done=True)])
        await b.hear("focus Discord")
        assert [s["text"] for s in kinds(bus, "say")] == ["Already on discord"]
        assert b.metrics[-1].outcome == "done"

    asyncio.run(go())


