"""Behavioral regression tests for native audio scoping, PipeWire per-app audio, and slider controls.

Covers:
1. Removal of page-JS injection (`tab_audio` / `set_tab_audio` / `chrome_cdp` / `chrome_run` audio scripts):
   tab/stream/video audio requests fall through Tier 0 to VoiceBrain's native UI interaction instead of hooking pages.
2. Strict separation of system master volume/mute vs PipeWire per-app audio (`app_audio`) vs browser tabs/streams.
3. Context-aware direct-audio guard so bare follow-ups ("Set the volume to 0%") right after a stream/tab turn
   never hijack PC master volume.
4. Exclusion of `chromium-debug` from personal Chrome window focus / active detection & PipeWire matching.
5. PipeWire `pactl` sink-input parsing, PID + alias matching, and per-app mute/percent/delta controls.
6. Slider value hashing (`screen_hash`) and `DesktopEngine.set_slider` (absolute percent + relative delta,
   semantic `SetValue` first, exact track-fraction click fallback — never blindly clicking dead center 50%).
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from popoff.a11y.reader import ReadResult, screen_hash
from popoff.actuate.backends.null import NullBackend
from popoff.brain.brain import DeskContext, Outcome, VoiceBrain, Win
from popoff.brain.plan import FAST, Plan, PlanError, Step, parse_plan
from popoff.brain.spend import SpendMeter
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, FastPath, GPoint, GRect, Monitor, SetValue, Usage
from popoff.models.deciders import Choice
from popoff.tier0.audio import match_audio_streams, parse_sink_inputs, set_app_audio
from popoff.tier0.chrome import ChromeBridge
from popoff.tier0.router import Tier0Router

HOST = Session({"XDG_RUNTIME_DIR": "/run/user/1000", "HYPRLAND_INSTANCE_SIGNATURE": "host-sig"}, True, "host")
NESTED = Session({"XDG_RUNTIME_DIR": "/tmp/popoff-test-rt", "HYPRLAND_INSTANCE_SIGNATURE": "nested-sig"}, False, "nested")


class FakeHypr:
    lua_mode = True

    def __init__(self, clients: list[Client], monitors: list[Monitor] | None = None,
                 active_idx: int = 0) -> None:
        self._clients = list(clients)
        self._monitors = list(monitors or [
            Monitor("DP-3", GRect(0, 600, 5120, 1440), 0, 1.0, focused=True, active_workspace="21"),
            Monitor("DP-2", GRect(5120, 0, 1440, 2560), 1, 1.0, focused=False, active_workspace="11"),
            Monitor("DP-1", GRect(6560, 0, 1440, 2560), 1, 1.0, focused=False, active_workspace="1"),
        ])
        self._active_idx = active_idx
        self.dispatched: list[str] = []
        self._cursor = GPoint(100, 700)

    def monitors(self) -> list[Monitor]:
        return list(self._monitors)

    def clients(self) -> list[Client]:
        return list(self._clients)

    def active_client(self) -> Client | None:
        return self._clients[self._active_idx] if self._clients else None

    def cursor(self) -> GPoint:
        return self._cursor

    def move_cursor(self, p: GPoint) -> None:
        self._cursor = p

    def dispatch(self, cmd: str) -> str:
        self.dispatched.append(cmd)
        return "ok"


def _session_clients() -> list[Client]:
    """Synthetic multi-monitor desktop layout with Chrome, Calibre, Discord, and debug Chrome."""
    return [
        Client("0xcal", 1001, "calibre-gui", "calibre — || Calibre Library ||",
               GRect(2560, 600, 2560, 1440), "21", 0, False, 0),
        Client("0xchr", 2001, "google-chrome", "(10) example_stream - Twitch - Google Chrome",
               GRect(0, 600, 2560, 1440), "21", 0, False, 1),
        Client("0xdisc", 2002, "discord", "Discord",
               GRect(5120, 0, 1440, 2560), "11", 1, False, 2),
        Client("0xdbg", 2003, "chromium-debug", "Debug Session - Google Chrome",
               GRect(6560, 0, 1440, 2560), "1", 2, False, 0),
    ]


# ── 1. Removal of tab_audio page-JS injection + strict system-vs-app/tab audio isolation ──

def test_tab_audio_js_injection_removed() -> None:
    hypr = FakeHypr(_session_clients(), active_idx=1)
    r = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    assert "tab_audio" not in FAST
    assert "tab_audio" not in r.handlers
    assert not hasattr(ChromeBridge, "set_tab_audio")
    with pytest.raises(PlanError, match="unknown fast path"):
        parse_plan({"done": True, "steps": [{"op": "fast", "fast": "tab_audio", "args": '{"mute":true}'}]})


@pytest.mark.parametrize("utterance", [
    "Turn the volume down on this Twitch stream.",
    "Set the volume on the Twitch stream to 0%.",
    "Mute the tab in Chrome for the Twitch stream.",
    "Mute the active Chrome tab.",
    "Unmute the YouTube tab",
    "Set the YouTube video volume to 35%",
    "Turn up the volume on the Twitch stream by 20%",
    "Mute this video",
    "Turn down this stream",
    "Mute Twitch",
])
def test_browser_tab_and_stream_audio_fall_through_to_native_ui(utterance: str) -> None:
    """Tab/stream/video audio requests must NEVER be hijacked by system volume, app_audio, or JS hooks."""
    for active_idx in (0, 1):  # both Calibre active and Chrome active
        hypr = FakeHypr(_session_clients(), active_idx=active_idx)
        r = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
        assert r.match_direct(utterance, 1) is None, f"match_direct claimed {utterance!r}"
        assert r.match(utterance, 1) is None, f"match claimed {utterance!r}"


@pytest.mark.parametrize("utterance,expected_name,expected_args", [
    # Per-app PipeWire audio
    ("Mute Discord", "app_audio", {"app": "Discord", "mute": True}),
    ("Unmute Spotify", "app_audio", {"app": "Spotify", "mute": False}),
    ("Set Spotify volume to 30%", "app_audio", {"app": "Spotify", "percent": 30}),
    ("Turn down Discord", "app_audio", {"app": "Discord", "delta": -10}),
    # Genuine system master audio
    ("Set volume to 50%", "set_volume", {"percent": 50}),
    ("Set the system volume to 25 percent", "set_volume", {"percent": 25}),
    ("Turn the volume down", "set_volume", {"delta": -10}),
    ("Turn up the volume by 15%", "set_volume", {"delta": 15}),
    ("Mute", "mute", {"mute": True}),
    ("Unmute", "mute", {"mute": False}),
    ("Mute my PC", "mute", {"mute": True}),
])
def test_audio_routing_separates_app_and_system(utterance: str, expected_name: str,
                                                expected_args: dict[str, Any]) -> None:
    hypr = FakeHypr(_session_clients(), active_idx=0)  # Calibre active!
    r = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    fp_direct = r.match_direct(utterance, 1)
    assert fp_direct is not None, f"match_direct missed {utterance!r}"
    assert fp_direct.name == expected_name
    assert fp_direct.args == expected_args

    fp_match = r.match(utterance, 1)
    assert fp_match is not None and fp_match.name == expected_name and fp_match.args == expected_args


@pytest.mark.parametrize("utterance", [
    "Set the volume on the Twitch stream to 0%",
    "Set YouTube volume to 20%",
    "Set Discord volume to 40%",
    "Mute the Twitch tab",
    "Mute the active Chrome tab",
    "Mute Discord",
    "Turn down the volume on this Twitch stream",
    "Turn the volume down in Spotify",
])
def test_system_volume_never_hijacks_tab_stream_or_app_requests(utterance: str) -> None:
    hypr = FakeHypr(_session_clients(), active_idx=1)
    r = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    for fn in (r.match, r.match_direct):
        fp = fn(utterance, 1)
        assert fp is None or fp.name not in ("set_volume", "mute"), (
            f"{fn.__name__}({utterance!r}) hijacked into system audio: {fp}"
        )


def test_system_set_volume_supports_percent_and_delta() -> None:
    hypr = FakeHypr(_session_clients(), active_idx=0)
    r = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    cmds: list[list[str]] = []
    r._sh = lambda args, data=None: (cmds.append(list(args)), "")[1]  # type: ignore[method-assign]

    res1 = r.run(FastPath("set_volume", {"percent": 40}, 1))
    res2 = r.run(FastPath("set_volume", {"delta": -10}, 1))
    res3 = r.run(FastPath("set_volume", {"delta": 15}, 1))

    assert res1.ok and res2.ok and res3.ok
    assert cmds == [
        ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "40%"],
        ["wpctl", "set-volume", "-l", "1.5", "@DEFAULT_AUDIO_SINK@", "10%-"],
        ["wpctl", "set-volume", "-l", "1.5", "@DEFAULT_AUDIO_SINK@", "15%+"],
    ]


# ── 2. Context-aware direct-audio guard (bare follow-up after stream/tab turn skips system fast-lane) ──

def test_followup_bare_set_volume_skips_system_fast_lane_after_stream_turn() -> None:
    class FakeDesk:
        epoch = EpochClock()
        dry = False

        def __init__(self, router: Tier0Router) -> None:
            self.router = router
            self.fast_calls: list[tuple[str, dict[str, Any]]] = []
            self.slider_calls: list[tuple[str, int | None, int | None]] = []

        def context(self) -> DeskContext:
            return DeskContext(Win("google-chrome", "(10) example_stream - Twitch - Google Chrome", "21", "0xchr"))

        def cancel(self, reason: str) -> int:
            return self.epoch.bump(reason)

        def match_fast(self, text: str, epoch: int) -> FastPath | None:
            return self.router.match_direct(text, epoch)

        async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Outcome:
            self.fast_calls.append((name, dict(args)))
            return Outcome(True, "ok", acted=True)

        async def set_slider(self, target: str, percent: int | None, epoch: int, gate: Any = None,
                             bill: Any = None, *, delta: int | None = None) -> Outcome:
            self.slider_calls.append((target, percent, delta))
            return Outcome(True, "ok", acted=True, settle="changed")

        async def click(self, *a: Any, **kw: Any) -> Outcome:
            return Outcome(True, "ok", acted=True)

        async def type_text(self, *a: Any, **kw: Any) -> Outcome:
            return Outcome(True, "ok", acted=True)

        async def key(self, *a: Any, **kw: Any) -> Outcome:
            return Outcome(True, "ok", acted=True)

        async def scroll(self, *a: Any, **kw: Any) -> Outcome:
            return Outcome(True, "ok", acted=True)

    class FakeLLM:
        def __init__(self) -> None:
            self.prompts: list[str] = []
            self.plans = [
                Plan("", [Step("slider", target="the volume slider", delta=-15)], True),
                Plan("", [Step("slider", target="the volume slider", amount=0)], True),
            ]

        def plan(self, model: Any, prompt: str) -> tuple[Plan, Usage]:
            self.prompts.append(prompt)
            return self.plans.pop(0), Usage(model.id)

    hypr = FakeHypr(_session_clients(), active_idx=1)
    router = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    desk = FakeDesk(router)
    llm = FakeLLM()
    brain = VoiceBrain(desk, llm, EventBus(), SpendMeter(5.0))  # type: ignore[arg-type]

    async def run() -> None:
        # Turn 1: Twitch stream volume goes to VoiceBrain -> native slider delta (NEVER system audio or JS hook)
        await brain.hear("Turn the volume down on this Twitch stream.")  # type: ignore[misc]
        assert len(llm.prompts) == 1
        assert desk.fast_calls == []
        assert desk.slider_calls == [("the volume slider", None, -15)]

        # Turn 2: bare "Set the volume to 0%" right after Twitch turn MUST NOT fast-lane to system set_volume!
        await brain.hear("Set the volume to 0%.")  # type: ignore[misc]
        assert len(llm.prompts) == 2
        assert desk.fast_calls == []
        assert desk.slider_calls[-1] == ("the volume slider", 0, None)

        # Explicit "Set system volume to 50%" DOES still fast-lane to system set_volume!
        await brain.hear("Set system volume to 50%.")  # type: ignore[misc]
        assert len(llm.prompts) == 2
        assert desk.fast_calls[-1] == ("set_volume", {"percent": 50})

        # Non-audio Chrome turn ("Switch to Chrome") MUST NOT suppress subsequent bare system volume fast-lane!
        await brain.hear("Switch to Chrome.")  # type: ignore[misc]
        assert len(llm.prompts) == 2
        await brain.hear("Set volume to 65%.")  # type: ignore[misc]
        assert len(llm.prompts) == 2
        assert desk.fast_calls[-1] == ("set_volume", {"percent": 65})

    asyncio.run(run())


# ── 3. Exclusion of chromium-debug from personal Chrome detection/focus ──

def test_debug_chrome_is_never_confused_with_personal_chrome() -> None:
    clients = [
        Client("0xdbg", 3001, "chromium-debug", "Debug Session - Google Chrome",
               GRect(6560, 0, 1440, 2560), "1", 2, False, 0),
        Client("0xchr", 2001, "google-chrome", "Docs - Google Chrome",
               GRect(0, 600, 2560, 1440), "21", 0, False, 3),
    ]
    hypr = FakeHypr(clients, active_idx=0)
    r = Tier0Router(HOST, hypr, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    assert not r._active_is_chrome()
    r._focus_chrome_window("Twitch")
    assert hypr.dispatched == ['hl.dsp.focus({ window = "address:0xchr" })']


# ── 4. PipeWire pactl per-app audio parsing, matching & control ──

_SAMPLE_PACTL = """\
Sink Input #53508
\tDriver: PipeWire
\tMute: no
\tVolume: front-left: 65536 / 100% / 0.00 dB,   front-right: 65536 / 100% / 0.00 dB
\tProperties:
\t\tapplication.name = "Google Chrome"
\t\tapplication.process.id = "2001"
\t\tapplication.process.binary = "chrome"
\t\tmedia.name = "Sample video"
\t\tnode.name = "Google Chrome"

Sink Input #53599
\tDriver: PipeWire
\tMute: no
\tVolume: front-left: 65536 / 100% / 0.00 dB,   front-right: 65536 / 100% / 0.00 dB
\tProperties:
\t\tapplication.name = "Google Chrome"
\t\tapplication.process.id = "2003"
\t\tapplication.process.binary = "chrome"
\t\tmedia.name = "Playback"
\t\tnode.name = "Google Chrome"

Sink Input #54001
\tDriver: PipeWire
\tMute: no
\tVolume: front-left: 32768 /  50% / -18.06 dB,   front-right: 32768 /  50% / -18.06 dB
\tProperties:
\t\tapplication.name = "WEBRTC VoiceEngine"
\t\tapplication.process.id = "2002"
\t\tapplication.process.binary = "Discord"
\t\tmedia.name = "Voice"
\t\tnode.name = "WEBRTC VoiceEngine"
"""


def test_pipewire_app_audio_parse_match_and_control() -> None:
    streams = parse_sink_inputs(_SAMPLE_PACTL)
    assert len(streams) == 3
    assert streams[0].index == 53508 and streams[0].app_name == "Google Chrome" and streams[0].volume_pct == 100
    assert streams[2].index == 54001 and streams[2].pid == 2002 and streams[2].volume_pct == 50

    assert [s.index for s in match_audio_streams(
        streams, "chrome", client_pids={2001}, exclude_pids={2003},
    )] == [53508]
    assert [s.index for s in match_audio_streams(streams, "discord", client_pids={2002})] == [54001]
    assert match_audio_streams(streams, "spotify") == []
    assert match_audio_streams(streams, "obs") == []

    cmds: list[list[str]] = []

    def fake_sh(argv: list[str]) -> str:
        cmds.append(list(argv))
        return _SAMPLE_PACTL if argv[:3] == ["pactl", "list", "sink-inputs"] else ""

    out = set_app_audio(fake_sh, "discord", delta=-15, client_pids={2002})
    assert "down" in out and "15%" in out
    assert cmds[1:] == [
        ["pactl", "set-sink-input-volume", "54001", "35%"],
        ["pactl", "set-sink-input-mute", "54001", "0"],
    ]

    chrome_cmds: list[list[str]] = []
    hypr_host = FakeHypr(_session_clients(), active_idx=0)
    r_host = Tier0Router(HOST, hypr_host, allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    r_host._sh = lambda argv, data=None: (  # type: ignore[method-assign]
        chrome_cmds.append(list(argv)),
        _SAMPLE_PACTL if argv[:3] == ["pactl", "list", "sink-inputs"] else "",
    )[1]
    res_chr = r_host.run(FastPath("app_audio", {"app": "chrome", "mute": True}, 1))
    assert res_chr.ok
    assert chrome_cmds[1:] == [["pactl", "set-sink-input-mute", "53508", "1"]]

    with pytest.raises(LookupError, match="No active audio stream"):
        set_app_audio(fake_sh, "spotify", mute=True)

    hypr = FakeHypr(_session_clients(), active_idx=0)
    r_iso = Tier0Router(NESTED, hypr, allow_external=False, desktop_dirs=[])  # type: ignore[arg-type]
    res_iso = r_iso.run(FastPath("app_audio", {"app": "discord", "mute": True}, 1))
    assert not res_iso.ok and "escape the isolated session" in res_iso.detail


# ── 5. Slider value hashing + DesktopEngine.set_slider (absolute + relative delta + track-fraction fallback) ──

def test_slider_value_changes_screen_hash() -> None:
    client = Client("0xchr", 1, "google-chrome", "Twitch", GRect(0, 600, 2560, 1440), "21", 0, False, 0)
    c_before = [Candidate(73, "slider", "Volume", GRect(144, 1729, 132, 20), value="17%")]
    c_after = [Candidate(73, "slider", "Volume", GRect(144, 1729, 132, 20), value="50%")]
    assert screen_hash(client, c_before) != screen_hash(client, c_after)


def test_slider_track_point_maps_horizontal_and_vertical_accurately() -> None:
    horiz = GRect(144, 1729, 132, 20)
    p0 = DesktopEngine.slider_track_point(horiz, 0)
    p50 = DesktopEngine.slider_track_point(horiz, 50)
    p100 = DesktopEngine.slider_track_point(horiz, 100)
    assert p0.x < 150 and p0.y == 1739
    assert abs(p50.x - 210) <= 1 and p50.y == 1739
    assert p100.x > 270 and p100.y == 1739

    vert = GRect(500, 100, 20, 200)
    v0 = DesktopEngine.slider_track_point(vert, 0)
    v100 = DesktopEngine.slider_track_point(vert, 100)
    assert v0.y > 290 and v100.y < 110


def test_engine_set_slider_absolute_relative_and_fallback() -> None:
    slider_rect = GRect(144, 1729, 132, 20)
    client = Client("0xchr", 1, "google-chrome", "Twitch", GRect(0, 600, 2560, 1440), "21", 0, False, 0)
    cand = Candidate(73, "slider", "Volume", slider_rect, value="50%")

    class FakeReader:
        read_gen = 1

        def __init__(self, accept_semantic: bool, cur_pct: float | None = 50.0) -> None:
            self.accept_semantic = accept_semantic
            self.cur_pct = cur_pct
            self.set_calls: list[tuple[int, float]] = []

        def read(self, c: Client, wake: bool = True, **kw: Any) -> ReadResult:
            return ReadResult([cand], 10, screen_hash(c, [cand]), 1.0, 1, "chrome", "chromium", "", read_gen=1)

        def read_value_percent(self, cid: int, **kw: Any) -> float | None:
            return self.cur_pct

        def set_value(self, cid: int, pct: float, **kw: Any) -> str:
            self.set_calls.append((cid, pct))
            if not self.accept_semantic:
                raise LookupError("slider ignored AT-SPI set_current_value")
            return f"set_value {round(pct)}%"

        def close(self) -> None:
            pass

    class FakeDecider:
        class spec:
            id = "fake-decider"
            max_choices = 150

        def choose(self, text: str, cands: list[Candidate], rect: GRect, cls: str) -> Choice:
            return Choice(73, 0.99, [("73", 0.99)], Usage("fake-decider"))

    class RecordingBackend(NullBackend):
        def __init__(self) -> None:
            super().__init__()
            self.moves: list[GPoint] = []
            self.buttons: list[tuple[int, bool]] = []

        def move(self, p: GPoint) -> None:
            self.moves.append(p)

        def button(self, code: int, down: bool) -> None:
            self.buttons.append((code, down))

    async def run() -> None:
        backend_a = RecordingBackend()
        eng_a = DesktopEngine.__new__(DesktopEngine)
        eng_a.session = NESTED
        eng_a.ipc = FakeHypr([client])  # type: ignore[assignment]
        eng_a.events = type("E", (), {"wait_quiet": lambda *a, **kw: (0.0, True), "stop": lambda *a: None})()  # type: ignore[assignment]
        eng_a.bus = EventBus()
        eng_a.epoch = EpochClock()
        eng_a.reader = FakeReader(accept_semantic=True)  # type: ignore[assignment]
        eng_a.capture = None  # type: ignore[assignment]
        from popoff.actuate.actuator import Actuator
        eng_a.actuator = Actuator(backend_a, eng_a.ipc, eng_a.layout, eng_a.epoch, readback=False)
        eng_a.watch = type("W", (), {"arm": lambda *a: None, "disarm": lambda *a: None, "expect_transition": lambda *a: None})()  # type: ignore[assignment]
        eng_a.tier0 = None  # type: ignore[assignment]
        eng_a.decider = FakeDecider()  # type: ignore[assignment]
        eng_a.grounder = None
        eng_a.prefer_semantic = True
        eng_a.decision_cap = 150
        eng_a.recorder = None
        eng_a.state = "idle"
        eng_a._last_obs = None
        eng_a._text_field = None
        eng_a._refs_pinned = 0
        eng_a.warm = None

        # Case A: Semantic AT-SPI Value succeeds -> zero pointer motion!
        r_sem = await eng_a.set_slider("Volume slider", 0, eng_a.epoch.current, settle_mode="none")
        assert r_sem.ok and isinstance(r_sem.action, SetValue)
        assert eng_a.reader.set_calls == [(73, 0.0)]  # type: ignore[attr-defined]
        assert backend_a.moves == [] and backend_a.buttons == []

        # Case A2: Relative delta (-15% from 50% -> 35%) uses live AT-SPI value!
        r_rel = await eng_a.set_slider("Volume slider", None, eng_a.epoch.current, delta=-15, settle_mode="none")
        assert r_rel.ok and isinstance(r_rel.action, SetValue) and r_rel.action.percent == 35.0
        assert eng_a.reader.set_calls[-1] == (73, 35.0)  # type: ignore[attr-defined]

        # Case B: AT-SPI Value refused -> falls back to clicking exact track fraction (0% -> left edge)!
        backend_b = RecordingBackend()
        eng_a.reader = FakeReader(accept_semantic=False)  # type: ignore[assignment]
        eng_a.actuator = Actuator(backend_b, eng_a.ipc, eng_a.layout, eng_a.epoch, readback=False)
        r_fb = await eng_a.set_slider("Volume slider", 0, eng_a.epoch.current, settle_mode="none")
        assert r_fb.ok and r_fb.tier == "tier1-pointer"
        assert len(backend_b.moves) == 1
        assert backend_b.moves[0].x == 146 and backend_b.moves[0].y == 1739

        # Case B2: Relative delta with AT-SPI SetValue refused -> falls back to track-fraction at 35% (50 - 15)!
        backend_b2 = RecordingBackend()
        eng_a.reader = FakeReader(accept_semantic=False, cur_pct=None)  # parses cand.value="50%"
        eng_a.actuator = Actuator(backend_b2, eng_a.ipc, eng_a.layout, eng_a.epoch, readback=False)
        r_fb2 = await eng_a.set_slider("Volume slider", None, eng_a.epoch.current, delta=-15, settle_mode="none")
        assert r_fb2.ok and r_fb2.tier == "tier1-pointer"
        expected_35 = DesktopEngine.slider_track_point(slider_rect, 35.0)
        assert backend_b2.moves == [expected_35]

        # Case C: Gate declines -> ZERO input emitted!
        backend_c = RecordingBackend()
        eng_a.reader = FakeReader(accept_semantic=True)  # type: ignore[assignment]
        eng_a.actuator = Actuator(backend_c, eng_a.ipc, eng_a.layout, eng_a.epoch, readback=False)

        async def decline_gate(_res: Any) -> bool:
            return False

        r_dec = await eng_a.set_slider("Volume slider", 0, eng_a.epoch.current, gate=decline_gate, settle_mode="none")
        assert not r_dec.ok and r_dec.reason == "declined"
        assert eng_a.reader.set_calls == [] and backend_c.moves == [] and backend_c.buttons == []  # type: ignore[attr-defined]

        # Case D: Decider returns a non-slider button -> MUST NOT track-click the button!
        btn_cand = Candidate(73, "push button", "Mute", GRect(100, 1729, 32, 20))
        backend_d = RecordingBackend()

        class ButtonReader(FakeReader):
            def read(self, c: Client, wake: bool = True, **kw: Any) -> ReadResult:
                return ReadResult([btn_cand], 10, screen_hash(c, [btn_cand]), 1.0, 1, "chrome", "chromium", "", read_gen=1)

        eng_a.reader = ButtonReader(accept_semantic=False)  # type: ignore[assignment]
        eng_a.actuator = Actuator(backend_d, eng_a.ipc, eng_a.layout, eng_a.epoch, readback=False)
        r_btn = await eng_a.set_slider("Volume slider", 0, eng_a.epoch.current, settle_mode="none")
        assert not r_btn.ok and "not a slider" in r_btn.reason
        assert backend_d.moves == [] and backend_d.buttons == []

        # Case E: Decider returns a spin button whose SetValue fails -> MUST NOT track-click spin button arrows!
        spin_cand = Candidate(73, "spin button", "Font size", GRect(100, 1729, 80, 24))
        backend_e = RecordingBackend()

        class SpinReader(FakeReader):
            def read(self, c: Client, wake: bool = True, **kw: Any) -> ReadResult:
                return ReadResult([spin_cand], 10, screen_hash(c, [spin_cand]), 1.0, 1, "chrome", "chromium", "", read_gen=1)

        eng_a.reader = SpinReader(accept_semantic=False)  # type: ignore[assignment]
        eng_a.actuator = Actuator(backend_e, eng_a.ipc, eng_a.layout, eng_a.epoch, readback=False)
        r_spin = await eng_a.set_slider("Font size", 0, eng_a.epoch.current, settle_mode="none")
        assert not r_spin.ok and "not a slider track" in r_spin.reason
        assert backend_e.moves == [] and backend_e.buttons == []

    asyncio.run(run())


def test_parse_plan_supports_app_audio_and_absolute_or_relative_slider() -> None:
    p = parse_plan({
        "done": True,
        "steps": [
            {"op": "fast", "fast": "app_audio", "args": '{"app":"discord","delta":-10}'},
            {"op": "slider", "target": "brightness slider", "amount": 25},
            {"op": "slider", "target": "volume slider", "amount": 0},
            {"op": "slider", "target": "volume slider", "delta": -15},
        ],
    })
    assert [s.op for s in p.steps] == ["fast", "slider", "slider", "slider"]
    assert p.steps[0].fast == "app_audio" and p.steps[0].args == {"app": "discord", "delta": -10}
    assert p.steps[1].target == "brightness slider" and p.steps[1].amount == 25 and p.steps[1].delta is None
    assert p.steps[2].target == "volume slider" and p.steps[2].amount == 0 and p.steps[2].delta is None
    assert p.steps[3].target == "volume slider" and p.steps[3].delta == -15

    with pytest.raises(PlanError, match="explicit integer amount"):
        parse_plan({"done": True, "steps": [{"op": "slider", "target": "brightness slider"}]})
    with pytest.raises(PlanError, match="out of range"):
        parse_plan({"done": True, "steps": [{"op": "slider", "target": "brightness slider", "amount": 150}]})
    with pytest.raises(PlanError, match="out of range"):
        parse_plan({"done": True, "steps": [{"op": "slider", "target": "brightness slider", "amount": -5}]})
    with pytest.raises(PlanError, match="out of range"):
        parse_plan({"done": True, "steps": [{"op": "slider", "target": "brightness slider", "delta": 0}]})
