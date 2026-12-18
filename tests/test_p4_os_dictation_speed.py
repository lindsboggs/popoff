"""P4.1–P4.4: Omarchy shell IPC (``qs ipc -p``), extra OS controls (media, night light, mic, audio devices, brightness,
screenshots / recording, local paths, Hyprland window controls), dictation mode, text-editing chords, Action Speed,
custom instructions and verbal sleep.

Faked boundaries only: the shell commands (``Tier0Router._sh`` / ``subprocess.Popen`` / ``subprocess.run`` are
patched, so nothing is ever spawned), the compositor (``FakeHypr`` records dispatches), the desktop (``FakeDesk``),
the Anthropic transport, and the engine's actuator in daemon tests. The real Actuator runs against a recording
backend for the timing tests."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.brain.brain import DeskContext, Win
from popoff.brain.commands import match_local
from popoff.brain.llm import INSTRUCTIONS_HEADER, SYSTEM, BrainLLM
from popoff.brain.plan import Step, needs_confirm, parse_plan
from popoff.cli import ctl_value
from popoff.config import INSTRUCTIONS_MAX_CHARS, InstructionsFile, SettingsStore, read_instructions
from popoff.core.control import send
from popoff.core.epoch import EpochClock
from popoff.core.types import Drag, GPoint, TypeText
from popoff.daemon import Daemon
from popoff.tier0 import router as router_mod
from popoff.tier0.router import ExternalRefused, Tier0Router

from .conftest import WIN, FakeHypr
from .test_brain import FakeDesk, Keys, kinds, make, plan, step, until
from .test_daemon_hud import _utt, make_daemon
from .test_omarchy_controls import HOST

CHROME = DeskContext(Win("google-chrome", "Docs - Report", "1", "0x2"), "DP-3")
GHOSTTY = DeskContext(Win("com.mitchellh.ghostty", "~/projects", "1", "0x3"), "DP-3")


# ── fakes ──
class ShellRec:
    """Records every argv the router would run; answers like the real tools from a canned table."""

    def __init__(self, answers: dict[str, str] | None = None) -> None:
        self.argv: list[list[str]] = []
        self.answers = answers or {}

    def __call__(self, args: list[str], data: bytes | None = None) -> str:
        self.argv.append(list(args))
        return self.answers.get(" ".join(args), "")


class PopenRec:
    calls: list[list[str]] = []

    def __init__(self, argv: list[str], **kw: Any) -> None:
        PopenRec.calls.append(list(argv))


def router(hypr: FakeHypr, sh: ShellRec | None = None, allow_external: bool = True) -> Tier0Router:
    r = Tier0Router(HOST, hypr, allow_external=allow_external, desktop_dirs=[])  # type: ignore[arg-type]
    r.qs_config = "/usr/share/omarchy/shell"  # what the host has (verified with ``qs ipc -p ... show``)
    r._sh = sh or ShellRec()  # type: ignore[method-assign]
    r.which = lambda name: f"/usr/bin/{name}"  # type: ignore[assignment]
    return r


@pytest.fixture
def popen(monkeypatch: pytest.MonkeyPatch) -> type[PopenRec]:
    PopenRec.calls = []
    monkeypatch.setattr(router_mod.subprocess, "Popen", PopenRec)
    return PopenRec


# ── P4.1 Quickshell IPC ──
def test_qs_ipc_passes_the_omarchy_shell_config(hypr: FakeHypr) -> None:
    sh = ShellRec()
    r = router(hypr, sh)
    assert r.qs_argv("media", "playPause") == ["qs", "ipc", "-p", "/usr/share/omarchy/shell", "call", "media",
                                                "playPause"]
    res = r.run(r.match_direct("pause the music", 1))  # type: ignore[arg-type]
    assert res.ok and sh.argv[-1] == ["qs", "ipc", "-p", "/usr/share/omarchy/shell", "call", "media", "pause"]
    for phrase, fn in (("next track", "next"), ("previous song", "previous"), ("play pause", "playPause")):
        fp = r.match_direct(phrase, 1)
        assert fp is not None and fp.name == "media", phrase
        assert r.run(fp).ok and sh.argv[-1][-1] == fn, phrase
    fp = r.match_direct("turn on night light", 1)
    assert fp is not None and r.run(fp).ok and sh.argv[-1][-2:] == ["nightlight", "enable"]
    fp = r.match("toggle nightlight", 1)
    assert fp is not None and r.run(fp).ok and sh.argv[-1][-2:] == ["nightlight", "toggle"]
    # the planner's raw qs_ipc fast path uses the same argv (args stringified)
    assert r.run(r.match_direct("next track", 1)).ok  # type: ignore[arg-type]
    r.handlers["qs_ipc"]({"target": "osd", "function": "show", "args": ['{"kind":"volume"}']})
    assert sh.argv[-1] == ["qs", "ipc", "-p", "/usr/share/omarchy/shell", "call", "osd", "show", '{"kind":"volume"}']
    with pytest.raises(ValueError):
        r.handlers["qs_ipc"]({"target": "media"})


def test_bare_next_or_skip_is_not_a_media_command(hypr: FakeHypr) -> None:
    r = router(hypr)
    for phrase in ("next", "skip", "make it way bigger"):
        fp = r.match_direct(phrase, 1)
        assert fp is None or fp.name not in ("media", "window_action"), phrase


def test_lock_and_power_through_qs_ipc_need_confirmation() -> None:
    lock = Step("fast", fast="qs_ipc", args={"target": "lock", "function": "lock"})
    assert needs_confirm(lock) == "Lock screen"
    assert needs_confirm(Step("fast", fast="qs_ipc", args={"target": "omarchy.power", "function": "suspend"})) \
        == "Power action"
    assert needs_confirm(Step("fast", fast="qs_ipc", args={"target": "media", "function": "pause"})) is None
    assert needs_confirm(Step("fast", fast="qs_ipc", args={"target": "lock", "function": "status"})) is None


def test_brain_asks_before_locking_and_no_means_no_lock() -> None:
    async def go() -> None:
        b, desk, t, bus = make([plan(step("fast", fast="qs_ipc", args={"target": "lock", "function": "lock"}))])
        task = b.hear("lock my computer")
        await until(lambda: b.confirming)
        assert kinds(bus, "confirm")[0]["action"] == "Lock screen" and desk.calls == []
        b.hear("no")
        await task
        assert desk.calls == []
    asyncio.run(go())


def test_external_os_controls_are_refused_in_the_isolated_session(hypr: FakeHypr, popen: type[PopenRec]) -> None:
    sh = ShellRec()
    r = router(hypr, sh, allow_external=False)
    for fp in (r.match_direct("pause the music", 1), r.match_direct("mute my mic", 1),
               r.match_direct("take a screenshot", 1), r.match_direct("open my downloads folder", 1)):
        assert fp is not None
        res = r.run(fp)
        assert not res.ok and ExternalRefused.__name__ in res.detail, fp
    assert sh.argv == [] and popen.calls == []


# ── P4.2 files, mic, audio devices, brightness, capture ──
def test_open_path_expands_home_refuses_missing_and_executables(hypr: FakeHypr, tmp_path: Path,
                                                                popen: type[PopenRec]) -> None:
    (tmp_path / "Downloads").mkdir()
    (tmp_path / "notes.txt").write_text("hi")
    exe = tmp_path / "run.sh"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    r = router(hypr)
    r.session = type(HOST)({**HOST.env, "HOME": str(tmp_path)}, True, "host")
    fp = r.match_direct("open my downloads folder", 1)
    assert fp is not None and fp.name == "open_path"
    res = r.run(fp)
    assert res.ok and popen.calls == [["xdg-open", str(tmp_path / "Downloads")]]
    assert r.run(r.match("open ~/notes.txt", 1)).ok  # type: ignore[arg-type]
    assert popen.calls[-1] == ["xdg-open", str(tmp_path / "notes.txt")]
    for bad in ("~/missing.pdf", str(exe), "relative/file.txt"):
        out = r.run(router_mod.FastPath("open_path", {"path": bad}, 1))
        assert not out.ok, bad
    assert len(popen.calls) == 2  # nothing else was launched


def test_mic_mute_uses_the_default_source(hypr: FakeHypr) -> None:
    sh = ShellRec()
    r = router(hypr, sh)
    res = r.run(r.match_direct("mute my microphone", 1))  # type: ignore[arg-type]
    assert res.ok and sh.argv[-1] == ["wpctl", "set-mute", "@DEFAULT_AUDIO_SOURCE@", "1"]
    assert "can't hear" in res.detail
    assert r.run(r.match_direct("unmute the mic", 1)).ok  # type: ignore[arg-type]
    assert sh.argv[-1][-1] == "0"


SINKS = json.dumps([
    {"name": "alsa_output.pci-0000_00_1f.3.analog-stereo", "description": "Built-in Audio Analog Stereo"},
    {"name": "alsa_output.usb-Audio_Interface_2i2.analog-stereo", "description": "USB Audio Interface Headphones"},
])
SOURCES = json.dumps([
    {"name": "alsa_output.usb-Audio_Interface_2i2.analog-stereo.monitor", "description": "Monitor of USB Audio Interface",
     "monitor_of_sink": None},
    {"name": "alsa_input.usb-Audio_Interface_2i2.analog-stereo", "description": "USB Audio Interface Mic"},
])


def test_audio_devices_list_and_switch(hypr: FakeHypr) -> None:
    sh = ShellRec({"pactl -f json list sinks": SINKS, "pactl -f json list sources": SOURCES,
                   "pactl get-default-sink": "alsa_output.pci-0000_00_1f.3.analog-stereo",
                   "pactl get-default-source": "alsa_input.usb-Audio_Interface_2i2.analog-stereo"})
    r = router(hypr, sh)
    out = r.run(router_mod.FastPath("audio_devices", {"kind": "output"}, 1))
    assert out.ok and "Built-in Audio Analog Stereo (default)" in out.detail and "USB Audio Interface Headphones" in out.detail
    out = r.run(router_mod.FastPath("audio_devices", {"kind": "input"}, 1))
    assert out.ok and "Monitor of" not in out.detail and out.detail.startswith("1 input devices")
    out = r.run(router_mod.FastPath("audio_device", {"device": "headphones"}, 1))
    assert out.ok and sh.argv[-1] == ["pactl", "set-default-sink",
                                      "alsa_output.usb-Audio_Interface_2i2.analog-stereo"]
    out = r.run(router_mod.FastPath("audio_device", {"device": "bluetooth earbuds"}, 1))
    assert not out.ok and sh.argv[-1][0:2] == ["pactl", "-f"]  # no switch on a miss


def test_brightness_prefers_omarchy_then_brightnessctl(hypr: FakeHypr) -> None:
    sh = ShellRec()
    r = router(hypr, sh)
    assert r.run(r.match_direct("set brightness to 40%", 1)).ok  # type: ignore[arg-type]
    assert sh.argv[-1] == ["omarchy-brightness-display", "40%"]
    assert r.run(r.match_direct("dim the screen", 1)).ok  # type: ignore[arg-type]
    assert sh.argv[-1] == ["omarchy-brightness-display", "10%-"]
    assert r.run(router_mod.FastPath("brightness", {"delta": 20, "monitor": "DP-1"}, 1)).ok
    assert sh.argv[-1] == ["omarchy-brightness-display", "--monitor", "DP-1", "+20%"]
    r.which = lambda name: "/usr/bin/brightnessctl" if name == "brightnessctl" else None  # type: ignore[assignment]
    assert r.run(router_mod.FastPath("brightness", {"percent": 70}, 1)).ok
    assert sh.argv[-1] == ["brightnessctl", "set", "70%"]


def test_screenshot_and_screen_recording(hypr: FakeHypr, popen: type[PopenRec],
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    status = {"rc": 1}
    runs: list[list[str]] = []

    def fake_run(argv: list[str], **kw: Any) -> Any:
        runs.append(list(argv))
        return type("R", (), {"returncode": status["rc"]})()

    monkeypatch.setattr(router_mod.subprocess, "run", fake_run)
    sh = ShellRec()
    r = router(hypr, sh)
    assert r.run(r.match_direct("take a screenshot", 1)).ok  # type: ignore[arg-type]
    assert popen.calls[-1] == ["omarchy-capture-screenshot", "fullscreen"]
    assert r.run(r.match_direct("screenshot a region", 1)).ok  # type: ignore[arg-type]
    assert popen.calls[-1] == ["omarchy-capture-screenshot", "region"]
    out = r.run(r.match_direct("start recording the screen", 1))  # type: ignore[arg-type]
    assert out.ok and runs[-1] == ["omarchy-capture-screenrecording", "--status"]
    assert popen.calls[-1] == ["omarchy-capture-screenrecording", "--fullscreen"]
    status["rc"] = 0  # recording now
    n = len(popen.calls)
    out = r.run(router_mod.FastPath("screenrecord", {"action": "start"}, 1))
    assert out.ok and out.detail == "already recording" and len(popen.calls) == n
    out = r.run(r.match_direct("stop recording the screen", 1))  # type: ignore[arg-type]
    # finalization (flush wait + ffprobe/ffmpeg) runs past _sh's 3 s timeout: stop is detached, never waited on / killed
    assert out.ok and popen.calls[-1] == ["omarchy-capture-screenrecording", "--stop-recording"]
    assert not any("--stop-recording" in a for a in sh.argv)


# ── P4.2 Hyprland window controls ──
def _dispatched(hypr: FakeHypr) -> list[str]:
    return getattr(hypr, "dispatched", [])


@pytest.mark.parametrize("phrase,lua,legacy", [
    ("make the window wider", "hl.dsp.window.resize({ x = 100, y = 0, relative = true })", "resizeactive 100 0"),
    ("swap window left", 'hl.dsp.window.swap({ direction = "left" })', "swapwindow l"),
    ("focus the window to the right", 'hl.dsp.focus({ direction = "right" })', "movefocus r"),
    ("move window up", 'hl.dsp.window.move({ direction = "up" })', "movewindow u"),
    ("center the window", "hl.dsp.window.center()", "centerwindow"),
    ("group this window", "hl.dsp.group.toggle()", "togglegroup"),
    ("next window in the group", "hl.dsp.group.next()", "changegroupactive f"),
    ("toggle the scratchpad", 'hl.dsp.workspace.toggle_special("scratchpad")', "togglespecialworkspace scratchpad"),
    ("move this window to the scratchpad",
     'hl.dsp.window.move({ workspace = "special:scratchpad", follow = false })',
     "movetoworkspacesilent special:scratchpad"),
])
def test_window_controls_dispatch_lua_and_legacy(layout: Any, phrase: str, lua: str, legacy: str) -> None:
    for lua_mode, want in ((True, lua), (False, legacy)):
        hypr = FakeHypr(layout, [WIN])
        hypr.lua_mode = lua_mode
        r = router(hypr)
        fp = r.match_direct(phrase, 1)
        assert fp is not None and fp.name == "window_action", phrase
        res = r.run(fp)
        assert res.ok, res.detail
        assert _dispatched(hypr)[-1] == want, (phrase, lua_mode, _dispatched(hypr))


def test_pin_floats_a_tiled_window_first(layout: Any) -> None:
    hypr = FakeHypr(layout, [WIN])  # WIN is tiled
    r = router(hypr)
    fp = r.match_direct("pin this window", 1)
    assert fp is not None and r.run(fp).ok
    d = _dispatched(hypr)
    assert d[0].startswith('hl.dsp.window.float({ action = "on"') and d[-1].startswith("hl.dsp.window.pin(")


# ── P4.3 dictation ──
def test_dictation_types_finals_with_punctuation_and_no_llm(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, stt = make_daemon(tmp_path, [])
        desk.ctx = CHROME  # normal document editor (Discord uses Shift+Enter for newlines)
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("start dictating"))
            await until(lambda: d.dictating and eng.state == "dictating")
            cards = [e for e in kinds(eng.bus, "say") if e.get("id") == "dictation-card"]
            assert cards and cards[0]["duration_ms"] == 0
            d._final(_utt("hello comma how are you question mark"))
            await until(lambda: len(desk.calls) == 1)
            d._final(_utt("this is great"))
            await until(lambda: len(desk.calls) == 2)
            d._final(_utt("new paragraph next item period"))
            await until(lambda: len(desk.calls) == 3)
            assert desk.calls == [("type", "Hello, how are you?"), ("type", " This is great"),
                                  ("type", "\n\nNext item.")]
            assert desk.type_modes == ["insert"] * 3
            d._final(_utt("stop dictating"))
            await until(lambda: not d.dictating)
            assert any(e.get("id") == "dictation-card" for e in kinds(eng.bus, "overlay_clear"))
            assert len(desk.calls) == 3 and d.brain.llm.t.payloads == []  # type: ignore[attr-defined]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_dictation_ends_on_mute_and_on_the_stop_word(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, stt = make_daemon(tmp_path, [])
        await d.start()
        try:
            d._command("dictation mode", typed=True)  # typed while muted: auto-unmutes, the mic is needed
            await until(lambda: d.dictating and not d.muted and src.running)
            d._interrupt("stop", _utt("stop"))
            assert not d.dictating
            d._command("start dictating")
            await until(lambda: d.dictating)
            await d.mute()
            assert not d.dictating and d.muted
            assert desk.calls == []
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_edit_chords_fast_lane_skips_the_planner_but_not_in_terminals() -> None:
    async def go() -> None:
        b, desk, t, bus = make([], desk=FakeDesk(ctx=CHROME))
        await b.hear("select all")
        await b.hear("make that bold")
        await b.hear("undo")
        assert desk.calls == [("key", "ctrl+a"), ("key", "ctrl+b"), ("key", "ctrl+z")]
        assert t.payloads == []
        b2, desk2, t2, _ = make([plan(step("key", keys=["ctrl", "shift", "c"]))], desk=FakeDesk(ctx=GHOSTTY))
        await b2.hear("copy that")
        assert len(t2.payloads) == 1 and desk2.calls == [("key", "ctrl+shift+c")]  # the planner decided, not ctrl+c
    asyncio.run(go())


# ── P4.4 Action Speed ──
def test_action_speed_changes_actuator_cadence(hypr: FakeHypr) -> None:
    def typed(mode: str) -> tuple[float, int]:
        b = RecordingBackend(hypr)  # type: ignore[arg-type]
        ep = EpochClock()
        a = Actuator(b, hypr, lambda: hypr.layout, ep)  # type: ignore[arg-type]
        a.set_speed(mode)
        t0 = time.monotonic()
        a.type_text(TypeText("abcdef", ep.current))
        return time.monotonic() - t0, sum(1 for e in b.log if e[0] == "key" and e[2])

    slow, n_slow = typed("deliberate")
    quick, n_quick = typed("balanced")
    assert n_slow == n_quick == 6
    assert slow >= 5 * 0.025 * 0.9 and quick < slow / 2

    def drag_moves(mode: str) -> int:
        b = RecordingBackend(hypr)  # type: ignore[arg-type]
        ep = EpochClock()
        a = Actuator(b, hypr, lambda: hypr.layout, ep)  # type: ignore[arg-type]
        a.set_speed(mode)
        a.drag(Drag(GPoint(5200, 700), GPoint(5600, 900), ep.current, steps=10, target_client=WIN.address,
                    target_rect=WIN.rect, end_client=WIN.address, end_rect=WIN.rect))
        return sum(1 for e in b.log if e[0] == "move")

    assert drag_moves("balanced") == 11 and drag_moves("fast") == 6 and drag_moves("deliberate") == 16
    a = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, EpochClock())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        a.set_speed("ludicrous")


class SpeedActuator:
    def __init__(self) -> None:
        self.paused = False
        self.keys_up = 0
        self.speeds: list[str] = []

    def set_speed(self, mode: str) -> str:
        self.speeds.append(mode)
        return mode


def test_daemon_speed_by_voice_and_ctl_persists(tmp_path: Path) -> None:
    async def go() -> None:
        store = SettingsStore(tmp_path / "config.json")
        store.set_speed("deliberate")
        d0, eng, desk, src, stt = make_daemon(tmp_path, [])
        eng.actuator = SpeedActuator()
        d = Daemon(eng, d0.voice, d0.brain, d0.spend, tmp_path, settings=store)
        assert eng.actuator.speeds == ["deliberate"] and d.action_speed == "deliberate"  # applied at start
        await d.start()
        try:
            await d.unmute()
            d._final(_utt("go faster"))
            await until(lambda: d.action_speed == "balanced")
            d._final(_utt("action speed fast"))
            await until(lambda: d.action_speed == "fast")
            assert store.load().action_speed == "fast"
            r = await send(tmp_path, "speed-deliberate")
            assert r["action_speed"] == "deliberate" and store.load().action_speed == "deliberate"
            assert eng.actuator.speeds == ["deliberate", "balanced", "fast", "deliberate"]
            assert d.brain.llm.t.payloads == []  # type: ignore[attr-defined]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_ctl_speed_without_a_daemon_writes_the_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"keep": 1}))
    assert ctl_value("speed", "fast", runtime_dir=tmp_path / "rt", settings_path=cfg) == 0
    assert json.loads(cfg.read_text()) == {"keep": 1, "action_speed": "fast"}
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["daemon"] is False
    assert ctl_value("speed", "warp", runtime_dir=tmp_path / "rt", settings_path=cfg) == 2
    assert json.loads(cfg.read_text())["action_speed"] == "fast"


def test_settings_store_survives_a_malformed_file(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text("{not json")
    s = SettingsStore(cfg)
    assert s.load().action_speed == "balanced"
    s.set_speed("slow")
    assert json.loads(cfg.read_text())["action_speed"] == "deliberate"


# ── P4.4 custom instructions ──
def test_custom_instructions_are_bounded_reloaded_and_injected(tmp_path: Path) -> None:
    p = tmp_path / "instructions.md"
    f = InstructionsFile(p)
    assert f.get() == ""
    p.write_text("Always use Firefox for research.\x07\n")
    assert f.get() == "Always use Firefox for research."
    p.write_text("x" * (INSTRUCTIONS_MAX_CHARS * 3))
    long = read_instructions(p)
    assert len(long) <= INSTRUCTIONS_MAX_CHARS + 20 and long.endswith("[…truncated]")

    p.write_text("Prefer keyboard shortcuts.")
    llm = BrainLLM(Keys(), None, instructions_fn=InstructionsFile(p).get)  # type: ignore[arg-type]
    blocks = llm.system_blocks()
    assert [b["text"] for b in blocks] == [SYSTEM, INSTRUCTIONS_HEADER + "Prefer keyboard shortcuts."]
    assert "cache_control" in blocks[-1] and "cache_control" not in blocks[0]
    bare = BrainLLM(Keys(), None).system_blocks()  # type: ignore[arg-type]
    assert len(bare) == 1 and "cache_control" in bare[0]


def test_brain_turn_sends_custom_instructions(tmp_path: Path) -> None:
    async def go() -> None:
        p = tmp_path / "instructions.md"
        p.write_text("Call me captain.")
        b, desk, t, bus = make([plan(say="Aye.")])
        b.llm.instructions_fn = InstructionsFile(p).get
        await b.hear("what's up")
        sys_blocks = t.payloads[-1]["system"]
        assert any("Call me captain." in blk["text"] for blk in sys_blocks)
    asyncio.run(go())


# ── P4.4 verbal sleep ──
@pytest.mark.parametrize("phrase", ["hang up", "end the call", "go to sleep", "mute yourself"])
def test_verbal_sleep_mutes_and_closes_the_mic(tmp_path: Path, phrase: str) -> None:
    async def go() -> None:
        d, eng, desk, src, stt = make_daemon(tmp_path, [])
        await d.start()
        try:
            await d.unmute()
            assert src.running
            d._final(_utt(phrase))
            await until(lambda: d.muted and not src.running)
            assert eng.state == "muted" and d.brain.llm.t.payloads == []  # type: ignore[attr-defined]
        finally:
            await d.shutdown()
    asyncio.run(go())


def test_sleep_words_inside_a_sentence_are_not_commands() -> None:
    assert match_local("I should go to sleep soon") is None
    assert match_local("hang up the poster on the wall") is None
    assert match_local("go to sleep").kind == "sleep"  # type: ignore[union-attr]


def test_planner_accepts_new_os_fast_paths() -> None:
    p = parse_plan({"steps": [
        {"op": "fast", "fast": "media", "args": {"action": "next"}},
        {"op": "fast", "fast": "brightness", "args": {"percent": 30}},
        {"op": "fast", "fast": "window_action", "args": {"action": "swap", "direction": "left"}},
    ], "say": ""})
    assert [s.fast for s in p.steps] == ["media", "brightness", "window_action"]
