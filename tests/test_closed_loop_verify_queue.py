"""Closed-loop outcome verification, silent-no-op recovery, A-then-B turn queuing, and stalled-LLM recovery.

End to end through the real ``VoiceBrain`` -> ``EngineDesk`` -> ``DesktopEngine`` -> ``Tier0Router`` stack. The faked
boundaries are only the ones PopOff cannot own in a test:

* the compositor: ``FakeHypr`` (Hyprland IPC) plus a test-owned Unix socket that plays Hyprland's ``.socket2.sock``
  for the *real* ``EventStream`` reader;
* the app on screen: a tiny "browser" whose pixels (luma thumbnail) and title change only when it really reacts to
  the keys PopOff emits through the real ``Actuator`` (``RecordingBackend`` = the kernel input boundary);
* the OS launchers: real detached subprocesses (``xdg-open`` / ``wpctl`` shell scripts on a private ``PATH``) that
  exit non-zero, exit 0 doing nothing, or exit 0 after "opening" something;
* the Anthropic API: queued plans over a fake transport, or a real ``httpx`` transport against a local HTTP server
  that stalls.

Nothing here can reach the host desktop: the child env has no ``WAYLAND_DISPLAY`` and ``PATH`` holds only the
test scripts.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.actuate import keys as K
from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.takeover import TakeoverWatch
from popoff.brain.brain import EngineDesk, VoiceBrain
from popoff.brain.llm import HAIKU, BrainLLM
from popoff.brain.spend import SpendMeter
from popoff.core import engine as engine_mod
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, Frame, GRect
from popoff.hypr.events import EventStream
from popoff.hypr.geometry import Layout
from popoff.models.http import ProviderError, Transport, stall_timeout
from popoff.tier0.router import Tier0Router

from .conftest import FakeHypr
from .test_brain import DISCORD, FakeDesk, FakeTransport, Keys, kinds, plan, step

CHROME = Client("0xchr", 10, "google-chrome", "New Tab - Google Chrome", GRect(0, 600, 2560, 1440), "21", 0, False, 1)
FOLIO = Client("0xfol", 11, "folio", "Downloads", GRect(2560, 600, 2560, 1440), "21", 0, False, 0)
KITTY = Client("0xkit", 12, "kitty", "~", GRect(5120, 0, 1440, 2560), "11", 1, False, 2)


# ── boundaries ──

class Socket2:
    """Plays Hyprland's ``.socket2.sock``: the real ``EventStream`` connects here and reads event lines."""

    def __init__(self) -> None:
        self.dir = tempfile.mkdtemp(prefix="pp-s2-", dir="/tmp")  # short: AF_UNIX paths are capped at 108 bytes
        self.path = os.path.join(self.dir, "s2.sock")
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(self.path)
        self.srv.listen(1)
        self.conn: socket.socket | None = None
        self._ready = threading.Event()
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        self.conn, _ = self.srv.accept()
        self._ready.set()

    def emit(self, line: str) -> None:
        self._ready.wait(2)
        assert self.conn is not None
        self.conn.sendall((line + "\n").encode())

    def close(self) -> None:
        for s in (self.conn, self.srv):
            if s is not None:
                s.close()
        shutil.rmtree(self.dir, ignore_errors=True)


class Browser:
    """The app on screen. Its pixels change only when it really reacts: Ctrl+L focuses the address bar and Enter
    then navigates (new page pixels + a window title event), a bare Enter / a dead button do nothing."""

    def __init__(self, hypr: FakeHypr, s2: Socket2) -> None:
        self.hypr, self.s2 = hypr, s2
        self.page = "newtab"
        self.address_bar = False
        self.mods: set[int] = set()

    def sig(self) -> str:
        return f"luma-{self.page}-{'bar' if self.address_bar else 'page'}"

    def on_key(self, code: int, down: bool) -> None:
        if code in (K.code("ctrl"), K.code("shift")):
            (self.mods.add if down else self.mods.discard)(code)
            return
        if not down:
            return
        if code == K.code("l") and K.code("ctrl") in self.mods:
            self.address_bar = True
        elif code == K.code("enter") and self.address_bar:
            self.address_bar = False
            self.page = "extensions"
            self.hypr._clients = [dataclasses.replace(c, title="Extensions - Google Chrome")
                                  if c.address == CHROME.address else c for c in self.hypr._clients]
            self.s2.emit(f"windowtitlev2>>{CHROME.address[2:]},Extensions - Google Chrome")

    def open_url_externally(self) -> None:
        """What a working external open does: the browser shows the page and retitles its window."""
        self.page = "github"
        self.s2.emit(f"windowtitlev2>>{CHROME.address[2:]},GitHub - Google Chrome")


class AppBackend(RecordingBackend):
    """The kernel input boundary: records every primitive and lets the focused app react to keys."""

    def __init__(self, hypr: FakeHypr, app: Browser) -> None:
        super().__init__(hypr)
        self.app = app

    def key(self, code: int, down: bool) -> None:
        super().key(code, down)
        self.app.on_key(code, down)


class ScreenCapture:
    """Screencopy boundary: a 32x32 luma signature of whatever the app currently shows."""

    def __init__(self, app: Browser) -> None:
        self.app = app
        self.sigs = 0

    def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
        self.sigs += 1
        return self.app.sig()

    def capture_sync(self, rect: GRect, max_side: int = 1280) -> Frame:
        return Frame(b"", rect, 64, 36)

    async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
        return self.capture_sync(rect, max_side)


class CanvasReader:
    """AT-SPI boundary for a canvas-like page: no accessibility tree (vision verification decides)."""

    read_gen = 0

    def read(self, client: Any, wake: bool = True, *, commit_if: Any = None) -> Any:
        return SimpleNamespace(candidates=[], walk_ms=0.0, wake_rounds=0, screen_hash="empty", total_nodes=0,
                               geom_ok=True)


def _script(bin_dir: Path, name: str, body: str) -> None:
    p = bin_dir / name
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)


class Rig:
    """The real engine + brain wired to the boundaries above."""

    def __init__(self, tmp: Path, layout: Layout, plans: list[dict[str, Any]], *, xdg_open: str = "exit 0",
                 fast_lane: bool = False, clients: list[Client] | None = None) -> None:
        self.tmp = tmp
        self.bin = tmp / "bin"
        self.bin.mkdir()
        (tmp / "apps").mkdir()
        self.marker = tmp / "xdg-open.calls"
        _script(self.bin, "xdg-open", f'echo "$@" >> "{self.marker}"\n{xdg_open}')
        _script(self.bin, "wpctl", f'echo "$@" >> "{tmp / "wpctl.calls"}"\nexit 0')
        self.session = Session({"PATH": str(self.bin), "HOME": str(tmp), "XDG_RUNTIME_DIR": str(tmp),
                                "HYPRLAND_INSTANCE_SIGNATURE": "closed-loop-test"}, True, "test")
        self.hypr = FakeHypr(layout, list(clients or [FOLIO, CHROME, KITTY]))
        self.s2 = Socket2()
        self.app = Browser(self.hypr, self.s2)
        self.hypr.on_dispatch = self._dispatched

        e = DesktopEngine.__new__(DesktopEngine)
        e.session, e.ipc, e.bus, e.epoch = self.session, self.hypr, EventBus(), EpochClock()
        e.actuator = Actuator(AppBackend(self.hypr, self.app), self.hypr, lambda: self.hypr.layout,  # type: ignore[arg-type]
                              e.epoch)
        e.actuator.type_char_gap_s = 0.0
        e.watch = TakeoverWatch(self.hypr, e.actuator, e._on_takeover, poll_ms=2, enable_evdev=False)  # type: ignore[arg-type]
        e.tier0 = Tier0Router(self.session, self.hypr, allow_external=True,  # type: ignore[arg-type]
                              desktop_dirs=[tmp / "apps"])
        e.events = EventStream(self.session, socket_path=self.s2.path).start()
        e.capture = ScreenCapture(self.app)  # type: ignore[assignment]
        e.reader = CanvasReader()  # type: ignore[assignment]
        e.decider = e.grounder = None
        e.decision_cap, e.prefer_semantic = 40, True
        e.state, e._last_obs, e._text_field = "idle", None, None
        self.engine = e
        self.desk = EngineDesk(e)
        self.t = FakeTransport(plans)
        self.brain = VoiceBrain(self.desk, BrainLLM(Keys(), self.t), e.bus, SpendMeter(1.0),  # type: ignore[arg-type]
                                fast_lane=fast_lane)

    def _dispatched(self, arg: str) -> None:
        if "focus({ window" in arg:  # Hyprland announces the focus change on socket2
            act = self.hypr.active_client()
            if act is not None:
                self.s2.emit(f"activewindowv2>>{act.address[2:]}")

    def prompts(self) -> list[str]:
        """The text of each planner request (perception may attach a screenshot block before it)."""
        out = []
        for c in self.t.prompts():
            out.append(c if isinstance(c, str) else "\n".join(b.get("text", "") for b in c if isinstance(b, dict)))
        return out

    def xdg_calls(self) -> list[str]:
        return self.marker.read_text().splitlines() if self.marker.exists() else []

    def says(self) -> list[str]:
        return [d["text"] for d in kinds(self.engine.bus, "say")]

    def keys_down(self) -> list[int]:
        return [x[1] for x in self.engine.actuator.backend.log if x[0] == "key" and x[2]]

    def close(self) -> None:
        self.engine.watch.close()
        self.engine.events.stop()
        self.s2.close()


@pytest.fixture
def fast_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shorter launcher grace windows (the logic is the same, the suite just doesn't wait 1.5-4 s per no-op)."""
    monkeypatch.setattr(engine_mod, "OPEN_EXIT_GRACE_MS", 250)
    monkeypatch.setattr(engine_mod, "LAUNCH_ALIVE_MS", 1500)


FOCUS_CHROME = step("fast", fast="focus_window", args='{"address": "0xchr", "label": "google-chrome"}')
OPEN_EXT = step("fast", fast="open_url", args='{"url": "chrome://extensions"}')
NATIVE_UI = plan(step("key", keys=["ctrl", "l"]), step("type", text="chrome://extensions"), step("key", keys=["enter"]))


# ── 1. the live failure, replayed: exit-0 launcher that changed nothing -> replanned into the app's native UI ──

def test_exit0_open_url_that_changes_nothing_is_detected_and_replanned_into_native_ui(
        tmp_path: Path, layout: Layout, fast_grace: None) -> None:
    rig = Rig(tmp_path, layout, [plan(FOCUS_CHROME, OPEN_EXT), NATIVE_UI])

    async def go() -> None:
        await rig.brain.hear("Open the Chrome extensions page.")  # type: ignore[misc]

    try:
        asyncio.run(go())
        assert rig.xdg_calls() == ["chrome://extensions"]  # the detached launcher really ran (and exited 0)
        m = rig.brain.metrics[-1]
        assert m.outcome == "done" and m.rounds == 2, m
        prompts = rig.prompts()
        assert "open_url" in prompts[1] and "VERIFIED NOTHING HAPPENED" in prompts[1]
        assert "native UI" in prompts[1]  # the general recovery hint, no app/URL-specific rule
        # the native-UI recovery really drove the app: Ctrl+L, typed the URL, Enter -> the page changed
        assert rig.app.page == "extensions"
        assert rig.hypr.active_client().address == CHROME.address  # type: ignore[union-attr]
        assert K.code("enter") in rig.keys_down()
        # verification ran after the input, never before it: the first action is still instant
        assert m.first_action_ms is not None and m.first_action_ms < 250 < m.total_ms
        assert not any(s.startswith("Tried") for s in rig.says())
    finally:
        rig.close()


# ── 2. immediate non-zero launcher exit -> a hard failure fed into the replan loop ──

def test_open_url_launcher_nonzero_exit_fails_fast_and_replans(tmp_path: Path, layout: Layout,
                                                               fast_grace: None) -> None:
    rig = Rig(tmp_path, layout, [plan(FOCUS_CHROME, OPEN_EXT), NATIVE_UI],
              xdg_open="echo \"xdg-open: no method available for opening '$1'\" >&2\nexit 4")

    async def go() -> None:
        await rig.brain.hear("Open the Chrome extensions page.")  # type: ignore[misc]

    try:
        asyncio.run(go())
        prompts = rig.prompts()
        assert "FAILED (Couldn't open chrome://extensions: xdg-open exited 4" in prompts[1]
        assert "no method available" in prompts[1]  # the launcher's own stderr explains why
        assert rig.brain.metrics[-1].outcome == "done" and rig.app.page == "extensions"
    finally:
        rig.close()


# ── 3. an exit-0 launcher that really opened something is verified from the desktop events: no false replan ──

def test_exit0_open_url_that_really_opened_is_verified_without_a_replan(tmp_path: Path, layout: Layout,
                                                                       fast_grace: None) -> None:
    rig = Rig(tmp_path, layout, [plan(FOCUS_CHROME, step("fast", fast="open_url",
                                                         args='{"url": "https://github.com"}'))],
              xdg_open="exit 0")
    real_open = rig.engine.tier0._open_url

    def open_then_browser_shows_it(a: dict[str, Any]) -> str:
        r = real_open(a)  # the real detached xdg-open subprocess

        def later() -> None:
            time.sleep(0.12)  # the browser takes a moment to show the page after the handoff
            rig.app.open_url_externally()
        threading.Thread(target=later, daemon=True).start()
        return r
    rig.engine.tier0.handlers["open_url"] = open_then_browser_shows_it

    async def go() -> None:
        await rig.brain.hear("open github")  # type: ignore[misc]

    try:
        asyncio.run(go())
        m = rig.brain.metrics[-1]
        assert m.outcome == "done" and m.rounds == 1 and len(rig.t.payloads) == 1
        assert rig.xdg_calls() == ["https://github.com"]
    finally:
        rig.close()


# ── 4. Tier-0 fast lane: a no-op open is no longer reported done; it falls back to the planner ──

def test_tier0_fast_lane_noop_falls_back_to_planner(tmp_path: Path, layout: Layout, fast_grace: None) -> None:
    rig = Rig(tmp_path, layout, [NATIVE_UI], fast_lane=True, clients=[CHROME, FOLIO, KITTY])

    async def go() -> None:
        await rig.brain.hear("open github.com")  # type: ignore[misc]

    try:
        asyncio.run(go())
        m = rig.brain.metrics[-1]
        assert m.models == ["tier0-fast", "claude-haiku-5-5"], m.models
        assert "VERIFIED NOTHING HAPPENED" in rig.prompts()[0]
        assert m.outcome == "done" and rig.app.page == "extensions"
    finally:
        rig.close()


# ── 5. terminal done=True keys and clicks that leave the screen unchanged ──

def test_terminal_key_that_changes_nothing_is_replanned(tmp_path: Path, layout: Layout) -> None:
    # a bare Enter (address bar not focused) changes nothing; the replan focuses it first
    rig = Rig(tmp_path, layout, [plan(step("key", keys=["enter"])), NATIVE_UI], clients=[CHROME, FOLIO])

    async def go() -> None:
        await rig.brain.hear("go to the extensions page")  # type: ignore[misc]

    try:
        asyncio.run(go())
        assert "key enter: ok (settle=no_change: screen unchanged)" in rig.prompts()[1]
        assert rig.brain.metrics[-1].outcome == "done" and rig.app.page == "extensions"
    finally:
        rig.close()


class ButtonsReader:
    """AT-SPI boundary of a settings page: 'Save changes' is dead (nothing happens), 'Apply' really applies."""

    def __init__(self) -> None:
        self.state = "dirty"
        self.read_gen = 0
        self.activated: list[str] = []
        self.cands = [Candidate(0, "push button", "Save changes", GRect(100, 700, 120, 30), actions=("press",)),
                      Candidate(1, "push button", "Apply", GRect(240, 700, 80, 30), actions=("press",)),
                      Candidate(2, "push button", "Save", GRect(340, 700, 80, 30), actions=("press",)),
                      Candidate(3, "push button", "Done", GRect(440, 700, 80, 30), actions=("press",))]

    def read(self, client: Any, wake: bool = True, *, commit_if: Any = None) -> Any:
        return SimpleNamespace(candidates=list(self.cands), walk_ms=0.0, wake_rounds=0,
                               screen_hash=f"tree-{self.state}", total_nodes=9, geom_ok=True)

    def node(self, cid: int) -> Any:
        return None

    def activate(self, cid: int, action_name: str = "") -> str:
        raise AssertionError("a click must be real pointer input, never an AT-SPI Activate")

    def press_at(self, p: Any) -> None:
        """The app reacting to a real pointer press: whichever button is under the cursor."""
        hit = next((c for c in self.cands if c.rect.contains(p)), None)
        if hit is not None:
            self.activated.append(hit.name)
            if hit.name == "Apply":
                self.state = "applied"


def _wire_pointer(rig: Any, reader: ButtonsReader) -> None:
    be = rig.engine.actuator.backend
    orig = be.button

    def button(code: int, down: bool) -> None:
        orig(code, down)
        if down:
            reader.press_at(be.cursor)

    be.button = button


def test_terminal_click_that_changes_nothing_is_replanned_then_a_clear_message_if_nothing_works(
        tmp_path: Path, layout: Layout) -> None:
    rig = Rig(tmp_path, layout, [plan(step("click", target="Save changes")), plan(step("click", target="Apply"))],
              clients=[CHROME])
    rig.engine.reader = ButtonsReader()  # type: ignore[assignment]
    _wire_pointer(rig, rig.engine.reader)  # type: ignore[arg-type]

    async def go() -> None:
        await rig.brain.hear("save the settings")  # type: ignore[misc]

    try:
        asyncio.run(go())
        assert rig.engine.reader.activated == ["Save changes", "Apply"]  # type: ignore[attr-defined]
        assert "(settle=no_change: screen unchanged)" in rig.prompts()[1]
        assert rig.brain.metrics[-1].outcome == "done" and rig.brain.metrics[-1].rounds == 2
    finally:
        rig.close()

    # nothing the planner tries changes anything: two more tries (the last on the frontier model), then the HUD
    # says so plainly instead of dropping back to listening
    (tmp_path / "b").mkdir()
    rig2 = Rig(tmp_path / "b", layout, [plan(step("click", target=t)) for t in ("Save changes", "Save", "Done")],
               clients=[CHROME])
    rig2.engine.reader = ButtonsReader()  # type: ignore[assignment]
    _wire_pointer(rig2, rig2.engine.reader)  # type: ignore[arg-type]

    async def go2() -> None:
        await rig2.brain.hear("save the settings")  # type: ignore[misc]

    try:
        asyncio.run(go2())
        m = rig2.brain.metrics[-1]
        assert m.outcome == "failed" and m.rounds == 3 and m.models[-1] == "claude-sonnet-5-5"
        assert rig2.engine.reader.activated == ["Save changes", "Save", "Done"]  # type: ignore[attr-defined]
        assert rig2.says()[-1] == "Tried, but clicking Done changed nothing"
    finally:
        rig2.close()


# ── 6. non-visual actions never trigger a false no_change replan ──

def test_non_visual_actions_are_not_verified_on_screen(tmp_path: Path, layout: Layout) -> None:
    rig = Rig(tmp_path, layout, [plan(step("fast", fast="set_volume", args='{"percent": 30}'))])

    async def go() -> None:
        await rig.brain.hear("set the volume to 30")  # type: ignore[misc]

    try:
        asyncio.run(go())
        m = rig.brain.metrics[-1]
        assert m.outcome == "done" and m.rounds == 1 and len(rig.t.payloads) == 1
        assert (tmp_path / "wpctl.calls").read_text().split() == ["set-volume", "@DEFAULT_AUDIO_SINK@", "30%"]
        assert rig.brain.history[-1].did == ['set_volume {"percent": 30}: ok']
        # at most the baseline primed while planning; no post-action screen comparison ran
        assert rig.engine.capture.sigs <= 1  # type: ignore[attr-defined]
    finally:
        rig.close()


# ── 7. A-then-B: Task B arrives while Task A is verifying / recovering, and runs right after it ──

def test_follow_up_arriving_during_verification_runs_after_the_recovered_task(
        tmp_path: Path, layout: Layout, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "OPEN_EXIT_GRACE_MS", 600)
    focus_kitty = plan(step("fast", fast="focus_window", args='{"address": "0xkit", "label": "kitty"}'))
    rig = Rig(tmp_path, layout, [plan(FOCUS_CHROME, OPEN_EXT), NATIVE_UI, focus_kitty])

    async def go() -> None:
        a = rig.brain.hear("Open the Chrome extensions page.")
        t_end = time.monotonic() + 3
        while not rig.xdg_calls():  # A has emitted its open_url and is now verifying it
            assert time.monotonic() < t_end
            await asyncio.sleep(0.01)
        b = rig.brain.hear("then switch to the terminal")
        assert a is not None and b is not None and b is not a
        assert len(rig.t.payloads) == 1  # B is not planned on top of A
        await asyncio.sleep(0.05)
        assert not a.done()  # A kept running: never held or cancelled by B
        await b
        assert a.done() and not a.cancelled()

    try:
        asyncio.run(go())
        assert [m.outcome for m in rig.brain.metrics] == ["done", "done"]
        assert rig.brain.metrics[0].rounds == 2  # A detected its silent no-op and recovered first
        assert rig.app.page == "extensions"
        assert rig.hypr.active_client().address == KITTY.address  # type: ignore[union-attr]  # then B ran
        b_prompt = rig.prompts()[2]
        assert 'Extensions - Google Chrome' in b_prompt  # B was planned from A's finished screen
        assert '"Open the Chrome extensions page."' in b_prompt  # with A in its history
        assert [d["text"] for d in kinds(rig.engine.bus, "queued")] == ["then switch to the terminal"]
    finally:
        rig.close()


def test_stop_word_still_preempts_a_verifying_task_and_drops_the_queue(tmp_path: Path, layout: Layout,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "OPEN_EXIT_GRACE_MS", 1500)
    focus_kitty = plan(step("fast", fast="focus_window", args='{"address": "0xkit", "label": "kitty"}'))
    rig = Rig(tmp_path, layout, [plan(FOCUS_CHROME, OPEN_EXT), NATIVE_UI, focus_kitty])

    async def go() -> None:
        a = rig.brain.hear("Open the Chrome extensions page.")
        while not rig.xdg_calls():
            await asyncio.sleep(0.01)
        b = rig.brain.hear("then switch to the terminal")
        t0 = time.monotonic()
        rig.brain.cancel("voice: stop")  # what the daemon does on an instant stop word
        assert a is not None and b is not None
        await asyncio.wait({a, b}, timeout=1)
        assert a.done() and b.done() and time.monotonic() - t0 < 0.3  # preempted at once, mid-verification

    try:
        asyncio.run(go())
        assert len(rig.t.payloads) == 1  # neither A's recovery nor B was ever planned
        assert rig.hypr.active_client().address == CHROME.address  # type: ignore[union-attr]  # B never ran
        assert rig.app.page == "newtab" and rig.keys_down() == []
        assert rig.engine.epoch.current > 0
    finally:
        rig.close()


# ── 8. a stalled planner request is bounded, retried once, and reported honestly ──

def _sse_plan(p: dict[str, Any]) -> bytes:
    evs = [
        ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 50, "output_tokens": 1}}}),
        ("content_block_delta", {"type": "content_block_delta", "delta": {"type": "text_delta", "text": json.dumps(p)}}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                           "usage": {"output_tokens": 30}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return b"".join(f"event: {n}\ndata: {json.dumps(d)}\n\n".encode() for n, d in evs)


class StallingAnthropic:
    """A local HTTP endpoint speaking the Messages SSE protocol whose first ``stalls`` requests hang silently."""

    def __init__(self, stalls: int, reply: dict[str, Any]) -> None:
        self.requests = 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers.get("content-length") or 0))
                outer.requests += 1
                if outer.requests <= stalls:
                    time.sleep(2.0)  # a cold request that never answers in time
                    return
                body = _sse_plan(reply)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1/messages"

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def test_transport_stall_timeout_is_a_retryable_timeout() -> None:
    srv = StallingAnthropic(1, plan())
    t = Transport()
    try:
        t0 = time.monotonic()
        with pytest.raises(ProviderError) as ei:
            t.post_sse(srv.url, {}, {"x": 1}, timeout=stall_timeout(0.3))
        assert time.monotonic() - t0 < 1.0  # cut at the stall bound, not the 15 s transport default
        assert ei.value.kind == "timeout" and ei.value.retryable and ei.value.billed
        events, _ttfb, _total = t.post_sse(srv.url, {}, {"x": 2}, timeout=stall_timeout(0.3))
        assert [n for n, _ in events][-1] == "message_stop"
    finally:
        t.close()
        srv.close()


def test_stalled_planner_call_is_retried_once_on_a_fresh_connection(tmp_path: Path) -> None:
    srv = StallingAnthropic(1, plan(step("click", target="Reply")))
    t = Transport()
    desk = FakeDesk()
    bus = EventBus()
    fast = dataclasses.replace(HAIKU, stall_s=0.3)
    b = VoiceBrain(desk, BrainLLM(Keys(), t, endpoint=srv.url), bus, SpendMeter(1.0), fast=fast)  # type: ignore[arg-type]

    async def go() -> float:
        t0 = time.monotonic()
        await b.hear("click reply")  # type: ignore[misc]
        return time.monotonic() - t0

    try:
        took = asyncio.run(go())
        assert desk.calls == [("click", "Reply")] and b.metrics[-1].outcome == "done"
        assert srv.requests == 2 and took < 1.5  # one stall bounded at ~0.3 s, then the retry answered
        assert "Slow response — retrying" in [d["text"] for d in kinds(bus, "say")]
    finally:
        t.close()
        srv.close()


def test_planner_that_stalls_twice_says_so_instead_of_freezing(tmp_path: Path) -> None:
    srv = StallingAnthropic(2, plan(step("click", target="Reply")))
    t = Transport()
    desk = FakeDesk()
    bus = EventBus()
    fast = dataclasses.replace(HAIKU, stall_s=0.3)
    b = VoiceBrain(desk, BrainLLM(Keys(), t, endpoint=srv.url), bus, SpendMeter(1.0), fast=fast)  # type: ignore[arg-type]

    async def go() -> float:
        t0 = time.monotonic()
        await b.hear("click reply")  # type: ignore[misc]
        return time.monotonic() - t0

    try:
        took = asyncio.run(go())
        assert desk.calls == [] and b.metrics[-1].outcome == "error" and took < 1.5
        assert [d["text"] for d in kinds(bus, "say")][-1] == "Planner timed out — try again"
        assert b.phase == "idle"
    finally:
        t.close()
        srv.close()


# ── 9. a stalled speculative request never holds the real turn hostage ──

class SlowFirstTransport(FakeTransport):
    """The Messages endpoint: the first request (the speculative one) takes ``first_s``; the rest answer at once."""

    def __init__(self, plans: list[dict[str, Any]], first_s: float) -> None:
        super().__init__(plans)
        self.first_s = first_s
        self.calls = 0
        self._lock = threading.Lock()

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]):  # noqa: ANN201
        with self._lock:
            self.calls += 1
            first = self.calls == 1
        if first:
            time.sleep(self.first_s)
        return super().post_json(url, headers, payload)


def test_stalled_speculative_plan_is_abandoned_and_the_turn_plans_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    from popoff.brain import brain as brain_mod
    monkeypatch.setattr(brain_mod, "SPEC_JOIN_MAX_AGE_S", 0.25)
    # plans are handed out in reply order: the fresh call answers first, the stalled speculative one much later
    t = SlowFirstTransport([plan(step("click", target="Fresh")), plan(step("click", target="Spec"))], first_s=1.2)
    desk = FakeDesk(DISCORD)
    bus = EventBus()
    b = VoiceBrain(desk, BrainLLM(Keys(), t), bus, SpendMeter(1.0), fast_lane=False)  # type: ignore[arg-type]

    async def go() -> float:
        b.start_speculate("open the settings panel")
        await asyncio.sleep(0.05)
        t0 = time.monotonic()
        task = b.hear("open the settings panel")
        assert task is not None
        while not desk.calls:
            await asyncio.sleep(0.01)
        acted = time.monotonic() - t0
        await task
        return acted

    acted = asyncio.run(go())
    assert desk.calls[0] == ("click", "Fresh")  # the fresh plan, not the stalled speculative one
    assert acted < 0.8  # joined for at most the remaining 0.2 s of the speculative call's 0.25 s budget
    assert any("speculative plan stalled" in str(d.get("msg", "")) for d in kinds(bus, "log"))
