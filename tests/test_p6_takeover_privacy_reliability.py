"""Behavioral tests for Milestone P6 core infrastructure:
- P6.1: Continuous non-reclaiming human takeover (mouse + keyboard/Wayland idle + focus across thinking/planning gaps).
- P6.3: Per-window privacy redaction before JPEG encoding (GrimSource, NativeSource/rotated monitors, AutoSource,
        active-workspace scoping, user privacy.json) + FlightRecorder privacy (sensitive patterns, password/private
        TypeText redaction, redact_typed_text toggle, record_frames=False toggle).
- P6.4: Hyprland EventStream (.socket2) auto-reconnect with bounded exponential backoff, on_reconnect WarmCache
        invalidation, resumed TakeoverWatch focus events, and instant stop() during backoff.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from popoff.actuate.actuator import Actuator, Paused
from popoff.actuate.backends.uinput import encode_event
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.actuate.takeover import (
    BUS_BLUETOOTH,
    BUS_VIRTUAL,
    DEFAULT_CURSOR_TOLERANCE_PX,
    EvdevKeyboardWatcher,
    TakeoverWatch,
    WaylandIdleInputWatcher,
    discover_keyboard_devices,
    is_keyboard_caps,
    is_popoff_device,
    is_virtual_input_device,
)
from popoff.capture.auto import AutoSource
from popoff.capture.grim import GrimSource, encode_frame
from popoff.capture.redact import FrameRedactor, PrivacyPolicy, redact_image
from popoff.capture.screencopy import NativeSource
from popoff.core.bus import EventBus
from popoff.core.engine import DesktopEngine
from popoff.core.epoch import EpochClock, StaleEpoch
from popoff.core.session import Session
from popoff.core.types import Candidate, Click, Client, Frame, GPoint, GRect, Intent, Key, Monitor, TypeText, Usage
from popoff.core.warm import WarmCache
from popoff.debug import FlightRecorder, load_events
from popoff.debug.recorder import redact_sensitive
from popoff.hypr.events import EventStream, HyprEvent
from popoff.hypr.geometry import Layout
from popoff.models.deciders import Choice
from popoff.tier0.router import Tier0Router

from .conftest import WIN, FakeHypr

NESTED = Session(
    {"XDG_RUNTIME_DIR": "/tmp/pp-p6-test", "HYPRLAND_INSTANCE_SIGNATURE": "nested", "PATH": os.environ["PATH"]},
    False,
    "nested",
)


def _wait_until(pred: Any, timeout: float = 2.0, step: float = 0.005) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step)
    return bool(pred())


def _make_engine(hypr: FakeHypr, *, poll_ms: float = 2.0, recorder: Any = None,
                 redactor: FrameRedactor | None = None, events: Any = None,
                 synth_grace_s: float = 0.15) -> DesktopEngine:
    e = DesktopEngine.__new__(DesktopEngine)
    e.session = NESTED
    e.ipc = hypr  # type: ignore[assignment]
    e.bus = EventBus()
    e.epoch = EpochClock()
    e.actuator = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, e.epoch)  # type: ignore[arg-type]
    e.watch = TakeoverWatch(
        hypr, e.actuator, e._on_takeover, events=events, poll_ms=poll_ms,  # type: ignore[arg-type]
        synth_grace_s=synth_grace_s, enable_evdev=False, enable_wayland_idle=False,
    )
    e.tier0 = Tier0Router(NESTED, hypr)  # type: ignore[arg-type]
    e.decider = None
    e.grounder = None
    e.prefer_semantic = True
    e.decision_cap = 150
    e.recorder = recorder
    e.redactor = redactor
    e.state = "idle"
    e._last_obs = None
    e._text_field = None
    e._text_field_sensitive = False
    e._state_turn_token = 0
    e._confirm_suspended = False
    e._refs_pinned = 0
    e._popup_hint = None
    e.warm = None
    e.events = events or type("E", (), {"wait_quiet": lambda *a, **kw: (0.0, True), "stop": lambda *a: None})()  # type: ignore[assignment]
    return e


# ═══════════════════════════════════════════════════════════════════════════════
# P6.1 — Continuous Non-Reclaiming Human Takeover (Mouse + Keyboard/Wayland Idle)
# ═══════════════════════════════════════════════════════════════════════════════

def test_p6_1_continuous_takeover_trips_during_planning_gap_and_never_reclaims_cursor(hypr: FakeHypr) -> None:
    """Bug C10 regression: human mouse movement between Step 1 and Step 2 (during planning/thinking) must trip
    takeover immediately, pause execution, NEVER warp the cursor back to PopOff's target, and stay paused until
    explicit resume()."""
    e = _make_engine(hypr, poll_ms=2.0)
    try:
        ep = e.epoch.current
        # Multi-step turn begins (e.g. planner enters thinking/acting turn)
        e.begin_turn()
        assert e.watch.is_active and e.watch.in_turn

        # Step 1: PopOff clicks inside WIN
        target1 = GPoint(5300, 800)
        asyncio.run(e.act(Click(target1, ep, target_client=WIN.address, target_rect=WIN.rect)))
        assert hypr.cursor() == target1
        # After act() returns, continuous turn watch MUST remain armed during the planning gap!
        assert e.watch.is_active and e.watch.in_turn

        # Planning/grounding gap: user grabs the mouse and moves it away
        human_pos = GPoint(5650, 950)
        hypr.human_moves_to(human_pos)
        assert _wait_until(lambda: e.actuator.paused), "takeover did not fire during planning gap"
        assert e.state == "paused_by_human"
        assert e.epoch.current > ep
        assert "cursor moved" in e.watch.reason

        moves_before_step2 = len(hypr.moves)
        # Step 2 arrives (even with fresh epoch or new begin_turn): MUST refuse and NEVER reclaim cursor!
        e.begin_turn()  # must NOT unpause or re-arm
        target2 = GPoint(5250, 900)
        with pytest.raises(Paused):
            asyncio.run(e.act(Click(target2, e.epoch.current, target_client=WIN.address, target_rect=WIN.rect)))
        res = asyncio.run(e.step(Intent("switch to workspace 2", e.epoch.current)))
        assert not res.ok and "paused" in res.reason.lower()
        assert len(hypr.moves) == moves_before_step2  # zero pointer warps!
        assert hypr.cursor() == human_pos  # cursor stays exactly where the user put it!
        assert e.state == "paused_by_human" and e.actuator.paused

        # Explicit resume restores normal operation from the user's cursor position (no false re-trip)
        e.resume()
        assert not e.actuator.paused and e.state == "idle"
        assert e.actuator.last_commanded == human_pos
        e.begin_turn()
        time.sleep(0.03)
        assert not e.actuator.paused  # clean fresh baseline
        asyncio.run(e.act(Click(target2, e.epoch.current, target_client=WIN.address, target_rect=WIN.rect)))
        assert hypr.cursor() == target2
        e.end_turn()
        assert not e.watch.is_active
    finally:
        e.watch.close()


def test_p6_1_synchronous_pre_act_check_never_reclaims_cursor_even_before_poll_tick(hypr: FakeHypr) -> None:
    """Even if human moves the mouse 0.1 ms before Step 2's act() (faster than the poll interval), arm()/act()
    must synchronously detect the divergence BEFORE backend.move() can warp the cursor back."""
    e = _make_engine(hypr, poll_ms=5000.0)  # intentionally huge poll interval to prove synchronous check works
    try:
        ep = e.epoch.current
        e.begin_turn()
        target1 = GPoint(5300, 800)
        asyncio.run(e.act(Click(target1, ep, target_client=WIN.address, target_rect=WIN.rect)))
        assert hypr.cursor() == target1

        # Human yanks cursor immediately before Step 2 — poll thread is still sleeping!
        human_pos = GPoint(5800, 1100)
        hypr.human_moves_to(human_pos)
        moves_before = len(hypr.moves)

        with pytest.raises((StaleEpoch, Paused)):
            asyncio.run(e.act(Click(GPoint(5350, 820), ep, target_client=WIN.address, target_rect=WIN.rect)))
        assert e.actuator.paused and e.state == "paused_by_human"
        assert len(hypr.moves) == moves_before  # NEVER moved cursor!
        assert hypr.cursor() == human_pos
    finally:
        e.watch.close()


def test_p6_1_thinking_state_arms_continuous_watch_and_trips_during_slow_decider(hypr: FakeHypr) -> None:
    """Entering state='thinking' (how VoiceBrain/Daemon drive turns) or running engine.step() continuously watches
    the cursor during slow decider/grounder calls and aborts before actuation."""
    e = _make_engine(hypr, poll_ms=2.0)

    class _SlowDecider:
        spec = type("S", (), {"id": "slow", "max_choices": 64})()

        def choose(self, instr: str, cands: list[Candidate], rect: GRect, cls: str) -> Choice:
            # Human grabs the mouse while the model is thinking!
            hypr.human_moves_to(GPoint(hypr.cursor().x + 120, hypr.cursor().y))
            time.sleep(0.04)
            return Choice(1, 0.99, [("1", 0.99)], Usage("slow"))

    class _Reader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True) -> Any:
            cands = [Candidate(1, "push button", "Save", GRect(5200, 750, 100, 40))]
            return type("RR", (), {
                "candidates": cands, "screen_hash": "h", "walk_ms": 1.0,
                "wake_rounds": 0, "total_nodes": 2, "geom_ok": True, "read_gen": 1,
            })()

        def node(self, cid: int) -> None:
            return None

    e.reader = _Reader()  # type: ignore[assignment]
    e.decider = _SlowDecider()  # type: ignore[assignment]
    e.prefer_semantic = False

    try:
        moves_before = len(hypr.moves)
        res = asyncio.run(e.step(Intent("click Save", e.epoch.current), tier0=False, settle_mode="none"))
        assert not res.ok and "cancelled" in res.reason.lower()
        assert e.state == "paused_by_human" and e.actuator.paused
        assert len(hypr.moves) == moves_before  # never moved cursor to Save!
    finally:
        e.watch.close()


def test_p6_1_evdev_keyboard_filters_popoff_uinput_and_trips_on_physical_key(hypr: FakeHypr) -> None:
    """EvdevKeyboardWatcher ignores PopOff's own virtual uinput and virtual HID devices (like Sunshine
    ``libvirtualhid``) while a real physical keyboard EV_KEY press triggers human takeover immediately (and ignores
    key-up / mouse buttons)."""
    # Verify capability and device filters
    assert is_popoff_device("popoff-virtual-input")
    assert is_popoff_device("anything", vendor=0x1209, product=0x7070)
    assert not is_popoff_device("USB Mechanical Keyboard", vendor=0xBEEF, product=0x1001)
    assert is_virtual_input_device("popoff-virtual-input")
    assert is_virtual_input_device("libvirtualhid Keyboard", vendor=0x1209, product=0x0002, bustype=0x0003)
    assert is_virtual_input_device("Unknown Synth", bustype=BUS_VIRTUAL)
    assert is_virtual_input_device(
        "Unnamed Uinput", bustype=0x0003, sysfs_path="/sys/devices/virtual/input/input50"
    )
    assert not is_virtual_input_device(
        "USB Mechanical Keyboard",
        vendor=0xBEEF,
        product=0x1002,
        bustype=0x0003,
        sysfs_path="/sys/devices/pci0000:00/0000:00:14.0/usb1/1-2/input/input2",
    )
    # Real BLE HoG keyboards (BlueZ via /dev/uhid) live under /sys/devices/virtual/misc/uhid with BUS_BLUETOOTH
    assert not is_virtual_input_device(
        "Keychron K2 Keyboard",
        bustype=BUS_BLUETOOTH,
        sysfs_path="/sys/devices/virtual/misc/uhid/0005:05AC:024F.0001/input/input99",
    )
    # Real keyboard caps vs mouse / gamepad
    assert is_keyboard_caps("120013", "1000000000007 ff980000000007ff febeffdfffefffff fffffffffffffffe")
    assert not is_keyboard_caps("17", "1f0000 0 0 0 0")  # USB gaming mouse
    assert not is_keyboard_caps("20000b", "7fdb000000000000 0 0 0 0")  # Sony controller

    popoff_r, popoff_w = os.pipe()
    vhid_r, vhid_w = os.pipe()
    kbd_r, kbd_w = os.pipe()
    fired: list[str] = []
    act = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, EpochClock())  # type: ignore[arg-type]

    # Create watcher with PopOff's virtual device, Sunshine's libvirtualhid Keyboard, and a physical keyboard pipe
    watch_ref: list[TakeoverWatch] = []
    evdev = EvdevKeyboardWatcher(
        lambda name, code: watch_ref[0]._on_evdev_key(name, code),
        devices=[
            ("popoff-virtual-input", popoff_r),
            ("libvirtualhid Keyboard", vhid_r),
            ("USB Mechanical Keyboard", kbd_r),
        ],
    )
    w = TakeoverWatch(
        hypr, act, fired.append, poll_ms=5, enable_evdev=False, enable_wayland_idle=False,  # type: ignore[arg-type]
        evdev_watcher=evdev,
    )
    watch_ref.append(w)
    try:
        assert "evdev_keyboard" in w.active_detectors
        w.begin_turn()

        # 1) PopOff's own virtual device & Sunshine libvirtualhid key presses must be ignored (filtered out at init)
        os.write(popoff_w, encode_event(1, 30, 1))  # EV_KEY, KEY_A, down
        os.write(vhid_w, encode_event(1, 30, 1))  # EV_KEY, KEY_A, down on libvirtualhid
        # 2) Key release (value=0) and mouse button (code=0x110) on physical device must not fire
        os.write(kbd_w, encode_event(1, 30, 0))
        os.write(kbd_w, encode_event(1, 0x110, 1))
        time.sleep(0.05)
        assert fired == []

        # 3) Real physical keyboard key press fires takeover immediately — even during synthetic grace!
        w.mark_synthetic(1.0)
        os.write(kbd_w, encode_event(1, 30, 1))  # KEY_A pressed on physical keyboard
        assert _wait_until(lambda: bool(fired)), "physical evdev key press did not trigger takeover"
        assert "keyboard" in fired[0].lower() and "USB Mechanical Keyboard" in fired[0]
    finally:
        w.close()
        for fd in (popoff_r, popoff_w, vhid_r, vhid_w, kbd_r, kbd_w):
            os.close(fd)


def test_p6_1_discover_keyboard_devices_excludes_virtual_hid_and_non_keyboards(tmp_path: Path) -> None:
    """discover_keyboard_devices() returns only real physical keyboards and excludes PopOff uinput,
    Sunshine libvirtualhid (even when spoofing BUS_USB), arbitrary /devices/virtual/input/* uinput devices,
    mice, gamepads, and audio consumer-control HID devices."""
    input_dir = tmp_path / "dev_input"
    sys_dir = tmp_path / "sys_input"
    input_dir.mkdir()
    sys_dir.mkdir()

    real_kbd_ev = "120013"
    real_kbd_key = "1000000000007 ff980000000007ff febeffdfffefffff fffffffffffffffe"

    def _add_dev(
        ev_name: str,
        *,
        target_rel: str,
        name: str,
        bustype: str,
        vendor: str,
        product: str,
        ev_cap: str,
        key_cap: str,
    ) -> None:
        (input_dir / ev_name).write_bytes(b"")
        target = tmp_path / target_rel
        (target / "id").mkdir(parents=True, exist_ok=True)
        (target / "capabilities").mkdir(parents=True, exist_ok=True)
        (target / "name").write_text(name + "\n", encoding="utf-8")
        (target / "id" / "bustype").write_text(bustype + "\n", encoding="utf-8")
        (target / "id" / "vendor").write_text(vendor + "\n", encoding="utf-8")
        (target / "id" / "product").write_text(product + "\n", encoding="utf-8")
        (target / "capabilities" / "ev").write_text(ev_cap + "\n", encoding="utf-8")
        (target / "capabilities" / "key").write_text(key_cap + "\n", encoding="utf-8")
        ev_sys = sys_dir / ev_name
        ev_sys.mkdir(parents=True, exist_ok=True)
        (ev_sys / "device").symlink_to(target)

    # Real physical USB keyboard -> MUST be included
    _add_dev(
        "event2",
        target_rel="devices/pci0000:00/usb1/input/input2",
        name="USB Mechanical Keyboard",
        bustype="0003",
        vendor="beef",
        product="1002",
        ev_cap=real_kbd_ev,
        key_cap=real_kbd_key,
    )
    # Real BLE HoG keyboard -> MUST be included
    _add_dev(
        "event3",
        target_rel="devices/virtual/misc/uhid/0005:05AC:024F/input/input3",
        name="Keychron K2 Keyboard",
        bustype="0005",
        vendor="05ac",
        product="024f",
        ev_cap=real_kbd_ev,
        key_cap=real_kbd_key,
    )
    # Sunshine libvirtualhid Keyboard (spoofs BUS_USB, lives under devices/virtual/input/) -> EXCLUDED
    _add_dev(
        "event25",
        target_rel="devices/virtual/input/input25",
        name="libvirtualhid Keyboard",
        bustype="0003",
        vendor="1209",
        product="0002",
        ev_cap="3",
        key_cap="7fffffffffffffff ffffffffffffffff fffffffffffffffe",
    )
    # PopOff's own virtual uinput device -> EXCLUDED
    _add_dev(
        "event28",
        target_rel="devices/virtual/input/input42",
        name="popoff-virtual-input",
        bustype="0006",
        vendor="1209",
        product="7070",
        ev_cap="7",
        key_cap="70000 7 ff80000000000000 a0a0ffcd018fffff ffbffffffffffffe",
    )
    # Unknown uinput injector spoofing BUS_USB and benign name -> EXCLUDED by /devices/virtual/input/
    _add_dev(
        "event29",
        target_rel="devices/virtual/input/input50",
        name="Generic USB Keyboard",
        bustype="0003",
        vendor="0001",
        product="0001",
        ev_cap=real_kbd_ev,
        key_cap=real_kbd_key,
    )
    # Physical mouse -> EXCLUDED by capabilities
    _add_dev(
        "event10",
        target_rel="devices/pci0000:00/usb1/input/input10",
        name="USB Gaming Mouse",
        bustype="0003",
        vendor="cafe",
        product="2001",
        ev_cap="17",
        key_cap="3f0000 0 0 0 0",
    )
    # Physical gamepad -> EXCLUDED by capabilities
    _add_dev(
        "event13",
        target_rel="devices/pci0000:00/usb1/input/input13",
        name="Sony Interactive Entertainment Wireless Controller",
        bustype="0003",
        vendor="054c",
        product="09cc",
        ev_cap="20000b",
        key_cap="7fdb000000000000 0 0 0 0",
    )
    # Audio consumer control HID -> EXCLUDED by capabilities
    _add_dev(
        "event30",
        target_rel="devices/pci0000:00/usb1/input/input38",
        name="Bluetooth Audio Dongle Consumer Control",
        bustype="0003",
        vendor="dead",
        product="3001",
        ev_cap="13",
        key_cap="18000 17800000000 8e000000000000 0",
    )

    found = discover_keyboard_devices(input_dir=str(input_dir), sys_dir=str(sys_dir))
    assert found == [
        ("USB Mechanical Keyboard", str(input_dir / "event2")),
        ("Keychron K2 Keyboard", str(input_dir / "event3")),
    ]


def test_p6_1_cursor_jitter_within_deadzone_ignored_and_deliberate_move_trips(hypr: FakeHypr) -> None:
    """Tiny optical-sensor / desk jitters within the default 20 px deadzone MUST NOT trip takeover during
    thinking or acting, while deliberate cursor movement (> 20 px) still triggers takeover immediately."""
    e = _make_engine(hypr, poll_ms=2.0)
    assert e.watch.tol == DEFAULT_CURSOR_TOLERANCE_PX == 20
    try:
        ep = e.epoch.current
        e.begin_turn()
        base = hypr.cursor()

        # Tiny sub-deadzone jitters during thinking (including 19.8 px diagonal and exact 20.0 px boundary)
        for dx, dy in ((1, 0), (-3, 2), (8, -6), (14, 14), (20, 0), (0, -20)):
            hypr.human_moves_to(GPoint(base.x + dx, base.y + dy))
            assert e.watch.check_now() is False
            time.sleep(0.01)
            assert not e.actuator.paused and e.state != "paused_by_human"

        # Step 1 (acting) still succeeds with minor jitter present; baseline updates to target1
        target1 = GPoint(5300, 800)
        asyncio.run(e.act(Click(target1, ep, target_client=WIN.address, target_rect=WIN.rect)))
        assert hypr.cursor() == target1

        # Post-action jitter of (+10, -10) (~14.1 px) during inter-step gap MUST NOT trip takeover
        hypr.human_moves_to(GPoint(target1.x + 10, target1.y - 10))
        time.sleep(0.025)
        assert not e.actuator.paused and e.state != "paused_by_human"

        # Deliberate diagonal motion (+15, +15) (~21.2 px > 20 px) from baseline trips takeover immediately!
        human_pos = GPoint(target1.x + 15, target1.y + 15)
        hypr.human_moves_to(human_pos)
        assert _wait_until(lambda: e.actuator.paused), "deliberate >20px diagonal move did not trip takeover"
        assert e.state == "paused_by_human"
        assert "cursor moved" in e.watch.reason
        assert hypr.cursor() == human_pos
    finally:
        e.watch.close()


class _FakeWaylandIdleServer:
    """Minimal AF_UNIX fake Wayland compositor speaking wl_registry + wl_display.sync + ext_idle_notifier_v1 v2."""

    def __init__(self, sock_path: Path) -> None:
        self.sock_path = sock_path
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(str(sock_path))
        self.srv.listen(2)
        self.srv.settimeout(0.2)
        self._stop = threading.Event()
        self.conn: socket.socket | None = None
        self.notif_id: int = 0
        self.req_op: int = 0
        self.timeout_ms: int = 0
        self.ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @staticmethod
    def _wl_str(s: str) -> bytes:
        raw = s.encode() + b"\0"
        pad = (4 - len(raw) % 4) % 4
        return struct.pack("<I", len(raw)) + raw + b"\0" * pad

    @staticmethod
    def _send(conn: socket.socket, obj: int, op: int, body: bytes = b"") -> None:
        conn.sendall(struct.pack("<II", obj, ((8 + len(body)) << 16) | op) + body)

    def _run(self) -> None:
        while not self._stop.is_set() and self.conn is None:
            try:
                self.conn, _ = self.srv.accept()
            except TimeoutError:
                continue
            except OSError:
                return
        if self.conn is None:
            return
        conn = self.conn
        conn.settimeout(0.1)
        buf = bytearray()
        registry_id = 0
        notifier_id = 0
        while not self._stop.is_set():
            try:
                data = conn.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                break
            if not data:
                break
            buf += data
            while len(buf) >= 8:
                obj, op_size = struct.unpack_from("<II", buf, 0)
                size, op = op_size >> 16, op_size & 0xFFFF
                if len(buf) < size:
                    break
                body = bytes(buf[8:size])
                del buf[:size]
                if obj == 1 and op == 1:  # wl_display.get_registry(id)
                    registry_id = struct.unpack_from("<I", body, 0)[0]
                    # Advertise wl_seat v9 and ext_idle_notifier_v1 v2
                    self._send(conn, registry_id, 0, struct.pack("<I", 1) + self._wl_str("wl_seat") + struct.pack("<I", 9))
                    self._send(conn, registry_id, 0,
                               struct.pack("<I", 2) + self._wl_str("ext_idle_notifier_v1") + struct.pack("<I", 2))
                elif obj == 1 and op == 0:  # wl_display.sync(cb)
                    cb = struct.unpack_from("<I", body, 0)[0]
                    self._send(conn, cb, 0, struct.pack("<I", 0))  # wl_callback.done
                elif obj == registry_id and op == 0:  # wl_registry.bind(name, iface, ver, id)
                    name, slen = struct.unpack_from("<II", body, 0)
                    iface = body[8:8 + slen - 1].decode()
                    off = 8 + ((slen + 3) & ~3)
                    _ver, oid = struct.unpack_from("<II", body, off)
                    if iface == "ext_idle_notifier_v1":
                        notifier_id = oid
                elif obj == notifier_id and op in (1, 2):  # get_[input_]idle_notification(id, timeout, seat)
                    nid, timeout, _seat = struct.unpack_from("<III", body, 0)
                    self.notif_id = nid
                    self.req_op = op
                    self.timeout_ms = timeout
                    self.ready.set()

    def send_idled(self) -> None:
        assert self.conn is not None and self.notif_id
        self._send(self.conn, self.notif_id, 0)

    def send_resumed(self) -> None:
        assert self.conn is not None and self.notif_id
        self._send(self.conn, self.notif_id, 1)

    def close(self) -> None:
        self._stop.set()
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
        try:
            self.srv.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)


def test_p6_1_wayland_idle_disabled_by_default_prevents_seat_noise_false_takeover(
    hypr: FakeHypr, tmp_path: Path,
) -> None:
    """By default, TakeoverWatch MUST NOT attach WaylandIdleInputWatcher (ext_idle_notifier_v1 has zero deadzone
    and zero device filtering, so optical mouse tremors / gamepad / audio HID / virtual HID falsely trip takeover)."""
    sock_path = tmp_path / "wayland-p6-default-off"
    srv = _FakeWaylandIdleServer(sock_path)
    sess = Session({"XDG_RUNTIME_DIR": str(tmp_path), "WAYLAND_DISPLAY": sock_path.name}, False, "nested")
    fired: list[str] = []
    act = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, EpochClock())  # type: ignore[arg-type]
    w = TakeoverWatch(
        hypr, act, fired.append, poll_ms=5, session=sess, enable_evdev=False,  # type: ignore[arg-type]
    )
    try:
        assert "wayland_idle" not in w.active_detectors
        assert w._idle is None
        assert not srv.ready.wait(timeout=0.08), "TakeoverWatch connected to ext_idle_notifier_v1 by default!"
        w.begin_turn()
        time.sleep(0.04)
        assert fired == []

        # Deliberate cursor motion still trips takeover reliably
        hypr.human_moves_to(GPoint(hypr.cursor().x + 40, hypr.cursor().y))
        assert _wait_until(lambda: bool(fired))
        assert "cursor moved" in fired[0]
    finally:
        w.close()
        srv.close()


def test_p6_1_wayland_idle_watcher_suppresses_synthetic_input_and_trips_on_human_typing(
    hypr: FakeHypr, tmp_path: Path,
) -> None:
    """Zero-root Wayland ext_idle_notifier_v1 v2 watcher suppresses PopOff's own synthetic input (Key/TypeText)
    while firing takeover immediately when human keyboard/seat activity resumes outside PopOff's synthetic window."""
    sock_path = tmp_path / "wayland-p6-test"
    srv = _FakeWaylandIdleServer(sock_path)
    sess = Session({"XDG_RUNTIME_DIR": str(tmp_path), "WAYLAND_DISPLAY": sock_path.name}, False, "nested")
    fired: list[str] = []
    ep = EpochClock()
    act = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, ep)  # type: ignore[arg-type]
    w = TakeoverWatch(
        hypr, act, fired.append, poll_ms=5, synth_grace_s=0.12, session=sess,  # type: ignore[arg-type]
        enable_evdev=False, enable_wayland_idle=True, idle_timeout_ms=20,
    )
    try:
        assert srv.ready.wait(timeout=1.5)
        assert srv.req_op == 2  # used v2 get_input_idle_notification (ignores video idle inhibitors!)
        assert "wayland_idle" in w.active_detectors
        w.begin_turn()

        # 1) PopOff emits its own synthetic keystroke -> compositor sends resumed -> MUST be suppressed!
        w.mark_synthetic()
        act.key(Key(("a",), ep.current))
        srv.send_idled()
        srv.send_resumed()
        time.sleep(0.05)
        assert fired == [], f"PopOff's own synthetic key falsely tripped takeover: {fired}"

        # 2) Wait past synth_grace_s (now in planning gap), then user types -> compositor sends resumed -> TAKEOVER!
        time.sleep(0.14)
        srv.send_idled()
        srv.send_resumed()
        assert _wait_until(lambda: bool(fired)), "human input activity via Wayland idle watcher did not trip takeover"
        assert "human input" in fired[0].lower()
    finally:
        w.close()
        srv.close()


# ═══════════════════════════════════════════════════════════════════════════════
# P6.3 — Per-Window Privacy Redaction + Flight Recorder Privacy
# ═══════════════════════════════════════════════════════════════════════════════

def _avg_rgb(im: Image.Image, box: tuple[int, int, int, int]) -> tuple[float, float, float]:
    raw = im.crop(box).convert("RGB").tobytes()
    n = max(1, len(raw) // 3)
    return (
        sum(raw[0::3]) / n,
        sum(raw[1::3]) / n,
        sum(raw[2::3]) / n,
    )


def test_p6_3_privacy_policy_defaults_and_user_config_and_env(tmp_path: Path) -> None:
    cfg = tmp_path / "privacy.json"
    cfg.write_text(json.dumps({
        "classes": ["my-bank-electron"],
        "titles": ["Chase Checking", "Fidelity Portfolio"],
        "title_regexes": [r"\btax\s+return\s+202\d\b"],
        "exclude_titles": ["1Password Blog"],
    }), encoding="utf-8")
    pol = PrivacyPolicy.load(cfg, env={"POPOFF_PRIVACY_TITLES": "Secret Vault"})

    def _c(cls: str, title: str) -> Client:
        return Client("0x1", 1, cls, title, GRect(0, 600, 400, 300), "1", 0, False, 0)

    # Built-in defaults
    assert pol.is_private(_c("1Password", "All Items"))
    assert pol.is_private(_c("Bitwarden", "Vault"))
    assert pol.is_private(_c("org.keepassxc.KeePassXC", "Passwords.kdbx"))
    assert pol.is_private(_c("hyprpolkitagent", "Authentication Required"))
    assert pol.is_private(_c("pinentry-gtk", "Enter passphrase"))
    assert pol.is_private(_c("google-chrome", "Sign in - Private Browsing"))
    # User config & env additions
    assert pol.is_private(_c("my-bank-electron", "Dashboard"))
    assert pol.is_private(_c("google-chrome", "Chase Checking - Google Chrome"))
    assert pol.is_private(_c("evince", "Federal Tax Return 2026.pdf"))
    assert pol.is_private(_c("firefox", "My Secret Vault"))
    # Exclusions & normal windows
    assert not pol.is_private(_c("google-chrome", "1Password Blog - News"))
    assert not pol.is_private(_c("google-chrome", "GitHub Pull Request"))

    # Malformed config file fails safe (built-in defaults remain active)
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    pol_safe = PrivacyPolicy.load(bad, env={})
    assert pol_safe.is_private(_c("1password", "Vault"))


def test_p6_3_per_window_redaction_blacks_out_partial_overlap_rotated_monitor_and_skips_inactive_workspace(
    tmp_path: Path,
) -> None:
    """Proves pixel-level redaction BEFORE JPEG encoding across:
    1. Rotated portrait monitor DP-2 (x=5120, y=0, 1440x2560, transform=1) with partial overlap of 1Password.
    2. Non-private regions remain completely untouched.
    3. Inactive-workspace private windows sharing coordinates are NOT redacted.
    4. Both encode_frame() and NativeSource (with transform=1 rotation) mask before downscale/JPEG encode!
    """
    mon_dp2 = Monitor("DP-2", GRect(5120, 0, 1440, 2560), transform=1, scale=1.0, focused=True, active_workspace="2")
    mon_dp3 = Monitor("DP-3", GRect(0, 600, 5120, 1440), transform=0, scale=1.0, focused=False, active_workspace="1")
    lay = Layout((mon_dp2, mon_dp3))

    # Visible 1Password window partially overlapping our crop on rotated DP-2
    win_public = Client("0xpub", 10, "google-chrome", "Docs", GRect(5120, 0, 1440, 2560), "2", 0, False, 1)
    win_1pass = Client("0xsec", 11, "1Password", "Vault", GRect(5620, 400, 600, 800), "2", 0, False, 0)
    # Inactive-workspace Bitwarden window at top-left of DP-2 (workspace "9" != active_workspace "2")
    win_inactive_bw = Client("0xinact", 12, "Bitwarden", "Vault", GRect(5120, 0, 400, 400), "9", 0, False, 2)

    hypr = FakeHypr(lay, [win_public, win_1pass, win_inactive_bw])
    redactor = FrameRedactor(hypr, policy=PrivacyPolicy.load(tmp_path / "none.json", env={}))

    # Crop on DP-2 that partially overlaps win_1pass (x: 5620..5920, y: 400..1000) and fully covers win_inactive_bw
    crop = GRect(5120, 0, 800, 1000)
    rects = redactor.visible_private_rects(crop, lay)
    assert rects == [GRect(5620, 400, 300, 600)]  # exact partial overlap of 1Password; inactive Bitwarden skipped!

    # Bright vivid source image (so any unmasked secret pixel is unmistakable!)
    src_im = Image.new("RGB", (800, 1000), (240, 210, 40))
    frame = encode_frame(src_im, crop, max_side=1000, quality=92, captured_ms=1.0,
                         redact_rects=rects, redactor=redactor)
    out = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
    assert out.size == (800, 1000)

    # Inside masked 1Password overlap (local x: 500..800, y: 400..1000): every pixel is dark (redacted!)
    inside_r, inside_g, inside_b = _avg_rgb(out, (520, 420, 780, 980))
    assert max(inside_r, inside_g, inside_b) < 30, (inside_r, inside_g, inside_b)

    # Top-left where inactive-workspace Bitwarden sits (local x: 0..400, y: 0..400): MUST stay bright yellow!
    inact_r, inact_g, inact_b = _avg_rgb(out, (20, 20, 380, 380))
    assert inact_r > 220 and inact_g > 190 and inact_b < 60, (inact_r, inact_g, inact_b)

    # Non-private bottom-left region (local x: 0..450, y: 450..950): stays bright yellow!
    pub_r, pub_g, pub_b = _avg_rgb(out, (20, 450, 450, 950))
    assert pub_r > 220 and pub_g > 190 and pub_b < 60, (pub_r, pub_g, pub_b)

    # Now test NativeSource on rotated transform=1 DP-2 (pre-transform native buffer is 1000x800, ROTATE_270 -> 800x1000)
    # AND downscaling (max_side=400) so we prove NativeSource rotates + masks BEFORE downscaling!
    native_pre_rot = Image.new("RGB", (1000, 800), (30, 220, 60))  # bright green pre-transform buffer

    class _FakeSc:
        def grab_view(self, name: str, x: int, y: int, w: int, h: int) -> tuple[Image.Image, tuple[Any, ...], float]:
            assert name == "DP-2" and (x, y, w, h) == (0, 0, 800, 1000)
            return native_pre_rot, (Image.Transpose.ROTATE_270,), 2.5

        def close(self) -> None:
            pass

    auto = AutoSource(NESTED, lambda: lay, native=True, redactor=redactor)
    assert auto.native is not None
    auto.native._sc = _FakeSc()  # type: ignore[assignment]
    try:
        nat_frame = auto.capture_sync(crop, max_side=400)  # downscaled 2x -> 320x400
        assert auto.last_backend == "native"
        nat_im = Image.open(io.BytesIO(nat_frame.jpeg)).convert("RGB")
        assert nat_im.size == (320, 400)
        # 1Password overlap maps to x=[200..320], y=[160..400]
        nr, ng, nb = _avg_rgb(nat_im, (210, 170, 315, 395))
        assert max(nr, ng, nb) < 30, f"rotated NativeSource failed to mask private region: {(nr, ng, nb)}"
        # Public top-left stays bright green
        pr, pg, pb = _avg_rgb(nat_im, (10, 10, 150, 150))
        assert pg > 190 and pr < 60, f"public region damaged: {(pr, pg, pb)}"
    finally:
        auto.close()


def test_p6_3_grim_source_redacts_before_jpeg_encoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GrimSource masks intersecting private windows BEFORE JPEG encoding (even when AutoSource falls back to grim)."""
    mon = Monitor("DP-3", GRect(0, 600, 2000, 1000), transform=0, scale=1.0, focused=True, active_workspace="1")
    lay = Layout((mon,))
    win_bank = Client("0xbank", 20, "google-chrome", "Chase Bank - Checking", GRect(400, 700, 400, 300), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win_bank])

    cfg = tmp_path / "privacy.json"
    cfg.write_text(json.dumps({"titles": ["Chase Bank"]}), encoding="utf-8")
    redactor = FrameRedactor(hypr, config_path=cfg, env={})

    # Produce a real PPM buffer (simulating grim -t ppm)
    ppm_buf = io.BytesIO()
    Image.new("RGB", (1000, 600), (235, 60, 60)).save(ppm_buf, "PPM")
    ppm_bytes = ppm_buf.getvalue()

    import subprocess as _sp
    monkeypatch.setattr(
        _sp, "run",
        lambda *a, **k: type("R", (), {"returncode": 0, "stdout": ppm_bytes, "stderr": b""})(),
    )

    grim = GrimSource(NESTED, lambda: lay, redactor=redactor)
    crop = GRect(0, 600, 1000, 600)
    frame = grim.capture_sync(crop, max_side=1000)
    im = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
    # Bank window at global (400, 700, 400, 300) -> local (400..800, 100..400)
    br, bg, bb = _avg_rgb(im, (420, 120, 780, 380))
    assert max(br, bg, bb) < 30, (br, bg, bb)
    # Outside bank window (local 20..300, 20..500) stays bright red
    or_, og, ob = _avg_rgb(im, (20, 20, 300, 500))
    assert or_ > 200 and og < 90, (or_, og, ob)


def test_p6_3_flight_recorder_redacts_secrets_password_typing_and_respects_record_frames_toggle(
    hypr: FakeHypr, tmp_path: Path,
) -> None:
    """FlightRecorder redacts sensitive patterns & tokens, redacts TypeText into password/private fields or when
    redact_typed_text=True, and honors record_frames=False while keeping full JSONL event traces."""
    # 1) Direct sensitive pattern coverage
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    ghp = "ghp_1234567890abcdef1234567890abcdef1234"
    aws = "AKIAIOSFODNN7EXAMPLE"
    sample = f"password=MyHunter2! bearer superSecretTokenValue999 {jwt} {ghp} {aws} my passcode is 987654"
    cleaned = redact_sensitive(sample)
    for leak in ("MyHunter2!", "superSecretTokenValue999", jwt, ghp, aws, "987654"):
        assert leak not in cleaned, f"leaked {leak!r} in {cleaned!r}"
    assert "[REDACTED]" in cleaned

    # 2) record_frames=False skips all disk frames while keeping events.jsonl intact
    capture_calls = 0

    def _cap(rect: GRect, max_side: int) -> Frame:
        nonlocal capture_calls
        capture_calls += 1
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (10, 20, 30)).save(buf, "JPEG")
        return Frame(buf.getvalue(), rect, 64, 48)

    dbg_root = tmp_path / "dbg_no_frames"
    rec = FlightRecorder(dbg_root, capture_fn=_cap, record_frames=False, session_name="s-no-frames")
    try:
        dummy_frame = _cap(GRect(0, 0, 64, 48), 64)
        capture_calls = 0  # reset after creating dummy frame
        assert rec.save_frame("tier2", dummy_frame, point=GPoint(10, 10), label="btn") == (None, None)
        assert rec.capture_async("post", GRect(0, 0, 64, 48)) is False
        assert rec.record("engine.note", msg="trace kept", password="TopSecretFieldVal") is True
        # brain.plan clicking a password input then typing -> typed password must be redacted!
        rec.record("brain.plan", plan={"steps": [
            {"op": "click", "target": "Master Password field"},
            {"op": "type", "text": "CorrectHorseBattery99!"},
            {"op": "click", "target": "Search box"},
            {"op": "type", "text": "weather forecast"},
        ]})
        assert rec.flush(timeout=2.0)
    finally:
        rec.close()

    assert capture_calls == 0
    assert list((dbg_root / "s-no-frames" / "frames").iterdir()) == []
    raw_txt = (dbg_root / "s-no-frames" / "events.jsonl").read_text()
    assert "TopSecretFieldVal" not in raw_txt
    assert "CorrectHorseBattery99!" not in raw_txt
    assert "weather forecast" in raw_txt  # non-sensitive typing preserved when redact_typed_text=False
    assert "trace kept" in raw_txt

    # 3) DesktopEngine TypeText into password field / private window AND redact_typed_text=True
    dbg_root2 = tmp_path / "dbg_engine_type"
    rec2 = FlightRecorder(dbg_root2, session_name="s-type")
    redactor = FrameRedactor(hypr, policy=PrivacyPolicy.load(tmp_path / "none.json", env={}))
    e = _make_engine(hypr, recorder=rec2, redactor=redactor)
    try:
        # Typing after focusing a sensitive password field (even in normal Chrome) -> redacted!
        e._text_field_sensitive = True
        asyncio.run(e.act(TypeText("SuperSecretPass42!", e.epoch.current)))

        # Typing into a private window (1Password) -> redacted even without _text_field_sensitive!
        hypr._clients = [Client("0x1p", 99, "1Password", "Unlock", GRect(5134, 14, 600, 400), "2", 1, False, 0)]
        asyncio.run(e.act(TypeText("VaultMasterKey88!", e.epoch.current)))

        # Typing into a normal window with redact_typed_text=False -> preserved
        hypr._clients = [WIN]
        asyncio.run(e.act(TypeText("hello world", e.epoch.current)))

        # Flipping redact_typed_text=True -> ALL typed text redacted!
        rec2.redact_typed_text = True
        asyncio.run(e.act(TypeText("private journal note", e.epoch.current)))

        assert rec2.flush(timeout=2.0)
    finally:
        e.watch.close()
        rec2.close()

    raw2 = (dbg_root2 / "s-type" / "events.jsonl").read_text()
    assert "SuperSecretPass42!" not in raw2
    assert "VaultMasterKey88!" not in raw2
    assert "private journal note" not in raw2
    assert "hello world" in raw2
    evs2 = [ev for ev in load_events(dbg_root2 / "s-type") if ev["kind"] == "engine.act"]
    assert len(evs2) == 4
    assert evs2[0]["data"]["action"]["text"] == "[REDACTED]" and evs2[0]["data"]["action"]["redacted"] is True
    assert evs2[1]["data"]["action"]["text"] == "[REDACTED]" and evs2[1]["data"]["action"]["redacted"] is True
    assert evs2[2]["data"]["action"]["text"] == "hello world"
    assert evs2[3]["data"]["action"]["text"] == "[REDACTED]" and evs2[3]["data"]["action"]["redacted"] is True


# ═══════════════════════════════════════════════════════════════════════════════
# P6.4 — Hyprland EventStream (.socket2) Auto-Reconnect
# ═══════════════════════════════════════════════════════════════════════════════

class _RestartableSocket2Server:
    """Fake Hyprland ``.socket2.sock`` unix server that can drop clients, go down, and come back up."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.srv: socket.socket | None = None
        self.clients: list[socket.socket] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.accept_count = 0

    def start(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self._stop.clear()
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(str(self.path))
        s.listen(4)
        s.settimeout(0.1)
        self.srv = s
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        assert self.srv is not None
        while not self._stop.is_set():
            try:
                conn, _ = self.srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._lock:
                self.clients.append(conn)
                self.accept_count += 1

    def emit(self, line: str) -> None:
        payload = (line.rstrip("\n") + "\n").encode()
        with self._lock:
            for c in list(self.clients):
                try:
                    c.sendall(payload)
                except OSError:
                    pass

    def emit_raw(self, raw: bytes) -> None:
        with self._lock:
            for c in list(self.clients):
                try:
                    c.sendall(raw)
                except OSError:
                    pass

    def drop_clients(self) -> None:
        with self._lock:
            conns, self.clients = self.clients, []
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                c.close()
            except OSError:
                pass

    def stop_server(self) -> None:
        self._stop.set()
        if self.srv is not None:
            try:
                self.srv.close()
            except OSError:
                pass
            self.srv = None
        if self.path.exists():
            self.path.unlink()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.drop_clients()


def test_p6_4_event_stream_auto_reconnects_invalidates_warm_cache_and_resumes_takeover(
    hypr: FakeHypr, tmp_path: Path,
) -> None:
    """When .socket2.sock drops and restarts (simulating Hyprland reload/restart):
    - EventStream reconnects automatically with bounded exponential backoff,
    - Discards any truncated half-line from before the drop,
    - Fires on_reconnect hooks so WarmCache immediately invalidates stale observations,
    - Keeps delivering events to TakeoverWatch so focus-based takeover never silently dies,
    - stop() exits promptly even while waiting in reconnect backoff!
    """
    sock_path = tmp_path / ".socket2.sock"
    srv = _RestartableSocket2Server(sock_path)
    srv.start()

    sess = Session({"XDG_RUNTIME_DIR": str(tmp_path), "HYPRLAND_INSTANCE_SIGNATURE": "sig"}, False, "nested")
    stream = EventStream(
        sess,
        reconnect_initial_s=0.015,
        reconnect_max_s=0.06,
        reconnect_factor=2.0,
        socket_path=str(sock_path),
    )

    seen: list[HyprEvent] = []
    reconnects: list[int] = []
    stream.on_event(seen.append)
    stream.on_reconnect(lambda: reconnects.append(stream.reconnect_count))

    # Wire a real WarmCache + TakeoverWatch to the same EventStream
    class _StubReader:
        read_gen = 1

        def read(self, c: Client, wake: bool = True, **kw: Any) -> Any:
            return type("RR", (), {"candidates": [], "read_gen": 1})()

    warm = WarmCache(hypr, _StubReader(), ttl_s=30.0)
    warm.start()
    assert _wait_until(lambda: warm.get(WIN) is not None), "WarmCache failed to populate"
    stream.on_event(warm.on_hypr_event)
    stream.on_reconnect(lambda: warm.invalidate("hypr_reconnect"))

    takeover_reasons: list[str] = []
    act = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, EpochClock())  # type: ignore[arg-type]
    watch = TakeoverWatch(
        hypr, act, takeover_reasons.append, events=stream, poll_ms=50, grace_s=0.0,  # type: ignore[arg-type]
        enable_evdev=False, enable_wayland_idle=False,
    )

    try:
        stream.start()
        assert stream.connected and srv.accept_count == 1

        # 1) Pre-drop event delivery works
        srv.emit("workspacev2>>1,1")
        assert _wait_until(lambda: any(e.name == "workspacev2" and e.data == "1,1" for e in seen))
        # Re-populate WarmCache so we can prove reconnect invalidates it
        assert warm.trigger_refresh(immediate=True)
        assert _wait_until(lambda: warm.get(WIN) is not None)

        # 2) Send a half-line then abruptly stop & remove the server socket (simulating crash/reload gap)
        srv.emit_raw(b"half_truncated_ev>>corrupt")
        srv.stop_server()
        assert _wait_until(lambda: not stream.connected and stream.disconnect_count >= 1)

        # Keep server down briefly so backoff actually retries, then bring server back up
        time.sleep(0.06)
        srv.start()
        assert _wait_until(lambda: stream.connected and stream.reconnect_count >= 1, timeout=2.0)
        assert reconnects == [1]
        # WarmCache MUST have been invalidated on reconnect!
        assert warm.get(WIN) is None

        # 3) Events after reconnect arrive cleanly (no half-line corruption!)
        srv.emit("workspacev2>>2,2")
        assert _wait_until(lambda: any(e.name == "workspacev2" and e.data == "2,2" for e in seen))
        assert not any("half_truncated_ev" in e.name for e in seen)

        # 4) TakeoverWatch focus detection STILL works after reconnect!
        hypr._cursor = GPoint(5300, 800)  # cursor sits on DP-2 (matches baseline)
        watch.begin_turn()
        # Active window changes to a different window on DP-3 not containing cursor
        other_win = Client("0xother", 77, "foot", "Terminal", GRect(0, 600, 800, 600), "1", 0, False, 0)
        hypr._clients = [other_win]
        act.last_emit_t = 0.0
        srv.emit("activewindowv2>>0xother")
        assert _wait_until(lambda: bool(takeover_reasons)), "TakeoverWatch focus detection died after reconnect"
        assert "focus changed" in takeover_reasons[0]

        # 5) Clean stop() while stuck in backoff exits immediately (does NOT hang on reconnect_max_s!)
        stream.reconnect_initial_s = 5.0
        stream.reconnect_max_s = 10.0
        srv.stop_server()
        assert _wait_until(lambda: not stream.connected)
        t0 = time.monotonic()
        stream.stop()
        assert (time.monotonic() - t0) < 0.5
        assert stream._thread is not None and not stream._thread.is_alive()
    finally:
        watch.close()
        warm.close()
        stream.stop()
        srv.stop_server()


def test_event_stream_reports_connected_only_after_reconnect_hooks_ran(tmp_path: Path) -> None:
    """``connected`` after a reconnect means every on_reconnect hook (WarmCache invalidation) already ran: no reader
    can see the new socket as live while stale state is still cached."""
    sock_path = tmp_path / ".socket2.sock"
    srv = _RestartableSocket2Server(sock_path)
    srv.start()
    sess = Session({"XDG_RUNTIME_DIR": str(tmp_path), "HYPRLAND_INSTANCE_SIGNATURE": "sig"}, False, "nested")
    stream = EventStream(sess, reconnect_initial_s=0.01, reconnect_max_s=0.02, socket_path=str(sock_path))
    seen_connected: list[bool] = []

    def slow_hook() -> None:
        time.sleep(0.15)  # a hook that takes a while (a loaded CI box)
        seen_connected.append(stream.connected)

    stream.on_reconnect(slow_hook)
    try:
        stream.start()
        srv.stop_server()
        assert _wait_until(lambda: not stream.connected)
        srv.start()
        assert _wait_until(lambda: stream.connected, timeout=3.0)
        assert seen_connected == [False]  # the hook had finished before connected flipped
    finally:
        stream.stop()
        srv.stop_server()


def test_p6_1_engine_state_thinking_keeps_watch_armed_across_steps_and_disarms_at_idle(hypr: FakeHypr) -> None:
    """Daemon/VoiceBrain drive DesktopEngine via set_state('thinking') -> act() -> set_state('thinking') ->
    set_state('listening'). Continuous watch stays armed across the entire multi-step turn and disarms at rest."""
    e = _make_engine(hypr, poll_ms=2.0, synth_grace_s=0.05)
    e.rest_fn = lambda: "thinking"
    try:
        ep = e.epoch.current
        e.set_state("thinking")
        assert e.watch.is_active and e.watch.in_turn

        # Step 1 runs while rest_fn returns "thinking" (multi-step plan in progress)
        asyncio.run(e.act(Click(GPoint(5300, 800), ep, target_client=WIN.address, target_rect=WIN.rect)))
        assert e.state == "thinking"
        assert e.watch.is_active and e.watch.in_turn  # still continuously armed in inter-step gap!

        # Human starts typing past synthetic window -> immediate takeover!
        time.sleep(0.06)
        assert e.watch.notify_input_activity("wayland-idle", "keyboard/seat activity", physical=False) is True
        assert e.state == "paused_by_human" and e.actuator.paused and not e.watch.is_active

        # Subsequent state transition back to thinking while paused must NOT re-arm or unpause
        e.set_state("thinking")
        assert not e.watch.is_active and e.actuator.paused

        # Explicit resume + returning to listening disarms cleanly (zero idle CPU)
        e.rest_fn = lambda: "listening"
        e.resume()
        assert e.state == "listening" and not e.actuator.paused and not e.watch.is_active
    finally:
        e.watch.close()


def test_p6_3_dynamic_privacy_config_reload_and_password_candidate_focus_redacts_typing(
    hypr: FakeHypr, tmp_path: Path,
) -> None:
    """1) Editing privacy.json hot-reloads FrameRedactor policy on next capture without restart.
    2) Focusing a password-role AT-SPI candidate in engine.step() causes the following TypeText to be redacted."""
    cfg = tmp_path / "privacy.json"
    cfg.write_text(json.dumps({"titles": ["AlphaBank"]}), encoding="utf-8")
    redactor = FrameRedactor(hypr, config_path=cfg, env={})
    c_beta = Client("0xb", 50, "google-chrome", "BetaBrokerage - Portfolio", GRect(0, 600, 500, 400), "1", 0, False, 0)
    assert not redactor.policy.is_private(c_beta)

    # Update privacy.json (bump mtime/size) -> FrameRedactor picks up new rule automatically
    cfg.write_text(json.dumps({"titles": ["AlphaBank", "BetaBrokerage"]}), encoding="utf-8")
    os.utime(cfg, (time.time() + 2, time.time() + 2))
    assert redactor.policy.is_private(c_beta)

    # AutoSource redactor property propagates to both grim and native backends
    auto = AutoSource(NESTED, lambda: hypr.layout, native=True)
    assert auto.grim.redactor is None and auto.native is not None and auto.native.redactor is None
    auto.redactor = redactor
    assert auto.grim.redactor is redactor and auto.native.redactor is redactor
    auto.close()

    # DesktopEngine: step() focusing a password text candidate marks following TypeText sensitive
    dbg_root = tmp_path / "dbg"
    rec = FlightRecorder(dbg_root, session_name="pw-step")
    e = _make_engine(hypr, recorder=rec, redactor=redactor)

    class _PwReader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True) -> Any:
            cands = [Candidate(1, "password text", "Account Password", GRect(5200, 750, 200, 32), actions=("focus",))]
            return type("RR", (), {
                "candidates": cands, "screen_hash": "pw-h", "walk_ms": 1.0,
                "wake_rounds": 0, "total_nodes": 2, "geom_ok": True, "read_gen": 1,
            })()

        def activate(self, cid: int, action_name: str = "") -> str:
            return "focused"

        def node(self, cid: int) -> Any:
            return type("Node", (), {"get_role_name": lambda self: "password text"})()

    class _Decider:
        spec = type("S", (), {"id": "d", "max_choices": 64})()

        def choose(self, instr: str, cands: list[Candidate], rect: GRect, cls: str) -> Choice:
            return Choice(1, 0.99, [("1", 0.99)], Usage("d"))

    e.reader = _PwReader()  # type: ignore[assignment]
    e.decider = _Decider()  # type: ignore[assignment]
    try:
        r = asyncio.run(e.step(Intent("click password field", e.epoch.current), tier0=False, settle_mode="none"))
        assert r.ok and e._text_field_sensitive is True
        asyncio.run(e.act(TypeText("UltraSecretPw99!", e.epoch.current)))
        assert rec.flush(timeout=2.0)
    finally:
        e.watch.close()
        rec.close()

    raw = (dbg_root / "pw-step" / "events.jsonl").read_text()
    assert "UltraSecretPw99!" not in raw
    type_ev = next(ev for ev in load_events(dbg_root / "pw-step")
                   if ev["kind"] == "engine.act" and ev["data"]["action"]["kind"] == "type")
    assert type_ev["data"]["action"]["text"] == "[REDACTED]"
    assert type_ev["data"]["action"]["sensitive"] is True


# ═══════════════════════════════════════════════════════════════════════════════
# Review regression tests (H1, H2, M1, M2, M3, Low)
# ═══════════════════════════════════════════════════════════════════════════════

def test_p6_review_h1_visible_special_scratchpad_private_window_is_redacted_and_hidden_skipped(
    tmp_path: Path,
) -> None:
    """H1: Private windows on a currently visible Hyprland special workspace (special:scratchpad) MUST be redacted;
    hidden scratchpads (specialWorkspace.name == '') MUST be skipped; IPC errors fail safe."""
    mon_dp3 = Monitor("DP-3", GRect(0, 600, 2000, 1000), transform=0, scale=1.0, focused=True, active_workspace="21")
    lay = Layout((mon_dp3,))
    win_bw = Client("0xsp", 77, "Bitwarden", "Vault", GRect(300, 700, 500, 400), "special:scratchpad", 0, False, 0)

    class _SpecialHypr(FakeHypr):
        def __init__(self, special_name: str = "", special_id: int = 0, fail_json: bool = False) -> None:
            super().__init__(lay, [win_bw])
            self.special_name = special_name
            self.special_id = special_id
            self.fail_json = fail_json

        def json(self, what: str) -> Any:
            if self.fail_json:
                raise RuntimeError("ipc busy")
            assert what == "monitors"
            return [{
                "name": "DP-3",
                "activeWorkspace": {"id": 21, "name": "21"},
                "specialWorkspace": {"id": self.special_id, "name": self.special_name},
            }]

    crop = GRect(0, 600, 1200, 800)
    pol = PrivacyPolicy.load(tmp_path / "none.json", env={})

    # 1) Scratchpad is VISIBLE on DP-3 -> Bitwarden MUST be redacted!
    h_vis = _SpecialHypr(special_name="special:scratchpad", special_id=-99)
    red_vis = FrameRedactor(h_vis, policy=pol)
    rects_vis = red_vis.visible_private_rects(crop, lay)
    assert rects_vis == [GRect(300, 700, 500, 400)]
    frame = encode_frame(Image.new("RGB", (1200, 800), (240, 200, 30)), crop, 1200, 90, 1.0,
                         redact_rects=rects_vis, redactor=red_vis)
    out = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
    r, g, b = _avg_rgb(out, (320, 120, 780, 480))
    assert max(r, g, b) < 30, (r, g, b)

    # 2) Scratchpad is HIDDEN on DP-3 -> Bitwarden MUST NOT be redacted!
    h_hid = _SpecialHypr(special_name="", special_id=0)
    red_hid = FrameRedactor(h_hid, policy=pol)
    assert red_hid.visible_private_rects(crop, lay) == []

    # 3) Transient IPC failure on json("monitors") -> fail SAFE (redact rather than leak)!
    h_err = _SpecialHypr(fail_json=True)
    red_err = FrameRedactor(h_err, policy=pol)
    assert red_err.visible_private_rects(crop, lay) == [GRect(300, 700, 500, 400)]


def test_p6_review_h2_delayed_launch_and_late_dialog_do_not_false_trip_while_human_focus_and_mouse_still_trip(
    hypr: FakeHypr,
) -> None:
    """H2: Delayed window opens from launch_app (>grace_s) or late newly spawned dialogs (openwindow -> activewindowv2)
    must not false-trip takeover, while human mouse motion and human focus switches to existing windows still trip."""
    e = _make_engine(hypr, poll_ms=5.0, synth_grace_s=0.05)
    e.watch.grace_s = 0.04
    e.watch.launch_grace_s = 1.0
    e.watch.open_grace_s = 0.5
    try:
        # Case A: launch_app -> window maps AFTER grace_s (0.04s) inside launch_grace_s (1.0s)
        e.begin_turn()
        e.watch.expect_launch(grace_s=1.0)
        time.sleep(0.06)  # past short grace_s (0.04s)
        launched = Client("0xnew1", 200, "firefox", "New Tab", GRect(0, 600, 1000, 800), "1", 0, False, 0)
        hypr._clients = [launched]
        hypr._cursor = GPoint(500, 900)  # Hyprland warps cursor onto launched window
        e.watch._on_event(HyprEvent("activewindowv2", "0xnew1", time.monotonic()))
        assert not e.actuator.paused and e.state != "paused_by_human"

        # Even inside launch_grace_s, human mouse movement STILL trips takeover once the short warp grace passes!
        time.sleep(0.02)
        e.watch._expect_until = 0.0  # simulate past the brief 0.35s warp grace while still inside launch_grace_s
        hypr.human_moves_to(GPoint(900, 900))
        assert _wait_until(lambda: e.actuator.paused), "human cursor move during launch_grace_s failed to trip"
        assert "cursor moved" in e.watch.reason

        # Case B: Late dialog after a click (openwindow -> activewindowv2 > grace_s after click) -> NOT takeover!
        e.resume()
        e.begin_turn()
        e.watch.mark_synthetic(0.02)
        time.sleep(0.06)  # past grace_s=0.04s
        dialog = Client("0xdlg", 201, "google-chrome", "Save File", GRect(0, 600, 700, 500), "1", 0, False, 0)
        hypr._clients = [dialog]
        now = time.monotonic()
        e.watch._on_event(HyprEvent("openwindow", "0xdlg,1,google-chrome,Save File", now))
        e.watch._on_event(HyprEvent("activewindowv2", "0xdlg", now))
        assert not e.actuator.paused and e.state != "paused_by_human"

        # Case C: Human switches focus to an EXISTING window (no openwindow, outside grace_s/launch_grace_s) -> TAKEOVER!
        e.watch._expect_until = 0.0
        e.watch._expect_focus_until = 0.0
        e.actuator.last_emit_t = 0.0
        existing = Client("0xold", 300, "foot", "Terminal", GRect(0, 600, 800, 600), "1", 0, False, 0)
        hypr._clients = [existing]
        hypr._cursor = GPoint(5300, 800)
        e.actuator.last_commanded = GPoint(5300, 800)
        e.watch._on_event(HyprEvent("activewindowv2", "0xold", time.monotonic()))
        assert e.actuator.paused and e.state == "paused_by_human"
        assert "focus changed" in e.watch.reason
    finally:
        e.watch.close()


def test_p6_review_m1_confirm_state_and_gate_do_not_false_trip_into_hard_pause(hypr: FakeHypr) -> None:
    """M1: Entering state='confirm' or awaiting a confirmation gate suspends takeover watching so moving mouse
    to the HUD Stop button or hitting the decline hotkey never traps the engine in paused_by_human."""
    e = _make_engine(hypr, poll_ms=2.0, synth_grace_s=0.02)

    class _Reader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True) -> Any:
            cands = [Candidate(1, "push button", "Delete", GRect(5200, 750, 100, 40))]
            return type("RR", (), {
                "candidates": cands, "screen_hash": "h", "walk_ms": 1.0,
                "wake_rounds": 0, "total_nodes": 2, "geom_ok": True, "read_gen": 1,
            })()

        def node(self, cid: int) -> None:
            return None

    class _Decider:
        spec = type("S", (), {"id": "d", "max_choices": 64})()

        def choose(self, instr: str, cands: list[Candidate], rect: GRect, cls: str) -> Choice:
            return Choice(1, 0.99, [("1", 0.99)], Usage("d"))

    e.reader = _Reader()  # type: ignore[assignment]
    e.decider = _Decider()  # type: ignore[assignment]
    e.prefer_semantic = False

    try:
        # 1) set_state('confirm') disarms watch so mouse/keyboard activity during confirm does not hard-pause
        e.set_state("thinking")
        assert e.watch.is_active
        e.set_state("confirm")
        assert not e.watch.is_active
        hypr.human_moves_to(GPoint(5600, 900))
        e.watch.notify_input_activity("wayland-idle", "hotkey", physical=False)
        time.sleep(0.03)
        assert not e.actuator.paused and e.state == "confirm"

        # 2) Inside engine.step(gate=...), human moving mouse to HUD during gate wait does not hard-pause;
        # approving resumes cleanly from the new cursor position and clicks the target.
        e.set_state("idle")

        async def _gate(_res: Any) -> bool:
            e.set_state("confirm")
            assert not e.watch.is_active
            hypr.human_moves_to(GPoint(5700, 1000))  # e.g. hovering HUD
            await asyncio.sleep(0.03)
            assert not e.actuator.paused
            e.set_state("acting")
            return True

        res = asyncio.run(e.step(Intent("click Delete", e.epoch.current), gate=_gate, tier0=False, settle_mode="none"))
        assert res.ok and not e.actuator.paused and e.state == "idle"
    finally:
        e.watch.close()


def test_p6_review_m2_typed_passwords_scrubbed_in_turn_end_did_and_brain_llm_prompt(tmp_path: Path) -> None:
    """M2: Typed secrets in turn.end (`did`) and brain.llm (`prompt`) are scrubbed when redact_typed_text=True
    (POPOFF_DEBUG_REDACT_TYPED=1) AND when following sensitive-field steps even with redact_typed_text=False."""
    # Case 1: redact_typed_text=True scrubs ALL type '...' spans in did and prompt
    root1 = tmp_path / "dbg_all"
    rec1 = FlightRecorder(root1, redact_typed_text=True, session_name="s1")
    try:
        rec1.record("turn.end", did=["click 'Search': ok", "type 'hunter2!Secret': ok", 'type "it\'s-secret": ok'])
        rec1.record("brain.llm", prompt="Done this turn:\n- click 'Notes': ok\n- type 'hunter2!Secret': ok\n")
        assert rec1.flush(timeout=2.0)
    finally:
        rec1.close()

    raw1 = (root1 / "s1" / "events.jsonl").read_text()
    assert "hunter2!Secret" not in raw1
    assert "it's-secret" not in raw1
    evs1 = load_events(root1 / "s1")
    assert evs1[0]["data"]["did"][1] == "type '[REDACTED]': ok"
    assert evs1[0]["data"]["did"][2] == "type '[REDACTED]': ok"
    assert "type '[REDACTED]': ok" in evs1[1]["data"]["prompt"]

    # Case 2: redact_typed_text=False still scrubs type '...' following sensitive fields while preserving normal typing
    root2 = tmp_path / "dbg_sens"
    rec2 = FlightRecorder(root2, redact_typed_text=False, session_name="s2")
    try:
        rec2.record("turn.end", did=[
            "click 'Master Password': ok", "type 'VaultPass99!': ok",
            "click 'Search': ok", "type 'normal query': ok",
        ])
        rec2.record("brain.llm", prompt=(
            "Recent turns:\n"
            "- said \"log in\" -> did: click 'Password', type 'VaultPass99!': ok\n"
            "- said \"search\" -> did: click 'Search', type 'normal query': ok\n"
        ))
        assert rec2.flush(timeout=2.0)
    finally:
        rec2.close()

    raw2 = (root2 / "s2" / "events.jsonl").read_text()
    assert "VaultPass99!" not in raw2
    assert "normal query" in raw2


def test_p6_review_m3_stale_end_turn_token_cannot_disarm_newer_turn(hypr: FakeHypr) -> None:
    """M3: A stale step unwinding finally: end_turn(old_token) after takeover + resume + new turn MUST NOT knock
    the new turn's watch off."""
    e = _make_engine(hypr, poll_ms=2.0)
    try:
        tok1 = e.begin_turn()
        assert tok1 > 0 and e.watch.is_active and e.watch.in_turn

        # Human takes over -> Turn 1 is aborted & engine paused
        hypr.human_moves_to(GPoint(hypr.cursor().x + 90, hypr.cursor().y))
        assert _wait_until(lambda: e.actuator.paused)

        # User resumes and starts Turn 2 BEFORE stale Turn 1's finally runs
        e.resume()
        tok2 = e.begin_turn()
        assert tok2 > tok1 and e.watch.is_active and e.watch.in_turn

        # Stale Turn 1 finally calls end_turn(tok1) -> MUST be a no-op!
        e.end_turn(tok1)
        assert e.watch.is_active and e.watch.in_turn

        # Prove Turn 2 is genuinely still watching and catches human cursor movement
        hypr.human_moves_to(GPoint(hypr.cursor().x + 90, hypr.cursor().y))
        assert _wait_until(lambda: e.actuator.paused), "Turn 2 watch was knocked out by stale end_turn(tok1)!"

        e.resume()
        e.end_turn(tok2)
        assert not e.watch.is_active
    finally:
        e.watch.close()


def test_p6_review_low_wayland_idle_watcher_closes_socket_on_startup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Low cleanup: If WaylandIdleInputWatcher fails mid-handshake (e.g. roundtrip/bind error), the WaylandClient
    socket is explicitly closed rather than leaked."""
    closed: list[bool] = []

    class _FailingWlClient:
        def __init__(self) -> None:
            self.sock = type("S", (), {"settimeout": lambda self, t: None})()
            self.globals: dict[str, Any] = {}

        def get_registry(self) -> None:
            raise ConnectionError("compositor died mid-registry")

        def close(self) -> None:
            closed.append(True)

    import popoff.wayland.wire as wire_mod
    monkeypatch.setattr(wire_mod.WaylandClient, "from_env", classmethod(lambda cls, env: _FailingWlClient()))
    watcher = WaylandIdleInputWatcher(
        {"XDG_RUNTIME_DIR": str(tmp_path), "WAYLAND_DISPLAY": "wayland-fail"},
        lambda _s, _d: None,
    )
    assert not watcher.active
    assert closed == [True]


