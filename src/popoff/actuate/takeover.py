"""Continuous non-reclaiming human takeover detection (P6.1: mouse + physical keyboard + focus).

Watches continuously across an entire active turn (``begin_turn()`` .. ``end_turn()``, including planning, grounding,
settling, and inter-step gaps — not only inside ``act()``) while staying at zero CPU when idle/muted.

Signals:
* **Cursor divergence (polling + synchronous pre-act check):** the cursor moves beyond a Euclidean deadzone of
  ``tolerance_px`` (default ``20`` px) from where PopOff last commanded it, outside PopOff's own move or expected
  focus/workspace transition. Inside an active turn, ``arm()`` NEVER re-baselines over human motion; it checks
  divergence synchronously so PopOff cannot warp the pointer back away from the user's hand.
* **Physical keyboard input (read-only evdev):** ``EvdevKeyboardWatcher`` reads ``/dev/input/event*`` without
  ``EVIOCGRAB``, filtering out virtual HID devices (PopOff's ``popoff-virtual-input``, Sunshine ``libvirtualhid``,
  ``BUS_VIRTUAL``, ``/sys/devices/virtual/input/*``) and non-keyboard devices (mice, gamepads, consumer-control HID).
  Active automatically whenever the user has read access to physical keyboard event devices (e.g. ``input`` group).
* **Unexpected focus change:** ``activewindowv2`` outside PopOff's own input/transition grace window when the newly
  focused window does not contain PopOff's commanded cursor.
* **Wayland ``ext_idle_notifier_v1`` (opt-in only, disabled by default):** ``WaylandIdleInputWatcher`` is kept for
  explicit opt-in (``enable_wayland_idle=True``), but disabled by default because the Wayland idle-notify protocol
  exposes undifferentiated ``wl_seat`` activity with zero deadzone and zero device filtering — high-DPI optical mouse
  sub-pixel tremors, gamepad/touchpad sensors, audio HID consumer controls, and virtual HID devices all fire
  ``resumed`` with no cursor delta and trigger false takeovers.

On takeover the callback bumps the epoch, releases every held key, pauses the actuator, and clears the turn watch;
PopOff NEVER reclaims the cursor or emits input again until explicitly resumed.
"""
from __future__ import annotations

import contextlib
import glob
import logging
import os
import select
import struct
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.session import Session
from ..core.types import GPoint
from ..hypr.events import EventStream, HyprEvent
from ..hypr.ipc import HyprIPC
from .actuator import Actuator

_LOG = logging.getLogger("popoff.takeover")

EV_KEY = 0x01
BTN_MISC = 0x100  # mouse / gamepad buttons start at 0x100+; real keyboard keys are 1..0xFF
_INPUT_EVENT = struct.Struct("llHHi")  # 64-bit Linux struct input_event (24 bytes)

# Standard QWERTY letter + Enter bits in sysfs capabilities/key low 64-bit word (keys 1..63):
# KEY_Q..KEY_P (16..25), KEY_ENTER (28), KEY_A..KEY_L (30..38)
_KBD_KEY_MASK = sum(1 << k for k in (*range(16, 26), 28, *range(30, 39)))

DEFAULT_CURSOR_TOLERANCE_PX = 20

POPOFF_UINPUT_VENDOR = 0x1209
POPOFF_UINPUT_PRODUCT = 0x7070
BUS_BLUETOOTH = 0x0005
BUS_VIRTUAL = 0x0006

# Virtual/synthetic HID device name tokens (e.g. Sunshine libvirtualhid, ydotool/dotool/uinput injectors).
_VIRTUAL_DEVICE_NAME_TOKENS = (
    "libvirtualhid",
    "ydotool",
    "dotool",
    "uinput",
    "virtual-input",
    "virtual input",
    "virtual-keyboard",
    "virtual keyboard",
    "virtual-hid",
    "virtual hid",
    "sunshine",
    "wayvnc",
    "input-remapper",
    "evsieve",
)


def is_popoff_device(name: str, vendor: int | None = None, product: int | None = None) -> bool:
    """True if an input device is PopOff's own virtual uinput device."""
    low = (name or "").strip().lower()
    if "popoff" in low:
        return True
    if vendor == POPOFF_UINPUT_VENDOR and product == POPOFF_UINPUT_PRODUCT:
        return True
    return False


def is_virtual_input_device(
    name: str,
    *,
    vendor: int | None = None,
    product: int | None = None,
    bustype: int | None = None,
    sysfs_path: str = "",
) -> bool:
    """True if an evdev input device is virtual/synthetic (PopOff uinput, Sunshine libvirtualhid, etc.).

    Physical USB/PS2/I2C keyboards live under hardware bus trees (e.g. ``/sys/devices/pci*``), while kernel
    ``uinput`` devices (including virtual HID drivers that spoof ``BUS_USB``) resolve under
    ``/sys/devices/virtual/input/``. Real BLE HoG keyboards created by BlueZ via ``/dev/uhid`` resolve under
    ``/sys/devices/virtual/misc/uhid/`` with ``bustype == BUS_BLUETOOTH`` and remain allowed.
    """
    if is_popoff_device(name, vendor, product):
        return True
    if bustype == BUS_VIRTUAL:
        return True
    norm_sysfs = (sysfs_path or "").replace("\\", "/").lower()
    if "/devices/virtual/input/" in norm_sysfs or norm_sysfs.endswith("/devices/virtual/input"):
        return True
    if "/devices/virtual/" in norm_sysfs and bustype != BUS_BLUETOOTH:
        return True
    low = (name or "").strip().lower()
    return any(tok in low for tok in _VIRTUAL_DEVICE_NAME_TOKENS)


def is_keyboard_caps(ev_hex: str, key_hex: str) -> bool:
    """True when sysfs ``capabilities/ev`` and ``capabilities/key`` describe a real keyboard (not a mouse/gamepad)."""
    try:
        ev_bits = int(ev_hex.strip().split()[-1], 16)
    except (ValueError, IndexError):
        return False
    if not (ev_bits & (1 << EV_KEY)):
        return False
    parts = key_hex.strip().split()
    if not parts:
        return False
    try:
        low_word = int(parts[-1], 16)
    except ValueError:
        return False
    return (low_word & _KBD_KEY_MASK) == _KBD_KEY_MASK


def _read_sysfs_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _read_sysfs_hex(path: Path) -> int | None:
    txt = _read_sysfs_text(path)
    if not txt:
        return None
    try:
        return int(txt, 16)
    except ValueError:
        return None


def discover_keyboard_devices(
    input_dir: str = "/dev/input",
    sys_dir: str = "/sys/class/input",
) -> list[tuple[str, str]]:
    """Return readable physical keyboard ``(name, /dev/input/eventN)`` pairs, excluding virtual HID and non-keyboards."""
    found: list[tuple[str, str]] = []
    for dev_path in sorted(glob.glob(os.path.join(input_dir, "event*"))):
        if not os.access(dev_path, os.R_OK):
            continue
        ev_name = os.path.basename(dev_path)
        dev_sys = Path(sys_dir) / ev_name / "device"
        name = _read_sysfs_text(dev_sys / "name") or ev_name
        vendor = _read_sysfs_hex(dev_sys / "id" / "vendor")
        product = _read_sysfs_hex(dev_sys / "id" / "product")
        bustype = _read_sysfs_hex(dev_sys / "id" / "bustype")
        try:
            real_sysfs = os.path.realpath(dev_sys)
        except OSError:
            real_sysfs = ""
        if is_virtual_input_device(name, vendor=vendor, product=product, bustype=bustype, sysfs_path=real_sysfs):
            continue
        ev_hex = _read_sysfs_text(dev_sys / "capabilities" / "ev")
        key_hex = _read_sysfs_text(dev_sys / "capabilities" / "key")
        if not is_keyboard_caps(ev_hex, key_hex):
            continue
        found.append((name, dev_path))
    return found


class EvdevKeyboardWatcher:
    """Read-only Linux evdev physical keyboard listener (NEVER grabs devices; filters out PopOff's virtual uinput)."""

    def __init__(
        self,
        on_key: Callable[[str, int], None],
        *,
        devices: list[tuple[str, int]] | None = None,
        input_dir: str = "/dev/input",
        sys_dir: str = "/sys/class/input",
    ) -> None:
        self.on_key = on_key
        self._stop = threading.Event()
        self._fds: dict[int, str] = {}
        self._own_fds: set[int] = set()
        self._wake_r = -1
        self._wake_w = -1
        self._thread: threading.Thread | None = None
        self.active = False

        if devices is not None:
            for name, fd in devices:
                if is_virtual_input_device(name):
                    continue
                self._fds[fd] = name
        else:
            for name, path in discover_keyboard_devices(input_dir, sys_dir):
                try:
                    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                except OSError:
                    continue
                self._fds[fd] = name
                self._own_fds.add(fd)

        if self._fds:
            self._wake_r, self._wake_w = os.pipe()
            self.active = True
            self._thread = threading.Thread(target=self._run, name="takeover-evdev", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        bufs: dict[int, bytes] = {fd: b"" for fd in self._fds}
        rec_size = _INPUT_EVENT.size
        try:
            while not self._stop.is_set() and self._fds:
                watch_fds = list(self._fds.keys())
                if self._wake_r >= 0:
                    watch_fds.append(self._wake_r)
                try:
                    readable, _, _ = select.select(watch_fds, [], [], 0.25)
                except (OSError, ValueError):
                    break
                if self._stop.is_set():
                    return
                for fd in readable:
                    if fd == self._wake_r:
                        with contextlib.suppress(OSError):
                            os.read(self._wake_r, 64)
                        continue
                    dev_name = self._fds.get(fd, "evdev")
                    try:
                        chunk = os.read(fd, 4096)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        self._drop_fd(fd)
                        bufs.pop(fd, None)
                        continue
                    data = bufs.get(fd, b"") + chunk
                    n_full = (len(data) // rec_size) * rec_size
                    for off in range(0, n_full, rec_size):
                        _sec, _usec, etype, code, value = _INPUT_EVENT.unpack_from(data, off)
                        # Key press (value == 1) on real keyboard keycodes only (ignore releases, repeats, mouse buttons)
                        if etype == EV_KEY and value == 1 and 0 < code < BTN_MISC:
                            try:
                                self.on_key(dev_name, code)
                            except Exception:  # noqa: BLE001
                                _LOG.exception("evdev key handler failed")
                    bufs[fd] = data[n_full:]
        finally:
            self.active = False

    def _drop_fd(self, fd: int) -> None:
        self._fds.pop(fd, None)
        if fd in self._own_fds:
            self._own_fds.discard(fd)
            with contextlib.suppress(OSError):
                os.close(fd)

    def close(self) -> None:
        self._stop.set()
        if self._wake_w >= 0:
            with contextlib.suppress(OSError):
                os.write(self._wake_w, b"x")
        thr = self._thread
        if thr is not None and thr.is_alive() and threading.current_thread() is not thr:
            thr.join(timeout=0.5)
        for fd in list(self._own_fds):
            with contextlib.suppress(OSError):
                os.close(fd)
        self._own_fds.clear()
        self._fds.clear()
        for pfd in (self._wake_r, self._wake_w):
            if pfd >= 0:
                with contextlib.suppress(OSError):
                    os.close(pfd)
        self._wake_r = self._wake_w = -1
        self.active = False


class WaylandIdleInputWatcher:
    """Opt-in zero-root Wayland ``ext_idle_notifier_v1`` seat activity monitor.

    Disabled by default in ``TakeoverWatch`` because ``ext_idle_notifier_v1`` provides no deadzone and no per-device
    or event-type filtering, so sub-pixel mouse jitter, gamepad sensors, audio HID controls, and virtual HID devices
    all emit ``resumed`` indistinguishable from real keypresses.
    """

    NOTIFIER = "ext_idle_notifier_v1"

    def __init__(
        self,
        env: dict[str, str],
        on_activity: Callable[[str, str], None],
        *,
        timeout_ms: int = 25,
    ) -> None:
        self.on_activity = on_activity
        self.timeout_ms = max(1, int(timeout_ms))
        self._stop = threading.Event()
        self._wake_r = -1
        self._wake_w = -1
        self._client: Any = None
        self._notifier_id = 0
        self._notif_id = 0
        self._thread: threading.Thread | None = None
        self.active = False
        self.is_idle = False
        self.version = 0

        if not env.get("WAYLAND_DISPLAY"):
            return
        if not env["WAYLAND_DISPLAY"].startswith("/") and not env.get("XDG_RUNTIME_DIR"):
            return
        client: Any = None
        try:
            from ..wayland.wire import WaylandClient

            client = WaylandClient.from_env(env)
            client.sock.settimeout(0.5)
            client.get_registry()
            if self.NOTIFIER not in client.globals or "wl_seat" not in client.globals:
                client.close()
                return
            seat_id = client.bind("wl_seat", 1)
            notifier_id, ver = client.bind_global(self.NOTIFIER, 2)
            notif_id = client.new_id()
            client.handlers[notif_id] = self._on_notif
            # v2 opcode 2: get_input_idle_notification (ignores idle inhibitors); v1 opcode 1: get_idle_notification
            req_op = 2 if ver >= 2 else 1
            client.send(notifier_id, req_op, struct.pack("<III", notif_id, self.timeout_ms, seat_id))
            client.roundtrip()
            client.sock.settimeout(None)
        except Exception:  # noqa: BLE001 - headless/isolated session or compositor without ext_idle_notifier_v1
            if client is not None:
                with contextlib.suppress(Exception):
                    client.close()
            return

        self._client = client
        self._notifier_id = notifier_id
        self._notif_id = notif_id
        self.version = ver
        self._wake_r, self._wake_w = os.pipe()
        self.active = True
        self._thread = threading.Thread(target=self._run, name="takeover-wl-idle", daemon=True)
        self._thread.start()

    def _on_notif(self, op: int, _body: bytes) -> None:
        if op == 0:  # idled
            self.is_idle = True
        elif op == 1:  # resumed
            self.is_idle = False
            try:
                self.on_activity("wayland-idle", "keyboard/seat activity")
            except Exception:  # noqa: BLE001
                _LOG.exception("wayland idle handler failed")

    def _run(self) -> None:
        client = self._client
        if client is None:
            return
        while not self._stop.is_set():
            try:
                readable, _, _ = select.select([client.sock, self._wake_r], [], [], 0.25)
            except (OSError, ValueError):
                break
            if self._stop.is_set():
                return
            if self._wake_r in readable:
                with contextlib.suppress(OSError):
                    os.read(self._wake_r, 64)
            if client.sock in readable:
                try:
                    client._read_events()
                except Exception:  # noqa: BLE001 - compositor closed or reset
                    break
        self.active = False

    def close(self) -> None:
        self._stop.set()
        if self._wake_w >= 0:
            with contextlib.suppress(OSError):
                os.write(self._wake_w, b"x")
        thr = self._thread
        if thr is not None and thr.is_alive() and threading.current_thread() is not thr:
            thr.join(timeout=0.5)
        client, self._client = self._client, None
        if client is not None:
            with contextlib.suppress(OSError):
                if self._notif_id:
                    client.send(self._notif_id, 0)  # destroy
                if self._notifier_id:
                    client.send(self._notifier_id, 0)  # destroy
            client.close()
        for pfd in (self._wake_r, self._wake_w):
            if pfd >= 0:
                with contextlib.suppress(OSError):
                    os.close(pfd)
        self._wake_r = self._wake_w = -1
        self.active = False


class TakeoverWatch:
    def __init__(
        self,
        ipc: HyprIPC,
        actuator: Actuator,
        on_takeover: Callable[[str], None],
        events: EventStream | None = None,
        poll_ms: float = 10,
        tolerance_px: int = DEFAULT_CURSOR_TOLERANCE_PX,
        grace_s: float = 1.0,
        *,
        session: Session | None = None,
        synth_grace_s: float = 0.20,
        launch_grace_s: float = 6.0,
        open_grace_s: float = 2.0,
        enable_evdev: bool = True,
        enable_wayland_idle: bool = False,
        idle_timeout_ms: int = 25,
        evdev_watcher: EvdevKeyboardWatcher | None = None,
        idle_watcher: WaylandIdleInputWatcher | None = None,
        pointer_exempt: Callable[[GPoint], bool] | None = None,
        key_exempt: Callable[[], bool] | None = None,
    ) -> None:
        self.ipc = ipc
        self.act = actuator
        self.on_takeover = on_takeover
        self.poll_ms = poll_ms
        self.tol = max(0, int(tolerance_px))
        self.grace_s = grace_s
        self.synth_grace_s = max(0.0, float(synth_grace_s))
        self.launch_grace_s = max(self.grace_s, float(launch_grace_s))
        self.open_grace_s = max(0.0, float(open_grace_s))
        self._lock = threading.RLock()
        self._active = threading.Event()
        self._stop = threading.Event()
        self._fired = False
        self._next_turn_token = 0
        self._turn_tokens: set[int] = set()
        self._armed_standalone = False
        self._suspend_depth = 0
        self.reason = ""
        self._expect_until = 0.0
        self._expect_focus_until = 0.0
        self._synth_until = 0.0
        self._recent_opened: dict[str, float] = {}
        self._pointer_exempt: Callable[[GPoint], bool] | None = pointer_exempt
        self._key_exempt: Callable[[], bool] | None = key_exempt
        self._hud_layer_focused = False
        self._pre_hud_focus_addr = ""
        self._last_active_addr = ""
        self._thread = threading.Thread(target=self._run, name="takeover", daemon=True)
        self._thread.start()

        self.active_detectors: set[str] = {"cursor"}
        if events is not None:
            events.on_event(self._on_event)
            self.active_detectors.add("focus")

        eff_session = session if session is not None else getattr(ipc, "session", None)
        # Never open the host machine's physical /dev/input/event* keyboards from an isolated/nested session.
        evdev_allowed = enable_evdev and (eff_session is None or bool(getattr(eff_session, "is_host", True)))
        self._evdev: EvdevKeyboardWatcher | None = evdev_watcher
        if self._evdev is None and evdev_allowed:
            self._evdev = EvdevKeyboardWatcher(self._on_evdev_key)
        if self._evdev is not None and self._evdev.active:
            self.active_detectors.add("evdev_keyboard")

        self._idle: WaylandIdleInputWatcher | None = idle_watcher
        if self._idle is None and enable_wayland_idle and eff_session is not None:
            env = getattr(eff_session, "env", None)
            if isinstance(env, dict):
                self._idle = WaylandIdleInputWatcher(env, self._on_idle_activity, timeout_ms=idle_timeout_ms)
        if self._idle is not None and self._idle.active:
            self.active_detectors.add("wayland_idle")

    @property
    def is_active(self) -> bool:
        return self._active.is_set()

    @property
    def in_turn(self) -> bool:
        with self._lock:
            return bool(self._turn_tokens)

    @property
    def suspended(self) -> bool:
        with self._lock:
            return self._suspend_depth > 0

    def set_exempt_fn(
        self,
        pointer_exempt: Callable[[GPoint], bool] | None = None,
        key_exempt: Callable[[], bool] | None = None,
    ) -> None:
        """Install (or clear with ``None``) HUD self-interaction exemption predicates.

        ``pointer_exempt(pt)`` returns True when ``pt`` lies inside PopOff's own interactive HUD controls
        (or an active HUD grip drag). ``key_exempt()`` returns True while PopOff's HUD text-input drawer
        owns keyboard focus. Both fail safe to ``False`` on error so real human takeover is never weakened.
        """
        with self._lock:
            self._pointer_exempt = pointer_exempt
            self._key_exempt = key_exempt

    def _is_pointer_exempt(self, pt: GPoint) -> bool:
        fn = self._pointer_exempt
        if fn is None:
            return False
        try:
            return bool(fn(pt))
        except Exception:  # noqa: BLE001 - fail safe: never weaken takeover on predicate error
            return False

    def _is_key_exempt(self) -> bool:
        fn = self._key_exempt
        if fn is None:
            return False
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001 - fail safe: never weaken takeover on predicate error
            return False

    def _cursor_is_pointer_exempt(self) -> bool:
        if self._pointer_exempt is None:
            return False
        try:
            cur = self.ipc.cursor()
        except Exception:  # noqa: BLE001
            return False
        return cur is not None and self._is_pointer_exempt(cur)

    def _record_active_addr(self) -> None:
        try:
            active = self.ipc.active_client()
        except Exception:  # noqa: BLE001
            return
        if active is not None and getattr(active, "address", ""):
            self._last_active_addr = self._norm_addr(str(active.address))

    def _baseline_cursor(self) -> None:
        try:
            self.act.last_commanded = self.ipc.cursor()
        except Exception:  # noqa: BLE001
            self.act.last_commanded = None

    def begin_turn(self) -> int:
        """Start (or nest inside) continuous active-turn watching, returning a unique per-scope token.

        Baselines the cursor *once* when the outermost turn begins (when PopOff transitions from idle to active).
        Nested calls (e.g. ``step()`` inside a multi-step turn) keep the existing baseline so human mouse movement
        during planning/grounding is never erased. Returns ``0`` (no-op token) while paused after takeover until
        ``on_resume()``.
        """
        with self._lock:
            if self.act.paused or self._fired:
                return 0
            was_active = self._active.is_set()
            self._next_turn_token += 1
            tok = self._next_turn_token
            self._turn_tokens.add(tok)
            if not was_active and self._suspend_depth == 0:
                self._fired = False
                self.reason = ""
                self._hud_layer_focused = False
                self._pre_hud_focus_addr = ""
                self._baseline_cursor()
                self._record_active_addr()
                self._active.set()
            return tok

    def end_turn(self, token: int | None = None) -> None:
        """Leave a turn scope. Passing the token returned by ``begin_turn()`` ensures a stale ``finally`` block from
        an earlier cancelled/taken-over turn can never knock a newer turn's watch off."""
        with self._lock:
            if token is None:
                if self._turn_tokens:
                    self._turn_tokens.discard(max(self._turn_tokens))
            else:
                if token == 0 or token not in self._turn_tokens:
                    return
                self._turn_tokens.discard(token)
            if not self._turn_tokens and not self._armed_standalone:
                self._active.clear()

    def suspend(self) -> None:
        """Temporarily suspend takeover detection (e.g. during ``confirm`` wait / interactive confirmation gate)
        without losing active turn tokens."""
        with self._lock:
            self._suspend_depth += 1
            self._active.clear()

    def unsuspend(self, *, clear_all: bool = False) -> None:
        """Resume suspended takeover detection, re-baselining cursor cleanly if a turn is still active."""
        with self._lock:
            if clear_all:
                self._suspend_depth = 0
            else:
                self._suspend_depth = max(0, self._suspend_depth - 1)
            if (self._suspend_depth == 0 and not self.act.paused and not self._fired
                    and (self._turn_tokens or self._armed_standalone)):
                self._baseline_cursor()
                self._active.set()

    def arm(self) -> None:
        """Arm takeover detection.

        * Outside an active turn (standalone call while idle): baselines to the live cursor (human movement while
          PopOff was idle is legitimate) and starts watching.
        * Inside an active turn (``begin_turn()`` already active): NEVER re-baselines; runs a synchronous cursor
          check immediately so any human movement during planning/grounding pauses PopOff *before* ``act()`` can warp
          the cursor back.
        """
        should_check = False
        with self._lock:
            if self.act.paused or self._suspend_depth > 0:
                return
            if self._turn_tokens:
                if self._fired:
                    return
                self._active.set()
                should_check = True
            else:
                self._fired = False
                self.reason = ""
                self._hud_layer_focused = False
                self._pre_hud_focus_addr = ""
                self._baseline_cursor()
                self._record_active_addr()
                self._armed_standalone = True
                self._active.set()
        if should_check:
            self.check_now()

    def disarm(self, *, force: bool = False) -> None:
        """Clear standalone arming. Inside an active turn, continuous watching stays armed unless ``force=True``."""
        with self._lock:
            if force:
                self._turn_tokens.clear()
                self._armed_standalone = False
                self._suspend_depth = 0
                self._hud_layer_focused = False
                self._pre_hud_focus_addr = ""
                self._active.clear()
                return
            self._armed_standalone = False
            if not self._turn_tokens:
                self._active.clear()

    def on_resume(self) -> None:
        """Explicit resume after human takeover: clears latched takeover state and re-baselines to live cursor."""
        with self._lock:
            self._fired = False
            self.reason = ""
            self._turn_tokens.clear()
            self._armed_standalone = False
            self._suspend_depth = 0
            self._expect_focus_until = 0.0
            self._hud_layer_focused = False
            self._pre_hud_focus_addr = ""
            self._active.clear()
            self._baseline_cursor()
            self._record_active_addr()

    def expect_transition(self, grace_s: float | None = None) -> None:
        """PopOff itself is about to change / just changed focus or workspace (Tier 0 focus/workspace, a semantic
        AT-SPI action opening a window). For ``grace_s`` the resulting activewindow events are ours, and a cursor
        warp from Hyprland's focus change re-baselines instead of reading as a human hand."""
        now = time.monotonic()
        dur = self.grace_s if grace_s is None else max(0.0, float(grace_s))
        with self._lock:
            self._expect_until = max(self._expect_until, now + dur)
        self.act.last_emit_t = now

    def expect_launch(self, grace_s: float | None = None) -> None:
        """PopOff just launched an app or opened a URL whose window may take several seconds to map/focus.

        Allows delayed ``activewindowv2`` focus events during ``launch_grace_s`` WITHOUT disabling human mouse or
        keyboard takeover detection during that window.
        """
        now = time.monotonic()
        dur = self.launch_grace_s if grace_s is None else max(0.0, float(grace_s))
        with self._lock:
            self._expect_focus_until = max(self._expect_focus_until, now + dur)
        self.act.last_emit_t = now

    def mark_synthetic(self, duration_s: float | None = None) -> None:
        """Mark PopOff's own synthetic mouse/keyboard emission window so Wayland seat-activity notifications caused
        by our own uinput events are suppressed while physical keyboards and cursor divergence remain live."""
        now = time.monotonic()
        dur = self.synth_grace_s if duration_s is None else max(0.0, float(duration_s))
        with self._lock:
            self._synth_until = max(self._synth_until, now + dur)
        self.act.last_emit_t = now

    def _expecting(self) -> bool:
        return time.monotonic() < self._expect_until

    def _in_synthetic_window(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        if self.act.moving or bool(self.act.pressed):
            return True
        if t < self._expect_until or t < self._synth_until:
            return True
        return (t - self.act.last_emit_t) < self.synth_grace_s

    def close(self) -> None:
        self._stop.set()
        self._active.set()
        if self._evdev is not None:
            self._evdev.close()
        if self._idle is not None:
            self._idle.close()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=0.5)

    def _fire(self, reason: str) -> None:
        with self._lock:
            if self._fired:
                return
            self._fired = True
            self.reason = reason
            self._turn_tokens.clear()
            self._armed_standalone = False
            self._suspend_depth = 0
            self._hud_layer_focused = False
            self._pre_hud_focus_addr = ""
            self._active.clear()
        try:
            self.on_takeover(reason)
        except Exception:  # noqa: BLE001 - the watcher thread must outlive a failing handler
            _LOG.exception("takeover handler failed")

    def check_now(self) -> bool:
        """Synchronous immediate cursor-divergence check. Returns True if takeover has fired."""
        if self._stop.is_set():
            return False
        if self._fired:
            return True
        if not self._active.is_set():
            return False
        if self._expecting():
            self._baseline_cursor()
            return False
        exp = self.act.last_commanded
        if exp is not None and not self.act.moving:
            try:
                cur = self.ipc.cursor()
            except Exception:  # noqa: BLE001
                cur = None
            if (cur is not None and not self.act.moving and not self._expecting()
                    and self.act.last_commanded == exp):
                dx = cur.x - exp.x
                dy = cur.y - exp.y
                if (dx * dx + dy * dy) > (self.tol * self.tol):
                    if self._is_pointer_exempt(cur):
                        # Clicking or dragging PopOff's own HUD: track cursor inside the HUD without firing
                        # takeover, while any subsequent movement outside the HUD still pauses PopOff instantly.
                        if not self.act.moving and self.act.last_commanded == exp:
                            self.act.last_commanded = cur
                        return False
                    self._fire(f"cursor moved by someone else: expected ({exp.x},{exp.y}) got ({cur.x},{cur.y})")
                    return True
        return False

    def notify_input_activity(self, source: str, detail: str = "", *, physical: bool = False) -> bool:
        """Report detected keyboard/seat input activity.

        ``physical=True`` (real physical evdev keyboard with PopOff's uinput filtered out) fires immediately even
        during synthetic input windows; ``physical=False`` (Wayland seat activity) suppresses PopOff's own synthetic
        input via ``_in_synthetic_window()``. Both respect HUD self-interaction exemptions.
        """
        if self._stop.is_set() or self._fired or not self._active.is_set():
            return False
        if not physical and self._in_synthetic_window():
            return False
        is_kbd = physical or "keyboard" in source.lower()
        if is_kbd:
            if self._is_key_exempt():
                return False
        elif self._is_key_exempt() or self._cursor_is_pointer_exempt():
            return False
        label = detail or source
        if is_kbd:
            self._fire(f"human keyboard input detected ({label})")
        else:
            self._fire(f"human input detected ({label})")
        return True

    def _on_evdev_key(self, dev_name: str, code: int) -> None:
        self.notify_input_activity("evdev-keyboard", f"{dev_name} key={code}", physical=True)

    def _on_idle_activity(self, source: str, detail: str) -> None:
        self.notify_input_activity(source, detail, physical=False)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._active.wait()
            if self._stop.is_set():
                return
            self.check_now()
            time.sleep(self.poll_ms / 1000)

    @staticmethod
    def _norm_addr(raw: str) -> str:
        return raw.strip().removeprefix("0x").lower()

    def _on_event(self, ev: HyprEvent) -> None:
        now = time.monotonic()
        if ev.name == "openwindow":
            addr = self._norm_addr(ev.data.split(",", 1)[0])
            if addr:
                with self._lock:
                    cutoff = now - self.open_grace_s
                    self._recent_opened = {k: v for k, v in self._recent_opened.items() if v >= cutoff}
                    self._recent_opened[addr] = now
            return
        if not self._active.is_set() or ev.name != "activewindowv2":
            return
        addr = self._norm_addr(ev.data)
        if self._expecting() or now - self.act.last_emit_t < self.grace_s:
            if addr:
                with self._lock:
                    self._last_active_addr = addr
            return  # plausibly caused by our own click / follow_mouse / focus action
        if not addr:
            # Hyprland emits empty activewindowv2 when a layer-shell surface (PopOff's own HUD text drawer) takes focus.
            if self._is_key_exempt() or self._cursor_is_pointer_exempt():
                with self._lock:
                    self._hud_layer_focused = True
                    self._pre_hud_focus_addr = self._last_active_addr
                return
        else:
            with self._lock:
                hud_returned = self._hud_layer_focused and bool(self._pre_hud_focus_addr) and addr == self._pre_hud_focus_addr
                self._hud_layer_focused = False
                self._pre_hud_focus_addr = ""
            if hud_returned:
                # Focus simply returned to the original window after closing PopOff's HUD drawer.
                return
        with self._lock:
            in_launch_window = now < self._expect_focus_until
            opened_at = self._recent_opened.get(addr) if addr else None
            is_new_spawn = (
                opened_at is not None
                and (now - opened_at) <= self.open_grace_s
                and self.act.last_emit_t > 0.0
                and (now - self.act.last_emit_t) <= self.launch_grace_s
            )
        if in_launch_window or is_new_spawn:
            # A newly mapped window/dialog or delayed launch_app focus change: follow Hyprland's brief focus warp
            # onto the new window without disabling human mouse/keyboard detection.
            if addr:
                with self._lock:
                    self._last_active_addr = addr
            self.expect_transition(grace_s=0.35)
            self._baseline_cursor()
            return
        exp = self.act.last_commanded
        try:
            active = self.ipc.active_client()
        except Exception:  # noqa: BLE001
            return
        if active is None or exp is None or not active.rect.contains(exp):
            self._fire(f"focus changed to {active.cls if active else 'nothing'} without PopOff input")
        elif addr:
            with self._lock:
                self._last_active_addr = addr
