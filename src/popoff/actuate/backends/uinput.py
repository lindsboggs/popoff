"""Host input backend: one persistent ``/dev/uinput`` device (raw ioctls, no python-evdev build needed).

uinput events always land on the *host* compositor, whatever session the engine thinks it drives, so this backend
refuses to start unless explicitly allowed for the live host session (``--live-host``) — a nested bench session
must use ``VirtualBackend``. Pointer *position* goes through Hyprland ``cursor.move`` (logical coords, no rotation
math); uinput only carries buttons, wheel and keys. Declares EV_REL (+REL_X/Y) so libinput classifies the device
as a pointer and accepts its BTN_* events.
"""
from __future__ import annotations

import fcntl
import os
import struct
import time
from typing import BinaryIO

from ...core.session import Session, host_signature
from ...core.types import GPoint
from ...hypr.ipc import HyprIPC
from ..keys import BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, NAMED

EV_SYN, EV_KEY, EV_REL = 0x00, 0x01, 0x02
SYN_REPORT = 0
REL_X, REL_Y, REL_HWHEEL, REL_WHEEL = 0x00, 0x01, 0x06, 0x08
BUS_VIRTUAL = 0x06

UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565
UI_SET_RELBIT = 0x40045566
UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502
UI_DEV_SETUP = 0x405C5503  # _IOW('U', 3, struct uinput_setup) — sizeof = 92

_EVENT = struct.Struct("llHHi")  # struct input_event on 64-bit: timeval(2 longs), type, code, value


class UinputRefused(RuntimeError):
    pass


def encode_event(etype: int, code: int, value: int, now: float | None = None) -> bytes:
    t = time.time() if now is None else now
    sec = int(t)
    return _EVENT.pack(sec, int((t - sec) * 1e6), etype, code, value)


class UinputBackend:
    name = "uinput"

    def __init__(self, session: Session, ipc: HyprIPC, live_host: bool = False, device: str = "/dev/uinput",
                 fobj: BinaryIO | None = None) -> None:
        if fobj is None:  # real device: enforce the host-binding invariant
            if not live_host:
                raise UinputRefused("uinput backend needs --live-host (it always drives the real desktop)")
            if not session.is_host or session.signature != host_signature():
                raise UinputRefused("uinput refused: engine session is not the host Hyprland instance "
                                    "(uinput events would land on the host anyway)")
        self.ipc = ipc
        self._own_fd = fobj is None
        if fobj is None:
            fd = os.open(device, os.O_WRONLY | os.O_NONBLOCK)
            self._setup(fd)
            self.f: BinaryIO = os.fdopen(fd, "wb", buffering=0)
            time.sleep(0.15)  # let libinput/Hyprland pick the new device up before the first event
        else:
            self.f = fobj

    @staticmethod
    def _setup(fd: int) -> None:
        fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
        fcntl.ioctl(fd, UI_SET_EVBIT, EV_REL)
        for rel in (REL_X, REL_Y, REL_WHEEL, REL_HWHEEL):
            fcntl.ioctl(fd, UI_SET_RELBIT, rel)
        for btn in (BTN_LEFT, BTN_RIGHT, BTN_MIDDLE):
            fcntl.ioctl(fd, UI_SET_KEYBIT, btn)
        for k in sorted(set(NAMED.values())):
            fcntl.ioctl(fd, UI_SET_KEYBIT, k)
        name = b"popoff-virtual-input"
        setup = struct.pack("<HHHH80sI", BUS_VIRTUAL, 0x1209, 0x7070, 1, name, 0)
        fcntl.ioctl(fd, UI_DEV_SETUP, setup)
        fcntl.ioctl(fd, UI_DEV_CREATE)

    def _emit(self, etype: int, code: int, value: int) -> None:
        self.f.write(encode_event(etype, code, value) + encode_event(EV_SYN, SYN_REPORT, 0))

    def move(self, p: GPoint) -> None:
        self.ipc.move_cursor(p)

    def button(self, code: int, down: bool) -> None:
        self._emit(EV_KEY, code, 1 if down else 0)

    def key(self, code: int, down: bool) -> None:
        self._emit(EV_KEY, code, 1 if down else 0)

    def wheel(self, dy: int, dx: int = 0) -> None:
        if dy:
            self._emit(EV_REL, REL_WHEEL, -dy)  # REL_WHEEL: + = up; our dy: + = down
        if dx:
            self._emit(EV_REL, REL_HWHEEL, dx)

    def sync(self) -> None:
        pass  # writes are synchronous

    def close(self) -> None:
        if self._own_fd:
            try:
                fcntl.ioctl(self.f.fileno(), UI_DEV_DESTROY)
            except OSError:
                pass
        try:
            self.f.close()
        except OSError:
            pass
