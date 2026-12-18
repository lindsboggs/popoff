"""Minimal pure-Python Wayland client wire protocol (no libwayland, no pywayland).

Only what PopOff needs: bind globals, send requests (``zwlr_virtual_pointer_manager_v1`` input into a *nested*
compositor; ``zwlr_screencopy_manager_v1`` capture, see ``capture/screencopy.py``), pass fds (``send_fds``), and
dispatch events: ``wl_registry.global``, ``wl_callback.done`` (roundtrips), ``wl_display.error``, plus any object a
caller registers in ``handlers`` (``{object id: fn(opcode, body)}``).
"""
from __future__ import annotations

import array
import os
import socket
import struct
from collections.abc import Callable
from dataclasses import dataclass

DISPLAY_ID = 1


def _string(s: str) -> bytes:
    raw = s.encode() + b"\0"
    pad = (4 - len(raw) % 4) % 4
    return struct.pack("<I", len(raw)) + raw + b"\0" * pad


def fixed(v: float) -> int:
    return int(round(v * 256.0))


@dataclass
class Global:
    name: int
    interface: str
    version: int


class WaylandClient:
    def __init__(self, socket_path: str) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(socket_path)
        self._next_id = 2
        self.registry_id = 0
        self.globals: dict[str, Global] = {}
        self.all_globals: list[Global] = []  # every advertised global (one interface may appear several times)
        self.handlers: dict[int, Callable[[int, bytes], None]] = {}
        self._callbacks_done: set[int] = set()
        self._pending_callbacks: set[int] = set()
        self._buf = bytearray()

    @classmethod
    def from_env(cls, env: dict[str, str]) -> WaylandClient:
        name = env.get("WAYLAND_DISPLAY") or "wayland-0"
        path = name if name.startswith("/") else os.path.join(env["XDG_RUNTIME_DIR"], name)
        return cls(path)

    def new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def send(self, obj: int, opcode: int, payload: bytes = b"") -> None:
        size = 8 + len(payload)
        self.sock.sendall(struct.pack("<II", obj, (size << 16) | opcode) + payload)

    def send_fds(self, obj: int, opcode: int, payload: bytes, fds: list[int]) -> None:
        """A request with ``fd`` arguments: the fds travel as SCM_RIGHTS ancillary data with the message bytes."""
        size = 8 + len(payload)
        msg = struct.pack("<II", obj, (size << 16) | opcode) + payload
        self.sock.sendmsg([msg], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))])

    def _read_events(self) -> None:
        data = self.sock.recv(65536)
        if not data:
            raise ConnectionError("wayland compositor closed the connection")
        self._buf += data
        while len(self._buf) >= 8:
            obj, op_size = struct.unpack_from("<II", self._buf, 0)
            size, op = op_size >> 16, op_size & 0xFFFF
            if len(self._buf) < size:
                break
            body = bytes(self._buf[8:size])
            del self._buf[:size]
            if obj == self.registry_id and op == 0:  # wl_registry.global(name, interface, version)
                name, slen = struct.unpack_from("<II", body, 0)
                iface = body[8:8 + slen - 1].decode()
                ver = struct.unpack_from("<I", body, 8 + ((slen + 3) & ~3))[0]
                g = Global(name, iface, ver)
                self.globals[iface] = g
                self.all_globals.append(g)
            elif obj == DISPLAY_ID and op == 0:  # wl_display.error(object, code, message)
                oid, code, slen = struct.unpack_from("<III", body, 0)
                msg = body[12:12 + slen - 1].decode(errors="replace")
                raise ConnectionError(f"wayland protocol error on object {oid} code {code}: {msg}")
            elif op == 0 and obj in self._pending_callbacks:  # wl_callback.done
                self._callbacks_done.add(obj)
            elif obj in self.handlers:
                self.handlers[obj](op, body)

    def roundtrip(self) -> None:
        cb = self.new_id()
        self._pending_callbacks.add(cb)
        self.send(DISPLAY_ID, 0, struct.pack("<I", cb))  # wl_display.sync
        while cb not in self._callbacks_done:
            self._read_events()

    def get_registry(self) -> None:
        self.registry_id = self.new_id()
        self.send(DISPLAY_ID, 1, struct.pack("<I", self.registry_id))
        self.roundtrip()

    def bind(self, interface: str, version: int, glob: Global | None = None) -> int:
        oid, _ver = self.bind_global(interface, version, glob)
        return oid

    def bind_global(self, interface: str, version: int, glob: Global | None = None) -> tuple[int, int]:
        """Bind ``glob`` (default: the last advertised global of ``interface``). Returns (object id, bound version)."""
        g = glob or self.globals.get(interface)
        if g is None:
            raise LookupError(f"compositor does not offer {interface}")
        oid = self.new_id()
        ver = min(version, g.version)
        self.send(self.registry_id, 0, struct.pack("<I", g.name) + _string(interface) + struct.pack("<II", ver, oid))
        return oid, ver

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class VirtualPointer:
    """``zwlr_virtual_pointer_v1`` on a (nested) compositor. Buttons are Linux ``BTN_*`` codes."""

    MANAGER = "zwlr_virtual_pointer_manager_v1"

    def __init__(self, client: WaylandClient) -> None:
        self.c = client
        if not client.registry_id:
            client.get_registry()
        mgr = client.bind(self.MANAGER, 2)
        self.id = client.new_id()
        client.send(mgr, 0, struct.pack("<II", 0, self.id))  # create_virtual_pointer(seat=null, id)
        client.roundtrip()

    @staticmethod
    def _t() -> int:
        return int(os.times().elapsed * 1000) & 0xFFFFFFFF

    def motion_absolute(self, x: int, y: int, x_extent: int, y_extent: int) -> None:
        self.c.send(self.id, 1, struct.pack("<IIIII", self._t(), x, y, x_extent, y_extent))
        self.frame()

    def button(self, code: int, pressed: bool) -> None:
        self.c.send(self.id, 2, struct.pack("<III", self._t(), code, 1 if pressed else 0))
        self.frame()

    def axis(self, axis: int, value: float) -> None:
        self.c.send(self.id, 3, struct.pack("<IIi", self._t(), axis, fixed(value)))
        self.frame()

    def frame(self) -> None:
        self.c.send(self.id, 4)

    def flush(self) -> None:
        self.c.roundtrip()


class VirtualKeyboard:
    """``zwp_virtual_keyboard_v1`` with a US xkb keymap (from ``xkbcli compile-keymap``). Keys are evdev codes.

    Modifier state is sent explicitly after every modifier change (the protocol leaves it to the client)."""

    MANAGER = "zwp_virtual_keyboard_manager_v1"
    MOD_MASKS = {42: 1, 54: 1, 29: 4, 97: 4, 56: 8, 100: 8, 125: 64, 126: 64}  # shift, ctrl, alt, super

    def __init__(self, client: WaylandClient, keymap: bytes) -> None:
        import array
        import socket as _socket

        self.c = client
        if not client.registry_id:
            client.get_registry()
        seat = client.bind("wl_seat", 1)
        mgr = client.bind(self.MANAGER, 1)
        self.id = client.new_id()
        client.send(mgr, 0, struct.pack("<II", seat, self.id))  # create_virtual_keyboard(seat, id)
        data = keymap.rstrip(b"\0") + b"\0"
        fd = os.memfd_create("popoff-keymap", 0)
        try:
            os.write(fd, data)
            # keymap(format=XKB_V1, fd, size): the fd travels as ancillary data with the message
            payload = struct.pack("<II", 1, len(data))
            size = 8 + len(payload)
            msg = struct.pack("<II", self.id, (size << 16) | 0) + payload
            client.sock.sendmsg([msg], [(_socket.SOL_SOCKET, _socket.SCM_RIGHTS, array.array("i", [fd]))])
        finally:
            os.close(fd)
        self._mods = 0
        self._held: set[int] = set()
        client.roundtrip()

    def key(self, code: int, pressed: bool) -> None:
        t = int(os.times().elapsed * 1000) & 0xFFFFFFFF
        self.c.send(self.id, 1, struct.pack("<III", t, code, 1 if pressed else 0))
        if pressed:
            self._held.add(code)
        else:
            self._held.discard(code)
        if code in self.MOD_MASKS:
            mods = 0
            for k in self._held:
                mods |= self.MOD_MASKS.get(k, 0)
            self._mods = mods
            self.c.send(self.id, 2, struct.pack("<IIII", mods, 0, 0, 0))

    def flush(self) -> None:
        self.c.roundtrip()


def read_string(body: bytes, off: int) -> tuple[str, int]:
    """A wire ``string`` argument at ``off``: (value, offset after it)."""
    n = struct.unpack_from("<I", body, off)[0]
    raw = body[off + 4:off + 4 + max(0, n - 1)]
    return raw.decode(errors="replace"), off + 4 + ((n + 3) & ~3)


def us_keymap() -> bytes:
    import subprocess

    r = subprocess.run(["xkbcli", "compile-keymap", "--layout", "us"], capture_output=True, timeout=5, check=True)
    return r.stdout
