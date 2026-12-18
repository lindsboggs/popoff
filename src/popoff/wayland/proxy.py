"""Wayland socket proxy that clamps a client's ``wl_registry.bind`` version for chosen interfaces.

Why: Hyprland 0.56.2 has no headless-only mode (``HYPRLAND_HEADLESS_ONLY`` landed later upstream), so the isolated
bench session runs Hyprland *nested* in a private headless Sway. Aquamarine binds ``xdg_wm_base`` v6 but Sway 1.12
offers v5 (fatal protocol error). v6 adds no requests over v5, so rewriting that one bind version is safe.
File descriptors (SCM_RIGHTS) pass through untouched; fds are only ever sent along with payload bytes.
"""
from __future__ import annotations

import array
import os
import socket
import struct
import threading

MAXFD = 28


def _recv(sock: socket.socket) -> tuple[bytes, list[int]]:
    fds = array.array("i")
    data, anc, _flags, _ = sock.recvmsg(65536, socket.CMSG_LEN(MAXFD * fds.itemsize))
    for level, typ, cdata in anc:
        if level == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
            fds.frombytes(cdata[: len(cdata) - (len(cdata) % fds.itemsize)])
    return data, list(fds)


def _send(sock: socket.socket, data: bytes, fds: list[int]) -> None:
    if fds:
        sock.sendmsg([data], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))])
        for fd in fds:
            os.close(fd)
    else:
        sock.sendall(data)


def _shutdown(*socks: socket.socket) -> None:
    for s in socks:
        try:
            s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def rewrite_binds(buf: bytearray, registries: set[int], caps: dict[str, int]) -> bytes:
    """Consume complete messages from ``buf``; return them with bind versions clamped. Pure (unit-tested)."""
    out = bytearray()
    while len(buf) >= 8:
        obj, op_size = struct.unpack_from("<II", buf, 0)
        size, op = op_size >> 16, op_size & 0xFFFF
        if size < 8 or len(buf) < size:
            break
        msg = bytearray(buf[:size])
        del buf[:size]
        if obj == 1 and op == 1:  # wl_display.get_registry(new_id)
            registries.add(struct.unpack_from("<I", msg, 8)[0])
        elif obj in registries and op == 0:  # wl_registry.bind(name, interface, version, new_id)
            slen = struct.unpack_from("<I", msg, 12)[0]
            iface = bytes(msg[16:16 + slen - 1]).decode(errors="replace")
            voff = 16 + ((slen + 3) & ~3)
            ver = struct.unpack_from("<I", msg, voff)[0]
            if iface in caps and ver > caps[iface]:
                struct.pack_into("<I", msg, voff, caps[iface])
        out += msg
    return bytes(out)


class BindClampProxy:
    def __init__(self, upstream: str, listen: str, caps: dict[str, int] | None = None) -> None:
        self.upstream = upstream
        self.listen = listen
        self.caps = caps or {"xdg_wm_base": 5}
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(listen)
        self._srv.listen(16)
        self._stop = False
        threading.Thread(target=self._accept, name="wl-proxy", daemon=True).start()

    def _accept(self) -> None:
        while not self._stop:
            try:
                c, _ = self._srv.accept()
            except OSError:
                return
            u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                u.connect(self.upstream)
            except OSError:
                c.close()
                continue
            threading.Thread(target=self._c2s, args=(c, u), daemon=True).start()
            threading.Thread(target=self._s2c, args=(u, c), daemon=True).start()

    def _c2s(self, src: socket.socket, dst: socket.socket) -> None:
        registries: set[int] = set()
        buf = bytearray()
        pending: list[int] = []
        try:
            while True:
                data, fds = _recv(src)
                if not data and not fds:
                    break
                buf += data
                pending += fds
                out = rewrite_binds(buf, registries, self.caps)
                if out:  # fds must ride with payload bytes (Linux drops SCM_RIGHTS on empty sends)
                    _send(dst, out, pending)
                    pending = []
        except OSError:
            pass
        finally:
            _shutdown(src, dst)

    def _s2c(self, src: socket.socket, dst: socket.socket) -> None:
        try:
            while True:
                data, fds = _recv(src)
                if not data and not fds:
                    break
                _send(dst, data, fds)
        except OSError:
            pass
        finally:
            _shutdown(src, dst)

    def close(self) -> None:
        self._stop = True
        try:
            self._srv.close()
        except OSError:
            pass
