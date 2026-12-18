"""Control socket: ``$XDG_RUNTIME_DIR/popoff/control.sock`` (dir 0700, socket 0600, single-instance flock).

JSON lines. Requests: ``{"cmd": "status"|"cancel"|"panic"|"pause"|"resume"|"toggle"|"subscribe"}``, plus any
``commands`` the owner registers (the Slice 2 daemon adds ``mute|unmute|stop|quit`` and overrides ``toggle`` /
``status``). ``subscribe`` turns the connection into an event stream (one ``EngineEvent`` JSON per line) — this is
how the GTK4 HUD child process follows the engine. A subscriber may still *write* lines on that connection:
``{"cmd": "hud_ack", ...}`` lines go to ``on_ack`` (the screenshot-suppression handshake); anything else is ignored.
The Hyprland hotkey is just ``popoff ctl toggle``.
"""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

Command = Callable[[], Awaitable[dict[str, Any]]]


class Controllable(Protocol):
    state: str
    bus: Any

    def cancel(self, reason: str = ...) -> int: ...
    def panic(self) -> int: ...
    def pause(self, reason: str = ...) -> None: ...
    def resume(self) -> None: ...
    def set_state(self, s: Any) -> None: ...


class AlreadyRunning(RuntimeError):
    pass


def control_dir(runtime_dir: Path) -> Path:
    return runtime_dir / "popoff"


class ControlServer:
    def __init__(self, engine: Controllable, runtime_dir: Path, commands: dict[str, Command] | None = None,
                 on_ack: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.engine = engine
        self.commands = commands or {}
        self.on_ack = on_ack
        self.dir = control_dir(runtime_dir)
        self.sock_path = self.dir / "control.sock"
        self._lock_fd: int | None = None
        self._server: asyncio.base_events.Server | None = None
        self._conns: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        fd = os.open(self.dir / "control.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise AlreadyRunning(f"another PopOff engine holds {self.dir / 'control.lock'}") from None
        self._lock_fd = fd
        # we hold the lock, so any existing socket file is stale
        with contextlib.suppress(FileNotFoundError):
            self.sock_path.unlink()
        old = os.umask(0o177)
        try:
            self._server = await asyncio.start_unix_server(self._handle, path=str(self.sock_path))
        finally:
            os.umask(old)
        os.chmod(self.sock_path, 0o600)

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            # subscribe handlers block forever on their queue; since 3.12 wait_closed() waits for every
            # connection, so cancel the handlers or shutdown hangs while a HUD is attached
            for t in list(self._conns):
                t.cancel()
            await asyncio.gather(*self._conns, return_exceptions=True)
            await self._server.wait_closed()
        with contextlib.suppress(FileNotFoundError):
            self.sock_path.unlink()
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def handle_cmd(self, cmd: str) -> dict[str, Any]:
        e = self.engine
        if cmd == "status":
            return {"ok": True, "state": e.state}
        if cmd == "cancel":
            return {"ok": True, "epoch": e.cancel("control: cancel")}
        if cmd == "panic":
            return {"ok": True, "epoch": e.panic()}
        if cmd == "pause":
            e.pause("control: pause")
            return {"ok": True, "state": e.state}
        if cmd == "resume":
            e.resume()
            return {"ok": True, "state": e.state}
        if cmd == "toggle":  # Slice 2 wires this to the voice session; Slice 1 only flips the HUD state
            if e.state in ("idle", "muted"):
                e.set_state("listening" if e.state == "muted" else "muted")
            elif e.state == "listening":
                e.set_state("muted")
            else:
                e.cancel("control: toggle")
                e.set_state("muted")
            return {"ok": True, "state": e.state}
        return {"ok": False, "error": f"unknown cmd {cmd!r}"}

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._conns.add(task)
        try:
            while line := await reader.readline():
                try:
                    req = json.loads(line)
                    cmd = str(req.get("cmd", ""))
                except (json.JSONDecodeError, AttributeError):
                    writer.write(b'{"ok": false, "error": "bad json"}\n')
                    await writer.drain()
                    continue
                if cmd == "subscribe":
                    await self._stream(reader, writer)
                    return
                if cmd in self.commands:
                    try:
                        resp = await self.commands[cmd]()
                    except Exception as e:  # noqa: BLE001 - a failing command must not kill the server
                        resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                else:
                    resp = self.handle_cmd(cmd)
                writer.write(json.dumps(resp).encode() + b"\n")
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            if task is not None:
                self._conns.discard(task)


    async def _stream(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        q = self.engine.bus.subscribe()
        acks = asyncio.get_running_loop().create_task(self._acks(reader))
        try:
            writer.write(json.dumps({"ok": True, "state": self.engine.state}).encode() + b"\n")
            await writer.drain()
            while True:
                get = asyncio.ensure_future(q.get())
                done, _ = await asyncio.wait({get, acks}, return_when=asyncio.FIRST_COMPLETED)
                if get not in done:  # the subscriber hung up
                    get.cancel()
                    return
                writer.write(json.dumps(get.result().to_json()).encode() + b"\n")
                await writer.drain()
        finally:
            acks.cancel()
            self.engine.bus.unsubscribe(q)

    async def _acks(self, reader: asyncio.StreamReader) -> None:
        while line := await reader.readline():
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and msg.get("cmd") == "hud_ack" and self.on_ack is not None:
                try:
                    self.on_ack(msg)
                except Exception:  # noqa: BLE001
                    pass


async def send(runtime_dir: Path, cmd: str, timeout: float = 2.0) -> dict[str, Any]:
    r, w = await asyncio.wait_for(asyncio.open_unix_connection(str(control_dir(runtime_dir) / "control.sock")), timeout)
    w.write(json.dumps({"cmd": cmd}).encode() + b"\n")
    await w.drain()
    line = await asyncio.wait_for(r.readline(), timeout)
    w.close()
    return json.loads(line)
