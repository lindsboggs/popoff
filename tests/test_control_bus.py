"""Control socket (real Unix socket in a temp dir) and cross-thread event delivery to subscribers."""
import asyncio
import json
import os
import stat
import threading
from pathlib import Path

import pytest

from popoff.core.bus import EventBus
from popoff.core.control import AlreadyRunning, ControlServer, control_dir, send


class Eng:
    def __init__(self) -> None:
        self.bus = EventBus()
        self.state = "idle"
        self.cancels = 0

    def cancel(self, reason: str = "") -> int:
        self.cancels += 1
        return self.cancels

    def panic(self) -> int:
        return self.cancel()

    def pause(self, reason: str = "") -> None:
        self.state = "paused_by_human"

    def resume(self) -> None:
        self.state = "idle"

    def set_state(self, s: str) -> None:
        self.state = s


@pytest.fixture
def rt(tmp_path: Path) -> Path:
    d = tmp_path / "rt"
    d.mkdir()
    return d


def test_permissions_lock_and_stale_socket(rt: Path) -> None:
    async def go() -> None:
        cd = control_dir(rt)
        cd.mkdir(parents=True)
        (cd / "control.sock").write_text("stale")  # left behind by a crashed engine
        srv = ControlServer(Eng(), rt)
        await srv.start()
        assert stat.S_IMODE(os.stat(cd).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(cd / "control.sock").st_mode) == 0o600
        with pytest.raises(AlreadyRunning):
            await ControlServer(Eng(), rt).start()
        assert (await send(rt, "cancel"))["epoch"] == 1
        await srv.close()
    asyncio.run(go())


def test_subscribe_receives_events_published_from_other_threads(rt: Path) -> None:
    async def go() -> list[dict]:
        eng = Eng()
        srv = ControlServer(eng, rt)
        await srv.start()
        r, w = await asyncio.open_unix_connection(str(control_dir(rt) / "control.sock"))
        w.write(b'{"cmd": "subscribe"}\n')
        await w.drain()
        hello = json.loads(await r.readline())
        assert hello["ok"]
        # the takeover watcher and to_thread workers publish from non-loop threads
        threading.Thread(target=lambda: eng.bus.emit("takeover", reason="cursor moved")).start()
        line = await asyncio.wait_for(r.readline(), 1.0)
        await asyncio.wait_for(srv.close(), 2.0)  # must not hang with a subscriber still attached
        w.close()
        return [json.loads(line)]
    got = asyncio.run(go())
    assert got[0]["kind"] == "takeover"


def test_cross_thread_publish_wakes_an_idle_subscriber_promptly() -> None:
    async def go() -> float:
        bus = EventBus()
        q = bus.subscribe()
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        threading.Timer(0.05, lambda: bus.emit("takeover", reason="x")).start()
        await asyncio.wait_for(q.get(), 3.0)  # nothing else wakes this loop
        return loop.time() - t0
    assert asyncio.run(go()) < 1.0
