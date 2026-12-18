"""Host-binding invariants of the input backends, takeover detection, and Tier 0 isolation."""
import io
import struct
import subprocess
import time

import pytest

from popoff.actuate import keys as K
from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.uinput import UinputBackend, UinputRefused, encode_event
from popoff.actuate.backends.virtual import RecordingBackend, VirtualBackend, VirtualRefused
from popoff.actuate.takeover import TakeoverWatch
from popoff.core.epoch import EpochClock
from popoff.core.session import Session
from popoff.core.types import GPoint
from popoff.tier0.router import _URL, Tier0Router

from .conftest import FakeHypr

NESTED = Session({"XDG_RUNTIME_DIR": "/tmp/pp-test", "HYPRLAND_INSTANCE_SIGNATURE": "nested"}, False, "nested")


def test_uinput_refuses_without_live_host_flag() -> None:
    with pytest.raises(UinputRefused):
        UinputBackend(Session.host(), None, live_host=False)  # type: ignore[arg-type]


def test_uinput_refuses_nested_session_even_with_flag() -> None:
    with pytest.raises(UinputRefused, match="not the host"):
        UinputBackend(NESTED, None, live_host=True)  # type: ignore[arg-type]


def test_virtual_backend_refuses_host() -> None:
    with pytest.raises(VirtualRefused):
        VirtualBackend(Session.host(), None)  # type: ignore[arg-type]


def test_uinput_all_keys_up_releases_every_modifier_and_button(hypr: FakeHypr) -> None:
    buf = io.BytesIO()
    b = UinputBackend(NESTED, hypr, fobj=buf)  # type: ignore[arg-type]
    a = Actuator(b, hypr, lambda: hypr.layout, EpochClock())  # type: ignore[arg-type]
    a.all_keys_up()
    data = buf.getvalue()
    evs = [struct.unpack_from("llHHi", data, i) for i in range(0, len(data), 24)]
    released = {code for _s, _us, typ, code, val in evs if typ == 1 and val == 0}
    assert set(K.MODIFIER_CODES) | set(K.BUTTONS.values()) <= released


def test_encode_event_layout() -> None:
    raw = encode_event(1, 30, 1, now=12.5)
    assert len(raw) == 24 and struct.unpack("llHHi", raw) == (12, 500000, 1, 30, 1)


def _watch(hypr: FakeHypr) -> tuple[TakeoverWatch, Actuator, list[str]]:
    fired: list[str] = []
    a = Actuator(RecordingBackend(hypr), hypr, lambda: hypr.layout, EpochClock())  # type: ignore[arg-type]
    return TakeoverWatch(hypr, a, fired.append, poll_ms=2, enable_evdev=False), a, fired  # type: ignore[arg-type]


def test_takeover_arm_rebaselines_to_live_cursor(hypr: FakeHypr) -> None:
    w, a, fired = _watch(hypr)
    a.last_commanded = GPoint(5300, 800)  # where PopOff left the cursor last step
    hypr.human_moves_to(GPoint(200, 900))  # the human moved it while PopOff was idle: legitimate
    w.arm()
    time.sleep(0.05)
    w.close()
    assert fired == []


def test_takeover_fires_on_divergence_while_armed(hypr: FakeHypr) -> None:
    w, a, fired = _watch(hypr)
    w.arm()
    hypr.human_moves_to(GPoint(hypr.cursor().x + 50, hypr.cursor().y))
    t = time.monotonic()
    while not fired and time.monotonic() - t < 1:
        time.sleep(0.002)
    w.close()
    assert fired and "cursor moved" in fired[0]


@pytest.mark.parametrize("text,url", [
    ("open meeting-notes.md", None), ("open roadmap.pptx", None), ("open the invoice.pdf", None),
    ("open github.com", "github.com"), ("go to https://x.com/a", "https://x.com/a"),
    ("visit www.bbc.co.uk/news", "www.bbc.co.uk/news"),
])
def test_tier0_url_needs_a_web_tld(text: str, url: str | None) -> None:
    m = _URL.search(text)
    assert (m.group(1) if m else None) == url


def test_tier0_external_handlers_refused_in_nested_session(monkeypatch: pytest.MonkeyPatch) -> None:
    spawned: list = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: spawned.append(a))
    r = Tier0Router(NESTED, None)  # type: ignore[arg-type]
    for text in ("open github.com", "set volume to 30", "mute"):
        fp = r.match(text, 0)
        assert fp is not None
        res = r.run(fp)
        assert not res.ok and "escape the isolated session" in res.detail
    assert spawned == []
