import pytest

from popoff.actuate import keys as K
from popoff.actuate.actuator import Actuator, GuardFailed, Paused
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.core.epoch import EpochClock, StaleEpoch
from popoff.core.types import Click, GPoint, GRect, Key
from popoff.hypr.geometry import IllegalPoint

from .conftest import WIN, FakeHypr


def make(hypr: FakeHypr, backend: RecordingBackend | None = None) -> tuple[Actuator, RecordingBackend, EpochClock]:
    b = backend or RecordingBackend(hypr)  # type: ignore[arg-type]
    ep = EpochClock()
    return Actuator(b, hypr, lambda: hypr.layout, ep), b, ep  # type: ignore[arg-type]


def presses(b: RecordingBackend) -> list[tuple]:
    return [e for e in b.log if e[0] in ("button", "key")]


def test_click_inside_window_emits_down_up(hypr: FakeHypr) -> None:
    a, b, ep = make(hypr)
    a.click(Click(GPoint(5300, 800), ep.current, target_client=WIN.address, target_rect=WIN.rect))
    assert presses(b) == [("button", K.BUTTONS["left"], True), ("button", K.BUTTONS["left"], False)]
    assert not a.pressed


def test_dead_zone_click_refused_before_any_motion(hypr: FakeHypr) -> None:
    a, b, ep = make(hypr)
    with pytest.raises(IllegalPoint):
        a.click(Click(GPoint(100, 100), ep.current))
    assert b.log == []


def test_readback_mismatch_never_presses(hypr: FakeHypr, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b, ep = make(hypr)
    monkeypatch.setattr(hypr.layout.__class__, "require_legal", lambda self, p: None)  # bypass the layout guard
    with pytest.raises(GuardFailed, match="read-back"):
        a.click(Click(GPoint(100, 100), ep.current))  # compositor clamps the move -> read-back differs
    assert presses(b) == []


def test_moved_target_window_refused(hypr: FakeHypr) -> None:
    a, b, ep = make(hypr)
    with pytest.raises(GuardFailed, match="moved"):
        a.click(Click(GPoint(5300, 800), ep.current, target_client=WIN.address, target_rect=GRect(0, 600, 10, 10)))
    assert b.log == []


class BargeInBackend(RecordingBackend):
    """Simulates a cancel landing while a chord is half-pressed (after the first modifier goes down)."""

    def __init__(self, hypr: FakeHypr, ep_ref: list) -> None:
        super().__init__(hypr)  # type: ignore[arg-type]
        self.ep_ref = ep_ref

    def key(self, code: int, down: bool) -> None:
        super().key(code, down)
        if down and len([e for e in self.log if e[0] == "key" and e[2]]) == 1:
            self.ep_ref[0].bump("barge-in")


def test_cancel_mid_chord_releases_everything(hypr: FakeHypr) -> None:
    ref: list = []
    b = BargeInBackend(hypr, ref)
    a, _, ep = make(hypr, b)
    ref.append(ep)
    with pytest.raises(StaleEpoch):
        a.key(Key(("ctrl", "shift", "v"), ep.current))
    downs = [e[1] for e in b.log if e[0] == "key" and e[2]]
    ups = [e[1] for e in b.log if e[0] == "key" and not e[2]]
    assert downs == [K.code("ctrl")]  # shift and v were never pressed after the cancel
    assert sorted(ups) == sorted(downs)
    assert not a.pressed


def test_paused_emits_nothing(hypr: FakeHypr) -> None:
    a, b, ep = make(hypr)
    a.pause()
    with pytest.raises(Paused):
        a.click(Click(GPoint(5300, 800), ep.current))
    with pytest.raises(Paused):
        a.key(Key(("ctrl", "a"), ep.current))
    assert presses(b) == [] and not [e for e in b.log if e[0] == "move"]
