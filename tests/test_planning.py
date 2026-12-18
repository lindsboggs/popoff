"""Tier 1 planning rules, candidate post-processing, wire proxy, and bench scoring."""
import struct
from types import SimpleNamespace

from popoff.a11y.reader import _drop_wrapper_cells, pick_action, prune
from popoff.bench.bakeoff import Budget, BudgetExceeded, Row, _score_vision
from popoff.bench.report import pct
from popoff.bench.tasks import VisionTask
from popoff.core.engine import DesktopEngine
from popoff.core.types import Activate, Candidate, Click, Frame, GRect
from popoff.wayland.proxy import rewrite_binds

from .conftest import WIN


def cand(i: int, role: str, name: str, actions: tuple = (), ctx: str = "") -> Candidate:
    return Candidate(i, role, name, GRect(5200, 100 + 30 * i, 80, 20), actions=actions, context=ctx)


def plan(c: Candidate, geom_ok: bool = True):  # noqa: ANN201
    return DesktopEngine.plan_for(SimpleNamespace(prefer_semantic=True), c, WIN, 3, geom_ok)  # type: ignore[arg-type]


def test_text_fields_get_a_real_pointer_click_never_an_atspi_focus_hook() -> None:
    c = cand(0, "text", "Email", ("activate",))
    a = plan(c)
    assert isinstance(a, Click) and a.point == c.rect.center and a.button == "left" and a.count == 1
    assert not isinstance(a, Activate)


def test_buttons_with_atspi_actions_still_get_a_real_pointer_click() -> None:
    # AT-SPI is a read-only map: an advertised "click" action is never invoked as a widget hook
    c = cand(1, "button", "Add contact", ("click",))
    a = plan(c)
    assert isinstance(a, Click) and a.point == c.rect.center
    assert a.target_client == WIN.address and a.target_rect == WIN.rect


def test_untrusted_geometry_escalates_to_vision() -> None:
    assert plan(cand(1, "button", "Add contact", ("click",)), geom_ok=False) is None
    assert plan(cand(2, "combo box", "Group"), geom_ok=False) is None
    assert isinstance(plan(cand(2, "combo box", "Group"), geom_ok=True), Click)


def test_missing_or_off_window_candidate_geometry_escalates_to_vision() -> None:
    zero = Candidate(3, "button", "OK", GRect(5200, 100, 0, 0), actions=("click",))
    off = Candidate(4, "button", "OK", GRect(WIN.rect.x2 + 500, WIN.rect.y, 80, 20), actions=("click",))
    assert plan(zero) is None
    assert plan(off) is None
    # ... unless the off-window rect sits inside the observed popup the click guard allows
    pb = GRect(off.rect.x - 10, off.rect.y - 10, 200, 100)
    a = DesktopEngine.plan_for(SimpleNamespace(), off, WIN, 3, True, popup_bounds=pb)  # type: ignore[arg-type]
    assert isinstance(a, Click) and a.popup_bounds == pb


def test_pick_action_prefers_activating_names() -> None:
    assert pick_action(["showContextMenu", "press"]) == 1
    assert pick_action(["showContextMenu"]) is None


def test_wrapper_cell_dropped_and_ids_dense() -> None:
    cs = [cand(0, "table cell", "Open"), cand(1, "link", "Open", ctx="a.pdf"), cand(2, "table cell", "a.pdf")]
    refs = {0: "n0", 1: "n1", 2: "n2"}
    out, new_refs = _drop_wrapper_cells(cs, refs, {0: [1]})
    assert [(c.id, c.role, c.name) for c in out] == [(0, "link", "Open"), (1, "table cell", "a.pdf")]
    assert new_refs == {0: "n1", 1: "n2"}


def test_prune_uses_row_context() -> None:
    cs = [cand(i, "link", "Open", ctx=f"file-{i}.txt") for i in range(200)]
    kept = prune(cs, "open file-187.txt", cap=10)
    assert 187 in {c.id for c in kept}


def _bind(registry: int, iface: str, version: int) -> bytes:
    s = iface.encode() + b"\0"
    pad = s + b"\0" * ((4 - len(s) % 4) % 4)
    body = struct.pack("<II", 7, len(s)) + pad + struct.pack("<II", version, 9)
    return struct.pack("<II", registry, ((8 + len(body)) << 16) | 0) + body


def test_proxy_clamps_only_capped_interfaces() -> None:
    get_reg = struct.pack("<III", 1, (12 << 16) | 1, 2)
    buf = bytearray(get_reg + _bind(2, "xdg_wm_base", 6) + _bind(2, "wl_compositor", 6))
    out = rewrite_binds(buf, set(), {"xdg_wm_base": 5})
    msgs = out[12:]
    first = _bind(2, "xdg_wm_base", 6)
    assert struct.unpack_from("<I", msgs, len(first) - 8)[0] == 5
    assert struct.unpack_from("<I", msgs, len(msgs) - 8)[0] == 6
    assert buf == bytearray()


def test_vision_hit_is_center_inside_ground_truth() -> None:
    snap = SimpleNamespace(extra={"canvas_tools": {"tool-x": [100, 100, 50, 50]}},
                           frame=Frame(b"", GRect(0, 0, 10, 10), 10, 10), candidates=[])
    t = VisionTask("t", "s", "x", tool="tool-x")
    hit = Row("A", "grounder", "m", "t", "s", 0, False)
    _score_vision(t, snap, hit, True, GRect(120, 110, 20, 20))  # type: ignore[arg-type]
    miss = Row("A", "grounder", "m", "t", "s", 0, False)
    _score_vision(t, snap, miss, True, GRect(140, 110, 40, 20))  # type: ignore[arg-type]
    assert hit.correct and not miss.correct


def test_budget_refuses_a_call_that_could_cross_the_cap() -> None:
    b = Budget(5.0, spent=4.99)
    try:
        b.reserve(0.02)
    except BudgetExceeded:
        return
    raise AssertionError("budget let a call cross the cap")


def test_p95_is_nearest_rank() -> None:
    assert pct(list(range(1, 101)), 95) == 95 and pct([5.0], 95) == 5.0
