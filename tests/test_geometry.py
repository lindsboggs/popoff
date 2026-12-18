from popoff.core.types import GPoint, GRect
from popoff.hypr.geometry import Layout


def test_rotated_monitors_swap_to_portrait(layout: Layout) -> None:
    dp1 = next(m for m in layout.monitors if m.name == "DP-1")
    assert dp1.rect == GRect(6560, 0, 1440, 2560)
    assert layout.bounds == GRect(0, 0, 8000, 2560)


def test_l_shape_dead_zones_are_illegal(layout: Layout) -> None:
    assert not layout.is_legal(GPoint(100, 100))  # above DP-3: Hyprland would silently clamp a move here
    assert not layout.is_legal(GPoint(3000, 2300))  # below DP-3
    assert layout.is_legal(GPoint(7000, 2500))  # bottom of portrait DP-1
    assert layout.dead_area() == 8000 * 2560 - (5120 * 1440 + 2 * 1440 * 2560)


def test_crop_never_straddles_monitors(layout: Layout) -> None:
    r = GRect(5000, 500, 400, 400)  # mostly on DP-2, partly over DP-3 and the dead zone above it
    assert layout.clamp_to_monitor(r) == GRect(5120, 500, 280, 400)
