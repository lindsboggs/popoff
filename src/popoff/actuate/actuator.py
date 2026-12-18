"""The only code that emits input. Invariants enforced here (not by callers):

1. Epoch: every primitive re-checks ``action.epoch == current`` right before emitting; a cancel makes the rest of
   an in-flight action a no-op.
2. Geometry: a pointer target must lie on a monitor (L-shape dead zones refused) and inside its target window,
   whose address+rect must still match the observation the action was planned on.
3. Read-back: after ``cursor.move`` the cursor must actually be at the target (Hyprland silently *clamps* moves
   into dead zones); otherwise nothing is pressed.
4. ``all_keys_up()``: tracked keys/buttons plus every modifier and mouse button are released on cancel, error,
   takeover, SIGTERM/SIGINT and exit. Chords only happen inside ``held()``.
5. Paused (human took over): nothing is emitted, and the pointer is never moved, until ``resume()``.
"""
from __future__ import annotations

import atexit
import contextlib
import math
import signal
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from ..core.epoch import EpochClock
from ..core.types import Click, Drag, GPoint, GRect, Hover, Key, Scroll, TypeText
from ..hypr.geometry import Layout
from ..hypr.ipc import HyprIPC
from . import keys as K
from .backends.base import InputBackend
from .clipboard import Clipboard

TERMINAL_CLASSES = ("foot", "kitty", "alacritty", "ghostty", "wezterm", "org.wezfurlong.wezterm", "xterm",
                    "com.mitchellh.ghostty")
TYPE_KEYS_MAX = 32

# Physical "Action speed" setting: pointer / click / drag / typing cadence, decoupled from model speed.
# ``balanced`` is the default timing; ``deliberate`` lets the user watch each move land (a short dwell on the
# target before pressing, slower drags and typing); ``fast`` trims every gap that is safe to trim (a double-click gap
# stays far under any toolkit's double-click threshold, so it still reads as one double-click).
SPEED_PROFILES: dict[str, dict[str, float]] = {
    "deliberate": {"drag_step_s": 0.03, "double_click_gap_s": 0.06, "key_repeat_gap_s": 0.04,
                   "type_char_gap_s": 0.025, "pre_press_s": 0.12, "drag_steps_scale": 1.5},
    "balanced": {"drag_step_s": 0.012, "double_click_gap_s": 0.035, "key_repeat_gap_s": 0.012,
                 "type_char_gap_s": 0.0, "pre_press_s": 0.0, "drag_steps_scale": 1.0},
    "fast": {"drag_step_s": 0.004, "double_click_gap_s": 0.025, "key_repeat_gap_s": 0.004,
             "type_char_gap_s": 0.0, "pre_press_s": 0.0, "drag_steps_scale": 0.5},
}


class Paused(RuntimeError):
    pass


class GuardFailed(RuntimeError):
    pass


@dataclass(frozen=True)
class DragAction(Drag):
    """Drag with optional held modifiers (``shift``, ``ctrl``, ``alt``, ``super``)."""

    modifiers: tuple[str, ...] = ()


@dataclass(frozen=True)
class DragPath(DragAction):
    """Multi-point drag: press ``button`` at ``start``, sweep smoothly across ``waypoints`` to ``end``, and release."""

    waypoints: tuple[GPoint, ...] = ()


class Actuator:
    def __init__(self, backend: InputBackend, ipc: HyprIPC | None, layout_fn: Callable[[], Layout],
                 epoch: EpochClock, clipboard: Clipboard | None = None, readback: bool = True,
                 drag_step_s: float = 0.012, double_click_gap_s: float = 0.035, key_repeat_gap_s: float = 0.012,
                 hold_slice_s: float = 0.02) -> None:
        self.backend = backend
        self.ipc = ipc
        self.layout_fn = layout_fn
        self.epoch = epoch
        self.clipboard = clipboard
        self.readback = readback
        self.drag_step_s = drag_step_s
        self.double_click_gap_s = double_click_gap_s
        self.key_repeat_gap_s = key_repeat_gap_s
        self.hold_slice_s = hold_slice_s
        self.type_char_gap_s = 0.0  # pause between typed characters (key-tap path only)
        self.pre_press_s = 0.0  # dwell on the target after the move, before the press (cancellable)
        self.drag_steps_scale = 1.0  # interpolation points of a drag, relative to what the engine asked for
        self.speed = "balanced"
        self.pressed: set[int] = set()
        self.paused = False
        self._lock = threading.RLock()
        self.last_commanded: GPoint | None = None
        self.last_emit_t = 0.0
        self.moving = False
        self._dragging = False
        self.unconditional_release = backend.name == "uinput"  # kernel drops releases of keys that aren't down

    def set_speed(self, mode: str) -> str:
        """Apply an Action speed profile (``deliberate`` / ``balanced`` / ``fast``). Returns the mode applied."""
        prof = SPEED_PROFILES.get(mode)
        if prof is None:
            raise ValueError(f"unknown action speed {mode!r}")
        with self._lock:
            for k, v in prof.items():
                setattr(self, k, v)
            self.speed = mode
        return mode

    # ── safety ──
    def install_safety(self) -> None:
        atexit.register(self.all_keys_up)
        for sig in (signal.SIGTERM, signal.SIGINT):
            prev = signal.getsignal(sig)

            def handler(signum, frame, prev=prev):  # noqa: ANN001
                self.paused = True  # first, without the lock: a running key-hold / repeat loop exits within a slice
                self.all_keys_up()
                if callable(prev):
                    prev(signum, frame)
                else:
                    raise SystemExit(128 + signum)

            signal.signal(sig, handler)

    def _release_modifiers_locked(self) -> list[int]:
        """Release all currently pressed non-button keys (modifiers) so an abort Escape is always bare Escape,
        never Super+Escape / Alt+Escape / Shift+Escape."""
        released: list[int] = []
        non_buttons = sorted(c for c in self.pressed if c not in K.BUTTONS.values())
        if not non_buttons:
            return released
        for c in non_buttons:
            try:
                self.backend.key(c, False)
                released.append(c)
            except Exception:  # noqa: BLE001 - keep releasing the rest
                pass
            self.pressed.discard(c)
        try:
            self.backend.sync()
        except Exception:  # noqa: BLE001
            pass
        return released

    def _abort_drag_escape(self) -> list[int]:
        """Release held modifiers first, then send bare Escape while a drag button is still held so the app cancels
        the drag instead of dropping mid-path or firing a compositor/app modifier+Escape shortcut."""
        released_mods = self._release_modifiers_locked()
        esc = K.NAMED["esc"]
        try:
            self.backend.key(esc, True)
            self.backend.key(esc, False)
            self.backend.sync()
        except Exception:  # noqa: BLE001
            pass
        return released_mods

    def all_keys_up(self) -> list[int]:
        """Release everything. Returns the codes released (tests assert on it)."""
        with self._lock:
            released: list[int] = []
            if self._dragging and any(b in self.pressed for b in K.BUTTONS.values()):
                released.extend(self._abort_drag_escape())
            self._dragging = False
            codes = set(self.pressed)
            if self.unconditional_release:
                codes |= set(K.MODIFIER_CODES) | set(K.BUTTONS.values())
            for c in sorted(codes):
                try:
                    if c in K.BUTTONS.values():
                        self.backend.button(c, False)
                    else:
                        self.backend.key(c, False)
                    if c not in released:
                        released.append(c)
                except Exception:  # noqa: BLE001 - keep releasing the rest
                    pass
            self.pressed.clear()
            try:
                self.backend.sync()
            except Exception:  # noqa: BLE001
                pass
            return released

    def pause(self) -> None:
        # set before taking the lock: a key() hold/repeat loop holds it, and it re-checks ``paused`` every slice /
        # press, so it lets go within ~hold_slice_s instead of making the pause wait out the whole hold
        self.paused = True
        with self._lock:
            self.paused = True
            self.all_keys_up()

    def resume(self) -> None:
        self.paused = False

    def _gate(self, epoch: int) -> None:
        if self.paused:
            raise Paused("paused: human took over (resume required)")
        self.epoch.check(epoch)

    def _down(self, code: int, epoch: int, button: bool = False) -> None:
        self._gate(epoch)
        (self.backend.button if button else self.backend.key)(code, True)
        self.pressed.add(code)
        self.last_emit_t = time.monotonic()

    def _up(self, code: int, button: bool = False) -> None:
        # releases are never gated: a cancel must still be able to let go
        (self.backend.button if button else self.backend.key)(code, False)
        self.pressed.discard(code)
        self.last_emit_t = time.monotonic()

    @contextlib.contextmanager
    def held(self, codes: list[int], epoch: int) -> Iterator[None]:
        done: list[int] = []
        try:
            for c in codes:
                self._down(c, epoch)
                done.append(c)
            yield
        except BaseException:
            self.all_keys_up()
            raise
        finally:
            for c in reversed(done):
                if c in self.pressed:
                    self._up(c)

    # ── pointer ──
    def _guard_target(self, p: GPoint, target_client: str, target_rect: GRect | None,
                      popup_bounds: GRect | None = None) -> None:
        self.layout_fn().require_legal(p)
        if target_client and self.ipc is not None:
            live = {c.address: c for c in self.ipc.clients()}
            c = live.get(target_client)
            if c is None:
                self._guard_layer(p, target_client, target_rect)
                return
            if target_rect is not None and c.rect != target_rect:
                raise GuardFailed(f"target window moved/resized {target_rect.as_list()} -> {c.rect.as_list()}")
            if not c.rect.contains(p) and not (popup_bounds is not None and popup_bounds.contains(p)):
                raise GuardFailed(f"point ({p.x},{p.y}) is outside target window {c.rect.as_list()}")

    def _guard_layer(self, p: GPoint, address: str, target_rect: GRect | None) -> None:
        """The target is a layer surface (launcher, bar popup, notification): it must still be mapped at the rect it
        was observed at, and the point must lie inside it. Window targets never take this path."""
        layers_fn = getattr(self.ipc, "layers", None)
        layer = None
        if layers_fn is not None:
            try:
                layer = next((ly for ly in layers_fn() if ly.address == address), None)
            except Exception:  # noqa: BLE001 - can't verify the layer: refuse rather than click blind
                layer = None
        if layer is None:
            raise GuardFailed(f"target window {address} is gone")
        if target_rect is not None and layer.rect != target_rect:
            raise GuardFailed(f"target layer moved/resized {target_rect.as_list()} -> {layer.rect.as_list()}")
        if not layer.rect.contains(p):
            raise GuardFailed(f"point ({p.x},{p.y}) is outside target layer {layer.namespace} {layer.rect.as_list()}")

    def move_to(self, p: GPoint, epoch: int) -> None:
        self._gate(epoch)
        prev = self.last_commanded
        self.moving = True
        try:
            self.last_commanded = p
            self.backend.move(p)
            if self.readback and self.ipc is not None:
                got = self.ipc.cursor()
                if abs(got.x - p.x) > 1 or abs(got.y - p.y) > 1:
                    # Hyprland clamped or rejected the warp (e.g., L-shaped dead zone): track actual cursor
                    # position so TakeoverWatch does not compare it against the unreachable target and false-trip.
                    self.last_commanded = got
                    raise GuardFailed(f"cursor read-back ({got.x},{got.y}) != target ({p.x},{p.y}); not pressing")
        except BaseException:
            if self.last_commanded == p:
                self.last_commanded = prev
            raise
        finally:
            self.moving = False
            self.last_emit_t = time.monotonic()

    def hover(self, a: Hover) -> None:
        with self._lock:
            self._gate(a.epoch)
            self._guard_target(a.point, a.target_client, a.target_rect, a.popup_bounds)
            self.move_to(a.point, a.epoch)
            self.backend.sync()

    def click(self, a: Click) -> None:
        """Single / double / triple click, optionally with modifiers (Shift+click range select, Ctrl+click new tab)
        held around the presses. Modifier clicks always end in ``all_keys_up()`` so no modifier can stay latched."""
        with self._lock:
            self._gate(a.epoch)
            mods: list[int] = []
            for m in a.modifiers:
                canon = K.normalize_modifier(m)
                if canon is None:
                    raise GuardFailed(f"unknown click modifier {m!r}")
                c = K.CLICK_MODIFIERS[canon]
                if c not in mods:
                    mods.append(c)
            self._guard_target(a.point, a.target_client, a.target_rect, a.popup_bounds)
            self.move_to(a.point, a.epoch)
            if self.pre_press_s > 0:
                self.backend.sync()
                self._hold_for(self.pre_press_s, a.epoch)  # a barge-in / takeover during the dwell presses nothing
            code = K.BUTTONS[a.button]
            clicks = max(1, min(3, int(a.count)))
            try:
                with self.held(mods, a.epoch):
                    if mods:
                        self.backend.sync()
                    for i in range(clicks):
                        self._down(code, a.epoch, button=True)
                        self._up(code, button=True)
                        self.backend.sync()
                        if i + 1 < clicks and self.double_click_gap_s > 0:
                            time.sleep(self.double_click_gap_s)
            except BaseException:
                self.all_keys_up()
                raise
            finally:
                if mods:
                    self.all_keys_up()

    def _guard_points(self, points: Sequence[GPoint], target_client: str, target_rect: GRect | None,
                      popup_bounds: GRect | None = None) -> None:
        """Validate a sequence of points against layout and a single window/layer IPC check."""
        layout = self.layout_fn()
        for p in points:
            layout.require_legal(p)
        if not (target_client and self.ipc is not None):
            return
        live = {c.address: c for c in self.ipc.clients()}
        c = live.get(target_client)
        if c is None:
            for p in points:
                self._guard_layer(p, target_client, target_rect)
            return
        if target_rect is not None and c.rect != target_rect:
            raise GuardFailed(f"target window moved/resized {target_rect.as_list()} -> {c.rect.as_list()}")
        for p in points:
            if not c.rect.contains(p) and not (popup_bounds is not None and popup_bounds.contains(p)):
                raise GuardFailed(f"point ({p.x},{p.y}) is outside target window {c.rect.as_list()}")

    def _interpolate_drag_path(self, pts: Sequence[GPoint]) -> list[GPoint]:
        """Expand an ordered multi-point polyline ``pts`` into smooth per-segment move targets hitting every waypoint."""
        segs: list[tuple[GPoint, GPoint, int]] = []
        for p0, p1 in zip(pts, pts[1:]):
            if p0 == p1:
                continue
            dist = math.hypot(p1.x - p0.x, p1.y - p0.y)
            seg_steps = max(2, min(12, round(max(2.0, dist / 16.0) * self.drag_steps_scale)))
            segs.append((p0, p1, seg_steps))
        if not segs:
            return []
        max_total = max(len(segs), min(90, round(60 * self.drag_steps_scale)))
        total = sum(n for _, _, n in segs)
        if total > max_total:
            ratio = max_total / total
            segs = [(p0, p1, max(1, round(n * ratio))) for p0, p1, n in segs]
        out: list[GPoint] = []
        for p0, p1, n in segs:
            for k in range(1, n + 1):
                out.append(GPoint(
                    round(p0.x + (p1.x - p0.x) * k / n),
                    round(p0.y + (p1.y - p0.y) * k / n),
                ))
        return out

    def drag(self, a: Drag) -> None:
        with self._lock:
            self._gate(a.epoch)
            raw_mods = tuple(getattr(a, "modifiers", ()) or ())
            mods: list[int] = []
            for m in raw_mods:
                canon = K.normalize_modifier(m)
                if canon is None:
                    raise GuardFailed(f"unknown drag modifier {m!r}")
                c = K.CLICK_MODIFIERS[canon]
                if c not in mods:
                    mods.append(c)
            if a.button not in K.BUTTONS:
                raise GuardFailed(f"unknown drag button {a.button!r}")
            code = K.BUTTONS[a.button]
            raw_wps = tuple(getattr(a, "waypoints", ()) or ())
            if raw_wps:
                pts: list[GPoint] = list(raw_wps)
                if pts[0] != a.start:
                    pts.insert(0, a.start)
                if pts[-1] != a.end:
                    pts.append(a.end)
            else:
                pts = [a.start, a.end]
            same_end_client = a.end_client == a.target_client and a.end_rect == a.target_rect
            if len(pts) > 2:
                if same_end_client:
                    self._guard_points(pts, a.target_client, a.target_rect, a.popup_bounds)
                else:
                    self._guard_points(pts[:-1], a.target_client, a.target_rect, a.popup_bounds)
                    self._guard_target(a.end, a.end_client, a.end_rect, None)
            else:
                self._guard_target(a.start, a.target_client, a.target_rect, a.popup_bounds)
                self._guard_target(a.end, a.end_client, a.end_rect, a.popup_bounds if same_end_client else None)
            if len(set(pts)) < 2:
                raise GuardFailed(f"degenerate drag: start and end are the same point ({a.start.x},{a.start.y})")
            self.move_to(a.start, a.epoch)
            if self.pre_press_s > 0:
                self.backend.sync()
                self._hold_for(self.pre_press_s, a.epoch)
            try:
                with self.held(mods, a.epoch):
                    if mods:
                        self.backend.sync()
                    self._down(code, a.epoch, button=True)
                    self._dragging = True
                    self.backend.sync()
                    try:
                        if len(pts) > 2:
                            moves = self._interpolate_drag_path(pts)
                            if moves:
                                step_s = min(self.drag_step_s, 0.008) if self.drag_step_s > 0 else 0.0
                                if step_s > 0:
                                    time.sleep(step_s)
                                last_idx = len(moves) - 1
                                for idx, pt in enumerate(moves):
                                    if idx < last_idx and not self.layout_fn().is_legal(pt):
                                        continue
                                    self.move_to(pt, a.epoch)
                                    self.backend.sync()
                                    if step_s > 0:
                                        time.sleep(step_s)
                        elif a.start != a.end:
                            steps = max(1, min(45, round(max(1, min(30, int(a.steps))) * self.drag_steps_scale)))
                            if self.drag_step_s > 0:
                                time.sleep(self.drag_step_s)
                            for k in range(1, steps + 1):
                                pt = GPoint(
                                    round(a.start.x + (a.end.x - a.start.x) * k / steps),
                                    round(a.start.y + (a.end.y - a.start.y) * k / steps),
                                )
                                if k < steps and not self.layout_fn().is_legal(pt):
                                    continue
                                self.move_to(pt, a.epoch)
                                self.backend.sync()
                                if self.drag_step_s > 0:
                                    time.sleep(self.drag_step_s)
                    except BaseException:
                        if code in self.pressed:
                            self._abort_drag_escape()
                        self._dragging = False
                        self.all_keys_up()
                        raise
                    finally:
                        self._dragging = False
                        if code in self.pressed:
                            self._up(code, button=True)
                            self.backend.sync()
            except BaseException:
                self.all_keys_up()
                raise
            finally:
                if mods:
                    self.all_keys_up()

    def scroll(self, a: Scroll) -> None:
        with self._lock:
            self._gate(a.epoch)
            self.layout_fn().require_legal(a.point)
            self.move_to(a.point, a.epoch)
            self._gate(a.epoch)
            self.backend.wheel(a.dy, a.dx)
            self.backend.sync()

    # ── keyboard ──
    def _hold_for(self, seconds: float, epoch: int) -> None:
        """Sleep in short slices, re-checking epoch / pause so a barge-in cuts a key-hold short."""
        end = time.monotonic() + seconds
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(self.hold_slice_s, left))
            self._gate(epoch)

    def key(self, a: Key) -> None:
        """One chord, optionally repeated (``repeat`` presses, epoch/pause re-checked before every press) and/or held
        (``hold_ms`` on the final key, cancellable). Both are bounded by ``MAX_KEY_REPEAT`` / ``MAX_KEY_HOLD_MS``."""
        with self._lock:
            mods, last = K.chord_codes(a.chord)
            repeat = max(1, min(K.MAX_KEY_REPEAT, int(a.repeat)))
            hold_s = K.key_hold_ms(repeat, a.hold_ms) / 1000
            with self.held(mods, a.epoch):
                for i in range(repeat):
                    self._down(last, a.epoch)
                    try:
                        if hold_s > 0:
                            self.backend.sync()
                            self._hold_for(hold_s, a.epoch)
                    finally:
                        self._up(last)
                    if i + 1 < repeat:
                        self.backend.sync()
                        if self.key_repeat_gap_s > 0:
                            time.sleep(self.key_repeat_gap_s)
            self.backend.sync()

    def type_text(self, a: TypeText, active_class: str = "") -> str:
        """Short ASCII -> key taps; anything else -> clipboard paste. Returns the method used."""
        with self._lock:
            self._gate(a.epoch)
            if len(a.text) <= TYPE_KEYS_MAX and K.typeable(a.text):
                for i, ch in enumerate(a.text):
                    if i and self.type_char_gap_s > 0:
                        self.backend.sync()
                        self._hold_for(self.type_char_gap_s, a.epoch)
                    code, shift = K.char_keys(ch)  # type: ignore[misc]
                    with self.held([K.KEY_LEFTSHIFT] if shift else [], a.epoch):
                        self._down(code, a.epoch)
                        self._up(code)
                self.backend.sync()
                return "keys"
            if self.clipboard is None:
                raise RuntimeError("long/non-ASCII text needs a clipboard")
            chord = ("ctrl", "shift", "v") if active_class.lower() in TERMINAL_CLASSES else ("ctrl", "v")
            if hasattr(self.clipboard, "paste_async_restore"):
                # Restore the user's clipboard asynchronously after the app pulls the paste,
                # eliminating the fixed 120 ms synchronous sleep while holding self._lock.
                self.clipboard.paste_async_restore(a.text, lambda: self.key(Key(chord, a.epoch)))
            else:
                with self.clipboard.holding(a.text):
                    self.key(Key(chord, a.epoch))
                    time.sleep(0.12)  # fallback for test fakes without async restore
            return "paste"
