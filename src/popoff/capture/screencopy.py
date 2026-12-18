"""Native Wayland capture: ``zwlr_screencopy_manager_v1`` (v3) over the pure-Python wire client into a ``wl_shm``
memfd buffer — no ``grim`` fork/exec, no PPM encode/decode round trip.

* One persistent connection per session (bound once: screencopy manager, ``wl_shm``, every ``wl_output`` with its
  ``name`` (v4), ``transform`` and ``scale``). Each capture is ``capture_output_region`` on the output that holds the
  crop -> ``buffer`` / ``buffer_done`` -> ``copy`` into a cached shm buffer -> ``ready`` -> Pillow ``frombuffer``.
* Regions are output-local *logical* px; the buffer is in the output's physical px and native (pre-transform)
  orientation, so rotated outputs (e.g. portrait monitors) are rotated back upright here, like grim does.
* Probed on a NestedDesktop running Hyprland 0.56.2 (2026-12-15): it advertises ``zwlr_screencopy_manager_v1`` v3 and
  ``ext_image_copy_capture_manager_v1`` v1; wlr-screencopy is the simpler of the two and is what grim itself uses.
* ``AutoSource`` (``capture/__init__.py``) falls back to ``GrimSource`` whenever this is unavailable or fails.
"""
from __future__ import annotations

import mmap
import os
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from PIL import Image

from ..core.session import Session
from ..core.types import Frame, GRect
from ..hypr.geometry import Layout
from ..wayland.wire import WaylandClient, read_string
from .grim import (
    NO_OVERLAY,
    CaptureError,
    OverlayHook,
    encode_frame,
    lazy_frame_guard,
    lazy_luma_masks,
    mask_thumb,
    suppress_overlay,
)

if TYPE_CHECKING:
    from .redact import FrameRedactor

MANAGER = "zwlr_screencopy_manager_v1"

# wl_shm formats -> Pillow raw mode (little-endian byte order in memory)
WL_SHM_ARGB8888, WL_SHM_XRGB8888 = 0, 1
FOURCC_XBGR8888, FOURCC_ABGR8888 = 0x34324258, 0x34324241
RAW_MODES = {WL_SHM_XRGB8888: "BGRX", WL_SHM_ARGB8888: "BGRX", FOURCC_XBGR8888: "RGBX", FOURCC_ABGR8888: "RGBX"}
FLAG_Y_INVERT = 1

# wl_output.transform -> Pillow ops that turn the native buffer upright. Verified against grim on a NestedDesktop
# portrait output (transform 1 = 90): Pillow's ROTATE_270 (90 deg clockwise) gives a pixel-identical frame.
_UPRIGHT = {
    0: (),
    1: (Image.Transpose.ROTATE_270,),
    2: (Image.Transpose.ROTATE_180,),
    3: (Image.Transpose.ROTATE_90,),
    4: (Image.Transpose.FLIP_LEFT_RIGHT,),
    5: (Image.Transpose.TRANSPOSE,),
    6: (Image.Transpose.FLIP_TOP_BOTTOM,),
    7: (Image.Transpose.TRANSVERSE,),
}


def upright_ops(transform: int, y_invert: bool) -> tuple[Image.Transpose, ...]:
    return ((Image.Transpose.FLIP_TOP_BOTTOM,) if y_invert else ()) + _UPRIGHT.get(transform, ())


def apply_ops(im: Image.Image, ops: tuple[Image.Transpose, ...]) -> Image.Image:
    for op in ops:
        im = im.transpose(op)
    return im


@dataclass
class Output:
    oid: int
    name: str = ""
    transform: int = 0
    scale: int = 1
    done: bool = False


@dataclass
class _FrameState:
    buffers: list[tuple[int, int, int, int]] = field(default_factory=list)  # (format, w, h, stride)
    buffer_done: bool = False
    flags: int = 0
    ready: bool = False
    failed: bool = False


class _ShmBuffer:
    def __init__(self, c: WaylandClient, shm: int, fmt: int, w: int, h: int, stride: int) -> None:
        self.key = (fmt, w, h, stride)
        self.size = stride * h
        self.c = c
        self.pool = self.buffer = 0
        self.mm: mmap.mmap | None = None
        self.fd = os.memfd_create("popoff-screencopy", os.MFD_CLOEXEC)
        try:
            os.ftruncate(self.fd, self.size)
            self.mm = mmap.mmap(self.fd, self.size)
            self.pool = c.new_id()
            # wl_shm.create_pool(id, fd, size)
            c.send_fds(shm, 0, struct.pack("<Ii", self.pool, self.size), [self.fd])
            self.buffer = c.new_id()
            # wl_shm_pool.create_buffer(id, offset, width, height, stride, format)
            c.send(self.pool, 0, struct.pack("<IiiiiI", self.buffer, 0, w, h, stride, fmt))
        except BaseException:
            self.destroy()
            raise

    def destroy(self) -> None:
        """Idempotent: the protocol objects, the mapping and the fd are each released exactly once."""
        try:
            if self.buffer:
                self.c.send(self.buffer, 0)  # wl_buffer.destroy
            if self.pool:
                self.c.send(self.pool, 1)  # wl_shm_pool.destroy
        except OSError:
            pass
        self.buffer = self.pool = 0
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class WlrScreencopy:
    """A bound ``zwlr_screencopy_manager_v1`` connection with a 4-slot ``_ShmBuffer`` LRU pool.
    Not thread-safe by itself (``NativeSource`` locks)."""

    def __init__(self, env: dict[str, str], timeout_s: float = 1.0, max_buffers: int = 4) -> None:
        self._bufs: OrderedDict[tuple[int, int, int, int], _ShmBuffer] = OrderedDict()
        self._max_buffers = max(1, int(max_buffers))
        self._last_buf: _ShmBuffer | None = None
        try:
            self.c = WaylandClient.from_env(env)
        except (OSError, LookupError, ValueError) as e:  # no socket / no XDG_RUNTIME_DIR / refused
            raise CaptureError(f"screencopy connect failed: {e}") from e
        try:
            self.c.sock.settimeout(timeout_s)
            self.c.get_registry()
            if MANAGER not in self.c.globals:
                raise CaptureError(f"compositor does not offer {MANAGER}")
            self.mgr, self.mgr_ver = self.c.bind_global(MANAGER, 3)
            self.shm = self.c.bind("wl_shm", 1)
            self.shm_formats: set[int] = set()
            self.c.handlers[self.shm] = self._on_shm
            self.outputs: list[Output] = []
            for g in self.c.all_globals:
                if g.interface == "wl_output":
                    oid, _ = self.c.bind_global("wl_output", 4, g)
                    out = Output(oid)
                    self.outputs.append(out)
                    self.c.handlers[oid] = self._output_handler(out)
            self.c.roundtrip()
            self.c.roundtrip()
        except (OSError, ConnectionError, LookupError, ValueError, struct.error) as e:
            self.c.close()
            raise CaptureError(f"screencopy setup failed: {e}") from e

    @property
    def _buf(self) -> _ShmBuffer | None:
        return getattr(self, "_last_buf", None)

    @_buf.setter
    def _buf(self, value: _ShmBuffer | None) -> None:
        if not hasattr(self, "_bufs"):
            self._bufs = OrderedDict()
        if not hasattr(self, "_max_buffers"):
            self._max_buffers = 4
        self._last_buf = value
        if value is None:
            self._bufs.clear()
        else:
            self._bufs[value.key] = value

    def _get_buf(self, fmt: int, bw: int, bh: int, stride: int) -> _ShmBuffer:
        if not hasattr(self, "_bufs"):
            self._bufs = OrderedDict()
        if not hasattr(self, "_max_buffers"):
            self._max_buffers = 4
        key = (fmt, bw, bh, stride)
        buf = self._bufs.get(key)
        if buf is not None:
            self._bufs.move_to_end(key)
            self._last_buf = buf
            return buf
        while len(self._bufs) >= self._max_buffers:
            _k, old = self._bufs.popitem(last=False)
            if getattr(self, "_last_buf", None) is old:
                self._last_buf = None
            old.destroy()
        buf = _ShmBuffer(self.c, self.shm, fmt, bw, bh, stride)
        self._bufs[key] = buf
        self._last_buf = buf
        return buf

    def _on_shm(self, op: int, body: bytes) -> None:
        if op == 0:  # wl_shm.format(format)
            self.shm_formats.add(struct.unpack_from("<I", body, 0)[0])

    @staticmethod
    def _output_handler(out: Output):  # noqa: ANN205
        def on(op: int, body: bytes) -> None:
            if op == 0:  # geometry(x, y, phys_w, phys_h, subpixel, make, model, transform)
                off = 20
                _make, off = read_string(body, off)
                _model, off = read_string(body, off)
                out.transform = struct.unpack_from("<i", body, off)[0]
            elif op == 2:  # done
                out.done = True
            elif op == 3:  # scale(factor)
                out.scale = max(1, struct.unpack_from("<i", body, 0)[0])
            elif op == 4:  # name(name) — wl_output v4
                out.name, _ = read_string(body, 0)
        return on

    def output(self, name: str) -> Output:
        for o in self.outputs:
            if o.name == name:
                return o
        raise CaptureError(f"no wl_output named {name!r} (have {[o.name for o in self.outputs]})")

    def _wait(self, st: _FrameState, until) -> None:  # noqa: ANN001
        while not until(st):
            if st.failed:
                raise CaptureError("screencopy frame failed")
            try:
                self.c._read_events()
            except TimeoutError as e:
                raise CaptureError("screencopy timed out") from e
            except (OSError, ConnectionError) as e:
                raise CaptureError(f"screencopy connection error: {e}") from e

    def grab(self, output: str, x: int, y: int, w: int, h: int) -> tuple[Image.Image, float]:
        """Output-local logical region -> upright RGB image (physical px, detached) and the Wayland-side ms."""
        view, ops, ms = self.grab_view(output, x, y, w, h)
        return apply_ops(view.copy() if not ops else view, ops), ms

    def grab_view(self, output: str, x: int, y: int, w: int, h: int
                  ) -> tuple[Image.Image, tuple[Image.Transpose, ...], float]:
        """Zero-copy variant: an RGB view *over the shared shm buffer* (valid only until the next grab: the caller
        must finish with it first) in native orientation, the ops that make it upright, and the Wayland-side ms.
        Every failure is a ``CaptureError`` (``AutoSource`` falls back to grim on it)."""
        try:
            return self._grab_view(output, x, y, w, h)
        except CaptureError:
            raise
        except (OSError, ConnectionError, LookupError, ValueError, struct.error) as e:
            raise CaptureError(f"screencopy failed: {type(e).__name__}: {e}") from e

    def _grab_view(self, output: str, x: int, y: int, w: int, h: int
                   ) -> tuple[Image.Image, tuple[Image.Transpose, ...], float]:
        out = self.output(output)
        t0 = time.perf_counter()
        st = _FrameState()
        frame = self.c.new_id()

        def on_frame(op: int, body: bytes) -> None:
            if op == 0:  # buffer(format, width, height, stride)
                st.buffers.append(struct.unpack_from("<IIII", body, 0))
            elif op == 1:  # flags
                st.flags = struct.unpack_from("<I", body, 0)[0]
            elif op == 2:  # ready
                st.ready = True
            elif op == 3:  # failed
                st.failed = True
            elif op == 6:  # buffer_done (v3)
                st.buffer_done = True

        self.c.handlers[frame] = on_frame
        try:
            # capture_output_region(frame, overlay_cursor=0, output, x, y, width, height)
            self.c.send(self.mgr, 1, struct.pack("<Iiiiiii", frame, 0, out.oid, x, y, w, h))
            if self.mgr_ver >= 3:
                self._wait(st, lambda s: s.buffer_done)
            else:
                self._wait(st, lambda s: bool(s.buffers))
            usable = [b for b in st.buffers if b[0] in RAW_MODES]
            if not usable:
                raise CaptureError(f"no shm format Pillow can read in {[hex(b[0]) for b in st.buffers]}")
            fmt, bw, bh, stride = usable[0]
            buf = self._get_buf(fmt, bw, bh, stride)
            self.c.send(frame, 0, struct.pack("<I", buf.buffer))  # copy(buffer)
            self._wait(st, lambda s: s.ready)
            t1 = time.perf_counter()
            assert buf.mm is not None
            im = Image.frombuffer("RGB", (bw, bh), buf.mm, "raw", RAW_MODES[fmt], stride, 1)
        finally:
            self.c.handlers.pop(frame, None)
            try:
                self.c.send(frame, 1)  # destroy
            except OSError:
                pass
        return im, upright_ops(out.transform, bool(st.flags & FLAG_Y_INVERT)), (t1 - t0) * 1000

    def close(self) -> None:
        self._last_buf = None
        bufs = list(getattr(self, "_bufs", {}).values())
        if hasattr(self, "_bufs"):
            self._bufs.clear()
        for old in bufs:
            old.destroy()
        self.c.close()


class NativeSource:
    """``FrameSource`` over ``WlrScreencopy`` (same contract as ``GrimSource``: clamped to one monitor, logical crop,
    model-sized JPEG). Connects lazily on the first capture.

    Background debug captures (``capture_bg_sync``) use their own lazy connection + lock + SHM pool so
    ``FlightRecorder.capture_async`` never contends on the foreground capture lock or thrashes its buffers.
    """

    def __init__(self, session: Session, layout_fn, overlay: OverlayHook = NO_OVERLAY, quality: int = 80,
                 redactor: FrameRedactor | None = None, subsampling: int = 0) -> None:
        self.session = session
        self.layout_fn = layout_fn
        self.overlay = overlay
        self.quality = quality
        self.subsampling = subsampling
        self.redactor = redactor
        self._lock = threading.Lock()
        self._sc: WlrScreencopy | None = None
        self._bg_lock = threading.Lock()
        self._bg_sc: WlrScreencopy | None = None

    def _conn(self) -> WlrScreencopy:
        if self._sc is None:
            self._sc = WlrScreencopy(self.session.env)
        return self._sc

    def _bg_conn(self) -> WlrScreencopy:
        if self._bg_sc is None:
            self._bg_sc = WlrScreencopy(self.session.env)
        return self._bg_sc

    def _region(self, rect: GRect) -> tuple[str, GRect, GRect, Layout]:
        layout: Layout = self.layout_fn()
        crop = layout.clamp_to_monitor(rect)
        mon = layout.monitor_at(crop.center) if crop is not None else None
        if crop is None or mon is None:
            raise CaptureError(f"rect {rect.as_list()} is not on any monitor")
        lx = max(0, crop.x - mon.rect.x)
        ly = max(0, crop.y - mon.rect.y)
        lw = max(1, min(crop.w, mon.rect.w - lx))
        lh = max(1, min(crop.h, mon.rect.h - ly))
        local = GRect(lx, ly, lw, lh)
        clamped_crop = GRect(mon.rect.x + lx, mon.rect.y + ly, lw, lh)
        return mon.name, clamped_crop, local, layout

    def grab(self, rect: GRect) -> tuple[Image.Image, GRect, float]:
        """Global logical rect (clamped to its monitor) -> upright physical-px image, the crop, the Wayland ms."""
        name, crop, local, layout = self._region(rect)
        with self._lock:
            try:
                im, ms = self._conn().grab(name, local.x, local.y, local.w, local.h)
            except Exception:
                self._drop_locked()  # reconnect next time (compositor restarted, output hot-plugged, ...)
                raise
        if self.redactor is not None:
            redact_rects = self.redactor.visible_private_rects(crop, layout)
            if redact_rects:
                im = self.redactor.mask_image(im, crop, redact_rects)
        return im, crop, ms

    def _capture_with_conn(self, rect: GRect, max_side: int, lock: threading.Lock,
                           conn_fn, drop_fn, *, quality: int | None = None,
                           subsampling: int | None = None, upscale: float = 1.0) -> Frame:  # noqa: ANN001
        name, crop, local, layout = self._region(rect)
        redact_rects = self.redactor.visible_private_rects(crop, layout) if self.redactor is not None else ()
        with lock:
            try:
                view, ops, ms = conn_fn().grab_view(name, local.x, local.y, local.w, local.h)
            except Exception:
                drop_fn()
                raise
            if redact_rects:
                # Copy full-res off shm so we rotate upright and paint solid masks BEFORE any downscaling
                # (guarantees zero pixel bleed from private windows across edges and exact rotated coordinates).
                img = view.copy()
            else:
                # downscale straight off the shm view (no full-size copy), then rotate the small image upright
                w, h = view.size
                long_side = max(w, h)
                if long_side > max_side:
                    f = max_side / long_side
                    rs = Image.Resampling.BOX if long_side >= max_side * 2 else Image.Resampling.BILINEAR
                    img = view.resize((max(1, round(w * f)), max(1, round(h * f))), rs)
                else:
                    img = view.copy()
        return encode_frame(
            apply_ops(img, ops), crop, max_side,
            self.quality if quality is None else int(quality),
            ms,
            redact_rects=redact_rects, redactor=self.redactor,
            subsampling=self.subsampling if subsampling is None else int(subsampling),
            upscale=upscale,
        )

    def capture_sync(
        self,
        rect: GRect,
        max_side: int = 1280,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        lazy_frame_guard(rect)
        return self._capture_with_conn(
            rect, max_side, self._lock, self._conn, self._drop_locked,
            quality=quality, subsampling=subsampling, upscale=upscale,
        )

    def capture_bg_sync(
        self,
        rect: GRect,
        max_side: int = 1280,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        """Background debug capture using an isolated Wayland connection + SHM pool (zero foreground lock contention)."""
        return self._capture_with_conn(
            rect, max_side, self._bg_lock, self._bg_conn, self._drop_bg_locked,
            quality=quality, subsampling=subsampling, upscale=upscale,
        )

    def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
        """Compute an 8-bit luma settle signature directly from the raw SHM buffer.

        Zero JPEG encode/decode roundtrip and zero redaction IPC (the hash never leaves the process).
        """
        masks = lazy_luma_masks(rect)
        name, crop, local, _layout = self._region(rect)
        with self._lock:
            try:
                view, ops, _ms = self._conn().grab_view(name, local.x, local.y, local.w, local.h)
            except Exception:
                self._drop_locked()
                raise
            rot_swap = any(
                op in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270,
                       Image.Transpose.TRANSPOSE, Image.Transpose.TRANSVERSE)
                for op in ops
            )
            pre_size = (size[1], size[0]) if rot_swap else size
            thumb = view.resize(pre_size, Image.Resampling.BOX)
        if ops:
            thumb = apply_ops(thumb, ops)
            if thumb.size != size:
                thumb = thumb.resize(size, Image.Resampling.BILINEAR)
        gray = mask_thumb(thumb.convert("L"), crop, masks)
        return gray.tobytes().hex()

    async def capture(
        self,
        rect: GRect,
        max_side: int = 1280,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        import asyncio

        async with suppress_overlay(self.overlay, rect):
            return await asyncio.to_thread(
                self.capture_sync, rect, max_side,
                quality=quality, subsampling=subsampling, upscale=upscale,
            )

    async def capture_batch(self, items: Sequence[tuple[GRect, int]]) -> list[Frame]:
        """Capture multiple rects under a single HUD suppression handshake."""
        import asyncio

        if not items:
            return []
        rects = [r for r, _ in items]
        async with suppress_overlay(self.overlay, rects):
            out: list[Frame] = []
            for rect, max_side in items:
                out.append(await asyncio.to_thread(self.capture_sync, rect, max_side))
            return out

    def _drop_locked(self) -> None:
        sc, self._sc = self._sc, None
        if sc is not None:
            try:
                sc.close()
            except Exception:  # noqa: BLE001
                pass

    def _drop_bg_locked(self) -> None:
        sc, self._bg_sc = self._bg_sc, None
        if sc is not None:
            try:
                sc.close()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        """Waits for an in-flight capture (bounded by the connection timeout) so the shm view it is reading is never
        unmapped under it."""
        with self._lock:
            self._drop_locked()
        with self._bg_lock:
            self._drop_bg_locked()
