"""Tier 2 capture: ``grim -t ppm`` of a clamped global rect -> Pillow resize (BILINEAR) -> JPEG.

Never ``grim -t jpeg`` (~280 ms); raw PPM + Pillow's libjpeg-turbo encode is the fast path.
``FrameSource`` is the seam for the native screencopy backend (``capture/screencopy.py``; ``AutoSource`` picks it
and falls back here); ``overlay`` is the Slice 2 HUD hook.

HUD suppression is lazy whenever the hook supports it (``HudProcess.lazy_suppressed``): ``suppress_overlay`` opens a
scope that hides nothing up front; inside it, a real frame grab hides only the HUD surfaces it overlaps
(``lazy_frame_guard``) and a luma settle signature masks the HUD bar's bounds out of the hash instead of blinking the
bar (``lazy_luma_masks`` + ``mask_thumb``). Background debug captures never touch the HUD.
"""
from __future__ import annotations

import inspect
import io
import math
import subprocess
import time
from collections.abc import Sequence
from contextvars import ContextVar
from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Any, Protocol

from PIL import Image, ImageChops

from ..core.session import Session
from ..core.types import Frame, GRect
from ..hypr.geometry import Layout

if TYPE_CHECKING:
    from .redact import FrameRedactor


class OverlayHook(Protocol):
    def suppressed(self, rect: GRect | Sequence[GRect] | None = None) -> AbstractAsyncContextManager[None]:
        """Hide PopOff's own HUD until the compositor has committed a frame without it."""
        ...


def _call_overlay_hook(fn: Any, rect: GRect | Sequence[GRect] | None = None) -> AbstractAsyncContextManager[None]:
    if rect is not None:
        try:
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            if params and (
                params[0].kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                   inspect.Parameter.VAR_POSITIONAL)
                or "rect" in sig.parameters
            ):
                return fn(rect)
        except (TypeError, ValueError):
            pass
    return fn()


# The active lazy HUD-suppression scope (set by ``HudProcess.lazy_suppressed``; ``asyncio.to_thread`` carries it into
# the capture worker thread). It offers ``ensure_frame(rect)`` and ``luma_masks(rect) -> list[GRect]``.
LAZY_SUPPRESSION: ContextVar[Any] = ContextVar("popoff_lazy_hud_suppression", default=None)


def suppress_overlay(overlay: Any, rect: GRect | Sequence[GRect] | None = None) -> AbstractAsyncContextManager[None]:
    """Scope a capture so PopOff's own HUD never pollutes it: ``overlay.lazy_suppressed(rect)`` when the hook has it
    (hide only what each grab needs, when it needs it), else ``overlay.suppressed(rect)`` / legacy ``suppressed()``."""
    lazy = getattr(overlay, "lazy_suppressed", None)
    if callable(lazy):
        return _call_overlay_hook(lazy, rect)
    return _call_overlay_hook(overlay.suppressed, rect)


def passthrough_overlay(overlay: Any, rect: GRect | Sequence[GRect] | None = None) -> AbstractAsyncContextManager[None]:
    """Call ``overlay.passthrough(rect)`` for pointer click-through, falling back to an eager ``suppressed``."""
    fn = getattr(overlay, "passthrough", None)
    if callable(fn):
        return _call_overlay_hook(fn, rect)
    return _call_overlay_hook(overlay.suppressed, rect)


def lazy_frame_guard(rect: GRect) -> None:
    """Before a real frame grab inside a lazy scope: hide the HUD surfaces overlapping ``rect`` (blocks for the ack)."""
    tok = LAZY_SUPPRESSION.get()
    if tok is not None:
        tok.ensure_frame(rect)


def lazy_luma_masks(rect: GRect) -> Sequence[GRect]:
    """Before a luma signature grab inside a lazy scope: the HUD bar bounds to mask out of the hash (overlay visuals
    that overlap ``rect`` are hidden instead). Empty outside a lazy scope."""
    tok = LAZY_SUPPRESSION.get()
    if tok is None:
        return ()
    return tok.luma_masks(rect)


def mask_thumb(thumb: Image.Image, crop: GRect, masks: Sequence[GRect]) -> Image.Image:
    """Blank every signature cell of the upright ``thumb`` (covering ``crop``) that any of ``masks`` touches, so
    whatever the HUD bar shows (or whether it is there at all) can never change the hash."""
    if not masks or crop.w <= 0 or crop.h <= 0:
        return thumb
    tw, th = thumb.size
    for m in masks:
        hit = m.intersect(crop)
        if hit is None:
            continue
        x0 = max(0, math.floor((hit.x - crop.x) * tw / crop.w))
        y0 = max(0, math.floor((hit.y - crop.y) * th / crop.h))
        x1 = min(tw, math.ceil((hit.x2 - crop.x) * tw / crop.w))
        y1 = min(th, math.ceil((hit.y2 - crop.y) * th / crop.h))
        if x1 > x0 and y1 > y0:
            thumb.paste(0, (x0, y0, x1, y1))
    return thumb


def luma_sig_from_image(
    im: Image.Image,
    crop: GRect,
    size: tuple[int, int] = (32, 32),
    masks: Sequence[GRect] = (),
) -> str:
    """8-bit area-averaged luma signature hex string (``size[0] * size[1]`` bytes), preserving thin 1-2 px strokes
    that washed out under 4-bit quantization."""
    thumb = mask_thumb(im.resize(size, Image.Resampling.BOX).convert("L"), crop, masks)
    return thumb.tobytes().hex()


_LUMA_DIFF_MIN = 3  # ignore per-cell +/-2 luma noise (compositor dithering / sub-pixel jitter)
_LUMA_MASK_LUT = [0 if i < _LUMA_DIFF_MIN else 255 for i in range(256)]


def luma_sigs_changed(
    pre: str,
    post: str,
    rect: GRect | None = None,
    size: tuple[int, int] = (32, 32),
) -> bool:
    """True when two 8-bit luma settle signatures differ by a genuine visual change (including thin 1-2 px drawing
    strokes, checkbox ticks, 6-8 px radio dots, and short typed words), while ignoring sub-pixel jitter, blinking
    1x18..2x24 text cursors, and small clock ticks.

    Non-hex or mismatched-length signatures (e.g. AT-SPI hashes or test fakes) fall back to exact string inequality.
    """
    if pre == post:
        return False
    if not pre or not post:
        return True
    w, h = size
    expected_hex_len = w * h * 2
    if len(pre) != expected_hex_len or len(post) != expected_hex_len:
        return True
    try:
        a = bytes.fromhex(pre)
        b = bytes.fromhex(post)
    except ValueError:
        return True
    ia = Image.frombytes("L", size, a)
    ib = Image.frombytes("L", size, b)
    diff = ImageChops.difference(ia, ib)
    bb = diff.point(_LUMA_MASK_LUT).getbbox()
    if bb is None:
        return False
    x0, y0, x1, y1 = bb
    crop_d = diff.crop(bb).tobytes()
    total_delta = 0
    changed_cells = 0
    for d in crop_d:
        if d >= _LUMA_DIFF_MIN:
            total_delta += d
            changed_cells += 1
    if changed_cells == 0:
        return False
    if rect is None or rect.w <= 0 or rect.h <= 0:
        return total_delta >= 24 or changed_cells >= 2
    cell_w = rect.w / w
    cell_h = rect.h / h
    # Area-weighted full-contrast-equivalent changed pixels (scale-invariant across 800x600..5120x1440)
    eff_px = (total_delta * cell_w * cell_h) / 255.0
    if eff_px < 10.0:
        return False
    span_x = x1 - x0
    span_y = y1 - y0
    inner_w = (span_x - 1) * cell_w
    inner_h = (span_y - 1) * cell_h
    px_h = span_y * cell_h
    # Small clock ticks live in the top/bottom bar strip of normal windows (<=24x22 px localized digit swap).
    in_bar_strip = rect.h >= 140 and ((y1 * cell_h <= 36.0) or (y0 * cell_h >= rect.h - 36.0))
    if in_bar_strip and eff_px < 38.0 and inner_w <= 24.0 and inner_h <= 22.0:
        return False
    # Blinking text cursor: narrow (1-2 px wide, <=2 cells across) tall vertical bar (16-26 px tall) with low
    # horizontal ink density. Real small UI effects (6-8 px radio dots, checkbox ticks, "hi"/"ok", thin strokes)
    # are either shorter (inner_h < 15 px), wider (span_x >= 3), denser, or taller (>=42 px).
    avg_w = eff_px / max(15.0, inner_h)
    if (
        eff_px <= 60.0
        and span_x <= 2
        and inner_w <= cell_w + 1e-6
        and inner_h >= 15.0
        and px_h <= 42.0
        and avg_w <= 2.8
    ):
        return False
    return True


class _NoOverlay:
    class _Ctx:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *exc: object) -> None:
            return None

    def suppressed(self, rect: GRect | Sequence[GRect] | None = None) -> AbstractAsyncContextManager[None]:
        return self._Ctx()

    def passthrough(self, rect: GRect | Sequence[GRect] | None = None) -> AbstractAsyncContextManager[None]:
        return self._Ctx()


NO_OVERLAY: OverlayHook = _NoOverlay()


class FrameSource(Protocol):
    async def capture(
        self,
        rect: GRect,
        max_side: int = 1280,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame: ...


class CaptureError(RuntimeError):
    pass


class GrimSource:
    def __init__(self, session: Session, layout_fn, overlay: OverlayHook = NO_OVERLAY, quality: int = 80,
                 redactor: FrameRedactor | None = None, subsampling: int = 0) -> None:
        self.session = session
        self.layout_fn = layout_fn  # () -> Layout (fresh each time: monitors can change)
        self.overlay = overlay
        self.quality = quality
        self.subsampling = subsampling
        self.redactor = redactor

    def _grab_ppm(self, rect: GRect) -> tuple[Image.Image, GRect, Layout, float]:
        layout: Layout = self.layout_fn()
        crop = layout.clamp_to_monitor(rect)
        if crop is None:
            raise CaptureError(f"rect {rect.as_list()} is not on any monitor")
        t0 = time.perf_counter()
        r = subprocess.run(["grim", "-t", "ppm", "-g", f"{crop.x},{crop.y} {crop.w}x{crop.h}", "-"],
                           capture_output=True, env=self.session.child_env(), timeout=5)
        t1 = time.perf_counter()
        if r.returncode != 0 or not r.stdout:
            raise CaptureError(f"grim failed: {r.stderr.decode(errors='replace')[:200]}")
        return Image.open(io.BytesIO(r.stdout)), crop, layout, (t1 - t0) * 1000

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
        return self.capture_raw_sync(rect, max_side, quality=quality, subsampling=subsampling, upscale=upscale)

    def capture_raw_sync(
        self,
        rect: GRect,
        max_side: int = 1280,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        """A frame as the screen shows it right now (never hides the HUD: background debug captures)."""
        im, crop, layout, ms = self._grab_ppm(rect)
        redact_rects = self.redactor.visible_private_rects(crop, layout) if self.redactor is not None else ()
        return encode_frame(
            im, crop, max_side,
            self.quality if quality is None else int(quality),
            ms,
            redact_rects=redact_rects, redactor=self.redactor,
            subsampling=self.subsampling if subsampling is None else int(subsampling),
            upscale=upscale,
        )

    def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
        """Internal 8-bit luma settle signature straight from PPM (no JPEG encode/decode, no redaction IPC)."""
        masks = lazy_luma_masks(rect)
        im, crop, _layout, _ms = self._grab_ppm(rect)
        return luma_sig_from_image(im, crop, size, masks)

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


def encode_frame(
    im: Image.Image,
    crop: GRect,
    max_side: int,
    quality: int,
    captured_ms: float,
    *,
    redact_rects: Sequence[GRect] = (),
    redactor: FrameRedactor | None = None,
    subsampling: int = 0,
    upscale: float = 1.0,
) -> Frame:
    """Captured physical-px image -> model-sized JPEG ``Frame`` (BOX for big reductions, else BILINEAR; 4:4:4 chroma
    ``subsampling=0`` by default so tiny color swatches never smear).

    When ``redact_rects`` is non-empty, solid dark redaction masks are painted onto the upright image *before*
    resizing (preventing BOX/BILINEAR/BICUBIC pixel bleed across window borders) and re-applied crisply with any
    configured label *before* JPEG encoding so private window pixels never enter the JPEG stream.
    """
    t1 = time.perf_counter()
    if redact_rects:
        if redactor is not None:
            im = redactor.mask_image(im, crop, redact_rects, draw_label=False)
        else:
            from .redact import redact_image
            im = redact_image(im, crop, redact_rects, draw_label=False)
    w, h = im.size
    long_side = max(w, h)
    if long_side > max_side:
        f = max_side / long_side
        resampling = Image.Resampling.BOX if long_side >= max_side * 2 else Image.Resampling.BILINEAR
        im = im.resize((max(1, round(w * f)), max(1, round(h * f))), resampling)
    elif upscale > 1.0 and long_side < max_side:
        f = min(float(upscale), max_side / max(1, long_side))
        if f > 1.0:
            im = im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.Resampling.BICUBIC)
    if im.mode != "RGB":
        im = im.convert("RGB")
    if redact_rects:
        if redactor is not None:
            im = redactor.mask_image(im, crop, redact_rects, draw_label=True)
        else:
            from .redact import redact_image
            im = redact_image(im, crop, redact_rects, draw_label=True)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality, subsampling=subsampling)
    t2 = time.perf_counter()
    # captures are physical px; crop is logical. Map by the *sent* image size, per axis.
    return Frame(out.getvalue(), crop, im.size[0], im.size[1], captured_ms, (t2 - t1) * 1000)


def downscale(frame: Frame, max_side: int, quality: int = 80, subsampling: int = 0) -> Frame:
    """Re-encode a frozen frame for a model with a smaller ``max_side`` (bench replays the 1280-px corpus)."""
    if max(frame.img_w, frame.img_h) <= max_side:
        return frame
    im = Image.open(io.BytesIO(frame.jpeg))
    f = max_side / max(im.size)
    im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.Resampling.BILINEAR)
    out = io.BytesIO()
    im.convert("RGB").save(out, "JPEG", quality=quality, subsampling=subsampling)
    return Frame(out.getvalue(), frame.crop, im.width, im.height, frame.captured_ms, frame.encode_ms)
