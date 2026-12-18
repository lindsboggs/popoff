"""``AutoSource``: native Wayland screencopy first (no fork, no PPM round trip), ``grim`` as the automatic fallback.

A failed native capture falls back to ``grim`` for that same capture, so a caller never sees the difference; after
``max_failures`` failures in a row native capture rests for ``retry_after_s`` (a compositor without
``zwlr_screencopy_manager_v1``, a 10-bit output format, ...) instead of paying a failed attempt every time.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..core.session import Session
from ..core.types import Frame, GRect
from .grim import NO_OVERLAY, CaptureError, GrimSource, OverlayHook, suppress_overlay

if TYPE_CHECKING:
    from .redact import FrameRedactor


class AutoSource:
    def __init__(self, session: Session, layout_fn, overlay: OverlayHook = NO_OVERLAY, quality: int = 80,
                 native: bool = True, max_failures: int = 3, retry_after_s: float = 60.0,
                 redactor: FrameRedactor | None = None, subsampling: int = 0) -> None:
        self.session = session
        self.layout_fn = layout_fn
        self.overlay = overlay
        self._redactor = redactor
        self.grim = GrimSource(session, layout_fn, NO_OVERLAY, quality, redactor=redactor, subsampling=subsampling)
        self.native = None
        if native:
            from .screencopy import NativeSource
            self.native = NativeSource(session, layout_fn, NO_OVERLAY, quality, redactor=redactor,
                                       subsampling=subsampling)
        self.max_failures = max_failures
        self.retry_after_s = retry_after_s
        self.failures = 0
        self.disabled_until = 0.0
        self.last_backend = ""
        self.last_error = ""
        self._lock = threading.Lock()

    @property
    def redactor(self) -> FrameRedactor | None:
        return self._redactor

    @redactor.setter
    def redactor(self, value: FrameRedactor | None) -> None:
        self._redactor = value
        self.grim.redactor = value
        if self.native is not None:
            self.native.redactor = value

    def _native_ok(self) -> bool:
        return self.native is not None and time.monotonic() >= self.disabled_until

    def _record_native_failure(self, e: Exception) -> None:
        if isinstance(e, CaptureError) and "not on any monitor" in str(e):
            raise e  # the rect itself is bad: grim would refuse it too
        with self._lock:
            self.failures += 1
            self.last_error = f"{type(e).__name__}: {e}"
            if self.failures >= self.max_failures:
                self.disabled_until = time.monotonic() + self.retry_after_s
                self.failures = 0

    def capture_sync(
        self,
        rect: GRect,
        max_side: int = 1280,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        extra = (
            {"quality": quality, "subsampling": subsampling, "upscale": upscale}
            if (quality is not None or subsampling is not None or upscale != 1.0)
            else {}
        )
        if self._native_ok():
            try:
                f = self.native.capture_sync(rect, max_side, **extra)  # type: ignore[union-attr]
                with self._lock:
                    self.failures = 0
                    self.last_backend = "native"
                return f
            except Exception as e:  # noqa: BLE001 - native is only a fast path: any failure falls back to grim
                self._record_native_failure(e)
        f = self.grim.capture_sync(rect, max_side, **extra)
        self.last_backend = "grim"
        return f

    def capture_bg_sync(
        self,
        rect: GRect,
        max_side: int = 1280,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        """Non-contending background capture for ``FlightRecorder`` (isolated Wayland conn + SHM pool)."""
        extra = (
            {"quality": quality, "subsampling": subsampling, "upscale": upscale}
            if (quality is not None or subsampling is not None or upscale != 1.0)
            else {}
        )
        if self._native_ok() and hasattr(self.native, "capture_bg_sync"):
            try:
                return self.native.capture_bg_sync(rect, max_side, **extra)  # type: ignore[union-attr]
            except Exception as e:  # noqa: BLE001
                if isinstance(e, CaptureError) and "not on any monitor" in str(e):
                    raise
        return self.grim.capture_raw_sync(rect, max_side, **extra)

    def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
        """Direct raw-SHM (or PPM) 32x32 4-bit luma settle hash without JPEG encode/decode or redaction IPC."""
        if self._native_ok() and hasattr(self.native, "luma_sig_sync"):
            try:
                sig = self.native.luma_sig_sync(rect, size)  # type: ignore[union-attr]
                with self._lock:
                    self.failures = 0
                    self.last_backend = "native"
                return sig
            except Exception as e:  # noqa: BLE001
                self._record_native_failure(e)
        sig = self.grim.luma_sig_sync(rect, size)
        self.last_backend = "grim"
        return sig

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

    def close(self) -> None:
        if self.native is not None:
            self.native.close()
