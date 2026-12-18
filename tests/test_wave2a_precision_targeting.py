"""Wave 2A regression tests:
1. Blueprint #2A: 4:4:4 chroma (subsampling=0), precision crop capture (quality/subsampling/upscale + redaction),
   zoomed=True grounder prompt, and geometry-triggered crop-and-zoom refinement in DesktopEngine._ground.
2. Blueprint #2B: Intent(quote, nth), A11yReader.find_text (raw Atspi.Text, verify via get_text, range/char extents,
   multi-line wrap fallback, Chromium overlap dedup, off-screen/secret filtering), and DesktopEngine._resolve_text_box
   (trusted AT-SPI, untrusted GTK4/popup zoom pass, zero-AT-SPI vision fallback, nth>1 honest fail, click/double/drag
   + at/to_at/path + collapsed drag rejection).
3. Core & A11y Primitives: announce=False silent target resolution, true mode="insert" at-caret typing,
   TEXT_NODE_MAX=2400, capture_content_sig / content_changed for zero-AT-SPI wait_for, and actuation-boundary hold_check.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw, JpegImagePlugin

from popoff.a11y.reader import TEXT_NODE_MAX, A11yReader, ReadResult, TextMatch
from popoff.actuate.actuator import Actuator
from popoff.actuate.backends.virtual import RecordingBackend
from popoff.capture.auto import AutoSource
from popoff.capture.grim import GrimSource, encode_frame, luma_sig_from_image
from popoff.capture.redact import FrameRedactor, PrivacyPolicy
from popoff.capture.screencopy import NativeSource
from popoff.core.bus import EventBus
from popoff.core.engine import VERIFY_SIG_SIZE, DesktopEngine
from popoff.core.epoch import EpochClock, StaleEpoch
from popoff.core.session import Session
from popoff.core.types import Candidate, Client, Frame, GPoint, GRect, Intent, Key, TypeText, Usage
from popoff.hypr.geometry import Layout
from popoff.hypr.ipc import _monitor
from popoff.models import registry
from popoff.models.deciders import Choice
from popoff.models.grounders import Grounder, Grounding

from .conftest import SAMPLE_MONITORS, FakeHypr

NESTED = Session({}, True, "test")


def _make_layout() -> Layout:
    return Layout(tuple(_monitor(m) for m in SAMPLE_MONITORS))


class _FakeEvents:
    connected = True

    def wait_quiet(self, *a: Any, **kw: Any) -> tuple[float, bool]:
        return 0.0, True

    def since(self, since: float) -> list[Any]:
        return []

    def stop(self) -> None:
        pass


class _SpyOverlay:
    def __init__(self) -> None:
        self.suppressed_rects: list[Any] = []

    @contextlib.asynccontextmanager
    async def suppressed(self, rect: Any = None) -> Any:
        self.suppressed_rects.append(rect)
        yield

    @contextlib.asynccontextmanager
    async def passthrough(self, rect: Any = None) -> Any:
        yield


class _SpyRecorder:
    redact_typed_text = False

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.saved_frames: list[tuple[str, Frame]] = []

    def record(self, kind: str, **data: Any) -> None:
        self.events.append((kind, data))

    def save_frame(self, tag: str, frame: Frame, **kw: Any) -> tuple[str, str]:
        self.saved_frames.append((tag, frame))
        return f"{tag}.jpg", f"{tag}_ann.jpg"

    def capture_async(self, *a: Any, **kw: Any) -> None:
        pass

    def record_exception(self, *a: Any, **kw: Any) -> None:
        pass


def _build_engine(
    hypr: FakeHypr,
    *,
    reader: Any,
    capture: Any,
    decider: Any = None,
    grounder: Any = None,
    recorder: Any = None,
    hold_check: Any = None,
) -> tuple[DesktopEngine, RecordingBackend]:
    backend = RecordingBackend(hypr)  # type: ignore[arg-type]
    ep = EpochClock()
    act = Actuator(backend, hypr, lambda: hypr.layout, ep, drag_step_s=0.0, double_click_gap_s=0.0)  # type: ignore[arg-type]
    eng = DesktopEngine.__new__(DesktopEngine)
    eng.session = NESTED
    eng.ipc = hypr  # type: ignore[assignment]
    eng.events = _FakeEvents()  # type: ignore[assignment]
    eng.bus = EventBus()
    eng.epoch = ep
    eng.redactor = None
    eng.reader = reader
    eng.capture = capture
    eng.actuator = act
    eng.watch = SimpleNamespace(
        arm=lambda: None,
        disarm=lambda force=False: None,
        expect_transition=lambda: None,
        begin_turn=lambda: 1,
        end_turn=lambda tok=None: None,
        mark_synthetic=lambda: None,
        is_active=False,
    )  # type: ignore[assignment]
    eng.tier0 = SimpleNamespace(match=lambda text, epoch: None)  # type: ignore[assignment]
    eng.decider = decider
    eng.grounder = grounder
    eng.prefer_semantic = True
    eng.decision_cap = 150
    eng.recorder = recorder
    eng.state = "idle"
    eng._last_obs = None
    eng._text_field = None
    eng._text_field_sensitive = False
    eng._refs_pinned = 0
    eng._popup_hint = None
    eng._state_turn_token = 0
    eng._confirm_suspended = False
    eng._settled_rr = None
    eng._pre_resolved = None
    eng._region_cache = {}
    eng._act_seq = 0
    eng.last_act_at = None
    eng._baseline = None
    eng._last_fast = None
    eng.pause_gen = 0
    eng.pause_listeners = ()
    eng.warm = None
    eng.hold_check = hold_check
    return eng, backend


# ══════════════════════════════════════════════════════════════════════════════
# 1. Blueprint #2A: 4:4:4 Chroma, Precision Crops & Grounder zoomed=True
# ══════════════════════════════════════════════════════════════════════════════


def test_encode_frame_uses_444_chroma_and_precision_upscale_with_redaction() -> None:
    im = Image.new("RGB", (320, 320), (20, 20, 20))
    # Tiny bright red swatch + adjacent private window region
    ImageDraw.Draw(im).rectangle([40, 40, 55, 55], fill=(255, 0, 0))
    ImageDraw.Draw(im).rectangle([200, 0, 319, 319], fill=(0, 255, 0))
    crop = GRect(0, 600, 320, 320)
    priv = GRect(200, 600, 120, 320)

    # Default encode_frame: 4:4:4 chroma (sampling == 0), native 320x320
    f_def = encode_frame(im, crop, max_side=1280, quality=80, captured_ms=1.0)
    dec_def = Image.open(io.BytesIO(f_def.jpeg))
    assert JpegImagePlugin.get_sampling(dec_def) == 0
    assert (f_def.img_w, f_def.img_h) == (320, 320)

    # Precision crop: 2x upscale, quality=90, subsampling=0, private rect masked BEFORE upscale (no green bleed)
    f_zoom = encode_frame(
        im, crop, max_side=1280, quality=90, captured_ms=1.0,
        redact_rects=(priv,), subsampling=0, upscale=2.0,
    )
    dec_zoom = Image.open(io.BytesIO(f_zoom.jpeg))
    assert JpegImagePlugin.get_sampling(dec_zoom) == 0
    assert (f_zoom.img_w, f_zoom.img_h) == (640, 640)
    # Private area stays dark (masked before upscale)
    r_priv, g_priv, b_priv = dec_zoom.getpixel((500, 300))
    assert max(r_priv, g_priv, b_priv) < 35
    # Swatch stays saturated red at 2x scale
    r_sw, g_sw, b_sw = dec_zoom.getpixel((95, 95))
    assert r_sw > 220 and g_sw < 30 and b_sw < 30


def test_grim_native_auto_support_quality_subsampling_upscale(monkeypatch: pytest.MonkeyPatch) -> None:
    lay = _make_layout()
    rect = GRect(100, 700, 320, 320)
    raw_im = Image.new("RGB", (320, 320), (30, 140, 220))
    ppm_buf = io.BytesIO()
    raw_im.save(ppm_buf, "PPM")
    ppm_bytes = ppm_buf.getvalue()

    monkeypatch.setattr(
        "popoff.capture.grim.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=ppm_bytes, stderr=b""),
    )

    # GrimSource
    grim = GrimSource(NESTED, lambda: lay)
    gf = grim.capture_sync(rect, max_side=1280, quality=90, subsampling=0, upscale=2.0)
    assert (gf.img_w, gf.img_h) == (640, 640)
    assert JpegImagePlugin.get_sampling(Image.open(io.BytesIO(gf.jpeg))) == 0

    # NativeSource (with stubbed screencopy connection)
    ns = NativeSource(NESTED, lambda: lay)
    ns._sc = SimpleNamespace(grab_view=lambda name, x, y, w, h: (raw_im.copy(), (), 1.0))  # type: ignore[assignment]
    nf = ns.capture_sync(rect, max_side=1280, quality=90, subsampling=0, upscale=2.0)
    assert (nf.img_w, nf.img_h) == (640, 640)
    assert JpegImagePlugin.get_sampling(Image.open(io.BytesIO(nf.jpeg))) == 0

    # AutoSource forwards precision crop options to native and falls back to grim with same options
    auto = AutoSource(NESTED, lambda: lay, native=True)
    auto.native._sc = SimpleNamespace(grab_view=lambda name, x, y, w, h: (raw_im.copy(), (), 1.0))  # type: ignore[union-attr, assignment]
    af = auto.capture_sync(rect, max_side=1280, quality=90, subsampling=0, upscale=2.0)
    assert auto.last_backend == "native"
    assert (af.img_w, af.img_h) == (640, 640)
    assert JpegImagePlugin.get_sampling(Image.open(io.BytesIO(af.jpeg))) == 0

    # Force native error -> grim fallback preserves upscale + 4:4:4
    def _boom(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("boom")

    auto.native._sc = SimpleNamespace(grab_view=_boom)  # type: ignore[union-attr, assignment]
    af2 = auto.capture_sync(rect, max_side=1280, quality=90, subsampling=0, upscale=2.0)
    assert auto.last_backend == "grim"
    assert (af2.img_w, af2.img_h) == (640, 640)
    assert JpegImagePlugin.get_sampling(Image.open(io.BytesIO(af2.jpeg))) == 0


def test_grounder_build_zoomed_adds_crop_note_across_providers() -> None:
    frame = Frame(b"\xff\xd8\xff\xd9", GRect(100, 700, 320, 320), 640, 640)
    for model_id in ("claude-haiku-5-5", "openai-gpt-6-luna", "gemini-robotics-er-2"):
        g = Grounder(registry.get(model_id), None, None)  # type: ignore[arg-type]
        p_norm = g.build("red swatch", frame, zoomed=False)
        p_zoom = g.build("red swatch", frame, zoomed=True)
        s_norm = str(p_norm)
        s_zoom = str(p_zoom)
        assert "zoomed-in" not in s_norm
        assert "zoomed-in" in s_zoom and '{"found": false}' in s_zoom


# ══════════════════════════════════════════════════════════════════════════════
# 2. Blueprint #2A: Geometry-Triggered Crop-and-Zoom in DesktopEngine._ground
# ══════════════════════════════════════════════════════════════════════════════


class _RecordingCapture:
    """Realistic capture fake producing downscaled pass-1 frames and native/upscaled zoom frames."""

    def __init__(self, overlay: _SpyOverlay | None = None) -> None:
        self.overlay = overlay or _SpyOverlay()
        self.calls: list[dict[str, Any]] = []

    def capture_sync(
        self,
        rect: GRect,
        max_side: int = 1280,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        self.calls.append({
            "rect": rect, "max_side": max_side,
            "quality": quality, "subsampling": subsampling, "upscale": upscale,
        })
        long_side = max(rect.w, rect.h)
        if long_side > max_side:
            f = max_side / long_side
            iw, ih = max(1, round(rect.w * f)), max(1, round(rect.h * f))
        elif upscale > 1.0 and long_side < max_side:
            f = min(upscale, max_side / long_side)
            iw, ih = max(1, round(rect.w * f)), max(1, round(rect.h * f))
        else:
            iw, ih = rect.w, rect.h
        return Frame(b"\xff\xd8\xff\xd9", rect, iw, ih)

    async def capture(
        self,
        rect: GRect,
        max_side: int = 1280,
        *,
        quality: int | None = None,
        subsampling: int | None = None,
        upscale: float = 1.0,
    ) -> Frame:
        async with self.overlay.suppressed(rect):
            return self.capture_sync(rect, max_side, quality=quality, subsampling=subsampling, upscale=upscale)

    def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
        return "00" * (size[0] * size[1])


class _EmptyReader:
    read_gen = 1

    def read(self, client: Client, wake: bool = True, commit_if: Any = None) -> ReadResult:
        return ReadResult([], 0, f"h-{client.address}", 1.0, 0, read_gen=1)

    def node(self, cid: int, expected_gen: int | None = None) -> Any:
        return None


def test_zoom_zero_overhead_on_ordinary_clicks() -> None:
    """No extra capture or grounder call when s >= 0.6, or when s < 0.6 with large high-confidence box."""
    lay = _make_layout()

    # Case A: 1600x900 window -> 1280x720 (s = 0.8 >= 0.6), even on a tiny 12x12 swatch
    win_std = Client("0x1", 10, "pinta", "Pinta", GRect(0, 600, 1600, 900), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win_std])
    cap = _RecordingCapture()
    rec = _SpyRecorder()
    calls: list[tuple[str, bool, GRect]] = []

    class _G:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            calls.append((text, zoomed, frame.crop))
            b = GRect(100, 700, 12, 12)
            return Grounding(True, b.center, b, "swatch", 0.95, Usage("claude-haiku-5-5", usd=0.002))

    eng, _ = _build_engine(hypr, reader=_EmptyReader(), capture=cap, grounder=_G(), recorder=rec)
    res = asyncio.run(eng.step(Intent("red swatch", eng.epoch.current), mode="highlight", tier0=False))
    assert res.ok and len(calls) == 1 and calls[0][1] is False and len(cap.calls) == 1
    ev = next(d for k, d in rec.events if k == "engine.ground")
    assert ev["zoom"] is False

    # Case B: 5120x1440 ultrawide (s = 0.25 < 0.6), large 80x60 button (sent_min=15 > 10), high conf 0.95
    win_uw = Client("0x2", 10, "pinta", "Pinta", GRect(0, 600, 5120, 1440), "1", 0, False, 0)
    hypr2 = FakeHypr(lay, [win_uw])
    cap2 = _RecordingCapture()
    calls2: list[bool] = []

    class _G2:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            calls2.append(zoomed)
            b = GRect(1000, 900, 80, 60)
            return Grounding(True, b.center, b, "Save", 0.95, Usage("claude-haiku-5-5", usd=0.002))

    eng2, _ = _build_engine(hypr2, reader=_EmptyReader(), capture=cap2, grounder=_G2())
    res2 = asyncio.run(eng2.step(Intent("Save", eng2.epoch.current), mode="highlight", tier0=False))
    assert res2.ok and calls2 == [False] and len(cap2.calls) == 1


def test_zoom_refines_tiny_swatch_on_ultrawide_and_accumulates_usage() -> None:
    """16x16 swatch on 5120x1440 (s=0.25, sent_min=4 <= 10) triggers 1 zoom pass at quality 90 + 4:4:4 + 2x upscale."""
    lay = _make_layout()
    win_uw = Client("0x1", 10, "pinta", "Pinta", GRect(0, 600, 5120, 1440), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win_uw])
    ov = _SpyOverlay()
    cap = _RecordingCapture(overlay=ov)
    rec = _SpyRecorder()
    locate_log: list[tuple[bool, Frame]] = []

    coarse_box = GRect(18, 618, 16, 16)  # near top-left edge -> must shift/clamp inside window cleanly
    refined_box = GRect(34, 620, 16, 16)  # neighboring swatch corrected by zoom pass!

    class _G:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            locate_log.append((zoomed, frame))
            if not zoomed:
                return Grounding(True, coarse_box.center, coarse_box, "swatch", 0.92,
                                 Usage("claude-haiku-5-5", in_tok=500, out_tok=20, usd=0.002))
            return Grounding(True, refined_box.center, refined_box, "exact swatch", 0.98,
                             Usage("claude-haiku-5-5", in_tok=600, out_tok=22, usd=0.0025))

    eng, _ = _build_engine(hypr, reader=_EmptyReader(), capture=cap, grounder=_G(), recorder=rec)
    res = asyncio.run(eng.step(Intent("bright red swatch", eng.epoch.current), mode="highlight", tier0=False))

    assert res.ok
    assert res.target == refined_box
    assert len(locate_log) == 2
    assert locate_log[0][0] is False and locate_log[1][0] is True
    # Pass-2 capture: 320x320 shifted inside win_uw, upscaled 2x -> 640x640, quality 90, subsampling 0
    assert len(cap.calls) == 2
    z_call = cap.calls[1]
    assert z_call["rect"] == GRect(0, 600, 320, 320)
    assert z_call["quality"] == 90 and z_call["subsampling"] == 0 and z_call["upscale"] == 2.0
    assert (locate_log[1][1].img_w, locate_log[1][1].img_h) == (640, 640)
    # Zoom pass used its own suppress_overlay(zoom_rect) scope
    assert GRect(0, 600, 320, 320) in ov.suppressed_rects
    # Usage accumulates both pass-1 and pass-2
    assert len(res.usage) == 2
    assert pytest.approx(sum(u.usd for u in res.usage), rel=1e-6) == 0.0045
    # engine.ground records zoom=True
    ev = next(d for k, d in rec.events if k == "engine.ground")
    assert ev["zoom"] is True and ev["zoom_rect"] == [0, 600, 320, 320]


def test_zoom_size_only_miss_keeps_pass1_while_low_conf_miss_fails() -> None:
    """Size-only + conf >= 0.8 keeps pass-1 on zoom miss; low-conf (< 0.8) zoom miss reports miss for replanning."""
    lay = _make_layout()
    win_uw = Client("0x1", 10, "pinta", "Pinta", GRect(0, 600, 5120, 1440), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win_uw])

    # 1. Size-only + conf=0.90 -> pass-2 returns found=False -> keeps pass-1
    box_tiny = GRect(1000, 900, 16, 16)

    class _GSizeOnlyMiss:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            if not zoomed:
                return Grounding(True, box_tiny.center, box_tiny, "swatch", 0.90, Usage("claude-haiku-5-5", usd=0.002))
            return Grounding(False, usage=Usage("claude-haiku-5-5", usd=0.002))

    eng1, _ = _build_engine(hypr, reader=_EmptyReader(), capture=_RecordingCapture(), grounder=_GSizeOnlyMiss())
    r1 = asyncio.run(eng1.step(Intent("tiny swatch", eng1.epoch.current), mode="highlight", tier0=False))
    assert r1.ok and r1.target == box_tiny and len(r1.usage) == 2

    # 2. Low-conf (0.65 < 0.8) on a 60x60 box -> pass-2 returns found=False -> reports miss (never clicks uncertain box)
    box_uncertain = GRect(1000, 900, 60, 60)

    class _GLowConfMiss:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            if not zoomed:
                return Grounding(True, box_uncertain.center, box_uncertain, "maybe", 0.65,
                                 Usage("claude-haiku-5-5", usd=0.002))
            return Grounding(False, usage=Usage("claude-haiku-5-5", usd=0.002))

    eng2, _ = _build_engine(hypr, reader=_EmptyReader(), capture=_RecordingCapture(), grounder=_GLowConfMiss())
    r2 = asyncio.run(eng2.step(Intent("mystery icon", eng2.epoch.current), mode="highlight", tier0=False))
    assert not r2.ok and r2.action is None and len(r2.usage) == 2

    # 3. Refused low-conf (0.38) with plausible coarse box -> pass-2 zooms in and rescues!
    box_rescued = GRect(1020, 910, 20, 20)

    class _GRefusedRescue:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            if not zoomed:
                return Grounding(False, None, GRect(1000, 900, 24, 24), "guess", 0.38,
                                 Usage("claude-haiku-5-5", usd=0.002), refused="low_confidence 0.38 < 0.50")
            return Grounding(True, box_rescued.center, box_rescued, "exact icon", 0.96,
                             Usage("claude-haiku-5-5", usd=0.002))

    eng3, _ = _build_engine(hypr, reader=_EmptyReader(), capture=_RecordingCapture(), grounder=_GRefusedRescue())
    r3 = asyncio.run(eng3.step(Intent("tiny icon", eng3.epoch.current), mode="highlight", tier0=False))
    assert r3.ok and r3.target == box_rescued and len(r3.usage) == 2


# ══════════════════════════════════════════════════════════════════════════════
# 3. Blueprint #2B: A11yReader.find_text & DesktopEngine._resolve_text_box
# ══════════════════════════════════════════════════════════════════════════════


class _FakeStateSet:
    def __init__(self, states: set[str]) -> None:
        self._s = set(states)

    def contains(self, s: str) -> bool:
        return s in self._s


class _FakeRect:
    def __init__(self, x: int, y: int, width: int, height: int) -> None:
        self.x, self.y, self.width, self.height = x, y, width, height


class _FakeAtspiText:
    @staticmethod
    def get_character_count(node: Any) -> int:
        return len(node._text)

    @staticmethod
    def get_text(node: Any, start: int, end: int) -> str:
        if node._corrupt_verify:
            return "WRONG"
        return node._text[start:end]

    @staticmethod
    def get_range_extents(node: Any, start: int, end: int, coord: str) -> Any:
        if node._range_ext_fn is not None:
            return node._range_ext_fn(start, end, coord)
        return _FakeRect(node._x + start * 8, node._y, max(1, (end - start) * 8), 18)

    @staticmethod
    def get_character_extents(node: Any, idx: int, coord: str) -> Any:
        if node._char_ext_fn is not None:
            return node._char_ext_fn(idx, coord)
        return _FakeRect(node._x + idx * 8, node._y, 8, 18)


class _FakeAtspiNode:
    def __init__(
        self,
        role: str,
        name: str = "",
        *,
        text: str = "",
        x: int = 20,
        y: int = 20,
        w: int = 400,
        h: int = 30,
        states: set[str] | None = None,
        children: list[Any] | None = None,
        pid: int = 42,
        toolkit: str = "chromium",
        toolkit_version: str = "1.0",
        range_ext_fn: Any = None,
        char_ext_fn: Any = None,
        corrupt_verify: bool = False,
    ) -> None:
        self._role = role
        self._name = name
        self._text = text
        self._x, self._y, self._w, self._h = x, y, w, h
        self._states = states if states is not None else {"SHOWING", "VISIBLE", "ENABLED", "SENSITIVE"}
        self._children = list(children or [])
        self._pid = pid
        self._toolkit = toolkit
        self._toolkit_version = toolkit_version
        self._range_ext_fn = range_ext_fn
        self._char_ext_fn = char_ext_fn
        self._corrupt_verify = corrupt_verify

    def get_process_id(self) -> int:
        return self._pid

    def get_attributes(self) -> dict[str, str]:
        return {}

    def get_toolkit_name(self) -> str:
        return self._toolkit

    def get_toolkit_version(self) -> str:
        return self._toolkit_version

    def get_role_name(self) -> str:
        return self._role

    def get_name(self) -> str:
        return self._name

    def get_description(self) -> str:
        return ""

    def get_state_set(self) -> _FakeStateSet:
        return _FakeStateSet(self._states)

    def get_child_count(self) -> int:
        return len(self._children)

    def get_child_at_index(self, i: int) -> Any:
        return self._children[i]

    def get_text_iface(self) -> Any:
        return self if self._text else None

    def get_component_iface(self) -> Any:
        return self

    def get_extents(self, coord: str) -> _FakeRect:
        return _FakeRect(self._x, self._y, self._w, self._h)


def _make_fake_reader(desktop_apps: list[_FakeAtspiNode]) -> A11yReader:
    r = A11yReader.__new__(A11yReader)
    r.max_nodes = 6000
    r._is_private = None
    r._zero_cache = {}
    r._zero_strikes = {}
    r.zero_cache_ttl_s = 0.0
    r._lock = __import__("threading").Lock()
    desk = _FakeAtspiNode("desktop frame", children=desktop_apps)
    r.Atspi = SimpleNamespace(
        StateType=SimpleNamespace(
            SHOWING="SHOWING", VISIBLE="VISIBLE", ACTIVE="ACTIVE",
            EDITABLE="EDITABLE", FOCUSED="FOCUSED", MULTI_LINE="MULTI_LINE",
            ENABLED="ENABLED", SENSITIVE="SENSITIVE", CHECKED="CHECKED",
            SELECTED="SELECTED", EXPANDED="EXPANDED",
        ),
        CoordType=SimpleNamespace(WINDOW="WINDOW", SCREEN="SCREEN"),
        Text=_FakeAtspiText,
        get_desktop=lambda _idx: desk,
    )
    r._call = lambda fn, *a: fn(*a)  # type: ignore[method-assign]
    return r


def test_a11y_find_text_dedupes_chromium_drops_offscreen_secrets_and_wraps() -> None:
    win = Client("0xa", 42, "google-chrome", "Notes", GRect(100, 600, 800, 600), "1", 0, False, 0)

    # Chromium paragraph + duplicate static text leaf with the same rect -> must dedupe to 2 hits (not 4)
    p_text = "alpha beta alpha"
    leaf = _FakeAtspiNode("static", text=p_text, x=40, y=50)
    para = _FakeAtspiNode("paragraph", text=p_text, x=40, y=50, children=[leaf])

    # Password field containing "alpha" -> MUST be ignored
    pw = _FakeAtspiNode("password text", text="alpha secret", x=40, y=100)

    # Hidden node -> MUST be ignored
    hidden = _FakeAtspiNode("paragraph", text="alpha hidden", x=40, y=140, states={"ENABLED"})

    # Off-screen scrolled-away node (y=900 > window height 600) -> MUST be dropped
    offscreen = _FakeAtspiNode("paragraph", text="alpha scrolled", x=40, y=900)

    # Corrupt verification node -> MUST be skipped
    bad_verify = _FakeAtspiNode("paragraph", text="alpha bad", x=40, y=180, corrupt_verify=True)

    # Multi-line wrapped phrase where get_range_extents fails (returns 0x0) -> falls back to first-line char extents
    wrapped_text = "alpha\nwrap"

    def _zero_range(s: int, e: int, coord: str) -> _FakeRect:
        return _FakeRect(0, 0, 0, 0)

    def _wrap_chars(idx: int, coord: str) -> _FakeRect:
        # "alpha" on y=240, "wrap" on y=268
        if idx < 5:
            return _FakeRect(50 + idx * 8, 240, 8, 18)
        return _FakeRect(20 + (idx - 6) * 8, 268, 8, 18)

    wrapped = _FakeAtspiNode(
        "paragraph", text=wrapped_text, x=50, y=240,
        range_ext_fn=_zero_range, char_ext_fn=_wrap_chars,
    )

    frame = _FakeAtspiNode("frame", "Notes", x=0, y=0, w=800, h=600,
                           children=[para, pw, hidden, offscreen, bad_verify, wrapped])
    app = _FakeAtspiNode("application", "chrome", pid=42, children=[frame])
    reader = _make_fake_reader([app])

    # Search for "alpha": 2 hits in para (deduped with leaf) + 1 in wrapped = 3 hits (pw, hidden, offscreen, bad skipped)
    hits = reader.find_text(win, "alpha")
    assert len(hits) == 3
    assert hits[0].rect == GRect(100 + 40, 600 + 50, 40, 18)
    assert hits[1].rect == GRect(100 + 40 + 11 * 8, 600 + 50, 40, 18)
    assert hits[2].rect == GRect(100 + 50, 600 + 240, 40, 18)
    assert all(h.geom_ok for h in hits)

    # Wrapped multi-word match uses first-line extents (y=240, height=18) instead of empty gap between lines
    wrap_hits = reader.find_text(win, "alpha wrap")
    assert len(wrap_hits) == 1
    assert wrap_hits[0].rect == GRect(100 + 50, 600 + 240, 40, 18)

    # within GRect filter isolates only the lower match
    scoped = reader.find_text(win, "alpha", within=GRect(100, 800, 800, 100))
    assert len(scoped) == 1 and scoped[0].rect == GRect(100 + 50, 600 + 240, 40, 18)


def test_resolve_text_box_trusted_a11y_bypasses_decider_and_reports_k_of_n() -> None:
    """With Intent(quote, nth) on trusted geometry, bypasses direct candidate, decider, and region cache."""
    lay = _make_layout()
    win = Client("0x1", 42, "google-chrome", "Doc", GRect(100, 600, 900, 700), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win])

    m1 = TextMatch("quarterly", GRect(150, 700, 70, 18), "static", "Q1 quarterly report", geom_ok=True)
    m2 = TextMatch("quarterly", GRect(150, 760, 70, 18), "static", "Q2 quarterly report", geom_ok=True)
    m3 = TextMatch("quarterly", GRect(150, 820, 70, 18), "static", "Q3 quarterly report", geom_ok=True)

    class _TextReader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True, commit_if: Any = None) -> ReadResult:
            # Put a tempting container candidate that MUST be bypassed when quote is set!
            c = Candidate(0, "text", "quarterly", GRect(110, 650, 800, 500))
            return ReadResult([c], 5, "h1", 1.0, 0, read_gen=1)

        def find_text(self, client: Client, quote: str, within: Any = None) -> list[TextMatch]:
            return [m1, m2, m3] if quote.lower() == "quarterly" else []

        def node(self, cid: int, expected_gen: int | None = None) -> Any:
            return None

    decider_called = False

    class _FailDecider:
        spec = SimpleNamespace(id="decider", max_choices=64)

        def choose(self, *a: Any, **kw: Any) -> Choice:
            nonlocal decider_called
            decider_called = True
            raise AssertionError("decider must be bypassed when quote resolves via AT-SPI")

    eng, backend = _build_engine(hypr, reader=_TextReader(), capture=_RecordingCapture(), decider=_FailDecider())
    # Seed region cache with a bogus box to prove region cache is also bypassed
    eng._put_cached_region(eng.epoch.current, win, "document", GRect(500, 900, 300, 300), "cached", "tier2", 0.99)

    # 1. Double-click 2nd occurrence at right edge (at=(1.0, 0.5))
    r = asyncio.run(eng.step(
        Intent("document", eng.epoch.current, quote="quarterly", nth=2),
        mode="act", tier0=False, count=2, settle_mode="none", at=(1.0, 0.5),
    ))
    assert r.ok and not decider_called
    assert r.tier == "tier1"
    assert r.target == m2.rect
    assert "2 of 3 visible" in r.target_label
    assert "2 of 3 visible" in r.reason
    # Click landed at right edge of m2 (x = 150 + 69 = 219, y = 769)
    assert r.action is not None and r.action.point == GPoint(m2.rect.x2 - 1, m2.rect.center.y)  # type: ignore[union-attr]
    assert r.action.count == 2  # type: ignore[union-attr]

    # 2. nth=5 > 3 visible -> fails honestly without guessing
    r_oob = asyncio.run(eng.step(
        Intent("document", eng.epoch.current, quote="quarterly", nth=5),
        mode="highlight", tier0=False,
    ))
    assert not r_oob.ok and "3" in r_oob.reason and "5" in r_oob.reason


def test_resolve_text_box_untrusted_gtk4_uses_2a_zoom_pass() -> None:
    """GTK4 (geom_ok=False): pads approximate AT-SPI rect as a zoom crop for one 2A native-res vision pass."""
    lay = _make_layout()
    win = Client("0x1", 42, "org.gnome.TextEditor", "Editor", GRect(0, 600, 1600, 900), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win])

    approx_gtk4 = TextMatch("budget", GRect(200, 740, 60, 18), "text", "2026 budget plan", geom_ok=False)
    true_visual = GRect(226, 756, 58, 18)  # shifted by ~26px, 16px (classic GTK4 margin offset)

    class _Gtk4Reader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True, commit_if: Any = None) -> ReadResult:
            return ReadResult([], 5, "h-gtk4", 1.0, 0, toolkit="gtk", toolkit_version="4.24.1", read_gen=1)

        def find_text(self, client: Client, quote: str, within: Any = None) -> list[TextMatch]:
            return [approx_gtk4]

        def node(self, cid: int, expected_gen: int | None = None) -> Any:
            return None

    cap = _RecordingCapture()
    rec = _SpyRecorder()
    zoom_calls: list[tuple[str, bool, GRect]] = []

    class _ZoomG:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            zoom_calls.append((text, zoomed, frame.crop))
            assert zoomed is True
            return Grounding(True, true_visual.center, true_visual, "budget", 0.97,
                             Usage("claude-haiku-5-5", usd=0.002))

    eng, _ = _build_engine(hypr, reader=_Gtk4Reader(), capture=cap, grounder=_ZoomG(), recorder=rec)
    res = asyncio.run(eng.step(Intent("editor", eng.epoch.current, quote="budget", nth=1), mode="highlight", tier0=False))

    assert res.ok and res.tier == "tier2"
    assert res.target == true_visual
    assert "1 of 1 visible" in res.target_label
    assert len(zoom_calls) == 1 and zoom_calls[0][1] is True
    # Padded 480x480 zoom crop (8 * 60 = 480) captured at quality 90, subsampling 0, upscale 2x
    assert len(cap.calls) == 1
    assert cap.calls[0]["quality"] == 90 and cap.calls[0]["subsampling"] == 0 and cap.calls[0]["upscale"] == 2.0
    assert cap.calls[0]["rect"].contains(approx_gtk4.rect.center)
    ev = next(d for k, d in rec.events if k == "engine.ground")
    assert ev["zoom"] is True


def test_resolve_text_box_no_a11y_fallback_and_nth_gt_1_honest_fail() -> None:
    """Zero-AT-SPI: nth=1 falls back to quote-aware Tier-2 vision (with 2A zoom); nth>1 fails honestly."""
    lay = _make_layout()
    win_uw = Client("0x1", 42, "canvas-app", "Canvas", GRect(0, 600, 5120, 1440), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win_uw])
    cap = _RecordingCapture()
    g_calls: list[tuple[str, bool]] = []
    word_box = GRect(1200, 900, 36, 16)  # sent_min = 16 * 0.25 = 4 <= 10 -> triggers 2A zoom!

    class _VisG:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            g_calls.append((text, zoomed))
            return Grounding(True, word_box.center, word_box, "invoice", 0.94, Usage("claude-haiku-5-5", usd=0.002))

    eng, _ = _build_engine(hypr, reader=_EmptyReader(), capture=cap, grounder=_VisG())

    # 1. nth=1 falls back to quote-aware vision and triggers 2A zoom on tiny word
    r1 = asyncio.run(eng.step(Intent("canvas", eng.epoch.current, quote="invoice", nth=1), mode="highlight", tier0=False))
    assert r1.ok and r1.tier == "tier2" and r1.target == word_box
    assert len(g_calls) == 2 and g_calls[0][1] is False and g_calls[1][1] is True
    assert "invoice" in g_calls[0][0].lower()

    # 2. nth=2 with zero AT-SPI hits fails honestly WITHOUT calling grounder
    g_calls.clear()
    r2 = asyncio.run(eng.step(Intent("canvas", eng.epoch.current, quote="invoice", nth=2), mode="highlight", tier0=False))
    assert not r2.ok and len(g_calls) == 0 and "#2" in r2.reason


def test_drag_word_boxes_with_at_to_at_path_and_collapsed_rejection() -> None:
    """Resolved word boxes work with drag + at/to_at/path and reject collapsed drags before Actuator.drag."""
    lay = _make_layout()
    win = Client("0x1", 42, "google-chrome", "Editor", GRect(100, 600, 900, 700), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win])

    w_hello = TextMatch("hello", GRect(150, 700, 40, 18), "static", "hello world", geom_ok=True)
    w_world = TextMatch("world", GRect(200, 700, 44, 18), "static", "hello world", geom_ok=True)

    class _WordReader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True, commit_if: Any = None) -> ReadResult:
            return ReadResult([], 2, "hw", 1.0, 0, read_gen=1)

        def find_text(self, client: Client, quote: str, within: Any = None) -> list[TextMatch]:
            if quote == "hello":
                return [w_hello]
            if quote == "world":
                return [w_world]
            return []

        def node(self, cid: int, expected_gen: int | None = None) -> Any:
            return None

    eng, backend = _build_engine(hypr, reader=_WordReader(), capture=_RecordingCapture())

    # 1. Drag from left edge of "hello" to right edge of "world"
    r1 = asyncio.run(eng.drag(
        "editor", eng.epoch.current,
        quote="hello", at=(0.0, 0.5),
        to="editor", to_quote="world", to_at=(1.0, 0.5),
        settle_mode="none",
    ))
    assert r1.ok and r1.action is not None
    assert r1.action.start == GPoint(150, 709)  # type: ignore[union-attr]
    assert r1.action.end == GPoint(243, 709)  # type: ignore[union-attr]

    # 2. Drag across single word box using at=(0.0, 0.5) -> to_at=(1.0, 0.5)
    r2 = asyncio.run(eng.drag(
        "editor", eng.epoch.current,
        quote="hello", at=(0.0, 0.5), to_at=(1.0, 0.5),
        settle_mode="none",
    ))
    assert r2.ok and r2.action is not None
    assert r2.action.start == GPoint(150, 709)  # type: ignore[union-attr]
    assert r2.action.end == GPoint(189, 709)  # type: ignore[union-attr]

    # 3. Drag along path across word box
    r3 = asyncio.run(eng.drag(
        "editor", eng.epoch.current,
        quote="hello", path=[(0.0, 0.5), (0.5, 0.5), (1.0, 0.5)],
        settle_mode="none",
    ))
    assert r3.ok and r3.action is not None
    assert r3.action.start == GPoint(150, 709)  # type: ignore[union-attr]
    assert r3.action.end == GPoint(189, 709)  # type: ignore[union-attr]

    # 4. Collapsed drag (same word center -> same word center) is rejected BEFORE Actuator.drag
    before_events = len(backend.log)
    r4 = asyncio.run(eng.drag(
        "editor", eng.epoch.current,
        quote="hello", to_quote="hello",
        settle_mode="none",
    ))
    assert not r4.ok and "same point" in r4.reason
    assert len(backend.log) == before_events


def test_zoom_no_upscale_at_640_and_inconsistent_full_crop_rejected() -> None:
    """When zoom_rect.w == 640, upscale stays 1.0; a bogus full-crop refined box on low-conf is rejected."""
    lay = _make_layout()
    win_uw = Client("0x1", 10, "pinta", "Pinta", GRect(0, 600, 5120, 1440), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win_uw])
    cap = _RecordingCapture()
    # Coarse 90x30 -> 8 * 90 = 720 clamped to 640 -> zoom_rect is 640x640 -> upscale MUST be 1.0!
    coarse = GRect(1000, 900, 90, 30)

    class _GBogusFullCrop:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            if not zoomed:
                return Grounding(True, coarse.center, coarse, "box", 0.65, Usage("claude-haiku-5-5", usd=0.002))
            # Bogus full-crop return covering 100% of zoom_rect
            return Grounding(True, frame.crop.center, frame.crop, "whole crop", 0.90,
                             Usage("claude-haiku-5-5", usd=0.002))

    eng, _ = _build_engine(hypr, reader=_EmptyReader(), capture=cap, grounder=_GBogusFullCrop())
    res = asyncio.run(eng.step(Intent("small button", eng.epoch.current), mode="highlight", tier0=False))
    assert len(cap.calls) == 2
    assert cap.calls[1]["rect"].w == 640 and cap.calls[1]["upscale"] == 1.0
    assert not res.ok and res.action is None


def test_resolve_text_box_wayland_popup_uses_2a_zoom_pass() -> None:
    """Even when obs.geom_ok=True, a Wayland popup TextMatch (geom_ok=False) routes to a 2A zoom pass."""
    lay = _make_layout()
    win = Client("0x1", 42, "google-chrome", "Chrome", GRect(0, 600, 1600, 900), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win])

    popup_hit = TextMatch("Inspect", GRect(400, 800, 64, 20), "menu item", "Inspect", geom_ok=False, is_popup=True)
    true_box = GRect(418, 824, 64, 22)

    class _PopupReader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True, commit_if: Any = None) -> ReadResult:
            return ReadResult([], 3, "hp", 1.0, 0, toolkit="chromium", toolkit_version="1", read_gen=1)

        def find_text(self, client: Client, quote: str, within: Any = None) -> list[TextMatch]:
            return [popup_hit]

        def node(self, cid: int, expected_gen: int | None = None) -> Any:
            return None

    cap = _RecordingCapture()
    seen_zoom: list[bool] = []

    class _PopupG:
        spec = SimpleNamespace(id="claude-haiku-5-5", max_side=1280)

        def locate(self, text: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
            seen_zoom.append(zoomed)
            return Grounding(True, true_box.center, true_box, "Inspect", 0.96, Usage("claude-haiku-5-5", usd=0.002))

    eng, _ = _build_engine(hypr, reader=_PopupReader(), capture=cap, grounder=_PopupG())
    res = asyncio.run(eng.step(Intent("menu", eng.epoch.current, quote="Inspect", nth=1), mode="highlight", tier0=False))
    assert res.ok and res.tier == "tier2" and res.target == true_box and seen_zoom == [True]


# ══════════════════════════════════════════════════════════════════════════════
# 4. Core & A11y Primitives (for Wave 3)
# ══════════════════════════════════════════════════════════════════════════════


def test_step_announce_false_skips_target_ring_event() -> None:
    lay = _make_layout()
    win = Client("0x1", 42, "app", "App", GRect(100, 600, 800, 600), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win])

    class _OneBtnReader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True, commit_if: Any = None) -> ReadResult:
            return ReadResult([Candidate(0, "push button", "Submit", GRect(200, 700, 80, 32))], 1, "h1", 1.0, 0, read_gen=1)

        def node(self, cid: int, expected_gen: int | None = None) -> Any:
            return None

    eng, _ = _build_engine(hypr, reader=_OneBtnReader(), capture=_RecordingCapture())

    # announce=False: resolves cleanly, emits NO target event
    r_silent = asyncio.run(eng.step(Intent("Submit", eng.epoch.current), mode="highlight", tier0=False, announce=False))
    assert r_silent.ok and r_silent.target == GRect(200, 700, 80, 32)
    assert [ev for ev in eng.bus.history if ev.kind == "target"] == []

    # announce=True (default): emits target event
    r_loud = asyncio.run(eng.step(Intent("Submit", eng.epoch.current), mode="highlight", tier0=False, announce=True))
    assert r_loud.ok and len([ev for ev in eng.bus.history if ev.kind == "target"]) == 1


def test_true_insert_at_caret_mode_never_selects_all_or_jumps_to_end() -> None:
    lay = _make_layout()
    win = Client("0x1", 42, "google-chrome", "Notes", GRect(100, 600, 800, 600), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win])

    # 1. A11yReader.prepare_typing with mode="insert" returns "skip" and never mutates selection/caret
    atspi_calls: list[str] = []

    class _SpyTextIface:
        @staticmethod
        def get_character_count(node: Any) -> int:
            return 20

        @staticmethod
        def set_caret_offset(node: Any, off: int) -> bool:
            atspi_calls.append(f"caret:{off}")
            return True

        @staticmethod
        def add_selection(node: Any, s: int, e: int) -> bool:
            atspi_calls.append(f"sel:{s}:{e}")
            return True

        @staticmethod
        def get_n_selections(node: Any) -> int:
            return 0

    fake_node = _FakeAtspiNode("entry", "Notes", text="hello existing text",
                               states={"SHOWING", "VISIBLE", "EDITABLE", "FOCUSED"})
    a11y_r = _make_fake_reader([])
    a11y_r.Atspi.Text = _SpyTextIface
    assert a11y_r.prepare_typing(fake_node, "insert") == "skip"
    assert atspi_calls == []

    # 2. DesktopEngine.act(TypeText(..., mode="insert")) right after focusing a field skips prepare_typing & keys
    prep_calls: list[str] = []

    class _FieldReader:
        read_gen = 1

        def read(self, client: Client, wake: bool = True, commit_if: Any = None) -> ReadResult:
            return ReadResult([Candidate(0, "entry", "Body", GRect(200, 700, 300, 40))], 1, "h1", 1.0, 0, read_gen=1)

        def node(self, cid: int, expected_gen: int | None = None) -> Any:
            return fake_node

        def prepare_typing(self, node: Any, mode: str) -> str:
            prep_calls.append(mode)
            return "failed"

    eng, backend = _build_engine(hypr, reader=_FieldReader(), capture=_RecordingCapture())
    eng._text_field = (fake_node, win.address)

    # Direct _prepare_field guard also skips insert
    assert asyncio.run(eng._prepare_field(fake_node, TypeText("abc", eng.epoch.current, mode="insert"))) == "skip"
    assert prep_calls == [] and backend.log == []

    # act(TypeText(..., mode="insert")) types directly without Ctrl+A or End
    out = asyncio.run(eng.act(TypeText("hi", eng.epoch.current, mode="insert")))
    assert out == "keys"
    assert prep_calls == []
    # Only the 2 characters ('h', 'i'), zero Ctrl+A / End keys
    key_downs = [e for e in backend.log if e[0] == "key" and e[2] is True]
    assert len(key_downs) == 2

    # Contrast: mode="replace" DOES invoke prepare_typing (and falls back to Ctrl+A on failed)
    backend.log.clear()
    eng._text_field = (fake_node, win.address)
    out_rep = asyncio.run(eng.act(TypeText("hi", eng.epoch.current, mode="replace")))
    assert "replace via ctrl+a" in out_rep
    assert prep_calls == ["replace"]


def test_text_node_max_raised_to_2400() -> None:
    assert TEXT_NODE_MAX == 2400
    long_text = "x" * 1800
    too_long = "y" * 3500
    n1 = _FakeAtspiNode("text", text=long_text)
    n2 = _FakeAtspiNode("text", text=too_long)
    reader = _make_fake_reader([])
    t1, _ = reader._node_text(n1, "text", [])
    t2, _ = reader._node_text(n2, "text", [])
    assert len(t1) == 1800
    assert len(t2) == 2400


def test_capture_content_sig_and_content_changed_for_zero_atspi_wait_for() -> None:
    lay = _make_layout()
    term = Client("0xt", 99, "foot", "foot", GRect(100, 600, 800, 500), "1", 0, False, 0)
    hypr = FakeHypr(lay, [term])

    img_a = Image.new("RGB", (800, 500), (20, 20, 20))
    img_b = img_a.copy()
    # Draw simulated terminal output line ("Build complete")
    ImageDraw.Draw(img_b).rectangle([20, 120, 260, 136], fill=(230, 230, 230))
    # Draw tiny 2x18 blinking cursor only
    img_cursor = img_a.copy()
    ImageDraw.Draw(img_cursor).rectangle([20, 120, 21, 137], fill=(230, 230, 230))

    cur_im = [img_a]
    ov = _SpyOverlay()

    class _LumaCap:
        overlay = ov

        def luma_sig_sync(self, rect: GRect, size: tuple[int, int] = (32, 32)) -> str:
            return luma_sig_from_image(cur_im[0], rect, size)

    eng, _ = _build_engine(hypr, reader=_EmptyReader(), capture=_LumaCap())

    sig_a, rect = asyncio.run(eng.capture_content_sig(term))
    assert rect == term.rect and len(sig_a) == VERIFY_SIG_SIZE[0] * VERIFY_SIG_SIZE[1] * 2
    assert term.rect in ov.suppressed_rects

    # Same image -> unchanged
    sig_same, _ = asyncio.run(eng.capture_content_sig(term))
    assert eng.content_changed(sig_a, sig_same, rect) is False

    # Blinking cursor only -> ignored
    cur_im[0] = img_cursor
    sig_cur, _ = asyncio.run(eng.capture_content_sig(term))
    assert eng.content_changed(sig_a, sig_cur, rect) is False

    # Real terminal output line -> detected!
    cur_im[0] = img_b
    sig_b, _ = asyncio.run(eng.capture_content_sig(term))
    assert eng.content_changed(sig_a, sig_b, rect) is True


def test_hold_check_blocks_and_aborts_stray_input_on_midturn_steer() -> None:
    lay = _make_layout()
    win = Client("0x1", 42, "app", "App", GRect(100, 600, 800, 600), "1", 0, False, 0)
    hypr = FakeHypr(lay, [win])

    hold_calls = 0

    async def _run() -> None:
        nonlocal hold_calls
        gate = asyncio.Event()
        entered = asyncio.Event()

        async def _hold() -> None:
            nonlocal hold_calls
            hold_calls += 1
            entered.set()
            await gate.wait()

        eng, backend = _build_engine(hypr, reader=_EmptyReader(), capture=_RecordingCapture(), hold_check=_hold)

        # 1. While held, steering bumps epoch -> act() raises StaleEpoch with ZERO input emitted
        ep = eng.epoch.current
        task = asyncio.create_task(eng.act(Key(("return",), ep)))
        await entered.wait()
        assert backend.log == []
        eng.cancel("midturn_steer")
        gate.set()
        with pytest.raises(StaleEpoch):
            await task
        assert hold_calls == 1
        assert backend.log == []

        # 2. When hold releases without cancelling -> key input executes cleanly
        gate.clear()
        entered.clear()
        ep2 = eng.epoch.current
        task2 = asyncio.create_task(eng.act(Key(("return",), ep2)))
        await entered.wait()
        assert backend.log == []
        gate.set()
        res = await task2
        assert res == "key"
        assert hold_calls == 2
        assert len(backend.log) > 0

    asyncio.run(_run())
