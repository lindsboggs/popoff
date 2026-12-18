"""Always-on Debug Flight Recorder: bounded async JSONL timeline + frame capture/annotation + rolling size pruning.

Hot-path guarantees:
* ``record()`` and ``save_frame()`` never do disk I/O, JSON encoding, redaction, or Pillow decoding on the caller's
  thread. They append to bounded in-memory queues under a short lock and return immediately; if a queue is full,
  items are dropped/coalesced and counted instead of blocking clicks or voice.
* ``capture_async()`` runs ``capture_fn`` (``GrimSource.capture_sync``, which never steals focus or hides the HUD)
  on a single background thread. If a capture is already in-flight, new requests skip cleanly without queueing up.
* ``save_candidates()`` (the full AT-SPI candidate list a Tier-1 decider call saw) only enqueues the caller's list;
  dict conversion, redaction, and the ``candidates/*.json`` sidecar write all happen on the writer thread, and the
  ``decider.candidates`` event that references the sidecar keeps ``events.jsonl`` compact.
* Every serialized line written to ``events.jsonl`` and ``daemon.log`` passes through ``creds.redact()``.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ..core.types import Frame, GPoint, GRect
from ..models.creds import REDACTED, redact

DEFAULT_MAX_MB = 500.0
DEFAULT_DEBUG_MAX_SIDE = 960
DEFAULT_EVENT_QUEUE = 1024
DEFAULT_FRAME_QUEUE = 16
CANDIDATES_SCHEMA = "popoff.decider_candidates/1"

_SENSITIVE_KEYS = frozenset({
    "password", "passwd", "pwd", "passphrase", "passcode", "master_password",
    "secret", "client_secret", "api_secret", "token", "access_token", "refresh_token",
    "id_token", "session_token", "auth_token", "csrf_token", "private_key",
    "api_key", "apikey", "authorization", "cookie", "set-cookie", "cvv", "ssn", "pin", "pin_code",
})

_SENSITIVE_FIELD_RE = re.compile(
    r"(?i)\b(password|passwd|passphrase|passcode|pin|secret|token|api[-_ ]?key|cvv|ssn|credit[-_ ]?card|"
    r"vault|2fa|otp|mfa|security[-_ ]?code|master[-_ ]?key|1password|bitwarden|keepassxc|pinentry)\b"
)
_TYPE_DESC_RE = re.compile(r"""(\btype\s+)(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")""")

_PEM_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_KV_SECRET_RE = re.compile(
    r'(?i)("?(?:password|passwd|pwd|passphrase|passcode|master_password|secret|client_secret|access_token|'
    r'refresh_token|id_token|session_token|auth_token|private_key|csrf_token|cookie|set-cookie|cvv|ssn)"?'
    r'\s*[:=]\s*"?(?:bearer\s+)?)[^\s,"\'}\]]+'
)
_PHRASE_SECRET_RE = re.compile(
    r"(?i)\b((?:my\s+|the\s+|master\s+)?(?:password|passphrase|passcode|pin\s+code|secret\s+key|api\s+key)"
    r"\s+(?:is|:|=)\s*[\"']?)[^\s,\"'}\]]+"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-+/=]{12,}")
_TOKEN_RES = (
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{12,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
)


def _env_flag(name: str, default: bool, env: dict[str, str] | None = None) -> bool:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default


def redact_sensitive(text: object) -> str:
    """Redact registered credentials plus common password, secret, JWT, and token patterns."""
    s = redact(text)
    s = _PEM_KEY_RE.sub(REDACTED, s)
    s = _KV_SECRET_RE.sub(lambda m: m.group(1) + REDACTED, s)
    s = _PHRASE_SECRET_RE.sub(lambda m: m.group(1) + REDACTED, s)
    s = _BEARER_RE.sub(lambda m: m.group(1) + REDACTED, s)
    for pat in _TOKEN_RES:
        s = pat.sub(REDACTED, s)
    return s


def _is_sensitive_type_dict(d: dict[str, Any], *, redact_typed_text: bool) -> bool:
    if (d.get("kind") != "type" and d.get("op") != "type") or "text" not in d:
        return False
    if redact_typed_text or bool(d.get("sensitive")):
        return True
    if "password" in str(d.get("field_role", "")).lower():
        return True
    hint = " ".join(str(d.get(k) or "") for k in ("field_name", "target", "label", "window_class", "window_title"))
    return bool(hint.strip() and _SENSITIVE_FIELD_RE.search(hint))


def _redact_steps(steps: list[Any], *, redact_typed_text: bool) -> list[Any]:
    out: list[Any] = []
    prev_sensitive_target = False
    for item in steps:
        if isinstance(item, dict):
            op = item.get("op")
            if op == "type" and (prev_sensitive_target or _is_sensitive_type_dict(item, redact_typed_text=redact_typed_text)):
                scrubbed = dict(item)
                scrubbed["text"] = REDACTED
                scrubbed["redacted"] = True
                if "summary" in scrubbed:
                    scrubbed["summary"] = f"{scrubbed.get('mode', 'type')} {REDACTED}"
                out.append(_redact_obj(scrubbed, redact_typed_text=redact_typed_text))
                prev_sensitive_target = False
                continue
            target_hint = " ".join(str(item.get(k) or "") for k in ("target", "label"))
            prev_sensitive_target = bool(
                op in ("click", "double_click", "triple_click", "hover", "focus")
                and _SENSITIVE_FIELD_RE.search(target_hint)
            )
        else:
            prev_sensitive_target = False
        out.append(_redact_obj(item, redact_typed_text=redact_typed_text))
    return out


def default_debug_dir(env: dict[str, str] | None = None) -> Path:
    src = os.environ if env is None else env
    state = src.get("XDG_STATE_HOME")
    base = Path(state).expanduser() if state else Path.home() / ".local" / "state"
    return base / "popoff" / "debug"


def _wall_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _scrub_type_descriptions_str(text: str, *, redact_all: bool) -> str:
    """Scrub ``type '...'`` / ``type "..."`` step descriptions in ``did`` / ``prompt`` text."""
    if "type " not in text:
        return text
    if redact_all:
        return _TYPE_DESC_RE.sub(rf"\1'{REDACTED}'", text)
    # Default mode: scrub any type '...' that follows or shares a line/clause with a sensitive field/window
    out_lines: list[str] = []
    prev_sensitive = False
    for line in text.splitlines(keepends=True):
        if _TYPE_DESC_RE.search(line):
            parts = line.split(", ")
            new_parts: list[str] = []
            clause_sensitive = prev_sensitive
            for part in parts:
                if _TYPE_DESC_RE.search(part):
                    if clause_sensitive or _SENSITIVE_FIELD_RE.search(part):
                        part = _TYPE_DESC_RE.sub(rf"\1'{REDACTED}'", part)
                    clause_sensitive = False
                else:
                    clause_sensitive = bool(_SENSITIVE_FIELD_RE.search(part))
                new_parts.append(part)
            out_lines.append(", ".join(new_parts))
            prev_sensitive = clause_sensitive
        else:
            out_lines.append(line)
            if line.strip():
                prev_sensitive = bool(_SENSITIVE_FIELD_RE.search(line))
    return "".join(out_lines)


def _redact_did_list(items: list[Any], *, redact_typed_text: bool) -> list[Any]:
    out: list[Any] = []
    prev_sensitive = False
    for item in items:
        if isinstance(item, str):
            s = item
            if _TYPE_DESC_RE.search(s):
                if redact_typed_text or prev_sensitive or _SENSITIVE_FIELD_RE.search(s):
                    s = _TYPE_DESC_RE.sub(rf"\1'{REDACTED}'", s)
                prev_sensitive = False
            else:
                prev_sensitive = bool(_SENSITIVE_FIELD_RE.search(s))
            out.append(redact_sensitive(s))
        else:
            prev_sensitive = False
            out.append(_redact_obj(item, redact_typed_text=redact_typed_text))
    return out


def _redact_obj(obj: Any, *, redact_typed_text: bool = False) -> Any:
    if isinstance(obj, str):
        return redact_sensitive(obj)
    if isinstance(obj, dict):
        if _is_sensitive_type_dict(obj, redact_typed_text=redact_typed_text):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                rk = redact_sensitive(str(k))
                if k == "text":
                    out[rk] = REDACTED
                elif k == "summary":
                    mode = str(obj.get("mode") or "type")
                    out[rk] = f"{mode} {REDACTED}"
                else:
                    out[rk] = _redact_obj(v, redact_typed_text=redact_typed_text)
            out["redacted"] = True
            return out
        out = {}
        for k, v in obj.items():
            ks = str(k)
            rk = redact_sensitive(ks)
            if ks.lower() in _SENSITIVE_KEYS and isinstance(v, str) and v:
                out[rk] = REDACTED
            elif ks == "steps" and isinstance(v, list):
                out[rk] = _redact_steps(v, redact_typed_text=redact_typed_text)
            elif ks == "did" and isinstance(v, list):
                out[rk] = _redact_did_list(v, redact_typed_text=redact_typed_text)
            elif ks in ("prompt", "history", "results") and isinstance(v, str):
                out[rk] = redact_sensitive(_scrub_type_descriptions_str(v, redact_all=redact_typed_text))
            elif ks in ("prompt", "history", "results") and isinstance(v, list):
                out[rk] = _redact_did_list(v, redact_typed_text=redact_typed_text)
            elif redact_typed_text and isinstance(v, str) and _TYPE_DESC_RE.search(v):
                out[rk] = redact_sensitive(_scrub_type_descriptions_str(v, redact_all=True))
            else:
                out[rk] = _redact_obj(v, redact_typed_text=redact_typed_text)
        return out
    if isinstance(obj, (list, tuple)):
        return [_redact_obj(v, redact_typed_text=redact_typed_text) for v in obj]
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    return redact_sensitive(str(obj))


def _serialize_event(ev: dict[str, Any], *, redact_typed_text: bool = False) -> str:
    clean = _redact_obj(ev, redact_typed_text=redact_typed_text)
    line = json.dumps(clean, ensure_ascii=False, separators=(",", ":"))
    return redact_sensitive(line)


def _open_0600(path: Path, mode: str = "a") -> Any:
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if "a" in mode else os.O_TRUNC)
    fd = os.open(path, flags, 0o600)
    with contextlib.suppress(OSError):
        os.fchmod(fd, 0o600)
    if "b" in mode:
        return os.fdopen(fd, mode)
    return os.fdopen(fd, mode, encoding="utf-8", errors="backslashreplace")


def _write_bytes_0600(path: Path, data: bytes) -> None:
    with _open_0600(path, "wb") as f:
        f.write(data)


def annotate_frame(frame: Frame, bbox: GRect | None = None, point: GPoint | None = None,
                   label: str = "", quality: int = 85) -> bytes:
    """Draw the resolved target bbox and click-point crosshair onto a copy of ``frame.jpeg``."""
    im = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)

    def _clamp_x(v: float) -> int:
        return max(0, min(w - 1, int(round(v))))

    def _clamp_y(v: float) -> int:
        return max(0, min(h - 1, int(round(v))))

    box_px: tuple[int, int, int, int] | None = None
    if bbox is not None and frame.crop.w > 0 and frame.crop.h > 0:
        x0, y0 = frame.to_image(GPoint(bbox.x, bbox.y))
        x1, y1 = frame.to_image(GPoint(bbox.x2, bbox.y2))
        bx0, bx1 = sorted((_clamp_x(x0), _clamp_x(x1)))
        by0, by1 = sorted((_clamp_y(y0), _clamp_y(y1)))
        box_px = (bx0, by0, bx1, by1)
        # Double stroke: dark halo + bright cyan-green box so it pops on both light and dark UIs
        draw.rectangle([max(0, bx0 - 1), max(0, by0 - 1), min(w - 1, bx1 + 1), min(h - 1, by1 + 1)],
                       outline=(0, 0, 0), width=4)
        draw.rectangle([bx0, by0, bx1, by1], outline=(0, 230, 140), width=2)

    pt = point or (bbox.center if bbox is not None else None)
    pt_px: tuple[int, int] | None = None
    if pt is not None and frame.crop.w > 0 and frame.crop.h > 0:
        px_f, py_f = frame.to_image(pt)
        px, py = _clamp_x(px_f), _clamp_y(py_f)
        pt_px = (px, py)
        arm = max(10, min(22, min(w, h) // 30))
        r = max(5, min(10, arm // 2))
        # Dark halo
        draw.line([(max(0, px - arm), py), (min(w - 1, px + arm), py)], fill=(0, 0, 0), width=5)
        draw.line([(px, max(0, py - arm)), (px, min(h - 1, py + arm))], fill=(0, 0, 0), width=5)
        draw.ellipse([px - r - 1, py - r - 1, px + r + 1, py + r + 1], outline=(0, 0, 0), width=4)
        # Bright red-orange crosshair + center dot
        draw.line([(max(0, px - arm), py), (min(w - 1, px + arm), py)], fill=(255, 55, 55), width=2)
        draw.line([(px, max(0, py - arm)), (px, min(h - 1, py + arm))], fill=(255, 55, 55), width=2)
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(255, 220, 40), width=2)
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(255, 55, 55))

    clean_label = redact_sensitive(label).strip()
    if clean_label:
        tag = clean_label[:64]
        font = ImageFont.load_default()
        try:
            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
        except Exception:  # noqa: BLE001
            tw, th = len(tag) * 6, 12
        anchor_x = box_px[0] if box_px else (pt_px[0] + 12 if pt_px else 8)
        anchor_y = (box_px[1] - th - 8) if box_px else (pt_px[1] - th - 12 if pt_px else 8)
        if anchor_y < 4:
            anchor_y = (box_px[3] + 4) if box_px else (pt_px[1] + 12 if pt_px else 4)
        tx = max(4, min(max(4, w - tw - 10), anchor_x))
        ty = max(4, min(max(4, h - th - 10), anchor_y))
        draw.rectangle([tx - 3, ty - 2, min(w - 1, tx + tw + 4), min(h - 1, ty + th + 3)],
                       fill=(15, 15, 18), outline=(0, 230, 140), width=1)
        draw.text((tx, ty), tag, fill=(255, 255, 255), font=font)

    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality)
    return out.getvalue()


def dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
            for name in filenames:
                fp = os.path.join(dirpath, name)
                with contextlib.suppress(OSError):
                    st = os.lstat(fp)
                    if not os.path.islink(fp):
                        total += st.st_size
    except OSError:
        return total
    return total


def list_sessions(root: Path) -> list[Path]:
    """Return session subdirectories sorted oldest-first."""
    if not root.is_dir():
        return []
    entries: list[tuple[int, str, Path]] = []
    for p in root.iterdir():
        if p.name == "latest" or p.name.startswith(".") or p.is_symlink() or not p.is_dir():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        entries.append((st.st_mtime_ns, p.name, p))
    entries.sort(key=lambda t: (t[0], t[1]))
    return [p for _, _, p in entries]


@dataclass
class PruneReport:
    removed_sessions: list[str] = field(default_factory=list)
    removed_frames: int = 0
    freed_bytes: int = 0
    remaining_bytes: int = 0


def _refresh_latest_symlink(root: Path) -> None:
    link = root / "latest"
    if not link.is_symlink():
        return
    try:
        if link.exists():
            return
    except OSError:
        pass
    sessions = list_sessions(root)
    if sessions:
        with contextlib.suppress(OSError):
            _atomic_symlink(link, sessions[-1].name)
    else:
        with contextlib.suppress(OSError):
            link.unlink()


def _atomic_symlink(link: Path, target: str) -> None:
    tmp = link.parent / f".latest.{os.getpid()}.{threading.get_ident()}"
    with contextlib.suppress(OSError):
        tmp.unlink()
    os.symlink(target, tmp)
    os.replace(tmp, link)


def prune_sessions(root: Path, max_mb: float = DEFAULT_MAX_MB, keep: Path | None = None,
                   keep_count: int = 0) -> PruneReport:
    """Prune oldest debug sessions in ``root`` until total size <= ``max_mb`` MB.

    ``keep`` (the active session) is never deleted as a directory; if ``keep`` alone exceeds ``max_mb`` after all
    other sessions are removed, its oldest ``frames/*.jpg`` files are pruned so a 24/7 session still respects the cap.
    """
    rep = PruneReport()
    sessions = list_sessions(root)
    if not sessions:
        return rep
    max_bytes = max(0, int(max_mb * 1024 * 1024))
    keep_resolved = keep.resolve() if keep is not None else None
    protected: set[Path] = set()
    if keep_resolved is not None:
        protected.add(keep_resolved)
    if keep_count > 0:
        for p in sessions[-keep_count:]:
            protected.add(p.resolve())

    sizes = {p: dir_size_bytes(p) for p in sessions}
    total = sum(sizes.values())
    for p in sessions:
        if total <= max_bytes:
            break
        if p.resolve() in protected:
            continue
        sz = sizes[p]
        shutil.rmtree(p, ignore_errors=True)
        if not p.exists():
            rep.removed_sessions.append(p.name)
            rep.freed_bytes += sz
            total -= sz

    # If the active session alone still exceeds max_bytes, trim its oldest frames (never deleting events.jsonl).
    if total > max_bytes and keep_resolved is not None and keep_resolved.is_dir():
        frames_dir = keep_resolved / "frames"
        if frames_dir.is_dir():
            files: list[tuple[int, str, Path, int]] = []
            for fp in frames_dir.iterdir():
                if not fp.is_file():
                    continue
                with contextlib.suppress(OSError):
                    st = fp.stat()
                    files.append((st.st_mtime_ns, fp.name, fp, st.st_size))
            files.sort(key=lambda t: (t[0], t[1]))
            for _mt, _nm, fp, sz in files:
                if total <= max_bytes:
                    break
                with contextlib.suppress(OSError):
                    fp.unlink()
                    rep.removed_frames += 1
                    rep.freed_bytes += sz
                    total -= sz

    rep.remaining_bytes = max(0, total)
    _refresh_latest_symlink(root)
    return rep


def clean_sessions(root: Path, *, max_mb: float | None = None, keep_count: int = 1,
                   remove_all: bool = False) -> PruneReport:
    """Manual cleanup for ``popoff debug clean``."""
    if max_mb is not None:
        latest = (root / "latest").resolve() if (root / "latest").exists() else None
        return prune_sessions(root, max_mb=max_mb, keep=None if remove_all else latest,
                              keep_count=0 if remove_all else keep_count)
    rep = PruneReport()
    sessions = list_sessions(root)
    if not sessions:
        return rep
    keep_set: set[Path] = set()
    if not remove_all:
        link = root / "latest"
        with contextlib.suppress(OSError):
            if link.exists():
                keep_set.add(link.resolve())
        if keep_count > 0:
            for p in sessions[-keep_count:]:
                keep_set.add(p.resolve())
    total = 0
    for p in sessions:
        sz = dir_size_bytes(p)
        if p.resolve() in keep_set:
            total += sz
            continue
        shutil.rmtree(p, ignore_errors=True)
        if not p.exists():
            rep.removed_sessions.append(p.name)
            rep.freed_bytes += sz
        else:
            total += dir_size_bytes(p)
    rep.remaining_bytes = total
    _refresh_latest_symlink(root)
    return rep


@dataclass
class RecorderStats:
    events_written: int = 0
    events_dropped: int = 0
    events_coalesced: int = 0
    write_errors: int = 0
    frames_written: int = 0
    frames_dropped: int = 0
    captures_skipped: int = 0
    captures_failed: int = 0
    prunes: int = 0
    candidates_written: int = 0
    candidates_dropped: int = 0


@dataclass
class _FrameJob:
    raw_name: str
    ann_name: str | None
    frame: Frame
    bbox: GRect | None
    point: GPoint | None
    label: str
    tag: str
    turn_id: int | None
    epoch: int
    emit_event: bool


@dataclass
class _CandidatesJob:
    name: str
    candidates: list[Any]  # core.types.Candidate (converted to dicts on the writer thread)
    tag: str
    instruction: str
    model: str
    app: str
    window: GRect | None
    private: bool
    redact_values: bool  # ``redact_typed_text`` captured at enqueue time
    ts: str
    mono_ms: float
    turn_id: int | None
    epoch: int


def _candidate_dict(c: Any, *, private: bool, redact_values: bool) -> dict[str, Any]:
    d = c.to_json() if hasattr(c, "to_json") else dict(c)
    if private:  # privacy-policy window (password manager, banking...): keep geometry/roles, drop every label
        for k in ("name", "value", "context"):
            if d.get(k):
                d[k] = REDACTED
        return d
    # the reader puts the enclosing row/form label ("API Key", "PIN") in ``context`` while the entry itself is
    # often unnamed, so the label that marks a secret field can live in either place
    labels = f"{d.get('name') or ''} {d.get('context') or ''}"
    sensitive = "password" in str(d.get("role") or "").lower() or bool(_SENSITIVE_FIELD_RE.search(labels))
    if d.get("value") and (redact_values or sensitive):
        d["value"] = REDACTED
    return d


@dataclass
class _CaptureJob:
    tag: str
    rect: GRect | None
    bbox: GRect | None
    point: GPoint | None
    label: str
    turn_id: int | None
    epoch: int


class _StderrMirror:
    """Tee ``sys.stderr`` to both the real stderr and the recorder's ``daemon.log`` + ``events.jsonl``."""

    def __init__(self, orig: Any, recorder: FlightRecorder) -> None:
        self._orig = orig
        self._rec = recorder
        self._buf = ""
        self._lock = threading.Lock()
        self._in_write = threading.local()

    def write(self, s: str) -> int:
        n = self._orig.write(s)
        with contextlib.suppress(Exception):
            self._orig.flush()
        if getattr(self._in_write, "busy", False) or not s:
            return n
        self._in_write.busy = True
        try:
            with self._lock:
                self._buf += s
                while "\n" in self._buf:
                    line, self._buf = self._buf.split("\n", 1)
                    if line:
                        self._rec.log_stderr(line)
        finally:
            self._in_write.busy = False
        return n

    def flush(self) -> None:
        with contextlib.suppress(Exception):
            self._orig.flush()
        with self._lock:
            if self._buf:
                line, self._buf = self._buf, ""
                self._rec.log_stderr(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


class FlightRecorder:
    """Always-on async flight recorder with bounded queues and rolling pruning."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        enabled: bool = True,
        max_mb: float = DEFAULT_MAX_MB,
        event_queue_size: int = DEFAULT_EVENT_QUEUE,
        frame_queue_size: int = DEFAULT_FRAME_QUEUE,
        prune_interval_s: float = 60.0,
        epoch_fn: Callable[[], int] | None = None,
        capture_fn: Callable[[GRect, int], Frame] | None = None,
        rect_fn: Callable[[], GRect | None] | None = None,
        session_name: str | None = None,
        debug_max_side: int = DEFAULT_DEBUG_MAX_SIDE,
        auto_start: bool = True,
        record_frames: bool | None = None,
        redact_typed_text: bool | None = None,
    ) -> None:
        self.enabled = enabled
        self.record_frames = _env_flag("POPOFF_DEBUG_FRAMES", True) if record_frames is None else bool(record_frames)
        self.redact_typed_text = (
            _env_flag("POPOFF_DEBUG_REDACT_TYPED", False) if redact_typed_text is None else bool(redact_typed_text)
        )
        self.root = (root or default_debug_dir()).expanduser()
        self.max_mb = max_mb
        self.prune_interval_s = prune_interval_s
        self.epoch_fn = epoch_fn
        self.capture_fn = capture_fn
        self.rect_fn = rect_fn
        self.debug_max_side = debug_max_side
        self._session_name = session_name
        self.stats = RecorderStats()
        self._t0 = time.monotonic()
        self._turn_seq = 0
        self._turn_id: int | None = None
        self._frame_seq = 0
        self._cands_seq = 0
        self._seq_lock = threading.Lock()
        self._started = False
        self._closed = False

        self.session_dir: Path | None = None
        self.events_path: Path | None = None
        self.daemon_log_path: Path | None = None
        self.frames_dir: Path | None = None
        self.candidates_dir: Path | None = None

        self._event_q: deque[tuple[str, Any]] = deque()
        self._frame_q: deque[_FrameJob] = deque()
        self._event_max = max(1, event_queue_size)
        self._frame_max = max(1, frame_queue_size)
        self._cond = threading.Condition()
        self._stop = False
        self._writing = False
        self._writer: threading.Thread | None = None

        self._cap_lock = threading.Lock()
        self._cap_busy = False
        self._cap_job: _CaptureJob | None = None
        self._cap_event = threading.Event()
        self._capturer: threading.Thread | None = None

        self._orig_stderr: Any = None
        self._orig_excepthook: Any = None
        self._orig_thread_excepthook: Any = None
        self._loop_hooks: list[tuple[asyncio.AbstractEventLoop, Any]] = []

        if self.enabled and auto_start:
            self.start()

    def start(self) -> Path | None:
        """Create the session directory, update ``latest``, and start the background threads (idempotent)."""
        if not self.enabled or self._closed:
            return None
        if self._started:
            return self.session_dir
        self._started = True
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.root, 0o700)
        name = self._session_name or f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        self.session_dir = self.root / name
        self.session_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.session_dir, 0o700)
        self.candidates_dir = self.session_dir / "candidates"  # created lazily by the writer on first sidecar
        self.frames_dir = self.session_dir / "frames"
        self.frames_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.frames_dir, 0o700)
        self.events_path = self.session_dir / "events.jsonl"
        self.daemon_log_path = self.session_dir / "daemon.log"
        # Touch files with 0600 immediately so inspection tools always find them
        _open_0600(self.events_path, "a").close()
        _open_0600(self.daemon_log_path, "a").close()
        with contextlib.suppress(OSError):
            _atomic_symlink(self.root / "latest", self.session_dir.name)

        self._writer = threading.Thread(target=self._writer_loop, name="popoff-debug-writer", daemon=True)
        self._writer.start()
        self._capturer = threading.Thread(target=self._capture_loop, name="popoff-debug-capture", daemon=True)
        self._capturer.start()
        return self.session_dir

    # ── turn & epoch helpers ──
    def _epoch(self, override: int | None = None) -> int:
        if override is not None:
            return override
        if self.epoch_fn is not None:
            with contextlib.suppress(Exception):
                return int(self.epoch_fn())
        return 0

    @property
    def turn_id(self) -> int | None:
        return self._turn_id

    def next_turn(self) -> int:
        with self._seq_lock:
            self._turn_seq += 1
            self._turn_id = self._turn_seq
            return self._turn_seq

    def clear_turn(self, turn_id: int | None = None) -> None:
        with self._seq_lock:
            if turn_id is None or self._turn_id == turn_id:
                self._turn_id = None

    def _next_frame_names(self, tag: str, turn_id: int | None, annotated: bool) -> tuple[str, str | None]:
        with self._seq_lock:
            self._frame_seq += 1
            seq = self._frame_seq
        tpart = f"t{turn_id:03d}" if turn_id is not None else "t000"
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:24] or "frame"
        base = f"{seq:04d}-{tpart}-{safe}"
        return f"{base}.jpg", (f"{base}-annotated.jpg" if annotated else None)

    # ── hot-path non-blocking APIs ──
    def record(self, kind: str, *, epoch: int | None = None, turn_id: int | None = None,
               **data: Any) -> bool:
        if not self.enabled or self._closed:
            return False
        ev = {
            "ts": _wall_iso(),
            "mono_ms": round((time.monotonic() - self._t0) * 1000, 1),
            "epoch": self._epoch(epoch),
            "turn_id": self._turn_id if turn_id is None else turn_id,
            "kind": kind,
            "data": data,
        }
        with self._cond:
            if self._stop:
                return False
            # Coalesce rapid partial transcripts if queue is already carrying an identical kind at the tail
            if kind == "voice.partial" and self._event_q and self._event_q[-1][0] == "event" \
                    and self._event_q[-1][1].get("kind") == "voice.partial" \
                    and self._event_q[-1][1]["data"].get("utt_id") == data.get("utt_id"):
                self._event_q[-1] = ("event", ev)
                self.stats.events_coalesced += 1
                self._cond.notify()
                return True
            if len(self._event_q) >= self._event_max:
                self.stats.events_dropped += 1
                return False
            self._event_q.append(("event", ev))
            self._cond.notify()
            return True

    def save_candidates(self, candidates: list[Any], *, tag: str = "decide", instruction: str = "",
                        model: str = "", app: str = "", window: GRect | None = None, private: bool = False,
                        turn_id: int | None = None, epoch: int | None = None) -> str | None:
        """Enqueue the full candidate list of one Tier-1 decider call for an async sidecar write.

        Returns the sidecar's session-relative path (``candidates/<seq>-t<turn>-<tag>.json``) immediately, for the
        caller's event record; ``None`` when the recorder is off/closed or the queue is full (nothing is written).
        The writer emits a ``decider.candidates`` event (or ``decider.candidates_write_error``) naming the file.
        ``private`` (window matched the privacy policy) keeps only ids/roles/rects/states; with
        ``redact_typed_text`` every ``value`` is redacted; password/secret-looking fields never keep their value.
        """
        if not self.enabled or self._closed or not self._started:
            return None
        tid = self._turn_id if turn_id is None else turn_id
        with self._seq_lock:
            self._cands_seq += 1
            seq = self._cands_seq
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tag)[:24] or "decide"
        name = f"{seq:04d}-t{tid if tid is not None else 0:03d}-{safe}.json"
        job = _CandidatesJob(name, list(candidates), tag, instruction, model, app, window, bool(private),
                             self.redact_typed_text, _wall_iso(), round((time.monotonic() - self._t0) * 1000, 1),
                             tid, self._epoch(epoch))
        with self._cond:
            if self._stop:
                return None
            if len(self._event_q) >= self._event_max:
                self.stats.candidates_dropped += 1
                return None
            self._event_q.append(("candidates", job))
            self._cond.notify()
        return f"candidates/{name}"

    def log_stderr(self, line: str) -> None:
        if not self.enabled or self._closed:
            return
        ts = _wall_iso()
        mono = round((time.monotonic() - self._t0) * 1000, 1)
        ep = self._epoch()
        tid = self._turn_id
        with self._cond:
            if self._stop:
                return
            if len(self._event_q) >= self._event_max:
                self.stats.events_dropped += 1
                return
            self._event_q.append(("stderr", (ts, mono, ep, tid, line)))
            self._cond.notify()

    def record_exception(self, where: str, exc: BaseException, *, epoch: int | None = None,
                         turn_id: int | None = None, **extra: Any) -> None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.record("error", epoch=epoch, turn_id=turn_id, where=where,
                    exc_type=type(exc).__name__, message=str(exc), traceback=tb, **extra)
        self.log_stderr(f"[{where}] {type(exc).__name__}: {exc}\n{tb.rstrip()}")

    def save_frame(self, tag: str, frame: Frame, *, bbox: GRect | None = None, point: GPoint | None = None,
                   label: str = "", turn_id: int | None = None, epoch: int | None = None,
                   emit_event: bool = True) -> tuple[str | None, str | None]:
        """Enqueue an already-captured ``Frame`` for async disk write (+ annotated copy if bbox/point given).

        Returns ``(raw_filename, annotated_filename)`` immediately (or ``(None, None)`` if disabled or dropped).
        """
        if not self.enabled or self._closed or not self.record_frames:
            return None, None
        tid = self._turn_id if turn_id is None else turn_id
        ep = self._epoch(epoch)
        want_ann = bbox is not None or point is not None
        raw_name, ann_name = self._next_frame_names(tag, tid, want_ann)
        job = _FrameJob(raw_name, ann_name, frame, bbox, point, label, tag, tid, ep, emit_event)
        with self._cond:
            if self._stop:
                return None, None
            if len(self._frame_q) >= self._frame_max:
                self.stats.frames_dropped += 1
                return None, None
            self._frame_q.append(job)
            self._cond.notify()
        return raw_name, ann_name

    def capture_async(self, tag: str, rect: GRect | None = None, *, bbox: GRect | None = None,
                      point: GPoint | None = None, label: str = "", turn_id: int | None = None,
                      epoch: int | None = None) -> bool:
        """Schedule a non-blocking background debug capture. Skips cleanly if one is already in-flight."""
        if not self.enabled or self._closed or not self.record_frames or self.capture_fn is None:
            return False
        with self._cap_lock:
            if self._cap_busy:
                self.stats.captures_skipped += 1
                return False
            self._cap_busy = True
            self._cap_job = _CaptureJob(
                tag=tag, rect=rect, bbox=bbox, point=point, label=label,
                turn_id=self._turn_id if turn_id is None else turn_id,
                epoch=self._epoch(epoch),
            )
        self._cap_event.set()
        return True

    # ── stderr & exception mirroring ──
    def install_hooks(self, *, stderr: bool = True) -> None:
        if not self.enabled:
            return
        if stderr and self._orig_stderr is None:
            self._orig_stderr = sys.stderr
            sys.stderr = _StderrMirror(self._orig_stderr, self)  # type: ignore[assignment]
        if self._orig_excepthook is None:
            self._orig_excepthook = sys.excepthook

            def _sys_hook(exc_type: type[BaseException], exc: BaseException, tb: Any) -> None:
                with contextlib.suppress(Exception):
                    self.record_exception("uncaught", exc)
                    self.flush(timeout=1.0)
                if self._orig_excepthook is not None:
                    self._orig_excepthook(exc_type, exc, tb)

            sys.excepthook = _sys_hook
        if self._orig_thread_excepthook is None:
            self._orig_thread_excepthook = threading.excepthook

            def _thr_hook(args: threading.ExceptHookArgs) -> None:
                if args.exc_value is not None:
                    with contextlib.suppress(Exception):
                        name = args.thread.name if args.thread else "thread"
                        self.record_exception(f"thread:{name}", args.exc_value)
                if self._orig_thread_excepthook is not None:
                    self._orig_thread_excepthook(args)

            threading.excepthook = _thr_hook

    def install_loop_handler(self, loop: asyncio.AbstractEventLoop) -> None:
        if not self.enabled:
            return
        prev = loop.get_exception_handler()

        def _handler(lp: asyncio.AbstractEventLoop, ctx: dict[str, Any]) -> None:
            exc = ctx.get("exception")
            msg = str(ctx.get("message") or "asyncio error")
            with contextlib.suppress(Exception):
                if isinstance(exc, BaseException):
                    self.record_exception("asyncio", exc, context_message=msg)
                else:
                    self.record("error", where="asyncio", message=msg)
                    self.log_stderr(f"[asyncio] {msg}")
            if prev is not None:
                prev(lp, ctx)
            else:
                lp.default_exception_handler(ctx)

        loop.set_exception_handler(_handler)
        self._loop_hooks.append((loop, prev))

    def uninstall_hooks(self) -> None:
        if self._orig_stderr is not None:
            with contextlib.suppress(Exception):
                if isinstance(sys.stderr, _StderrMirror):
                    sys.stderr.flush()
            sys.stderr = self._orig_stderr
            self._orig_stderr = None
        if self._orig_excepthook is not None:
            sys.excepthook = self._orig_excepthook
            self._orig_excepthook = None
        if self._orig_thread_excepthook is not None:
            threading.excepthook = self._orig_thread_excepthook
            self._orig_thread_excepthook = None
        for lp, prev in self._loop_hooks:
            with contextlib.suppress(Exception):
                if not lp.is_closed():
                    lp.set_exception_handler(prev)
        self._loop_hooks.clear()

    # ── background workers ──
    def _capture_loop(self) -> None:
        while True:
            self._cap_event.wait()
            self._cap_event.clear()
            if self._stop:
                return
            with self._cap_lock:
                job, self._cap_job = self._cap_job, None
            if job is None:
                continue
            try:
                rect = job.rect
                if rect is None and self.rect_fn is not None:
                    rect = self.rect_fn()
                if rect is not None and self.capture_fn is not None:
                    frame = self.capture_fn(rect, self.debug_max_side)
                    if frame is not None:
                        self.save_frame(
                            job.tag, frame, bbox=job.bbox, point=job.point, label=job.label,
                            turn_id=job.turn_id, epoch=job.epoch, emit_event=True,
                        )
            except Exception as e:  # noqa: BLE001
                self.stats.captures_failed += 1
                self.record("frame.capture_error", epoch=job.epoch, turn_id=job.turn_id,
                            tag=job.tag, error=f"{type(e).__name__}: {e}")
            finally:
                with self._cap_lock:
                    self._cap_busy = False

    def _writer_loop(self) -> None:
        assert self.events_path is not None and self.daemon_log_path is not None and self.frames_dir is not None
        # Initial startup prune off the main thread
        with contextlib.suppress(Exception):
            prune_sessions(self.root, max_mb=self.max_mb, keep=self.session_dir)
            self.stats.prunes += 1
        last_prune = time.monotonic()

        ev_file = _open_0600(self.events_path, "a")
        log_file = _open_0600(self.daemon_log_path, "a")
        try:
            while True:
                events_batch: list[tuple[str, Any]] = []
                frame_job: _FrameJob | None = None
                with self._cond:
                    if not self._event_q and not self._frame_q and not self._stop:
                        wait = max(0.05, self.prune_interval_s - (time.monotonic() - last_prune))
                        self._cond.wait(timeout=wait)
                    while self._event_q:
                        events_batch.append(self._event_q.popleft())
                    if self._frame_q:
                        frame_job = self._frame_q.popleft()
                    stopping = self._stop and not self._event_q and not self._frame_q
                    self._writing = bool(events_batch or frame_job is not None)

                try:
                    if events_batch:
                        ev_lines: list[str] = []
                        log_lines: list[str] = []
                        for item_kind, payload in events_batch:
                            try:
                                if item_kind == "event":
                                    ev_lines.append(
                                        _serialize_event(payload, redact_typed_text=self.redact_typed_text) + "\n"
                                    )
                                elif item_kind == "candidates":
                                    ev_lines.append(self._write_candidates(payload) + "\n")
                                elif item_kind == "stderr":
                                    ts, mono, ep, tid, line = payload
                                    red = redact_sensitive(line)
                                    log_lines.append(f"{ts} {red}\n")
                                    ev_lines.append(_serialize_event({
                                        "ts": ts, "mono_ms": mono, "epoch": ep, "turn_id": tid,
                                        "kind": "daemon.stderr", "data": {"text": red},
                                    }, redact_typed_text=self.redact_typed_text) + "\n")
                            except Exception:  # noqa: BLE001 - one bad event never kills the writer
                                self.stats.write_errors += 1
                        if ev_lines:
                            try:
                                ev_file.writelines(ev_lines)
                                ev_file.flush()
                                self.stats.events_written += len(ev_lines)
                            except Exception:  # noqa: BLE001 - transient I/O or encode error
                                self.stats.write_errors += len(ev_lines)
                        if log_lines:
                            try:
                                log_file.writelines(log_lines)
                                log_file.flush()
                            except Exception:  # noqa: BLE001
                                self.stats.write_errors += len(log_lines)

                    if frame_job is not None:
                        try:
                            self._process_frame(frame_job, ev_file)
                        except Exception:  # noqa: BLE001
                            self.stats.write_errors += 1
                finally:
                    if events_batch or frame_job is not None:
                        with self._cond:
                            self._writing = False
                            self._cond.notify_all()

                now = time.monotonic()
                if now - last_prune >= self.prune_interval_s:
                    with contextlib.suppress(Exception):
                        prune_sessions(self.root, max_mb=self.max_mb, keep=self.session_dir)
                        self.stats.prunes += 1
                    last_prune = now

                if stopping and not events_batch and frame_job is None:
                    break
        finally:
            with self._cond:
                self._writing = False
                self._cond.notify_all()
            with contextlib.suppress(Exception):
                ev_file.flush()
                ev_file.close()
            with contextlib.suppress(Exception):
                log_file.flush()
                log_file.close()

    def _write_candidates(self, job: _CandidatesJob) -> str:
        """Writer thread: write one candidate sidecar (0600, redacted) and return the serialized event line."""
        assert self.candidates_dir is not None
        rel = f"candidates/{job.name}"
        base = {"ts": job.ts, "mono_ms": job.mono_ms, "epoch": job.epoch, "turn_id": job.turn_id}
        try:
            cands = [_candidate_dict(c, private=job.private, redact_values=job.redact_values)
                     for c in job.candidates]
            doc = {
                "schema": CANDIDATES_SCHEMA, **base, "tag": job.tag, "instruction": job.instruction,
                "model": job.model, "app": job.app, "window": job.window.as_list() if job.window else None,
                "private": job.private, "count": len(cands), "candidates": cands,
            }
            body = _serialize_event(doc, redact_typed_text=job.redact_values)
            self.candidates_dir.mkdir(mode=0o700, exist_ok=True)
            _write_bytes_0600(self.candidates_dir / job.name, body.encode("utf-8", "backslashreplace"))
            self.stats.candidates_written += 1
            ev = {**base, "kind": "decider.candidates",
                  "data": {"file": rel, "tag": job.tag, "model": job.model, "count": len(cands),
                           "bytes": len(body), "private": job.private}}
        except Exception as e:  # noqa: BLE001 - a failed sidecar never kills the writer or the event timeline
            self.stats.write_errors += 1
            ev = {**base, "kind": "decider.candidates_write_error",
                  "data": {"file": rel, "tag": job.tag, "count": len(job.candidates),
                           "error": f"{type(e).__name__}: {e}"}}
        return _serialize_event(ev, redact_typed_text=self.redact_typed_text)

    def _process_frame(self, job: _FrameJob, ev_file: Any) -> None:
        assert self.frames_dir is not None
        raw_path = self.frames_dir / job.raw_name
        saved_ann: str | None = None
        try:
            _write_bytes_0600(raw_path, job.frame.jpeg)
            if job.ann_name is not None:
                ann_bytes = annotate_frame(job.frame, bbox=job.bbox, point=job.point, label=job.label)
                _write_bytes_0600(self.frames_dir / job.ann_name, ann_bytes)
                saved_ann = job.ann_name
            self.stats.frames_written += 1
            if job.emit_event:
                ev = {
                    "ts": _wall_iso(),
                    "mono_ms": round((time.monotonic() - self._t0) * 1000, 1),
                    "epoch": job.epoch,
                    "turn_id": job.turn_id,
                    "kind": "frame.saved",
                    "data": {
                        "tag": job.tag,
                        "file": job.raw_name,
                        "annotated": saved_ann,
                        "crop": job.frame.crop.as_list(),
                        "size": [job.frame.img_w, job.frame.img_h],
                        "bbox": job.bbox.as_list() if job.bbox is not None else None,
                        "point": [job.point.x, job.point.y] if job.point is not None else None,
                    },
                }
                ev_file.write(_serialize_event(ev, redact_typed_text=self.redact_typed_text) + "\n")
                ev_file.flush()
                self.stats.events_written += 1
        except Exception as e:  # noqa: BLE001
            err_ev = {
                "ts": _wall_iso(),
                "mono_ms": round((time.monotonic() - self._t0) * 1000, 1),
                "epoch": job.epoch,
                "turn_id": job.turn_id,
                "kind": "frame.write_error",
                "data": {"tag": job.tag, "file": job.raw_name, "error": f"{type(e).__name__}: {e}"},
            }
            with contextlib.suppress(Exception):
                ev_file.write(_serialize_event(err_ev, redact_typed_text=self.redact_typed_text) + "\n")
                ev_file.flush()

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait up to ``timeout`` seconds for queued events, frames, and any in-flight capture to drain."""
        if not self.enabled or not self._started or self._closed:
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._cap_lock:
                cap_busy = self._cap_busy
            with self._cond:
                empty = not self._event_q and not self._frame_q and not self._writing
            if empty and not cap_busy:
                return True
            time.sleep(0.01)
        return False

    def close(self, timeout: float = 2.0) -> None:
        if self._closed:
            return
        self.uninstall_hooks()
        if not self.enabled or not self._started:
            self._closed = True
            return
        # Let any in-flight capture finish briefly before stopping writer so its frame lands
        self.flush(timeout=min(0.5, timeout))
        self._closed = True
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._cap_event.set()
        if self._capturer is not None:
            self._capturer.join(timeout=max(0.1, timeout / 2))
        if self._writer is not None:
            self._writer.join(timeout=max(0.1, timeout))
