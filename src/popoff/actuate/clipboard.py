"""Clipboard paste for long text without clobbering the user's clipboard.

``wl-copy --paste-once`` is *not* used: clipboard-history watchers (``wl-paste --watch``) count as a paste and would
consume it. Instead: snapshot the current selection (every MIME type, binary included), serve our text from a
foreground ``wl-copy`` for the duration, then restore the snapshot (or clear, if the clipboard was empty).
"""
from __future__ import annotations

import contextlib
import os
import selectors
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from ..core.session import Session

PREFERRED = ("image/png", "text/plain;charset=utf-8", "text/plain", "UTF8_STRING", "STRING", "TEXT")


def wl_copy(args: list[str], env: dict[str, str], data: bytes | None = None, timeout: float = 2.0) -> int:
    r = subprocess.run(args, input=data if data is not None else b"", stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=timeout, env=env)
    return r.returncode


TEXT_TYPES = ("text/plain;charset=utf-8", "text/plain", "UTF8_STRING", "STRING", "TEXT", "text/html")
READ_MAX_BYTES = 16384
READ_TIMEOUT_S = 0.6
SNAPSHOT_MAX_BYTES = 5 * 1024 * 1024  # cap binary clipboard snapshot at 5 MiB so huge screenshots never stall TypeText
SNAPSHOT_TIMEOUT_S = 1.0
_SKIP_RESTORE = object()  # sentinel: snapshot skipped (oversize/timeout) — never wipe clipboard with wl-copy --clear


@dataclass
class ClipText:
    """A read-only look at the clipboard (``primary=False``) or the primary selection (what is highlighted)."""

    text: str
    primary: bool = False
    mime: str = ""
    truncated: bool = False
    note: str = ""  # "empty" / "non-text (image/png)" / "timed out" / "wl-paste failed"

    def describe(self, max_chars: int = 1500) -> str:
        what = "selection" if self.primary else "clipboard"
        if self.note:
            return f"{what}: ({self.note})"
        body = self.text[:max_chars]
        cut = "…" if self.truncated or len(self.text) > max_chars else ""
        return f'{what} ({len(self.text)} chars): "{body}{cut}"'


def read_capped(args: list[str], env: dict[str, str], max_bytes: int, timeout_s: float) -> tuple[int | None, bytes, bool]:
    """Run ``args`` and read at most ``max_bytes`` of stdout within ``timeout_s`` (a stuck or huge clipboard source
    can't stall the planner or flood memory). Returns (exit code or None if killed, data, truncated)."""
    p = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    assert p.stdout is not None
    fd = p.stdout.fileno()
    buf = bytearray()
    truncated = False
    deadline = time.monotonic() + timeout_s
    sel = selectors.DefaultSelector()
    sel.register(fd, selectors.EVENT_READ)
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                p.kill()
                p.wait()
                return None, bytes(buf), truncated
            if not sel.select(left):
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf += chunk
            if len(buf) > max_bytes:
                truncated = True
                del buf[max_bytes:]
                p.kill()
                break
        try:
            code = p.wait(timeout=max(0.05, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            code = None
        return (0 if truncated else code), bytes(buf), truncated
    finally:
        sel.close()
        p.stdout.close()


class Clipboard:
    def __init__(self, session: Session, *, restore_delay_s: float = 0.12,
                 snapshot_max_bytes: int = SNAPSHOT_MAX_BYTES,
                 snapshot_timeout_s: float = SNAPSHOT_TIMEOUT_S) -> None:
        self.session = session
        self.restore_delay_s = max(0.0, float(restore_delay_s))
        self.snapshot_max_bytes = max(1, int(snapshot_max_bytes))
        self.snapshot_timeout_s = max(0.05, float(snapshot_timeout_s))
        self._paste_lock = threading.RLock()
        self._active_proc: subprocess.Popen | None = None
        self._restore_timer: threading.Timer | None = None
        self._saved_snap: Any = None
        self._has_saved_snap = False
        self._last_snapshot_skipped = False
        self._paste_gen = 0

    def _run(self, args: list[str], data: bytes | None = None, timeout: float = 2.0) -> subprocess.CompletedProcess:
        return subprocess.run(args, input=data, capture_output=True, timeout=timeout, env=self.session.child_env())

    def _copy(self, args: list[str], data: bytes | None = None, timeout: float = 2.0) -> int:
        """Run ``wl-copy``. It forks a daemon that keeps serving the selection and that daemon inherits stderr
        (wl-clipboard 2.3 only re-points stdin/stdout), so capturing its output would wait for an EOF that never
        comes until the timeout: send stdout/stderr to /dev/null and only wait for the parent to exit."""
        return wl_copy(args, self.session.child_env(), data, timeout)

    def snapshot(self, *, max_bytes: int | None = None,
                 timeout_s: float | None = None) -> tuple[str, bytes] | None:
        self._last_snapshot_skipped = False
        limit = self.snapshot_max_bytes if max_bytes is None else max(1, int(max_bytes))
        tlim = self.snapshot_timeout_s if timeout_s is None else max(0.05, float(timeout_s))
        try:
            r = self._run(["wl-paste", "--list-types"], timeout=tlim)
        except (subprocess.TimeoutExpired, OSError):
            self._last_snapshot_skipped = True
            return None
        if r.returncode != 0:
            return None  # empty clipboard
        types = [t.strip() for t in r.stdout.decode(errors="replace").splitlines() if t.strip()]
        if not types:
            return None
        mime = next((t for t in PREFERRED if t in types), types[0])
        try:
            code, data, truncated = read_capped(
                ["wl-paste", "--no-newline", "--type", mime], self.session.child_env(), limit, tlim,
            )
        except OSError:
            self._last_snapshot_skipped = True
            return None
        if code is None or truncated:
            # Timed out or exceeded byte cap: mark skipped so callers never wipe the user's clipboard with --clear.
            self._last_snapshot_skipped = True
            return None
        if code != 0:
            return None
        return mime, data

    def read_selection(self, primary: bool = False, max_bytes: int = READ_MAX_BYTES,
                       timeout_s: float = READ_TIMEOUT_S) -> ClipText:
        """Read-only clipboard / primary-selection text for the planner ("summarize what I just copied"): text types
        only, at most ``max_bytes``, bounded by ``timeout_s``. Never changes the selection."""
        env = self.session.child_env()
        sel = ["--primary"] if primary else []
        try:
            r = subprocess.run(["wl-paste", "--list-types", *sel], capture_output=True, timeout=timeout_s, env=env)
        except subprocess.TimeoutExpired:
            return ClipText("", primary, note="timed out")
        except OSError as e:
            return ClipText("", primary, note=f"wl-paste failed: {e}")
        if r.returncode != 0:
            return ClipText("", primary, note="empty")
        types = [t.strip() for t in r.stdout.decode(errors="replace").splitlines() if t.strip()]
        if any(t.lower() == "x-kde-passwordmanagerhint" for t in types):
            return ClipText("", primary, note="password manager secret redacted")
        mime = next((t for t in TEXT_TYPES if t in types), "")
        if not mime:
            return ClipText("", primary, note=f"non-text ({types[0]})" if types else "empty")
        try:
            code, data, trunc = read_capped(["wl-paste", "--no-newline", *sel, "--type", mime], env, max_bytes,
                                            timeout_s)
        except OSError as e:
            return ClipText("", primary, mime, note=f"wl-paste failed: {e}")
        if code is None:
            return ClipText(data.decode(errors="replace"), primary, mime, True, note="" if data else "timed out")
        if code != 0:
            return ClipText("", primary, mime, note="empty")
        return ClipText(data.decode(errors="replace"), primary, mime, trunc, note="" if data else "empty")

    def read_text(self) -> str:
        r = self._run(["wl-paste", "--no-newline"])
        return r.stdout.decode(errors="replace") if r.returncode == 0 else ""

    def _serve(self, data: bytes, mime: str) -> subprocess.Popen:
        p = subprocess.Popen(["wl-copy", "--foreground", "--type", mime], stdin=subprocess.PIPE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=self.session.child_env())
        assert p.stdin is not None
        p.stdin.write(data)
        p.stdin.close()
        return p

    def restore(self, snap: tuple[str, bytes] | None) -> None:
        if snap is None:
            self._copy(["wl-copy", "--clear"])
            return
        mime, data = snap
        self._copy(["wl-copy", "--type", mime], data=data)

    @staticmethod
    def _stop_proc(proc: subprocess.Popen | None) -> None:
        if proc is None:
            return
        with contextlib.suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=0.5)

    def _finish_async_restore(self, gen: int) -> None:
        # Hold _paste_lock across both proc teardown and clipboard restore so a concurrent paste can never
        # snapshot PopOff's own text mid-restore OR have a stale restore clobber the new paste's wl-copy.
        with self._paste_lock:
            if gen != self._paste_gen:
                return
            proc, self._active_proc = self._active_proc, None
            self._restore_timer = None
            has_snap = self._has_saved_snap
            snap, self._saved_snap = self._saved_snap, None
            self._has_saved_snap = False
            self._stop_proc(proc)
            if has_snap and snap is not _SKIP_RESTORE:
                with contextlib.suppress(Exception):
                    self.restore(snap)

    def flush_restore(self) -> None:
        """Immediately execute any pending async clipboard restore (e.g. on shutdown or in tests)."""
        with self._paste_lock:
            timer, self._restore_timer = self._restore_timer, None
            proc, self._active_proc = self._active_proc, None
            self._paste_gen += 1
            has_snap = self._has_saved_snap
            snap, self._saved_snap = self._saved_snap, None
            self._has_saved_snap = False
            if timer is not None:
                timer.cancel()
            self._stop_proc(proc)
            if has_snap and snap is not _SKIP_RESTORE:
                with contextlib.suppress(Exception):
                    self.restore(snap)

    def paste_async_restore(self, text: str, emit_paste: Callable[[], None],
                            restore_delay_s: float | None = None) -> None:
        """Serve ``text``, emit the paste chord, and schedule clipboard restore asynchronously.

        Eliminates the fixed 120 ms synchronous sleep on the actuator lock while keeping clipboard integrity:
        serialized with ``_finish_async_restore`` so back-to-back pastes within or right at the restore
        boundary preserve the user's original saved snapshot and a prior restore can never clobber a new paste.
        """
        delay = self.restore_delay_s if restore_delay_s is None else max(0.0, float(restore_delay_s))
        with self._paste_lock:
            old_timer, self._restore_timer = self._restore_timer, None
            old_proc, self._active_proc = self._active_proc, None
            self._paste_gen += 1
            gen = self._paste_gen
            if old_timer is not None:
                old_timer.cancel()
            if old_proc is not None:
                self._stop_proc(old_proc)
            if not self._has_saved_snap:
                self._last_snapshot_skipped = False
                snap = self.snapshot()
                self._saved_snap = _SKIP_RESTORE if self._last_snapshot_skipped else snap
                self._has_saved_snap = True
            proc = self._serve(text.encode(), "text/plain;charset=utf-8")
            try:
                for _ in range(50):
                    if self.read_text() == text:
                        break
                    time.sleep(0.002)
                emit_paste()
            except BaseException:
                self._stop_proc(proc)
                has_snap = self._has_saved_snap
                snap, self._saved_snap = self._saved_snap, None
                self._has_saved_snap = False
                if has_snap and snap is not _SKIP_RESTORE:
                    with contextlib.suppress(Exception):
                        self.restore(snap)
                raise
            if delay <= 0:
                self._active_proc = proc
                self._finish_async_restore(gen)
                return
            timer = threading.Timer(delay, self._finish_async_restore, args=(gen,))
            timer.daemon = True
            self._active_proc = proc
            self._restore_timer = timer
            timer.start()

    @contextlib.contextmanager
    def holding(self, text: str) -> Iterator[None]:
        self.flush_restore()
        self._last_snapshot_skipped = False
        snap = self.snapshot()
        skip_restore = self._last_snapshot_skipped
        proc = self._serve(text.encode(), "text/plain;charset=utf-8")
        try:
            # wl-copy owns the selection once it has read stdin; confirm before pasting
            for _ in range(50):
                if self.read_text() == text:
                    break
                time.sleep(0.002)
            yield
        finally:
            self._stop_proc(proc)
            if not skip_restore:
                self.restore(snap)
