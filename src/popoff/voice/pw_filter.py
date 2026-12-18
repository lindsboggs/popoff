"""Scoped OS-level PipeWire noise suppression + acoustic echo cancellation for PopOff's mic capture.

Runs an ephemeral client-mode ``pipewire -c <temp.conf>`` process loading ``libpipewire-module-echo-cancel`` with
``aec/libspa-aec-webrtc`` and ``monitor.mode = true``:

* **Zero system mutation:** never writes to ``~/.config/pipewire/``, never creates a virtual sink (``monitor.mode``
  passively taps the default sink's monitor for AEC reference), and marks its output ``Audio/Source/Internal`` with
  ``priority.session = 0`` so WirePlumber never promotes it as the default source or clutters desktop mixers.
* **Natural voice dynamics for ``LoudnessGate``:** enables WebRTC high-pass filter (hum/rumble removal), WebRTC noise
  suppression (steady fan/room noise), and WebRTC AEC, while disabling WebRTC AGC (``webrtc.gain_control = false``) so
  automatic gain never pumps room noise into the loudness gate or crushes soft speech.
* **Clean lifecycle:** unique per-instance node names, deterministic readiness check via ``pw-dump Node``, and full
  process-group + temp-file teardown on ``stop()``, startup error, cancellation, or interpreter exit.
"""
from __future__ import annotations

import asyncio
import atexit
import contextlib
import ctypes
import json
import os
import re
import secrets
import shutil
import signal
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .gate import FRAME_MS, RATE

AUDIO_FILTER_ENV = "POPOFF_AUDIO_FILTER"
ECHO_CANCEL_MODULE_NAME = "libpipewire-module-echo-cancel.so"
WEBRTC_AEC_REL_PATH = Path("aec") / "libspa-aec-webrtc.so"
TEMP_DIR_PREFIX = "popoff-pw-filter-"
_STALE_DIR_RE = re.compile(rf"^{re.escape(TEMP_DIR_PREFIX)}(\d+)-")
_PR_SET_PDEATHSIG = 1

# Resolve libc.prctl once in the parent process (never inside a post-fork preexec_fn).
_PRCTL: Callable[..., int] | None = None
if sys.platform.startswith("linux"):
    try:
        _libc = ctypes.CDLL("libc.so.6", use_errno=False)
        _prctl_fn = _libc.prctl
        _prctl_fn.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        _prctl_fn.restype = ctypes.c_int
        _PRCTL = _prctl_fn
    except OSError:
        _PRCTL = None


def make_pdeathsig_preexec(sig: int = signal.SIGTERM) -> Callable[[], None] | None:
    """Return a post-fork ``preexec_fn`` that asks Linux to send ``sig`` if the parent dies (even on ``SIGKILL``).

    Captures ``parent_pid`` before ``fork()`` and re-checks ``os.getppid()`` immediately after ``prctl()`` to close
    the race window where the parent died between ``fork()`` and ``prctl()``.
    """
    prctl = _PRCTL
    if prctl is None:
        return None
    parent_pid = os.getpid()

    def _preexec() -> None:
        prctl(_PR_SET_PDEATHSIG, sig, 0, 0, 0)
        if os.getppid() != parent_pid:
            os._exit(1)

    return _preexec


def _pid_is_dead(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    # Treat unreaped zombie processes as dead so orphaned dirs from crashed children are swept promptly.
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
        rparen = stat.rfind(")")
        if rparen != -1 and stat[rparen + 2 : rparen + 3] == "Z":
            return True
    except OSError:
        pass
    return False


def sweep_stale_filter_dirs(base_dir: Path | None = None) -> list[Path]:
    """Remove orphaned ``popoff-pw-filter-<pid>-*`` directories owned by the current user whose creator PID is dead."""
    root = base_dir if base_dir is not None else Path(tempfile.gettempdir())
    my_uid = os.getuid()
    my_pid = os.getpid()
    removed: list[Path] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return removed

    for entry in entries:
        m = _STALE_DIR_RE.match(entry.name)
        if not m:
            continue
        try:
            st = entry.lstat()
        except OSError:
            continue
        if entry.is_symlink() or not entry.is_dir() or st.st_uid != my_uid:
            continue
        owner_pid = int(m.group(1))
        if owner_pid == my_pid or not _pid_is_dead(owner_pid):
            continue
        shutil.rmtree(entry, ignore_errors=True)
        if not entry.exists():
            removed.append(entry)
    return removed

DEFAULT_MODULE_DIRS: tuple[Path, ...] = (
    Path("/usr/lib/pipewire-0.3"),
    Path("/usr/lib64/pipewire-0.3"),
    Path("/usr/lib/x86_64-linux-gnu/pipewire-0.3"),
    Path("/usr/lib/aarch64-linux-gnu/pipewire-0.3"),
)
DEFAULT_SPA_DIRS: tuple[Path, ...] = (
    Path("/usr/lib/spa-0.2"),
    Path("/usr/lib64/spa-0.2"),
    Path("/usr/lib/x86_64-linux-gnu/spa-0.2"),
    Path("/usr/lib/aarch64-linux-gnu/spa-0.2"),
)

_OFF_VALUES = frozenset({"0", "off", "false", "no", "none", "raw", "disable", "disabled"})
_READY_POLL_INTERVAL_S = 0.02
_DEFAULT_READY_TIMEOUT_S = 1.5
_PW_DUMP_TIMEOUT_S = 0.5


class PipeWireFilterError(RuntimeError):
    """Raised when the scoped PipeWire echo-cancel / noise-suppression filter fails to start."""


@dataclass(frozen=True)
class PipeWireFilterSupport:
    """Result of a strictly read-only probe for PipeWire echo-cancel / WebRTC noise-suppression support."""

    available: bool
    pipewire_bin: str | None
    pw_dump_bin: str | None
    echo_cancel_module: Path | None
    webrtc_plugin: Path | None
    reason: str


def parse_audio_filter_mode(
    env: Mapping[str, str] | None = None,
    override: bool | Literal["auto", "off"] | None = None,
) -> Literal["auto", "off"]:
    """Resolve whether PipeWire noise/echo filtering is enabled (``auto``) or explicitly disabled (``off``)."""
    if override is False or override == "off":
        return "off"
    if override is True or override == "auto":
        return "auto"
    src = env if env is not None else os.environ
    raw = str(src.get(AUDIO_FILTER_ENV, "")).strip().lower()
    if raw in _OFF_VALUES:
        return "off"
    return "auto"


def _search_dirs(env: Mapping[str, str], env_var: str, defaults: Sequence[Path]) -> list[Path]:
    dirs: list[Path] = []
    extra = env.get(env_var, "").strip()
    if extra:
        for part in extra.split(os.pathsep):
            if part:
                dirs.append(Path(part))
    dirs.extend(defaults)
    return dirs


def _find_library(dirs: Sequence[Path], rel_path: Path | str) -> Path | None:
    for base in dirs:
        candidate = base / rel_path
        if candidate.is_file():
            return candidate
    return None


def probe_pipewire_filter_support(
    env: Mapping[str, str] | None = None,
    *,
    which_fn: Callable[[str], str | None] | None = None,
    module_dirs: Sequence[Path] | None = None,
    spa_dirs: Sequence[Path] | None = None,
) -> PipeWireFilterSupport:
    """Read-only check for ``pipewire``, ``libpipewire-module-echo-cancel.so``, and ``aec/libspa-aec-webrtc.so``."""
    src = env if env is not None else os.environ
    if which_fn is not None:
        which = which_fn
    else:
        path_val = src.get("PATH")
        which = lambda tool: shutil.which(tool, path=path_val)  # noqa: E731

    pw_bin = which("pipewire")
    pw_dump_bin = which("pw-dump")
    mod_candidates = list(module_dirs) if module_dirs is not None else _search_dirs(
        src, "PIPEWIRE_MODULE_DIR", DEFAULT_MODULE_DIRS
    )
    spa_candidates = list(spa_dirs) if spa_dirs is not None else _search_dirs(
        src, "SPA_PLUGIN_DIR", DEFAULT_SPA_DIRS
    )
    echo_mod = _find_library(mod_candidates, ECHO_CANCEL_MODULE_NAME)
    webrtc_lib = _find_library(spa_candidates, WEBRTC_AEC_REL_PATH)

    missing: list[str] = []
    if not pw_bin:
        missing.append("pipewire binary")
    if echo_mod is None:
        missing.append(ECHO_CANCEL_MODULE_NAME)
    if webrtc_lib is None:
        missing.append(str(WEBRTC_AEC_REL_PATH))

    if missing:
        return PipeWireFilterSupport(
            available=False,
            pipewire_bin=pw_bin,
            pw_dump_bin=pw_dump_bin,
            echo_cancel_module=echo_mod,
            webrtc_plugin=webrtc_lib,
            reason=f"missing {', '.join(missing)}",
        )
    return PipeWireFilterSupport(
        available=True,
        pipewire_bin=pw_bin,
        pw_dump_bin=pw_dump_bin,
        echo_cancel_module=echo_mod,
        webrtc_plugin=webrtc_lib,
        reason="libpipewire-module-echo-cancel + aec/libspa-aec-webrtc ready",
    )


def pipewire_socket_path(env: Mapping[str, str]) -> Path | None:
    """Return the reachable PipeWire socket path from ``env``, or ``None`` if no runtime dir/socket is present.

    Intentionally does NOT fall back to ``/run/user/$UID`` when both ``PIPEWIRE_RUNTIME_DIR`` and ``XDG_RUNTIME_DIR``
    are absent, preventing isolated unit tests with minimal ``env`` from touching a live desktop PipeWire daemon.
    """
    remote = env.get("PIPEWIRE_REMOTE", "").strip() or "pipewire-0"
    remote_path = Path(remote)
    if remote_path.is_absolute():
        return remote_path if remote_path.exists() else None
    runtime_dir = env.get("PIPEWIRE_RUNTIME_DIR", "").strip() or env.get("XDG_RUNTIME_DIR", "").strip()
    if not runtime_dir:
        return None
    sock = Path(runtime_dir) / remote
    return sock if sock.exists() else None


def _spa_bool(v: bool) -> str:
    return "true" if v else "false"


def _spa_str(v: str) -> str:
    # SPA/PipeWire JSON-superset string syntax matches JSON string escaping.
    return json.dumps(v)


def render_echo_cancel_config(
    *,
    source_name: str,
    capture_name: str,
    monitor_name: str,
    capture_target: str | None = None,
    rate: int = RATE,
    latency_samples: int = RATE * FRAME_MS // 1000,
    high_pass_filter: bool = True,
    noise_suppression: bool = True,
    gain_control: bool = False,
    voice_detection: bool = False,
    transient_suppression: bool = False,
) -> str:
    """Render a standalone client-mode PipeWire config running ``libpipewire-module-echo-cancel``."""
    capture_lines = [
        f"                node.name = {_spa_str(capture_name)}",
        '                node.description = "PopOff noise-filter mic"',
        "                node.passive = true",
    ]
    if capture_target is not None:
        capture_lines.append(f"                target.object = {_spa_str(capture_target)}")
    capture_block = "\n".join(capture_lines)

    return (
        "# Scoped PopOff PipeWire noise-suppression + echo-cancellation filter (auto-generated).\n"
        "context.properties = {\n"
        "    log.level = 0\n"
        "}\n"
        "\n"
        "context.spa-libs = {\n"
        "    audio.convert.* = audioconvert/libspa-audioconvert\n"
        "    support.*       = support/libspa-support\n"
        "}\n"
        "\n"
        "context.modules = [\n"
        "    { name = libpipewire-module-rt\n"
        "      flags = [ ifexists nofail ]\n"
        "    }\n"
        "    { name = libpipewire-module-protocol-native }\n"
        "    { name = libpipewire-module-client-node }\n"
        "    { name = libpipewire-module-adapter }\n"
        "    { name = libpipewire-module-echo-cancel\n"
        "      args = {\n"
        "          library.name = aec/libspa-aec-webrtc\n"
        "          monitor.mode = true\n"
        f"          audio.rate = {int(rate)}\n"
        "          audio.channels = 1\n"
        "          audio.position = [ MONO ]\n"
        f"          node.latency = {int(latency_samples)}/{int(rate)}\n"
        "          aec.args = {\n"
        f"              webrtc.high_pass_filter = {_spa_bool(high_pass_filter)}\n"
        f"              webrtc.noise_suppression = {_spa_bool(noise_suppression)}\n"
        f"              webrtc.gain_control = {_spa_bool(gain_control)}\n"
        f"              webrtc.voice_detection = {_spa_bool(voice_detection)}\n"
        f"              webrtc.transient_suppression = {_spa_bool(transient_suppression)}\n"
        "          }\n"
        "          capture.props = {\n"
        f"{capture_block}\n"
        "          }\n"
        "          sink.props = {\n"
        f"                node.name = {_spa_str(monitor_name)}\n"
        '                node.description = "PopOff echo-cancel reference"\n'
        "                node.passive = true\n"
        "          }\n"
        "          source.props = {\n"
        f"                node.name = {_spa_str(source_name)}\n"
        '                node.description = "PopOff filtered mic"\n'
        '                media.class = "Audio/Source/Internal"\n'
        "                priority.session = 0\n"
        "                node.virtual = true\n"
        "          }\n"
        "      }\n"
        "    }\n"
        "]\n"
    )


async def _pw_node_exists(source_name: str, env: dict[str, str], pw_dump_bin: str) -> bool:
    """Check via ``pw-dump Node`` whether ``source_name`` is registered in PipeWire."""
    try:
        proc = await asyncio.create_subprocess_exec(
            pw_dump_bin,
            "Node",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            stdin=asyncio.subprocess.DEVNULL,
            env=env,
        )
    except OSError:
        return False
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), _PW_DUMP_TIMEOUT_S)
    except asyncio.TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        return False
    if proc.returncode != 0 or not stdout:
        return False
    try:
        objs = json.loads(stdout.decode("utf-8", errors="replace"))
    except ValueError:
        return False
    if not isinstance(objs, list):
        return False
    for obj in objs:
        if not isinstance(obj, dict):
            continue
        props = (obj.get("info") or {}).get("props")
        if isinstance(props, dict) and props.get("node.name") == source_name:
            return True
    return False


class PipeWireAudioFilter:
    """Manages an ephemeral ``pipewire -c <temp.conf>`` echo-cancel + noise-suppression process."""

    def __init__(
        self,
        env: dict[str, str],
        *,
        capture_target: str | None = None,
        rate: int = RATE,
        latency_samples: int = RATE * FRAME_MS // 1000,
        pipewire_bin: str = "pipewire",
        pw_dump_bin: str | None = "pw-dump",
        ready_timeout_s: float = _DEFAULT_READY_TIMEOUT_S,
        ready_check: Callable[[str], asyncio.Future[bool] | object] | None = None,
        temp_root: Path | None = None,
    ) -> None:
        token = f"{os.getpid()}-{secrets.token_hex(4)}"
        self.env = dict(env)
        self.capture_target = capture_target
        self.rate = rate
        self.latency_samples = latency_samples
        self.pipewire_bin = pipewire_bin
        self.pw_dump_bin = pw_dump_bin
        self.ready_timeout_s = ready_timeout_s
        self._ready_check = ready_check
        self.temp_root = temp_root
        self.source_name = f"popoff-aec-src-{token}"
        self.capture_name = f"popoff-aec-cap-{token}"
        self.monitor_name = f"popoff-aec-mon-{token}"
        self.proc: asyncio.subprocess.Process | None = None
        self.temp_dir: Path | None = None
        self.config_path: Path | None = None
        self._atexit_cb: Callable[[], None] | None = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def render_config(self) -> str:
        return render_echo_cancel_config(
            source_name=self.source_name,
            capture_name=self.capture_name,
            monitor_name=self.monitor_name,
            capture_target=self.capture_target,
            rate=self.rate,
            latency_samples=self.latency_samples,
        )

    def _register_atexit(self) -> None:
        if self._atexit_cb is not None:
            return

        def _cleanup() -> None:
            p = self.proc
            if p is not None and p.returncode is None:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(p.pid, signal.SIGTERM)
            td = self.temp_dir
            if td is not None:
                shutil.rmtree(td, ignore_errors=True)

        self._atexit_cb = _cleanup
        atexit.register(_cleanup)

    def _unregister_atexit(self) -> None:
        cb, self._atexit_cb = self._atexit_cb, None
        if cb is not None:
            with contextlib.suppress(Exception):
                atexit.unregister(cb)

    def _cleanup_temp_dir(self) -> None:
        td, self.temp_dir = self.temp_dir, None
        self.config_path = None
        if td is not None:
            shutil.rmtree(td, ignore_errors=True)

    async def start(self) -> str:
        """Start the scoped filter process and wait until ``source_name`` is ready in PipeWire."""
        if self.running:
            return self.source_name

        sweep_stale_filter_dirs(self.temp_root)
        td = Path(
            tempfile.mkdtemp(
                prefix=f"{TEMP_DIR_PREFIX}{os.getpid()}-",
                dir=str(self.temp_root) if self.temp_root is not None else None,
            )
        )
        self.temp_dir = td
        conf_path = td / "echo-cancel.conf"
        self.config_path = conf_path
        self._register_atexit()

        try:
            conf_path.write_text(self.render_config(), encoding="utf-8")
            self.proc = await asyncio.create_subprocess_exec(
                self.pipewire_bin,
                "-c",
                str(conf_path),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                stdin=asyncio.subprocess.DEVNULL,
                env=self.env,
                start_new_session=True,
                preexec_fn=make_pdeathsig_preexec(signal.SIGTERM),
            )
            await self._wait_until_ready()
            return self.source_name
        except BaseException:
            await self.stop()
            raise

    async def _wait_until_ready(self) -> None:
        p = self.proc
        if p is None:
            raise PipeWireFilterError("PipeWire filter process did not start")
        deadline = time.monotonic() + self.ready_timeout_s

        if self._ready_check is None and not self.pw_dump_bin:
            # Fallback when pw-dump isn't installed: brief settle + liveness check.
            await asyncio.sleep(min(0.15, self.ready_timeout_s))
            if p.returncode is not None:
                raise PipeWireFilterError(f"PipeWire echo-cancel filter exited early (code={p.returncode})")
            return

        while True:
            if p.returncode is not None:
                raise PipeWireFilterError(f"PipeWire echo-cancel filter exited early (code={p.returncode})")
            if self._ready_check is not None:
                res = self._ready_check(self.source_name)
                ready = bool(await res) if asyncio.iscoroutine(res) or isinstance(res, asyncio.Future) else bool(res)
            else:
                assert self.pw_dump_bin is not None
                ready = await _pw_node_exists(self.source_name, self.env, self.pw_dump_bin)
            if ready:
                if p.returncode is not None:
                    raise PipeWireFilterError(f"PipeWire echo-cancel filter exited during init (code={p.returncode})")
                return
            if time.monotonic() >= deadline:
                raise PipeWireFilterError(
                    f"Timed out waiting {self.ready_timeout_s:.2f}s for PipeWire source {self.source_name!r}"
                )
            await asyncio.sleep(_READY_POLL_INTERVAL_S)

    async def stop(self) -> None:
        """Terminate the scoped filter process group and delete its temp config directory."""
        p, self.proc = self.proc, None
        try:
            if p is not None and p.returncode is None:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(p.pid, signal.SIGTERM)
                try:
                    await asyncio.wait_for(p.wait(), 1.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(p.pid, signal.SIGKILL)
                    with contextlib.suppress(Exception):
                        await p.wait()
        finally:
            self._cleanup_temp_dir()
            self._unregister_atexit()
