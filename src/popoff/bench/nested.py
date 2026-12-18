"""Isolated nested desktop for Lane A capture + Lane B closed loop. Nothing in it can reach the host session:

* private ``XDG_RUNTIME_DIR`` (short ``/tmp/pp-XXXX``, 0700) -> private Wayland sockets, Hyprland IPC, AT-SPI bus;
* private session ``dbus-daemon`` (host ``DBUS_SESSION_BUS_ADDRESS``, ``DISPLAY``, ``WAYLAND_DISPLAY``,
  ``HYPRLAND_INSTANCE_SIGNATURE``, ``AT_SPI_BUS_ADDRESS`` are all scrubbed: the env is built from scratch);
* ``LIBSEAT_BACKEND=seatd`` (absent socket) so nested Hyprland never even asks logind for the host seat/DRM;
* headless Sway (``WLR_BACKENDS=headless``, no libinput) as an invisible parent, ``BindClampProxy`` in between,
  Hyprland nested on top with three headless outputs mirroring an L-shaped multi-monitor layout (incl. rotated monitors);
* Xwayland off (no shared ``/tmp/.X11-unix`` locks); a11y registry started explicitly on the private a11y bus
  (dbus-broker can't systemd-activate it without a systemd user manager, by design).
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from ..core.session import Session
from ..wayland.proxy import BindClampProxy

# Multi-monitor L-shaped test layout: ultrawide 5120x1440 @0,600 + two rotated 2560x1440 portrait monitors
LAYOUT = [
    ("HEADLESS-2", "5120x1440@60", "0x600", 0),
    ("HEADLESS-3", "2560x1440@60", "5120x0", 1),
    ("HEADLESS-4", "2560x1440@60", "6560x0", 1),
]

HYPR_CONFIG = """
hl.monitor({{ output = "WAYLAND-1", disabled = true }})
{monitors}
hl.config({{
  xwayland = {{ enabled = false }},
  misc = {{ disable_hyprland_logo = true, disable_splash_rendering = true, disable_watchdog_warning = true,
           disable_autoreload = true, focus_on_activate = true }},
  animations = {{ enabled = false }},
  input = {{ follow_mouse = 1 }},
  general = {{ gaps_in = 4, gaps_out = 12, border_size = 2 }},
  decoration = {{ rounding = 0 }},
}})
hl.window_rule({{ name = "suppress-maximize-events", match = {{ class = ".*" }}, suppress_event = "maximize" }})
"""

APP_ENV = {"GNOME_ACCESSIBILITY": "1", "QT_LINUX_ACCESSIBILITY_ALWAYS_ON": "1", "QT_ACCESSIBILITY": "1",
           "ACCESSIBILITY_ENABLED": "1", "GDK_BACKEND": "wayland", "QT_QPA_PLATFORM": "wayland",
           "NO_AT_BRIDGE": "0", "MANGOHUD": "0", "DISABLE_MANGOHUD": "1"}


class NestedError(RuntimeError):
    pass


def _wait(pred, timeout: float, what: str, step: float = 0.05, proc: subprocess.Popen | None = None):  # noqa: ANN001, ANN201
    """Poll ``pred`` until it returns something truthy (returned). ``proc``: fail at once if it died meanwhile."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        r = pred()
        if r:
            return r
        if proc is not None and proc.poll() is not None:
            raise NestedError(f"{what}: {proc.args[0]} exited ({proc.returncode}) before it came up")
        time.sleep(step)
    raise NestedError(f"timed out waiting for {what}")


def _json(text: str):  # noqa: ANN202
    """hyprctl -j output, or None while it is still empty / partial (right after .socket.sock appears, Hyprland
    can answer before its instance list is ready)."""
    try:
        return json.loads(text) if text.strip() else None
    except json.JSONDecodeError:
        return None


class NestedDesktop:
    def __init__(self) -> None:
        self.rt = Path(tempfile.mkdtemp(prefix="pp-", dir="/tmp"))
        os.chmod(self.rt, 0o700)
        self.procs: list[subprocess.Popen] = []
        self.proxy: BindClampProxy | None = None
        self.session: Session | None = None
        self.a11y_bus = ""
        self._stopped = False
        base = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "PATH", "LANG") if k in os.environ}
        self.env: dict[str, str] = {
            **base, "XDG_RUNTIME_DIR": str(self.rt), "XDG_CACHE_HOME": str(self.rt / "cache"),
            "XDG_STATE_HOME": str(self.rt / "state"), "DBUS_SESSION_BUS_ADDRESS": f"unix:path={self.rt}/bus",
            "LIBSEAT_BACKEND": "seatd", "HYPRLAND_NO_SD_NOTIFY": "1", "HYPRLAND_NO_SD_VARS": "1",
            "HYPRLAND_NO_CRASHREPORTER": "1", **APP_ENV,
        }

    def _spawn(self, args: list[str], log: str, **env: str) -> subprocess.Popen:
        f = open(self.rt / log, "wb")  # noqa: SIM115 - lives as long as the process
        p = subprocess.Popen(args, env={**self.env, **env}, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True, cwd=str(self.rt))
        self.procs.append(p)
        return p

    def start(self) -> Session:
        """Bring the nested desktop up. Any failure tears down everything started so far (processes, mounts, the
        private ``/tmp/pp-*`` dir) before re-raising: a failed start never leaks."""
        try:
            return self._start()
        except BaseException:
            self.stop()
            raise

    def _start(self) -> Session:
        rt = self.rt
        p = self._spawn(["dbus-daemon", "--session", f"--address=unix:path={rt}/bus", "--nofork", "--nopidfile"],
                        "dbus.log")
        _wait(lambda: (rt / "bus").exists(), 5, "private dbus", proc=p)
        (rt / "sway.conf").write_text("output HEADLESS-1 resolution 1280x720\n")
        p = self._spawn(["sway", "-c", str(rt / "sway.conf")], "sway.log", WLR_BACKENDS="headless",
                        WLR_LIBINPUT_NO_DEVICES="1")
        _wait(lambda: (rt / "wayland-1").exists(), 8, "headless sway", proc=p)
        self.proxy = BindClampProxy(str(rt / "wayland-1"), str(rt / "parent-0"))
        mons = "\n".join(f'hl.monitor({{ output = "{n}", mode = "{m}", position = "{p}", scale = 1, transform = {t} }})'
                         for n, m, p, t in LAYOUT)
        (rt / "hypr.lua").write_text(HYPR_CONFIG.format(monitors=mons))
        hp = self._spawn(["Hyprland", "--config", str(rt / "hypr.lua")], "hypr.log", WAYLAND_DISPLAY="parent-0")
        _wait(lambda: any((d / ".socket.sock").exists() for d in (rt / "hypr").glob("*")) if (rt / "hypr").exists()
              else False, 15, "nested Hyprland IPC", proc=hp)
        sig = next(d.name for d in (rt / "hypr").iterdir() if (d / ".socket.sock").exists())
        env = {**self.env, "HYPRLAND_INSTANCE_SIGNATURE": sig}

        def wl_socket() -> str | None:
            inst = _json(subprocess.run(["hyprctl", "-j", "instances"], env=env, capture_output=True, text=True,
                                        timeout=5).stdout)
            if not isinstance(inst, list):
                return None
            return next((i.get("wl_socket") for i in inst if isinstance(i, dict) and i.get("instance") == sig), None)

        env["WAYLAND_DISPLAY"] = _wait(wl_socket, 5, "nested Hyprland instance list", step=0.1, proc=hp)
        self.env = env
        for name, *_ in LAYOUT:
            self._hyprctl("output", "create", "headless", name)
        _wait(lambda: len(_json(self._hyprctl("-j", "monitors")) or []) >= len(LAYOUT), 5, "headless outputs",
              proc=hp)
        # private a11y bus + registry
        subprocess.run(["busctl", "--user", "set-property", "org.a11y.Bus", "/org/a11y/bus", "org.a11y.Status",
                        "IsEnabled", "b", "true"], env=env, capture_output=True, timeout=5, check=True)
        out = subprocess.run(["busctl", "--user", "call", "org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus",
                              "GetAddress"], env=env, capture_output=True, text=True, timeout=5, check=True).stdout
        self.a11y_bus = out.split('"')[1]
        if not self.a11y_bus.startswith(f"unix:path={rt}/"):
            raise NestedError(f"a11y bus {self.a11y_bus!r} is not inside the private runtime dir")
        self._spawn(["/usr/lib/at-spi2-registryd"], "registryd.log", AT_SPI_BUS_ADDRESS=self.a11y_bus)
        _wait(lambda: subprocess.run(["busctl", f"--address={self.a11y_bus}", "status", "org.a11y.atspi.Registry"],
                                     capture_output=True, env=env).returncode == 0, 5, "a11y registry")
        self.session = Session(env=dict(env), is_host=False, label=f"nested:{rt.name}")
        return self.session

    def _hyprctl(self, *args: str) -> str:
        return subprocess.run(["hyprctl", *args], env=self.env, capture_output=True, text=True, timeout=5).stdout

    def launch(self, args: list[str], log: str, **env: str) -> subprocess.Popen:
        return self._spawn(args, log, **env)

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        for p in reversed(self.procs):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(p.pid, signal.SIGTERM)
        deadline = time.monotonic() + 3
        for p in self.procs:
            try:
                p.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(p.pid, signal.SIGKILL)
        # anything else that was born inside the private session (dbus-activated: at-spi launcher, gvfsd, portals)
        self._kill_session_strays()
        for mnt in ("doc", "gvfs"):
            if (self.rt / mnt).exists():
                subprocess.run(["fusermount3", "-u", "-z", str(self.rt / mnt)], capture_output=True, timeout=5)
        if self.proxy is not None:
            self.proxy.close()
        shutil.rmtree(self.rt, ignore_errors=True)

    def _kill_session_strays(self) -> None:
        marker = f"XDG_RUNTIME_DIR={self.rt}".encode()
        me = os.getpid()
        for d in Path("/proc").iterdir():
            if not d.name.isdigit() or int(d.name) == me:
                continue
            try:
                if marker in (d / "environ").read_bytes().split(b"\0"):
                    os.kill(int(d.name), signal.SIGTERM)
            except (OSError, ProcessLookupError):
                continue

    def __enter__(self) -> Session:
        return self.start()  # cleans up after itself on failure

    def __exit__(self, *exc: object) -> None:
        self.stop()
