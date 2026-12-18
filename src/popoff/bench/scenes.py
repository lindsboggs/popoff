"""Launch the bench apps inside the isolated nested desktop, one per output (incl. the rotated portrait ones)."""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass

from ..core.types import Client, GPoint
from ..hypr.ipc import HyprIPC
from .fixtures.server import FixtureServer
from .nested import NestedDesktop


@dataclass
class AppSpec:
    name: str
    monitor: str
    args: list[str]
    match_class: str
    match_title: str = ""
    settle_s: float = 1.0
    env: dict[str, str] | None = None
    workspace: str = ""  # open on a dedicated workspace of that monitor (keeps big apps from covering others)


def chrome_args(nd: NestedDesktop, url: str) -> list[str]:
    return ["google-chrome-stable", "--ozone-platform=wayland", f"--user-data-dir={nd.rt}/chrome",
            "--no-first-run", "--no-default-browser-check", "--password-store=basic", "--disable-sync",
            "--disable-features=Translate,MediaRouter,OptimizationHints,AutofillServerCommunication",
            "--disable-background-networking", "--new-window", url]


def default_apps(nd: NestedDesktop, srv: FixtureServer, blender: bool = True) -> list[AppSpec]:
    apps = [
        AppSpec("chrome-form", "HEADLESS-3", chrome_args(nd, srv.url("form.html")), "google-chrome",
                "Account settings", 2.5),
        AppSpec("chrome-files", "HEADLESS-2", chrome_args(nd, srv.url("files.html")), "google-chrome",
                "Shared files", 2.0),
        AppSpec("chrome-canvas", "HEADLESS-4", chrome_args(nd, srv.url("canvas.html")), "google-chrome",
                "Sketchpad", 2.0),
        AppSpec("qt-omacalc", "HEADLESS-2", ["omacalc"], "omacalc", "", 1.5),
        AppSpec("gtk-zenity-forms", "HEADLESS-4",
                ["sh", "-c", 'zenity --forms --title="New contact" --text="Add a contact" '
                 '--add-entry="First name" --add-entry="Last name" --add-entry="Email" '
                 '--add-combo="Group" --combo-values="Family|Work|Friends" '
                 '--ok-label="Add contact" --cancel-label="Discard"; echo "ZENITY_EXIT=$?"'],
                "zenity", "New contact", 1.0),
    ]
    if blender:
        apps.append(AppSpec("blender", "HEADLESS-2", ["blender", "--factory-startup", "--no-window-focus"],
                            "blender", "", 6.0))
    return apps


def _monitor_center(ipc: HyprIPC, name: str) -> GPoint:
    m = next(m for m in ipc.monitors() if m.name == name)
    return m.rect.center


def launch_all(nd: NestedDesktop, ipc: HyprIPC, apps: list[AppSpec], timeout: float = 25.0) -> dict[str, Client]:
    """Launch apps one at a time; each opens on the output the cursor is on (follow_mouse focuses it)."""
    found: dict[str, Client] = {}
    for app in apps:
        known = {c.address for c in ipc.clients()}
        ipc.move_cursor(_monitor_center(ipc, app.monitor))
        if app.workspace:
            ipc.dispatch(f"hl.dsp.focus({{ workspace = '{app.workspace}' }})")
        nd.launch(app.args, f"app-{app.name}.log", **(app.env or {}))
        end = time.monotonic() + timeout
        client = None
        while time.monotonic() < end and client is None:
            for c in ipc.clients():
                if c.address in known:
                    continue
                if app.match_class.lower() in c.cls.lower() and (not app.match_title or app.match_title in c.title):
                    client = c
                    break
            time.sleep(0.1)
        if client is None:
            raise RuntimeError(f"{app.name} did not map a window within {timeout}s")
        time.sleep(app.settle_s)
        found[app.name] = next(c for c in ipc.clients() if c.address == client.address)
    # windows re-tile while later ones open: refresh geometry
    live = {c.address: c for c in ipc.clients()}
    return {k: live.get(v.address, v) for k, v in found.items()}


def focus(ipc: HyprIPC, c: Client) -> None:
    ipc.dispatch(f'hl.dsp.focus({{ window = "address:{c.address}" }})')


def refresh(ipc: HyprIPC, c: Client) -> Client:
    return next((x for x in ipc.clients() if x.address == c.address), c)


def zenity_output(nd: NestedDesktop) -> str:
    try:
        return (nd.rt / "app-gtk-zenity-forms.log").read_text(errors="replace")
    except OSError:
        return ""


def kill_class(ipc: HyprIPC, cls: str) -> None:
    for c in ipc.clients():
        if c.cls == cls:
            subprocess.run(["kill", str(c.pid)], capture_output=True)


def enter(session) -> None:  # noqa: ANN001
    """Point this process (libatspi, grim, wl clients) at the nested session. Load API keys BEFORE calling this:
    secret-tool needs the host session bus."""
    import os
    for k in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE"):
        os.environ[k] = session.env[k]
    for k in ("DISPLAY", "AT_SPI_BUS_ADDRESS"):
        os.environ.pop(k, None)
