"""P6.4 Comprehensive ``popoff doctor`` parity self-check & ``popoff install-service`` user systemd unit helper.

Everything in ``run_doctor`` is strictly read-only: never moves the cursor, never opens uinput, never flips
``org.a11y.Status.IsEnabled``, never opens a GTK window, and never prints API secret values.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .actuate.takeover import DEFAULT_CURSOR_TOLERANCE_PX, discover_keyboard_devices
from .brain.llm import default_escalation_model, planner_model
from .capture.redact import PrivacyPolicy, default_privacy_config_path
from .config import DEFAULT_PLANNER, DEFAULT_SPEED, InstructionsFile, SettingsStore, config_dir
from .core.session import Session
from .tier0.router import OMARCHY_SHELL
from .voice.pw_filter import parse_audio_filter_mode, probe_pipewire_filter_support

Status = Literal["pass", "warn", "fail"]

REQUIRED_TOOLS = ("hyprctl", "wl-paste", "wl-copy", "wpctl", "pactl", "pw-record", "pw-play", "busctl")
OPTIONAL_TOOLS = ("grim", "qs", "secret-tool", "xkbcli", "omarchy-cmd-screenshot", "omarchy-cmd-screenrecord")


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _probe_wayland_globals(env: dict[str, str], timeout_s: float = 0.6) -> tuple[set[str] | None, str]:
    """Read-only registry query on the live Wayland display (binds nothing, closes immediately)."""
    from .wayland.wire import WaylandClient

    try:
        c = WaylandClient.from_env(env)
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
    try:
        c.sock.settimeout(timeout_s)
        c.get_registry()
        return set(c.globals.keys()), ""
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
    finally:
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass


def _probe_gtk4_layer_shell() -> tuple[bool, bool, str]:
    """Check GTK4 and Gtk4LayerShell introspection without opening a display connection."""
    try:
        import gi
        gi.require_version("Gtk", "4.0")
        from gi.repository import Gtk  # noqa: F401
        gtk_ok = True
    except Exception as e:  # noqa: BLE001
        return False, False, f"GTK4 import failed: {e}"
    try:
        gi.require_version("Gtk4LayerShell", "1.0")
        from gi.repository import Gtk4LayerShell  # noqa: F401
        return gtk_ok, True, "Gtk 4.0 + Gtk4LayerShell 1.0 importable"
    except Exception as e:  # noqa: BLE001
        return gtk_ok, False, f"Gtk4LayerShell unavailable: {e}"


def _probe_cmd(argv: list[str], env: dict[str, str], timeout_s: float = 1.5) -> tuple[bool, str]:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, env=env, check=False)
        out = (r.stdout or r.stderr or "").strip()
        first = out.splitlines()[0][:120] if out else ""
        return r.returncode == 0, first
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"{type(e).__name__}: {e}"


def run_doctor(
    session: Session | None = None,
    *,
    config_root: Path | None = None,
    home: Path | None = None,
    probe_wayland: Any = None,
    probe_gtk: Any = None,
    probe_cmd: Any = None,
    which_fn: Any = None,
    access_fn: Any = None,
    key_store: Any = None,
    ipc_factory: Any = None,
    a11y_enabled_fn: Any = None,
    discover_keyboards_fn: Any = None,
    probe_pw_filter: Any = None,
) -> dict[str, Any]:
    """Run the full read-only parity self-check across every PopOff layer."""
    from .a11y import wake
    from .core.control import control_dir
    from .hypr.geometry import Layout
    from .hypr.ipc import HyprIPC
    from .models.creds import KeyStore

    s = session or Session.host()
    which = which_fn or shutil.which
    access = access_fn or os.access
    wl_probe = probe_wayland or _probe_wayland_globals
    gtk_probe = probe_gtk or _probe_gtk4_layer_shell
    cmd_probe = probe_cmd or _probe_cmd
    ks = key_store if key_store is not None else KeyStore(home=home)
    a11y_fn = a11y_enabled_fn or wake.is_enabled
    kb_discover = discover_keyboards_fn or discover_keyboard_devices
    pw_filter_probe = probe_pw_filter or probe_pipewire_filter_support
    cfg_dir = config_root if config_root is not None else config_dir(home)

    checks: list[Check] = []
    rep: dict[str, Any] = {}

    # 1. Hyprland IPC & .socket2
    has_sig = bool(s.env.get("HYPRLAND_INSTANCE_SIGNATURE"))
    rep["hyprland_signature"] = has_sig
    socks = {n: (s.hypr_dir / n).exists() for n in (".socket.sock", ".socket2.sock")}
    rep["hypr_sockets"] = socks
    try:
        ipc = ipc_factory(s) if ipc_factory is not None else HyprIPC(s)
        ver = (ipc.json("version") or {}).get("tag", "")
        lua = ipc.lua_mode
        fm = (ipc.option("input:follow_mouse") or {}).get("int")
        lay = Layout(tuple(ipc.monitors()))
        cur = ipc.cursor()
        clients = ipc.clients()
        rep["hypr_version"] = ver
        rep["lua_config"] = lua
        rep["follow_mouse"] = fm
        rep["monitors"] = [
            {"name": m.name, "rect": m.rect.as_list(), "transform": m.transform, "scale": m.scale}
            for m in lay.monitors
        ]
        rep["desktop_bounds"] = lay.bounds.as_list()
        rep["dead_zone_px"] = lay.dead_area()
        rep["cursor"] = [cur.x, cur.y]
        rep["clients"] = len(clients)
        s2_ok = bool(socks.get(".socket2.sock"))
        mon_summary = ", ".join(f"{m.name}({m.rect.w}x{m.rect.h}@{m.scale:g}x)" for m in lay.monitors)
        checks.append(Check(
            "hyprland_ipc",
            "pass" if (has_sig and socks.get(".socket.sock") and s2_ok) else "warn",
            f"Hyprland {ver or '?'} lua={lua} socket2={s2_ok} clients={len(clients)} [{mon_summary}]",
        ))
    except Exception as e:  # noqa: BLE001
        rep["hypr_error"] = str(e)
        checks.append(Check("hyprland_ipc", "fail", f"IPC unavailable: {e}"))

    # 2. Native Wayland screencopy & grim fallback (ext_idle_notifier_v1 recorded for diagnostics only; disabled by
    # default in TakeoverWatch because unfiltered wl_seat noise causes false takeover pauses)
    wl_globals, wl_err = wl_probe(s.env)
    has_screencopy = bool(wl_globals and "zwlr_screencopy_manager_v1" in wl_globals)
    has_idle = bool(wl_globals and "ext_idle_notifier_v1" in wl_globals)
    has_grim = which("grim") is not None
    rep["wayland_screencopy"] = has_screencopy
    rep["wayland_idle_notifier"] = has_idle
    if has_screencopy:
        checks.append(Check("wayland_screencopy", "pass",
                            f"zwlr_screencopy_manager_v1 available (grim fallback={has_grim})"))
    elif has_grim:
        checks.append(Check("wayland_screencopy", "warn",
                            f"native screencopy unavailable ({wl_err or 'missing global'}); falling back to grim"))
    else:
        checks.append(Check("wayland_screencopy", "fail",
                            f"neither zwlr_screencopy_manager_v1 ({wl_err}) nor grim available"))

    # 3. AT-SPI bus & Qt/GNOME accessibility env vars (also check systemd user session env when invoked from a subshell)
    a11y_enabled = a11y_fn(s)
    qt_a11y = s.env.get("QT_LINUX_ACCESSIBILITY_ALWAYS_ON", "") == "1"
    gnome_a11y = s.env.get("GNOME_ACCESSIBILITY", "") == "1"
    if (not qt_a11y or not gnome_a11y) and s.is_host and which("systemctl") is not None:
        try:
            r_env = subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True, text=True,
                                   timeout=1.0, env=s.child_env(), check=False)
            if r_env.returncode == 0:
                for line in r_env.stdout.splitlines():
                    if line == "QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1":
                        qt_a11y = True
                    elif line == "GNOME_ACCESSIBILITY=1":
                        gnome_a11y = True
        except (OSError, subprocess.TimeoutExpired):
            pass
    a11y_sock = (s.runtime_dir / "at-spi" / "bus_0").exists()
    rep["a11y_is_enabled"] = a11y_enabled
    rep["a11y_env"] = {"QT_LINUX_ACCESSIBILITY_ALWAYS_ON": qt_a11y, "GNOME_ACCESSIBILITY": gnome_a11y}
    rep["a11y_socket"] = a11y_sock
    if a11y_enabled and qt_a11y and gnome_a11y:
        checks.append(Check("at_spi", "pass", "IsEnabled=true, QT & GNOME accessibility env vars set"))
    elif a11y_enabled is None:
        checks.append(Check("at_spi", "fail", "org.a11y.Status.IsEnabled unreachable via busctl --user"))
    else:
        missing_vars = [k for k, v in (("QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1", qt_a11y),
                                       ("GNOME_ACCESSIBILITY=1", gnome_a11y)) if not v]
        detail = f"IsEnabled={a11y_enabled}"
        if missing_vars:
            detail += f"; missing env: {', '.join(missing_vars)}"
        else:
            detail += " (daemon enables IsEnabled on startup)"
        checks.append(Check("at_spi", "warn", detail))

    # 4. /dev/uinput writable + active human-takeover detectors
    uinput_ok = bool(access("/dev/uinput", os.W_OK))
    try:
        evdev_kbds = list(kb_discover())
    except OSError:
        evdev_kbds = []
    evdev_names = [name for name, _path in evdev_kbds]
    detectors = ["cursor", "focus"]
    if evdev_names:
        detectors.append("evdev_keyboard")
    rep["uinput_writable"] = uinput_ok
    rep["takeover_detectors"] = detectors
    rep["takeover_evdev_keyboards"] = evdev_names
    rep["takeover_cursor_tolerance_px"] = DEFAULT_CURSOR_TOLERANCE_PX
    if uinput_ok:
        if evdev_names:
            preview = ", ".join(evdev_names[:2]) + (", ..." if len(evdev_names) > 2 else "")
            kb_detail = f"evdev keyboard ({len(evdev_names)}: {preview})"
            detail = f"/dev/uinput writable; takeover: cursor ({DEFAULT_CURSOR_TOLERANCE_PX}px) + focus + {kb_detail}"
        else:
            detail = (
                f"/dev/uinput writable; takeover: cursor ({DEFAULT_CURSOR_TOLERANCE_PX}px) + focus "
                "(evdev keyboard unavailable: no readable /dev/input/event* keyboard; wayland idle disabled)"
            )
        checks.append(Check("uinput_and_takeover", "pass", detail))
    else:
        checks.append(Check("uinput_and_takeover", "fail", "/dev/uinput not writable (live actuation disabled)"))

    # 5. PipeWire (wpctl / pactl / pw-record / pw-play) + scoped echo-cancel / noise-suppression module
    pw_bins = {b: which(b) is not None for b in ("wpctl", "pactl", "pw-record", "pw-play")}
    rep["pipewire_tools"] = pw_bins
    missing_pw = [b for b, ok in pw_bins.items() if not ok]
    if not missing_pw:
        wp_ok, wp_msg = cmd_probe(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], s.child_env(), 1.5)
        pa_ok, pa_msg = cmd_probe(["pactl", "info"], s.child_env(), 1.5)
        rep["pipewire_live"] = {"wpctl": wp_ok, "pactl": pa_ok}
        if wp_ok and pa_ok:
            checks.append(Check("pipewire", "pass", f"wpctl ({wp_msg}) + pactl + pw-record/pw-play ready"))
        else:
            checks.append(Check("pipewire", "warn", f"tools present; wpctl={wp_ok} pactl={pa_ok} ({wp_msg or pa_msg})"))
    else:
        checks.append(Check("pipewire", "fail", f"missing PipeWire tools: {', '.join(missing_pw)}"))

    pw_filter_mode = parse_audio_filter_mode(s.env)
    pw_filter = pw_filter_probe(s.env, which_fn=which)
    pw_filter_ready = bool(pw_filter.available and pw_bins["pw-record"])
    rep["pipewire_audio_filter"] = {
        "mode": pw_filter_mode,
        "available": pw_filter_ready,
        "pipewire_bin": pw_filter.pipewire_bin,
        "pw_dump_bin": pw_filter.pw_dump_bin,
        "echo_cancel_module": str(pw_filter.echo_cancel_module) if pw_filter.echo_cancel_module else None,
        "webrtc_plugin": str(pw_filter.webrtc_plugin) if pw_filter.webrtc_plugin else None,
        "detail": pw_filter.reason if pw_bins["pw-record"] else f"missing pw-record ({pw_filter.reason})",
    }
    if pw_filter_mode == "off":
        checks.append(Check(
            "pipewire_audio_filter",
            "pass",
            f"disabled via POPOFF_AUDIO_FILTER=off (raw pw-record; module available={pw_filter_ready})",
        ))
    elif pw_filter_ready:
        checks.append(Check(
            "pipewire_audio_filter",
            "pass",
            "libpipewire-module-echo-cancel + webrtc NS/HPF/AEC ready (pw-record)",
        ))
    else:
        reason = pw_filter.reason if pw_bins["pw-record"] else "missing pw-record"
        checks.append(Check(
            "pipewire_audio_filter",
            "warn",
            f"unavailable ({reason}); falling back to raw pw-record",
        ))

    # 6. Quickshell (-p /usr/share/omarchy/shell)
    qs_bin = which("qs") is not None
    qs_dir = os.path.isdir(OMARCHY_SHELL)
    rep["quickshell"] = {"binary": qs_bin, "shell_dir": qs_dir, "path": OMARCHY_SHELL}
    if qs_bin and qs_dir:
        qs_ok, qs_msg = cmd_probe(["qs", "ipc", "-p", OMARCHY_SHELL, "show"], s.child_env(), 1.5)
        rep["quickshell"]["ipc_ok"] = qs_ok
        checks.append(Check("quickshell", "pass" if qs_ok else "warn",
                            f"qs -p {OMARCHY_SHELL} {'reachable' if qs_ok else f'not responding ({qs_msg})'}"))
    else:
        checks.append(Check("quickshell", "warn",
                            f"qs={qs_bin} shell_dir({OMARCHY_SHELL})={qs_dir} (Omarchy bar IPC unavailable)"))

    # 7. Clipboard (wl-paste / wl-copy)
    has_wl_paste = which("wl-paste") is not None
    has_wl_copy = which("wl-copy") is not None
    rep["clipboard"] = {"wl-paste": has_wl_paste, "wl-copy": has_wl_copy}
    checks.append(Check(
        "clipboard",
        "pass" if (has_wl_paste and has_wl_copy) else "fail",
        "wl-paste + wl-copy present" if (has_wl_paste and has_wl_copy)
        else f"missing: {', '.join(b for b, ok in (('wl-paste', has_wl_paste), ('wl-copy', has_wl_copy)) if not ok)}",
    ))

    # 8. GTK4 + gtk4-layer-shell (HUD overlay)
    gtk_ok, ls_ok, gtk_msg = gtk_probe()
    rep["gtk4_layer_shell"] = {"gtk4": gtk_ok, "layer_shell": ls_ok, "detail": gtk_msg}
    checks.append(Check("gtk4_layer_shell", "pass" if (gtk_ok and ls_ok) else "fail", gtk_msg))

    # 9. ~/.config/popoff/ config, instructions & privacy files
    keys_map = {k.provider: (k.source if k.present else None) for k in ks.status()}
    has_openai = bool(keys_map.get("openai"))
    cfg_path = cfg_dir / "config.json"
    instr_path = cfg_dir / "instructions.md"
    priv_path = default_privacy_config_path({"XDG_CONFIG_HOME": str(cfg_dir.parent), **s.env}) \
        if config_root is not None else default_privacy_config_path(s.env)
    cfg_err = ""
    speed = DEFAULT_SPEED
    planner = DEFAULT_PLANNER
    if cfg_path.is_file():
        try:
            json.loads(cfg_path.read_text(encoding="utf-8"))
            loaded_cfg = SettingsStore(cfg_path).load()
            speed = loaded_cfg.action_speed
            planner = loaded_cfg.planner
        except (OSError, ValueError) as e:
            cfg_err = f"config.json invalid ({e})"
    effective_planner = (
        "haiku" if (planner_model(planner).provider == "openai_responses_ws" and not has_openai) else planner
    )
    active_planner_model = planner_model(effective_planner)
    esc_model = default_escalation_model(active_planner_model, has_openai=has_openai)
    instr_chars = len(InstructionsFile(instr_path).get()) if instr_path.is_file() else 0
    priv_err = ""
    if priv_path.is_file():
        try:
            json.loads(priv_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            priv_err = f"privacy.json invalid ({e})"
    pol = PrivacyPolicy.load(priv_path, s.env)
    rep["config_files"] = {
        "dir": str(cfg_dir),
        "config_json": cfg_path.is_file(),
        "action_speed": speed,
        "planner": planner,
        "effective_planner": effective_planner,
        "planner_model": active_planner_model.id,
        "escalation_model": esc_model.id,
        "instructions_md": instr_path.is_file(),
        "instructions_chars": instr_chars,
        "privacy_json": priv_path.is_file(),
        "privacy_enabled": pol.enabled,
    }
    if cfg_err or priv_err:
        checks.append(Check("config_files", "warn", "; ".join(x for x in (cfg_err, priv_err) if x)))
    else:
        planner_desc = (
            f"{planner} ({active_planner_model.id}, esc={esc_model.id})"
            if effective_planner == planner
            else f"{planner} -> {effective_planner} fallback (no OpenAI key; esc={esc_model.id})"
        )
        checks.append(Check(
            "config_files", "pass",
            f"speed={speed}, planner={planner_desc}, instructions={'set (' + str(instr_chars) + ' chars)' if instr_chars else 'default'}, "
            f"privacy={'on' if pol.enabled else 'off'} ({len(pol.classes)} classes)",
        ))

    # 10. Wired cloud API credentials (source labels only — never values)
    rep["keys"] = keys_map
    core_missing = [p for p in ("google", "anthropic") if not keys_map.get(p)]
    opt_missing = [p for p in ("openai",) if not keys_map.get(p)]
    if core_missing:
        checks.append(Check("api_credentials", "fail",
                            f"missing core API keys: {', '.join(core_missing)} "
                            f"(present: {', '.join(p for p, v in keys_map.items() if v) or 'none'})"))
    elif opt_missing:
        checks.append(Check("api_credentials", "warn",
                            f"google+anthropic wired; optional missing: {', '.join(opt_missing)} "
                            "(Terra Fast planner/escalation & TTS — falling back to Haiku/Sonnet)"))
    else:
        present_str = ", ".join(f"{p}={src}" for p, src in keys_map.items() if src)
        checks.append(Check("api_credentials", "pass", present_str))

    # 11. Runtime & optional integrations (chrome-control MCP, control.sock, systemd unit)
    rep["tools"] = {t: which(t) is not None for t in (*REQUIRED_TOOLS, *OPTIONAL_TOOLS)}
    rep["chrome_control_mcp_8793"] = _tcp_open("127.0.0.1", 8793)
    sock = control_dir(s.runtime_dir) / "control.sock"
    rep["engine_running"] = sock.exists()
    home_root = home or Path.home()
    unit_path = home_root / ".config" / "systemd" / "user" / "popoff.service"
    desktop_path = home_root / ".local" / "share" / "applications" / "popoff.desktop"
    rep["desktop_installed"] = desktop_path.is_file()
    rep["service_installed"] = unit_path.is_file()
    checks.append(Check(
        "runtime_status", "pass",
        f"daemon={'running' if rep['engine_running'] else 'stopped'}, "
        f"chrome-control={'up' if rep['chrome_control_mcp_8793'] else 'down'}, "
        f"desktop={'yes' if rep['desktop_installed'] else 'no'}, "
        f"service={'yes' if rep['service_installed'] else 'no'}",
    ))

    counts = {
        "pass": sum(1 for c in checks if c.status == "pass"),
        "warn": sum(1 for c in checks if c.status == "warn"),
        "fail": sum(1 for c in checks if c.status == "fail"),
    }
    rep["checks"] = [c.to_dict() for c in checks]
    rep["summary"] = counts
    return rep


def format_doctor_table(rep: dict[str, Any]) -> str:
    """Render a crisp pass/warn/fail parity self-check table."""
    badge = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
    lines = ["PopOff doctor — full parity self-check (read-only)", ""]
    checks = rep.get("checks") or []
    name_w = max((len(c["name"]) for c in checks), default=16)
    for c in checks:
        st = badge.get(c["status"], "INFO")
        lines.append(f"  [{st}] {c['name']:<{name_w}}  {c['detail']}")
    s = rep.get("summary") or {}
    lines.append("")
    lines.append(f"Summary: {s.get('pass', 0)} pass, {s.get('warn', 0)} warn, {s.get('fail', 0)} fail")
    return "\n".join(lines)


def render_systemd_unit(exec_path: str, *, start_unmuted: bool = False) -> str:
    """Generate a user systemd unit file for PopOff under ``graphical-session.target``."""
    exe = shlex.quote(exec_path) if any(ch in exec_path for ch in " \t\"'\\") else exec_path
    extra = " --start-unmuted" if start_unmuted else ""
    return (
        "[Unit]\n"
        "Description=PopOff voice-driven live computer-use daemon\n"
        "PartOf=graphical-session.target\n"
        "After=graphical-session.target pipewire.service pipewire-pulse.service\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exe} daemon --live-host{extra}\n"
        "Restart=on-failure\n"
        "RestartSec=2\n"
        "Environment=QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1\n"
        "Environment=GNOME_ACCESSIBILITY=1\n"
        "\n"
        "[Install]\n"
        "WantedBy=graphical-session.target\n"
    )


def default_service_path(home: Path | None = None) -> Path:
    base = home if home is not None else Path.home()
    return base / ".config" / "systemd" / "user" / "popoff.service"


def install_service(
    *,
    output: str | Path | None = None,
    exec_path: str,
    start_unmuted: bool = False,
    dry_run: bool = False,
) -> tuple[str, Path]:
    """Render (and unless ``dry_run`` write) the user systemd service file. Never invokes ``systemctl``."""
    dest = Path(output).expanduser() if output is not None else default_service_path()
    content = render_systemd_unit(exec_path, start_unmuted=start_unmuted)
    if not dry_run:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    return content, dest
