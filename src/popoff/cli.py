"""popoff CLI: ``daemon`` (the voice session: engine + control.sock + voice + brain + HUD), ``ctl`` (control socket:
``toggle|mute|unmute|stop|resume|status|quit|cancel|panic|pause|sleep|text-input``, ``speed deliberate|balanced|fast``
(persisted to ``~/.config/popoff/config.json`` even with no daemon running), ``planner [haiku|terra|terra-priority]``,
``tts on|off|toggle``), ``install-desktop`` (launcher template),
``doctor`` (read-only host checks), ``observe`` (one read of the focused window), ``smoke stt|brain|hud`` (live
Slice 2 checks; HUD runs only in the isolated nested desktop), ``bench corpus|bakeoff|report|laneb`` (all bench
work runs inside the isolated nested desktop)."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .core.session import Session
from .models.registry import DEFAULT_DECIDER, of_kind

# the live daemon only runs the default decision model or the OpenAI one (no runtime path back to gemini-decision-1);
# benches accept every registered decider so A/B runs (e.g. gemini-decision-1) still work
DAEMON_DECIDERS = [DEFAULT_DECIDER, "openai-luna-decisions"]
BENCH_DECIDERS = [s.id for s in of_kind("decider")]

TOOLS = ("hyprctl", "grim", "wl-copy", "wl-paste", "xkbcli", "secret-tool", "busctl", "Hyprland", "sway",
         "dbus-daemon", "tesseract", "google-chrome-stable", "omacalc", "zenity")


def _ok(flag: bool | None) -> str:
    return {True: "ok ", False: "!! ", None: "?? "}[flag]


def doctor(as_json: bool = False) -> int:
    """Read-only full parity self-check across every PopOff layer (Hyprland, screencopy, AT-SPI, uinput, PipeWire,
    Quickshell, clipboard, GTK4 layer-shell, config/privacy files, and wired cloud API creds)."""
    from .doctor import format_doctor_table, run_doctor

    rep = run_doctor(Session.host())
    if as_json:
        print(json.dumps(rep, indent=1))
    else:
        print(format_doctor_table(rep))
    return 0 if int((rep.get("summary") or {}).get("fail", 0)) == 0 else 1


def install_service_cmd(output: str | None, exec_path: str | None, start_unmuted: bool, dry_run: bool) -> int:
    """Write ``~/.config/systemd/user/popoff.service`` (or ``--output <path>``). ``--dry-run`` prints only."""
    from .doctor import install_service

    exe = exec_path or popoff_executable()
    content, dest = install_service(output=output, exec_path=exe, start_unmuted=start_unmuted, dry_run=dry_run)
    if dry_run:
        print(content, end="")
        return 0
    print(f"wrote {dest}")
    return 0


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def observe(frame: bool) -> int:
    """One Tier 1 read of the focused window (+ optional frame to work/tmp/observe.jpg). Read-only."""
    from .a11y.reader import A11yReader
    from .capture.grim import GrimSource
    from .hypr.geometry import Layout
    from .hypr.ipc import HyprIPC

    s = Session.host()
    ipc = HyprIPC(s)
    c = ipc.active_client()
    if c is None:
        print("no active window")
        return 1
    r = A11yReader()
    rr = r.read(c)
    print(f"{c.cls} {c.title[:60]!r} rect={c.rect.as_list()} toolkit={rr.toolkit} {rr.toolkit_version} "
          f"geom_ok={rr.geom_ok} nodes={rr.total_nodes} candidates={len(rr.candidates)} walk={rr.walk_ms:.0f}ms")
    for cand in rr.candidates[:60]:
        ctx = f" in {cand.context!r}" if cand.context else ""
        print(f"  {cand.id:3d} {cand.role:14s} {cand.name!r}{ctx} {cand.rect.as_list()} {list(cand.actions)[:2]}")
    if frame:
        f = GrimSource(s, lambda: Layout(tuple(ipc.monitors()))).capture_sync(c.rect)
        out = Path("work/tmp/observe.jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(f.jpeg)
        print(f"frame {f.img_w}x{f.img_h} grab {f.captured_ms:.0f}ms encode {f.encode_ms:.0f}ms -> {out}")
    r.close()
    return 0


DESKTOP_TEMPLATE = Path(__file__).resolve().parents[2] / "share" / "popoff.desktop"


def popoff_executable() -> str:
    """Absolute path of the ``popoff`` entry point: the launcher's PATH is not the shell's, and the project venv is
    never on it. The script beside the running interpreter wins (``.venv/bin/popoff``), then PATH."""
    venv = Path(sys.executable).parent / "popoff"
    if venv.is_file() and os.access(venv, os.X_OK):
        return str(venv.absolute())
    found = shutil.which("popoff")
    if found:
        return str(Path(found).absolute())
    raise SystemExit("popoff entry point not found: install the package (pip install -e .) or pass --exec")


def install_desktop(dest: str, exec_path: str | None, dry: bool) -> int:
    """Write the launcher entry (``--dest`` defaults to ``~/.local/share/applications``); ``--print`` only shows it."""
    text = DESKTOP_TEMPLATE.read_text()
    exe = exec_path or popoff_executable()
    if any(c in exe for c in ' \t"\'\\`$;&|<>()*?#~%'):  # Desktop Entry spec: double-quote, backslash-escape
        exe = '"' + "".join("\\" + c if c in '"`$\\' else c for c in exe) + '"'
    text = text.replace("Exec=popoff ", f"Exec={exe} ")
    if dry:
        print(text, end="")
        return 0
    out = Path(dest).expanduser() / "popoff.desktop"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}")
    return 0


AUTOSTART_ARGS = ("daemon", "--live-host", "--start-unmuted")


def ctl(cmd: str, autostart: bool = False, runtime_dir: Path | None = None,
        daemon_argv: list[str] | None = None, wait_s: float = 15.0, quiet_missing: bool = False) -> int:
    """Send one command. ``autostart`` (``toggle`` / ``unmute``): with no daemon listening, start one detached
    (``popoff daemon --live-host --start-unmuted``, i.e. already Listening: what the first press asks for) and wait
    for it to answer, so the hotkey always does something visible. Without it, no daemon is exit 1 as before."""
    import fcntl

    from .core.control import control_dir, send

    rt = runtime_dir or Session.host().runtime_dir
    try:
        print(json.dumps(asyncio.run(send(rt, cmd))))
        return 0
    except (OSError, asyncio.TimeoutError) as e:
        if not (autostart and cmd in ("toggle", "unmute")):
            if not quiet_missing:
                print(f"no engine listening: {e}", file=sys.stderr)
            return 1
    d = control_dir(rt)
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    # one starter at a time: a second press while the daemon boots waits here, then toggles the running daemon
    with open(d / "autostart.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            print(json.dumps(asyncio.run(send(rt, cmd))))
            return 0
        except (OSError, asyncio.TimeoutError):
            pass
        argv = daemon_argv or [sys.executable, "-m", "popoff.cli", *AUTOSTART_ARGS]
        log_path = d / "daemon.log"
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, close_fds=True)
        deadline = time.monotonic() + wait_s
        last: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                print(f"popoff daemon exited ({proc.returncode}) while starting; see {log_path}", file=sys.stderr)
                return 1
            try:
                last = asyncio.run(send(rt, "status", timeout=0.5))
            except (OSError, asyncio.TimeoutError, ValueError):
                last = None
            if last is not None and not last.get("muted", False):
                break  # socket up and the mic open: Listening
            time.sleep(0.1)
        if last is None:
            print(f"popoff daemon (pid {proc.pid}) did not answer within {wait_s:.0f} s; see {log_path}",
                  file=sys.stderr)
            return 1
        print(json.dumps({**last, "autostarted": True, "pid": proc.pid}))
        return 0


def ctl_value(cmd: str, value: str | None, runtime_dir: Path | None = None,
              settings_path: Path | None = None) -> int:
    """``ctl speed <mode>`` / ``ctl planner [mode]`` / ``ctl tts on|off|toggle``: commands with an argument, mapped
    onto the daemon's argument-free control commands (``speed-fast``, ``planner-terra``, ``tts-on``). ``speed`` and
    ``planner`` persist to config.json, so they take effect at the next daemon start too."""
    from .config import ACTION_SPEEDS, PLANNERS, SettingsStore, normalize_planner, normalize_speed
    from .core.control import send

    if cmd == "speed":
        mode = normalize_speed(value or "")
        if mode is None:
            print(f"popoff: speed must be one of {', '.join(ACTION_SPEEDS)}", file=sys.stderr)
            return 2
        SettingsStore(settings_path).set_speed(mode)
        rc = ctl(f"speed-{mode}", runtime_dir=runtime_dir, quiet_missing=True)
        if rc != 0:
            print(json.dumps({"ok": True, "action_speed": mode, "daemon": False}))
        return 0
    if cmd == "planner":
        rt = runtime_dir or Session.host().runtime_dir
        if value is None:
            try:
                resp = asyncio.run(send(rt, "planner-get"))
                print(json.dumps(resp))
                return 0 if resp.get("ok", True) else 1
            except (OSError, asyncio.TimeoutError):
                cur = SettingsStore(settings_path).load().planner
                print(json.dumps({"ok": True, "planner": cur, "daemon": False}))
                return 0
        mode = normalize_planner(value)
        if mode is None:
            print(f"popoff: planner must be one of {', '.join(PLANNERS)}", file=sys.stderr)
            return 2
        try:
            resp = asyncio.run(send(rt, f"planner-{mode}"))
            if resp.get("ok", False) and settings_path is not None:
                SettingsStore(settings_path).set_planner(mode)
            print(json.dumps(resp))
            return 0 if resp.get("ok", False) else 1
        except (OSError, asyncio.TimeoutError):
            SettingsStore(settings_path).set_planner(mode)
            print(json.dumps({"ok": True, "planner": mode, "daemon": False}))
            return 0
    if cmd == "tts":
        want = (value or "toggle").strip().lower()
        if want not in ("on", "off", "toggle"):
            print("popoff: tts takes on|off|toggle", file=sys.stderr)
            return 2
        return ctl(f"tts-{want}", runtime_dir=runtime_dir)
    print(f"popoff: unknown command {cmd!r}", file=sys.stderr)
    return 2


def bench(args: argparse.Namespace) -> int:
    from .bench import corpus as corpus_mod
    from .bench import report

    root = Path(args.out)
    corpus_dir = Path(args.corpus)
    if args.what == "corpus":
        from .a11y.reader import A11yReader
        from .bench import hostguard, scenes
        from .bench.fixtures.server import FixtureServer
        from .bench.nested import NestedDesktop
        from .capture.grim import GrimSource
        from .hypr.geometry import Layout
        from .hypr.ipc import HyprIPC
        before = hostguard.snapshot()
        srv, nd = FixtureServer(), NestedDesktop()
        try:
            s = nd.start()
            scenes.enter(s)
            ipc = HyprIPC(s)
            clients = scenes.launch_all(nd, ipc, scenes.default_apps(nd, srv, blender=True))
            snaps = corpus_mod.capture(ipc, A11yReader(), GrimSource(s, lambda: Layout(tuple(ipc.monitors()))),
                                       clients, srv, corpus_dir)
            for n, sn in snaps.items():
                print(f"{n:18s} nodes={sn.total_nodes} cands={len(sn.candidates)} walk={sn.walk_ms:.0f}ms")
        finally:
            nd.stop()
            srv.close()
        print("host at-spi unchanged:", hostguard.unchanged(before, hostguard.snapshot()))
        return 0
    if args.what == "bakeoff":
        from .bench import bakeoff
        snaps = corpus_mod.load(corpus_dir)
        out = root / time.strftime("lane-a-%Y%m%d-%H%M%S")
        bakeoff.run(snaps, out, models=args.models or None, reps=args.reps, cap_usd=args.max_usd)
        report.write(out, {k: s.walk_ms for k, s in snaps.items()})
        print((out / "report.md").read_text())
        return 0
    if args.what == "report":
        snaps = corpus_mod.load(corpus_dir) if corpus_dir.exists() else {}
        report.write(Path(args.run), {k: s.walk_ms for k, s in snaps.items()})
        print((Path(args.run) / "report.md").read_text())
        return 0
    if args.what == "laneb":
        from .bench import closedloop
        out = root / time.strftime("lane-b-%Y%m%d-%H%M%S")
        r = closedloop.run(out, args.decider, args.grounder)
        print(f"Lane B: {r.get('passed')}/{r.get('total')} verified; host at-spi unchanged: "
              f"{r['host_atspi_unchanged']} -> {out / 'lane_b.json'}")
        return 0 if r.get("passed") == r.get("total") and r["host_atspi_unchanged"] else 1
    return 2


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="popoff")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("doctor")
    d.add_argument("--json", action="store_true")
    o = sub.add_parser("observe")
    o.add_argument("--frame", action="store_true")
    c = sub.add_parser("ctl")
    c.add_argument("command", choices=["toggle", "mute", "unmute", "stop", "resume", "status", "quit", "cancel",
                                       "panic", "pause", "sleep", "text-input", "speed", "tts", "planner"])
    c.add_argument("value", nargs="?", default=None,
                   help="speed: deliberate|balanced|fast; planner: haiku|terra|terra-priority; tts: on|off|toggle")
    c.add_argument("--autostart", action="store_true",
                   help="toggle/unmute: if no daemon is running, start one (--live-host, Listening) and wait for it")
    dm = sub.add_parser("daemon", help="run the voice session (single instance; starts Muted)")
    dm.add_argument("--live-host", action="store_true",
                    help="emit real input on this desktop (uinput); without it PopOff only perceives and highlights")
    dm.add_argument("--decider", default=DEFAULT_DECIDER, choices=DAEMON_DECIDERS)
    dm.add_argument("--grounder", default="claude-haiku-5-5")
    dm.add_argument("--max-usd", type=float, default=2.0, help="hard session spend cap (STT + brain + vision)")
    dm.add_argument("--no-hud", action="store_true")
    dm.add_argument("--start-unmuted", action="store_true", help="open the mic at launch (default: Muted)")
    dm.add_argument("--hud-monitor", default="DP-3")
    dm.add_argument("--gate-db", "--threshold-db", dest="gate_db", type=float, default=-48.0,
                    help="loudness gate onset in dBFS (default -48: quiet speech in, room noise out)")
    dm.add_argument("--gate-adaptive", action=argparse.BooleanOptionalAction, default=True,
                    help="raise the onset with the room: max(--gate-db, measured noise floor + 12 dB), capped at "
                         "-38 dBFS so normal speech always opens it (default on; --no-gate-adaptive = static onset)")
    dm.add_argument("--silence-ms", type=int, default=700,
                    help="end-of-speech silence window in ms (default 700: clause pauses don't split a command)")
    dm.add_argument("--mic", default=None, help="PipeWire target node for pw-record (default: system default)")
    dm.add_argument("--no-debug-log", action="store_true",
                    help="disable the always-on debug flight recorder")
    dm.add_argument("--debug-dir", default=None,
                    help="override debug flight recorder root dir (default: ~/.local/state/popoff/debug)")
    dm.add_argument("--debug-max-mb", type=float, default=500.0,
                    help="max total MB across rolling debug sessions (default: 500)")
    dbg = sub.add_parser("debug", help="inspect or clean always-on debug flight recorder sessions")
    dbg_sub = dbg.add_subparsers(dest="debug_cmd", required=True)
    dp = dbg_sub.add_parser("path", help="print the latest debug session directory path")
    dp.add_argument("--debug-dir", default=None)
    dl = dbg_sub.add_parser("last", help="print a crisp timeline of the last N turns/events")
    dl.add_argument("--n", type=int, default=20)
    dl.add_argument("--json", action="store_true")
    dl.add_argument("--debug-dir", default=None)
    dc = dbg_sub.add_parser("clean", help="prune old debug sessions manually")
    dc.add_argument("--debug-dir", default=None)
    dc.add_argument("--max-mb", type=float, default=None, help="prune oldest sessions down to this total MB cap")
    dc.add_argument("--keep", type=int, default=1, help="number of newest sessions to keep (default: 1)")
    dc.add_argument("--all", dest="remove_all", action="store_true", help="remove all sessions including latest")
    idk = sub.add_parser("install-desktop", help="write popoff.desktop launcher entry")
    idk.add_argument("--dest", default="~/.local/share/applications")
    idk.add_argument("--exec", dest="exec_path", default=None)
    idk.add_argument("--print", dest="dry", action="store_true")
    isv = sub.add_parser("install-service", help="write user systemd service (~/.config/systemd/user/popoff.service)")
    isv.add_argument("--output", default=None, help="override destination unit path (default ~/.config/systemd/user/popoff.service)")
    isv.add_argument("--exec", dest="exec_path", default=None, help="override popoff executable path")
    isv.add_argument("--start-unmuted", action="store_true", help="start the systemd service already listening")
    isv.add_argument("--dry-run", "--print", dest="dry_run", action="store_true",
                     help="print the rendered unit file to stdout without writing it")
    sm = sub.add_parser("smoke", help="live Slice 2 smoke checks (spend-capped)")
    sm.add_argument("what", choices=["stt", "brain", "hud"])
    sm.add_argument("--out", default="work/smoke")
    sm.add_argument("--max-usd", type=float, default=0.25)
    b = sub.add_parser("bench")
    b.add_argument("what", choices=["corpus", "bakeoff", "report", "laneb"])
    b.add_argument("--out", default="work/bench")
    b.add_argument("--corpus", default="work/bench/corpus")
    b.add_argument("--run", default="")
    b.add_argument("--models", nargs="*")
    b.add_argument("--reps", type=int, default=2)
    b.add_argument("--max-usd", type=float, default=5.0)
    b.add_argument("--decider", default=DEFAULT_DECIDER, choices=BENCH_DECIDERS,
                   help="any registered decision model (gemini-decision-1 stays available here for A/B runs)")
    b.add_argument("--grounder", default="claude-haiku-5-5")
    return p


def daemon_config(a: argparse.Namespace) -> Any:
    from .daemon import DaemonConfig
    return DaemonConfig(live_host=a.live_host, decider=a.decider, grounder=a.grounder, max_usd=a.max_usd,
                        hud=not a.no_hud, start_unmuted=a.start_unmuted, hud_monitor=a.hud_monitor,
                        threshold_db=a.gate_db, silence_ms=a.silence_ms, gate_adaptive=a.gate_adaptive,
                        mic_target=a.mic, debug_log=not a.no_debug_log, debug_dir=a.debug_dir,
                        debug_max_mb=a.debug_max_mb)


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.cmd == "doctor":
        return doctor(a.json)
    if a.cmd == "observe":
        return observe(a.frame)
    if a.cmd == "ctl":
        if a.command in ("speed", "tts", "planner"):
            return ctl_value(a.command, a.value)
        return ctl(a.command, a.autostart)
    if a.cmd == "daemon":
        from .daemon import main as daemon_main
        return daemon_main(daemon_config(a))
    if a.cmd == "debug":
        from .debug import cmd_clean, cmd_last, cmd_path
        if a.debug_cmd == "path":
            return cmd_path(a.debug_dir)
        if a.debug_cmd == "last":
            return cmd_last(n=a.n, as_json=a.json, debug_dir=a.debug_dir)
        return cmd_clean(debug_dir=a.debug_dir, max_mb=a.max_mb, keep=a.keep, remove_all=a.remove_all)
    if a.cmd == "install-desktop":
        return install_desktop(a.dest, a.exec_path, a.dry)
    if a.cmd == "install-service":
        return install_service_cmd(a.output, a.exec_path, a.start_unmuted, a.dry_run)
    if a.cmd == "smoke":
        from .bench import smoke
        return smoke.run(a.what, Path(a.out), a.max_usd)
    return bench(a)


if __name__ == "__main__":
    raise SystemExit(main())
