"""Capture isolated NestedDesktop snapshots for the 24-task capability-gap eval suite.

Never touches the host desktop, Chrome profile, D-Bus, AT-SPI, or audio: runs strictly inside
``NestedDesktop`` with ``hostguard`` verification before and after.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from ..a11y.reader import A11yReader
from ..actuate.actuator import Actuator
from ..actuate.backends.virtual import VirtualBackend
from ..capture.grim import GrimSource
from ..core.epoch import EpochClock
from ..core.types import Client, Key
from ..hypr.geometry import Layout
from ..hypr.ipc import HyprIPC
from . import corpus, hostguard, scenes
from .fixtures.server import FixtureServer
from .nested import NestedDesktop

MAIN_CORPUS = Path("work/bench/corpus")
DEFAULT_OUT = Path("work/bench/capability-eval/corpus")

TERM_ERROR_SCRIPT = r"""clear
printf '\033[1;32malex@linux-pc\033[0m:\033[1;34m~\033[0m$ systemctl status nightly-backup.service --no-pager\n'
cat <<'EOF'
× nightly-backup.service - Nightly encrypted backup to NAS
     Loaded: loaded (/etc/systemd/system/nightly-backup.service; enabled)
     Active: failed (Result: exit-code) since Thu 2026-12-17 02:00:14 EST; 45min ago
    Process: 41892 ExecStart=/usr/local/bin/nightly-backup.sh (code=exited, status=11)
   Main PID: 41892 (code=exited, status=11)

Dec 17 02:00:01 linux-pc nightly-backup.sh[41892]: INFO: starting backup of /home/alex -> /mnt/backup/2026-12-17
Dec 17 02:00:02 linux-pc nightly-backup.sh[41892]: WARN: metrics.local DNS lookup timed out (non-fatal, telemetry skipped)
Dec 17 02:00:14 linux-pc nightly-backup.sh[41892]: rsync: [receiver] write failed on "/mnt/backup/2026-12-17/home.tar.zst": No space left on device (28)
Dec 17 02:00:14 linux-pc nightly-backup.sh[41892]: rsync error: error in file IO (code 11) at receiver.c(380) [receiver=3.3.0]
Dec 17 02:00:14 linux-pc systemd[1]: nightly-backup.service: Failed with result 'exit-code'.
EOF
printf '\n\033[1;32malex@linux-pc\033[0m:\033[1;34m~\033[0m$ df -h / /mnt/backup\n'
cat <<'EOF'
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p2  468G  185G  260G  42% /
/dev/sda1       1.8T  1.8T     0 100% /mnt/backup
EOF
printf '\n\033[1;32malex@linux-pc\033[0m:\033[1;34m~\033[0m$ '
sleep 600
"""

TERM_BUILD_SCRIPT = r"""clear
printf '\033[1;32malex@linux-pc\033[0m:\033[1;34m~/projects\033[0m$ ls -la\n'
cat <<'EOF'
total 32
drwxr-xr-x 6 alex alex 4096 Dec 17 01:40 .
drwxr-xr-x 8 alex alex 4096 Dec 17 01:12 ..
drwxr-xr-x 4 alex alex 4096 Dec 17 01:40 build
drwxr-xr-x 2 alex alex 4096 Dec 17 01:38 dist
-rw-r--r-- 1 alex alex  912 Dec 16 22:10 Makefile
-rw-r--r-- 1 alex alex 1420 Dec 16 20:05 README.md
drwxr-xr-x 3 alex alex 4096 Dec 17 01:10 src
EOF
printf '\033[1;32malex@linux-pc\033[0m:\033[1;34m~/projects\033[0m$ '
sleep 600
"""


def _size_window(ipc: HyprIPC, client: Client, w: int, h: int) -> Client:
    addr = client.address
    ipc.dispatch(f'hl.dsp.focus({{ window = "address:{addr}" }})')
    ipc.dispatch(f'hl.dsp.window.float({{ action = "on", window = "address:{addr}" }})')
    ipc.dispatch(f'hl.dsp.window.resize({{ x = {w}, y = {h}, relative = false, window = "address:{addr}" }})')
    ipc.dispatch(f'hl.dsp.window.center({{ window = "address:{addr}" }})')
    time.sleep(0.35)
    return scenes.refresh(ipc, client)


def _save_snapshot(
    ipc: HyprIPC,
    reader: A11yReader,
    cap: GrimSource,
    client: Client,
    name: str,
    out: Path,
    *,
    extra: dict[str, Any] | None = None,
    max_side: int = 1280,
    size: tuple[int, int] | None = None,
) -> corpus.Snapshot:
    scenes.focus(ipc, client)
    if size is not None:
        client = _size_window(ipc, client, size[0], size[1])
    time.sleep(0.5)
    client = scenes.refresh(ipc, client)
    rr = reader.read(client)
    try:
        st_text = reader.read_text(client).render()
    except Exception:  # noqa: BLE001
        st_text = ""
    frame = cap.capture_sync(client.rect, max_side)
    meta = {
        "name": name,
        "client": {
            "cls": client.cls,
            "title": client.title,
            "rect": client.rect.as_list(),
            "monitor": client.monitor,
            "address": client.address,
        },
        "frame": {
            "crop": frame.crop.as_list(),
            "img_w": frame.img_w,
            "img_h": frame.img_h,
            "captured_ms": frame.captured_ms,
            "encode_ms": frame.encode_ms,
        },
        "total_nodes": rr.total_nodes,
        "walk_ms": rr.walk_ms,
        "toolkit": rr.toolkit,
        "extra": extra or {},
        "text": st_text,
        "candidates": [x.to_json() for x in rr.candidates],
    }
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1))
    (out / f"{name}.jpg").write_bytes(frame.jpeg)
    return corpus.Snapshot(
        name, meta["client"], rr.candidates, frame, rr.total_nodes, rr.walk_ms, rr.toolkit, extra or {}, text=st_text
    )


def _copy_base_snapshots(out: Path) -> list[str]:
    copied: list[str] = []
    if not MAIN_CORPUS.exists():
        return copied
    for name in ("chrome-form", "chrome-files", "chrome-canvas", "gtk-zenity-forms", "qt-omacalc", "blender"):
        j = MAIN_CORPUS / f"{name}.json"
        jpg = MAIN_CORPUS / f"{name}.jpg"
        if j.exists() and jpg.exists():
            shutil.copy2(j, out / f"{name}.json")
            shutil.copy2(jpg, out / f"{name}.jpg")
            copied.append(name)
    return copied


def _copy_g3_trace(out: Path, trace_dir: Path | None = None) -> bool:
    """Copy a 3-round trace (frames + metadata) from an optional recorded debug session for G3."""
    if trace_dir is None:
        env_dir = os.environ.get("POPOFF_G3_TRACE_DIR", "").strip()
        if not env_dir:
            return False
        trace_dir = Path(env_dir)
    if not trace_dir.exists():
        return False
    g3_dir = out / "g3-trace"
    g3_dir.mkdir(parents=True, exist_ok=True)
    frames_src = trace_dir / "frames"
    if frames_src.is_dir():
        for src in sorted(frames_src.glob("*.jpg"))[:3]:
            shutil.copy2(src, g3_dir / src.name)
    # Extract Turn 5's brain.plan + brain.perceive metadata cleanly
    events_file = trace_dir / "events.jsonl"
    if events_file.exists():
        events: list[dict[str, Any]] = []
        for line in events_file.read_text().splitlines():
            ev = json.loads(line)
            if ev.get("turn_id") == 5 and ev.get("kind") in (
                "turn.start", "brain.perceive", "brain.plan", "brain.decision", "turn.end"
            ):
                events.append(ev)
        (g3_dir / "turn5_events.json").write_text(json.dumps(events, indent=1))
    return True


def capture_eval_corpus(out: Path = DEFAULT_OUT, log=print) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    copied = _copy_base_snapshots(out)
    has_g3 = _copy_g3_trace(out)
    log(f"Copied base corpus: {copied}; G3 trace={has_g3}")

    before = hostguard.snapshot()
    srv = FixtureServer()
    nd = NestedDesktop()
    captured: list[str] = []
    try:
        s = nd.start()
        scenes.enter(s)
        ipc = HyprIPC(s)
        reader = A11yReader()
        cap = GrimSource(s, lambda: Layout(ipc.monitors()))
        vb = VirtualBackend(s, ipc)
        ep = EpochClock()
        act = Actuator(vb, ipc, lambda: Layout(ipc.monitors()), ep)

        # Write helper scripts inside private nested runtime dir
        err_sh = nd.rt / "term_error.sh"
        err_sh.write_text(TERM_ERROR_SCRIPT)
        bld_sh = nd.rt / "term_build.sh"
        bld_sh.write_text(TERM_BUILD_SCRIPT)

        # Launch isolated apps on separate workspaces so each gets clean framing
        apps = [
            scenes.AppSpec("pinta-blank", "HEADLESS-2", ["pinta"], "pinta", "", settle_s=3.0, workspace="10"),
            scenes.AppSpec("term-error", "HEADLESS-2", ["foot", "--title=alex@linux-pc:~", "bash", str(err_sh)],
                           "foot", "alex@linux-pc:~", settle_s=1.2, workspace="11"),
            scenes.AppSpec("term-build", "HEADLESS-2", ["foot", "--title=alex@linux-pc:~/projects", "bash", str(bld_sh)],
                           "foot", "alex@linux-pc:~/projects", settle_s=1.2, workspace="12"),
            scenes.AppSpec("chrome-modal", "HEADLESS-2", scenes.chrome_args(nd, srv.url("modal.html")),
                           "google-chrome", "Workspace settings", settle_s=2.0, workspace="13"),
            scenes.AppSpec("chrome-prefs", "HEADLESS-3", scenes.chrome_args(nd, srv.url("prefs.html")),
                           "google-chrome", "Preferences", settle_s=2.0, workspace="14"),
            scenes.AppSpec("chrome-chat", "HEADLESS-2", scenes.chrome_args(nd, srv.url("chat.html")),
                           "google-chrome", "Crew Hangout", settle_s=2.0, workspace="15"),
            scenes.AppSpec("chrome-files-fresh", "HEADLESS-2", scenes.chrome_args(nd, srv.url("files.html")),
                           "google-chrome", "Shared files", settle_s=2.0, workspace="16"),
            scenes.AppSpec(
                "chrome-youtube-tabs", "HEADLESS-2",
                scenes.chrome_args(nd, srv.url("youtube_tab.html")) + [srv.url("files.html")],
                "google-chrome", "", settle_s=2.5, workspace="17",
            ),
            scenes.AppSpec("wireshark-welcome", "HEADLESS-2", ["wireshark"],
                           "wireshark", "", settle_s=3.5, workspace="18"),
        ]
        clients = scenes.launch_all(nd, ipc, apps, timeout=30.0)

        sizes: dict[str, tuple[int, int] | None] = {
            "pinta-blank": (1600, 1050),
            "term-error": (1280, 900),
            "term-build": (1100, 820),
            "chrome-modal": (1280, 960),
            "chrome-prefs": None,  # portrait HEADLESS-3
            "chrome-chat": (1280, 900),
            "chrome-files-fresh": (1400, 960),
            "chrome-youtube-tabs": (1400, 960),
            "wireshark-welcome": (1680, 1080),
        }
        for name in ("pinta-blank", "term-error", "term-build", "chrome-modal", "chrome-prefs",
                     "chrome-chat", "chrome-files-fresh", "chrome-youtube-tabs", "wireshark-welcome"):
            snap = _save_snapshot(ipc, reader, cap, clients[name], name, out, size=sizes[name])
            captured.append(name)
            log(f"  captured {name:22s}: cls={snap.client['cls']} cands={len(snap.candidates)} "
                f"text={len(snap.text)}B img={snap.frame.img_w}x{snap.frame.img_h}")

        # Merge fresh screen text into chrome-files so G1 has real AT-SPI text + exact original candidates/frame
        fresh_files = json.loads((out / "chrome-files-fresh.json").read_text())
        if (out / "chrome-files.json").exists():
            orig_files = json.loads((out / "chrome-files.json").read_text())
            orig_files["text"] = fresh_files.get("text", "")
            (out / "chrome-files.json").write_text(json.dumps(orig_files, indent=1))
            log(f"  merged {len(orig_files['text'])}B screen text into chrome-files.json")

        # Also capture live Wireshark capturing on loopback + real Unsaved Packets quit dialog!
        scenes.kill_class(ipc, clients["wireshark-welcome"].cls)
        time.sleep(0.5)
        ws_cap_spec = scenes.AppSpec(
            "wireshark-capturing", "HEADLESS-2", ["wireshark", "-i", "lo", "-k"],
            "wireshark", "", settle_s=2.5, workspace="19",
        )
        ws_clients = scenes.launch_all(nd, ipc, [ws_cap_spec], timeout=25.0)
        ws_c = ws_clients["wireshark-capturing"]
        ws_c = _size_window(ipc, ws_c, 1680, 1080)
        # Generate a few real loopback packets
        subprocess.run(["curl", "-s", "-o", "/dev/null", srv.url("files.html")], timeout=5)
        time.sleep(1.5)
        ws_c = scenes.refresh(ipc, ws_c)
        snap_cap = _save_snapshot(ipc, reader, cap, ws_c, "wireshark-capturing", out)
        captured.append("wireshark-capturing")
        log(f"  captured wireshark-capturing   : title={snap_cap.client['title']!r} cands={len(snap_cap.candidates)} "
            f"text={len(snap_cap.text)}B img={snap_cap.frame.img_w}x{snap_cap.frame.img_h}")

        # Trigger Wireshark's real unsaved-packets Quit dialog (Ctrl+Q)
        scenes.focus(ipc, ws_c)
        time.sleep(0.3)
        known_before_q = {c.address for c in ipc.clients()}
        act.key(Key(("ctrl", "q"), ep.current))
        time.sleep(1.2)
        dlg_clients = [c for c in ipc.clients() if c.address not in known_before_q]
        if dlg_clients:
            dlg_c = dlg_clients[0]
            snap_dlg = _save_snapshot(ipc, reader, cap, dlg_c, "wireshark-unsaved", out)
            captured.append("wireshark-unsaved")
            log(f"  captured wireshark-unsaved     : title={snap_dlg.client['title']!r} cands={len(snap_dlg.candidates)} "
                f"text={len(snap_dlg.text)}B img={snap_dlg.frame.img_w}x{snap_dlg.frame.img_h}")
        else:
            ws_c2 = scenes.refresh(ipc, ws_c)
            snap_dlg = _save_snapshot(ipc, reader, cap, ws_c2, "wireshark-unsaved", out)
            captured.append("wireshark-unsaved")
            log(f"  captured wireshark-unsaved (in-window): title={snap_dlg.client['title']!r} cands={len(snap_dlg.candidates)}")

        vb.close()
    finally:
        nd.stop()
        srv.close()

    after = hostguard.snapshot()
    unchanged = hostguard.unchanged(before, after)
    log(f"Host AT-SPI unchanged: {unchanged}")
    if not unchanged:
        raise RuntimeError("hostguard detected host AT-SPI change during NestedDesktop capture!")
    return {"copied": copied, "captured": captured, "has_g3": has_g3, "host_unchanged": unchanged}


if __name__ == "__main__":
    capture_eval_corpus()
