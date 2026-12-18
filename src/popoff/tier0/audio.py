"""Native Linux / PipeWire per-application audio control via ``pactl`` (pipewire-pulse).

Lists active ``sink-inputs`` and adjusts volume or mute for a specific application without touching
system-wide ``@DEFAULT_AUDIO_SINK@`` volume.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

_SINK_INPUT_RE = re.compile(r"^Sink Input #(\d+)\s*$")
_PROP_RE = re.compile(r'^\s*([a-zA-Z0-9_.-]+)\s*=\s*"(.*)"\s*$')
_VOL_PCT_RE = re.compile(r"(\d+)%")
_WORD_RE = re.compile(r"[a-z0-9]+")

# Friendly spoken names -> PipeWire / PulseAudio application.name / binary tokens
_APP_AUDIO_ALIASES: dict[str, tuple[str, ...]] = {
    "chrome": ("google chrome", "chrome", "chromium"),
    "google chrome": ("google chrome", "chrome"),
    "chromium": ("chromium", "chrome"),
    "browser": ("google chrome", "chromium", "firefox", "brave", "zen"),
    "discord": ("discord", "vesktop", "webrtc voiceengine"),
    "spotify": ("spotify",),
    "firefox": ("firefox", "firefox-esr"),
    "steam": ("steam",),
    "obs": ("obs", "obs-studio"),
    "vlc": ("vlc",),
    "mpv": ("mpv",),
    "slack": ("slack",),
    "telegram": ("telegram", "telegram-desktop"),
}


@dataclass(frozen=True)
class AudioStream:
    index: int
    app_name: str = ""
    binary: str = ""
    node_name: str = ""
    media_name: str = ""
    pid: int | None = None
    muted: bool = False
    volume_pct: int | None = None


def parse_sink_inputs(raw: str) -> list[AudioStream]:
    """Parse ``pactl list sink-inputs`` text output into structured ``AudioStream`` entries."""
    streams: list[AudioStream] = []
    cur_idx: int | None = None
    props: dict[str, str] = {}
    muted = False
    vol_pct: int | None = None
    in_props = False

    def flush() -> None:
        nonlocal cur_idx, props, muted, vol_pct, in_props
        if cur_idx is None:
            return
        raw_pid = props.get("application.process.id", "").strip()
        pid = int(raw_pid) if raw_pid.isdigit() else None
        streams.append(AudioStream(
            index=cur_idx,
            app_name=props.get("application.name", ""),
            binary=props.get("application.process.binary", ""),
            node_name=props.get("node.name", ""),
            media_name=props.get("media.name", ""),
            pid=pid,
            muted=muted,
            volume_pct=vol_pct,
        ))
        cur_idx = None
        props = {}
        muted = False
        vol_pct = None
        in_props = False

    for line in raw.splitlines():
        m = _SINK_INPUT_RE.match(line)
        if m:
            flush()
            cur_idx = int(m.group(1))
            continue
        if cur_idx is None:
            continue
        stripped = line.strip()
        if stripped == "Properties:":
            in_props = True
            continue
        if in_props:
            pm = _PROP_RE.match(line)
            if pm:
                props[pm.group(1)] = pm.group(2)
                continue
        if stripped.startswith("Mute:"):
            muted = stripped.split(":", 1)[1].strip().lower() == "yes"
        elif stripped.startswith("Volume:"):
            pcts = [int(x) for x in _VOL_PCT_RE.findall(stripped)]
            if pcts:
                vol_pct = round(sum(pcts) / len(pcts))
    flush()
    return streams


def _norm(s: str) -> str:
    return " ".join(_WORD_RE.findall(s.lower()))


def _has_whole_phrase(haystack: str, phrase: str) -> bool:
    """Word-boundary match on already-normalized space-separated tokens (prevents 'obs' matching 'jobs')."""
    if not haystack or not phrase:
        return False
    return f" {phrase} " in f" {haystack} "


def match_audio_streams(
    streams: Sequence[AudioStream],
    app_query: str,
    *,
    client_pids: set[int] | None = None,
    exclude_pids: set[int] | None = None,
) -> list[AudioStream]:
    """Return matching PipeWire sink-inputs for ``app_query``, ordered by match specificity."""
    q = _norm(app_query)
    if not q or not streams:
        return []

    tokens = {q}
    for alias in _APP_AUDIO_ALIASES.get(q, ()):
        tokens.add(_norm(alias))

    pids = client_pids or set()
    excluded = exclude_pids or set()
    eligible = [s for s in streams if s.pid is None or s.pid not in excluded]
    if not eligible:
        return []

    # When exact Hyprland client PIDs match live streams, prefer those over name-only matches
    # (critical when two instances share application.name, e.g. personal Chrome vs chromium-debug).
    pid_matched = [s for s in eligible if s.pid is not None and s.pid in pids]
    if pid_matched:
        return pid_matched

    tier1: list[AudioStream] = []  # exact app/binary/node match
    tier2: list[AudioStream] = []  # whole-word / phrase match on app/binary/node/media

    for s in eligible:
        fields = [_norm(s.app_name), _norm(s.binary), _norm(s.node_name)]
        media = _norm(s.media_name)
        if any(f and f in tokens for f in fields):
            tier1.append(s)
            continue
        haystack = " ".join(f for f in (*fields, media) if f)
        if any(_has_whole_phrase(haystack, tok) for tok in tokens):
            tier2.append(s)

    return tier1 or tier2


def set_app_audio(
    sh: Callable[[list[str]], str],
    app_query: str,
    *,
    mute: bool | None = None,
    percent: int | None = None,
    delta: int | None = None,
    client_pids: set[int] | None = None,
    exclude_pids: set[int] | None = None,
) -> str:
    """Adjust PipeWire per-app audio via ``pactl`` for all sink-inputs matching ``app_query``."""
    app = app_query.strip()
    if not app:
        raise ValueError("Need an app name for per-app audio")
    if mute is None and percent is None and delta is None:
        raise ValueError("Need mute, percent, or delta for per-app audio")

    raw = sh(["pactl", "list", "sink-inputs"])
    streams = parse_sink_inputs(raw)
    matched = match_audio_streams(streams, app, client_pids=client_pids, exclude_pids=exclude_pids)
    if not matched:
        raise LookupError(f"No active audio stream found for '{app}'")

    label = matched[0].app_name or matched[0].binary or app
    for s in matched:
        sid = str(s.index)
        if percent is not None:
            pct = max(0, min(150, int(percent)))
            sh(["pactl", "set-sink-input-volume", sid, f"{pct}%"])
            if pct == 0:
                sh(["pactl", "set-sink-input-mute", sid, "1"])
            elif mute is None:
                sh(["pactl", "set-sink-input-mute", sid, "0"])
        elif delta is not None:
            amt = max(-100, min(100, int(delta)))
            if s.volume_pct is not None:
                base = 0 if s.muted else s.volume_pct
                nxt = max(0, min(150, base + amt))
                sh(["pactl", "set-sink-input-volume", sid, f"{nxt}%"])
                sh(["pactl", "set-sink-input-mute", sid, "1" if nxt == 0 else "0"])
            else:
                sign = "+" if amt >= 0 else "-"
                sh(["pactl", "set-sink-input-volume", sid, f"{sign}{abs(amt)}%"])
                if amt > 0:
                    sh(["pactl", "set-sink-input-mute", sid, "0"])
        if mute is not None:
            sh(["pactl", "set-sink-input-mute", sid, "1" if mute else "0"])

    if percent is not None:
        return f"set {label} volume to {max(0, min(150, int(percent)))}%"
    if delta is not None:
        amt = max(-100, min(100, int(delta)))
        direction = "up" if amt > 0 else "down"
        return f"turned {label} volume {direction} by {abs(amt)}%"
    return f"{'muted' if mute else 'unmuted'} {label}"
