"""PopOff always-on Debug Flight Recorder & inspection helpers."""
from __future__ import annotations

from .inspect import cmd_clean, cmd_last, cmd_path, format_timeline, latest_session, load_events, summarize_timeline
from .recorder import (
    DEFAULT_MAX_MB,
    FlightRecorder,
    PruneReport,
    RecorderStats,
    annotate_frame,
    clean_sessions,
    default_debug_dir,
    dir_size_bytes,
    list_sessions,
    prune_sessions,
)

__all__ = [
    "DEFAULT_MAX_MB",
    "FlightRecorder",
    "PruneReport",
    "RecorderStats",
    "annotate_frame",
    "clean_sessions",
    "cmd_clean",
    "cmd_last",
    "cmd_path",
    "default_debug_dir",
    "dir_size_bytes",
    "format_timeline",
    "latest_session",
    "list_sessions",
    "load_events",
    "prune_sessions",
    "summarize_timeline",
]
