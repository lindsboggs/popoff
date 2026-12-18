"""``org.a11y.Status.IsEnabled`` on the session bus. Toolkits (GTK, Chromium) only build/expose trees when it is
true; Hyprland sessions can report ``false`` even with the Qt/GNOME env vars set."""
from __future__ import annotations

import subprocess

from ..core.session import Session

_PROP = ["org.a11y.Bus", "/org/a11y/bus", "org.a11y.Status", "IsEnabled"]


def is_enabled(session: Session) -> bool | None:
    r = subprocess.run(["busctl", "--user", "get-property", *_PROP], capture_output=True, text=True, timeout=3,
                       env=session.child_env())
    if r.returncode != 0:
        return None
    return r.stdout.strip() == "b true"


def ensure_enabled(session: Session) -> bool:
    """Set IsEnabled=true (PopOff's startup does this while it runs). Returns the value read back."""
    if is_enabled(session):
        return True
    subprocess.run(["busctl", "--user", "set-property", *_PROP, "b", "true"], capture_output=True, timeout=3,
                   env=session.child_env(), check=False)
    return bool(is_enabled(session))
