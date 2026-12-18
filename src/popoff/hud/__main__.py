"""``python -m popoff.hud``: preload gtk4-layer-shell *before* GTK is imported, then run the HUD."""
import ctypes
import sys

for _lib in ("libgtk4-layer-shell.so", "libgtk4-layer-shell.so.0"):
    try:
        ctypes.CDLL(_lib, mode=ctypes.RTLD_GLOBAL)
        break
    except OSError:
        continue

from popoff.hud.app import main  # noqa: E402

sys.exit(main())
