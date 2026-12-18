"""A stand-in top bar for the nested HUD smoke: a layer-shell surface across the top of one monitor that reserves
``--height`` px (exclusive zone), like a status bar on portrait monitors. The pill must sit below it.

``python -m popoff.bench.fakebar --monitor HEADLESS-2 --height 30`` (needs ``LD_PRELOAD=libgtk4-layer-shell.so``).
"""
from __future__ import annotations

import argparse
import sys

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk4LayerShell", "1.0")
from gi.repository import Gdk, Gtk  # noqa: E402
from gi.repository import Gtk4LayerShell as LS  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(prog="fakebar")
    p.add_argument("--monitor", required=True)
    p.add_argument("--height", type=int, default=30)
    a = p.parse_args()
    if not LS.is_supported():
        print("layer shell unsupported", file=sys.stderr)
        return 2

    def activate(app: Gtk.Application) -> None:
        prov = Gtk.CssProvider()
        prov.load_from_string("window.fakebar { background-color: #2b2f3a; }")
        Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), prov,
                                                  Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        w = Gtk.Window(application=app)
        w.add_css_class("fakebar")
        LS.init_for_window(w)
        LS.set_namespace(w, "fake-bar")
        LS.set_layer(w, LS.Layer.TOP)
        for e in (LS.Edge.TOP, LS.Edge.LEFT, LS.Edge.RIGHT):
            LS.set_anchor(w, e, True)
        LS.set_exclusive_zone(w, a.height)
        mons = Gdk.Display.get_default().get_monitors()
        for i in range(mons.get_n_items()):
            if mons.get_item(i).get_connector() == a.monitor:
                LS.set_monitor(w, mons.get_item(i))
        w.set_default_size(1, a.height)
        w.set_child(Gtk.Label(label="fake bar (exclusive zone)"))
        w.present()
        print("fakebar: up", flush=True)

    app = Gtk.Application(application_id=None)
    app.connect("activate", activate)
    return app.run([])


if __name__ == "__main__":
    sys.exit(main())
