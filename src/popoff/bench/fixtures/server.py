"""Loopback fixture server: serves the fixture pages and records the click log they POST (Lane B ground truth).

``FixtureServer(extra_dir=...)`` also serves a QA pass's own pages: a path is looked up in ``extra_dir`` first, then
in ``directory`` (default: these bundled fixtures, so extra pages can still load ``fixture.js``)."""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).parent


class FixtureServer:
    def __init__(self, extra_dir: str | Path | None = None, directory: str | Path | None = None) -> None:
        self.log: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.roots = [Path(extra_dir)] if extra_dir is not None else []
        self.roots.append(Path(directory) if directory is not None else FIXTURES)
        outer = self

        class H(SimpleHTTPRequestHandler):
            def __init__(self, *a: Any, **kw: Any) -> None:
                super().__init__(*a, directory=str(outer.roots[-1]), **kw)

            def translate_path(self, path: str) -> str:
                hit = ""
                for root in outer.roots:  # first root that has the file wins
                    self.directory = str(root)
                    hit = super().translate_path(path)
                    if os.path.exists(hit):
                        return hit
                return hit

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("content-length") or 0)
                try:
                    ev = json.loads(self.rfile.read(n) or b"{}")
                except json.JSONDecodeError:
                    ev = {"bad": True}
                ev["rx"] = time.time()
                with outer._lock:
                    outer.log.append(ev)
                self.send_response(204)
                self.end_headers()

            def log_message(self, *a: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def url(self, page: str) -> str:
        return f"http://127.0.0.1:{self.port}/{page}"

    def events(self, since: float = 0.0) -> list[dict[str, Any]]:
        with self._lock:
            return [e for e in self.log if e.get("rx", 0) >= since]

    def wait_for(self, pred, timeout: float = 2.0, since: float = 0.0) -> dict[str, Any] | None:  # noqa: ANN001
        end = time.time() + timeout
        while time.time() < end:
            for e in self.events(since):
                if pred(e):
                    return e
            time.sleep(0.02)
        return None

    def close(self) -> None:
        self.httpd.shutdown()
