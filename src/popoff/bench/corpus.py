"""Lane A: freeze real app windows (rendered in the isolated nested desktop) into a corpus of
(observation, frame, ground truth) snapshots that every model then replays identically, touching nothing live."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..a11y.reader import A11yReader
from ..capture.grim import GrimSource
from ..core.types import Candidate, Client, Frame, GRect
from ..hypr.ipc import HyprIPC
from . import scenes
from .fixtures.server import FixtureServer


@dataclass
class Snapshot:
    name: str
    client: dict[str, Any]
    candidates: list[Candidate]
    frame: Frame
    total_nodes: int
    walk_ms: float
    toolkit: str
    extra: dict[str, Any]
    text: str = ""

    @property
    def client_rect(self) -> GRect:
        return GRect(*self.client["rect"])


def capture(ipc: HyprIPC, reader: A11yReader, cap: GrimSource, clients: dict[str, Client], srv: FixtureServer,
            out: Path, max_side: int = 1280) -> dict[str, Snapshot]:
    out.mkdir(parents=True, exist_ok=True)
    snaps: dict[str, Snapshot] = {}
    for name, c in clients.items():
        scenes.focus(ipc, c)
        time.sleep(0.6)
        c = scenes.refresh(ipc, c)
        rr = reader.read(c)
        try:
            st_text = reader.read_text(c).render()
        except Exception:  # noqa: BLE001
            st_text = ""
        frame = cap.capture_sync(c.rect, max_side)
        extra: dict[str, Any] = {}
        if name == "chrome-canvas":
            extra["canvas_tools"] = canvas_ground_truth(reader, c, srv)
        meta = {"name": name, "client": {"cls": c.cls, "title": c.title, "rect": c.rect.as_list(), "monitor": c.monitor,
                                         "address": c.address},
                "frame": {"crop": frame.crop.as_list(), "img_w": frame.img_w, "img_h": frame.img_h,
                          "captured_ms": frame.captured_ms, "encode_ms": frame.encode_ms},
                "total_nodes": rr.total_nodes, "walk_ms": rr.walk_ms, "toolkit": rr.toolkit, "extra": extra,
                "text": st_text,
                "candidates": [x.to_json() for x in rr.candidates]}
        (out / f"{name}.json").write_text(json.dumps(meta, indent=1))
        (out / f"{name}.jpg").write_bytes(frame.jpeg)
        snaps[name] = Snapshot(name, meta["client"], rr.candidates, frame, rr.total_nodes, rr.walk_ms, rr.toolkit,
                               extra, text=st_text)
    return snaps


def canvas_ground_truth(reader: A11yReader, c: Client, srv: FixtureServer) -> dict[str, list[int]]:
    """Global rects of the canvas-drawn tools: Chrome's ``document web`` origin + the page's own tool geometry."""
    geo = srv.wait_for(lambda e: e.get("id") == "canvas-geometry", timeout=3)
    docs = [r for role, _n, r in reader.find_rects(c, {"document web"}) if r.w > 50]
    if geo is None or not docs:
        return {}
    doc = docs[0]
    s = float(geo.get("dpr") or 1.0)  # CSS px -> logical px (Chrome picks a non-1 DPR even at output scale 1)
    ox, oy = doc.x + geo["left"] * s, doc.y + geo["top"] * s
    return {f"tool-{t['id']}": [round(ox + t["x"] * s), round(oy + t["y"] * s), round(t["w"] * s), round(t["h"] * s)]
            for t in geo.get("tools", [])}


def load(path: Path) -> dict[str, Snapshot]:
    snaps = {}
    for j in sorted(path.glob("*.json")):
        m = json.loads(j.read_text())
        f = m["frame"]
        frame = Frame((path / f"{m['name']}.jpg").read_bytes(), GRect(*f["crop"]), f["img_w"], f["img_h"],
                      f["captured_ms"], f["encode_ms"])
        snaps[m["name"]] = Snapshot(m["name"], m["client"], [Candidate.from_json(x) for x in m["candidates"]], frame,
                                    m["total_nodes"], m["walk_ms"], m["toolkit"], m.get("extra", {}),
                                    text=str(m.get("text") or ""))
    return snaps
