"""Lane B: closed-loop verification inside the isolated nested desktop (never the host screen, input, D-Bus or AT-SPI).

Every case runs the real ``DesktopEngine.step`` (live AT-SPI read -> live model call -> real injected input or a
semantic AT-SPI action) and is verified by an *independent* effect: the fixture page's own click log (with
``isTrusted``), omacalc's display read back over AT-SPI, a text field's value, zenity's printed output, or the
absence of any event (cancel / takeover / highlight).
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..actuate.backends.virtual import VirtualBackend
from ..core.engine import DesktopEngine
from ..core.types import Client, GPoint, Intent, StepResult, TypeText
from ..models import registry
from ..models.creds import KeyStore
from ..models.deciders import Decider
from ..models.grounders import Grounder
from ..models.http import Transport
from . import hostguard, scenes
from .fixtures.server import FixtureServer
from .nested import NestedDesktop


@dataclass
class Case:
    name: str
    instruction: str
    expect: str
    verified: bool = False
    tier: str = ""
    reason: str = ""
    detail: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    usd: float = 0.0


class LaneB:
    def __init__(self, nd: NestedDesktop, srv: FixtureServer, clients: dict[str, Client], decider: Decider,
                 grounder: Grounder, log: Callable[[str], None] = print) -> None:
        self.nd, self.srv, self.clients, self.log = nd, srv, clients, log
        s = nd.session
        assert s is not None and not s.is_host
        from ..hypr.ipc import HyprIPC
        self.engine = DesktopEngine(s, VirtualBackend(s, HyprIPC(s)), decider, grounder)
        self.cases: list[Case] = []

    # ── helpers ──
    def client(self, name: str) -> Client:
        c = scenes.refresh(self.engine.ipc, self.clients[name])
        scenes.focus(self.engine.ipc, c)
        time.sleep(0.25)
        return scenes.refresh(self.engine.ipc, c)

    async def step(self, app: str, text: str, mode: str = "act", semantic: bool = True) -> StepResult:
        self.engine.prefer_semantic = semantic
        c = self.client(app)
        res = await self.engine.step(Intent(text, self.engine.epoch.current), mode=mode, client=c)  # type: ignore[arg-type]
        self.engine.prefer_semantic = True
        return res

    def page_events(self, since: float, ids: set[str] | None = None) -> list[dict[str, Any]]:
        return [e for e in self.srv.events(since) if ids is None or e.get("id") in ids]

    def wait_page(self, since: float, ident: str, timeout: float = 2.0) -> dict[str, Any] | None:
        return self.srv.wait_for(lambda e: e.get("id") == ident, timeout=timeout, since=since)

    def field_value(self, app: str, role: str, name: str) -> str:
        rr = self.engine.reader.read(scenes.refresh(self.engine.ipc, self.clients[app]))
        return next((c.value for c in rr.candidates if c.role == role and c.name == name), "")

    def calc_display(self) -> str:
        """omacalc's QML display is not exposed over AT-SPI (only its 20 buttons are), so read it back with local
        OCR (tesseract) from a nested-session grab of the top quarter of the window — an independent check."""
        import io
        import subprocess

        from PIL import Image, ImageOps

        from ..core.types import GRect
        c = scenes.refresh(self.engine.ipc, self.clients["qt-omacalc"])
        top = GRect(c.rect.x, c.rect.y, c.rect.w, c.rect.h // 4)
        f = self.engine.capture.capture_sync(top, 4000)
        im = ImageOps.invert(Image.open(io.BytesIO(f.jpeg)).convert("L"))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "7", "-c",
                            "tessedit_char_whitelist=0123456789.-"], input=buf.getvalue(), capture_output=True,
                           timeout=10)
        return r.stdout.decode(errors="replace").strip()

    def record(self, case: Case, res: StepResult | None, ok: bool, detail: str) -> None:
        case.verified, case.detail = ok, detail
        if res is not None:
            case.tier, case.reason = res.tier, res.reason
            case.timings = {k: round(v, 1) for k, v in res.timings.items()}
            case.usd = sum(u.usd for u in res.usage)
        self.cases.append(case)
        self.log(f"{'PASS' if ok else 'FAIL'} {case.name:28s} tier={case.tier:13s} {detail}  "
                 f"total={case.timings.get('total_ms', 0):.0f}ms reason={case.reason}")

    async def page_case(self, name: str, app: str, text: str, ident: str, semantic: bool = True,
                        want_trusted: bool | None = None) -> None:
        case = Case(name, text, ident)
        t = time.time()
        res = await self.step(app, text, semantic=semantic)
        ev = self.wait_page(t, ident)
        others = [e["id"] for e in self.page_events(t) if e.get("id") not in (ident, "canvas-geometry")]
        ok = ev is not None and not others and (want_trusted is None or ev.get("trusted") == want_trusted)
        self.record(case, res, ok, f"event={ev and {k: ev.get(k) for k in ('id', 'kind', 'trusted', 'value')}} "
                                   f"stray={others}")

    # ── cases ──
    async def run(self) -> list[Case]:
        e = self.engine
        # Tier 1 semantic (AT-SPI action, zero pointer motion)
        await self.page_case("t1-semantic-chrome-save", "chrome-form", "save my changes", "btn-save")
        await self.page_case("t1-semantic-chrome-rowctx", "chrome-files", "share the invoice", "share-1")
        # Tier 1 pointer (trusted virtual-pointer click planned from AT-SPI rects)
        await self.page_case("t1-pointer-chrome-checkbox", "chrome-form", "join the beta", "check-beta",
                             semantic=False, want_trusted=True)
        await self.page_case("t1-pointer-chrome-link", "chrome-files", "open meeting-notes.md", "open-3",
                             semantic=False, want_trusted=True)
        # Qt: semantic then pointer, verified on the calculator's own display
        case = Case("t1-qt-semantic+pointer", "AC, 7, ×, 8 (pointer), =", "56")
        await self.step("qt-omacalc", "clear the calculator")
        r1 = await self.step("qt-omacalc", "press seven")
        await self.step("qt-omacalc", "multiply")
        r2 = await self.step("qt-omacalc", "press eight", semantic=False)
        r3 = await self.step("qt-omacalc", "equals")
        disp = self.calc_display()
        self.record(case, r3, disp.replace(" ", "") == "56",
                    f"display={disp!r} tiers={[r.tier for r in (r1, r2, r3)]}")
        # Tier 2 on a zero-a11y canvas: decider must say NONE, grounder clicks, page logs the exact tool
        await self.page_case("t2-canvas-eraser", "chrome-canvas", "select the eraser tool", "tool-eraser",
                             want_trusted=True)
        await self.page_case("t2-canvas-blue", "chrome-canvas", "pick the blue color", "tool-blue",
                             want_trusted=True)
        # Text entry: keys path (<=32 chars) and clipboard-paste path (>32 chars), read back over AT-SPI
        case = Case("type-keys-chrome", "click the display name field + type", "Lane B Tester")
        r = await self.step("chrome-form", "click the display name field")
        await asyncio.to_thread(e.actuator.key, _key("ctrl+a", e))
        await e.act(TypeText("Lane B Tester", e.epoch.current))
        val = self.field_value("chrome-form", "entry", "Display name")
        self.record(case, r, val == "Lane B Tester", f"value={val!r}")
        long_text = "lane-b.closed-loop.verification@example.com"
        case = Case("type-paste-chrome", "click the email address field + paste", long_text[:40])
        r = await self.step("chrome-form", "click the email address field")
        await e.act(TypeText(long_text, e.epoch.current))
        val = self.field_value("chrome-form", "entry", "Email address")
        self.record(case, r, val == long_text[:40], f"value={val!r} (AT-SPI value is capped at 40 chars)")
        # GTK4: focus via GrabFocus or (untrusted extents) Tier 2, type, then submit semantically
        case = Case("gtk4-form-submit", "email + last name + add contact", "|Tester|zen@example.com|Family")
        ra = await self.step("gtk-zenity-forms", "type in the email field")
        await e.act(TypeText("zen@example.com", e.epoch.current))
        rb = await self.step("gtk-zenity-forms", "click the last name field")
        await e.act(TypeText("Tester", e.epoch.current))
        rc = await self.step("gtk-zenity-forms", "add the contact")
        await asyncio.sleep(0.5)
        out = scenes.zenity_output(self.nd)
        self.record(case, rc, "|Tester|zen@example.com|Family" in out and "ZENITY_EXIT=0" in out,
                    f"zenity={out.strip()!r} tiers={[ra.tier, rb.tier, rc.tier]} reasons={[ra.reason, rb.reason]}")
        # Highlight mode: target published, nothing emitted
        case = Case("highlight-no-click", "delete my account (highlight)", "no btn-delete event")
        t = time.time()
        n0 = len(e.bus.history)
        r = await self.step("chrome-form", "delete my account", mode="highlight")
        await asyncio.sleep(0.4)
        tgt = [x.data for x in e.bus.history[n0:] if x.kind == "target"]
        self.record(case, r, r.ok and bool(tgt) and not self.page_events(t, {"btn-delete"}),
                    f"target={tgt[:1]} events={self.page_events(t)}")
        # Cancel (barge-in) while the decider call is in flight: no event, no held keys
        case = Case("cancel-mid-decide", "export my data (cancelled)", "no btn-export event")
        t = time.time()
        c = self.client("chrome-form")
        task = asyncio.create_task(e.step(Intent("export my data", e.epoch.current), client=c))
        await asyncio.sleep(0.06)
        e.cancel("barge-in")
        r = await task
        await asyncio.sleep(0.5)
        self.record(case, r, r.reason.startswith("cancelled") and not self.page_events(t, {"btn-export"})
                    and not e.actuator.pressed, f"pressed={sorted(e.actuator.pressed)} events={self.page_events(t)}")
        # Human takeover: cursor moved by someone else while armed -> paused within the poll window, then blocked
        case = Case("takeover-pauses", "external cursor move while armed", "paused_by_human, next step blocked")
        c = self.client("chrome-form")
        e.actuator.move_to(c.rect.center, e.epoch.current)
        e.watch.arm()
        t0 = time.perf_counter()
        e.ipc.move_cursor(GPoint(c.rect.x + 40, c.rect.y + c.rect.h - 60))  # "the human"
        while e.state != "paused_by_human" and time.perf_counter() - t0 < 1.0:
            await asyncio.sleep(0.002)
        detect_ms = (time.perf_counter() - t0) * 1000
        e.watch.disarm()
        t = time.time()
        r = await e.step(Intent("save my changes", e.epoch.current), client=c)
        await asyncio.sleep(0.4)
        blocked = not self.page_events(t, {"btn-save"})
        e.resume()
        self.record(case, r, e.state == "idle" and blocked and detect_ms < 200 and r.reason.startswith("cancelled"),
                    f"detect_ms={detect_ms:.0f} blocked={blocked} step_reason={r.reason}")
        return self.cases


def _key(chord: str, e: DesktopEngine):  # noqa: ANN202
    from ..core.types import Key
    return Key(tuple(chord.split("+")), e.epoch.current)


def run(out: Path, decider_id: str = registry.DEFAULT_DECIDER, grounder_id: str = "claude-haiku-5-5",
        log: Callable[[str], None] = print) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    keys = KeyStore()
    for p in ("google", "anthropic", "openai", "explabs"):
        keys.get(p)  # load every key from the HOST keyring/env files before switching to the nested session
    transport = Transport()
    decider = Decider(registry.get(decider_id), keys, transport)
    grounder = Grounder(registry.get(grounder_id), keys, transport)
    before = hostguard.snapshot()
    srv = FixtureServer()
    nd = NestedDesktop()
    lane: LaneB | None = None
    result: dict[str, Any] = {}
    try:
        s = nd.start()
        scenes.enter(s)
        from ..hypr.ipc import HyprIPC
        ipc = HyprIPC(s)
        clients = scenes.launch_all(nd, ipc, scenes.default_apps(nd, srv, blender=False))
        decider.warm()
        grounder.warm()
        lane = LaneB(nd, srv, clients, decider, grounder, log)
        cases = asyncio.run(lane.run())
        result = {"decider": decider_id, "grounder": grounder_id, "cases": [asdict(c) for c in cases],
                  "passed": sum(c.verified for c in cases), "total": len(cases)}
    finally:
        if lane is not None:
            lane.engine.close()
        nd.stop()
        srv.close()
        transport.close()
    after = hostguard.snapshot()
    result["host_atspi_before"] = [asdict(x) for x in before]
    result["host_atspi_after"] = [asdict(x) for x in after]
    result["host_atspi_unchanged"] = hostguard.unchanged(before, after)
    (out / "lane_b.json").write_text(json.dumps(result, indent=1, default=str))
    from .report import laneb_markdown
    (out / "report.md").write_text(laneb_markdown(result))
    return result
