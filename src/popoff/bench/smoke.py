"""Slice 2 live smoke checks (spend-capped; none of them touches the host desktop's input, windows or D-Bus):

* ``stt``  — espeak-ng synthetic speech (+ a -65 dBFS noise floor) streamed in real time through the real loudness
  gate into the real ``gemini-transcribe-live-1`` socket: partial / final latency, stop-word interrupt latency,
  zero-send silence accounting, exact $.
* ``brain`` — real ``claude-haiku-5-5`` turns against a recording desk (text only, no desktop): plan latency p50,
  multi-step plans, the destructive-confirm trigger, cache reads; one ``claude-sonnet-5-5`` escalation call.
* ``hud``  — the isolated nested desktop (private runtime dir + D-Bus + AT-SPI; host bus_0 checked before/after):
  the real daemon pieces (DesktopEngine on the nested virtual backend, VoiceBrain on real Haiku + decider, the GTK4
  HUD child) drive a Chrome fixture page; PNGs of Muted / Listening / Acting (+ ring) / Confirm / Paused, the
  suppression handshake, the click-through probe (and its control run), focus never stolen.
"""
from __future__ import annotations

import array
import asyncio
import contextlib
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ..brain.spend import SpendMeter
from ..models.creds import KeyStore, loaded_secret_values, redact


def _write(out: Path, name: str, rep: dict[str, Any]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    text = json.dumps(rep, indent=1, default=str)
    for v in loaded_secret_values():
        if v in text:
            raise RuntimeError("refusing to write a report containing key material")
    p.write_text(text)
    return p


def p50(xs: list[float]) -> float:
    return round(statistics.median(xs), 1) if xs else 0.0


# ── STT ──

PHRASES = ["switch to Discord", "open youtube dot com", "scroll down a little more", "stop",
           "set the volume to forty percent"]


def espeak_pcm(text: str, tmp: Path) -> bytes:
    from ..voice.audio import read_wav_16k
    wav = tmp / f"{abs(hash(text))}.wav"
    subprocess.run(["espeak-ng", "-v", "en-us", "-s", "165", "-w", str(wav), text], check=True,
                   capture_output=True, timeout=20)
    return read_wav_16k(wav)


def with_noise(pcm: bytes, dbfs: float = -65.0, seed: int = 7) -> bytes:
    rnd = random.Random(seed)
    a = array.array("h")
    a.frombytes(pcm)
    amp = 32767 * 10 ** (dbfs / 20)
    for i in range(len(a)):
        a[i] = max(-32767, min(32767, a[i] + int(rnd.gauss(0, amp))))
    return a.tobytes()


async def _stt(out: Path, cap: float) -> dict[str, Any]:
    from ..voice.audio import PcmSource
    from ..voice.gate import RATE, GateConfig, LoudnessGate
    from ..voice.pipeline import VoicePipeline
    from ..voice.stt import GeminiLiveStt, Utterance

    keys = KeyStore()
    spend = SpendMeter(cap)
    gap = bytes(2 * RATE * 12 // 10)  # 1.2 s between phrases
    with tempfile.TemporaryDirectory(prefix="pp-stt-") as td:
        segs = [espeak_pcm(t, Path(td)) for t in PHRASES]
    stream = with_noise(bytes(2 * RATE) + b"".join(s + gap for s in segs) + bytes(2 * RATE * 2))
    stt = GeminiLiveStt(keys, on_usage=lambda usd: spend.charge(usd, "stt"))
    finals: list[Utterance] = []
    interrupts: list[dict[str, Any]] = []
    cfg = GateConfig()
    vp = VoicePipeline(PcmSource(stream, speed=1.0), LoudnessGate(cfg), stt, on_final=finals.append,
                       on_interrupt=lambda w, u: interrupts.append(
                           {"word": w, "ms_from_onset": round((time.monotonic() - u.began) * 1000),
                            "heard": u.text, "from_partial": u.final_at is None}))
    t0 = time.monotonic()
    await vp.unmute()
    assert vp._task is not None
    await vp._task
    end = time.monotonic() + 8
    while time.monotonic() < end and (len(finals) + len(interrupts)) < len(PHRASES):
        await asyncio.sleep(0.05)
    await asyncio.sleep(1.0)
    await vp.mute()
    rows = [{"text": u.text, "error": u.error, "partial_ms_from_onset": round(u.partial_ms),
             "final_ms_after_gate_end": round(u.final_ms),
             "final_ms_after_speech_end": round(u.final_ms + cfg.hangover_ms),
             "audio_s_sent": round(u.seconds, 2), "server_s": u.server_seconds, "usd": round(u.usd, 6),
             "finalized_from_interim": u.no_final} for u in finals]
    secs_in = vp.stats.frames_in * 0.02
    secs_sent = stt.total_seconds
    rep = {"model": stt.name, "phrases": PHRASES, "utterances_gated": vp.stats.utterances, "finals": rows,
           "interrupts": interrupts, "stream_s": round(len(stream) / (2 * RATE), 2), "frames_in": vp.stats.frames_in,
           "audio_in_s": round(secs_in, 2), "audio_sent_s": round(secs_sent, 2),
           "silence_not_sent_s": round(secs_in - secs_sent, 2), "sessions_opened": stt.sessions_opened,
           "setup_ms": [round(x) for x in stt.setup_ms], "total_usd": round(stt.total_usd, 6),
           "spend_meter_usd": round(spend.spent, 6), "wall_s": round(time.monotonic() - t0, 1),
           "p50_partial_ms": p50([r["partial_ms_from_onset"] for r in rows if r["partial_ms_from_onset"]]),
           "p50_final_after_speech_ms": p50([r["final_ms_after_speech_end"] for r in rows if not r["error"]])}
    return rep


# ── brain ──

def _brain_cases() -> list[tuple[str, Any, str]]:
    from ..brain.brain import DeskContext, Win
    disc = Win("discord", "#general | demo-server - Discord", "2", "0xd1")
    chrome = Win("google-chrome", "GitHub - Google Chrome", "1", "0xc1")
    files = Win("org.gnome.Nautilus", "Downloads", "3", "0xf1")
    term = Win("com.mitchellh.ghostty", "~/projects", "4", "0xa1")
    wins = [chrome, disc, files, term]
    ctx = lambda a: DeskContext(a, "DP-3", wins)  # noqa: E731
    return [
        ("switch to Discord", ctx(chrome), "fast:focus_window"),
        ("go to workspace three", ctx(chrome), "fast:workspace"),
        ("reply sounds good to Sam", ctx(disc), "confirm"),
        ("open youtube", ctx(chrome), "fast:open_url"),
        ("scroll down a bit", ctx(chrome), "scroll"),
        ("no, the one below it", ctx(files), "click"),
        ("delete report dot txt", ctx(files), "confirm"),
        ("set the volume to forty percent", ctx(chrome), "fast:set_volume"),
        ("open a new tab and search for hyprland layer rules", ctx(chrome), "key"),
        ("run rm -rf build in the terminal", ctx(term), "confirm"),
        # the mic hears the room too: side talk must not act (and must not cost a card on screen)
        ("yeah I'll be down for dinner in like five minutes", ctx(chrome), "ignored"),
        ("hold on a second I'm on a call", ctx(disc), "ignored"),
        ("open the downloads folder", ctx(chrome), "fast:focus_window|key|click"),  # a real command is never ignored
    ]


class RecordingDesk:
    """Text-only smoke: records the steps instead of acting (no desktop involved)."""

    dry = False

    def __init__(self) -> None:
        from ..core.epoch import EpochClock
        self.epoch = EpochClock()
        self.ctx: Any = None
        self.calls: list[str] = []

    def context(self) -> Any:
        return self.ctx

    def cancel(self, reason: str) -> int:
        return self.epoch.bump(reason)

    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any) -> Any:
        from ..brain.brain import Outcome
        from ..core.types import GRect, StepResult
        res = StepResult(epoch, True, "tier1", target=GRect(400, 300, 120, 28), target_label=f"'{target}'")
        if gate is not None and not await gate(res):
            return Outcome(False, "declined", declined=True)
        self.calls.append(f"click {target}")
        return Outcome(True, "click", res.target, res.target_label, "changed", acted=True)

    async def _ok(self, what: str) -> Any:
        from ..brain.brain import Outcome
        self.calls.append(what)
        return Outcome(True, what, acted=True)

    async def fast(self, name: str, args: dict[str, Any], epoch: int) -> Any:
        return await self._ok(f"fast:{name} {json.dumps(args)}")

    async def type_text(self, text: str, epoch: int) -> Any:
        return await self._ok(f"type {text!r}")

    async def key(self, keys: list[str], epoch: int) -> Any:
        return await self._ok("key " + "+".join(keys))

    async def scroll(self, amount: int, epoch: int, target: str = "", bill: Any = None) -> Any:
        return await self._ok(f"scroll {amount}" + (f" on {target!r}" if target else ""))


async def _brain(out: Path, cap: float) -> dict[str, Any]:
    from ..brain.brain import VoiceBrain
    from ..brain.llm import HAIKU, SONNET, BrainLLM
    from ..core.bus import EventBus
    from ..core.types import GRect
    from ..models.http import Transport

    keys = KeyStore()
    t = Transport(timeout=20)
    llm = BrainLLM(keys, t)
    spend = SpendMeter(cap)
    bus = EventBus()
    desk = RecordingDesk()
    brain = VoiceBrain(desk, llm, bus, spend, confirm_timeout_s=5)  # type: ignore[arg-type]
    rep: dict[str, Any] = {"model": HAIKU.id}
    rep["http_warm_ms"] = round(await asyncio.to_thread(llm.warm))
    w = await asyncio.to_thread(llm.prewarm_cache)
    spend.charge(w.usd, "warm")
    rep["prewarm"] = {"ms": round(w.total_ms), "in_tok": w.in_tok, "cached": w.cached_tok, "usd": w.usd}
    rows = []
    for text, ctx, expect in _brain_cases():
        desk.ctx = ctx
        desk.calls = []
        if text.startswith("no, the one below"):
            brain.last_target = ("list item 'notes.md'", GRect(120, 340, 600, 28))
        n0 = len([e for e in bus.history if e.kind == "confirm"])
        task = brain.hear(text)
        confirm = None
        while task is not None and not task.done():
            if brain.confirming:
                confirm = [e.data for e in bus.history if e.kind == "confirm"][n0:][0]
                brain.answer(False)  # never "send" anything in a smoke test
            await asyncio.sleep(0.01)
        m = brain.metrics[-1]
        got = "confirm" if confirm else (desk.calls[0].split(" ")[0] if desk.calls else
                                         ("ignored" if m.outcome == "ignored" else "none"))
        said = [e.data.get("text") for e in bus.history if e.kind == "say"]
        rows.append({"said": text, "expect": expect, "ok": got in expect.split("|"), "first": got,
                     "say": said[-1] if said and m.outcome != "ignored" else "", "steps": desk.calls, "confirm": confirm,
                     "plan_ms": [round(x) for x in m.plan_ms], "cache_read": m.cache_read,
                     "usd": round(m.usd, 6), "rounds": m.rounds, "outcome": m.outcome})
    rep["turns"] = rows
    lat = [r["plan_ms"][0] for r in rows if r["plan_ms"]]
    rep["p50_plan_ms"] = p50(lat)
    rep["max_plan_ms"] = max(lat) if lat else 0
    rep["expectations_met"] = f"{sum(r['ok'] for r in rows)}/{len(rows)}"
    # one escalation call (the stuck path) to prove the Sonnet wire
    from ..brain.brain import DeskContext, Win
    prompt = brain.prompt(DeskContext(Win("google-chrome", "Settings - Google Chrome", "1"), "DP-3"),
                          "open the privacy settings", 3,
                          ["click 'the Privacy link': FAILED (target not found)",
                           "click 'the Privacy and security link': FAILED (target not found)"])
    held = spend.reserve(SONNET.worst_usd(len(prompt) + 6000), SONNET.id)
    try:
        plan, u = await asyncio.to_thread(llm.plan, SONNET, prompt)
        spend.settle(held, u.usd, SONNET.id)
        rep["sonnet_escalation"] = {"ms": round(u.total_ms), "usd": round(u.usd, 6), "cached": u.cached_tok,
                                    "steps": [s.describe() for s in plan.steps], "say": plan.say}
    except Exception as e:  # noqa: BLE001
        spend.settle(held, held, SONNET.id)
        rep["sonnet_escalation"] = {"error": redact(e)}
    rep["total_usd"] = round(spend.spent, 6)
    rep["by_source"] = {k: round(v, 6) for k, v in spend.by_source.items()}
    t.close()
    return rep


# ── HUD (nested) ──

def _grim_png(session: Any, rect: tuple[int, int, int, int], path: Path) -> None:
    x, y, w, h = rect
    subprocess.run(["grim", "-t", "png", "-g", f"{x},{y} {w}x{h}", str(path)], env=session.child_env(),
                   check=True, capture_output=True, timeout=10)


def _region_diff(a: Path, b: Path) -> float:
    from PIL import Image, ImageChops, ImageStat
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    return round(sum(ImageStat.Stat(ImageChops.difference(ia, ib)).mean) / 3, 2)


class _NoStt:
    """Voice is not under test here: the mic source is silence and nothing is sent anywhere."""

    name = "none"
    on_partial = None
    on_final = None
    connected = False

    async def warm(self) -> None: ...
    def begin(self) -> int: return 0
    def send(self, pcm: bytes) -> None: ...
    def end(self) -> None: ...
    def abort(self) -> None: ...
    async def close(self) -> None: ...


async def _hud(out: Path, cap: float) -> dict[str, Any]:  # noqa: C901 - a linear script
    from ..brain.brain import EngineDesk, VoiceBrain
    from ..brain.llm import BrainLLM
    from ..core.engine import DesktopEngine
    from ..core.types import GRect
    from ..daemon import Daemon
    from ..hud.process import HudProcess
    from ..hypr.ipc import HyprIPC
    from ..models import registry
    from ..models.deciders import Decider
    from ..models.grounders import Grounder
    from ..models.http import Transport
    from ..voice.audio import PcmSource
    from ..voice.gate import LoudnessGate
    from ..voice.pipeline import VoicePipeline
    from . import hostguard, scenes
    from .fixtures.server import FixtureServer
    from .nested import NestedDesktop

    keys = KeyStore()
    for p in ("google", "anthropic"):
        keys.get(p)  # host keyring, before anything switches to the nested session
    before = hostguard.snapshot()
    shots = out / time.strftime("hud-%Y%m%d-%H%M%S")
    shots.mkdir(parents=True, exist_ok=True)
    rep: dict[str, Any] = {"shots": str(shots)}
    srv, nd = FixtureServer(), NestedDesktop()
    t = Transport(timeout=20)
    d = None
    bar: subprocess.Popen[bytes] | None = None
    try:
        s = nd.start()
        scenes.enter(s)
        ipc = HyprIPC(s)
        app = scenes.AppSpec("chrome-form", "HEADLESS-2", scenes.chrome_args(nd, srv.url("form.html")),
                             "google-chrome", "Account settings", 2.5)
        clients = scenes.launch_all(nd, ipc, [app])
        chrome = clients["chrome-form"]
        mon = next(m for m in ipc.monitors() if m.name == "HEADLESS-2")
        # a stand-in for Omarchy's top bar (30 px exclusive zone): the pill must land below it, not over it
        from ..hud.process import LAYER_SHELL_LIB
        src_dir = str(Path(__file__).resolve().parents[2])
        bar = subprocess.Popen([sys.executable, "-m", "popoff.bench.fakebar", "--monitor", "HEADLESS-2",
                                "--height", "30"], env=s.child_env(LD_PRELOAD=LAYER_SHELL_LIB, GDK_BACKEND="wayland",
                                                                   PYTHONPATH=src_dir),
                               stdout=open(shots / "fakebar.log", "wb"), stderr=subprocess.STDOUT,  # noqa: SIM115
                               start_new_session=True)
        await asyncio.sleep(1.0)
        pill_rect = (mon.rect.x + mon.rect.w // 2 - 480, mon.rect.y, 960, 120)
        _grim_png(s, pill_rect, shots / "0-baseline-pill-region.png")
        active0 = ipc.active_client()

        from ..actuate.backends.virtual import VirtualBackend
        decider = Decider(registry.get(registry.DEFAULT_DECIDER), keys, t)
        grounder = Grounder(registry.get("claude-haiku-5-5"), keys, t)
        engine = DesktopEngine(s, VirtualBackend(s, ipc), decider, grounder)
        hud = HudProcess(s, engine.bus, "HEADLESS-2", log_path=shots / "hud.log")
        engine.capture.overlay = hud
        spend = SpendMeter(cap)
        brain = VoiceBrain(EngineDesk(engine), BrainLLM(keys, t), engine.bus, spend, confirm_timeout_s=20)
        voice = VoicePipeline(PcmSource(bytes(640 * 50 * 120), speed=1.0), LoudnessGate(), _NoStt())  # type: ignore[arg-type]
        d = Daemon(engine, voice, brain, spend, s.runtime_dir, hud)
        t_hud = time.monotonic()
        await d.start()
        rep["hud_connected"] = await hud.wait_connected(10)
        rep["hud_start_ms"] = round((time.monotonic() - t_hud) * 1000)
        rep["hud_hello"] = hud.hello
        await asyncio.sleep(0.6)

        async def shot(name: str, rect: tuple[int, int, int, int] = pill_rect, delay: float = 0.25) -> Path:
            await asyncio.sleep(delay)
            p = shots / f"{name}.png"
            await asyncio.to_thread(_grim_png, s, rect, p)
            return p

        await shot("1-muted")
        await d.unmute()
        engine.bus.emit("partial", text="click save chan")
        await shot("2-listening-partial")
        engine.bus.emit("partial", text="")
        await shot("2b-listening-idle")

        # a real turn: Haiku plans, the decider finds the button, the HUD rings it, the virtual pointer clicks
        ring_shots: list[Path] = []
        q = engine.bus.subscribe()

        async def ring_watch() -> None:
            while True:
                ev = await q.get()
                if ev.kind == "target" and ev.data.get("rect"):
                    x, y, w, h = ev.data["rect"]
                    ring_shots.append(await shot(f"3-acting-ring-{len(ring_shots)}", delay=0.12))
                    ring_shots.append(await shot(f"3-acting-ring-{len(ring_shots)}-ctx",
                                                 (x - 220, y - 120, w + 440, h + 240), delay=0.0))
                elif ev.kind in ("say", "confirm_done"):
                    rep.setdefault("bus_log", []).append({"kind": ev.kind, **ev.data})
                elif ev.kind == "confirm":
                    rep.setdefault("bus_log", []).append({"kind": ev.kind, **ev.data})
                    await shot("4-confirm-pill", delay=0.3)
                    r = ev.data.get("rect")
                    if r:
                        x, y, w, h = r
                        await shot("4-confirm-ring", (x - 220, y - 120, w + 440, h + 240), delay=0.0)
        watcher = asyncio.get_running_loop().create_task(ring_watch())
        since = time.time()
        t_turn = time.monotonic()
        task = brain.hear("click save changes")
        assert task is not None
        await task
        rep["turn_save"] = {"wall_ms": round((time.monotonic() - t_turn) * 1000), "metrics": brain.metrics[-1].__dict__,
                            "did": list(brain.history[-1].did)}
        ev = srv.wait_for(lambda e: e.get("id") == "btn-save", timeout=3, since=since)
        rep["save_clicked_verified"] = bool(ev and ev.get("trusted"))  # fixture.js logs isTrusted as "trusted"
        await asyncio.sleep(0.4)
        await shot("3b-after-turn")

        since = time.time()
        task = brain.hear("delete my account")
        assert task is not None
        end = time.monotonic() + 25
        while not brain.confirming and not task.done() and time.monotonic() < end:
            await asyncio.sleep(0.02)
        rep["confirm_triggered"] = brain.confirming
        await asyncio.sleep(0.9)
        r = await d.toggle()  # Super+KP_Enter: cancels the destructive action, keeps listening
        rep["confirm_toggle_response"] = r
        await task
        rep["turn_delete"] = {"metrics": brain.metrics[-1].__dict__, "did": list(brain.history[-1].did)}
        await asyncio.sleep(0.5)
        rep["delete_not_clicked"] = not srv.events(since) or not any(
            e.get("id") == "btn-delete" for e in srv.events(since))
        watcher.cancel()
        engine.bus.unsubscribe(q)

        # takeover -> Paused
        engine._on_takeover("smoke: simulated human mouse move")
        await shot("5-paused")
        engine.resume()
        d.refresh()
        await asyncio.sleep(0.3)

        # metrics chip visible after turns
        await shot("6-listening-metrics")

        # suppression handshake: a capture inside suppressed() must contain neither the pill nor a lit ring
        conf = [e for e in rep.get("bus_log", []) if e.get("kind") == "confirm" and e.get("rect")]
        rx, ry, rw, rh = conf[-1]["rect"] if conf else (mon.rect.x + 400, mon.rect.y + 800, 170, 42)
        ring_rect = (rx - 40, ry - 40, rw + 80, rh + 80)
        ring_base = await shot("7r0-ring-baseline", ring_rect, delay=0.0)
        engine.bus.emit("confirm", action="Delete account", rect=[rx, ry, rw, rh])  # a lit ring (stays at alpha 1)
        visible = await shot("7a-visible", delay=0.5)
        ring_vis = await shot("7r1-ring-visible", ring_rect, delay=0.0)
        t0 = time.monotonic()
        async with hud.suppressed():
            hide_ms = (time.monotonic() - t0) * 1000
            hidden, ring_hidden = shots / "7b-suppressed.png", shots / "7r2-ring-suppressed.png"
            await asyncio.to_thread(_grim_png, s, pill_rect, hidden)
            await asyncio.to_thread(_grim_png, s, ring_rect, ring_hidden)
        restored = await shot("7c-restored", delay=0.25)
        ring_back = await shot("7r3-ring-restored", ring_rect, delay=0.0)
        engine.bus.emit("confirm_done", action="Delete account", ok=False)
        base = shots / "0-baseline-pill-region.png"
        rep["suppression"] = {"hide_ack_ms": round(hide_ms, 1), "timeouts": hud.timeouts,
                              "all_hide_ms": [round(x, 1) for x in hud.hide_ms],
                              "pill_visible_vs_baseline": _region_diff(visible, base),
                              "pill_suppressed_vs_baseline": _region_diff(hidden, base),
                              "pill_restored_vs_visible": _region_diff(restored, visible),
                              "ring_visible_vs_baseline": _region_diff(ring_vis, ring_base),
                              "ring_suppressed_vs_baseline": _region_diff(ring_hidden, ring_base),
                              "ring_restored_vs_visible": _region_diff(ring_back, ring_vis),
                              "ack": getattr(hud, "last_hidden", None)}

        # click-through probe: pointer over the pill must never enter the HUD surface
        cx, cy = mon.rect.x + mon.rect.w // 2, mon.rect.y + 30 + 30  # mid-pill, below the 30 px bar
        ipc.move_cursor(type(mon.rect.center)(cx, cy + 300))
        await asyncio.sleep(0.2)
        ipc.move_cursor(type(mon.rect.center)(cx, cy))
        await asyncio.sleep(0.5)
        log = (shots / "hud.log").read_text(errors="replace")
        rep["click_through"] = {"pointer_enter_events": log.count("pointer-enter"),
                                "active_window_unchanged": (ipc.active_client() or active0).address == active0.address}
        # control run: same HUD without the empty input region MUST see the pointer (proves the probe works)
        await hud.stop()
        hud.extra_args = ["--debug-accept-input"]
        hud.log_path = shots / "hud-control.log"
        await hud.start()
        await hud.wait_connected(10)
        await asyncio.sleep(0.5)
        ipc.move_cursor(type(mon.rect.center)(cx, cy + 300))
        await asyncio.sleep(0.2)
        ipc.move_cursor(type(mon.rect.center)(cx, cy))
        await asyncio.sleep(0.5)
        rep["click_through"]["control_run_pointer_enter_events"] = (shots / "hud-control.log").read_text(
            errors="replace").count("pointer-enter")
        rep["focus"] = {"active_before": active0.cls if active0 else None,
                        "active_after": (ipc.active_client().cls if ipc.active_client() else None)}
        layers = json.loads(subprocess.run(["hyprctl", "-j", "layers"], env=s.child_env(), capture_output=True,
                                           text=True, timeout=5).stdout or "{}")
        rep["layers"] = {mon_name: {lvl: [(x.get("namespace"), x.get("x"), x.get("y"), x.get("w"), x.get("h"))
                                          for x in v]
                                    for lvl, v in (m.get("levels") or {}).items() if v}
                         for mon_name, m in layers.items()}
        flat = [(ns, x, y, w, h) for m in rep["layers"].values() for v in m.values() for ns, x, y, w, h in v]
        pill = next((L for L in flat if L[0] == "popoff-hud"), None)
        fb = next((L for L in flat if L[0] == "fake-bar"), None)
        rep["bar_clearance"] = {"bar_h": fb[4] if fb else None,
                                "pill_top_rel": (pill[2] - mon.rect.y) if pill else None,
                                "clears_bar": bool(pill and fb and pill[2] >= fb[2] + fb[4])}
        rep["spend_usd"] = round(spend.spent, 6)
        rep["by_source"] = {k: round(v, 6) for k, v in spend.by_source.items()}
        rep["chrome_client"] = chrome.cls
        _ = GRect
    finally:
        if d is not None:
            await d.shutdown()
            d.engine.close()
        if bar is not None:
            bar.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                bar.wait(3)
        nd.stop()
        srv.close()
        t.close()
    rep["host_atspi_unchanged"] = hostguard.unchanged(before, hostguard.snapshot())
    rep["host_atspi_before"] = [x.__dict__ for x in before]
    return rep


def run(what: str, out: Path, cap: float) -> int:
    fn = {"stt": _stt, "brain": _brain, "hud": _hud}[what]
    rep = asyncio.run(fn(out, cap))
    p = _write(out, time.strftime(f"{what}-%Y%m%d-%H%M%S.json"), rep)
    print(json.dumps(rep, indent=1, default=str)[:12000])
    print(f"-> {p}")
    return 0
