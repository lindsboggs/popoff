"""Regressions for universal, app-agnostic voice control fixes. Each test names the scenario it reproduces.

Faked boundaries only: the AT-SPI reader / compositor / kernel input (council engine fixture), the cloud vision
grounder + decision model, the Gemini Live socket and the Anthropic HTTP transport. The engine, brain, turn decider,
Tier-0 router and STT client run for real.
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

from popoff.a11y.reader import _mark_popup_geometry_untrusted
from popoff.brain.brain import EngineDesk, VoiceBrain
from popoff.brain.fastlane import cid_label_matches, match_unique_exact_candidate
from popoff.brain.llm import BrainLLM
from popoff.brain.perceive import ScreenNeed
from popoff.brain.spend import SpendMeter
from popoff.core.bus import EventBus
from popoff.core.types import Candidate, Click, Client, FastPath, Frame, GPoint, GRect, Intent, Usage
from popoff.models.grounders import Grounder, Grounding
from popoff.models.registry import REGISTRY
from popoff.tier0.router import Tier0Router
from popoff.voice.stt import GeminiLiveStt, Utterance, is_tail_bleed_ghost
from popoff.voice.turn_decider import TurnDecider

from .conftest import FakeHypr
from .test_brain import FakeDesk, FakeTransport, kinds, plan, step
from .test_brain import Keys as AnthropicKeys
from .test_council_speed_pass import _make_engine_for_direct_click
from .test_omarchy_controls import HOST
from .test_voice import FakeWS, Keys, tone


class _Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def record(self, kind: str, **data: Any) -> None:
        self.events.append((kind, data))

    def kinds(self, kind: str) -> list[dict[str, Any]]:
        return [d for k, d in self.events if k == kind]

    def capture_async(self, *_a: Any, **_kw: Any) -> None:
        pass

    def record_exception(self, *_a: Any, **_kw: Any) -> None:
        pass


class _VisionGrounder:
    """The cloud Tier-2 grounder boundary: answers with a fixed on-screen point and records what it was asked."""

    spec = SimpleNamespace(id="fake-haiku", max_side=1280)

    def __init__(self, point: GPoint) -> None:
        self.point = point
        self.calls: list[str] = []

    def locate(self, text: str, frame: Frame) -> Grounding:
        self.calls.append(text)
        box = GRect(self.point.x - 20, self.point.y - 8, 40, 16)
        return Grounding(True, self.point, box, "grounded", 0.9, Usage("fake-haiku", usd=0.0001))


class _Capture:
    async def capture(self, rect: GRect, max_side: int = 1280) -> Frame:
        return Frame(b"jpeg", rect, 64, 48)


# ── 1. Real pointer clicks; AT-SPI is a read-only map (Turn #2/#3 clicked menu items via AT-SPI ``select``) ──

def test_open_popup_menu_items_are_clicked_by_real_pointer_at_vision_grounded_point() -> None:
    menu = [Candidate(0, "menu item", "Pin", GRect(144, 851, 323, 32)),
            Candidate(1, "menu item", "Mute site", GRect(144, 883, 323, 32)),
            Candidate(2, "push button", "Reload", GRect(300, 720, 34, 34))]
    _mark_popup_geometry_untrusted(menu)  # a popup surface is open: its menu rects are client-side guesses
    assert [c.pointer_ok for c in menu] == [False, False, True]

    async def go() -> None:
        eng, dec, clicked = _make_engine_for_direct_click(menu, read_gen=7)
        real = GPoint(420, 960)  # where the compositor really drew "Mute site" (nested Chrome: not its AT-SPI rect)
        menu.append(Candidate(3, "menu item", "(pixels)", GRect(400, 950, 40, 20)))  # what sits under ``real``
        eng.grounder = _VisionGrounder(real)  # type: ignore[assignment]
        eng.capture = _Capture()  # type: ignore[assignment]
        res = await eng.step(Intent("Mute site", eng.epoch.current), tier0=False, settle_mode="none")
        assert res.ok and res.tier == "tier2" and res.reason == "click"
        assert isinstance(res.action, Click) and res.action.point == real
        assert clicked == [3]  # the press landed on the grounded pixels, never at the guessed rect (id 1)
        assert eng.grounder.calls == ["Mute site (the menu item 'Mute site')"]  # type: ignore[attr-defined]
        # a trusted main-window control is still a 0 ms Tier-1 real click at its AT-SPI center
        res2 = await eng.step(Intent("Reload", eng.epoch.current), tier0=False, settle_mode="none")
        assert res2.ok and res2.tier == "tier1" and isinstance(res2.action, Click)
        assert res2.action.point == menu[2].rect.center and clicked[-1] == 2

    asyncio.run(go())


# ── 2. ``#cid`` validated against its label (Turn #4: "#105 menu item 'Unmute site'" clicked "Add tab to reading list") ──

def test_cid_label_matching_is_word_level_and_app_agnostic() -> None:
    add = Candidate(105, "menu item", "Add tab to reading list", GRect(0, 0, 10, 10))
    mute = Candidate(106, "menu item", "Mute site", GRect(0, 0, 10, 10))
    unmute = Candidate(107, "menu item", "Unmute site", GRect(0, 0, 10, 10))
    tab = Candidate(77, "page tab", "How 2022 Went from the Worst Year of My Life to the Best - YouTube",
                    GRect(0, 0, 10, 10))
    icon = Candidate(10, "list item", "", GRect(0, 0, 10, 10))
    assert not cid_label_matches("menu item 'Unmute site'", add)
    assert not cid_label_matches("Mute site", unmute) and not cid_label_matches("Unmute site", mute)
    assert cid_label_matches("menu item 'Mute site'", mute) and cid_label_matches("Mute site", mute)
    assert cid_label_matches("page tab 'How 2022 Went from the Worst Year of My Life'", tab)  # abbreviated
    assert cid_label_matches("page tab 'How 2022 Went from the Worst Year of My Life to the Best - Y'", tab)  # cut
    assert cid_label_matches("the Mute site button", mute)
    assert cid_label_matches("third server icon", icon)  # unnamed control: nothing contradicts the id
    # the describe() form the planner echoes now resolves locally too
    assert match_unique_exact_candidate("menu item 'Mute site'", [add, mute, unmute]) is mute


def test_mismatched_cid_is_rejected_and_the_label_text_resolves_instead() -> None:
    cands = [Candidate(105, "menu item", "Add tab to reading list", GRect(144, 932, 323, 32)),
             Candidate(106, "menu item", "Mute site", GRect(144, 883, 323, 32))]

    async def go() -> None:
        eng, dec, clicked = _make_engine_for_direct_click(cands, read_gen=7, decider_pick=None)  # type: ignore[arg-type]
        rec = _Recorder()
        eng.recorder = rec
        res = await eng.step(
            Intent("#105 menu item 'Unmute site'", eng.epoch.current, cid=105, cid_read_gen=7, cid_window="0x1",
                   fallback_label="menu item 'Add tab to reading list'"),
            tier0=False, settle_mode="none",
        )
        assert clicked == [] and not res.ok  # "Unmute site" isn't on screen: nothing is clicked at all
        assert dec.calls == ["menu item 'Unmute site'"]  # resolved by its label text, not the stale id
        assert rec.kinds("engine.cid_rejected") == [
            {"epoch": 1, "cid": 105, "label": "menu item 'Unmute site'",
             "actual": "menu item 'Add tab to reading list'"}]
        # an id whose control matches its label still clicks directly (0 ms, no decider call)
        res2 = await eng.step(
            Intent("#106 Mute site", eng.epoch.current, cid=106, cid_read_gen=7, cid_window="0x1"),
            tier0=False, settle_mode="none",
        )
        assert res2.ok and res2.timings.get("direct_cid") == 1.0 and clicked == [106] and len(dec.calls) == 1

    asyncio.run(go())


# ── 3. No eager mid-sentence launch (Turn #10) and no greedy switch_tab (Turn #13) ──

def test_launch_app_never_early_commits_deterministically_mid_sentence() -> None:
    model_says: list[str] = []

    def model(partial: str, _app: str) -> tuple[str, float, Usage]:
        model_says.append(partial)
        return ("WAIT", 0.9, Usage("gemini-decision-2"))

    d = TurnDecider(decide_fn=model)  # type: ignore[arg-type]
    launch = lambda _c: FastPath("launch_app", {"app": "Chrome"}, 1)  # noqa: E731
    dec = d.evaluate("Open the Chrome", match_fast=launch, quiet_ms=None)
    assert dec.action == "WAIT" and dec.source == "model" and model_says == ["Open the Chrome"]
    # the decision model may still judge a complete launch complete...
    d2 = TurnDecider(decide_fn=lambda _p, _a: ("ACT_NOW", 0.93, Usage("gemini-decision-2")))  # type: ignore[arg-type]
    assert d2.evaluate("Open calculator", match_fast=launch, quiet_ms=None).action == "ACT_NOW"
    # ...an idempotent fast path keeps its 0 ms deterministic commit, and "open X and ..." its lead clause
    ws = lambda _c: FastPath("workspace", {"id": 2}, 1)  # noqa: E731
    assert d.evaluate("Switch to workspace 2", match_fast=ws, quiet_ms=None).source == "deterministic"
    lead = d.evaluate("Open Chrome and", match_fast=launch, quiet_ms=None)
    assert lead.action == "START_CLAUSE" and lead.fast is not None and lead.fast.name == "launch_app"


def test_switch_tab_fast_lane_only_claims_title_like_tab_names(hypr: FakeHypr) -> None:
    chrome = Client("0xc", 7, "google-chrome", "Inbox - Google Chrome", GRect(0, 600, 2560, 1440), "21", 0, False, 0)
    r = Tier0Router(HOST, FakeHypr(hypr.layout, [chrome]), allow_external=True, desktop_dirs=[])  # type: ignore[arg-type]
    for said in ("Open Chrome settings on my current tab.", "Open a new tab", "go to the tab with my bank",
                 "show the settings for this tab"):
        for fp in (r.match_direct(said, 1), r.match(said, 1)):
            assert fp is None or fp.name != "switch_tab", (said, fp)
    docs = r.match_direct("switch to the Docs tab in Chrome", 1)
    assert docs is not None and docs.name == "switch_tab" and docs.args == {"query": "Docs"}
    yt = r.match("Switch to the YouTube tab.", 1)
    assert yt is not None and yt.name == "switch_tab" and yt.args == {"query": "YouTube"}


# ── 4. Single-word tail-bleed ghost turns (Turn #4: u=6 "tab." after "Mute the YouTube tab.") ──

def test_is_tail_bleed_ghost_keeps_intentional_short_commands() -> None:
    prev = ("mute", "the", "youtube", "tab")
    assert is_tail_bleed_ghost("tab.", prev)
    assert is_tail_bleed_ghost("YouTube tab.", prev)
    assert not is_tail_bleed_ghost("YouTube tab.", prev, max_words=1)
    for real in ("mute", "stop", "yes", "no", "Mute the", "close tab"):
        assert not is_tail_bleed_ghost(real, prev), real
    assert not is_tail_bleed_ghost("tab.", ())  # fresh socket: no bleed memory


def test_no_final_tail_bleed_ghost_never_becomes_a_turn_but_short_commands_do() -> None:
    async def go() -> None:
        turn = 0
        scripts: list[tuple[list[str], str | None]] = [
            (["Click mute"], "Click mute"),
            (["mute"], None),  # a real short no-final command: survives
            (["Mute the YouTube"], "Mute the YouTube tab."),  # (new socket after the no-final retire)
            (["tab."], None),  # the live ghost: quiet blip + the previous final's last word, no final segment
        ]

        async def server(ws: FakeWS, m: dict[str, Any]) -> None:
            nonlocal turn
            if "setup" in m:
                ws.push({"setupComplete": {}})
                return
            ri = m.get("realtimeInput") or {}
            if "activityStart" in ri:
                ws.push({"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "0.0s"}})
            elif "audio" in ri and turn < len(scripts):
                for txt in scripts[turn][0]:
                    ws.push({"serverContent": {"interimInputTranscription": {"text": txt}}})
            elif "activityEnd" in ri and turn < len(scripts):
                fin = scripts[turn][1]
                turn += 1
                if fin is not None:
                    ws.push({"serverContent": {"inputTranscription": {"text": fin}}})
                    ws.push({"serverContent": {"generationComplete": True}})
                ws.push({"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "1.0s"}})

        async def connect(_url: str, _headers: dict[str, str]) -> FakeWS:
            return FakeWS(server)

        stt = GeminiLiveStt(Keys(), connect=connect, end_grace_s=0.05)  # type: ignore[arg-type]
        finals: list[Utterance] = []
        partials: dict[int, list[str]] = {}
        stt.on_final = finals.append
        stt.on_partial = lambda u: partials.setdefault(u.id, []).append(u.text)

        async def utter() -> Utterance:
            n = len(finals)
            stt.begin()
            stt.send(tone(100, -20.0))
            stt.end()
            for _ in range(300):
                if len(finals) > n and not stt._pending:
                    return finals[-1]
                await asyncio.sleep(0.01)
            raise AssertionError("utterance did not finish")

        assert (await utter()).text == "Click mute"
        short = await utter()
        assert short.text == "mute" and short.no_final and short.bleed_dropped == ""
        assert (await utter()).text == "Mute the YouTube tab."
        ghost = await utter()
        assert ghost.no_final and ghost.text == "" and ghost.bleed_dropped == "tab."
        assert ghost.id not in partials  # never surfaced to the turn decider either
        await stt.close()

    asyncio.run(go())


# ── 5. Round 1 never plans blind on a cold WarmCache (Turn #19) + speech-hold visibility (Turn #18) ──

class _ColdWarm:
    """WarmCache right after the previous turn's click invalidated it."""

    def __init__(self) -> None:
        self.seeded: list[Any] = []

    def get(self, _client: Client) -> None:
        return None

    async def get_async(self, _client: Client, **_kw: Any) -> None:
        return None

    def seed(self, client: Client, rr: Any) -> bool:
        self.seeded.append(rr)
        return True


def test_round1_perception_reads_fresh_when_the_warm_cache_is_cold() -> None:
    cands = [Candidate(i, "list item", f"Server {i}", GRect(120, 760 + 60 * i, 48, 48)) for i in range(4)]

    async def go() -> None:
        eng, _dec, _clicked = _make_engine_for_direct_click(cands, read_gen=9)
        eng.warm = _ColdWarm()  # type: ignore[assignment]
        p = await EngineDesk(eng).perceive(ScreenNeed(ui=True))  # a plain round-1 command (no heavy/fresh need)
        assert p.ui_count == 4 and p.ui_source == "fresh" and len(p.ui) == 4
        assert eng.reader.read_calls == 1 and len(eng.warm.seeded) == 1  # type: ignore[attr-defined]

    asyncio.run(go())


def test_a_speech_hold_before_input_is_recorded_with_its_duration() -> None:
    async def go() -> None:
        rec = _Recorder()
        b = VoiceBrain(FakeDesk(), BrainLLM(AnthropicKeys(), FakeTransport([])), EventBus(), SpendMeter(1.0),
                       recorder=rec)  # type: ignore[arg-type]
        speaking = [True]
        b.hold_fn = lambda: speaking[0]
        loop = asyncio.get_running_loop()
        loop.call_later(0.08, lambda: speaking.__setitem__(0, False))  # the open utterance resolves
        t0 = time.monotonic()
        await b._hold_point(b.desk.epoch.current)
        assert time.monotonic() - t0 >= 0.07
        holds = rec.kinds("brain.hold")
        assert len(holds) == 1 and holds[0]["held_ms"] >= 70 and holds[0]["released"] == "speech_resolved"

    asyncio.run(go())


# ── 6. Tier-2 Haiku grounding emits only structured JSON (Turn #18: 223 prose tokens, 1720 ms) ──

class _AnthropicT:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.payloads: list[dict[str, Any]] = []

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
        self.payloads.append(payload)
        data = {"content": [{"type": "text", "text": json.dumps(self.reply)}],
                "usage": {"input_tokens": 2092, "output_tokens": 31}}
        return data, 590.0, 600.0


def test_haiku_grounder_requests_a_json_schema_matching_what_it_parses() -> None:
    frame = Frame(b"jpeg", GRect(5120, 1295, 1440, 1265), 1280, 1124)
    t = _AnthropicT({"found": True, "label": "third server", "box": [10, 300, 60, 350], "confidence": 0.9})
    g = Grounder(REGISTRY["claude-haiku-5-5"], AnthropicKeys(), t)  # type: ignore[arg-type]
    out = g.locate("third server icon in the server list", frame)
    oc = t.payloads[0]["output_config"]
    assert oc["effort"] == "low" and oc["format"]["type"] == "json_schema"
    schema = oc["format"]["schema"]
    assert schema["additionalProperties"] is False and schema["required"] == ["found"]
    assert set(schema["properties"]) == {"found", "label", "box", "confidence"}
    assert t.payloads[0]["thinking"] == {"type": "disabled"}
    assert out.found and out.point is not None and out.bbox is not None and out.label == "third server"
    # refusal stays a refusal
    t2 = _AnthropicT({"found": False})
    assert not Grounder(REGISTRY["claude-haiku-5-5"], AnthropicKeys(), t2).locate("x", frame).found  # type: ignore[arg-type]


# ── 7. Teaching mode: unshown later steps (Turn #15) + already-in-state toggles (Turn #3) ──

def test_teaching_keeps_visible_annotations_and_lists_unshown_later_steps_without_stuck_looping() -> None:
    teach = plan(step("annotate", target="Search engine", text="Search engine", args='{"kind":"step","number":1}'),
                 step("annotate", target="Search engine dropdown", text="Choose engine",
                      args='{"kind":"step","number":2}'),
                 say="Open Search engine, then pick your engine.")

    async def go() -> None:
        desk = FakeDesk(fail={"Search engine dropdown"})  # only visible after step 1 is used
        bus = EventBus()
        t = FakeTransport([teach, teach, teach])
        b = VoiceBrain(desk, BrainLLM(AnthropicKeys(), t), bus, SpendMeter(1.0))  # type: ignore[arg-type]
        await b.hear("Show me how to change the default search engine.")
        m = kinds(bus, "metrics")[-1]
        assert m["outcome"] == "done" and m["rounds"] == 1 and len(t.payloads) == 1  # no replan, no escalation
        assert m["models"] == ["claude-haiku-5-5"]
        assert [a["label"] for a in kinds(bus, "overlay_add")] == ["Search engine"]
        assert kinds(bus, "checklist")[-1]["items"] == [
            {"id": "item-1", "text": "Search engine", "status": "active"},
            {"id": "item-2", "text": "Choose engine", "status": "pending"}]
        assert desk.calls == [("click", "Search engine")]  # highlight-resolve only; nothing else emitted

    asyncio.run(go())


# ── review of 15a4dcd: hardening of the fixes above ──

def test_quoted_anchor_locators_never_short_circuit_as_an_exact_name() -> None:
    save = Candidate(1, "push button", "Save", GRect(0, 0, 10, 10))
    dark = Candidate(2, "check box", "Dark mode", GRect(0, 0, 10, 10))
    for spoken in ("button below 'Save'", "the link above 'Save'", "checkbox next to 'Dark mode'",
                   "icon left of 'Save'", "second 'Save'"):
        assert match_unique_exact_candidate(spoken, [save, dark]) is None, spoken  # -> decider / vision
    # a control's own describe()/compact_ui line still resolves at 0 ms, and only for that role
    assert match_unique_exact_candidate("push button 'Save'", [save, dark]) is save
    assert match_unique_exact_candidate("check box 'Dark mode' [checked]", [save, dark]) is dark
    assert match_unique_exact_candidate("link 'Save'", [save, dark]) is None


def test_cid_label_never_matches_on_a_one_letter_prefix_or_a_compact_ui_suffix() -> None:
    r = GRect(0, 0, 10, 10)
    for label, name in (("push button 'Delete account'", "D"), ("menu item 'Mute site'", "M"),
                        ("push button 'Save changes'", "S"), ("push button 'No'", "Notifications"),
                        ("menu item 'Close' [focused]", "Menu"), ("push button 'Reply' (in 'Inbox')", "Inbox")):
        assert not cid_label_matches(label, Candidate(9, "menu item", name, r)), (label, name)
    assert cid_label_matches("menu item 'Close' [focused]", Candidate(9, "menu item", "Close", r))
    assert cid_label_matches("push button 'Reply' (in 'Message 2')", Candidate(9, "push button", "Reply", r))
    # only a label as long as compact_ui's 50-char name cut may end in a truncated word
    full = "Keyboard shortcuts and accessibility preferences for everyone"
    cut = f"page tab '{full[:50]}'"
    assert cut.endswith(" f'") and cid_label_matches(cut, Candidate(9, "page tab", full, r))


def test_drag_scroll_and_slider_points_escalate_to_vision_for_untrusted_candidate_geometry() -> None:
    cands = [Candidate(0, "menu item", "Mute site", GRect(144, 883, 323, 32), pointer_ok=False),
             Candidate(1, "slider", "Volume", GRect(300, 1500, 400, 20), value="50%", pointer_ok=False),
             Candidate(2, "list item", "Pane", GRect(400, 800, 0, 0))]  # zero-size rect

    async def go() -> None:
        eng, _dec, _clicked = _make_engine_for_direct_click(cands, read_gen=7)
        real = GPoint(420, 960)
        eng.grounder = _VisionGrounder(real)  # type: ignore[assignment]
        eng.capture = _Capture()  # type: ignore[assignment]
        eng.prefer_semantic = False  # the slider's pointer path (no AT-SPI SetValue)
        epoch = eng.epoch.current
        obs = await eng.observe()
        res = SimpleNamespace(tier="none", confidence=None, timings={}, usage=[], target=None, target_label="")
        pt, _rect, _label, via_a11y = await eng._resolve_point("Mute site", obs, res, epoch)  # drag's resolver
        assert pt == real and via_a11y is False
        sc = await eng.scroll_at("Pane", 3, epoch, mode="highlight")
        assert sc.ok and sc.action is not None and sc.action.point == real
        sl = await eng.set_slider("Volume", 25, epoch, mode="highlight")
        assert sl.ok and isinstance(sl.action, Click) and sl.tier == "tier2"
        assert len(eng.grounder.calls) == 3  # type: ignore[attr-defined]

    asyncio.run(go())


def test_ghost_tail_is_dropped_when_the_turn_completes_without_a_final_segment() -> None:
    async def go() -> None:
        turn = 0
        scripts: list[tuple[list[str], str | None]] = [
            (["Mute the YouTube"], "Mute the YouTube tab."),
            (["tab."], None),  # interim, then generationComplete with no inputTranscription final
        ]

        async def server(ws: FakeWS, m: dict[str, Any]) -> None:
            nonlocal turn
            if "setup" in m:
                ws.push({"setupComplete": {}})
                return
            ri = m.get("realtimeInput") or {}
            if "activityStart" in ri:
                ws.push({"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "0.0s"}})
            elif "audio" in ri and turn < len(scripts):
                for txt in scripts[turn][0]:
                    ws.push({"serverContent": {"interimInputTranscription": {"text": txt}}})
            elif "activityEnd" in ri and turn < len(scripts):
                fin = scripts[turn][1]
                turn += 1
                if fin is not None:
                    ws.push({"serverContent": {"inputTranscription": {"text": fin}}})
                ws.push({"serverContent": {"generationComplete": True}})

        async def connect(_url: str, _headers: dict[str, str]) -> FakeWS:
            return FakeWS(server)

        stt = GeminiLiveStt(Keys(), connect=connect, end_grace_s=5.0)  # the grace path never runs here
        finals: list[Utterance] = []
        stt.on_final = finals.append

        async def utter() -> Utterance:
            n = len(finals)
            stt.begin()
            stt.send(tone(100, -20.0))
            stt.end()
            for _ in range(300):
                if len(finals) > n:
                    return finals[-1]
                await asyncio.sleep(0.01)
            raise AssertionError("utterance did not finish")

        assert (await utter()).text == "Mute the YouTube tab."
        ghost = await utter()
        assert not ghost.no_final and ghost.text == "" and ghost.bleed_dropped == "tab."
        await stt.close()

    asyncio.run(go())
