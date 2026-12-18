"""Regression tests for adversarial voice QA findings and FixtureServer extra_dir support.

Fakes stand only at boundaries: the mic frames, the STT socket, the model APIs, libatspi / the app's text field, the
desktop engine, and the compositor."""
from __future__ import annotations

import asyncio
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from popoff.a11y.reader import MULTILINE_REPLACE_MAX
from popoff.brain.brain import ASK_FALLBACK, VoiceBrain
from popoff.brain.llm import BrainLLM
from popoff.brain.plan import Step, clip_words, confirm_reply, needs_confirm, weak_yes
from popoff.brain.spend import SpendMeter
from popoff.core.control import send
from popoff.core.epoch import EpochClock
from popoff.core.types import Intent, TypeText
from popoff.daemon import Daemon
from popoff.hud.model import confirm_text
from popoff.models.http import ProviderError
from popoff.voice.audio import PcmSource
from popoff.voice.gate import FRAME_BYTES, LoudnessGate
from popoff.voice.pipeline import VoicePipeline, stop_word
from popoff.voice.stt import Utterance

from .conftest import FakeHypr
from .test_desktop_qa import FakeField, reader, text_engine, typed
from .test_brain import FakeDesk, Keys, kinds, make, plan, step, until
from .test_daemon_hud import EngineBackedDesk, FakeEngine, make_daemon
from .test_voice import FakeStt, quiet, tone

CHAIN = plan(*(step("click", target=t) for t in ("Notifications", "Search", "Upload avatar", "Export my data",
                                                  "Save changes")))


# ── High #1: speaking up mid-chain holds the remaining clicks ──

@pytest.mark.parametrize("text,final,want", [
    ("Hold on... hold on.", False, "hold on"), ("hang on a sec", False, "hang on"), ("No, no, no, no!", False, "no"),
    ("never mind", False, "never mind"), ("Abort!", False, "abort"), ("whoa whoa", False, "whoa"),
    ("no wait", False, "wait"), ("No.", True, "no"),
    ("No", False, None),  # a partial "no" may still become "no, the one below it": that is a steer, not a stop
    ("no, the one below it", True, None), ("pause the video", True, None), ("hold the shift key", True, None),
    ("wait for the page to load", True, None), ("Okay, okay, I'm coming!", True, None)])
def test_natural_interrupt_phrases(text: str, final: bool, want: str | None) -> None:
    assert stop_word(text, final=final) == want


class HookDesk(EngineBackedDesk):
    """The desktop boundary, plus a hook that fires right after the n-th action lands (user starts speaking)."""

    def __init__(self, engine: FakeEngine, at: int, hook: Any, **kw: Any) -> None:
        super().__init__(engine, **kw)
        self.at, self.hook = at, hook

    async def _emit(self, epoch: int, what: tuple[str, Any]) -> Any:
        out = await super()._emit(epoch, what)
        if len(self.calls) == self.at:
            self.hook()
        return out


def hold_daemon(tmp: Path, plans: list[dict[str, Any]], at: int = 2, llm_delay: float = 0.0):  # noqa: ANN201
    """A daemon whose real VoicePipeline + VoiceBrain hear the user start speaking right after action ``at``."""
    from .test_brain import FakeTransport
    eng = FakeEngine(EpochClock())
    stt = FakeStt()
    voice = VoicePipeline(PcmSource(b""), LoudnessGate(), stt)  # type: ignore[arg-type]

    def onset() -> None:  # 200 ms of speech through the real gate: the utterance opens (no final yet)
        pcm = tone(200, -25.0)
        for i in range(0, len(pcm), FRAME_BYTES):
            voice.feed(pcm[i:i + FRAME_BYTES])
    desk = HookDesk(eng, at, onset, delay=0.03)
    llm = BrainLLM(Keys(), FakeTransport(plans, llm_delay))  # type: ignore[arg-type]
    brain = VoiceBrain(desk, llm, eng.bus, SpendMeter(1.0), confirm_timeout_s=3)
    d = Daemon(eng, voice, brain, brain.spend, tmp)
    d.muted = False  # listening (the mic process itself is the faked boundary: frames are fed directly)
    return d, desk, stt


def _final(stt: FakeStt, text: str) -> None:
    u = Utterance(stt.next_id)
    u.finals = [text] if text else []
    stt.on_final(u)  # type: ignore[misc]


@pytest.mark.parametrize("said", ["Hold on... hold on.", "No, no, no, no!"])
def test_speaking_up_mid_chain_holds_the_next_clicks_then_the_interrupt_cancels(tmp_path: Path, said: str) -> None:
    async def go() -> None:
        d, desk, stt = hold_daemon(tmp_path, [CHAIN])
        task = d.brain.hear("Click Notifications, then Search, then Upload avatar, then Export, then Save changes")
        await until(lambda: d.voice.speaking)
        await asyncio.sleep(0.3)  # ~0.8 s of speech + STT later the final comes; nothing fires meanwhile
        assert len(desk.calls) == 2
        _final(stt, said)  # the whole utterance is an interrupt: cancel, never a brain turn
        assert task is not None
        await asyncio.wait([task], timeout=1)
        await asyncio.sleep(0.1)
        assert len(desk.calls) == 2 and desk.cancels == [f"voice: {stop_word(said, final=True)}"]
        assert not d.brain.busy
    asyncio.run(go())


def test_noise_that_never_becomes_words_resumes_the_held_chain(tmp_path: Path) -> None:
    async def go() -> None:
        d, desk, stt = hold_daemon(tmp_path, [CHAIN])
        task = d.brain.hear("Click Notifications, then Search, then Upload avatar, then Export, then Save changes")
        await until(lambda: d.voice.speaking)
        await asyncio.sleep(0.2)
        assert len(desk.calls) == 2
        _final(stt, "")  # a cough: the utterance resolves with no words
        assert task is not None
        await task
        assert [c[1] for c in desk.calls] == ["Notifications", "Search", "Upload avatar", "Export my data",
                                              "Save changes"]
    asyncio.run(go())


def test_new_command_mid_chain_waits_for_the_chain_then_runs(tmp_path: Path) -> None:
    """A-then-B: speaking up holds the next click while the user talks; once the follow-up is final it is queued, the
    chain finishes, and the follow-up runs right after it (only a stop word cancels the chain)."""
    async def go() -> None:
        export = plan(step("click", target="Export my data"))
        d, desk, stt = hold_daemon(tmp_path, [CHAIN, export], llm_delay=0.05)
        d.brain.hear("Click Notifications, then Search, then Upload avatar, then Export, then Save changes")
        await until(lambda: d.voice.speaking)
        _final(stt, "And then click Export my data again.")
        await until(lambda: not d.brain.busy, timeout=4.0)
        assert [c[1] for c in desk.calls] == ["Notifications", "Search", "Upload avatar", "Export my data",
                                              "Save changes", "Export my data"]
        assert desk.cancels == []
    asyncio.run(go())


def test_side_chatter_mid_chain_is_ignored_and_the_chain_resumes() -> None:
    async def go() -> None:
        ignore = {"steps": [], "done": True, "ignore": True}
        b, desk, t, _ = make([CHAIN, ignore], desk=FakeDesk(delay=0.03), llm_delay=0.05)
        first = b.hear("Click Notifications, then Search, then Upload avatar, then Export, then Save changes")
        await until(lambda: len(desk.calls) == 1)
        second = b.hear("yeah I'll be down in five minutes")  # someone else in the room: queued, never disruptive
        assert first is not None and second is not None
        await first
        assert [c[1] for c in desk.calls] == ["Notifications", "Search", "Upload avatar", "Export my data",
                                              "Save changes"]
        await second
        assert len(t.payloads) == 2 and b.metrics[-1].outcome == "ignored"
        assert len(desk.calls) == 5 and desk.cancels == []
    asyncio.run(go())


# ── High #2: multi-line text boxes are replaced / appended to, terminals never ──

@pytest.mark.parametrize("mode,want", [("replace", "call mom at 6"), ("append", "Groceries: eggs\nmilk and bread")])
def test_textarea_replace_and_append(mode: str, want: str) -> None:
    f = FakeField("Groceries: eggs", {"editable", "multi line", "focused"})
    reader()._prepare_typing(f, mode)
    f.type("call mom at 6" if mode == "replace" else "\nmilk and bread")
    assert f.value == want  # not "call mom at 6Groceries: eggs"


def test_a_long_multi_line_document_is_appended_to_never_wiped() -> None:
    doc = "x" * (MULTILINE_REPLACE_MAX + 1)
    f = FakeField(doc, {"editable", "multi line", "focused"})
    assert reader()._prepare_typing(f, "replace") == "caret-end"
    f.type("!")
    assert f.value == doc + "!"


def test_refused_textarea_caret_falls_back_to_ctrl_end(hypr: FakeHypr) -> None:
    from popoff.actuate import keys as K
    e = text_engine(hypr, prep="failed:multi")
    try:
        asyncio.run(e.step(Intent("the notes box", e.epoch.current)))
        e.actuator.backend.log.clear()
        how = asyncio.run(e.act(TypeText("milk", e.epoch.current, "append")))
        ctrl, end = K.code("ctrl"), K.code("end")
        assert typed(e)[:4] == [("key", ctrl, True), ("key", end, True), ("key", end, False), ("key", ctrl, False)]
        assert how == "keys (append via ctrl+end)"
    finally:
        e.watch.close()


# ── High #3: natural confirmations, no loops, no bare "okay" ──

@pytest.mark.parametrize("text,want", [
    ("Yes, I'm sure.", True), ("Yeah, go ahead and send it.", True), ("Sure, why not.", True), ("Yes please", True),
    ("Yep, do it", True), ("Confirm", True), ("Send it", True), ("Delete it.", True), ("Absolutely", True),
    ("Of course", True), ("Yep, that's right", True), ("Go", True),
    ("Okay.", None), ("Sure.", None), ("Please", None), ("Okay, okay, I'm coming!", None),
    ("Yes, but change the name first.", None), ("Sure, switch to Chrome instead", None),
    ("Actually, just click Export my data.", None),
    ("Yeah, don't send it", False), ("I'm not sure", False), ("Never mind.", False), ("Hold on... hold on.", False),
    ("No wait", False), ("yes, stop", False), ("no", False)])
def test_confirm_reply_accepts_natural_yeses_and_rejects_caveats(text: str, want: bool | None) -> None:
    assert confirm_reply(text) is want


def test_confirm_reply_accepts_the_pending_actions_own_words() -> None:
    assert confirm_reply("Yes, delete the account", "Delete account") is True
    assert confirm_reply("Yes, delete the folder", "Delete account") is None  # not what is pending


@pytest.mark.parametrize("text", ["Yes, I'm sure.", "Yeah, go ahead and send it.", "Sure, why not."])
def test_natural_yes_approves_on_the_first_ask(text: str) -> None:
    async def go() -> None:
        b, desk, t, bus = make([plan(step("click", target="Delete account"))])
        task = b.hear("Delete my account.")
        await until(lambda: b.confirming)
        b.hear(text)
        assert task is not None
        await task
        assert desk.calls == [("click", "Delete account")] and len(kinds(bus, "confirm")) == 1 and len(t.payloads) == 1
    asyncio.run(go())


def test_bare_okay_from_the_room_neither_approves_nor_declines() -> None:
    async def go() -> None:
        b, desk, _, bus = make([plan(step("click", target="Delete account"))])
        task = b.hear("Delete my account.")
        await until(lambda: b.confirming)
        assert weak_yes("Okay.")
        b.hear("Okay.")
        await asyncio.sleep(0.05)
        assert b.confirming and desk.calls == []  # still asking
        b.hear("Yes.")
        assert task is not None
        await task
        assert desk.calls == [("click", "Delete account")]
    asyncio.run(go())


# ── no silent dead ends ──

class RaisingDesk(FakeDesk):
    async def click(self, target: str, epoch: int, highlight_only: bool, gate: Any, bill: Any = None) -> Any:
        raise ProviderError("gemini-decision-1: HTTP 503")


def test_model_error_inside_a_step_shows_a_card_and_ends_the_turn_cleanly() -> None:
    async def go() -> None:
        b, _, _, bus = make([plan(step("click", target="Save changes"))], desk=RaisingDesk())
        task = b.hear("click save changes")
        assert task is not None
        await task  # never dies with an unretrieved exception
        assert any(s["text"].startswith("Model error") for s in kinds(bus, "say"))
        assert kinds(bus, "metrics")[-1]["outcome"] == "error" and not b.busy
    asyncio.run(go())


def test_an_ask_with_no_text_still_shows_a_card() -> None:
    async def go() -> None:
        b, _, _, bus = make([plan(step("ask"))])
        task = b.hear("add milk and bread to the notes")
        assert task is not None
        await task
        assert kinds(bus, "say")[-1]["text"] == ASK_FALLBACK
    asyncio.run(go())


def test_a_direct_command_is_never_dropped_as_side_chatter() -> None:
    async def go() -> None:
        ignore = {"steps": [], "done": True, "ignore": True}
        b, desk, t, bus = make([ignore, plan(step("click", target="the purple Launch button"))],
                               desk=FakeDesk(fail={"the purple Launch button"}))
        task = b.hear("Click the purple Launch button.")
        assert task is not None
        await task
        assert len(t.payloads) >= 2 and "direct command" in t.prompts()[1]
        assert kinds(bus, "metrics")[-1]["outcome"] != "ignored"
    asyncio.run(go())


# ── idle "Pause it." reaches the brain ──

@pytest.mark.parametrize("active", [False, True])
def test_idle_pause_it_is_a_command_busy_pause_it_interrupts(active: bool) -> None:
    stt = FakeStt()
    got: list[str] = []
    VoicePipeline(PcmSource(b""), LoudnessGate(), stt,  # type: ignore[arg-type]
                  on_final=lambda u: got.append("final:" + u.text),
                  on_interrupt=lambda w, u: got.append("interrupt:" + w), is_active=lambda: active)
    u = Utterance(4)
    u.finals = ["Pause it."]
    stt.on_final(u)  # type: ignore[misc]
    assert got == (["interrupt:pause"] if active else ["final:Pause it."])


# ── double-tap Super+KP_Enter at a confirm ──

def test_double_tap_toggle_at_a_confirm_declines_and_stays_listening(tmp_path: Path) -> None:
    async def go() -> None:
        d, eng, desk, src, _ = make_daemon(tmp_path, [plan(step("click", target="Delete account"))])
        await d.start(start_unmuted=True)
        try:
            d.brain.hear("nuke the account")
            await until(lambda: d.brain.confirming)
            r1 = asyncio.ensure_future(send(tmp_path, "toggle"))
            await asyncio.sleep(0.06)
            r2 = await send(tmp_path, "toggle")
            assert (await r1).get("declined") is True and r2.get("debounced") is True
            assert not d.muted and src.running and desk.calls == []
            await asyncio.sleep(0.5)
            assert (await send(tmp_path, "toggle"))["state"] == "muted"  # a deliberate later tap still mutes
        finally:
            await d.shutdown()
    asyncio.run(go())


# ── confirm labels say what will happen, cut on word boundaries ──

def test_confirm_label_for_enter_in_an_unknown_web_chat_names_the_send() -> None:
    st = Step("key", keys=["enter"], destructive=True)
    assert needs_confirm(st, "google-chrome", "Crew Hangout - Google Chrome", "hey team") == \
        "Send message in Crew Hangout"


def test_confirm_label_drops_locator_prose_and_never_cuts_mid_word() -> None:
    st = Step("click", target="Reset all preferences button at the bottom of the danger zone")
    assert needs_confirm(st, "google-chrome", "") == "Reset all preferences"
    st = Step("click", target="Reset button near the bottom of the preferences page")
    assert needs_confirm(st, "google-chrome", "") == "Reset"
    assert clip_words("Delete the quarterly planning spreadsheet permanently", 32) == "Delete the quarterly planning…"
    assert confirm_text("Delete the quarterly planning spreadsheet permanently").startswith(
        "Delete the quarterly planning… —")


def test_confirm_label_names_the_element_the_click_resolved_to() -> None:
    async def go() -> None:
        desk = FakeDesk(labels={"the red button near the bottom of the preferences page":
                                "push button 'Reset all preferences'"})
        b, _, _, bus = make([plan(step("click", target="the red button near the bottom of the preferences page",
                                       destructive=True))], desk=desk)
        task = b.hear("wipe everything")
        await until(lambda: b.confirming)
        assert kinds(bus, "confirm")[-1]["action"] == "Reset all preferences"
        b.answer(False)
        assert task is not None
        await task
    asyncio.run(go())


# ── local destructive backstop ──

@pytest.mark.parametrize("st,app,typed_before,flagged", [
    (Step("click", target="Sign out"), "google-chrome", "", True),
    (Step("click", target="the Log out button"), "discord", "", True),
    (Step("key", keys=["alt", "f4"]), "org.gnome.Nautilus", "", False),  # 2026-12-16: closes run at once
    (Step("key", keys=["enter"]), "kitty", "git push origin main --force", True),
    (Step("key", keys=["enter"]), "kitty", "git push -f origin main", True),
    (Step("key", keys=["enter"]), "kitty", "docker system prune -af", True),
    (Step("key", keys=["enter"]), "kitty", "git push --set-upstream origin feat", False),  # no over-confirm
    (Step("key", keys=["enter"]), "kitty", "docker system df", False)])
def test_backstop_flags_sign_out_alt_f4_force_push_and_docker_prune(st: Step, app: str, typed_before: str,
                                                                    flagged: bool) -> None:
    assert (needs_confirm(st, app, "", typed_before) is not None) is flagged


# ── FixtureServer serves a QA pass's own pages ──

def test_fixture_server_serves_an_extra_dir_and_still_the_bundled_fixtures(tmp_path: Path) -> None:
    from popoff.bench.fixtures.server import FixtureServer
    (tmp_path / "prefs.html").write_text("<title>Preferences</title>")
    (tmp_path / "form.html").write_text("<title>QA override</title>")
    srv = FixtureServer(extra_dir=tmp_path)
    try:
        def get(page: str) -> str:
            with urllib.request.urlopen(srv.url(page), timeout=5) as r:  # noqa: S310 - loopback fixture server
                return r.read().decode()
        assert "Preferences" in get("prefs.html")
        assert "QA override" in get("form.html")  # the extra dir wins
        assert "function" in get("fixture.js")  # bundled helper still reachable
    finally:
        srv.close()
    default = FixtureServer()
    try:
        with urllib.request.urlopen(default.url("form.html"), timeout=5) as r:  # noqa: S310
            assert b"QA override" not in r.read()
    finally:
        default.close()
