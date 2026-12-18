"""Regressions from live session testing (Flatpak discovery and STT bleed/hallucination filters).

Covered here: Flatpak / XDG ``.desktop`` discovery for ``launch_app`` (Turn 23 "open Sober") and the
``gemini-transcribe-live-1`` meta-hallucination (Turn 27) / single-word punctuated prefix bleed (Turn 5) filters.
Mute-from-takeover and answer-card TTL live in ``test_daemon_hud.py`` / ``test_hud_p3.py``; the close-confirm
policy in ``test_omarchy_controls.py`` / ``test_p5_p6_parity.py``.
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

import pytest

from popoff.core.types import FastPath
from popoff.tier0.apps import default_desktop_dirs, resolve_desktop_app
from popoff.tier0.router import Tier0Router
from popoff.voice.stt import GeminiLiveStt, Utterance, _bleed_words, _strip_punct_word_bleed, is_model_meta

from .conftest import FakeHypr
from .test_omarchy_controls import HOST
from .test_voice import FakeWS, Keys, tone

SOBER_DESKTOP = """[Desktop Entry]
Name=Sober
Exec=/usr/bin/flatpak run --branch=stable --arch=x86_64 --command=sober --file-forwarding org.vinegarhq.Sober -- @@u %u @@
Type=Application
StartupWMClass=org.vinegarhq.Sober

[Desktop Action Settings]
Name=Settings
Exec=/usr/bin/flatpak run --branch=stable --arch=x86_64 --command=sober org.vinegarhq.Sober config
"""


# ── 4. Flatpak / XDG_DATA_DIRS desktop entries ──

def test_default_desktop_dirs_cover_xdg_data_dirs_and_flatpak_exports(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    data_home = home / ".local" / "share"
    extra = tmp_path / "extra-share"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    # a session that did NOT put the Flatpak exports on XDG_DATA_DIRS (and lists /usr/share twice)
    monkeypatch.setenv("XDG_DATA_DIRS", f"{extra}:/usr/share::/usr/share")
    dirs = default_desktop_dirs()
    assert dirs[0] == data_home / "applications"  # user entries win
    assert dirs.index(extra / "applications") < dirs.index(Path("/usr/share/applications"))
    assert data_home / "flatpak" / "exports" / "share" / "applications" in dirs
    assert Path("/var/lib/flatpak/exports/share/applications") in dirs
    assert len(dirs) == len(set(dirs))

    monkeypatch.delenv("XDG_DATA_DIRS")
    assert Path("/usr/local/share/applications") in default_desktop_dirs()  # spec default


def test_flatpak_app_resolves_and_launches_via_launch_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         layout: Any) -> None:
    home = tmp_path / "home"
    data_home = home / ".local" / "share"
    flat = data_home / "flatpak" / "exports" / "share" / "applications"
    flat.mkdir(parents=True)
    (flat / "org.vinegarhq.Sober.desktop").write_text(SOBER_DESKTOP)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    monkeypatch.setenv("XDG_DATA_DIRS", str(tmp_path / "none"))

    app = resolve_desktop_app("Sober", allow_path_fallback=False)
    assert app is not None and app.id == "org.vinegarhq.Sober" and app.path is not None
    assert app.path.parent == flat
    # the empty ``@@u %u @@`` file-forwarding pair is dropped, the app id / ``--`` stay
    assert app.exec_argv == ("/usr/bin/flatpak", "run", "--branch=stable", "--arch=x86_64", "--command=sober",
                             "--file-forwarding", "org.vinegarhq.Sober", "--")

    spawned: list[list[str]] = []
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: spawned.append(list(argv)))
    r = Tier0Router(HOST, FakeHypr(layout, []), allow_external=True)  # type: ignore[arg-type]  # default dirs
    res = r.run(FastPath("launch_app", {"app": "sober"}, 0))
    assert res.ok and "Sober" in res.detail
    assert spawned and spawned[0][:2] == ["/usr/bin/flatpak", "run"] and "org.vinegarhq.Sober" in spawned[0]


# ── 5. STT: model meta / chain-of-thought hallucinations and single-word punctuated prefix bleed ──

def test_model_meta_text_is_detected_but_real_speech_never_is() -> None:
    for meta in (
        '* *Drafting the response:* "The image editors on my computer are GIMP, Photoshop, and Lightroom." * *Drafting',
        '*   *Drafting the response:* "x"\n\n    *   *Drafting',
        "* *Self-Correction:* I should check if I can use `grep` to find the image editors.",
        "* *Step 1: *Open the terminal and open the terminal.* * *Step 2: *Open a new tab in",
        "**Plan:** open the terminal",
        "**Thinking** about it",
    ):
        assert is_model_meta(meta), meta
    for said in ("Draft the response to Sam.", "Step 1: open the terminal.", "Click the bold button.",
                 "Multiply 5 * 3.", "Open my reasoning doc.", "Yes.", "What image editors are on my computer?",
                 "Type a star *"):
        assert not is_model_meta(said), said


def test_punctuated_single_word_bleed_is_stripped_but_real_repeats_stay() -> None:
    prev = _bleed_words("Stop the Wireshark capture.")
    assert _strip_punct_word_bleed("capture. Filter the Wireshark capture for http", prev) == \
        "Filter the Wireshark capture for http"
    assert _strip_punct_word_bleed("capture. Filter", prev) == "Filter"
    assert _strip_punct_word_bleed("capture.", prev) == "capture."  # nothing after it: the ghost rule decides
    assert _strip_punct_word_bleed("capture the screen", prev) == "capture the screen"  # no sentence break
    assert _strip_punct_word_bleed("Wireshark. Filter it", prev) == "Wireshark. Filter it"  # not the last word
    assert _strip_punct_word_bleed("Capture. Filter it", ()) == "Capture. Filter it"  # fresh socket
    stop_prev = _bleed_words("Pause the music and stop.")
    assert _strip_punct_word_bleed("Stop. Stop everything", stop_prev) == "Stop. Stop everything"  # a command word
    yes_prev = _bleed_words("Say yes.")
    assert _strip_punct_word_bleed("Yes. Close it", yes_prev) == "Yes. Close it"  # a confirm reply


def _scripted_stt(scripts: list[tuple[list[str], str | None]]) -> GeminiLiveStt:
    turn = 0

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

    return GeminiLiveStt(Keys(), connect=connect, end_grace_s=0.05)  # type: ignore[arg-type]


def test_stt_drops_no_final_meta_hallucination_and_strips_word_bleed_end_to_end() -> None:
    async def go() -> None:
        meta = '* *Drafting the response:* "The image editors on my computer are GIMP." * *Drafting'
        stt = _scripted_stt([
            (["Stop the Wireshark"], "Stop the Wireshark capture."),
            # Turn 5: the previous final's last word bleeds onto the partials (and here even the final)
            (["capture. Filter", "capture. Filter the Wireshark capture for http"],
             "capture. Filter the Wireshark capture for HTTPS headers."),
            (["Close the terminal"], "Close the terminal."),
            # meta partials, then a real final: the final wins and the meta never surfaces as a partial
            ([meta], "Yes."),
            # Turn 27: 0.94 s of room noise -> only the model's drafting text, no final segment
            ([meta], None),
        ])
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

        assert (await utter()).text == "Stop the Wireshark capture."
        bled = await utter()
        assert bled.text == "Filter the Wireshark capture for HTTPS headers."
        assert partials[bled.id] and not any(p.lower().startswith("capture") for p in partials[bled.id])
        assert (await utter()).text == "Close the terminal."
        yes = await utter()
        assert yes.text == "Yes." and yes.meta_dropped == ""
        assert not any("Drafting" in p for p in partials.get(yes.id, []))
        ghost = await utter()
        assert ghost.no_final and ghost.text == "" and ghost.meta_dropped.startswith("* *Drafting")
        assert ghost.id not in partials  # never offered to the turn decider either
        await stt.close()

    asyncio.run(go())


# ── 3. Close-confirm edge cases (review of 6e78eaa) ──

def test_destructive_label_keeps_a_close_click_confirmed() -> None:
    from popoff.brain.plan import Step, is_window_close, needs_confirm
    for label in ("Close account", "Discard and close", "Delete and close"):
        st = Step("click", target="#12 Close", destructive=True, label=label)
        assert not is_window_close(st) and needs_confirm(st, "google-chrome", "Settings") is not None, label
    for label in ("", "Close window", "Close Wireshark"):
        st = Step("click", target="#12 Close", destructive=True, label=label)
        assert is_window_close(st) and needs_confirm(st, "org.wireshark.Wireshark", "") is None, label


def test_repeated_or_held_ctrl_d_in_a_terminal_still_asks() -> None:
    from popoff.brain.plan import Step, needs_confirm
    assert needs_confirm(Step("key", keys=["ctrl", "d"]), "foot", "bash") is None
    assert needs_confirm(Step("key", keys=["ctrl", "d"], amount=3), "foot", "bash") is not None
    assert needs_confirm(Step("key", keys=["ctrl", "d"], hold_ms=800), "kitty", "zsh") is not None


def test_flatpak_empty_file_forwarding_pair_is_dropped_anywhere(tmp_path: Path) -> None:
    from popoff.tier0.apps import parse_desktop_file
    f = tmp_path / "org.example.App.desktop"
    f.write_text("[Desktop Entry]\nName=Example\nType=Application\n"
                 "Exec=/usr/bin/flatpak run --file-forwarding org.example.App @@u %U @@ --new-window\n")
    app = parse_desktop_file(f)
    assert app is not None
    assert app.exec_argv == ("/usr/bin/flatpak", "run", "--file-forwarding", "org.example.App", "--new-window")


def test_bare_cid_click_is_judged_by_its_candidate_name() -> None:
    from popoff.brain.plan import Step
    from .test_brain import make
    b, _, _, _ = make([])
    b._ui_ctx = (1, "win", {12: "push button 'Close'", 13: "push button 'Delete'"})
    where = [("org.wireshark.Wireshark", "Unsaved packets…")]
    assert b._why(Step("click", target="#12", destructive=True), where) is None  # a close button: plain close
    assert b._why(Step("click", target="#12", destructive=True, label="Discard and close"), where) is not None
    assert b._why(Step("click", target="#13"), where) is not None  # a Delete button is still caught
