"""``popoff daemon``: one process wiring DesktopEngine + ControlServer + VoicePipeline + VoiceBrain + HUD child.

State the HUD shows (``engine.state``) is derived here: ``muted`` (mic closed, $0) / ``listening`` / the brain's
``thinking`` / ``acting`` / ``confirm``, or ``paused_by_human`` after a takeover.

``popoff ctl`` commands (control.sock):
* ``toggle`` — Muted <-> Listening. While a destructive action waits for confirmation it *declines that action*
  instead (the hotkey is the "cancel" in the Confirm subtitle) and keeps listening; a second tap within
  ``TOGGLE_DEBOUNCE_S`` of that decline is the same panicked double-tap, not a mute.
* ``mute`` — abort everything first (brain cancel -> epoch bump + ``all_keys_up``), then close the mic process and the
  STT socket: nothing is captured or sent afterwards.
* ``unmute`` — resumes from a takeover pause too, then opens the mic.
* ``stop`` / ``cancel`` — abort the running action, keep listening. ``panic`` — abort + pause + mute.
* ``resume`` — leave the takeover pause. ``status`` — state, spend, voice stats. ``quit`` — clean shutdown.
* ``text-input`` — open/close the HUD's text drawer (type a command instead of speaking; works while muted).
* ``speed-deliberate`` / ``speed-balanced`` / ``speed-fast`` — physical Action speed (persisted in config.json).
* ``planner-haiku`` / ``planner-terra`` / ``planner-terra-priority`` / ``planner-get`` — fast planner switch
  (persisted in config.json; strictly HUD click / CLI / config, never voice).
* ``tts-on`` / ``tts-off`` / ``tts-toggle`` — opt-in spoken replies (cloud TTS, off by default). ``sleep`` — mute.

Typed commands (HUD ``text_submit``) and spoken finals share one path (``_command``): session commands PopOff handles
itself (dictation, spoken replies, Action speed, "go to sleep" — ``brain.commands.match_local``) never reach the
planner; while dictating, every final is typed straight into the focused field. The HUD's Stop / Mic / TTS buttons
and Hyprland ``focusedmon`` (the bar follows the user's focused monitor) are wired here too.

Starts **muted** unless ``--start-unmuted``. A spent cap (``--max-usd``) mutes the session.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import re
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .actuate.actuator import Paused
from .actuate.keys import MAX_KEY_REPEAT
from .brain.brain import _SAY_CARD_ID, VoiceBrain, _friendly_failure, phrase, summary
from .brain.commands import (Dictation, LocalCommand, dictation_newline_mode, is_dictation_scratch,
                             is_dictation_stop, match_local)
from .brain.fastlane import match_direct_click, match_edit_keys
from .brain.llm import planner_mode_for_model, planner_model
from .brain.plan import Step
from .brain.spend import SpendMeter
from .config import (ACTION_SPEEDS, DEFAULT_PLANNER, DEFAULT_SPEED, PLANNER_LABELS, PLANNERS, SettingsStore,
                     normalize_planner, normalize_speed, step_speed)
from .core.control import AlreadyRunning, ControlServer
from .core.epoch import StaleEpoch
from .models.registry import DEFAULT_DECIDER
from .voice.pipeline import VoicePipeline, stop_word
from .voice.stt import Utterance
from .voice.turn_decider import (ACT_NOW_MIN_QUIET_MS, RELATION_MIN_CONF, SAFE_SPECULATIVE_FAST, RelationDecision,
                                 TurnDecider, _ends_incomplete, compact_turn_text, extract_safe_lead_clause,
                                 is_open_ended_text_command, is_prefix_extended, is_same_or_prefix_final,
                                 is_trivial_revision, normalize_turn_text)

TOGGLE_DEBOUNCE_S = 0.5  # after a toggle declined a confirm, further toggles this soon are ignored
HTTP_WARM_IDLE_S = 45.0  # re-warm TCP/TLS/HTTP2 connections on speech onset if idle longer than this
_CHROME_TAB_HINT = re.compile(r"\b(chrome|tab|tabs|stream|video|twitch|youtube)\b", re.I)
TEXT_SUBMIT_SETTLE_S = 0.12  # the HUD drawer hands keyboard focus back to the app before a typed command acts
DICTATION_CARD = "dictation-card"
# while only dictating, just these end it; "wait", "pause", "hold on", a lone "no" are dictated like any word
DICTATION_STOP_WORDS = frozenset({"stop", "cancel", "abort", "halt"})
TTS_ECHO_BOOST_DB = 10.0  # P5.4: raise loudness gate onset while TTS speaks/tails so speaker bleed doesn't open STT
TTS_ECHO_TAIL_S = 0.6  # post-TTS echo window in seconds
TURN_DEBOUNCE_MS = 100  # P5.1: brief stability beat before classifying in parallel with the 250 ms quiet window
TURN_CLAUSE_DEBOUNCE_MS = 80  # P5.1: faster beat when a safe lead navigation clause is already present
RELATION_WAIT_S = 0.35  # Blueprint #1: max wait cap for mid-turn STEER/QUEUE/IGNORE relation classification
SPEC_CLAUSE_WAIT_S = 6.0  # longest a final waits for its speculative lead clause's verification (launchers: ~4 s)
SPECULATE_DEBOUNCE_MS = 160  # fallback stability beat when no live loudness gate is active (synthetic tests)
SPECULATE_MIN_QUIET_MS = 150  # real acoustic pause onset (ms) required before firing read-only speculation


@dataclass
class DaemonConfig:
    live_host: bool = False
    decider: str = DEFAULT_DECIDER
    grounder: str = "claude-haiku-5-5"
    max_usd: float = 2.0
    hud: bool = True
    start_unmuted: bool = False
    hud_monitor: str = "DP-3"
    threshold_db: float = -48.0  # loudness gate onset (dBFS)
    silence_ms: int = 700  # end-of-speech silence window
    # track the room floor: onset = max(threshold_db, min(floor + 12 dB, -38 dBFS)) (live 2026-12-15: a static -48
    # onset false-triggered on -46..-47 dBFS room bursts and churned 6 STT sockets in 40 s)
    gate_adaptive: bool = True
    mic_target: str | None = None
    debug_log: bool = True
    debug_dir: str | None = None
    debug_max_mb: float = 500.0


class Daemon:
    def __init__(self, engine: Any, voice: VoicePipeline, brain: VoiceBrain, spend: SpendMeter, runtime_dir: Path,
                 hud: Any = None, prewarm: Any = None, recorder: Any = None, warm_http: Any = None,
                 tts: Any = None, settings: SettingsStore | None = None,
                 turn_decider: TurnDecider | None = None,
                 chime: Any = None) -> None:
        self.engine = engine
        self.voice = voice
        self.brain = brain
        self.spend = spend
        self.hud = hud
        self.prewarm = prewarm  # optional () -> None run in a thread on unmute (HTTP + prompt-cache warm-up)
        self.warm_http = warm_http  # optional () -> None non-blocking HTTP keepalive check on speech onset
        self.recorder = recorder
        self.turn_decider = turn_decider  # P5.1 live streaming-partial decision model (optional)
        self.turn_debounce_ms = TURN_DEBOUNCE_MS
        self.speculate_debounce_ms = SPECULATE_DEBOUNCE_MS
        self.speculate_min_quiet_ms = SPECULATE_MIN_QUIET_MS
        self.relation_wait_s = RELATION_WAIT_S
        self.muted = True
        self.stopping = asyncio.Event()
        self._bg: set[asyncio.Task[Any]] = set()
        self._stopped_utt: int | None = None  # the utterance whose stop word just interrupted: its partials are noise
        self._prewarmed_utt: int | None = None  # Speedup 3: coalesced <= 1 observation/HTTP pre-warm per utterance
        self._chrome_prewarmed_utt: int | None = None  # Speedup 3: coalesced <= 1 Chrome tab pre-fetch per utterance
        self._declined_at = -1e9  # monotonic: when ``toggle`` last declined a confirm
        # P5.1 live turn-taking & speculative planning per-utterance tracking
        self._turn_eval_tasks: dict[int, asyncio.Task[None]] = {}
        self._spec_sched_tasks: dict[int, asyncio.Task[None]] = {}
        self._last_partial_norm: dict[int, str] = {}
        self._last_spec_norm: dict[int, str] = {}
        self._turn_decision_cache: dict[tuple[int, str], Any] = {}
        # Blueprint #1: mid-turn STEER / QUEUE / IGNORE arbitration & synchronous hold state
        self._arbitrating: set[int] = set()
        self._arbitrate_token: dict[int, int] = {}
        self._arbitrate_seq: int = 0
        self._midturn_lock = asyncio.Lock()
        self._relation_tasks: dict[tuple[int, str, int], asyncio.Task[RelationDecision]] = {}
        self._relation_cache: dict[tuple[int, str, int], RelationDecision] = {}
        self._last_relation_key: dict[int, tuple[int, str, int]] = {}
        self._early_committed: dict[int, str] = {}
        self._early_steps: dict[int, list[Step]] = {}
        self._early_ignored: dict[int, str] = {}
        self._speculative_clauses: dict[int, str] = {}
        self._speculative_done: dict[int, list[str]] = {}
        self._speculative_steps: dict[int, list[Step]] = {}
        # a START_CLAUSE step still running / being verified, per utterance: its final (or ACT_NOW commit) waits for
        # the verified outcome instead of assuming it worked
        self._spec_inflight: dict[int, asyncio.Task[Any]] = {}
        # the turn an ACT_NOW early commit started, per utterance: an extended final reads its real outcome
        self._early_tasks: dict[int, asyncio.Task[None]] = {}
        # early commits that carried already-executed speculative steps: a revised final never replaces those turns
        self._early_pre: set[int] = set()
        self.tts = tts  # opt-in spoken replies (voice.tts.CloudTts); None: unavailable
        self.chime = chime  # voice.chime.ConfirmChime on the real desktop; None (silent) in tests / nested sessions
        self.settings = settings
        self.dictating = False
        self._dictation = Dictation()
        self._dict_lock = asyncio.Lock()  # dictated chunks type in the order they were spoken
        self.action_speed = DEFAULT_SPEED
        fast_model = getattr(brain, "fast_model", None)
        self.planner = planner_mode_for_model(fast_model) if fast_model is not None else DEFAULT_PLANNER
        self._loop: asyncio.AbstractEventLoop | None = None
        engine.rest_fn = self.rest_state
        brain.on_phase = self._on_phase
        brain.on_budget = self._budget_hit
        brain.on_resume_takeover = self._resume_from_brain
        if hasattr(engine, "add_pause_listener"):
            engine.add_pause_listener(self._on_engine_pause)
        voice.on_final = self._final
        voice.on_partial = self._partial
        voice.on_interrupt = self._interrupt
        voice.on_gate_start = self._gate_start
        voice.on_gate_end = self._gate_end
        if hasattr(voice, "on_source_error"):
            voice.on_source_error = self._mic_error
        voice.is_active = self.active  # a stop word only interrupts something; when idle it is just speech
        voice.interrupts = self._interrupts
        if hasattr(voice, "allow_partial_interrupt"):
            voice.allow_partial_interrupt = self._allow_partial_interrupt
        gate = getattr(voice, "gate", None)
        if gate is not None and hasattr(gate, "threshold_boost_fn"):
            gate.threshold_boost_fn = self._tts_threshold_boost
        if hasattr(voice.stt, "on_event"):
            voice.stt.on_event = self._stt_event
        if hasattr(voice.stt, "on_error"):
            voice.stt.on_error = self._stt_error
        brain.hold_fn = self._should_hold_for_speech  # user speaking up mid-plan holds the next step (not self-early-commit or ignored chatter)
        brain.side_chatter_fn = self._active_is_side_chatter
        brain.on_say = self._spoken_reply
        brain.on_session = self._on_session_action
        if hud is not None and callable(getattr(hud, "update_annotation", None)):
            brain.on_overlay_style = lambda ann_id, **style: hud.update_annotation(ann_id, promote_say=True, **style)
        if hasattr(engine, "hold_check"):
            engine.hold_check = self._engine_hold_check
        watch = getattr(engine, "watch", None)
        if (
            watch is not None
            and hud is not None
            and hasattr(watch, "set_exempt_fn")
            and callable(getattr(hud, "owns_interactive_point", None))
            and hasattr(hud, "drawer_open")
        ):
            watch.set_exempt_fn(hud.owns_interactive_point, lambda: hud.drawer_open)
        self._ctl = asyncio.Lock()  # toggle/mute/unmute are serialized: the mic state always matches ``muted``
        commands: dict[str, Any] = {
            "toggle": self.toggle, "mute": self.mute, "unmute": self.unmute, "stop": self.stop_action,
            "cancel": self.stop_action, "panic": self.panic, "resume": self.resume, "status": self.status,
            "quit": self.quit, "text-input": self.text_input, "sleep": self.mute,
            "tts-on": lambda: self.set_tts_cmd(True), "tts-off": lambda: self.set_tts_cmd(False),
            "tts-toggle": lambda: self.set_tts_cmd(None)}
        for mode in ACTION_SPEEDS:
            commands[f"speed-{mode}"] = (lambda m=mode: self.speed_cmd(m))
        for pmode in PLANNERS:
            commands[f"planner-{pmode}"] = (lambda m=pmode: self.planner_cmd(m))
        commands["planner-get"] = self.planner_status_cmd
        self.server = ControlServer(engine, runtime_dir, commands=commands,
                                    on_ack=hud.on_ack if hud is not None else None)
        if hud is not None and hasattr(hud, "on_event"):
            hud.on_event(self._hud_event)
        events = getattr(engine, "events", None)
        if events is not None and hasattr(events, "on_event"):
            events.on_event(self._hypr_event)  # runs on the socket2 reader thread
        if planner_model(self.planner).provider == "openai_responses_ws" and not self._has_openai_key():
            self.set_planner("haiku", persist=False, source="startup")
        if settings is not None:
            loaded = settings.load()
            self.set_action_speed(loaded.action_speed, persist=False)
            explicit_planner = (
                settings.configured_planner() if hasattr(settings, "configured_planner") else loaded.planner
            )
            want_planner = explicit_planner if explicit_planner is not None else loaded.planner
            if want_planner != self.planner:
                # Only warn about missing OpenAI key at startup when config.json explicitly requested an OpenAI
                # planner; falling back from the implicit default stays quiet on Haiku with no failure notice.
                if not (
                    explicit_planner is None
                    and planner_model(want_planner).provider == "openai_responses_ws"
                    and not self._has_openai_key()
                ):
                    self.set_planner(want_planner, persist=False, source="config")
        if self.hud is not None and self.planner != DEFAULT_PLANNER:
            self._publish_hud_planner(self.planner)

    def _rec(self, kind: str, **data: Any) -> None:
        if self.recorder is not None:
            self.recorder.record(kind, **data)

    # ── state ──
    def rest_state(self) -> str:
        if self.brain.phase in ("thinking", "acting", "confirm"):
            return self.brain.phase
        if self.muted:
            return "muted"
        return "dictating" if self.dictating else "listening"

    def _working(self) -> bool:
        return self.brain.busy or self.brain.confirming or self.engine.state == "acting" or any(
            not t.done() for t in self._spec_inflight.values())

    def active(self) -> bool:
        """Something a stop word interrupts: a turn, a spoken reply still playing, or dictation (so "stop" is never
        typed into the field, and never reaches the planner as a new command over a reply)."""
        return self._working() or self.dictating or bool(self.tts is not None and self.tts.speaking)

    def _dictation_only(self) -> bool:
        """True while dictating with no active brain turn, confirmation, speculative clause, or TTS playback."""
        return self.dictating and not (
            self.brain.busy or self.brain.confirming
            or any(not t.done() for t in self._spec_inflight.values())
            or bool(self.tts is not None and self.tts.speaking)
        )

    def _interrupts(self, word: str) -> bool:
        """Per-phrase veto for the voice pipeline: while dictating (including while typing a dictated chunk),
        only a real dictation stop word interrupts — unless a brain turn / confirmation / TTS reply is active."""
        if self._dictation_only():
            return word in DICTATION_STOP_WORDS
        return True

    def _allow_partial_interrupt(self, word: str, text: str) -> bool:
        """Partial-stage veto: while only dictating, wait for the final transcript before firing stop/cancel
        so ordinary sentences starting with or containing those words ("cancel the subscription", "stop by the store")
        are never hijacked mid-sentence and misrouted as desktop commands."""
        return not self._dictation_only()

    def _on_engine_pause(self, reason: str) -> None:
        """Human takeover / ``ctl pause`` / panic (any thread): requests queued before it are dropped at once."""
        drop = getattr(self.brain, "drop_queued", None)
        if not callable(drop):
            return
        try:
            here = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        loop = self._loop
        if loop is None or here is loop:
            drop(reason)
        elif not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(drop, reason)

    def _resume_from_brain(self) -> None:
        """P5.4: VoiceBrain confirmed a real command or approval — resume takeover pause and refresh HUD."""
        if getattr(self.engine.actuator, "paused", False):
            self.engine.resume()
        self.refresh()

    def _on_phase(self, phase: str) -> None:
        self.refresh()
        if phase == "confirm" and self.chime is not None:  # a Confirm prompt just opened: a soft audible cue
            with contextlib.suppress(Exception):
                if self.chime.play():
                    self._rec("daemon.confirm_chime")

    def refresh(self) -> None:
        if self.engine.actuator.paused:
            self.engine.set_state("paused_by_human")
        else:
            self.engine.set_state(self.rest_state())

    def _spawn(self, coro: Any, *, quiet: bool = False) -> None:
        t = asyncio.get_running_loop().create_task(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)
        t.add_done_callback(self._bg_done_quiet if quiet else self._bg_done)

    def _bg_done_quiet(self, t: asyncio.Task[Any]) -> None:
        self._bg_done(t, quiet=True)

    def _bg_done(self, t: asyncio.Task[Any], quiet: bool = False) -> None:
        """A background daemon task (a local command, a dictation chunk, a speculative clause...) that crashed must
        never fail silently: record it and (for anything the user asked for, i.e. not a pre-warm) say so on the HUD."""
        if t.cancelled():
            return
        e = t.exception()
        if e is None or isinstance(e, (StaleEpoch, Paused)):
            return
        if self.recorder is not None:
            with contextlib.suppress(Exception):
                self.recorder.record_exception("daemon.background", e, task=t.get_name())
        self.engine.bus.emit("log", msg=f"background task failed: {type(e).__name__}: {e}")
        if not quiet:
            self.engine.bus.emit("say", text="Error — try again")

    def _tts_threshold_boost(self) -> float:
        """P5.4: tighten the loudness gate while cloud TTS (or the confirm chime) is playing or within its short echo
        tail, so PopOff's own audio never opens an STT turn."""
        chime_win = getattr(self.chime, "in_echo_window", None)
        if callable(chime_win) and chime_win():
            return TTS_ECHO_BOOST_DB
        if self.tts is None:
            return 0.0
        in_win = getattr(self.tts, "in_echo_window", None)
        if callable(in_win):
            return TTS_ECHO_BOOST_DB if in_win(TTS_ECHO_TAIL_S) else 0.0
        return TTS_ECHO_BOOST_DB if getattr(self.tts, "speaking", False) else 0.0

    def _is_tts_echo(self, text: str, *, final: bool = False) -> bool:
        """P5.4: drop speaker-bleed transcripts matching PopOff's own TTS while never suppressing real stop words."""
        if self.tts is None or not text.strip():
            return False
        if stop_word(text, final=final) is not None:
            return False
        fn = getattr(self.tts, "looks_like_echo", None)
        return bool(callable(fn) and fn(text, TTS_ECHO_TAIL_S))

    def _should_hold_for_speech(self) -> bool:
        """Hold running steps when mid-turn arbitration is in flight OR an open utterance is unresolved."""
        if self._arbitrating:
            return True
        open_utts = getattr(self.voice, "open_utts", None)
        if not open_utts:
            return False
        return any(uid not in self._early_committed and uid not in self._early_ignored for uid in open_utts)

    def _active_is_side_chatter(self) -> bool:
        """P5.4: True when every currently open utterance has already been classified IGNORE (pure side-chatter)."""
        if self._arbitrating:
            return False
        open_utts = getattr(self.voice, "open_utts", None)
        if not open_utts:
            return False
        return all(uid in self._early_ignored for uid in open_utts)

    async def _engine_hold_check(self) -> None:
        """Actuation-boundary hold hook (Blueprint #1): hold stray pointer/key emission while speech or mid-turn
        relation arbitration is active on a running brain turn."""
        if self.dictating or not self.brain.busy:
            return
        epoch0 = self.engine.epoch.current
        t0: float | None = None
        max_hold = float(getattr(self.brain, "max_hold_s", 35.0))
        while self._should_hold_for_speech() and not self._active_is_side_chatter():
            if t0 is None:
                t0 = time.monotonic()
            elif time.monotonic() - t0 > max_hold:
                break
            await asyncio.sleep(0.02)
            if self.engine.epoch.current != epoch0 or getattr(self.engine.actuator, "paused", False):
                break
            if not self.brain.busy:
                break

    def _begin_arbitrating(self, uid: int) -> int:
        self._arbitrate_seq += 1
        tok = self._arbitrate_seq
        self._arbitrating.add(uid)
        self._arbitrate_token[uid] = tok
        return tok

    def _end_arbitrating(self, uid: int, tok: int) -> None:
        if self._arbitrate_token.get(uid) == tok:
            self._arbitrate_token.pop(uid, None)
            self._arbitrating.discard(uid)

    def _cancel_relation_eval(self, uid: int | None = None) -> None:
        if uid is None:
            for t in list(self._relation_tasks.values()):
                if not t.done():
                    t.cancel()
            self._relation_tasks.clear()
            self._last_relation_key.clear()
            return
        self._last_relation_key.pop(uid, None)
        for k in [k for k in self._relation_tasks if k[0] == uid]:
            t = self._relation_tasks.pop(k, None)
            if t is not None and not t.done():
                t.cancel()

    def _clear_utt_relation_cache(self, uid: int | None = None) -> None:
        self._cancel_relation_eval(uid)
        if uid is None:
            self._relation_cache.clear()
            return
        for k in [k for k in self._relation_cache if k[0] == uid]:
            self._relation_cache.pop(k, None)

    def _running_brief(self) -> Any:
        fn = getattr(self.brain, "running_brief", None)
        return fn() if callable(fn) else None

    def _needs_midturn_arbitration(self, text: str) -> bool:
        if self.turn_decider is None or not self.turn_decider.enabled:
            return False
        if self.muted or self.dictating or self.brain.confirming or not self.brain.busy:
            return False
        if bool(getattr(self.engine.actuator, "paused", False)):
            return False
        if match_local(" ".join(text.split())) is not None:
            return False
        brief = self._running_brief()
        return brief is not None and getattr(brief, "turn_id", None) is not None

    def _schedule_relation_eval(self, u: Utterance) -> None:
        """Blueprint #1: schedule debounced ``TurnDecider.relate`` while another turn is actively running."""
        if self.turn_decider is None or not self.turn_decider.enabled:
            return
        if self.muted or self.dictating or self.brain.confirming or not self.brain.busy:
            return
        if bool(getattr(self.engine.actuator, "paused", False)):
            return
        if u.id == self._stopped_utt or u.id in self._early_committed:
            return
        brief = self._running_brief()
        if brief is None or getattr(brief, "turn_id", None) is None:
            return
        text = " ".join(u.text.split())
        norm = normalize_turn_text(text)
        if not norm:
            return
        rkey = (u.id, norm, int(brief.turn_id))
        if rkey in self._relation_cache:
            return
        running = self._relation_tasks.get(rkey)
        if running is not None and not running.done():
            return
        self._cancel_relation_eval(u.id)
        self._last_relation_key[u.id] = rkey
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        t = loop.create_task(
            self._run_relation_eval(rkey, text, brief, self.turn_debounce_ms),
            name=f"relation-eval-{u.id}",
        )
        self._relation_tasks[rkey] = t
        self._bg.add(t)

        def _done(task: asyncio.Task[RelationDecision]) -> None:
            self._bg.discard(task)
            if self._relation_tasks.get(rkey) is task:
                self._relation_tasks.pop(rkey, None)

        t.add_done_callback(_done)

    async def _run_relation_eval(
        self,
        rkey: tuple[int, str, int],
        text: str,
        brief: Any,
        delay_ms: int,
    ) -> RelationDecision:
        uid, _norm, tid = rkey
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)
        if self.turn_decider is None or self.muted or self.dictating or self.brain.confirming:
            return RelationDecision("QUEUE", 0.0, source="fallback")
        if uid == self._stopped_utt or uid in self._early_committed:
            return RelationDecision("QUEUE", 0.0, source="fallback")
        if self._last_relation_key.get(uid) != rkey:
            return RelationDecision("QUEUE", 0.0, source="fallback")
        cur_brief = self._running_brief()
        if cur_brief is None or getattr(cur_brief, "turn_id", None) != tid:
            return RelationDecision("QUEUE", 0.0, source="fallback")
        dec = await asyncio.to_thread(self.turn_decider.relate, text, cur_brief)
        self._relation_cache[rkey] = dec
        self._rec(
            "voice.relation_decision",
            utt_id=uid, text=text, turn_id=tid,
            relation=dec.relation, confidence=round(dec.confidence, 3),
            source=dec.source, latency_ms=round(dec.latency_ms, 1), usd=dec.usd,
        )
        return dec

    async def _dispatch_midturn(
        self,
        *,
        uid: int,
        text: str,
        norm: str,
        spoken_at: float | None,
        began: float | None,
        source: str,
        arb_token: int,
        early_dec: Any = None,
        pre_executed: list[str] | None = None,
        pre_executed_steps: list[Step] | None = None,
    ) -> asyncio.Task[None] | None:
        """Serialized mid-turn STEER / QUEUE / IGNORE arbitration shared by ``ACT_NOW`` and ``_final_dispatch``."""
        try:
            async with self._midturn_lock:
                if self.muted or self.dictating or uid == self._stopped_utt:
                    return None
                if uid in self._early_committed:
                    return None
                if source == "partial":
                    if self._last_partial_norm.get(uid) != norm:
                        return None
                    if self.voice.open_utts and uid not in self.voice.open_utts:
                        return None

                def _record_partial_commit() -> None:
                    if source != "partial":
                        return
                    self._early_committed[uid] = text
                    if early_dec is not None and getattr(early_dec, "fast", None) is not None:
                        fp = early_dec.fast
                        self._early_steps[uid] = [Step("fast", fast=fp.name, args=dict(fp.args))]
                    else:
                        act_cls, act_title = "", ""
                        with contextlib.suppress(Exception):
                            c_ctx = self.brain.desk.context()
                            if c_ctx.active is not None:
                                act_cls, act_title = c_ctx.active.cls, c_ctx.active.title
                        ek = match_edit_keys(text, act_cls)
                        if ek is not None:
                            self._early_steps[uid] = [Step("key", keys=ek)]
                        else:
                            ct = match_direct_click(text, act_cls, act_title)
                            if ct is not None:
                                self._early_steps[uid] = [Step("click", target=ct)]
                    if pre_executed or pre_executed_steps:
                        self._early_pre.add(uid)

                paused = bool(getattr(self.engine.actuator, "paused", False))
                brief = self._running_brief()
                if (
                    brief is None
                    or getattr(brief, "turn_id", None) is None
                    or self.brain.confirming
                    or paused
                    or self.turn_decider is None
                    or not self.turn_decider.enabled
                    or match_local(" ".join(text.split())) is not None
                ):
                    _record_partial_commit()
                    task = self._command(
                        text, spoken_at=spoken_at, began=began,
                        pre_executed=pre_executed, pre_executed_steps=pre_executed_steps, utt_id=uid,
                    )
                    if source == "partial" and task is not None:
                        self._early_tasks[uid] = task
                    return task

                rkey = (uid, norm, int(brief.turn_id))
                rel = self._relation_cache.get(rkey)
                if rel is None:
                    rtask = self._relation_tasks.get(rkey)
                    if rtask is not None and not rtask.done():
                        try:
                            rel = await asyncio.wait_for(asyncio.shield(rtask), timeout=self.relation_wait_s)
                        except (TimeoutError, asyncio.TimeoutError, Exception):
                            rel = RelationDecision("QUEUE", 0.0, source="fallback")
                    else:
                        try:
                            rel = await asyncio.wait_for(
                                asyncio.to_thread(self.turn_decider.relate, text, brief),
                                timeout=self.relation_wait_s,
                            )
                            self._relation_cache[rkey] = rel
                        except (TimeoutError, asyncio.TimeoutError, Exception):
                            rel = RelationDecision("QUEUE", 0.0, source="fallback")

                self._rec(
                    "voice.midturn_arbitration",
                    utt_id=uid, text=text, stage=source, turn_id=brief.turn_id,
                    relation=rel.relation, confidence=round(rel.confidence, 3), source=rel.source,
                )

                if rel.relation == "IGNORE" and rel.confidence >= RELATION_MIN_CONF:
                    if source == "partial":
                        self._early_ignored[uid] = text
                    self.engine.bus.emit("partial", text="")
                    return None

                brief_now = self._running_brief()
                if (
                    rel.relation == "STEER"
                    and rel.confidence >= RELATION_MIN_CONF
                    and brief_now is not None
                    and getattr(brief_now, "task", None) is getattr(brief, "task", None)
                    and callable(getattr(self.brain, "steer", None))
                ):
                    _record_partial_commit()
                    task = self.brain.steer(
                        text,
                        expect=brief.task,
                        spoken_at=spoken_at,
                        began=began,
                        resume_on_command=paused,
                        utt_id=uid,
                    )
                    if source == "partial" and isinstance(task, asyncio.Task):
                        self._early_tasks[uid] = task
                    return task if isinstance(task, asyncio.Task) else None

                # QUEUE / timeout / fallback / low confidence / A already finished -> plain hear() via _command()
                _record_partial_commit()
                task = self._command(
                    text, spoken_at=spoken_at, began=began,
                    pre_executed=pre_executed, pre_executed_steps=pre_executed_steps, utt_id=uid,
                )
                if source == "partial" and task is not None:
                    self._early_tasks[uid] = task
                return task
        finally:
            if source == "final":
                self._clear_utt_relation_cache(uid)
            self._end_arbitrating(uid, arb_token)

    def _cancel_turn_eval(self, uid: int | None = None) -> None:
        if uid is None:
            for t in list(self._turn_eval_tasks.values()):
                if not t.done():
                    t.cancel()
            self._turn_eval_tasks.clear()
            return
        t = self._turn_eval_tasks.pop(uid, None)
        if t is not None and not t.done():
            t.cancel()

    def _cancel_spec_sched(self, uid: int | None = None) -> None:
        if uid is None:
            for t in list(self._spec_sched_tasks.values()):
                if not t.done():
                    t.cancel()
            self._spec_sched_tasks.clear()
            return
        t = self._spec_sched_tasks.pop(uid, None)
        if t is not None and not t.done():
            t.cancel()

    def _clear_utt_turn_cache(self, uid: int | None = None) -> None:
        if uid is None:
            self._last_partial_norm.clear()
            self._last_spec_norm.clear()
            self._turn_decision_cache.clear()
            return
        self._last_partial_norm.pop(uid, None)
        self._last_spec_norm.pop(uid, None)
        for k in [k for k in self._turn_decision_cache if k[0] == uid]:
            self._turn_decision_cache.pop(k, None)

    def _utt_last_voiced(self, uid: int) -> float | None:
        fn = getattr(self.voice, "last_voiced_for", None)
        if callable(fn):
            lv = fn(uid)
            if lv is not None:
                return float(lv)
        gate = getattr(self.voice, "gate", None)
        if gate is not None:
            lv = getattr(gate, "last_voiced_at", None)
            if lv is not None:
                return float(lv)
        return None

    def _match_fast_for_decider(self, clause: str) -> Any:
        fn = getattr(self.brain.desk, "match_fast", None)
        if not callable(fn):
            return None
        return fn(clause, self.engine.epoch.current)

    def _schedule_turn_eval(self, u: Utterance) -> None:
        """P5.1: debounced live-partial evaluation overlapping with the 250 ms acoustic quiet window.

        Skips cancelling/rescheduling when the normalized partial text is unchanged and caches
        ``(uid, normalized_text) -> TurnDecision`` so a valid ``ACT_NOW`` verdict fires at 0 ms extra RTT
        the instant quiet reaches ``ACT_NOW_MIN_QUIET_MS``.
        """
        if self.turn_decider is None or not self.turn_decider.enabled:
            return
        if self.muted or self.dictating or self.brain.confirming or u.id == self._stopped_utt:
            return
        if u.id in self._early_committed:
            return
        text = " ".join(u.text.split())
        norm = normalize_turn_text(text)
        if not norm:
            return
        # Never cancel/reschedule an in-flight or already-decided evaluation when normalized partial text is unchanged!
        if self._last_partial_norm.get(u.id) == norm:
            running = self._turn_eval_tasks.get(u.id)
            if (running is not None and not running.done()) or (u.id, norm) in self._turn_decision_cache:
                return
        self._last_partial_norm[u.id] = norm
        self._cancel_turn_eval(u.id)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        # Faster beat if a safe lead clause ("open Chrome and...") is already recognizable.
        fast_clause = extract_safe_lead_clause(text, self._match_fast_for_decider) is not None
        delay_ms = min(self.turn_debounce_ms, TURN_CLAUSE_DEBOUNCE_MS) if fast_clause else self.turn_debounce_ms
        t = loop.create_task(self._eval_partial(u.id, text, norm, u.began, delay_ms), name=f"turn-eval-{u.id}")
        self._turn_eval_tasks[u.id] = t
        self._bg.add(t)

        def _done(task: asyncio.Task[None]) -> None:
            self._bg.discard(task)
            if self._turn_eval_tasks.get(u.id) is task:
                self._turn_eval_tasks.pop(u.id, None)

        t.add_done_callback(_done)

    def _schedule_speculate(self, u: Utterance) -> None:
        """Schedule read-only speculative Haiku planning on a stable live partial (strictly read-only)."""
        if not getattr(self.brain, "speculative_planning", False):
            return
        if self.muted or self.dictating or self.brain.confirming or self.brain.busy:
            return
        if getattr(self.brain, "walkthrough_active", False):
            return
        if getattr(self.engine.actuator, "paused", False):
            return
        if u.id == self._stopped_utt or u.id in self._early_committed or u.id in self._early_ignored:
            return
        text = " ".join(u.text.split())
        norm = normalize_turn_text(text)
        key = compact_turn_text(norm)
        if not key or len(norm.split()) < 2 or _ends_incomplete(text) or is_open_ended_text_command(text):
            self._cancel_spec_sched(u.id)
            self._last_spec_norm.pop(u.id, None)
            return
        if self._last_spec_norm.get(u.id) == key:
            return
        self._last_spec_norm[u.id] = key
        self._cancel_spec_sched(u.id)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        t = loop.create_task(self._run_speculate_debounced(u.id, text, key), name=f"spec-sched-{u.id}")
        self._spec_sched_tasks[u.id] = t
        self._bg.add(t)

        def _done(task: asyncio.Task[None]) -> None:
            self._bg.discard(task)
            if self._spec_sched_tasks.get(u.id) is task:
                self._spec_sched_tasks.pop(u.id, None)

        t.add_done_callback(_done)

    async def _run_speculate_debounced(self, uid: int, text: str, norm: str) -> None:
        # Gate speculation on real acoustic pause onset (quiet_ms >= speculate_min_quiet_ms) when live audio is
        # flowing through LoudnessGate, so mid-sentence partials never burn wasted planner calls before speech pauses.
        q_now = self._gate_quiet_ms()
        if q_now is None:
            if self.speculate_debounce_ms > 0:
                await asyncio.sleep(self.speculate_debounce_ms / 1000.0)
        else:
            wait_deadline = time.monotonic() + 5.0
            while q_now is not None and q_now < self.speculate_min_quiet_ms:
                if time.monotonic() >= wait_deadline:
                    return
                rem_s = max(0.015, (self.speculate_min_quiet_ms - q_now) / 1000.0)
                await asyncio.sleep(min(rem_s, 0.03))
                if self.muted or self.dictating or self.brain.confirming or self.brain.busy:
                    return
                if uid == self._stopped_utt or uid in self._early_committed or uid in self._early_ignored:
                    return
                if uid in self._speculative_clauses or self._last_spec_norm.get(uid) != norm:
                    return
                if self.voice.open_utts and uid not in self.voice.open_utts:
                    return
                q_now = self._gate_quiet_ms()
        if self.muted or self.dictating or self.brain.confirming or self.brain.busy:
            return
        if getattr(self.brain, "walkthrough_active", False):
            return
        if uid == self._stopped_utt or uid in self._early_committed or uid in self._early_ignored:
            return
        if uid in self._speculative_clauses:
            return
        if self._last_spec_norm.get(uid) != norm:
            return
        if self.voice.open_utts and uid not in self.voice.open_utts:
            return
        if hasattr(self.brain, "start_speculate"):
            self.brain.start_speculate(text, utt_id=uid)

    def _gate_quiet_ms(self) -> float | None:
        """Trailing silence (ms) inside the live loudness gate when audio is actively flowing, else None."""
        gate = getattr(self.voice, "gate", None)
        if gate is None or not getattr(gate, "active", False):
            return None
        return float(getattr(gate, "quiet_ms", 0.0))

    async def _eval_partial(self, uid: int, text: str, norm: str, began: float | None, delay_ms: int) -> None:
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)
        if self.turn_decider is None or self.muted or self.dictating or self.brain.confirming:
            return
        if uid == self._stopped_utt or uid in self._early_committed:
            return
        if self._last_partial_norm.get(uid) != norm:
            return
        if self.voice.open_utts and uid not in self.voice.open_utts:
            return
        active_app = ""
        with contextlib.suppress(Exception):
            ctx = self.brain.desk.context()
            if ctx.active is not None:
                active_app = ctx.active.cls
        quiet_ms = self._gate_quiet_ms()
        dec = self._turn_decision_cache.get((uid, norm))
        cache_hit = dec is not None
        if dec is None:
            # Classify semantically in parallel with the 250 ms acoustic quiet window (quiet_ms=None so
            # a valid ACT_NOW verdict is NOT discarded while quiet_ms < 250; we gate quiet right below).
            dec = await asyncio.to_thread(
                self.turn_decider.evaluate,
                text,
                match_fast=self._match_fast_for_decider,
                active_app=active_app,
                quiet_ms=None,
            )
            if dec.source != "fallback":
                self._turn_decision_cache[(uid, norm)] = dec
        # Re-check guards after async model call: utterance may have finalized, mutated, muted, or interrupted.
        if self.muted or self.dictating or self.brain.confirming or uid == self._stopped_utt:
            return
        if self._last_partial_norm.get(uid) != norm:
            return
        if uid in self._early_committed or (self.voice.open_utts and uid not in self.voice.open_utts):
            return
        self._rec(
            "voice.turn_decision", utt_id=uid, text=text, action=dec.action,
            confidence=round(dec.confidence, 3), source=dec.source, clause=dec.clause,
            fast=dec.fast.name if dec.fast else "", latency_ms=round(dec.latency_ms, 1), usd=dec.usd,
            quiet_ms=quiet_ms, cached=cache_hit,
        )
        if dec.action == "IGNORE":
            self._early_ignored[uid] = text
            self._cancel_spec_sched(uid)
            if hasattr(self.brain, "cancel_speculative"):
                self.brain.cancel_speculative("early_ignore")
            self.engine.bus.emit("partial", text="")
            return
        # Clear any earlier IGNORE tag if the user shifted into an actual command.
        self._early_ignored.pop(uid, None)
        if dec.action == "START_CLAUSE":
            self._cancel_spec_sched(uid)
            if hasattr(self.brain, "cancel_speculative"):
                self.brain.cancel_speculative("start_clause")
            if (uid not in self._speculative_clauses and dec.fast is not None
                    and dec.fast.name in SAFE_SPECULATIVE_FAST
                    and not self.brain.busy and not getattr(self.brain, "walkthrough_active", False)
                    and not getattr(self.engine.actuator, "paused", False)):
                fp = dec.fast
                st = Step("fast", fast=fp.name, args=dict(fp.args))
                self._speculative_clauses[uid] = dec.clause  # claimed: never dispatched twice for this utterance
                # M1: run it in a detached task (never blocks listening). It is recorded as "already ran" only once
                # closed-loop verification confirms it; a final / ACT_NOW commit arriving meanwhile waits for that.
                self.engine.bus.emit("action", phrase=phrase(st))
                t = asyncio.get_running_loop().create_task(self._run_speculative_fast(uid, dec.clause, st))
                self._spec_inflight[uid] = t
                self._bg.add(t)
                t.add_done_callback(self._bg.discard)
                t.add_done_callback(self._bg_done)
                t.add_done_callback(lambda _t, u=uid: self._spec_inflight.pop(u, None) if
                                    self._spec_inflight.get(u) is _t else None)
            return
        if dec.action == "ACT_NOW":
            # Wait ONLY the remaining ms of the 250 ms acoustic quiet window (0 ms extra model RTT!),
            # cancelling cleanly if new speech/text arrives before quiet completes or if gate stalls.
            wait_deadline = time.monotonic() + 2.0
            while True:
                q_now = self._gate_quiet_ms()
                if q_now is None or q_now >= ACT_NOW_MIN_QUIET_MS:
                    break
                if time.monotonic() >= wait_deadline:
                    return
                rem_s = max(0.015, (ACT_NOW_MIN_QUIET_MS - q_now) / 1000.0)
                await asyncio.sleep(min(rem_s, 0.05))
                if self.muted or self.dictating or self.brain.confirming or uid == self._stopped_utt:
                    return
                if self._last_partial_norm.get(uid) != norm:
                    return
                if uid in self._early_committed or (self.voice.open_utts and uid not in self.voice.open_utts):
                    return
            if uid in self._spec_inflight:
                # its speculative lead clause is still being verified: commit only with its real outcome
                if not await self._await_speculative(uid):
                    return  # stopped / muted meanwhile
                if self.muted or self.dictating or self.brain.confirming or uid == self._stopped_utt:
                    return
                if self._last_partial_norm.get(uid) != norm or uid in self._early_committed:
                    return  # newer speech, or the final arrived meanwhile (it dispatches the utterance itself)
            spec = self._speculative_done.pop(uid, None)
            spec_steps = self._speculative_steps.pop(uid, None)
            self._speculative_clauses.pop(uid, None)
            origin = self._utt_last_voiced(uid)
            spoken_at = origin if origin is not None else time.monotonic()
            if self._needs_midturn_arbitration(text):
                # Hold running turn via _arbitrating BEFORE setting _early_committed[uid] (zero stray-click race)
                tok = self._begin_arbitrating(uid)
                await self._dispatch_midturn(
                    uid=uid, text=text, norm=norm, spoken_at=spoken_at, began=began,
                    source="partial", arb_token=tok, early_dec=dec,
                    pre_executed=spec, pre_executed_steps=spec_steps,
                )
                return
            self._early_committed[uid] = text
            if dec.fast is not None:
                self._early_steps[uid] = [Step("fast", fast=dec.fast.name, args=dict(dec.fast.args))]
            else:
                act_cls, act_title = "", ""
                with contextlib.suppress(Exception):
                    c_ctx = self.brain.desk.context()
                    if c_ctx.active is not None:
                        act_cls, act_title = c_ctx.active.cls, c_ctx.active.title
                ek = match_edit_keys(text, act_cls)
                if ek is not None:
                    self._early_steps[uid] = [Step("key", keys=ek)]
                else:
                    ct = match_direct_click(text, act_cls, act_title)
                    if ct is not None:
                        self._early_steps[uid] = [Step("click", target=ct)]
            if spec or spec_steps:
                self._early_pre.add(uid)
            task = self._command(text, spoken_at=spoken_at,
                                 began=began, pre_executed=spec, pre_executed_steps=spec_steps, utt_id=uid)
            if task is not None:
                self._early_tasks[uid] = task
            return

    async def _await_speculative(self, uid: int) -> bool:
        """Wait (bounded) for this utterance's in-flight speculative clause to finish its verification, so only a
        verified outcome is ever reported as "already ran". False if PopOff was stopped / muted meanwhile."""
        t = self._spec_inflight.get(uid)
        if t is None or t.done():
            return True
        with contextlib.suppress(Exception):
            await asyncio.wait({t}, timeout=SPEC_CLAUSE_WAIT_S)
        return not self.muted and uid != self._stopped_utt

    async def _run_speculative_fast(self, uid: int, clause: str, st: Step) -> None:
        """Execute a verified safe speculative navigation/focus FastPath in its own task (it never blocks listening or
        the turn), closed-loop verified: only a clause verified to have done something is recorded as "already ran"
        (with its real outcome); one that failed or verifiably did nothing is left for the planner to do."""
        if hasattr(self.brain.desk, "set_settle_mode"):
            self.brain.desk.set_settle_mode("full")  # this task's own context: never leaks into a running turn
        try:
            out = await self.brain.desk.fast(st.fast, st.args, self.engine.epoch.current)
        except (StaleEpoch, Paused, asyncio.CancelledError):
            self._speculative_clauses.pop(uid, None)
            return
        except Exception as e:  # noqa: BLE001 - never leave a clause claimed as done when it never ran
            self._speculative_clauses.pop(uid, None)
            self._rec("voice.speculative_clause", utt_id=uid, clause=clause, fast=st.fast, ok=False,
                      detail=f"{type(e).__name__}: {e}"[:120])
            return
        if out.ok and out.settle not in ("no_change", "failed"):
            self._speculative_done.setdefault(uid, []).append(summary(st, out))
            self._speculative_steps.setdefault(uid, []).append(st)
            self._rec("voice.speculative_clause", utt_id=uid, clause=clause,
                      fast=st.fast, args=st.args, ok=True, settle=out.settle or None)
        else:
            self._speculative_clauses.pop(uid, None)
            self._rec("voice.speculative_clause", utt_id=uid, clause=clause,
                      fast=st.fast, ok=False, detail=out.detail[:80], settle=out.settle or None)

    # ── voice callbacks ──
    def _maybe_prewarm(self, uid: int | None, text: str = "") -> None:
        """Speedup 3: coalesced, non-blocking background pre-warm on speech onset / first partial while idle."""
        if self.muted or self.active() or uid is None or uid == self._stopped_utt:
            return
        if uid != self._prewarmed_utt:
            self._prewarmed_utt = uid
            warm = getattr(self.engine, "warm", None)
            if warm is not None:
                warm.trigger_refresh(immediate=False)
            if self.warm_http is not None:
                with contextlib.suppress(RuntimeError):
                    self._spawn(asyncio.to_thread(self.warm_http), quiet=True)
        if text and uid != self._chrome_prewarmed_utt and _CHROME_TAB_HINT.search(text):
            tier0 = getattr(self.engine, "tier0", None)
            if tier0 is not None and getattr(tier0, "allow_external", False) and hasattr(tier0, "chrome"):
                self._chrome_prewarmed_utt = uid
                with contextlib.suppress(RuntimeError):
                    self._spawn(asyncio.to_thread(tier0.chrome.prewarm_tabs), quiet=True)

    def _gate_start(self, uid: int | None, info: dict[str, Any]) -> None:
        self._rec("voice.gate_start", utt_id=uid, **info)
        self._maybe_prewarm(uid)

    def _gate_end(self, uid: int | None, info: dict[str, Any]) -> None:
        self._rec("voice.gate_end", utt_id=uid, **info)
        if not self.muted and not self.active():
            warm = getattr(self.engine, "warm", None)
            if warm is not None:
                age = warm.age_s()
                if age is None or age > 1.2:
                    warm.trigger_refresh(immediate=True)

    def _stt_event(self, kind: str, data: dict[str, Any]) -> None:
        self._rec(kind, **data)

    def _stt_error(self, msg: str) -> None:
        self._rec("stt.error", error=msg)

    def _mic_error(self, msg: str) -> None:
        """Surface unexpected mic death (e.g. ``pw-record`` exited) and mute cleanly so HUD never stays green."""
        self._rec("voice.mic_error", error=msg)
        self.engine.bus.emit("log", msg=f"mic: {msg}")
        self.engine.bus.emit("partial", text="")
        if not self.muted:
            self.engine.bus.emit("say", text="Microphone stopped — muted")
            self._spawn(self.mute())

    def _final(self, u: Utterance) -> None:
        self._cancel_turn_eval(u.id)
        self._cancel_spec_sched(u.id)
        self._clear_utt_turn_cache(u.id)
        if hasattr(self.brain, "clear_speculative_utt"):
            self.brain.clear_speculative_utt(u.id)
        self._rec(
            "voice.final", utt_id=u.id, text=u.text, finals=list(u.finals), interim=u.interim,
            partial_ms=round(u.partial_ms, 1), final_ms=round(u.final_ms, 1),
            seconds=round(u.seconds, 3), server_seconds=u.server_seconds,
            replays=u.replays, no_final=u.no_final, usd=u.usd, error=u.error or None, muted=self.muted,
            bleed_dropped=getattr(u, "bleed_dropped", "") or None,
            meta_dropped=getattr(u, "meta_dropped", "") or None,
        )
        if u.id in self._spec_inflight:
            # its speculative lead clause is still running / being verified: dispatch with the verified outcome only
            self._spawn(self._final_after_speculative(u))
            return
        self._final_dispatch(u)

    async def _final_after_speculative(self, u: Utterance) -> None:
        if not await self._await_speculative(u.id):
            self._early_committed.pop(u.id, None)
            self._early_steps.pop(u.id, None)
            self._early_pre.discard(u.id)
            self._speculative_done.pop(u.id, None)
            self._speculative_steps.pop(u.id, None)
            self._speculative_clauses.pop(u.id, None)
            self.engine.bus.emit("partial", text="")
            return
        self._final_dispatch(u)

    def _final_dispatch(self, u: Utterance) -> None:
        early = self._early_committed.pop(u.id, None)
        early_steps = self._early_steps.pop(u.id, None)
        early_task = self._early_tasks.pop(u.id, None)
        early_pre = u.id in self._early_pre
        self._early_pre.discard(u.id)
        early_ign = self._early_ignored.pop(u.id, None)
        spec_done = self._speculative_done.pop(u.id, None)
        spec_steps = self._speculative_steps.pop(u.id, None)
        spec_clause = self._speculative_clauses.pop(u.id, None)
        if u.error:
            self._clear_utt_relation_cache(u.id)
            self.engine.bus.emit("log", msg=f"stt: {u.error}")
            # If ACT_NOW / START_CLAUSE / IGNORE already fulfilled this utterance before the trailing final
            # errored or timed out, suppress the false speech-error card (still never execute an unfulfilled partial).
            same_err = early is not None and (not compact_turn_text(u.text) or is_trivial_revision(early, u.text))
            extended_err = early is not None and not same_err and bool(u.text.strip()) and (
                is_prefix_extended(early, u.text) or len(u.text.split()) >= len(early.split()) + 2
            )
            if early is not None and not extended_err:
                self._rec("voice.early_dedup", utt_id=u.id, early=early, final=u.text, error=u.error)
                self.engine.bus.emit("partial", text="")
                return
            if spec_done and spec_clause and u.text.strip() and is_same_or_prefix_final(spec_clause, u.text):
                self.engine.bus.emit("heard", text=u.text)
                self._rec("voice.speculative_complete", utt_id=u.id, clause=spec_clause, final=u.text, error=u.error)
                return
            if early_ign is not None and (not u.text.strip() or is_same_or_prefix_final(early_ign, u.text)):
                self._rec("voice.early_ignore_drop", utt_id=u.id, text=u.text, error=u.error)
                self.engine.bus.emit("partial", text="")
                return
            if not self.muted:
                self.engine.bus.emit("say", text="Couldn't hear that — speech service error")
            else:
                self.engine.bus.emit("partial", text="")
            return
        self.engine.bus.emit("log", stt_partial_ms=round(u.partial_ms), stt_final_ms=round(u.final_ms),
                             stt_usd=u.usd, text_len=len(u.text))
        if self.muted:
            self._clear_utt_relation_cache(u.id)
            self.engine.bus.emit("partial", text="")
            return
        if self._is_tts_echo(u.text, final=True):
            self._clear_utt_relation_cache(u.id)
            self._rec("voice.echo_dropped", utt_id=u.id, text=u.text, stage="final")
            self.engine.bus.emit("partial", text="")
            return
        # Evaluate equivalence BEFORE prefix-extension so trailing courtesy fillers ("Click Save" ->
        # "Click Save please.") or trivial formatting/number rewrites always dedup instead of double-clicking.
        same_as_early = early is not None and (not compact_turn_text(u.text) or is_trivial_revision(early, u.text))
        extended = early is not None and not same_as_early and (
            is_prefix_extended(early, u.text) or len(u.text.split()) >= len(early.split()) + 2)
        # Honest latency origin: measure first_action_ms from the last voiced acoustic frame (not post-hangover end)
        spoken_origin = u.last_voiced_at if u.last_voiced_at is not None else u.ended
        if early is not None and not extended:
            self._clear_utt_relation_cache(u.id)
            # a blank / punctuation-only final ("", "...") carries no words: never a correction, the early turn stands
            revised = bool(compact_turn_text(u.text)) and not is_same_or_prefix_final(early, u.text)
            if revised and not early_pre and not spec_done and not is_trivial_revision(early, u.text) \
                    and self._replace_revised_early(u, early, early_task, spoken_origin):
                return
            # the same utterance was already committed early (by utterance id, so a minor STT rewrite of the final,
            # "3" -> "three", never runs the command a second time; nor does a correction once its turn has acted)
            self._rec("voice.early_dedup", utt_id=u.id, early=early, final=u.text, revised=revised)
            self.engine.bus.emit("partial", text="")
            return
        if early is not None and extended and not early_pre and not spec_done \
                and self._replace_revised_early(u, early, early_task, spoken_origin):
            self._clear_utt_relation_cache(u.id)
            # Extended while the early turn has not acted yet ("Click Fleet" -> "Click Fleet Tools."): drop the
            # stale turn and run the full final utterance once.
            return
        if early_ign is not None and is_same_or_prefix_final(early_ign, u.text):
            self._clear_utt_relation_cache(u.id)
            self._rec("voice.early_ignore_drop", utt_id=u.id, text=u.text)
            self.engine.bus.emit("partial", text="")
            return
        if spec_done and spec_clause and is_same_or_prefix_final(spec_clause, u.text):
            self._clear_utt_relation_cache(u.id)
            # Entire utterance was just the already-executed (and verified) safe navigation clause: no duplicate.
            self.engine.bus.emit("heard", text=u.text)
            self._rec("voice.speculative_complete", utt_id=u.id, clause=spec_clause, final=u.text)
            return
        if early is not None and is_prefix_extended(early, u.text) and (early_steps or early_task is not None):
            self._clear_utt_relation_cache(u.id)
            # H1: user extended an early-committed utterance ("switch to workspace 2" -> "... and open Chrome",
            # or "Click Fleet" -> "Click Fleet Tools."): await the early turn and inspect what it verifiably did
            # so already-executed fast-clicks/steps are never double-executed.
            self._spawn(self._final_extended(u, early, list(early_steps or ()), early_task, list(spec_done or ()),
                                             list(spec_steps or ()), spoken_origin))
            return
        if self._needs_midturn_arbitration(u.text):
            # Synchronously hold via _arbitrating before yielding (same event-loop tick as open_utts release)
            # so Task A cannot slip a stray click between STT final and mid-turn relation arbitration.
            text_clean = " ".join(u.text.split())
            norm = normalize_turn_text(text_clean)
            tok = self._begin_arbitrating(u.id)
            self._spawn(self._dispatch_midturn(
                uid=u.id, text=text_clean, norm=norm, spoken_at=spoken_origin, began=u.began,
                source="final", arb_token=tok,
                pre_executed=spec_done, pre_executed_steps=spec_steps,
            ))
            return
        self._clear_utt_relation_cache(u.id)
        self._command(u.text, spoken_at=spoken_origin, began=u.began, pre_executed=spec_done,
                      pre_executed_steps=spec_steps, utt_id=u.id)

    def _replace_revised_early(self, u: Utterance, early: str, early_task: asyncio.Task[None] | None,
                               spoken_origin: float | None) -> bool:
        """The final transcript genuinely corrects an early-committed one ("change it to Rob run" -> "... Roborun")
        while that turn has not started a single step (still perceiving / planning, or still queued): drop the stale
        turn and run the corrected words instead. False (the early turn stands, deduped) once it has started acting,
        so a command never runs twice."""
        how = self.brain.revisable_turn(early_task) if early_task is not None else None
        if how is None or not self.brain.cancel_revised(early_task, "revised final"):  # type: ignore[arg-type]
            return False
        self._rec("voice.early_revised", utt_id=u.id, early=early, final=u.text, how=how)
        self._command(u.text, spoken_at=spoken_origin, began=u.began, utt_id=u.id)
        return True

    async def _final_extended(self, u: Utterance, early: str, early_steps: list[Step],
                              early_task: asyncio.Task[None] | None, spec_done: list[str], spec_steps: list[Step],
                              spoken_origin: float | None) -> None:
        epoch0 = self.engine.epoch.current
        if early_task is not None and not early_task.done():
            await asyncio.wait({early_task})
        if (early_task is not None and early_task.cancelled()) or self.engine.epoch.current != epoch0 or self.muted:
            # the early turn was stopped (stop word / mute / takeover): its continuation must not run either
            self._rec("voice.early_extension_dropped", utt_id=u.id, early=early, final=u.text)
            return
        ran, extra_done = self._verified_early_steps(early, early_steps)
        # Single-clause click target completion ("Click Fleet" -> "Click Fleet Tools."): if the early turn already
        # executed and verified a click on that same element (or resolved to the extended label), never double-click!
        act_cls, act_title = "", ""
        with contextlib.suppress(Exception):
            c_ctx = self.brain.desk.context()
            if c_ctx.active is not None:
                act_cls, act_title = c_ctx.active.cls, c_ctx.active.title
        final_click = match_direct_click(u.text, act_cls, act_title)
        if final_click is not None and any(s.op == "click" for s, _d in ran):
            fc_norm = normalize_turn_text(final_click)
            for st_ran, desc_ran in ran:
                if st_ran.op != "click":
                    continue
                if " -> " in desc_ran:
                    resolved = normalize_turn_text(desc_ran.split(" -> ", 1)[1])
                    if not fc_norm or fc_norm in resolved:
                        self._rec("voice.early_dedup", utt_id=u.id, early=early, final=u.text,
                                  reason="early_click_satisfied")
                        self.engine.bus.emit("partial", text="")
                        return
                else:
                    self._rec("voice.early_dedup", utt_id=u.id, early=early, final=u.text,
                              reason="early_click_satisfied")
                    self.engine.bus.emit("partial", text="")
                    return
        all_done = [*spec_done, *(d for _s, d in ran), *extra_done]
        all_steps = [*spec_steps, *(s for s, _d in ran)]
        self._rec("voice.early_extension", utt_id=u.id, early=early, final=u.text,
                  verified=[*(d for _s, d in ran), *extra_done])
        self._command(u.text, spoken_at=spoken_origin, began=u.began,
                      pre_executed=all_done or None,
                      pre_executed_steps=all_steps or None, utt_id=u.id)

    def _verified_early_steps(self, early: str, steps: list[Step]) -> tuple[list[tuple[Step, str]], list[str]]:
        """The early-committed turn's real verified results: matched ``steps`` plus any other verified steps."""
        said = " ".join(early.split())
        turn = next((t for t in reversed(list(getattr(self.brain, "history", ()) or ()))
                     if getattr(t, "said", None) == said), None)
        if turn is None:
            return [], []
        out: list[tuple[Step, str]] = []
        matched: set[str] = set()
        for st in steps:
            head = f"{st.describe()}: ok"
            hit = next((d for d in turn.did if d.startswith(head) and "settle=no_change" not in d), None)
            if hit is not None:
                out.append((st, hit))
                matched.add(hit)
        extra = [d for d in turn.did if d not in matched and ": ok" in d and "settle=no_change" not in d]
        return out, extra

    def _partial(self, u: Utterance) -> None:
        self._rec("voice.partial", utt_id=u.id, text=u.text, partial_ms=round(u.partial_ms, 1))
        if self._is_tts_echo(u.text, final=False):
            self._rec("voice.echo_dropped", utt_id=u.id, text=u.text, stage="partial")
            self.engine.bus.emit("partial", text="")
            return
        if u.text.strip() and self.tts is not None and self.tts.speaking:
            self.tts.cancel("barge-in")  # user started talking: the spoken reply stops at once
        if u.id != self._stopped_utt:
            self.engine.bus.emit("partial", text=u.text)
            self._maybe_prewarm(u.id, u.text)
            self._schedule_turn_eval(u)
            self._schedule_relation_eval(u)
            self._schedule_speculate(u)

    def _interrupt(self, word: str, u: Utterance) -> None:
        """Instant stop word on a live partial: abort now, don't wait for endpointing or the final."""
        was_active = self._working()  # a speculative clause still being verified counts too
        self._cancel_turn_eval(u.id)
        self._cancel_spec_sched(u.id)
        self._clear_utt_turn_cache(u.id)
        self._clear_utt_relation_cache(u.id)
        self._arbitrating.discard(u.id)
        self._arbitrate_token.pop(u.id, None)
        if hasattr(self.brain, "cancel_speculative"):
            self.brain.cancel_speculative(f"interrupt: {word}")
        self._rec("voice.interrupt", word=word, utt_id=u.id, text=u.text, active=was_active)
        if self.tts is not None:
            self.tts.cancel("interrupt")
        was_dictating = self.dictating
        if was_dictating:  # "stop" while dictating ends dictation (and any chunk still typing)
            self._stopped_utt = u.id
            self._set_dictation(False, reason=f"voice: {word}")
            self.engine.cancel(f"voice: {word}")
        if was_active:
            self.brain.cancel(f"voice: {word}")
            self._stopped_utt = u.id  # the rest of "stop" must not replace the "Stopped" card on the HUD
            self.engine.bus.emit("say", text="Stopped")
        elif not was_dictating:
            # TTS-only interrupt emits no "say" card, so clear any stale live partial explicitly.
            self.engine.bus.emit("partial", text="")
        self.refresh()

    def _stt_usage(self, usd: float) -> None:
        self.spend.charge(usd, "stt")
        if self.spend.exhausted and not self.muted:
            self._budget_hit()

    def _budget_hit(self) -> None:
        self.engine.bus.emit("say", text="Spend cap reached — muted")
        self._spawn(self.mute())

    # ── commands ──
    async def toggle(self) -> dict[str, Any]:
        if self.brain.confirming:
            self._declined_at = time.monotonic()
            self.brain.answer(False)
            await self.brain.settle()
            resp = {"ok": True, "state": self.engine.state, "declined": True}
            self._rec("ctl.toggle", **resp)
            return resp
        if time.monotonic() - self._declined_at < TOGGLE_DEBOUNCE_S:  # the 2nd tap of a double-tap "cancel"
            resp = {"ok": True, "state": self.engine.state, "debounced": True}
            self._rec("ctl.toggle", **resp)
            return resp
        async with self._ctl:  # decided under the lock: two quick toggles flip twice, never open the mic twice
            resp = await (self._unmute() if self.muted else self._mute())
            self._rec("ctl.toggle", muted=self.muted, **resp)
            return resp

    async def mute(self, *, keep_pause: bool = False) -> dict[str, Any]:
        self.brain.cancel("mute")  # abort now, even before an in-flight unmute finishes
        async with self._ctl:
            resp = await self._mute(keep_pause=keep_pause)
            self._rec("ctl.mute", **resp)
            return resp

    async def unmute(self) -> dict[str, Any]:
        async with self._ctl:
            resp = await self._unmute()
            self._rec("ctl.unmute", **resp)
            return resp

    async def _mute(self, *, keep_pause: bool = False, cancel_brain: bool = True) -> dict[str, Any]:
        """Close the mic and leave a clean screen. Muting also ends a human-takeover pause ("You have control"):
        the HUD must show Muted after one press (unmute resumes a pause anyway). Only ``panic`` keeps its pause."""
        self.muted = True
        self._cancel_turn_eval()
        self._cancel_spec_sched()
        self._clear_utt_turn_cache()
        self._clear_utt_relation_cache()
        self._arbitrating.clear()
        self._arbitrate_token.clear()
        self._early_committed.clear()
        self._early_steps.clear()
        self._early_ignored.clear()
        self._speculative_clauses.clear()
        self._speculative_done.clear()
        self._speculative_steps.clear()
        for t in list(self._spec_inflight.values()):
            t.cancel()
        self._spec_inflight.clear()
        self._early_tasks.clear()
        self._early_pre.clear()
        if self.tts is not None:
            self.tts.cancel("mute")
        if self.dictating:
            self._set_dictation(False, reason="mute", cancel_brain=cancel_brain)
        warm = getattr(self.engine, "warm", None)
        if warm is not None:
            warm.stop()
        if cancel_brain:
            self.brain.cancel("mute")  # epoch bump + all_keys_up via engine.cancel
        else:
            if hasattr(self.brain, "cancel_speculative"):
                self.brain.cancel_speculative("mute")
            if hasattr(self.brain, "drop_queued"):
                self.brain.drop_queued("mute")
        await self.voice.mute()
        # a muted PopOff leaves no stale answer card behind (pinned overlays / checklists stay until cleared)
        self.engine.bus.emit("overlay_clear", id=_SAY_CARD_ID)
        self.brain.overlay_dismissed(_SAY_CARD_ID)
        if not keep_pause and getattr(self.engine.actuator, "paused", False):
            self.engine.resume()
        self.refresh()
        return {"ok": True, "state": self.engine.state}

    async def _unmute(self) -> dict[str, Any]:
        if self.spend.exhausted:
            return {"ok": False, "state": self.engine.state, "error": "session spend cap reached"}
        if not self.muted:
            return {"ok": True, "state": self.engine.state}
        if self.engine.actuator.paused:
            self.engine.resume()
        await self.voice.unmute()  # the mic is open before the HUD says Listening
        self.muted = False
        warm = getattr(self.engine, "warm", None)
        if warm is not None:
            warm.start()
        self.refresh()
        if self.prewarm is not None:
            self._spawn(asyncio.to_thread(self.prewarm), quiet=True)
        return {"ok": True, "state": self.engine.state}

    async def stop_action(self) -> dict[str, Any]:
        self.brain.cancel("ctl: stop")
        if self.tts is not None:
            self.tts.cancel("stop")
        if self.dictating:
            self._set_dictation(False, reason="stop")
        self.refresh()
        resp = {"ok": True, "state": self.engine.state, "epoch": self.engine.epoch.current}
        self._rec("ctl.stop", **resp)
        return resp

    async def panic(self) -> dict[str, Any]:
        self.brain.cancel("panic")
        self.engine.panic()
        await self.mute(keep_pause=True)
        self.engine.set_state("paused_by_human")
        resp = {"ok": True, "state": self.engine.state}
        self._rec("ctl.panic", **resp)
        return resp

    async def resume(self) -> dict[str, Any]:
        self.engine.resume()
        self.refresh()
        resp = {"ok": True, "state": self.engine.state}
        self._rec("ctl.resume", **resp)
        return resp

    async def status(self) -> dict[str, Any]:
        st = self.voice.stats
        stt = self.voice.stt
        return {"ok": True, "state": self.engine.state, "muted": self.muted, "brain": self.brain.phase,
                "mic_open": self.voice.source.running, "stt_connected": bool(getattr(stt, "connected", False)),
                "spent_usd": round(self.spend.spent, 5), "cap_usd": self.spend.cap_usd,
                "by_source": {k: round(v, 5) for k, v in self.spend.by_source.items()},
                "voice": {"utterances": st.utterances, "frames_in": st.frames_in, "frames_sent": st.frames_sent,
                          "interrupts": st.interrupts},
                "hud": bool(self.hud is not None and self.hud.alive_and_connected),
                "dictating": self.dictating, "action_speed": self.action_speed,
                "planner": self.planner,
                "planner_model": getattr(getattr(self.brain, "fast_model", None), "id",
                                         planner_model(self.planner).id),
                "escalation_model": getattr(getattr(self.brain, "escalation_model", None), "id", None),
                "tts": {"available": self.tts is not None, "enabled": bool(self.tts is not None and self.tts.enabled),
                        "speaking": bool(self.tts is not None and self.tts.speaking)},
                "debug_session": str(self.recorder.session_dir) if (self.recorder and self.recorder.enabled) else None,
                "epoch": self.engine.epoch.current}

    async def quit(self) -> dict[str, Any]:
        self._rec("ctl.quit")
        self.stopping.set()
        return {"ok": True, "state": "quitting"}

    # ── P3.4 / P3.5 / P4.3 / P4.4: one command path for voice + typed text ──
    def _command(self, text: str, spoken_at: float | None = None, began: float | None = None,
                 typed: bool = False, pre_executed: list[str] | None = None,
                 pre_executed_steps: list[Step] | None = None,
                 utt_id: int | None = None) -> asyncio.Task[None] | None:
        """A finalized utterance or a typed HUD command. Session commands and dictation never reach the planner.
        Returns the brain turn task it started or queued (None: handled locally / nothing to do)."""
        text = " ".join(text.split())
        if not text:
            self.engine.bus.emit("partial", text="")
            return None
        paused = bool(getattr(self.engine.actuator, "paused", False))
        if self.dictating:
            cmd = match_local(text)
            if is_dictation_stop(text):
                self._set_dictation(False, reason="voice" if not typed else "typed")
            elif is_dictation_scratch(text):
                if paused:
                    self.engine.resume()
                self._spawn(self._dictate_scratch(text))
            elif cmd is not None and cmd.kind == "sleep":
                self._spawn(self._local(cmd))
            else:
                if paused:  # user clicked into the field (a takeover): speaking on means "keep typing here"
                    self.engine.resume()
                self._spawn(self._dictate(text))
            return None
        cmd = match_local(text)
        if cmd is not None and cmd.kind == "resume":
            if not paused or self.brain.confirming:  # nothing paused ("continue" is a planner command) / a confirm
                cmd = None                                # answer ("go ahead") is the brain's to read
            else:
                self._rec("daemon.local_command", command="resume", text=text, typed=typed)
                self.engine.bus.emit("heard", text=text)
                self._spawn(self.resume())
                return None
        if cmd is not None and cmd.kind == "dictation" and cmd.value == "on" and paused:
            self.engine.resume()  # dictation types at the caret: a takeover pause would swallow every phrase
        if cmd is not None and (not self.brain.confirming or cmd.kind == "sleep"):
            self._rec("daemon.local_command", command=cmd.kind, value=cmd.value, text=text, typed=typed)
            self.engine.bus.emit("heard", text=text)
            self._spawn(self._local(cmd))
            return None
        # P5.4: Do NOT blindly unpause human takeover before we know whether this utterance is a real command
        # (or confirm approval) vs pure side-chatter ("ignore"). VoiceBrain resumes takeover only on real commands.
        extra: dict[str, Any] = {"utt_id": utt_id} if utt_id is not None else {}
        task = self.brain.hear(text, spoken_at=spoken_at, began=began, pre_executed=pre_executed,
                               pre_executed_steps=pre_executed_steps, resume_on_command=paused, **extra)
        return task if isinstance(task, asyncio.Task) else None

    async def _typed(self, text: str) -> None:
        self._rec("hud.text_submit", text=text)
        await asyncio.sleep(TEXT_SUBMIT_SETTLE_S)
        self._command(text, spoken_at=time.monotonic(), typed=True)

    def _reply(self, text: str) -> None:
        """A short session-level card (not a planner answer), spoken too when voice replies are on."""
        self.engine.bus.emit("say", text=text)
        self._spoken_reply(text)

    def _spoken_reply(self, text: str) -> None:
        if self.tts is None or not self.tts.enabled or self.muted:
            return
        if self.spend.exhausted or self.spend.remaining < self.tts.estimate_usd(text):
            self.engine.bus.emit("log", msg="tts: skipped (spend cap)")
            return
        self.tts.speak(text)

    def _tts_usage(self, usd: float) -> None:
        self.spend.charge(usd, "tts")

    async def _local(self, cmd: LocalCommand) -> None:
        if cmd.kind == "dictation":
            if cmd.value == "on":
                if self.muted:
                    await self.unmute()  # asked to dictate: that needs the mic
                self._set_dictation(True)
            else:
                self._set_dictation(False)
        elif cmd.kind == "tts":
            self.set_tts(cmd.value == "on")
        elif cmd.kind == "speed":
            mode = step_speed(self.action_speed, 1 if cmd.value == "+1" else -1) if cmd.value in ("+1", "-1") \
                else (normalize_speed(cmd.value) or DEFAULT_SPEED)
            self.set_action_speed(mode)
            self._reply(f"Action speed: {mode}")
        elif cmd.kind == "sleep":
            self.engine.bus.emit("say", text="Going to sleep")  # card only: a spoken reply would be cut off (and billed)
            await self.mute()

    async def _on_session_action(self, action: str) -> str:
        """Execute a planner-chained ``fast: session`` step (e.g. 'Close this window and go to sleep').

        Runs without cancelling the completing brain turn itself so chained steps finish cleanly.
        """
        act = str(action or "").strip().lower()
        self._rec("daemon.session_action", action=act)
        if act == "sleep":
            self.engine.bus.emit("say", text="Going to sleep")
            async with self._ctl:
                await self._mute(cancel_brain=False)
            return "going to sleep"
        if act == "dictation_on":
            if self.muted:
                await self.unmute()
            self._set_dictation(True, reason="planner_session", cancel_brain=False)
            return "dictation on"
        if act == "dictation_off":
            self._set_dictation(False, reason="planner_session", cancel_brain=False)
            return "dictation off"
        if act == "tts_on":
            self.set_tts(True)
            return "voice replies on"
        if act == "tts_off":
            self.set_tts(False)
            return "voice replies off"
        return f"unknown session action {act!r}"

    def _set_dictation(self, on: bool, reason: str = "", *, cancel_brain: bool = True) -> None:
        if on == self.dictating:
            return
        bus = self.engine.bus
        if on:
            if cancel_brain:
                self.brain.cancel("dictation")
            self.dictating = True
            self._dictation = Dictation()
            bus.emit("say", text='Dictating — everything you say is typed. Say "stop dictating" to finish.',
                     card=True, id=DICTATION_CARD, title="Dictation", duration_ms=0, subtitle="Dictating")
        else:
            self.dictating = False
            bus.emit("overlay_clear", id=DICTATION_CARD)
            bus.emit("say", text="Dictation off")
        self._rec("daemon.dictation", on=on, reason=reason, chunks=self._dictation.chunks)
        self.refresh()

    @staticmethod
    def _desk_key_supports_repeat(desk: Any) -> bool:
        try:
            params = inspect.signature(desk.key).parameters
        except (TypeError, ValueError):
            return False
        return "repeat" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    async def _send_backspaces(self, desk: Any, count: int, epoch: int) -> tuple[int, Any]:
        """Send ``count`` backspaces, batching with ``repeat`` when supported. Returns ``(erased, last_outcome)``."""
        if count <= 0:
            return 0, None
        use_repeat = self._desk_key_supports_repeat(desk)
        erased = 0
        remaining = count
        out: Any = None
        while remaining > 0:
            batch = min(remaining, MAX_KEY_REPEAT) if use_repeat else 1
            if use_repeat:
                out = await desk.key(["backspace"], epoch, repeat=batch)
            else:
                out = await desk.key(["backspace"], epoch)
            if not out.ok:
                return erased, out
            erased += batch
            remaining -= batch
        return erased, out

    async def _dictate(self, text: str) -> None:
        async with self._dict_lock:
            if not self.dictating:
                return
            edit = self._dictation.plan(text)
            chunk = edit.text
            if not chunk and edit.backspaces <= 0:
                return
            desk = self.brain.desk
            nl_mode = "enter"
            if "\n" in chunk:
                app, title = "", ""
                if hasattr(desk, "context"):
                    with contextlib.suppress(Exception):
                        ctx = desk.context()
                        if ctx is not None and ctx.active is not None:
                            app, title = ctx.active.cls, ctx.active.title
                nl_mode = dictation_newline_mode(app, title)
            self.engine.bus.emit("heard", text=text)
            if nl_mode == "block":
                parts = [p for p in chunk.split("\n") if p]
                self.engine.bus.emit("say", text="Newline skipped in terminal — stop dictating to run")
                if not parts and edit.backspaces <= 0:
                    self._rec("daemon.dictate", chars=0, ok=True, detail="newline_blocked_terminal")
                    return
                safe = " ".join(parts)
                if (safe and chunk.startswith("\n") and edit.backspaces == 0 and self._dictation.tail
                        and not self._dictation.tail.endswith((" ", "\n", "(", "\u201c"))):
                    safe = " " + safe
                chunk = safe
                nl_mode = "enter"
            epoch = desk.epoch.current
            erased = 0
            delivered: list[str] = []
            out: Any = None
            try:
                if edit.backspaces > 0:
                    erased, out = await self._send_backspaces(desk, edit.backspaces, epoch)
                    if out is not None and not out.ok:
                        if erased:
                            self._dictation.commit("", replaced=edit.replaced[len(edit.replaced) - erased:])
                        self.engine.bus.emit("say", text=_friendly_failure(None, out.detail))
                        self._rec("daemon.dictate", chars=0, ok=False, detail=out.detail[:120])
                        return
                if chunk:
                    if nl_mode == "shift_enter":
                        segs = chunk.split("\n")
                        for idx, seg in enumerate(segs):
                            if seg:
                                out = await desk.type_text(seg, epoch, "insert")
                                if not out.ok:
                                    break
                                delivered.append(seg)
                            if idx < len(segs) - 1:
                                out = await desk.key(["shift", "enter"], epoch)
                                if not out.ok:
                                    break
                                delivered.append("\n")
                    else:
                        out = await desk.type_text(chunk, epoch, "insert")  # at the caret: no select / replace
                        if out.ok:
                            delivered.append(chunk)
            except StaleEpoch:
                if delivered or erased:
                    rep = edit.replaced[len(edit.replaced) - erased:] if erased else ""
                    self._dictation.commit("".join(delivered), replaced=rep)
                return
            except Paused:  # user grabbed the mouse / keyboard mid-chunk: say so instead of dropping it silently
                if delivered or erased:
                    rep = edit.replaced[len(edit.replaced) - erased:] if erased else ""
                    self._dictation.commit("".join(delivered), replaced=rep)
                self.engine.bus.emit("say", text="Dictation paused while you took over — say that again")
                self._rec("daemon.dictate", chars=len(chunk), ok=False, detail="paused")
                return
            typed_str = "".join(delivered)
            rep_done = edit.replaced[len(edit.replaced) - erased:] if erased else ""
            if typed_str or rep_done:
                self._dictation.commit(typed_str, replaced=rep_done)
            if out is not None and not out.ok:
                self.engine.bus.emit("say", text=_friendly_failure(None, out.detail))
            self._rec("daemon.dictate", chars=len(typed_str), ok=bool(out is not None and out.ok),
                      detail=(out.detail[:120] if out is not None else ""))

    async def _dictate_scratch(self, text: str) -> None:
        async with self._dict_lock:
            if not self.dictating:
                return
            entry = self._dictation.peek_last_entry()
            self.engine.bus.emit("heard", text=text)
            if entry is None:
                self.engine.bus.emit("say", text="Nothing to scratch")
                self._rec("daemon.dictate_scratch", chars=0, ok=False, detail="empty")
                return
            n = len(entry.typed)
            desk = self.brain.desk
            erased = 0
            epoch = desk.epoch.current
            try:
                if n > 0:
                    erased, out = await self._send_backspaces(desk, n, epoch)
                    if out is not None and not out.ok:
                        if erased:
                            self._dictation.trim_last(erased)
                        self.engine.bus.emit("say", text=_friendly_failure(None, out.detail))
                        self._rec("daemon.dictate_scratch", chars=erased, ok=False, detail=out.detail[:120])
                        return
                if entry.replaced:
                    out = await desk.type_text(entry.replaced, epoch, "insert")
                    if not out.ok:
                        if erased:
                            self._dictation.trim_last(erased)
                        self.engine.bus.emit("say", text=_friendly_failure(None, out.detail))
                        self._rec("daemon.dictate_scratch", chars=erased, ok=False, detail=out.detail[:120])
                        return
            except StaleEpoch:
                if erased:
                    self._dictation.trim_last(erased)
                return
            except Paused:
                if erased:
                    self._dictation.trim_last(erased)
                self.engine.bus.emit("say", text="Dictation paused while you took over — say that again")
                self._rec("daemon.dictate_scratch", chars=erased, ok=False, detail="paused")
                return
            self._dictation.pop_last()
            self.engine.bus.emit("say", text="Scratched")
            self._rec("daemon.dictate_scratch", chars=n, ok=True)

    def set_tts(self, on: bool) -> bool:
        if self.tts is None:
            self.engine.bus.emit("say", text="Voice replies unavailable (no OpenAI key)")
            return False
        self.tts.set_enabled(on)
        if self.hud is not None and hasattr(self.hud, "set_tts"):
            self.hud.set_tts(on)
        self._rec("daemon.tts", enabled=on)
        self._reply("Voice replies on" if on else "Voice replies off")
        return on

    async def set_tts_cmd(self, on: bool | None) -> dict[str, Any]:
        want = (not (self.tts is not None and self.tts.enabled)) if on is None else on
        ok = self.set_tts(want) == want and self.tts is not None
        return {"ok": ok, "state": self.engine.state, "tts": bool(self.tts is not None and self.tts.enabled)}

    def set_action_speed(self, mode: str, persist: bool = True) -> str:
        m = normalize_speed(mode) or DEFAULT_SPEED
        act = getattr(self.engine, "actuator", None)
        if act is not None and hasattr(act, "set_speed"):
            act.set_speed(m)
        self.action_speed = m
        if persist and self.settings is not None:
            try:
                self.settings.set_speed(m)
            except OSError as e:
                self.engine.bus.emit("log", msg=f"config: couldn't save action speed: {e}")
        self._rec("daemon.action_speed", mode=m, persist=persist)
        return m

    async def speed_cmd(self, mode: str) -> dict[str, Any]:
        m = self.set_action_speed(mode)
        self.engine.bus.emit("say", text=f"Action speed: {m}")
        return {"ok": True, "state": self.engine.state, "action_speed": m}

    def _has_openai_key(self) -> bool:
        llm = getattr(self.brain, "llm", None)
        keys = getattr(llm, "keys", None)
        if keys is None:
            return False
        with contextlib.suppress(Exception):
            return keys.get("openai") is not None
        return False

    def _publish_hud_planner(self, planner: str) -> None:
        if self.hud is not None and hasattr(self.hud, "set_planner"):
            self.hud.set_planner(planner)
        else:
            self.engine.bus.emit("hud", op="set_planner", planner=planner)

    def set_planner(
        self,
        mode: str,
        *,
        persist: bool = True,
        source: str = "ctl",
        announce: bool = False,
    ) -> tuple[bool, str, str]:
        """Switch the fast planner (``haiku`` | ``terra`` | ``terra-priority``) live.

        Tier-2 vision grounding (``claude-haiku-5-5``) and Tier-1 / turn-taking (``gemini-decision-2``) are never
        modified here; escalation tracks the active planner automatically (``TERRA_PRIORITY`` for Haiku when OpenAI
        is wired, ``TERRA_PRIORITY_MED`` for stuck recovery on Terra, or ``SONNET`` when no OpenAI key is present).
        """
        m = normalize_planner(mode)
        if m is None:
            err = f"unknown planner {mode!r} ({'|'.join(PLANNERS)})"
            self._rec("daemon.planner", planner=self.planner, requested=mode, ok=False, reason="invalid",
                      source=source, persist=persist)
            return False, self.planner, err
        model = planner_model(m)
        needs_openai = model.provider == "openai_responses_ws"
        if needs_openai and not self._has_openai_key():
            self._publish_hud_planner(self.planner)
            self.engine.bus.emit("say", text="Terra unavailable (no OpenAI key)")
            self._rec("daemon.planner", planner=self.planner, requested=m, ok=False, reason="no_openai_key",
                      source=source, persist=persist)
            return False, self.planner, "no OpenAI key"

        if hasattr(self.brain, "set_fast_model"):
            self.brain.set_fast_model(model)
        else:
            self.brain.fast_model = model
            if hasattr(self.brain, "cancel_speculative"):
                self.brain.cancel_speculative("planner_switched")
        self._cancel_spec_sched()
        self._last_spec_norm.clear()

        llm = getattr(self.brain, "llm", None)
        if not needs_openai:
            close_ws = getattr(llm, "close_ws", None)
            if callable(close_ws):
                with contextlib.suppress(Exception):
                    close_ws()
        elif not self.muted:
            warm = getattr(llm, "warm", None)
            if callable(warm):
                with contextlib.suppress(RuntimeError):
                    self._spawn(asyncio.to_thread(warm, model), quiet=True)

        self.planner = m
        if persist and self.settings is not None:
            try:
                self.settings.set_planner(m)
            except OSError as e:
                self.engine.bus.emit("log", msg=f"config: couldn't save planner: {e}")
        self._publish_hud_planner(m)
        self._rec("daemon.planner", planner=m, model=model.id, ok=True, source=source, persist=persist)
        if announce:
            self.engine.bus.emit("say", text=f"Planner: {PLANNER_LABELS.get(m, m)}")
        return True, m, ""

    async def planner_cmd(self, mode: str) -> dict[str, Any]:
        ok, active, err = self.set_planner(mode, persist=True, source="ctl", announce=True)
        resp: dict[str, Any] = {
            "ok": ok,
            "state": self.engine.state,
            "planner": active,
            "model": getattr(getattr(self.brain, "fast_model", None), "id", planner_model(active).id),
        }
        if err:
            resp["error"] = err
        return resp

    async def planner_status_cmd(self) -> dict[str, Any]:
        return {
            "ok": True,
            "state": self.engine.state,
            "planner": self.planner,
            "model": getattr(getattr(self.brain, "fast_model", None), "id", planner_model(self.planner).id),
            "daemon": True,
        }

    async def text_input(self) -> dict[str, Any]:
        if self.hud is None:
            return {"ok": False, "state": self.engine.state, "error": "no HUD"}
        self.hud.toggle_text_input()
        return {"ok": True, "state": self.engine.state}

    async def toggle_mic(self) -> dict[str, Any]:
        """The HUD Mic button: a plain mute/unmute (unlike the hotkey, it never declines a pending confirm)."""
        return await (self.unmute() if self.muted else self.mute())

    def stop_all(self, reason: str) -> None:
        """The HUD Stop button: abort the turn, release input, silence speech, leave dictation."""
        was_working = self._working() or bool(self.tts is not None and self.tts.speaking)
        was_dictating = self.dictating
        self.brain.cancel(reason)
        self.engine.cancel(reason)
        if self.tts is not None:
            self.tts.cancel(reason)
        if was_dictating:
            self._set_dictation(False, reason=reason)
        if was_working or not was_dictating:
            self.engine.bus.emit("say", text="Stopped")
        self.refresh()

    def _hud_event(self, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        self._rec("hud.event", type=t)
        if t == "text_submit":
            text = str(ev.get("text") or "")
            if text.strip():
                self._spawn(self._typed(text))
        elif t == "stop_clicked":
            self.stop_all("hud_stop")
        elif t == "toggle_mute_clicked":
            self._spawn(self.toggle_mic())
        elif t == "tts_toggled":
            on = bool(ev.get("enabled"))
            if self.tts is None:
                if on and self.hud is not None and hasattr(self.hud, "set_tts"):
                    self.hud.set_tts(False)  # nothing can speak: flip the HUD toggle back
                self.engine.bus.emit("say", text="Voice replies unavailable (no OpenAI key)")
                return
            self.tts.set_enabled(on)
            self._rec("daemon.tts", enabled=on, source="hud")
        elif t == "planner_changed":
            want = str(ev.get("planner") or "")
            self.set_planner(want, persist=True, source="hud", announce=True)
        elif t == "overlay_dismissed" and ev.get("id"):
            self.brain.overlay_dismissed(str(ev["id"]))
        elif t == "quit":  # the HUD Quit button: the same clean shutdown as ``popoff ctl quit``
            self._spawn(self.quit())

    def _hypr_event(self, ev: Any) -> None:
        """socket2 reader thread: ``focusedmon`` moves the HUD bar; ``closewindow`` clears anchored walkthroughs."""
        name = getattr(ev, "name", "")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        if name == "closewindow":
            addr = str(getattr(ev, "data", "")).split(",", 1)[0].strip()
            if addr:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(self._window_closed, addr)
            return
        if name not in ("focusedmon", "focusedmonv2") or self.hud is None:
            return
        mon = str(getattr(ev, "data", "")).split(",", 1)[0].strip()
        if not mon:
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._focus_monitor, mon)

    def _window_closed(self, addr: str) -> None:
        fn = getattr(self.brain, "on_window_closed", None)
        if callable(fn):
            fn(addr)

    def _focus_monitor(self, mon: str) -> None:
        if self.hud is not None and getattr(self.hud, "monitor", None) != mon:
            self.hud.set_focused_monitor(mon)

    # ── lifecycle ──
    async def start(self, start_unmuted: bool = False) -> None:
        await self.server.start()  # raises AlreadyRunning before anything else is touched
        self._loop = asyncio.get_running_loop()
        if self.recorder is not None:
            self.recorder.start()
            self.recorder.install_loop_handler(asyncio.get_running_loop())
            self._rec("daemon.start", pid=os.getpid(), start_unmuted=start_unmuted,
                      session=str(self.recorder.session_dir) if self.recorder.session_dir else None)
        self.refresh()
        if self.hud is not None:
            await self.hud.start()
        if start_unmuted:
            await self.unmute()

    async def shutdown(self) -> None:
        self._rec(
            "daemon.stop", pid=os.getpid(), spent_usd=round(self.spend.spent, 5),
            by_source={k: round(v, 5) for k, v in self.spend.by_source.items()},
        )
        warm = getattr(self.engine, "warm", None)
        if warm is not None:
            warm.stop()
        self.brain.cancel("shutdown")
        cancel_wt_timer = getattr(self.brain, "_cancel_walkthrough_timer", None)
        if callable(cancel_wt_timer):
            with contextlib.suppress(Exception):
                cancel_wt_timer()
        close_ws = getattr(getattr(self.brain, "llm", None), "close_ws", None)
        if callable(close_ws):
            with contextlib.suppress(Exception):
                close_ws(force=True)
        if self.tts is not None:
            with contextlib.suppress(Exception):
                await self.tts.aclose()
        if self.chime is not None:
            with contextlib.suppress(Exception):
                await self.chime.aclose()
        with contextlib.suppress(Exception):
            await self.voice.mute()
        watch = getattr(self.engine, "watch", None)
        if watch is not None and hasattr(watch, "set_exempt_fn"):
            with contextlib.suppress(Exception):
                watch.set_exempt_fn(None, None)
        if self.hud is not None:
            with contextlib.suppress(Exception):
                await self.hud.stop()
        with contextlib.suppress(Exception):
            await self.server.close()
        for t in list(self._bg):
            t.cancel()
        if self.recorder is not None:
            self.recorder.flush(timeout=1.0)

    async def run(self, start_unmuted: bool = False) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(sig, self.stopping.set)
        try:
            await self.start(start_unmuted)
            await self.stopping.wait()
        finally:
            await self.shutdown()


def build(cfg: DaemonConfig, session: Any = None) -> tuple[Daemon, Any]:
    """Real components. Keys load first (host keyring), then nothing else reads ``os.environ`` for the session."""
    from .a11y import wake
    from .actuate.backends.null import NullBackend
    from .brain.brain import EngineDesk
    from .brain.llm import BrainLLM
    from .capture.grim import NO_OVERLAY
    from .core.engine import DesktopEngine
    from .core.session import Session
    from .debug.recorder import FlightRecorder, default_debug_dir
    from .hud.process import HudProcess
    from .hypr.ipc import HyprIPC
    from .models import registry
    from .models.creds import KeyStore
    from .models.deciders import Decider
    from .models.grounders import Grounder
    from .models.http import Transport
    from .voice.audio import MicCapture
    from .voice.gate import GateConfig, LoudnessGate
    from .voice.stt import GeminiLiveStt

    keys = KeyStore()
    for p in ("google", "anthropic", "openai"):
        keys.get(p)
    s = session or Session.host()
    dbg_root = Path(cfg.debug_dir).expanduser() if cfg.debug_dir else default_debug_dir(s.env)
    recorder = FlightRecorder(dbg_root, enabled=cfg.debug_log, max_mb=cfg.debug_max_mb, auto_start=False)
    transport = Transport(timeout=15.0)
    decider = Decider(registry.get(cfg.decider), keys, transport)
    grounder = Grounder(registry.get(cfg.grounder), keys, transport)
    ipc = HyprIPC(s)
    if s.is_host:
        if cfg.live_host:
            from .actuate.backends.uinput import UinputBackend
            backend: Any = UinputBackend(s, ipc, live_host=True)
        else:
            backend = NullBackend()
    else:
        from .actuate.backends.virtual import VirtualBackend
        backend = VirtualBackend(s, ipc)
    engine = DesktopEngine(s, backend, decider, grounder, overlay=NO_OVERLAY, recorder=recorder)

    def _fallback_rect() -> Any:
        with contextlib.suppress(Exception):
            c = engine.ipc.active_client()
            if c is not None and c.rect.w > 0 and c.rect.h > 0:
                return c.rect
            mons = engine.ipc.monitors()
            focused = next((m for m in mons if m.focused), mons[0] if mons else None)
            if focused is not None:
                return focused.rect
        return None

    recorder.epoch_fn = lambda: engine.epoch.current
    recorder.capture_fn = getattr(engine.capture, "capture_bg_sync", engine.capture.capture_sync)
    recorder.rect_fn = _fallback_rect
    bus = engine.bus
    hud = HudProcess(s, bus, cfg.hud_monitor, log_path=s.runtime_dir / "popoff" / "hud.log",
                     layout_fn=engine.layout) if cfg.hud else None
    if hud is not None:
        engine.capture.overlay = hud  # rect-aware HUD suppression on captures + pointer passthrough on overlapping clicks
    wake.ensure_enabled(s)
    spend = SpendMeter(cfg.max_usd)
    stt = GeminiLiveStt(keys)
    voice = VoicePipeline(MicCapture(env=s.child_env(), target=cfg.mic_target),
                          LoudnessGate(GateConfig(threshold_db=cfg.threshold_db, hangover_ms=cfg.silence_ms,
                                                  adaptive=cfg.gate_adaptive)), stt)
    from .config import InstructionsFile
    from .voice.chime import ConfirmChime
    from .voice.tts import CloudTts

    settings = SettingsStore()
    llm = BrainLLM(keys, transport, instructions_fn=InstructionsFile().get)
    from .brain.target_window import TargetWindowRouter, prefocus_enabled

    # Round-1 pre-focus: one ~150 ms closed-set choice picks the window a cross-window command starts in, so the
    # planner never spends a whole round-trip just emitting focus_window (POPOFF_PREFOCUS=0 turns it off)
    target_router = TargetWindowRouter(keys, transport, model_id=cfg.decider, spend=spend,
                                       enabled=prefocus_enabled())
    brain = VoiceBrain(EngineDesk(engine, dry=s.is_host and not cfg.live_host), llm, bus, spend, recorder=recorder,
                       target_router=target_router)
    turn_decider = TurnDecider(keys, transport, model_id=cfg.decider, spend=spend)
    tts = CloudTts(keys, env=s.child_env()) if keys.get("openai") is not None and s.is_host else None
    chime = ConfirmChime.for_session(s)

    def warm_http() -> None:
        from urllib.parse import urlsplit
        warmed_hosts: set[str] = set()
        if brain.fast_model.provider == "openai_responses_ws":
            with contextlib.suppress(Exception):
                llm.warm(brain.fast_model)
            targets = (
                (decider, decider.spec.endpoint),
                (grounder, grounder.spec.endpoint),
            )
        else:
            targets = (
                (llm, llm.endpoint),
                (decider, decider.spec.endpoint),
                (grounder, grounder.spec.endpoint),
            )
        for obj, endpoint in targets:
            host = urlsplit(endpoint).netloc.lower()
            if host in warmed_hosts:
                continue
            if not transport.is_host_stale(host, HTTP_WARM_IDLE_S):
                continue
            warmed_hosts.add(host)
            with contextlib.suppress(Exception):
                obj.warm()

    def prewarm() -> None:
        from .models.http import ProviderError
        fm = brain.fast_model
        for fn in ((lambda: llm.warm(fm)), decider.warm, grounder.warm):
            with contextlib.suppress(Exception):
                fn()
        try:
            u = llm.prewarm_cache(fm)
            spend.charge(u.usd, "brain-warm")
        except ProviderError as e:
            if e.usage is not None:
                spend.charge(e.usage.usd, "brain-warm")
        except Exception:  # noqa: BLE001
            pass

    d = Daemon(engine, voice, brain, spend, s.runtime_dir, hud, prewarm, recorder=recorder, warm_http=warm_http,
               tts=tts, settings=settings, turn_decider=turn_decider,
               chime=chime)
    stt.on_usage = d._stt_usage
    if tts is not None:
        tts.on_usage = d._tts_usage
    return d, (engine, transport, recorder)


def main(cfg: DaemonConfig) -> int:
    engine: Any = None
    transport: Any = None
    recorder: Any = None
    try:
        d, (engine, transport, recorder) = build(cfg)
        recorder.install_hooks(stderr=True)
        try:
            asyncio.run(d.run(cfg.start_unmuted))
        except AlreadyRunning as e:
            recorder.uninstall_hooks()
            print(f"popoff: {e}", file=sys.stderr, flush=True)
            return 1
    except BaseException as e:
        if not isinstance(e, (KeyboardInterrupt, SystemExit)):
            tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
            if recorder is not None and recorder.enabled:
                recorder.start()
                recorder.record_exception("daemon.main", e)
            print(tb, file=sys.stderr, flush=True)
            return 1
        raise
    finally:
        if engine is not None:
            with contextlib.suppress(Exception):
                engine.close()
        if transport is not None:
            with contextlib.suppress(Exception):
                transport.close()
        if recorder is not None:
            with contextlib.suppress(Exception):
                recorder.close()
    return 0

