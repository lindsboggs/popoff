"""Pure-math loudness gate (no ML): RMS dBFS per 20 ms frame, a rolling pre-roll ring buffer and an end-of-speech
silence window. Idle silence produces *no* events at all, so nothing is sent to the cloud and it costs $0.

Events (in order, per utterance): ``("start", preroll_pcm)`` -> ``("audio", pcm)``* -> ``("end", reason)``.

* **Onset:** ``attack_frames`` consecutive frames above ``threshold_db`` (default 7 x 20 ms = 140 ms), so a single
  click, keyboard clack, or short post-PipeWire-NS ambient burst never opens an utterance. The pre-roll
  (``preroll_ms`` of audio *before* the onset, which includes the attack frames) goes out with ``start`` so the first
  syllable is never clipped — and since it is the room tone before the word, it is also the leading quiet that Gemini
  Live needs (it drops turns whose speech starts at sample 0).
* **Offset:** ``hangover_ms`` of continuous sub-threshold frames ends the utterance (``end`` reason ``silence``);
  ``max_utterance_ms`` forces an end (reason ``max_len``) so a stuck-open gate can never stream forever.
* **Adaptive floor (default on):** the effective onset is
  ``max(threshold_db, min(noise_floor + margin_db, max_threshold_db))``. The floor is a dB EMA over *every* idle
  (gate-closed) frame — including ones above the onset, so ambient noise that creeps over a fixed threshold is
  learned instead of re-opening the gate forever. It is seeded once, from the running *minimum* of the first
  ``seed_frames`` idle frames (a steady hum seeds at its level; speech has gaps and seeds below its own level), so
  it converges on real room tone in 0.5 s instead of sitting at a placeholder. ``reset()`` (mute / unmute) keeps the
  learned floor: after it a loud attack frame only nudges the slow EMA, never overwrites the floor. ``max_threshold_db`` keeps normal speech opening the
  gate even in a loud room; a ``max_len`` utterance (30 s) only raises the floor when it is genuinely stationary
  low-level ambient noise (narrow p90-p10 percentile spread, negligible quiet dips, median below ``max_threshold_db``),
  so both occasional transient clicks over a steady hum and 30 s+ continuous speech are handled cleanly without
  poisoning ``noise_floor``. Live 2026-12-15: a static -48 onset churned STT sockets on -46..-47 dBFS room bursts while
  speech onsets were -34..-40 dBFS.
"""
from __future__ import annotations

import array
import math
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

RATE = 16000
FRAME_MS = 20
FRAME_BYTES = RATE * 2 * FRAME_MS // 1000  # 640: 20 ms of 16 kHz s16le mono

GateEvent = tuple[Literal["start", "audio", "end"], bytes | str]


def rms_dbfs(pcm: bytes) -> float:
    """RMS level of s16le PCM in dBFS (full-scale sine ~ -3 dBFS, digital silence -> -120)."""
    n = len(pcm) // 2
    if n == 0:
        return -120.0
    a = array.array("h")
    a.frombytes(pcm[: n * 2])
    if sys.byteorder != "little":
        a.byteswap()
    ms = sum(s * s for s in a) / n
    if ms <= 0:
        return -120.0
    return 10 * math.log10(ms / (32768.0 * 32768.0))


@dataclass
class GateConfig:
    # -48 dBFS: 9+ dB over a typical quiet-room floor (USB audio interface: p50 -64.1, max -57.6 dBFS),
    # yet quiet speech (~-40 dBFS) keeps the gate open; at -42 it truncated / split such sentences
    threshold_db: float = -48.0
    # 7 x 20 ms = 140 ms sustained voiced frames (covered by the 400 ms pre-roll so quiet speech is never clipped,
    # while short post-PipeWire-NS ambient bursts no longer churn empty STT sessions).
    attack_frames: int = 7
    preroll_ms: int = 400
    # end-of-speech silence: a natural clause pause (~600-760 ms breath) must not split one command into
    # two turns; 550 ms did. 700 ms keeps finals snappy.
    hangover_ms: int = 700
    max_utterance_ms: int = 30_000
    adaptive: bool = True
    margin_db: float = 12.0
    # the adaptive onset never rises above this: normal speech (-34 dBFS onsets live) always opens the gate
    max_threshold_db: float = -38.0
    floor_alpha: float = 0.02  # steady-state EMA weight per idle frame (~1 s time constant at 20 ms frames)
    seed_frames: int = 25  # first idle frames ever seen: the floor is their running minimum (0.5 s)


class LoudnessGate:
    # A 30 s max_len segment is only treated as stationary ambient noise (like a fan/AC hum that rose over the onset)
    # when its robust 10th-to-90th percentile spread and sub-threshold dip fraction stay below these bounds AND its
    # median level (p50) is below max_threshold_db. Using percentiles (p10/p50/p90) instead of min/max makes ambient
    # learning immune to occasional transient clicks/knocks while still rejecting continuous modulated speech.
    _AMBIENT_MAX_P90_P10_DB = 6.0
    _AMBIENT_MAX_QUIET_FRAC = 0.05

    def __init__(self, cfg: GateConfig | None = None, frame_ms: int = FRAME_MS,
                 threshold_boost_fn: Callable[[], float] | None = None) -> None:
        self.cfg = cfg or GateConfig()
        self.frame_ms = frame_ms
        self.threshold_boost_fn = threshold_boost_fn  # P5.4: optional dynamic dB boost (e.g. while TTS plays)
        self._ring: deque[bytes] = deque(maxlen=max(1, self.cfg.preroll_ms // frame_ms))
        self._pending_floor_dbs: list[float] = []
        self._loud_run = 0
        self._quiet_run = 0
        self._utt_frames = 0
        self.active = False
        self.noise_floor = -70.0
        self._floor_n = 0  # idle frames folded into the floor so far (the first ``seed_frames`` seed it)
        self.last_db = -120.0
        self._partial = b""
        self._utt_onset_db = -120.0
        self._utt_peak_db = -120.0
        self._utt_dbs: list[float] = []
        self._utt_quiet_frames = 0
        self._utt_energy_sum = 0.0
        self._utt_energy_n = 0
        self.last_voiced_at: float | None = None
        self.last_onset: dict[str, Any] = {}
        self.last_summary: dict[str, Any] = {}

    def _boost_db(self) -> float:
        if self.threshold_boost_fn is None:
            return 0.0
        try:
            boost = float(self.threshold_boost_fn())
        except Exception:  # noqa: BLE001
            return 0.0
        return boost if boost > 0.0 else 0.0

    @property
    def quiet_ms(self) -> float:
        """Current trailing silence duration (ms) inside an active utterance (0 while speech energy is present)."""
        return float(self._quiet_run * self.frame_ms) if self.active else 0.0

    @property
    def threshold(self) -> float:
        base = self.cfg.threshold_db
        if self.cfg.adaptive:
            base = max(base, min(self.noise_floor + self.cfg.margin_db, self.cfg.max_threshold_db))
        return base + self._boost_db()

    def _track_floor(self, db: float) -> None:
        # Frozen while the TTS threshold boost is active so speaker bleed never drags the room floor up and deafens
        # quiet user speech afterwards.
        if not self.cfg.adaptive or self._boost_db() > 0.0:
            return
        db = max(-90.0, min(db, self.cfg.max_threshold_db))
        if self._floor_n < self.cfg.seed_frames:
            self.noise_floor = db if self._floor_n == 0 else min(self.noise_floor, db)
        else:
            self.noise_floor += self.cfg.floor_alpha * (db - self.noise_floor)
        self._floor_n += 1

    def reset(self) -> None:
        """Drop all state (mute / unmute). No ``end`` is emitted: the caller aborts any open utterance. The learned
        noise floor is kept (re-seeding here would let the first word after unmute become the "floor")."""
        self._ring.clear()
        self._pending_floor_dbs.clear()
        self._loud_run = self._quiet_run = self._utt_frames = 0
        self.active = False
        self._partial = b""
        self._utt_onset_db = self._utt_peak_db = -120.0
        self._utt_dbs.clear()
        self._utt_quiet_frames = 0
        self._utt_energy_sum = 0.0
        self._utt_energy_n = 0
        self.last_voiced_at = None

    def push(self, pcm: bytes) -> list[GateEvent]:
        """Feed any amount of PCM; it is cut into whole frames (a remainder waits for the next push)."""
        data = self._partial + pcm
        fb = RATE * 2 * self.frame_ms // 1000
        n = len(data) // fb
        self._partial = data[n * fb:]
        out: list[GateEvent] = []
        for i in range(n):
            out.extend(self._frame(data[i * fb:(i + 1) * fb]))
        return out

    def _frame(self, f: bytes) -> list[GateEvent]:
        db = rms_dbfs(f)
        self.last_db = db
        loud = db >= self.threshold
        if not self.active:
            self._ring.append(f)
            if loud:
                self._loud_run += 1
                if self._floor_n < self.cfg.seed_frames:
                    self._track_floor(db)  # still seeding initial room floor (first 0.5 s)
                else:
                    # Defer folding candidate-attack frames into the noise floor until we know whether this burst
                    # fails to open (ambient noise -> fold in) or opens the gate (real speech onset -> discard),
                    # so soft speech near threshold cannot raise the adaptive threshold over itself mid-attack.
                    self._pending_floor_dbs.append(db)
            else:
                self._loud_run = 0
                if self._pending_floor_dbs:
                    for pdb in self._pending_floor_dbs:
                        self._track_floor(pdb)
                    self._pending_floor_dbs.clear()
                self._track_floor(db)
            if self._loud_run >= self.cfg.attack_frames:
                self.active = True
                self._quiet_run = 0
                self.last_voiced_at = time.monotonic()
                self._utt_frames = len(self._ring)
                self._utt_onset_db = db
                self._utt_peak_db = db
                self._utt_dbs = [db]
                self._utt_quiet_frames = 0
                self._utt_energy_sum = 10 ** (max(db, -120.0) / 10.0)
                self._utt_energy_n = 1
                self.last_onset = {
                    "onset_db": round(db, 1),
                    "threshold_db": round(self.threshold, 1),
                    "noise_floor_db": round(self.noise_floor, 1),
                    "preroll_ms": len(self._ring) * self.frame_ms,
                }
                pre = b"".join(self._ring)
                self._ring.clear()
                self._pending_floor_dbs.clear()
                self._loud_run = 0
                return [("start", pre)]
            return []
        self._utt_frames += 1
        if db > self._utt_peak_db:
            self._utt_peak_db = db
        self._utt_dbs.append(db)
        self._utt_energy_sum += 10 ** (max(db, -120.0) / 10.0)
        self._utt_energy_n += 1
        if loud:
            self._quiet_run = 0
            self.last_voiced_at = time.monotonic()
        else:
            self._quiet_run += 1
            self._utt_quiet_frames += 1
        out: list[GateEvent] = [("audio", f)]
        if self._quiet_run * self.frame_ms >= self.cfg.hangover_ms:
            self._record_summary("silence")
            out.append(("end", "silence"))
            self._end()
        elif self._utt_frames * self.frame_ms >= self.cfg.max_utterance_ms:
            self._record_summary("max_len")
            out.append(("end", "max_len"))
            if self.cfg.adaptive and self._boost_db() <= 0.0 and self._utt_dbs:
                # Only learn a 30 s max_len segment as ambient noise when it is genuinely stationary low-level hum
                # (like a fan that rose over the onset, even with occasional brief keyboard clicks or knocks).
                # Modulated continuous speech or loud speech (median >= max_threshold_db) never poisons noise_floor.
                s_dbs = sorted(self._utt_dbs)
                n = len(s_dbs)
                p10 = s_dbs[int(0.10 * (n - 1))]
                p50 = s_dbs[int(0.50 * (n - 1))]
                p90 = s_dbs[int(0.90 * (n - 1))]
                quiet_frac = self._utt_quiet_frames / n
                if (p50 < self.cfg.max_threshold_db
                        and (p90 - p10) < self._AMBIENT_MAX_P90_P10_DB
                        and quiet_frac < self._AMBIENT_MAX_QUIET_FRAC):
                    self.noise_floor = max(self.noise_floor, p50)
            self._end()
        return out

    def _record_summary(self, reason: str) -> None:
        mean_e = self._utt_energy_sum / max(1, self._utt_energy_n)
        rms_db = 10.0 * math.log10(mean_e) if mean_e > 1e-12 else -120.0
        self.last_summary = {
            "reason": reason,
            "duration_ms": self._utt_frames * self.frame_ms,
            "onset_db": round(self._utt_onset_db, 1),
            "rms_db": round(rms_db, 1),
            "peak_db": round(self._utt_peak_db, 1),
            "frames": self._utt_frames,
            "last_voiced_at": self.last_voiced_at,
        }

    def _end(self) -> None:
        self.active = False
        self._quiet_run = self._loud_run = self._utt_frames = 0
        self._utt_onset_db = self._utt_peak_db = -120.0
        self._utt_dbs.clear()
        self._utt_quiet_frames = 0
        self._utt_energy_sum = 0.0
        self._utt_energy_n = 0
        self.last_voiced_at = None
