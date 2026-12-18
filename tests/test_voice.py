"""Loudness gate, zero-send silence, stop-word interrupt, and the Gemini Live wire (fake WebSocket = the network)."""
from __future__ import annotations

import array
import asyncio
import base64
import json
import math

import pytest

from popoff.models.creds import Secret
from popoff.voice.audio import PcmSource
from popoff.voice.gate import FRAME_BYTES, RATE, GateConfig, LoudnessGate, rms_dbfs
from popoff.voice.pipeline import VoicePipeline, stop_word
from popoff.voice.stt import CHUNK_BYTES, GeminiLiveStt, Utterance


def tone(ms: int, dbfs: float, hz: float = 220.0) -> bytes:
    amp = 32767 * 10 ** (dbfs / 20) * math.sqrt(2)
    n = RATE * ms // 1000
    return array.array("h", (int(max(-32767, min(32767, amp * math.sin(2 * math.pi * hz * i / RATE))))
                             for i in range(n))).tobytes()


def quiet(ms: int) -> bytes:
    return tone(ms, -70.0, 50.0)  # room tone well under the -42 dBFS threshold


# ── gate ──

def test_rms_dbfs_levels() -> None:
    assert rms_dbfs(bytes(640)) == -120.0
    assert abs(rms_dbfs(tone(20, -20.0)) - -20.0) < 0.5


def test_silence_emits_nothing() -> None:
    g = LoudnessGate()
    assert g.push(quiet(5000)) == []
    assert not g.active


def test_onset_carries_preroll_and_offset_after_hangover() -> None:
    cfg = GateConfig(preroll_ms=400, hangover_ms=700, attack_frames=3)
    g = LoudnessGate(cfg)
    assert g.push(quiet(1000)) == []
    ev = g.push(tone(600, -20.0))
    assert ev[0][0] == "start"
    pre = ev[0][1]
    assert isinstance(pre, bytes) and len(pre) == 400 // 20 * FRAME_BYTES  # ring of 20 frames incl. the attack
    assert pre[:FRAME_BYTES] == quiet(1000)[-400 // 20 * FRAME_BYTES:][:FRAME_BYTES]  # leading room tone kept
    assert all(k == "audio" for k, _ in ev[1:])
    ev = g.push(quiet(680))
    assert not any(k == "end" for k, _ in ev)  # 680 ms < hangover
    ev = g.push(quiet(40))
    assert ev[-1] == ("end", "silence")
    assert g.push(quiet(2000)) == []


def test_single_click_does_not_open_gate() -> None:
    g = LoudnessGate(GateConfig(attack_frames=3))
    assert g.push(quiet(200) + tone(40, -10.0) + quiet(500)) == []  # 2 loud frames < attack


def test_max_utterance_forces_end() -> None:
    g = LoudnessGate(GateConfig(max_utterance_ms=1000))
    ev = g.push(tone(1500, -20.0))
    assert ("end", "max_len") in ev


# ── pipeline ──

class FakeStt:
    """Stand-in for the cloud STT socket (the network boundary): records exactly what would be sent."""

    name = "fake"

    def __init__(self) -> None:
        self.on_partial = None
        self.on_final = None
        self.begun = 0
        self.sent = bytearray()
        self.ended = 0
        self.aborted = 0
        self.closed = 0
        self.warmed = 0
        self.next_id = 0

    async def warm(self) -> None:
        self.warmed += 1

    def begin(self) -> int:
        self.begun += 1
        self.next_id += 1
        return self.next_id

    def send(self, pcm: bytes) -> None:
        self.sent += pcm

    def end(self) -> None:
        self.ended += 1

    def abort(self) -> None:
        self.aborted += 1

    async def close(self) -> None:
        self.closed += 1


async def _run_source(pcm: bytes) -> tuple[VoicePipeline, FakeStt]:
    stt = FakeStt()
    vp = VoicePipeline(PcmSource(pcm, speed=0), LoudnessGate(), stt)  # type: ignore[arg-type]
    await vp.unmute()
    assert vp._task is not None
    await vp._task
    return vp, stt


def test_listening_silence_sends_zero_bytes() -> None:
    vp, stt = asyncio.run(_run_source(quiet(8000)))
    assert vp.stats.frames_in == 400
    assert stt.begun == 0 and len(stt.sent) == 0 and vp.stats.frames_sent == 0


def test_speech_is_streamed_with_preroll_then_ended() -> None:
    vp, stt = asyncio.run(_run_source(quiet(1000) + tone(800, -25.0) + quiet(1500)))
    assert stt.begun == 1 and stt.ended == 1
    # pre-roll (400 ms) + speech + hangover; none of the 1.5 s trailing silence after the end
    secs = len(stt.sent) / (2 * RATE)
    hang = GateConfig().hangover_ms / 1000
    assert 0.8 + 0.4 - 0.1 <= secs <= 0.8 + 0.4 + hang + 0.05


def test_mute_closes_mic_and_socket() -> None:
    async def go() -> None:
        stt = FakeStt()
        src = PcmSource(quiet(200) + tone(5000, -20.0), speed=1.0)
        vp = VoicePipeline(src, LoudnessGate(), stt)  # type: ignore[arg-type]
        await vp.unmute()
        await asyncio.sleep(0.42)
        assert stt.begun == 1
        await vp.mute()
        n = len(stt.sent)
        assert not src.running and stt.aborted == 1 and stt.closed == 1 and not vp.listening
        await asyncio.sleep(0.2)
        assert len(stt.sent) == n  # nothing captured or sent after mute
    asyncio.run(go())


@pytest.mark.parametrize("text,word", [("stop", "stop"), ("Stop!", "stop"), ("wait wait", "wait"),
                                       ("no, cancel that", "cancel"), ("pause it", "pause"), ("oh stop", "stop"),
                                       ("stop the music in Spotify", None), ("wait for the page to load", None),
                                       ("click stop", None), ("", None)])
def test_stop_word(text: str, word: str | None) -> None:
    assert stop_word(text) == word


def test_stop_word_interrupts_on_partial_and_final_is_swallowed() -> None:
    stt = FakeStt()
    got: list[str] = []
    vp = VoicePipeline(PcmSource(b""), LoudnessGate(), stt,  # type: ignore[arg-type]
                       on_final=lambda u: got.append("final:" + u.text),
                       on_interrupt=lambda w, u: got.append("interrupt:" + w))
    u = Utterance(7)
    u.interim = "stop"
    stt.on_partial(u)  # type: ignore[misc]
    assert got == ["interrupt:stop"]  # fired on the live partial, before any end-of-speech
    u.finals, u.interim = ["Stop."], ""
    stt.on_final(u)  # type: ignore[misc]
    assert got == ["interrupt:stop"]
    assert vp.stats.interrupts == 1
    u2 = Utterance(8)
    u2.finals = ["click the reply button"]
    stt.on_final(u2)  # type: ignore[misc]
    assert got[-1] == "final:click the reply button"


# ── Gemini Live wire ──

class Keys:
    def get(self, provider: str) -> Secret | None:
        return Secret("test-google-key-123456", "test") if provider == "google" else None


class FakeWS:
    """A Live API socket. ``script(ws, msg)`` reacts to each client message like the server would."""

    def __init__(self, script) -> None:  # noqa: ANN001
        self.script = script
        self.sent: list[dict] = []
        self.q: asyncio.Queue = asyncio.Queue()

    async def send(self, raw: str) -> None:
        m = json.loads(raw)
        self.sent.append(m)
        await self.script(self, m)

    def push(self, m: dict | None) -> None:
        self.q.put_nowait(m)

    def __aiter__(self):  # noqa: ANN204
        return self

    async def __anext__(self) -> str:
        m = await self.q.get()
        if m is None:
            raise StopAsyncIteration
        return json.dumps(m)

    async def close(self) -> None:
        self.q.put_nowait(None)


def normal_server(final_key: str = "generationComplete"):  # noqa: ANN201
    async def script(ws: FakeWS, m: dict) -> None:
        if "setup" in m:
            ws.push({"setupComplete": {}})
        ri = m.get("realtimeInput") or {}
        if "activityStart" in ri:
            ws.push({"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "1.0s"}})
        if "audio" in ri:
            ws.push({"serverContent": {"interimInputTranscription": {"text": "switch to"}}})
        if "activityEnd" in ri:
            ws.push({"serverContent": {"inputTranscription": {"text": "switch to Discord"}}})
            ws.push({"serverContent": {final_key: True}})
            ws.push({"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "3.0s"}})
    return script


async def _utter(stt: GeminiLiveStt, pcm: bytes) -> None:
    stt.begin()
    stt.send(pcm)
    stt.end()


@pytest.mark.parametrize("final_key", ["generationComplete", "turnComplete"])
def test_stt_wire_and_pricing(final_key: str) -> None:
    async def go() -> None:
        sockets: list[FakeWS] = []

        async def connect(url: str, headers: dict) -> FakeWS:
            assert headers == {"x-goog-api-key": "test-google-key-123456"}
            sockets.append(FakeWS(normal_server(final_key)))
            return sockets[-1]

        stt = GeminiLiveStt(Keys(), connect=connect)  # type: ignore[arg-type]
        partials: list[str] = []
        finals: list[Utterance] = []
        stt.on_partial = lambda u: partials.append(u.text)
        stt.on_final = finals.append
        await asyncio.sleep(0.05)
        assert sockets == []  # nothing opened before speech: idle = zero packets
        await _utter(stt, tone(450, -20.0))
        for _ in range(100):
            if finals:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert len(sockets) == 1
        sent = sockets[0].sent
        setup = sent[0]["setup"]
        assert setup["model"] == "models/gemini-transcribe-live-1"
        assert setup["realtimeInputConfig"]["automaticActivityDetection"]["disabled"] is True
        assert "Hyprland" in setup["inputAudioTranscription"]["customVocabulary"]
        assert "activityStart" in sent[1]["realtimeInput"]
        audio = [base64.b64decode(m["realtimeInput"]["audio"]["data"]) for m in sent if "audio" in m.get("realtimeInput", {})]
        assert all(len(a) <= CHUNK_BYTES for a in audio) and sum(map(len, audio)) == len(tone(450, -20.0))
        assert "activityEnd" in sent[-1]["realtimeInput"]
        assert partials and partials[0] == "switch to"
        assert [u.text for u in finals] == ["switch to Discord"]
        assert finals[0].server_seconds == pytest.approx(2.0)
        assert stt.total_usd == pytest.approx(2.0 / 60 * 0.0064)
        await stt.close()
    asyncio.run(go())


def test_stt_reconnects_and_replays_dropped_utterance() -> None:
    async def go() -> None:
        sockets: list[FakeWS] = []

        async def dying(ws: FakeWS, m: dict) -> None:
            if "setup" in m:
                ws.push({"setupComplete": {}})
            if "audio" in (m.get("realtimeInput") or {}) and len(ws.sent) >= 3:
                ws.push(None)  # the connection drops mid-utterance

        async def connect(url: str, headers: dict) -> FakeWS:
            sockets.append(FakeWS(dying if not sockets else normal_server()))
            return sockets[-1]

        stt = GeminiLiveStt(Keys(), connect=connect)  # type: ignore[arg-type]
        finals: list[Utterance] = []
        stt.on_final = finals.append
        stt.begin()
        pcm = tone(600, -20.0)
        for i in range(0, len(pcm), CHUNK_BYTES):
            stt.send(pcm[i:i + CHUNK_BYTES])
            await asyncio.sleep(0.01)
        stt.end()
        for _ in range(200):
            if finals:
                break
            await asyncio.sleep(0.01)
        assert len(sockets) == 2
        replayed = [base64.b64decode(m["realtimeInput"]["audio"]["data"]) for m in sockets[1].sent
                    if "audio" in m.get("realtimeInput", {})]
        assert b"".join(replayed) == pcm  # the whole utterance went again on the fresh socket
        assert [u.text for u in finals] == ["switch to Discord"] and not finals[0].error
        await stt.close()
    asyncio.run(go())


def test_stt_replay_with_audio_queued_behind_the_drop_sends_each_byte_once() -> None:
    async def go() -> None:
        sockets: list[FakeWS] = []

        async def dying(ws: FakeWS, m: dict) -> None:
            if "setup" in m:
                ws.push({"setupComplete": {}})
            if "audio" in (m.get("realtimeInput") or {}) and len(ws.sent) >= 3:
                ws.push(None)
                await asyncio.sleep(0.01)  # the reader sees the drop while later audio is still queued

        async def connect(url: str, headers: dict) -> FakeWS:
            sockets.append(FakeWS(dying if not sockets else normal_server()))
            return sockets[-1]

        stt = GeminiLiveStt(Keys(), connect=connect)  # type: ignore[arg-type]
        finals: list[Utterance] = []
        stt.on_final = finals.append
        stt.begin()
        pcm = tone(600, -20.0)
        for i in range(0, len(pcm), CHUNK_BYTES):  # all queued at once: the drop lands with audio still queued
            stt.send(pcm[i:i + CHUNK_BYTES])
        stt.end()
        for _ in range(200):
            if finals:
                break
            await asyncio.sleep(0.01)
        assert len(sockets) == 2
        ri = [m["realtimeInput"] for m in sockets[1].sent if "realtimeInput" in m]
        assert sum("activityStart" in r for r in ri) == 1 and sum("activityEnd" in r for r in ri) == 1
        assert b"".join(base64.b64decode(r["audio"]["data"]) for r in ri if "audio" in r) == pcm
        assert [u.text for u in finals] == ["switch to Discord"]
        await stt.close()
    asyncio.run(go())


def test_stt_close_during_handshake_leaves_no_socket_or_reader() -> None:
    async def go() -> None:
        sockets: list[FakeWS] = []

        async def silent(ws: FakeWS, m: dict) -> None:  # never answers setupComplete
            return None

        async def connect(url: str, headers: dict) -> FakeWS:
            sockets.append(FakeWS(silent))
            return sockets[-1]

        stt = GeminiLiveStt(Keys(), connect=connect)  # type: ignore[arg-type]
        before = {t for t in asyncio.all_tasks()}
        await stt.warm()
        await asyncio.sleep(0.05)
        assert len(sockets) == 1
        await stt.close()
        await asyncio.sleep(0.02)
        leaked = [t for t in asyncio.all_tasks() - before if t is not asyncio.current_task() and not t.done()]
        assert leaked == [] and sockets[0].q.get_nowait() is None  # reader gone, socket closed
    asyncio.run(go())


@pytest.mark.parametrize("active", [False, True])
def test_command_starting_with_a_stop_word_still_reaches_the_brain(active: bool) -> None:
    stt = FakeStt()
    got: list[str] = []
    VoicePipeline(PcmSource(b""), LoudnessGate(), stt,  # type: ignore[arg-type]
                  on_final=lambda u: got.append("final:" + u.text),
                  on_interrupt=lambda w, u: got.append("interrupt:" + w), is_active=lambda: active)
    u = Utterance(3)
    u.interim = "stop"  # the first partial of "stop the music in Spotify"
    stt.on_partial(u)  # type: ignore[misc]
    u.finals, u.interim = ["stop the music in Spotify"], ""
    stt.on_final(u)  # type: ignore[misc]
    # idle: "stop" is just the start of a command; busy: it interrupts at once, and the command still runs
    assert got == (["interrupt:stop"] if active else []) + ["final:stop the music in Spotify"]
