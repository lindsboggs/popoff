"""Tests for scoped OS-level PipeWire noise suppression + echo cancellation (pw_filter, MicCapture, doctor)."""
from __future__ import annotations

import array
import asyncio
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from popoff.core.session import Session
from popoff.core.types import Client, GPoint, GRect, Monitor
from popoff.doctor import run_doctor
from popoff.models.creds import Secret
from popoff.voice.audio import MicCapture, MicDiedError
from popoff.voice.gate import FRAME_BYTES, RATE, rms_dbfs
from popoff.voice.pw_filter import (
    ECHO_CANCEL_MODULE_NAME,
    TEMP_DIR_PREFIX,
    WEBRTC_AEC_REL_PATH,
    PipeWireAudioFilter,
    PipeWireFilterError,
    PipeWireFilterSupport,
    parse_audio_filter_mode,
    pipewire_socket_path,
    probe_pipewire_filter_support,
    render_echo_cancel_config,
    sweep_stale_filter_dirs,
)


# ── 1. Config rendering & mode/support probes ──

def test_render_echo_cancel_config_defaults_and_escaping() -> None:
    cfg = render_echo_cancel_config(
        source_name="popoff-aec-src-1",
        capture_name="popoff-aec-cap-1",
        monitor_name="popoff-aec-mon-1",
    )
    assert "libpipewire-module-echo-cancel" in cfg
    assert "library.name = aec/libspa-aec-webrtc" in cfg
    assert "monitor.mode = true" in cfg
    assert "audio.rate = 16000" in cfg
    assert "audio.channels = 1" in cfg
    assert "audio.position = [ MONO ]" in cfg
    assert "node.latency = 320/16000" in cfg
    # WebRTC DSP defaults: HPF + NS + AEC on; AGC off so room noise isn't pumped into LoudnessGate
    assert "webrtc.high_pass_filter = true" in cfg
    assert "webrtc.noise_suppression = true" in cfg
    assert "webrtc.gain_control = false" in cfg
    assert "webrtc.voice_detection = false" in cfg
    assert "webrtc.transient_suppression = false" in cfg
    # Scoped internal source: never promoted as system default source
    assert 'media.class = "Audio/Source/Internal"' in cfg
    assert "priority.session = 0" in cfg
    assert "node.virtual = true" in cfg
    assert "target.object" not in cfg

    cfg_target = render_echo_cancel_config(
        source_name="popoff-aec-src-2",
        capture_name="popoff-aec-cap-2",
        monitor_name="popoff-aec-mon-2",
        capture_target='alsa_input.usb-"Audio" Interface',
    )
    assert 'target.object = "alsa_input.usb-\\"Audio\\" Interface"' in cfg_target


def test_parse_audio_filter_mode_env_and_overrides() -> None:
    assert parse_audio_filter_mode({}) == "auto"
    assert parse_audio_filter_mode({"POPOFF_AUDIO_FILTER": "auto"}) == "auto"
    assert parse_audio_filter_mode({"POPOFF_AUDIO_FILTER": "webrtc"}) == "auto"
    for val in ("off", "OFF", "0", "false", "raw", "none", "disabled"):
        assert parse_audio_filter_mode({"POPOFF_AUDIO_FILTER": val}) == "off"
    assert parse_audio_filter_mode({"POPOFF_AUDIO_FILTER": "off"}, override=True) == "auto"
    assert parse_audio_filter_mode({"POPOFF_AUDIO_FILTER": "auto"}, override=False) == "off"
    assert parse_audio_filter_mode({}, override="off") == "off"


def test_probe_pipewire_filter_support_available_and_missing(tmp_path: Path) -> None:
    mod_dir = tmp_path / "pw-mods"
    spa_dir = tmp_path / "spa"
    mod_dir.mkdir()
    (spa_dir / "aec").mkdir(parents=True)
    mod_file = mod_dir / ECHO_CANCEL_MODULE_NAME
    webrtc_file = spa_dir / WEBRTC_AEC_REL_PATH
    mod_file.write_bytes(b"")
    webrtc_file.write_bytes(b"")

    ok = probe_pipewire_filter_support(
        {},
        which_fn=lambda name: f"/usr/bin/{name}",
        module_dirs=(mod_dir,),
        spa_dirs=(spa_dir,),
    )
    assert ok.available is True
    assert ok.echo_cancel_module == mod_file
    assert ok.webrtc_plugin == webrtc_file
    assert "ready" in ok.reason

    # Missing module -> unavailable with clear reason
    mod_file.unlink()
    missing_mod = probe_pipewire_filter_support(
        {},
        which_fn=lambda name: f"/usr/bin/{name}",
        module_dirs=(mod_dir,),
        spa_dirs=(spa_dir,),
    )
    assert missing_mod.available is False
    assert ECHO_CANCEL_MODULE_NAME in missing_mod.reason

    # Missing pipewire binary -> unavailable
    mod_file.write_bytes(b"")
    missing_bin = probe_pipewire_filter_support(
        {},
        which_fn=lambda name: None if name == "pipewire" else f"/usr/bin/{name}",
        module_dirs=(mod_dir,),
        spa_dirs=(spa_dir,),
    )
    assert missing_bin.available is False
    assert "pipewire" in missing_bin.reason


def test_pipewire_socket_path_requires_explicit_runtime_dir(tmp_path: Path) -> None:
    assert pipewire_socket_path({"PATH": "/usr/bin"}) is None
    assert pipewire_socket_path({"XDG_RUNTIME_DIR": str(tmp_path)}) is None
    sock = tmp_path / "pipewire-0"
    sock.write_text("", encoding="utf-8")
    assert pipewire_socket_path({"XDG_RUNTIME_DIR": str(tmp_path)}) == sock
    alt = tmp_path / "custom-pw"
    alt.write_text("", encoding="utf-8")
    assert pipewire_socket_path({"PIPEWIRE_RUNTIME_DIR": str(tmp_path), "PIPEWIRE_REMOTE": "custom-pw"}) == alt


# ── 2. PipeWireAudioFilter lifecycle (mocked process, zero host PipeWire contact) ──

def test_pipewire_audio_filter_lifecycle_and_clean_teardown(tmp_path: Path) -> None:
    # Fake pipewire binary: a tiny script that validates `-c <conf>` exists and sleeps until SIGTERM.
    fake_pw = tmp_path / "fake-pipewire"
    fake_pw.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, signal, sys, time\n"
        "assert sys.argv[1] == '-c' and pathlib.Path(sys.argv[2]).is_file()\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "while True:\n"
        "    time.sleep(0.1)\n",
        encoding="utf-8",
    )
    fake_pw.chmod(0o755)

    async def go() -> None:
        checks: list[str] = []

        async def ready_on_second(source_name: str) -> bool:
            checks.append(source_name)
            return len(checks) >= 2

        flt = PipeWireAudioFilter(
            {"PATH": os.environ.get("PATH", "/usr/bin"), "XDG_RUNTIME_DIR": str(tmp_path)},
            pipewire_bin=str(fake_pw),
            ready_timeout_s=1.0,
            ready_check=ready_on_second,
        )
        src_name = await flt.start()
        assert src_name == flt.source_name
        assert flt.running is True
        assert flt.temp_dir is not None and flt.temp_dir.is_dir()
        assert flt.config_path is not None and flt.config_path.is_file()
        assert len(checks) == 2
        pid = flt.proc.pid  # type: ignore[union-attr]
        td = flt.temp_dir

        await flt.stop()
        assert flt.running is False
        assert not td.exists()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        # Idempotent second stop
        await flt.stop()

    asyncio.run(go())


def test_pipewire_audio_filter_early_exit_and_timeout_cleanup(tmp_path: Path) -> None:
    dying_pw = tmp_path / "dying-pipewire"
    dying_pw.write_text(f"#!{sys.executable}\nimport sys; sys.exit(7)\n", encoding="utf-8")
    dying_pw.chmod(0o755)

    hanging_pw = tmp_path / "hanging-pipewire"
    hanging_pw.write_text(f"#!{sys.executable}\nimport time\nwhile True: time.sleep(0.1)\n", encoding="utf-8")
    hanging_pw.chmod(0o755)

    async def go() -> None:
        # 1) Early exit -> raises PipeWireFilterError and deletes temp dir
        flt1 = PipeWireAudioFilter(
            {"PATH": os.environ.get("PATH", "/usr/bin")},
            pipewire_bin=str(dying_pw),
            ready_timeout_s=0.5,
            ready_check=lambda _: False,
        )
        with pytest.raises(PipeWireFilterError, match="exited early"):
            await flt1.start()
        assert flt1.running is False
        assert flt1.temp_dir is None

        # 2) Ready timeout -> kills hung child and deletes temp dir
        flt2 = PipeWireAudioFilter(
            {"PATH": os.environ.get("PATH", "/usr/bin")},
            pipewire_bin=str(hanging_pw),
            ready_timeout_s=0.08,
            ready_check=lambda _: False,
        )
        with pytest.raises(PipeWireFilterError, match="Timed out"):
            await flt2.start()
        assert flt2.running is False
        assert flt2.temp_dir is None

    asyncio.run(go())


# ── 3. MicCapture integration & graceful fallback ──

class _FakeFilter:
    def __init__(
        self,
        env: dict[str, str],
        *,
        capture_target: str | None = None,
        source_name: str = "popoff-aec-src-fake",
        fail_start: bool = False,
        **_kwargs: Any,
    ) -> None:
        self.env = env
        self.capture_target = capture_target
        self.source_name = source_name
        self.fail_start = fail_start
        self.starts = 0
        self.stops = 0
        self.running = False

    async def start(self) -> str:
        self.starts += 1
        if self.fail_start:
            raise PipeWireFilterError("boom: echo-cancel failed")
        self.running = True
        return self.source_name

    async def stop(self) -> None:
        self.stops += 1
        self.running = False


def _make_fake_pw_record(bin_dir: Path, log_path: Path, *, frames_to_emit: int = 2, exit_code: int = 0) -> None:
    script = bin_dir / "pw-record"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"pathlib.Path({str(log_path)!r}).write_text(json.dumps(sys.argv), encoding='utf-8')\n"
        f"for _ in range({frames_to_emit}):\n"
        f"    sys.stdout.buffer.write(b'\\x01\\x00' * {FRAME_BYTES // 2})\n"
        "    sys.stdout.buffer.flush()\n"
        f"sys.exit({exit_code})\n",
        encoding="utf-8",
    )
    script.chmod(0o755)


def test_mic_capture_uses_scoped_filter_and_cleans_up(tmp_path: Path) -> None:
    (tmp_path / "pipewire-0").write_text("", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_log = tmp_path / "pw-record-argv.json"
    _make_fake_pw_record(bin_dir, argv_log, frames_to_emit=3, exit_code=0)

    created: list[_FakeFilter] = []
    ok_support = PipeWireFilterSupport(True, "/usr/bin/pipewire", "/usr/bin/pw-dump", Path("/m.so"), Path("/w.so"), "ok")

    def factory(env: dict[str, str], **kw: Any) -> _FakeFilter:
        f = _FakeFilter(env, source_name="popoff-aec-src-unit", **kw)
        created.append(f)
        return f

    async def go() -> None:
        env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin')}", "XDG_RUNTIME_DIR": str(tmp_path)}
        mc = MicCapture(
            env=env,
            target="my-usb-mic",
            filter_factory=factory,  # type: ignore[arg-type]
            support_probe=lambda _e: ok_support,
        )
        await mc.start()
        assert mc.filter_active is True
        assert len(created) == 1
        assert created[0].capture_target == "my-usb-mic"
        assert "--target" in mc.argv() and "popoff-aec-src-unit" in mc.argv()
        assert any("node.dont-fallback = true" in a for a in mc.argv())

        # Read 2 frames cleanly, then stop()
        got: list[bytes] = []
        async for f in mc.frames():
            got.append(f)
            if len(got) == 2:
                await mc.stop()
                break
        assert len(got) == 2
        assert mc.filter_active is False
        assert created[0].stops >= 1 and not created[0].running

        recorded_argv = json.loads(argv_log.read_text(encoding="utf-8"))
        assert "--target" in recorded_argv
        assert recorded_argv[recorded_argv.index("--target") + 1] == "popoff-aec-src-unit"

    asyncio.run(go())


def test_mic_capture_fallbacks_off_missing_error_and_zero_frame_crash(tmp_path: Path) -> None:
    (tmp_path / "pipewire-0").write_text("", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_log = tmp_path / "pw-record-argv.json"
    _make_fake_pw_record(bin_dir, argv_log, frames_to_emit=1, exit_code=0)
    base_env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin')}", "XDG_RUNTIME_DIR": str(tmp_path)}
    ok_support = PipeWireFilterSupport(True, "/usr/bin/pipewire", "/usr/bin/pw-dump", Path("/m.so"), Path("/w.so"), "ok")
    no_support = PipeWireFilterSupport(False, None, None, None, None, "missing libpipewire-module-echo-cancel.so")

    async def go() -> None:
        # 1) POPOFF_AUDIO_FILTER=off -> never invokes filter factory, raw pw-record
        calls = 0

        def never_factory(env: dict[str, str], **kw: Any) -> _FakeFilter:
            nonlocal calls
            calls += 1
            return _FakeFilter(env, **kw)

        mc_off = MicCapture(
            env={**base_env, "POPOFF_AUDIO_FILTER": "off"},
            target="raw-mic",
            filter_factory=never_factory,  # type: ignore[arg-type]
            support_probe=lambda _e: ok_support,
        )
        await mc_off.start()
        assert calls == 0 and mc_off.filter_active is False
        assert "POPOFF_AUDIO_FILTER=off" in (mc_off.filter_fallback_reason or "")
        assert mc_off.proc is not None
        await mc_off.proc.wait()
        await mc_off.stop()
        recorded = json.loads(argv_log.read_text(encoding="utf-8"))
        assert recorded[recorded.index("--target") + 1] == "raw-mic"

        # 2) Missing module -> falls back cleanly to raw pw-record
        mc_miss = MicCapture(
            env=base_env,
            filter_factory=never_factory,  # type: ignore[arg-type]
            support_probe=lambda _e: no_support,
        )
        await mc_miss.start()
        assert calls == 0 and mc_miss.filter_active is False
        assert ECHO_CANCEL_MODULE_NAME in (mc_miss.filter_fallback_reason or "")
        await mc_miss.stop()

        # 3) Filter start raises PipeWireFilterError -> cleans up filter & falls back to raw pw-record
        failed_filters: list[_FakeFilter] = []

        def fail_factory(env: dict[str, str], **kw: Any) -> _FakeFilter:
            f = _FakeFilter(env, fail_start=True, **kw)
            failed_filters.append(f)
            return f

        mc_err = MicCapture(
            env=base_env,
            filter_factory=fail_factory,  # type: ignore[arg-type]
            support_probe=lambda _e: ok_support,
        )
        await mc_err.start()
        assert mc_err.filter_active is False
        assert len(failed_filters) == 1 and failed_filters[0].stops >= 1
        assert "boom" in (mc_err.filter_fallback_reason or "")
        await mc_err.stop()

        # 4) Filtered pw-record crashes with 0 frames -> tears down filter, raises MicDiedError,
        #    and retry automatically falls back to raw pw-record!
        _make_fake_pw_record(bin_dir, argv_log, frames_to_emit=0, exit_code=1)
        flts: list[_FakeFilter] = []
        mc_crash = MicCapture(
            env=base_env,
            filter_factory=lambda env, **kw: (flts.append(_FakeFilter(env, **kw)) or flts[-1]),  # type: ignore[arg-type,func-returns-value]
            support_probe=lambda _e: ok_support,
        )
        await mc_crash.start()
        assert mc_crash.filter_active is True and len(flts) == 1
        with pytest.raises(MicDiedError):
            async for _ in mc_crash.frames():
                pass
        # Filter was torn down on unexpected pw-record death
        assert flts[0].stops >= 1 and not flts[0].running
        # Retry falls back cleanly to raw mode without spawning another filter
        _make_fake_pw_record(bin_dir, argv_log, frames_to_emit=1, exit_code=0)
        await mc_crash.start()
        assert mc_crash.filter_active is False and len(flts) == 1
        await mc_crash.stop()

    asyncio.run(go())


def test_session_child_env_propagates_popoff_audio_filter_to_mic_capture(tmp_path: Path) -> None:
    """Regression: daemon.py passes Session.child_env() to MicCapture; POPOFF_AUDIO_FILTER=off must survive."""
    (tmp_path / "pipewire-0").write_text("", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_log = tmp_path / "pw-record-argv.json"
    _make_fake_pw_record(bin_dir, argv_log, frames_to_emit=1, exit_code=0)

    sess = Session(
        env={
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin')}",
            "XDG_RUNTIME_DIR": str(tmp_path),
            "POPOFF_AUDIO_FILTER": "off",
            "ANTHROPIC_API_KEY": "sk-ant-should-not-leak",
        },
        is_host=False,
    )
    child_env = sess.child_env()
    assert child_env.get("POPOFF_AUDIO_FILTER") == "off"
    assert "ANTHROPIC_API_KEY" not in child_env

    ok_support = PipeWireFilterSupport(True, "/usr/bin/pipewire", "/usr/bin/pw-dump", Path("/m.so"), Path("/w.so"), "ok")
    filter_calls = 0

    def never_factory(env: dict[str, str], **kw: Any) -> _FakeFilter:
        nonlocal filter_calls
        filter_calls += 1
        return _FakeFilter(env, **kw)

    async def go() -> None:
        mc = MicCapture(
            env=child_env,
            target="raw-session-mic",
            filter_factory=never_factory,  # type: ignore[arg-type]
            support_probe=lambda _e: ok_support,
        )
        assert mc.filter_mode == "off"
        # POPOFF_AUDIO_FILTER is consumed by MicCapture and still kept out of scrubbed pw-record env
        assert "POPOFF_AUDIO_FILTER" not in mc.env
        await mc.start()
        assert filter_calls == 0
        assert mc.filter_active is False
        assert "POPOFF_AUDIO_FILTER=off" in (mc.filter_fallback_reason or "")
        assert mc.proc is not None
        await mc.proc.wait()
        await mc.stop()
        recorded = json.loads(argv_log.read_text(encoding="utf-8"))
        assert recorded[recorded.index("--target") + 1] == "raw-session-mic"

    asyncio.run(go())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux-only")
def test_sigkill_parent_terminates_filter_child_and_sweeps_stale_temp_dir(tmp_path: Path) -> None:
    """Regression: hard SIGKILL of parent must not orphan the filter child; next start sweeps dead-PID temp dirs."""
    import signal as _signal

    temp_root = tmp_path / "filter-tmp"
    temp_root.mkdir()
    fake_pw = tmp_path / "fake-pipewire"
    fake_pw.write_text(
        f"#!{sys.executable}\n"
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "while True:\n"
        "    time.sleep(0.1)\n",
        encoding="utf-8",
    )
    fake_pw.chmod(0o755)

    # Also create a live-PID dir owned by us to verify sweep never deletes active dirs
    live_dir = temp_root / f"{TEMP_DIR_PREFIX}{os.getpid()}-live1234"
    live_dir.mkdir()

    info_file = tmp_path / "child-info.json"
    host_script = tmp_path / "host_proc.py"
    host_script.write_text(
        "import asyncio, json, pathlib, sys\n"
        "from popoff.voice.pw_filter import PipeWireAudioFilter\n"
        "async def main():\n"
        "    flt = PipeWireAudioFilter(\n"
        "        {'PATH': sys.argv[1]},\n"
        "        pipewire_bin=sys.argv[2],\n"
        "        ready_check=lambda _: True,\n"
        "        temp_root=pathlib.Path(sys.argv[3]),\n"
        "    )\n"
        "    await flt.start()\n"
        "    pathlib.Path(sys.argv[4]).write_text(json.dumps({\n"
        "        'child_pid': flt.proc.pid,\n"
        "        'temp_dir': str(flt.temp_dir),\n"
        "    }))\n"
        "    await asyncio.sleep(60)\n"
        "asyncio.run(main())\n",
        encoding="utf-8",
    )

    src_root = str(Path(__file__).resolve().parents[1] / "src")
    proc_env = {**os.environ, "PYTHONPATH": src_root}
    parent = subprocess.Popen(
        [sys.executable, str(host_script), os.environ.get("PATH", "/usr/bin"), str(fake_pw), str(temp_root), str(info_file)],
        env=proc_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    child_pid: int | None = None
    try:
        for _ in range(100):
            if info_file.is_file():
                break
            if parent.poll() is not None:
                raise AssertionError(f"Host script exited early: {parent.stderr.read().decode(errors='replace')}")
            time.sleep(0.02)
        assert info_file.is_file(), "Host script did not write child info"
        info = json.loads(info_file.read_text(encoding="utf-8"))
        child_pid = int(info["child_pid"])
        stale_dir = Path(info["temp_dir"])
        assert stale_dir.is_dir()
        os.kill(child_pid, 0)  # confirm child is alive before parent SIGKILL

        # Hard-kill parent (atexit cannot run!)
        parent.send_signal(_signal.SIGKILL)
        parent.wait(timeout=2)

        # Child MUST exit promptly via PR_SET_PDEATHSIG
        dead = False
        for _ in range(75):
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                dead = True
                break
            time.sleep(0.02)
        assert dead, f"Filter child pid={child_pid} survived parent SIGKILL!"

        # Orphaned dead-PID temp dir exists right after SIGKILL, and next PipeWireAudioFilter.start() sweeps it
        # without touching live_dir!
        assert stale_dir.is_dir()

        async def restart_and_verify() -> None:
            flt2 = PipeWireAudioFilter(
                {"PATH": os.environ.get("PATH", "/usr/bin")},
                pipewire_bin=str(fake_pw),
                ready_check=lambda _: True,
                temp_root=temp_root,
            )
            await flt2.start()
            try:
                assert not stale_dir.exists(), "Stale dead-PID temp dir was not swept on startup"
                assert live_dir.is_dir(), "Live-PID temp dir must not be deleted"
            finally:
                await flt2.stop()

        asyncio.run(restart_and_verify())
        assert sweep_stale_filter_dirs(temp_root) == []
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=2)
        if child_pid is not None:
            try:
                os.kill(child_pid, _signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_mic_capture_cleans_up_filter_if_pw_record_missing(tmp_path: Path) -> None:
    (tmp_path / "pipewire-0").write_text("", encoding="utf-8")
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    ok_support = PipeWireFilterSupport(True, "/usr/bin/pipewire", "/usr/bin/pw-dump", Path("/m.so"), Path("/w.so"), "ok")
    created: list[_FakeFilter] = []

    async def go() -> None:
        mc = MicCapture(
            env={"PATH": str(empty_bin), "XDG_RUNTIME_DIR": str(tmp_path)},
            filter_factory=lambda env, **kw: (created.append(_FakeFilter(env, **kw)) or created[-1]),  # type: ignore[arg-type,func-returns-value]
            support_probe=lambda _e: ok_support,
        )
        with pytest.raises(FileNotFoundError):
            await mc.start()
        assert len(created) == 1 and created[0].stops >= 1 and not created[0].running
        assert mc.filter_active is False

    asyncio.run(go())


# ── 4. doctor.py reporting ──

def test_doctor_reports_pipewire_audio_filter_states(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg" / "popoff"
    cfg_dir.mkdir(parents=True)
    hypr_dir = tmp_path / "runtime" / "hypr" / "sig123"
    hypr_dir.mkdir(parents=True)
    (hypr_dir / ".socket.sock").write_text("", encoding="utf-8")
    (hypr_dir / ".socket2.sock").write_text("", encoding="utf-8")

    class _FakeKeys:
        def status(self) -> list[Any]:
            return [
                type("K", (), {"provider": "google", "present": True, "source": "env"})(),
                type("K", (), {"provider": "anthropic", "present": True, "source": "env"})(),
                type("K", (), {"provider": "openai", "present": True, "source": "env"})(),
            ]
        def get(self, provider: str) -> Secret | None:
            return Secret("k", "env")

    class _FakeIPC:
        lua_mode = True
        def json(self, what: str) -> Any: return {"tag": "v0.56.2"}
        def option(self, name: str) -> Any: return {"int": 1}
        def monitors(self) -> list[Monitor]: return [Monitor("DP-3", GRect(0, 0, 2560, 1440), 0, 1.5, True, "1")]
        def cursor(self) -> GPoint: return GPoint(0, 0)
        def clients(self) -> list[Client]: return []

    def _run(env_extra: dict[str, str], support: PipeWireFilterSupport) -> dict[str, Any]:
        sess = Session(
            env={
                "XDG_RUNTIME_DIR": str(tmp_path / "runtime"),
                "WAYLAND_DISPLAY": "wayland-1",
                "HYPRLAND_INSTANCE_SIGNATURE": "sig123",
                "QT_LINUX_ACCESSIBILITY_ALWAYS_ON": "1",
                "GNOME_ACCESSIBILITY": "1",
                **env_extra,
            },
            is_host=False,
        )
        return run_doctor(
            sess,
            config_root=cfg_dir,
            home=tmp_path,
            probe_wayland=lambda _e: ({"zwlr_screencopy_manager_v1"}, ""),
            probe_gtk=lambda: (True, True, "ok"),
            probe_cmd=lambda argv, _e, _t: (True, "ok"),
            which_fn=lambda tool: f"/usr/bin/{tool}",
            access_fn=lambda path, mode: True,
            key_store=_FakeKeys(),
            ipc_factory=lambda _s: _FakeIPC(),
            a11y_enabled_fn=lambda _s: True,
            discover_keyboards_fn=lambda: [],
            probe_pw_filter=lambda _e, which_fn=None: support,
        )

    ok_sup = PipeWireFilterSupport(True, "/usr/bin/pipewire", "/usr/bin/pw-dump", Path("/lib/m.so"), Path("/lib/w.so"), "ready")
    miss_sup = PipeWireFilterSupport(False, "/usr/bin/pipewire", "/usr/bin/pw-dump", None, None, "missing libpipewire-module-echo-cancel.so")

    # 1) Available -> PASS
    rep_ok = _run({}, ok_sup)
    chk_ok = next(c for c in rep_ok["checks"] if c["name"] == "pipewire_audio_filter")
    assert chk_ok["status"] == "pass"
    assert "libpipewire-module-echo-cancel" in chk_ok["detail"]
    assert rep_ok["pipewire_audio_filter"]["available"] is True

    # 2) Missing module -> WARN with raw fallback detail
    rep_miss = _run({}, miss_sup)
    chk_miss = next(c for c in rep_miss["checks"] if c["name"] == "pipewire_audio_filter")
    assert chk_miss["status"] == "warn"
    assert "raw pw-record" in chk_miss["detail"]
    assert rep_miss["pipewire_audio_filter"]["available"] is False

    # 3) Explicitly disabled via env -> PASS with raw mode note
    rep_off = _run({"POPOFF_AUDIO_FILTER": "off"}, ok_sup)
    chk_off = next(c for c in rep_off["checks"] if c["name"] == "pipewire_audio_filter")
    assert chk_off["status"] == "pass"
    assert "POPOFF_AUDIO_FILTER=off" in chk_off["detail"]
    assert rep_off["pipewire_audio_filter"]["mode"] == "off"


# ── 5. Real isolated PipeWire + WirePlumber E2E (zero host PipeWire / ALSA / DBus contact) ──

def _make_white_noise(ms: int, dbfs: float) -> bytes:
    rng = random.Random(1337)
    n = RATE * ms // 1000
    peak = 32767.0 * (10 ** (dbfs / 20.0)) * math.sqrt(3.0)
    return array.array("h", (int(max(-32767, min(32767, peak * rng.uniform(-1.0, 1.0)))) for _ in range(n))).tobytes()


def _make_speech_tone(ms: int, dbfs: float) -> bytes:
    n = RATE * ms // 1000
    raw = [
        0.5 * math.sin(2 * math.pi * 180 * i / RATE)
        + 0.3 * math.sin(2 * math.pi * 360 * i / RATE)
        + 0.15 * math.sin(2 * math.pi * 720 * i / RATE)
        for i in range(n)
    ]
    rms = math.sqrt(sum(x * x for x in raw) / n)
    scale = (32767.0 * (10 ** (dbfs / 20.0))) / rms
    return array.array("h", (int(max(-32767, min(32767, x * scale))) for x in raw)).tobytes()


@pytest.mark.skipif(
    not (
        probe_pipewire_filter_support().available
        and shutil.which("wireplumber")
        and shutil.which("pw-record")
        and shutil.which("pw-play")
        and shutil.which("pw-dump")
    ),
    reason="PipeWire + WirePlumber + echo-cancel/webrtc not installed",
)
def test_isolated_pipewire_echo_cancel_e2e_noise_suppression_and_cleanup(tmp_path: Path) -> None:
    """Spins up a private PipeWire + WirePlumber sandbox (no host audio/DBus/ALSA) and verifies:
    - MicCapture starts scoped echo-cancel filter and streams 20 ms frames through WebRTC NS/HPF/AEC.
    - Steady white noise is suppressed (>= 10 dB) while speech-like signal passes near unity gain (no AGC pumping).
    - Default sink & source stay untouched.
    - stop() tears down the filter process, temp dir, and all PipeWire filter nodes cleanly.
    """
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin"),
        "HOME": str(tmp_path),
        "USER": os.environ.get("USER", "popoff"),
        "XDG_RUNTIME_DIR": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "PIPEWIRE_RUNTIME_DIR": str(tmp_path),
    }
    for k in ("XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        Path(env[k]).mkdir(parents=True, exist_ok=True)

    server_conf = tmp_path / "server.conf"
    server_conf.write_text(
        """
context.properties = {
    core.daemon = true
    core.name = pipewire-0
    default.clock.rate = 48000
    default.clock.quantum = 1024
}
context.spa-libs = {
    audio.convert.* = audioconvert/libspa-audioconvert
    support.*       = support/libspa-support
}
context.modules = [
    { name = libpipewire-module-protocol-native }
    { name = libpipewire-module-client-node }
    { name = libpipewire-module-adapter }
    { name = libpipewire-module-metadata }
    { name = libpipewire-module-link-factory }
    { name = libpipewire-module-spa-node-factory }
    { name = libpipewire-module-access args = { access.allowed = [ "*" ] } }
]
context.objects = [
    { factory = spa-node-factory
      args = { factory.name = support.node.driver node.name = Dummy-Driver node.group = pipewire.dummy priority.driver = 20000 }
    }
    { factory = adapter
      args = { factory.name = support.null-audio-sink node.name = dummy-sink media.class = Audio/Sink object.linger = true audio.position = [ FL FR ] priority.session = 1000 }
    }
    { factory = adapter
      args = { factory.name = support.null-audio-sink node.name = dummy-mic media.class = Audio/Duplex object.linger = true audio.position = [ MONO ] priority.session = 1000 }
    }
]
""",
        encoding="utf-8",
    )
    wp_d = Path(env["XDG_CONFIG_HOME"]) / "wireplumber" / "wireplumber.conf.d"
    wp_d.mkdir(parents=True, exist_ok=True)
    (wp_d / "99-iso.conf").write_text(
        """
wireplumber.profiles = {
    main = {
        hardware.audio = disabled
        hardware.bluetooth = disabled
        hardware.video-capture = disabled
        support.dbus = disabled
        support.reserve-device = disabled
        support.portal-permissionstore = disabled
        support.logind = disabled
    }
}
""",
        encoding="utf-8",
    )

    procs: list[subprocess.Popen[Any]] = []
    try:
        srv = subprocess.Popen(["pipewire", "-c", str(server_conf)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(srv)
        sock = tmp_path / "pipewire-0"
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.02)
        assert sock.exists(), "Isolated PipeWire server socket did not appear"

        wp = subprocess.Popen(["wireplumber"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(wp)
        time.sleep(0.4)

        async def run_capture() -> bytes:
            mc = MicCapture(env=env, target="dummy-mic")
            await mc.start()
            assert mc.filter_active is True
            assert mc._filter is not None
            flt_td = mc._filter.temp_dir
            flt_pid = mc._filter.proc.pid  # type: ignore[union-attr]
            assert flt_td is not None and flt_td.is_dir()

            # Verify WirePlumber default sink & source were NOT hijacked by the scoped filter
            if shutil.which("wpctl"):
                def_sink = subprocess.run(["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"], env=env, capture_output=True, text=True, timeout=2).stdout
                def_src = subprocess.run(["wpctl", "inspect", "@DEFAULT_AUDIO_SOURCE@"], env=env, capture_output=True, text=True, timeout=2).stdout
                assert "popoff-aec-" not in def_sink
                assert "popoff-aec-" not in def_src
                assert "dummy-sink" in def_sink
                assert "dummy-mic" in def_src

            # Feed 1.2s steady white noise (-30 dBFS) followed by 0.8s speech-like tone (-20 dBFS) into dummy-mic
            in_raw = tmp_path / "input.raw"
            in_raw.write_bytes(_make_white_noise(1200, -30.0) + _make_speech_tone(800, -20.0))
            play = subprocess.Popen(
                ["pw-play", "--raw", "--rate", str(RATE), "--channels", "1", "--format", "s16",
                 "--latency", "20ms", "--target", "dummy-mic", str(in_raw)],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            procs.append(play)

            buf = bytearray()
            want_frames = 110  # 2.2 s of 20 ms frames
            try:
                async for frame in mc.frames():
                    assert len(frame) == FRAME_BYTES
                    buf.extend(frame)
                    if len(buf) >= want_frames * FRAME_BYTES:
                        break
            finally:
                play.wait(timeout=3)
                await mc.stop()

            # Verify zero leftover temp dir, zero filter process, zero popoff-aec-* nodes in PipeWire
            assert not flt_td.exists()
            with pytest.raises(ProcessLookupError):
                os.kill(flt_pid, 0)
            await asyncio.sleep(0.1)
            dump = subprocess.run(["pw-dump", "Node"], env=env, capture_output=True, text=True, timeout=3)
            assert dump.returncode == 0
            nodes = json.loads(dump.stdout)
            leftover = [
                ((o.get("info") or {}).get("props") or {}).get("node.name")
                for o in nodes
                if "popoff-aec-" in str(((o.get("info") or {}).get("props") or {}).get("node.name", ""))
            ]
            assert leftover == []
            return bytes(buf)

        captured = asyncio.run(run_capture())

        # Compute RMS across 200 ms windows:
        # - After WebRTC NS adapts (~0.8-1.1s), steady -30 dBFS noise must be suppressed by >= 10 dB (<= -40 dBFS)
        # - During the -20 dBFS speech segment (~1.4-2.0s), peak window must pass cleanly within [-25, -17] dBFS (no AGC pumping/crushing)
        win_bytes = int(0.2 * RATE * 2)
        windows = [rms_dbfs(captured[i : i + win_bytes]) for i in range(0, len(captured) - win_bytes + 1, win_bytes)]
        # Noise-adapted window (around 0.8s..1.2s = windows 4..5)
        noise_adapted_db = min(windows[3:6])
        # Speech window (around 1.2s..2.0s = windows 6..9)
        speech_peak_db = max(windows[6:])
        assert noise_adapted_db <= -40.0, f"Expected WebRTC NS to suppress -30 dBFS noise <= -40 dBFS, got windows={windows}"
        assert -25.0 <= speech_peak_db <= -17.0, f"Expected -20 dBFS speech near unity gain, got {speech_peak_db:.1f} dBFS (windows={windows})"

        # Also verify SIGKILL of a subprocess hosting a real PipeWireAudioFilter leaves ZERO orphan pipewire process or nodes!
        if sys.platform.startswith("linux"):
            import signal as _signal

            pw_tmp = tmp_path / "sigkill-pw-tmp"
            pw_tmp.mkdir()
            info_path = tmp_path / "real-pw-sigkill.json"
            host = tmp_path / "real_pw_host.py"
            host.write_text(
                "import asyncio, json, pathlib, sys\n"
                "from popoff.voice.pw_filter import PipeWireAudioFilter\n"
                "async def main():\n"
                "    env = json.loads(sys.argv[1])\n"
                "    flt = PipeWireAudioFilter(env, capture_target='dummy-mic', temp_root=pathlib.Path(sys.argv[2]))\n"
                "    src = await flt.start()\n"
                "    pathlib.Path(sys.argv[3]).write_text(json.dumps({'pid': flt.proc.pid, 'td': str(flt.temp_dir), 'src': src}))\n"
                "    await asyncio.sleep(60)\n"
                "asyncio.run(main())\n",
                encoding="utf-8",
            )
            src_root = str(Path(__file__).resolve().parents[1] / "src")
            p_host = subprocess.Popen(
                [sys.executable, str(host), json.dumps(env), str(pw_tmp), str(info_path)],
                env={**os.environ, "PYTHONPATH": src_root},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            procs.append(p_host)
            for _ in range(100):
                if info_path.is_file():
                    break
                if p_host.poll() is not None:
                    raise AssertionError(f"real_pw_host exited early: {p_host.stderr.read().decode(errors='replace')}")
                time.sleep(0.02)
            assert info_path.is_file()
            sig_info = json.loads(info_path.read_text(encoding="utf-8"))
            real_pw_pid = int(sig_info["pid"])
            real_td = Path(sig_info["td"])
            os.kill(real_pw_pid, 0)

            p_host.send_signal(_signal.SIGKILL)
            p_host.wait(timeout=2)

            dead = False
            for _ in range(75):
                try:
                    os.kill(real_pw_pid, 0)
                except ProcessLookupError:
                    dead = True
                    break
                time.sleep(0.02)
            assert dead, f"Real pipewire -c child pid={real_pw_pid} survived parent SIGKILL!"

            # PipeWire nodes must also be completely gone
            time.sleep(0.1)
            dump = subprocess.run(["pw-dump", "Node"], env=env, capture_output=True, text=True, timeout=3)
            assert dump.returncode == 0
            leftover = [
                ((o.get("info") or {}).get("props") or {}).get("node.name")
                for o in json.loads(dump.stdout)
                if "popoff-aec-" in str(((o.get("info") or {}).get("props") or {}).get("node.name", ""))
            ]
            assert leftover == []
            # Stale temp dir is swept cleanly
            swept = sweep_stale_filter_dirs(pw_tmp)
            assert real_td in swept and not real_td.exists()
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    p.kill()
