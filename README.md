# PopOff

**Low-latency, voice-driven live computer use for Linux / Hyprland / Wayland desktops.**

PopOff brings real-time, hands-free desktop control to Linux. Speak naturally to navigate windows, workspaces, and multi-monitor layouts, drive native desktop and browser UIs, dictate text safely, or get live on-screen walkthroughs — with closed-loop visual verification, hardware-level human takeover detection, and a silent, click-through GTK4 layer-shell HUD.

---

## Architecture Highlights

### 1. Zero-Idle-Cost Voice Pipeline
- **Loudness-gated cloud STT (`gemini-transcribe-live-1`):** Local adaptive room-noise floor tracking opens the streaming WebSocket only on real speech onset and closes cleanly on idle or mute — sending zero idle audio packets and costing `$0` when silent.
- **Scoped PipeWire audio DSP:** Ephemeral, per-session PipeWire WebRTC noise-suppression, high-pass filtering, and acoustic echo cancellation (`libpipewire-module-echo-cancel`) using a passive monitor tap — zero virtual sinks and zero changes to system default audio routing.

### 2. Tiered Perception, Planning & Execution Engine
PopOff escalates only as far as an action requires:

```text
Voice / Text Command
  ├─► Tier 0  Deterministic OS & IPC Fast Paths (Hyprland IPC, PipeWire, Quickshell, XDG/Flatpak)
  ├─► Tier 1  Closed-Set AT-SPI2 Semantic Targeting (gemini-decision-2 over live accessibility trees)
  ├─► Tier 2  Visual Grounding (claude-haiku-5-5, 4:4:4 chroma, auto native-res crop-and-zoom,
  │           plus AT-SPI inline text word targeting)
  └─► Planner Persistent WebSocket Planning (gpt-6.1-terra priority/standard +
              claude-haiku-5-5 / claude-sonnet-5-5 live toggle & escalation)
```

- **Native OS interfaces at the desktop layer; real UI inside apps:** Monitors, windows, workspaces, per-app PipeWire audio, and XDG/Flatpak app launches execute over native IPC; in-app interactions use real `/dev/uinput` pointer and keyboard events with closed-loop post-action verification.
- **Native Wayland capture:** Zero-fork `zwlr_screencopy_manager_v1` over a pure-Python Wayland wire client (with `grim` fallback), handling rotated multi-monitor geometries cleanly.
- **Precision targeting:** Automatic geometry-triggered native-resolution crop-and-zoom for dense toolbars and small controls, plus AT-SPI inline text range targeting for clicking or editing specific words.

### 3. Live UX & Safety
- **Conversational turn-taking & speed:** Early partial turn-taking (`ACT_NOW` / `START_CLAUSE` / `WAIT` / `IGNORE`), pre-focus cross-window routing, speculative planning, and mid-turn live steering vs. A-then-B FIFO command queuing.
- **Persistent visual walkthroughs:** Ask *"where do I…"* or *"walk me through…"* to pin interactive step-by-step checklists and on-screen callouts/highlights without taking unintended actions.
- **Safe continuous dictation:** Context-aware newline handling (`Shift+Enter` in chat composers, `Enter` blocked in terminals to prevent accidental shell execution), spoken-punctuation deduplication, and *"scratch that"* undo.
- **Non-reclaiming human takeover:** Continuous physical keyboard (`evdev` read-only, filtering out virtual HID devices), cursor divergence (20 px deadzone), and focus monitoring immediately yield control the instant you touch the mouse or keyboard — while exempting direct interactions with PopOff's own HUD.
- **Privacy redaction & destructive gates:** Automatic pixel masking for password managers, keyring/polkit prompts, and private/incognito windows before frames leave the machine; confirmation cards (plus a gentle chime) for send/delete/payment/dangerous-shell actions; built-in session spend caps.
- **Zero-flicker GTK4 layer-shell HUD:** Fixed-geometry floating status bar and multi-monitor click-through overlay canvas (`gtk4-layer-shell`), with live planner/speed/TTS controls and a keyboard text drawer.

---

## Verified Benchmarks & Test Suite

- **Test coverage:** **1,267+ automated tests** spanning unit, contract, safety/redaction, turn-taking, dictation, and isolated nested-Wayland (`Headless Sway -> Hyprland -> AT-SPI2`) end-to-end tests.
- **Multi-model capability & latency evaluation (24 tasks / 360 runs across 7 capability buckets):**
  - **Terra Fast (`gpt-6.1-terra`, priority):** **96.2%** frozen task pass rate, **83.3%** live closed-loop pass rate, **813 ms** median planner round latency (p50) vs. Claude Haiku 5.5 and Claude Sonnet 5.5.
- **Cross-window responsiveness:** Pre-focus target-window routing (`gemini-decision-2`) + warm AT-SPI2 observation caching eliminate the extra cross-window planner round before in-app actions begin.

---

## Quickstart

### Prerequisites (Linux / Arch + Hyprland)

PopOff targets Wayland desktops running **Hyprland** and **PipeWire** with Python 3.14+:

- **Compositor & capture:** `hyprland`, `wl-clipboard` (`wl-copy`, `wl-paste`), `grim` (fallback)
- **Audio:** `pipewire`, `pipewire-pulse` / `wireplumber` (`wpctl`, `pactl`, `pw-record`, `pw-play`), WebRTC echo-cancel module (`libpipewire-module-echo-cancel`)
- **UI & accessibility:** `gtk4`, `gtk4-layer-shell`, `python-gobject`, `at-spi2-core`, `dbus` (`busctl`)
- **Input actuation & takeover:** write access to `/dev/uinput` (e.g., via udev rule / `uinput` group); optional read access to `/dev/input/event*` (`input` group) for physical keyboard takeover detection

### Install

Use `--system-site-packages` so the virtual environment inherits system PyGObject (`gi`), GTK4, `Gtk4LayerShell`, and `Atspi` bindings:

```bash
git clone https://github.com/lindsboggs/popoff.git
cd popoff

# Using uv
uv venv --system-site-packages .venv
uv pip install -e ".[dev]"

# Or standard venv + pip
python -m venv --system-site-packages .venv
.venv/bin/pip install -e ".[dev]"
```

### Configure API Keys

PopOff loads API keys read-only from `~/.config/popoff/.env` or standard environment variables (keys are never printed or leaked to subprocesses and are automatically scrubbed from logs/traces). Use `~/.config/popoff/.env` so credentials work everywhere — including `popoff install-service` user systemd units and Hyprland `--autostart` hotkeys; shell-exported environment variables apply to foreground `popoff daemon` runs:

```bash
# Option A (recommended — works for systemd services, Hyprland hotkeys, and CLI): ~/.config/popoff/.env
mkdir -p ~/.config/popoff
cat <<'EOF' > ~/.config/popoff/.env
GEMINI_API_KEY=your-gemini-key
ANTHROPIC_API_KEY=your-anthropic-key
OPENAI_API_KEY=your-openai-key
EOF
chmod 600 ~/.config/popoff/.env
```

```bash
# Option B (foreground shell runs): Environment variables
export GEMINI_API_KEY="your-gemini-key"        # Streaming STT + Tier 1 / turn-taking decider
export ANTHROPIC_API_KEY="your-anthropic-key"  # Tier 2 visual grounder + Haiku/Sonnet planner
export OPENAI_API_KEY="your-openai-key"        # Optional: Terra Fast WebSocket planner + opt-in TTS
```

### Verify Environment

Run the read-only parity self-check across Hyprland IPC, Wayland screencopy, AT-SPI2, `/dev/uinput`, PipeWire DSP, clipboard, GTK4 layer-shell, config, and credentials:

```bash
popoff doctor
```

### Run the Daemon

Start PopOff in live desktop mode (starts **Muted** by default; omit `--live-host` for dry-run highlight/perception mode):

```bash
popoff daemon --live-host
```

Or install a user systemd service under `graphical-session.target`:

```bash
popoff install-service
systemctl --user daemon-reload
systemctl --user enable --now popoff.service
```

### Bind a Hyprland Toggle Hotkey

Bind an instant mute/unmute (and auto-start) key such as `Super + Keypad Enter`:

**Standard `hyprland.conf`:**
```ini
bind = SUPER, KP_Enter, exec, popoff ctl toggle --autostart
```

**Hyprland Lua config (`hyprland.lua`):**
```lua
hl.bind("SUPER + KP_Enter", hl.dsp.exec_cmd("popoff ctl toggle --autostart"))
```

Useful runtime controls:
```bash
popoff ctl status
popoff ctl planner terra-priority   # terra-priority | terra | haiku
popoff ctl speed balanced           # deliberate | balanced | fast
popoff ctl tts toggle               # on | off | toggle
popoff ctl panic                    # immediate stop + mute + pause
popoff debug last                   # inspect recent turn timeline
```

### Run Tests

Run the full headless / non-nested test suite (never touches your live desktop, audio, or browser):

```bash
pytest -q -k "not test_nested_" tests/
```

---

## License

MIT — see [LICENSE](LICENSE).
