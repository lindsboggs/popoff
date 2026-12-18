"""Session commands PopOff handles itself, deterministically and with zero planner round trips (P3.5 / P4.3 / P4.4).

* ``match_local(text)``: whole-utterance anchored phrases (optional "hey PopOff" / "please" / trailing "now" /
  "please") so side chatter that merely *contains* a phrase ("I should go to sleep soon") never matches:
  - dictation on/off ("start dictating", "dictation mode" / "stop dictating", "done dictating"),
  - spoken replies on/off ("turn on voice replies", "read answers out loud" / "be quiet", "silent mode"),
  - Action speed ("go faster", "move slower", "action speed deliberate|balanced|fast"),
  - session sleep ("hang up", "end the call", "go to sleep", "mute yourself").
* ``Dictation``: turns finalized utterances into text for the focused field — spoken punctuation ("comma",
  "new paragraph"), spacing between chunks, sentence capitals — so typing needs no model at all.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from .plan import _is_browser, _is_chat, _is_terminal

_PRE = r"^\W*(?:(?:hey|okay|ok)\s+)?(?:pop\s*off\W+)?(?:please\s+|can you\s+|could you\s+)?"
_POST = r"(?:\s+(?:now|please|pop\s*off|for me))*\W*$"


def _rx(body: str) -> re.Pattern[str]:
    return re.compile(_PRE + r"(?:" + body + r")" + _POST, re.I)


_DICTATE_ON = _rx(r"(?:start|begin|enter|turn on|enable)\s+(?:dictating|dictation(?:\s+mode)?)|dictation\s+mode(?:\s+on)?|"
                  r"(?:let'?s|i want to)\s+dictate|take dictation")
_DICTATE_OFF = _rx(r"(?:stop|end|exit|quit|finish|leave|turn off|disable)\s+(?:dictating|dictation(?:\s+mode)?)|"
                   r"(?:done|finished)\s+dictating|dictation\s+(?:mode\s+)?off|that'?s\s+(?:it|all)\s+for\s+dictation")
_DICTATE_SCRATCH = _rx(r"(?:scratch|undo|delete|erase)\s+that|"
                       r"(?:scratch|undo|delete|erase)\s+(?:the\s+)?last\s+(?:line|sentence|phrase|chunk|bit|part|one)")
_TTS_ON = _rx(r"(?:turn on|enable|start|switch on)\s+(?:the\s+)?(?:voice|spoken|audio)\s+(?:replies|answers|responses|mode)|"
              r"(?:read|say|speak)\s+(?:the\s+|your\s+)?(?:answers|replies|responses|it|that|them)\s+(?:out\s+)?loud|"
              r"talk\s+(?:back\s+)?to\s+me|voice\s+(?:replies|answers)\s+on|use\s+your\s+voice")
_TTS_OFF = _rx(r"(?:turn off|disable|stop|switch off)\s+(?:the\s+)?(?:voice|spoken|audio)\s+(?:replies|answers|responses|mode)|"
               r"be\s+quiet|silent\s+mode|go\s+silent|stop\s+talking|quiet\s+mode|voice\s+(?:replies|answers)\s+off|"
               r"stop\s+reading\s+(?:out\s+)?loud|shush|shut\s+up")
_SPEED_SET = _rx(r"(?:set\s+)?(?:the\s+)?action\s+speed\s+(?:to\s+)?(?P<mode>deliberate|balanced|fast|normal|slow|quick)|"
                 r"(?:use|switch to)\s+(?P<mode2>deliberate|balanced|fast)\s+(?:action\s+)?speed")
_SPEED_UP = _rx(r"(?:go|move|act|work|click)\s+(?:a\s+(?:bit|little)\s+)?faster|speed\s+(?:it\s+)?up|pick\s+up\s+the\s+pace")
_SPEED_DOWN = _rx(r"(?:go|move|act|work|click)\s+(?:a\s+(?:bit|little)\s+)?slower|slow\s+(?:it\s+)?down|take\s+it\s+slow(?:er)?")
_SLEEP = _rx(r"hang\s+up|end\s+(?:the|this)\s+(?:call|session)|go\s+to\s+sleep|(?:mute|silence)\s+yourself|"
             r"stop\s+listening|go\s+(?:to\s+)?mute|that'?s\s+all\s+for\s+now|goodbye|bye\s+(?:for\s+now|pop\s*off)|"
             r"sleep\s+mode")
# only acted on while a human takeover has paused PopOff (otherwise "continue" is an ordinary planner command)
_RESUME = _rx(r"resume|continue|carry\s+on|keep\s+going|go\s+ahead|you\s+can\s+(?:continue|go\s+on|carry\s+on)|"
              r"(?:un\s*pause|resume)\s+(?:yourself|pop\s*off)")


@dataclass(frozen=True)
class LocalCommand:
    kind: str  # dictation | tts | speed | sleep | resume
    value: str = ""  # dictation/tts: "on"/"off"; speed: a mode or "+1"/"-1"; sleep: ""


def match_local(text: str) -> LocalCommand | None:
    t = " ".join(text.split())
    if not t or len(t) > 80:
        return None
    if _DICTATE_OFF.match(t):
        return LocalCommand("dictation", "off")
    if _DICTATE_ON.match(t):
        return LocalCommand("dictation", "on")
    if _TTS_OFF.match(t):
        return LocalCommand("tts", "off")
    if _TTS_ON.match(t):
        return LocalCommand("tts", "on")
    if m := _SPEED_SET.match(t):
        word = (m.group("mode") or m.group("mode2") or "").lower()
        mode = {"normal": "balanced", "slow": "deliberate", "quick": "fast"}.get(word, word)
        return LocalCommand("speed", mode)
    if _SPEED_UP.match(t):
        return LocalCommand("speed", "+1")
    if _SPEED_DOWN.match(t):
        return LocalCommand("speed", "-1")
    if _SLEEP.match(t):
        return LocalCommand("sleep")
    if _RESUME.match(t):
        return LocalCommand("resume")
    return None


def is_dictation_stop(text: str) -> bool:
    """While dictating: the utterance ends dictation instead of being typed."""
    return bool(_DICTATE_OFF.match(" ".join(text.split())))


def is_dictation_scratch(text: str) -> bool:
    """While dictating: standalone utterance undoes/erases the last dictated chunk."""
    return bool(_DICTATE_SCRATCH.match(" ".join(text.split())))


# Instant-chat / Enter-to-send composers beyond brain.plan.CHAT_APPS (e.g. T3 Code, Legcord, AI chat apps).
_EXTRA_CHAT_APPS = frozenset({
    "t3code", "t3-code", "t3 code", "t3chat", "t3-chat", "legcord", "claude", "chatgpt",
    "gemini", "perplexity", "google-chat", "caprine", "ferdium", "rambox", "franz", "cinny",
    "fluffychat", "nheko",
})
_BROWSER_SUFFIX_RE = re.compile(
    r"\s+[-–—|·]\s+(?:google\s+chrome|chromium|mozilla\s+firefox|firefox|brave|zen\s+browser|vivaldi|"
    r"microsoft\s+edge|librewolf|thorium)\s*$",
    re.I,
)
_BROWSER_CHAT_TITLE_RE = re.compile(
    r"(?:"
    r"\b(?:chatgpt|claude\.ai|google\s+gemini|google\s+chat|messages\s+for\s+web|google\s+messages|"
    r"t3\s*code|t3\s*chat|perplexity(?:\.ai)?)\b"
    r"|(?:^|[-–—|·•/]\s*)(?:claude|gemini|perplexity|grok|deepseek|zulip|mattermost|poe|beeper)"
    r"(?:\s*[-–—|·•/]|$)"
    r"|(?:chats|direct)\s*[-–—|·•]\s*instagram|instagram\s*[-–—|·•]\s*(?:chats|direct)"
    r")",
    re.I,
)


def _strip_browser_suffix(title: str) -> str:
    return _BROWSER_SUFFIX_RE.sub("", (title or "").strip()).strip()


def dictation_newline_mode(app: str, title: str = "") -> Literal["enter", "shift_enter", "block"]:
    """How dictated newlines (``"new line"`` / ``"new paragraph"``) should be inserted in the focused window:

    * ``block`` — terminals (``foot``, ``ghostty``, ``kitty``, ...): never fire bare Enter or Shift+Enter (both
      execute incomplete commands in shells).
    * ``shift_enter`` — instant-chat / Enter-to-send composers (Discord, Slack, T3 Code, Signal, Claude/ChatGPT/
      Gemini/Perplexity/Google Chat/Messages/Instagram Chats...): send ``Shift+Enter`` so line breaks never
      prematurely submit unfinished messages.
    * ``enter`` — normal editors, documents, email compose, forms: literal ``\\n`` inserts a newline safely.
    """
    if _is_terminal(app, title):
        return "block"
    if _is_chat(app, title):
        return "shift_enter"
    a = app.strip().lower()
    leaf = a.rsplit(".", 1)[-1]
    if a in _EXTRA_CHAT_APPS or leaf in _EXTRA_CHAT_APPS:
        return "shift_enter"
    if any(c in a for c in ("t3code", "t3-code", "t3 code", "t3chat", "t3-chat", "legcord", "chatgpt")):
        return "shift_enter"
    if _is_browser(app) or a.startswith(("chrome-", "brave-", "msedge-", "vivaldi-")):
        page_title = _strip_browser_suffix(title)
        if _BROWSER_CHAT_TITLE_RE.search(page_title):
            return "shift_enter"
    return "enter"


# ── dictation text shaping ──
# spoken punctuation, longest first ("question mark" before "mark"); applied only as whole words
_SPOKEN_PUNCT: tuple[tuple[str, str], ...] = (
    ("new paragraph", "\n\n"), ("next paragraph", "\n\n"), ("new line", "\n"), ("next line", "\n"),
    ("line break", "\n"), ("question mark", "?"), ("exclamation point", "!"), ("exclamation mark", "!"),
    ("full stop", "."), ("period", "."), ("comma", ","), ("semicolon", ";"), ("colon", ":"),
    ("open quote", "“"), ("close quote", "”"), ("open paren", "("), ("close paren", ")"),
    ("dash", " —"), ("ellipsis", "…"),
)
_PUNCT_RX = re.compile(r"\b(" + "|".join(re.escape(w) for w, _ in _SPOKEN_PUNCT) + r")\b[.,!?;:…]*", re.I)
_PUNCT_MAP = {w: p for w, p in _SPOKEN_PUNCT}
_NO_SPACE_BEFORE = set(".,!?;:)”…")
_SENTENCE_END = (".", "!", "?", "\n")
# Closing / inline spoken punctuation marks that replace any auto-punctuation Gemini Live placed right before them
# (e.g. "Hello, period." -> "Hello.", "How are you? Question mark." -> "How are you?", "Hello, comma, world" -> "Hello, world").
_DEDUP_BEFORE_PUNCT = frozenset({".", ",", "?", "!", ";", ":", "…", " —"})
_AUTO_PUNCT_TAIL_RE = re.compile(r"(?:\s*[.,!?;:…—-]+)+$")
_CROSS_CHUNK_TAIL_RE = re.compile(r"(?:\s*[.,!?;:…—-]+)+\s*$")
_CROSS_CHUNK_LEAD_RE = re.compile(r"^(?:\.{2,}|[.,!?;:…—])")


def _apply_spoken_punct(text: str) -> str:
    """"hello comma world period new line next" -> "hello, world.\nNext" (spoken punctuation as whole words,
    deduplicated against Gemini Live's automatic punctuation)."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    for m in _PUNCT_RX.finditer(text):
        before = text[pos:m.start()].strip()
        if before:
            tokens.append(("w", before))
        tokens.append(("p", _PUNCT_MAP[m.group(1).lower()]))
        pos = m.end()
    rest = text[pos:].strip()
    if rest:
        tokens.append(("w", rest))
    out = ""
    for kind, val in tokens:
        if kind == "p" and val in ("(", "\u201c"):  # opening marks: a space before, none after
            if val == "(" and out.rstrip(" ").endswith("("):
                out = out.rstrip(" ")
                continue
            if val == "\u201c" and out.rstrip(" ").endswith(("\u201c", '"')):
                out = out.rstrip(" ")[:-1]
            out += (" " if out and not out.endswith((" ", "\n")) else "") + val
        elif kind == "p" and val in _DEDUP_BEFORE_PUNCT:
            # Strip trailing spaces and any auto-punctuation Gemini Live emitted right before the spoken mark.
            out = _AUTO_PUNCT_TAIL_RE.sub("", out.rstrip(" "))
            out += val
        elif kind == "p" and val == ")":
            out = out.rstrip(" ")
            if out.endswith(")"):
                continue
            out += val
        elif kind == "p" and val == "\u201d":
            out = out.rstrip(" ")
            if out.endswith(("\u201d", '"')):
                out = out[:-1]
            out += val
        elif kind == "p":  # newlines hug the previous word
            out = out.rstrip(" ") + val
        else:
            if out.endswith("(") and val.startswith("("):
                val = val[1:].lstrip()
            elif out.endswith("\u201c") and val[:1] in ("\u201c", '"'):
                val = val[1:].lstrip()
            elif out.endswith("\u2014"):
                val = re.sub(r"^[\-\u2014]+(?:\s+|$)", "", val)
            if not val:
                continue
            if out and not out.endswith((" ", "\n", "(", "\u201c")):
                out += " "
            out += val
    # a sentence end inside the chunk capitalizes what follows ("done. next" -> "done. Next")
    return _CAP_AFTER.sub(lambda m: m.group(1) + m.group(2).upper(), out)


_CAP_AFTER = re.compile(r"([.!?]\s+|\n)([a-z])")
_DICTATION_HISTORY_MAX = 50


@dataclass(frozen=True)
class DictationEdit:
    """One dictation edit to apply to the focused field: optional trailing backspaces + text to insert."""

    text: str = ""
    backspaces: int = 0
    replaced: str = ""


@dataclass
class _HistoryEntry:
    prev_tail: str
    typed: str
    replaced: str = ""


@dataclass
class Dictation:
    """Shapes successive finalized utterances into one flowing text, tracking recent chunks for ``scratch that``."""

    tail: str = ""  # the end of what has been typed so far this session (spacing / capitals depend on it)
    chunks: int = 0
    history: list[_HistoryEntry] = field(default_factory=list)

    def plan(self, text: str) -> DictationEdit:
        """Compute the edit (optional backspaces replacing stale auto-punctuation + text to type) for ``text``."""
        body = _apply_spoken_punct(" ".join(text.split()))
        if not body:
            return DictationEdit()
        prev = self.tail
        prev_stripped = prev.rstrip(" ")
        backspaces = 0
        replaced = ""
        # Cross-chunk punctuation dedup / replacement:
        # - Same mark ("Hello." + "Period.") -> drop duplicate leading mark (0 backspaces).
        # - Different mark ("How are you." + "Question mark." / "Hello." + "Comma.") -> backspace the previous
        #   chunk's trailing auto-punctuation and insert the spoken mark cleanly instead of emitting ".?" / ".,".
        lead = body.lstrip(" ")
        m_lead = _CROSS_CHUNK_LEAD_RE.match(lead) if lead else None
        m_prev = _CROSS_CHUNK_TAIL_RE.search(prev) if prev else None
        if m_lead is not None and m_prev is not None:
            lead_mark = m_lead.group(0)
            prev_raw = m_prev.group(0)
            prev_mark = prev_raw.strip()
            if prev_mark == lead_mark:
                body = lead[len(lead_mark):].lstrip(" ")
                if not body:
                    return DictationEdit()
            else:
                backspaces = len(prev_raw)
                replaced = prev_raw
        if backspaces == 0:
            starts_sentence = not prev or prev_stripped.endswith(_SENTENCE_END) or prev.endswith("\n")
            if starts_sentence and body[:1].isalpha():
                body = body[0].upper() + body[1:]
            if prev and not prev.endswith((" ", "\n", "(", "\u201c")) and body[0] not in _NO_SPACE_BEFORE \
                    and body[0] not in ("\n", " "):
                body = " " + body
        return DictationEdit(text=body, backspaces=backspaces, replaced=replaced)

    def format(self, text: str) -> str:
        return self.plan(text).text

    def commit(self, typed: str, replaced: str = "") -> None:
        self.history.append(_HistoryEntry(self.tail, typed, replaced))
        if len(self.history) > _DICTATION_HISTORY_MAX:
            del self.history[:-_DICTATION_HISTORY_MAX]
        base_tail = self.tail[:-len(replaced)] if replaced and self.tail.endswith(replaced) else self.tail
        self.tail = (base_tail + typed)[-200:]
        self.chunks += 1

    def peek_last(self) -> str | None:
        return self.history[-1].typed if self.history else None

    def peek_last_entry(self) -> _HistoryEntry | None:
        return self.history[-1] if self.history else None

    def pop_last(self) -> str | None:
        if not self.history:
            return None
        entry = self.history.pop()
        self.tail = entry.prev_tail
        self.chunks = max(0, self.chunks - 1)
        return entry.typed

    def trim_last(self, erased: int) -> None:
        """Reflect a partial backspace erase of the newest chunk if interrupted mid-scratch."""
        if not self.history or erased <= 0:
            return
        entry = self.history[-1]
        if erased >= len(entry.typed):
            if entry.replaced:
                # Typed text was fully erased, but the replaced punctuation hasn't been restored yet.
                base_tail = (entry.prev_tail[:-len(entry.replaced)]
                             if entry.prev_tail.endswith(entry.replaced) else entry.prev_tail)
                self.history[-1] = _HistoryEntry(entry.prev_tail, "", entry.replaced)
                self.tail = base_tail[-200:]
            else:
                self.pop_last()
            return
        kept = entry.typed[:-erased]
        base_tail = (entry.prev_tail[:-len(entry.replaced)]
                     if entry.replaced and entry.prev_tail.endswith(entry.replaced) else entry.prev_tail)
        self.history[-1] = _HistoryEntry(entry.prev_tail, kept, entry.replaced)
        self.tail = (base_tail + kept)[-200:]
