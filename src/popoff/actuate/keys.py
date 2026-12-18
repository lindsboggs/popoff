"""Linux evdev key codes (``linux/input-event-codes.h``) and US-layout text -> key sequences."""
from __future__ import annotations

from collections.abc import Sequence

BTN_LEFT, BTN_RIGHT, BTN_MIDDLE = 0x110, 0x111, 0x112
BUTTONS = {"left": BTN_LEFT, "right": BTN_RIGHT, "middle": BTN_MIDDLE}

KEY_LEFTSHIFT, KEY_RIGHTSHIFT = 42, 54
KEY_LEFTCTRL, KEY_RIGHTCTRL = 29, 97
KEY_LEFTALT, KEY_RIGHTALT = 56, 100
KEY_LEFTMETA, KEY_RIGHTMETA = 125, 126
MODIFIER_CODES = (KEY_LEFTSHIFT, KEY_RIGHTSHIFT, KEY_LEFTCTRL, KEY_RIGHTCTRL, KEY_LEFTALT, KEY_RIGHTALT,
                  KEY_LEFTMETA, KEY_RIGHTMETA)

_LETTERS = "qwertyuiop"
NAMED: dict[str, int] = {
    "esc": 1, "escape": 1, "backspace": 14, "tab": 15, "enter": 28, "return": 28, "space": 57, "spacebar": 57,
    "ctrl": KEY_LEFTCTRL, "control": KEY_LEFTCTRL, "shift": KEY_LEFTSHIFT, "alt": KEY_LEFTALT,
    "super": KEY_LEFTMETA, "meta": KEY_LEFTMETA, "win": KEY_LEFTMETA,
    "minus": 12, "-": 12, "dash": 12, "equal": 13, "equals": 13, "=": 13, "leftbrace": 26, "[": 26, "rightbrace": 27, "]": 27,
    "semicolon": 39, ";": 39, "apostrophe": 40, "'": 40, "grave": 41, "`": 41, "backtick": 41, "backslash": 43, "\\": 43,
    "comma": 51, ",": 51, "dot": 52, "period": 52, ".": 52, "slash": 53, "/": 53,
    "capslock": 58, "f1": 59, "f2": 60, "f3": 61, "f4": 62, "f5": 63, "f6": 64, "f7": 65, "f8": 66, "f9": 67,
    "f10": 68, "f11": 87, "f12": 88, "home": 102, "up": 103, "pageup": 104, "page_up": 104, "pgup": 104,
    "left": 105, "right": 106, "end": 107, "down": 108, "pagedown": 109, "page_down": 109, "pgdn": 109,
    "insert": 110, "delete": 111, "del": 111,
    "printscreen": 99, "prtsc": 99, "sysrq": 99, "menu": 127, "contextmenu": 127, "compose": 127,
    # arrow aliases (``ArrowDown`` style names models and browsers use)
    "arrowup": 103, "arrowdown": 108, "arrowleft": 105, "arrowright": 106,
    "pause": 119, "break": 119, "numlock": 69, "num_lock": 69, "scrolllock": 70, "scroll_lock": 70,
    # numeric keypad (``KEY_KP*``)
    "kp_0": 82, "kp_1": 79, "kp_2": 80, "kp_3": 81, "kp_4": 75, "kp_5": 76, "kp_6": 77, "kp_7": 71, "kp_8": 72,
    "kp_9": 73, "kp_enter": 96, "kp_plus": 78, "kp_add": 78, "kp_minus": 74, "kp_subtract": 74,
    "kp_multiply": 55, "kp_asterisk": 55, "kp_divide": 98, "kp_slash": 98, "kp_dot": 83, "kp_decimal": 83,
    "kp_period": 83, "kp_equal": 117,
}
# F13-F24 (KEY_F13 = 183 ... KEY_F24 = 194)
for _i in range(13, 25):
    NAMED[f"f{_i}"] = 183 + (_i - 13)
# NEVER add the master-volume media keys (KEY_MUTE / KEY_VOLUMEDOWN / KEY_VOLUMEUP, 113-115): a planner ``key`` step
# must not be able to bypass system-only volume scoping (system volume goes through ``set_volume`` / ``mute`` only).
BLOCKED_KEY_NAMES = frozenset({"mute", "volumemute", "volume_mute", "volumedown", "volume_down", "volumeup",
                               "volume_up", "audiomute", "audiolowervolume", "audioraisevolume", "xf86audiomute",
                               "xf86audiolowervolume", "xf86audioraisevolume"})
BLOCKED_KEY_CODES = frozenset({113, 114, 115})
for i, ch in enumerate("1234567890"):
    NAMED[ch] = 2 + i
for i, ch in enumerate(_LETTERS):
    NAMED[ch] = 16 + i
for i, ch in enumerate("asdfghjkl"):
    NAMED[ch] = 30 + i
for i, ch in enumerate("zxcvbnm"):
    NAMED[ch] = 44 + i

# US layout punctuation: char -> (key name, shift)
_PUNCT = {
    " ": ("space", False), "-": ("minus", False), "_": ("minus", True), "=": ("equal", False), "+": ("equal", True),
    "[": ("leftbrace", False), "{": ("leftbrace", True), "]": ("rightbrace", False), "}": ("rightbrace", True),
    ";": ("semicolon", False), ":": ("semicolon", True), "'": ("apostrophe", False), '"': ("apostrophe", True),
    "`": ("grave", False), "~": ("grave", True), "\\": ("backslash", False), "|": ("backslash", True),
    ",": ("comma", False), "<": ("comma", True), ".": ("dot", False), ">": ("dot", True), "/": ("slash", False),
    "?": ("slash", True), "\n": ("enter", False), "\t": ("tab", False),
}
_SHIFT_DIGITS = dict(zip("!@#$%^&*()", "1234567890"))

# US-layout shifted symbol keys allowed in key chords (name/char -> physical evdev code; chord_codes adds Shift).
SHIFTED_KEYS: dict[str, int] = {
    "+": NAMED["equal"], "plus": NAMED["equal"],
    "_": NAMED["minus"], "underscore": NAMED["minus"],
    "*": NAMED["8"], "asterisk": NAMED["8"], "star": NAMED["8"],
    "?": NAMED["slash"], "question": NAMED["slash"], "questionmark": NAMED["slash"],
    "!": NAMED["1"], "exclamation": NAMED["1"], "exclam": NAMED["1"], "bang": NAMED["1"],
    "#": NAMED["3"], "hash": NAMED["3"], "numbersign": NAMED["3"], "pound": NAMED["3"],
    "<": NAMED["comma"], "less": NAMED["comma"], "lt": NAMED["comma"],
    ">": NAMED["dot"], "greater": NAMED["dot"], "gt": NAMED["dot"],
    "~": NAMED["grave"], "tilde": NAMED["grave"],
    "@": NAMED["2"], "at": NAMED["2"],
    "$": NAMED["4"], "dollar": NAMED["4"],
    "%": NAMED["5"], "percent": NAMED["5"],
    "^": NAMED["6"], "caret": NAMED["6"], "asciicircum": NAMED["6"],
    "&": NAMED["7"], "ampersand": NAMED["7"],
    "(": NAMED["9"], "parenleft": NAMED["9"],
    ")": NAMED["0"], "parenright": NAMED["0"],
    "{": NAMED["leftbrace"], "braceleft": NAMED["leftbrace"],
    "}": NAMED["rightbrace"], "braceright": NAMED["rightbrace"],
    ":": NAMED["semicolon"], "colon": NAMED["semicolon"],
    '"': NAMED["apostrophe"], "quotedbl": NAMED["apostrophe"],
    "|": NAMED["backslash"], "bar": NAMED["backslash"], "pipe": NAMED["backslash"],
}


# click modifiers (``modifiers`` on click ops): canonical name -> evdev code
CLICK_MODIFIERS: dict[str, int] = {"shift": KEY_LEFTSHIFT, "ctrl": KEY_LEFTCTRL, "alt": KEY_LEFTALT,
                                   "super": KEY_LEFTMETA}
_MOD_ALIASES = {"control": "ctrl", "ctl": "ctrl", "meta": "super", "win": "super", "windows": "super",
                "cmd": "super", "command": "super", "logo": "super", "option": "alt"}
MAX_KEY_REPEAT = 50
MAX_KEY_HOLD_MS = 5000
MAX_KEY_TOTAL_HOLD_MS = 10000  # repeat x hold_ms together: 50 x 5 s would hold the keyboard for 250 s


def key_hold_ms(repeat: int, hold_ms: int) -> int:
    """``hold_ms`` bounded per press and so that all ``repeat`` presses together stay under the total cap."""
    rep = max(1, min(MAX_KEY_REPEAT, int(repeat)))
    return max(0, min(MAX_KEY_HOLD_MS, int(hold_ms), MAX_KEY_TOTAL_HOLD_MS // rep))


def normalize_modifier(name: str) -> str | None:
    """Canonical click modifier (``shift`` / ``ctrl`` / ``alt`` / ``super``), or None if it is not one."""
    low = name.strip().lower()
    low = _MOD_ALIASES.get(low, low)
    return low if low in CLICK_MODIFIERS else None


def resolve_key(name: str) -> tuple[int, bool]:
    """Resolve a key name/symbol to ``(evdev_code, needs_shift)`` on US layout.

    Shifted symbols (``+``/``plus``, ``*``, ``?``, ``!``, ``#``, ``<``, ``>``, ``~``, etc.) return their physical
    key code with ``needs_shift=True`` so chord execution holds Shift automatically when not already in the chord.
    """
    low = name.lower()
    if low not in NAMED and low not in SHIFTED_KEYS:
        low = name.strip().lower()
    if low in BLOCKED_KEY_NAMES:
        raise KeyError(f"key {name!r} is blocked (system volume goes through set_volume/mute)")
    if low in NAMED:
        c, needs_shift = NAMED[low], False
    elif low in SHIFTED_KEYS:
        c, needs_shift = SHIFTED_KEYS[low], True
    else:
        raise KeyError(f"unknown key {name!r}") from None
    if c in BLOCKED_KEY_CODES:  # pragma: no cover - guarded by the table itself
        raise KeyError(f"key {name!r} is blocked")
    return c, needs_shift


def code(name: str) -> int:
    return resolve_key(name)[0]


def chord_codes(chord: Sequence[str]) -> tuple[list[int], int]:
    """Resolve a key chord into ``(modifier_codes, final_key_code)``, adding ``KEY_LEFTSHIFT`` when the final key
    (or any key in the chord) is a US shifted symbol and Shift is not already held."""
    if not chord:
        raise ValueError("empty key chord")
    mods: list[int] = []
    needs_shift = False
    for k in chord[:-1]:
        c, sh = resolve_key(k)
        if c not in mods:
            mods.append(c)
        if sh:
            needs_shift = True
    last, last_shift = resolve_key(chord[-1])
    if (needs_shift or last_shift) and KEY_LEFTSHIFT not in mods and KEY_RIGHTSHIFT not in mods:
        mods.append(KEY_LEFTSHIFT)
    return mods, last


def char_keys(ch: str) -> tuple[int, bool] | None:
    """(evdev code, needs shift) for one US-layout character, or None if it can't be typed as keys."""
    if ch in _PUNCT:
        n, s = _PUNCT[ch]
        return NAMED[n], s
    if ch in _SHIFT_DIGITS:
        return NAMED[_SHIFT_DIGITS[ch]], True
    if ch.isascii() and ch.isalpha():
        return NAMED[ch.lower()], ch.isupper()
    if ch.isascii() and ch.isdigit():
        return NAMED[ch], False
    return None


def typeable(text: str) -> bool:
    return all(char_keys(c) is not None for c in text)
