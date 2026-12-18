"""Desktop app discovery (.desktop entries) and friendly alias resolution for launching and matching windows."""
from __future__ import annotations

import os
import re
import shlex
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..core.types import Client

# Common spoken app aliases -> preferred desktop IDs / WM classes / executable names (in priority order).
APP_ALIASES: dict[str, tuple[str, ...]] = {
    "calculator": ("omacalc", "gnome-calculator", "org.gnome.Calculator", "kcalc", "galculator", "qalculate-gtk"),
    "calc": ("omacalc", "gnome-calculator", "org.gnome.Calculator", "kcalc", "galculator"),
    "browser": ("google-chrome", "com.google.Chrome", "chromium", "brave-browser", "firefox"),
    "chrome": ("google-chrome", "com.google.Chrome", "google-chrome-stable", "chromium"),
    "google chrome": ("google-chrome", "com.google.Chrome", "google-chrome-stable"),
    "terminal": ("foot", "com.mitchellh.ghostty", "ghostty", "alacritty", "kitty", "org.wezfurlong.wezterm"),
    "term": ("foot", "com.mitchellh.ghostty", "ghostty", "alacritty", "kitty"),
    "shell": ("foot", "com.mitchellh.ghostty", "ghostty", "alacritty", "kitty"),
    "files": ("folio", "org.gnome.Nautilus", "nautilus", "thunar", "dolphin", "nemo"),
    "file manager": ("folio", "org.gnome.Nautilus", "nautilus", "thunar", "dolphin", "nemo"),
    "explorer": ("folio", "org.gnome.Nautilus", "nautilus", "thunar", "dolphin"),
    "finder": ("folio", "org.gnome.Nautilus", "nautilus", "thunar", "dolphin"),
    "t3": ("t3code", "t3-code", "t3 code", "com.t3tools.t3code"),
    "t3 code": ("t3code", "t3-code", "t3 code", "com.t3tools.t3code"),
    "t3code": ("t3code", "t3-code", "t3 code", "com.t3tools.t3code"),
    "discord": ("discord", "vesktop"),
    "obsidian": ("obsidian",),
    "notes": ("obsidian", "folio"),
    "spotify": ("spotify",),
    "obs": ("com.obsproject.studio", "obs"),
    "code": ("code", "code-oss", "visual-studio-code", "vscodium", "codium", "cursor"),
    "vscode": ("code", "code-oss", "visual-studio-code", "vscodium", "codium", "cursor"),
    "vs code": ("code", "code-oss", "visual-studio-code", "vscodium", "codium", "cursor"),
    "visual studio code": ("code", "code-oss", "visual-studio-code", "vscodium", "codium", "cursor"),
}

_FIELD_CODE_RE = re.compile(r"%[fFuUdDnNickvm]")
_SIMPLE_CMD_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,40}$")
_WORD_RE = re.compile(r"[a-z0-9]+")
_TITLE_SEG_SPLIT = re.compile(r"\s+(?:[-–—|·/])\s+")
_STOP_APPS = frozenset({
    "the", "a", "an", "my", "to", "in", "on", "of", "for", "and", "or", "is", "it", "be",
    "this", "that", "window", "app", "application", "program",
})


@dataclass(frozen=True)
class DesktopApp:
    id: str  # filename stem, e.g. "omacalc", "google-chrome"
    name: str
    generic_name: str
    keywords: tuple[str, ...]
    wm_class: str
    exec_argv: tuple[str, ...]
    terminal: bool = False
    no_display: bool = False
    path: Path | None = None


def default_desktop_dirs() -> tuple[Path, ...]:
    """Every freedesktop ``applications`` dir, highest precedence first: ``$XDG_DATA_HOME``, each ``$XDG_DATA_DIRS``
    entry (default ``/usr/local/share:/usr/share``), then the user and system Flatpak exports (in case the session
    did not add them to ``$XDG_DATA_DIRS``), so Flatpak apps such as ``org.vinegarhq.Sober`` launch directly."""
    home = Path(os.environ.get("HOME") or Path.home())
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (home / ".local" / "share"))
    data_dirs = [Path(d) for d in (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":") if d]
    bases = [xdg_data, *data_dirs, Path("/usr/share"),
             xdg_data / "flatpak" / "exports" / "share", Path("/var/lib/flatpak/exports/share")]
    out: list[Path] = []
    for base in bases:
        d = base / "applications"
        if d not in out:
            out.append(d)
    return tuple(out)


def _clean_exec(raw: str) -> tuple[str, ...]:
    """Parse a freedesktop ``Exec=`` line into argv, removing field codes (``%U``, ``%f``, etc.)."""
    try:
        parts = shlex.split(raw)
    except ValueError:
        parts = raw.split()
    out: list[str] = []
    for p in parts:
        cleaned = _FIELD_CODE_RE.sub("", p).replace("%%", "%")
        if cleaned:
            out.append(cleaned)
    # Flatpak ``--file-forwarding`` wraps the file field code in ``@@u %u @@``: with no files it is an empty pair
    # (anywhere in the argv: flags may follow it)
    i = 0
    while i < len(out) - 1:
        if out[i] in ("@@", "@@u") and out[i + 1] == "@@":
            del out[i:i + 2]
        else:
            i += 1
    return tuple(out)


def parse_desktop_file(path: Path) -> DesktopApp | None:
    """Parse only the ``[Desktop Entry]`` section of a ``.desktop`` file."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_entry = False
    fields: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and s.endswith("]"):
            if s == "[Desktop Entry]":
                in_entry = True
                continue
            if in_entry:
                break  # stop before [Desktop Action ...]
            continue
        if not in_entry or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        # Keep the non-localized key (ignore Name[fr]= etc.)
        if "[" not in k and k not in fields:
            fields[k] = v.strip()

    if fields.get("Type", "Application") != "Application":
        return None
    if fields.get("Hidden", "").lower() == "true":
        return None
    argv = _clean_exec(fields.get("Exec", ""))
    if not argv:
        return None
    kws = tuple(k.strip().lower() for k in fields.get("Keywords", "").split(";") if k.strip())
    return DesktopApp(
        id=path.stem,
        name=fields.get("Name", path.stem),
        generic_name=fields.get("GenericName", ""),
        keywords=kws,
        wm_class=fields.get("StartupWMClass", ""),
        exec_argv=argv,
        terminal=fields.get("Terminal", "").lower() == "true",
        no_display=fields.get("NoDisplay", "").lower() == "true",
        path=path,
    )


def scan_desktop_apps(dirs: Sequence[Path] | None = None) -> list[DesktopApp]:
    """Scan freedesktop application directories; earlier dirs override identical desktop IDs."""
    seen: dict[str, DesktopApp] = {}
    for d in (dirs if dirs is not None else default_desktop_dirs()):
        if not d.is_dir():
            continue
        try:
            entries = sorted(d.glob("*.desktop"))
        except OSError:
            continue
        for p in entries:
            if p.stem in seen:
                continue
            app = parse_desktop_file(p)
            if app is not None:
                seen[p.stem] = app
    return list(seen.values())


def _norm_query(q: str) -> str:
    q = " ".join(q.strip().lower().split())
    for prefix in ("the ", "a ", "an ", "my "):
        if q.startswith(prefix):
            q = q[len(prefix):]
    for suffix in (" app", " application", " window", " program"):
        if q.endswith(suffix) and len(q) > len(suffix):
            q = q[:-len(suffix)]
    q = q.strip()
    if not q or q in _STOP_APPS:
        return ""
    return q


def _match_desktop_single(term: str, apps: Sequence[DesktopApp]) -> DesktopApp | None:
    """Match a single normalized term against ``apps``, preferring visible entries and exact matches."""
    t = term.strip().lower()
    if not t:
        return None
    # Ordered passes: visible entries before NoDisplay=true entries at each specificity tier.
    for allow_hidden in (False, True):
        pool = [a for a in apps if allow_hidden or not a.no_display]
        for pred in (
            lambda a: a.id.lower() == t,
            lambda a: a.name.lower() == t,
            lambda a: a.wm_class.lower() == t,
            lambda a: a.generic_name.lower() == t,
            lambda a: t in a.keywords,
            lambda a: a.exec_argv and Path(a.exec_argv[0]).name.lower() == t,
            lambda a: t in _WORD_RE.findall(a.name.lower()),
            lambda a: t in _WORD_RE.findall(a.generic_name.lower()),
            lambda a: len(t) >= 3 and (t in a.id.lower() or t in a.name.lower() or t in a.wm_class.lower()),
        ):
            hit = next((a for a in pool if pred(a)), None)
            if hit is not None:
                return hit
    return None


def resolve_desktop_app(query: str, apps: Sequence[DesktopApp] | None = None,
                        dirs: Sequence[Path] | None = None,
                        allow_path_fallback: bool = True) -> DesktopApp | None:
    """Resolve a friendly app name ("calculator", "chrome", "files", "omacalc") to a ``DesktopApp``."""
    q = _norm_query(query)
    if not q:
        return None
    catalog = list(apps) if apps is not None else scan_desktop_apps(dirs)

    # 1. Alias table first (gives consistent Omarchy defaults like calculator -> omacalc, files -> folio)
    for alias in APP_ALIASES.get(q, ()):
        hit = _match_desktop_single(alias, catalog)
        if hit is not None:
            return hit

    # 2. Direct match on query against catalog
    hit = _match_desktop_single(q, catalog)
    if hit is not None:
        return hit

    # 3. Direct executable on PATH (for simple command names or aliases without a .desktop file)
    if allow_path_fallback:
        for cand in (*APP_ALIASES.get(q, ()), q):
            if _SIMPLE_CMD_RE.match(cand):
                exe = shutil.which(cand)
                if exe:
                    return DesktopApp(id=cand, name=cand, generic_name="", keywords=(), wm_class=cand,
                                      exec_argv=(exe,))
    return None


def _match_desktop_identity(term: str, apps: Sequence[DesktopApp]) -> DesktopApp | None:
    """Strict desktop identity match (exact id, name, wm_class, or generic_name — never keywords/substrings)."""
    t = term.strip().lower()
    if not t:
        return None
    for allow_hidden in (False, True):
        pool = [a for a in apps if allow_hidden or not a.no_display]
        for pred in (
            lambda a: a.id.lower() == t,
            lambda a: a.name.lower() == t,
            lambda a: a.wm_class.lower() == t,
            lambda a: a.generic_name.lower() == t,
        ):
            hit = next((a for a in pool if pred(a)), None)
            if hit is not None:
                return hit
    return None


def _candidate_terms(query: str, apps: Sequence[DesktopApp] | None = None) -> tuple[list[str], list[str]]:
    """Expand a friendly window name into ``(class_terms, title_terms)``.

    ``class_terms`` includes desktop IDs / WM classes / aliases (e.g. ``"vs code"`` -> ``"code"``).
    ``title_terms`` keeps only the spoken name and exact ``.desktop`` display name — NEVER short
    generic class aliases like ``"code"`` or unrelated keyword matches like Claude's ``Keywords=...;code;...``.
    """
    q = _norm_query(query)
    if not q:
        return [], []
    class_terms: list[str] = [q]
    title_terms: list[str] = [q]
    aliases = APP_ALIASES.get(q, ())
    for alias in aliases:
        a = alias.lower()
        if a not in class_terms:
            class_terms.append(a)
    if apps:
        hit = None
        for alias in aliases:
            hit = _match_desktop_identity(alias, apps)
            if hit is not None:
                break
        if hit is None:
            hit = _match_desktop_identity(q, apps)
        if hit is not None:
            for extra in (hit.wm_class, hit.id, hit.name):
                el = extra.strip().lower()
                if el and el not in class_terms:
                    class_terms.append(el)
            name_low = hit.name.strip().lower()
            if name_low and name_low not in title_terms:
                title_terms.append(name_low)
    return class_terms, title_terms


def _class_leaf(cls: str) -> str:
    """Final reverse-DNS segment of a window class (``com.t3tools.T3Code`` -> ``t3code``)."""
    return cls.strip().lower().rsplit(".", 1)[-1]


def _class_matches_segment(cls: str, term: str) -> bool:
    """Exact match on the class's final reverse-DNS segment (or compact form for multi-word names like ``t3 code``).

    Never matches a bare substring inside a larger identifier (``code`` will NOT match ``com.t3tools.T3Code``).
    """
    if len(term) < 2:
        return False
    leaf = _class_leaf(cls)
    compact = re.sub(r"[\s_-]+", "", term)
    hyphen = re.sub(r"\s+", "-", term)
    return leaf in (term, hyphen) or (len(compact) >= 3 and " " in term and leaf == compact)


def _title_has_exact_segment(title: str, term: str) -> bool:
    if len(term) < 2:
        return False
    tl = title.strip().lower()
    if tl == term:
        return True
    return any(seg.strip() == term for seg in _TITLE_SEG_SPLIT.split(tl))


def _title_has_standalone_phrase(title: str, term: str) -> bool:
    """Whole-phrase match bounded away from letters, digits, hyphens, and underscores.

    Prevents ``"code"`` from matching inside hyphenated slugs like ``#t3-code-discussion`` or ``"a"`` from matching
    random text.
    """
    if len(term) < 2:
        return False
    return bool(re.search(rf"(?<![a-z0-9_-]){re.escape(term)}(?![a-z0-9_-])", title.lower()))


def matches_client_class(query: str, client: Client, apps: Sequence[DesktopApp] | None = None) -> bool:
    """True when ``query`` matches ``client`` by WM class, reverse-DNS leaf, or desktop alias (not title-only)."""
    class_terms, _ = _candidate_terms(query, apps)
    cls_low = client.cls.lower()
    return any(cls_low == t or _class_matches_segment(client.cls, t) for t in class_terms)


def resolve_client(query: str, clients: Sequence[Client],
                   apps: Sequence[DesktopApp] | None = None, *, strict: bool = False) -> Client | None:
    """Resolve a spoken app/window name ("calculator", "omacalc", "chrome", "T3 Code") to an open Hyprland Client.

    ``strict=True`` (used for destructive actions like ``close``) restricts matching to exact class/alias,
    reverse-DNS leaf segment, or exact title segment — never fuzzy substring matches.
    """
    if not clients:
        return None
    class_terms, title_terms = _candidate_terms(query, apps)
    if not class_terms:
        return None
    ordered = sorted(clients, key=lambda c: c.focus_history_id)

    # 1. Exact WM class match
    for t in class_terms:
        hit = next((c for c in ordered if c.cls.lower() == t), None)
        if hit is not None:
            return hit

    # 2. Exact reverse-DNS leaf segment (e.g. com.mitchellh.ghostty -> ghostty; com.t3tools.T3Code -> t3code)
    for t in class_terms:
        hit = next((c for c in ordered if _class_matches_segment(c.cls, t)), None)
        if hit is not None:
            return hit

    # 3. Exact window title / title segment match (e.g. "Visual Studio Code" in "file.py - Visual Studio Code")
    for t in title_terms:
        hit = next((c for c in ordered if _title_has_exact_segment(c.title, t)), None)
        if hit is not None:
            return hit

    if strict:
        return None

    # 4. Non-strict only: standalone phrase match in window title (e.g. "github" in "GitHub - popoff - Google Chrome")
    for t in title_terms:
        hit = next((c for c in ordered if _title_has_standalone_phrase(c.title, t)), None)
        if hit is not None:
            return hit

    return None


def matching_clients(query: str, clients: Sequence[Client],
                     apps: Sequence[DesktopApp] | None = None, *, strict: bool = False) -> list[Client]:
    """Every open window ``resolve_client`` could have picked for ``query``: all clients matching at the first
    tier that matches (most recently focused first). More than one means the name alone is ambiguous."""
    if not clients:
        return []
    class_terms, title_terms = _candidate_terms(query, apps)
    if not class_terms:
        return []
    ordered = sorted(clients, key=lambda c: c.focus_history_id)
    tiers: list[Callable[[Client], bool]] = [
        lambda c: any(c.cls.lower() == t for t in class_terms),
        lambda c: any(_class_matches_segment(c.cls, t) for t in class_terms),
        lambda c: any(_title_has_exact_segment(c.title, t) for t in title_terms),
    ]
    if not strict:
        tiers.append(lambda c: any(_title_has_standalone_phrase(c.title, t) for t in title_terms))
    for pred in tiers:
        hits = [c for c in ordered if pred(c)]
        if hits:
            return hits
    return []


def terminal_argv(apps: Sequence[DesktopApp] | None = None) -> tuple[str, ...]:
    """Resolve a terminal command for launching ``Terminal=true`` desktop entries."""
    for name in ("foot", "ghostty", "alacritty", "kitty", "wezterm"):
        if apps:
            hit = _match_desktop_single(name, apps)
            if hit is not None and hit.exec_argv:
                return (*hit.exec_argv, "-e")
        exe = shutil.which(name)
        if exe:
            return (exe, "-e")
    return ("foot", "-e")
