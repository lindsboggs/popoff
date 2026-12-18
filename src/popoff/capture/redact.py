"""Per-window privacy redaction before captured pixels ever leave the host desktop (P6.3).

Before any captured image (window, monitor, layer, or whole-desktop scope) is JPEG-encoded or handed to a cloud model
or debug flight recorder, ``FrameRedactor`` checks visible Hyprland clients on active workspaces for private window
classes/titles (password managers, keyring/polkit/pinentry prompts, and user-configured banking/private patterns) and
paints solid dark masks over their exact intersecting pixel regions.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ..core.types import Client, GRect, Monitor
from ..hypr.geometry import Layout

DEFAULT_PRIVATE_CLASSES: tuple[str, ...] = (
    "1password",
    "bitwarden",
    "keepassxc",
    "keepass",
    "gnome-keyring",
    "polkit",
    "hyprpolkitagent",
    "lxqt-policykit",
    "xfce-polkit",
    "kde-polkit",
    "pinentry",
    "gcr-prompter",
    "seahorse",
    "ssh-askpass",
    "kwalletmanager",
    "org.gnome.world.secrets",
    "proton-pass",
    "protonpass",
    "dashlane",
    "enpass",
    "lastpass",
)

DEFAULT_PRIVATE_TITLES: tuple[str, ...] = (
    "1password",
    "bitwarden",
    "keepassxc",
    "unlock vault",
    "password manager",
    "pinentry",
    "authentication required",
    "ssh-askpass",
    "private browsing",
    "incognito",
    "inprivate",
)

DEFAULT_MASK_RGB: tuple[int, int, int] = (10, 10, 14)
DEFAULT_LABEL_RGB: tuple[int, int, int] = (42, 44, 52)


def default_privacy_config_path(env: dict[str, str] | None = None) -> Path:
    src = os.environ if env is None else env
    override = src.get("POPOFF_PRIVACY_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    cfg_home = src.get("XDG_CONFIG_HOME", "").strip()
    base = Path(cfg_home).expanduser() if cfg_home else Path.home() / ".config"
    return base / "popoff" / "privacy.json"


def _compile_regexes(items: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    out: list[re.Pattern[str]] = []
    for raw in items:
        s = str(raw or "").strip()
        if not s:
            continue
        try:
            out.append(re.compile(s, re.I))
        except re.error:
            continue
    return tuple(out)


def _norm_strings(items: Sequence[Any]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = str(raw or "").strip().lower()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _split_csv(val: str) -> list[str]:
    return [part.strip() for part in val.split(",") if part.strip()]


@dataclass(frozen=True)
class PrivacyPolicy:
    enabled: bool = True
    classes: tuple[str, ...] = DEFAULT_PRIVATE_CLASSES
    titles: tuple[str, ...] = DEFAULT_PRIVATE_TITLES
    class_regexes: tuple[re.Pattern[str], ...] = ()
    title_regexes: tuple[re.Pattern[str], ...] = ()
    exclude_classes: tuple[str, ...] = ()
    exclude_titles: tuple[str, ...] = ()
    fill_rgb: tuple[int, int, int] = DEFAULT_MASK_RGB
    label: str = "REDACTED"
    draw_label: bool = True

    @classmethod
    def load(cls, config_path: Path | None = None, env: dict[str, str] | None = None) -> PrivacyPolicy:
        src = os.environ if env is None else env
        path = config_path if config_path is not None else default_privacy_config_path(src)

        enabled = True
        use_defaults = True
        user_classes: list[str] = []
        user_titles: list[str] = []
        class_regexes: list[str] = []
        title_regexes: list[str] = []
        exclude_classes: list[str] = []
        exclude_titles: list[str] = []
        label = "REDACTED"
        draw_label = True

        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if "enabled" in data:
                        enabled = bool(data["enabled"])
                    if "use_defaults" in data:
                        use_defaults = bool(data["use_defaults"])
                    if isinstance(data.get("classes"), list):
                        user_classes.extend(str(x) for x in data["classes"])
                    if isinstance(data.get("titles"), list):
                        user_titles.extend(str(x) for x in data["titles"])
                    if isinstance(data.get("class_regexes"), list):
                        class_regexes.extend(str(x) for x in data["class_regexes"])
                    if isinstance(data.get("title_regexes"), list):
                        title_regexes.extend(str(x) for x in data["title_regexes"])
                    if isinstance(data.get("exclude_classes"), list):
                        exclude_classes.extend(str(x) for x in data["exclude_classes"])
                    if isinstance(data.get("exclude_titles"), list):
                        exclude_titles.extend(str(x) for x in data["exclude_titles"])
                    if "label" in data and isinstance(data["label"], str):
                        label = data["label"]
                    if "draw_label" in data:
                        draw_label = bool(data["draw_label"])
            except (OSError, ValueError, TypeError):
                # Malformed user privacy file: fail safe with built-in defaults active.
                pass

        if src.get("POPOFF_PRIVACY_DISABLED", "").strip().lower() in ("1", "true", "yes", "on"):
            enabled = False
        if extra_cls := src.get("POPOFF_PRIVACY_CLASSES", "").strip():
            user_classes.extend(_split_csv(extra_cls))
        if extra_titles := src.get("POPOFF_PRIVACY_TITLES", "").strip():
            user_titles.extend(_split_csv(extra_titles))

        base_classes = list(DEFAULT_PRIVATE_CLASSES) if use_defaults else []
        base_titles = list(DEFAULT_PRIVATE_TITLES) if use_defaults else []
        return cls(
            enabled=enabled,
            classes=_norm_strings(base_classes + user_classes),
            titles=_norm_strings(base_titles + user_titles),
            class_regexes=_compile_regexes(class_regexes),
            title_regexes=_compile_regexes(title_regexes),
            exclude_classes=_norm_strings(exclude_classes),
            exclude_titles=_norm_strings(exclude_titles),
            label=label,
            draw_label=draw_label,
        )

    def is_private(self, client: Client | None) -> bool:
        if not self.enabled or client is None:
            return False
        cls_low = (client.cls or "").strip().lower()
        title_low = (client.title or "").strip().lower()
        if cls_low and any(ex in cls_low for ex in self.exclude_classes):
            return False
        if title_low and any(ex in title_low for ex in self.exclude_titles):
            return False
        if cls_low:
            if any(pat in cls_low for pat in self.classes):
                return True
            if any(rx.search(client.cls) for rx in self.class_regexes):
                return True
        if title_low:
            if any(pat in title_low for pat in self.titles):
                return True
            if any(rx.search(client.title) for rx in self.title_regexes):
                return True
        return False


def _norm_special_name(name: str) -> str:
    s = (name or "").strip()
    if not s:
        return ""
    return s if s.startswith("special:") else f"special:{s}"


def _active_special_workspaces(ipc: Any, monitors: Sequence[Monitor]) -> tuple[dict[str, str], bool]:
    """Return ``({monitor_name: 'special:...'}, known)`` for currently visible Hyprland special workspaces (scratchpads).

    Inspects ``getattr(mon, 'special_workspace', '')`` first and, when ``ipc`` exposes ``json('monitors')`` (like
    ``HyprIPC``), queries live ``specialWorkspace`` fields without modifying ``hypr/ipc.py`` or ``core/types.py``.
    ``known=False`` signals a live IPC error so callers can fail safe (redact rather than leak).
    """
    specials: dict[str, str] = {}
    for m in monitors:
        sp = _norm_special_name(str(getattr(m, "special_workspace", "") or ""))
        if sp:
            specials[m.name] = sp

    raw_json = getattr(ipc, "json", None)
    if callable(raw_json):
        try:
            raw_mons = raw_json("monitors")
        except Exception:  # noqa: BLE001 - transient IPC failure: fail safe for special workspaces
            return specials, False
        if isinstance(raw_mons, list):
            for rm in raw_mons:
                if not isinstance(rm, dict):
                    continue
                mname = str(rm.get("name") or "")
                sw = rm.get("specialWorkspace")
                if not mname or not isinstance(sw, dict):
                    continue
                sw_name = str(sw.get("name") or "").strip()
                sw_id = int(sw.get("id") or 0)
                if sw_name or sw_id != 0:
                    specials[mname] = _norm_special_name(sw_name or str(sw_id))
    return specials, True


def _client_is_visible(
    client: Client,
    inter: GRect,
    monitors: Sequence[Monitor],
    specials_by_mon: dict[str, str] | None = None,
    specials_known: bool = True,
) -> bool:
    """True when ``client`` is on the active workspace or visible special workspace (scratchpad) of the monitor
    holding ``inter``.

    If monitor fixtures do not report ``active_workspace`` (empty string), fall back to treating mapped clients as
    visible so minimal unit-test layouts remain compatible.
    """
    if not monitors:
        return True
    mon = next((m for m in monitors if m.rect.contains(inter.center)), None)
    if mon is None:
        mon = next((m for m in monitors if m.rect.intersect(inter) is not None), None)
    if mon is None or not client.workspace:
        return True
    ws = client.workspace.strip()
    if ws.startswith("special:"):
        if mon.active_workspace and ws == mon.active_workspace:
            return True
        if not specials_known:
            return True  # fail safe if live specialWorkspace query failed
        sp = (specials_by_mon or {}).get(mon.name, "")
        if sp:
            return _norm_special_name(ws) == sp
        # Monitor reports an active workspace and no matching specialWorkspace is open -> hidden scratchpad
        if mon.active_workspace or specials_by_mon is not None:
            return False
        return True
    if not mon.active_workspace:
        return True
    return ws == mon.active_workspace


def redact_image(
    im: Image.Image,
    crop: GRect,
    regions: Sequence[GRect],
    *,
    fill_rgb: tuple[int, int, int] = DEFAULT_MASK_RGB,
    label: str = "REDACTED",
    draw_label: bool = True,
) -> Image.Image:
    """Paint solid dark boxes over ``regions`` (global logical rects) inside upright ``im`` (covering ``crop``).

    Uses ``floor``/``ceil`` bounds when projecting logical coordinates to image pixels so fractional scaling or
    downscaling can never leave an unmasked 1 px edge sliver of a private window.
    """
    if not regions or crop.w <= 0 or crop.h <= 0:
        return im
    if im.mode != "RGB" or getattr(im, "readonly", 0):
        im = im.convert("RGB")
    w, h = im.size
    if w <= 0 or h <= 0:
        return im
    sx = w / crop.w
    sy = h / crop.h
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default() if (draw_label and label) else None
    for reg in regions:
        inter = crop.intersect(reg)
        if inter is None:
            continue
        x0 = max(0, min(w - 1, int(math.floor((inter.x - crop.x) * sx))))
        y0 = max(0, min(h - 1, int(math.floor((inter.y - crop.y) * sy))))
        x1 = max(x0 + 1, min(w, int(math.ceil((inter.x2 - crop.x) * sx))))
        y1 = max(y0 + 1, min(h, int(math.ceil((inter.y2 - crop.y) * sy))))
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=fill_rgb)
        if draw_label and label and font is not None:
            bw, bh = x1 - x0, y1 - y0
            if bw >= 68 and bh >= 20:
                try:
                    tb = draw.textbbox((0, 0), label, font=font)
                    tw, th = tb[2] - tb[0], tb[3] - tb[1]
                except Exception:  # noqa: BLE001
                    tw, th = len(label) * 6, 10
                if tw + 8 <= bw and th + 6 <= bh:
                    tx = x0 + (bw - tw) // 2
                    ty = y0 + (bh - th) // 2
                    draw.text((tx, ty), label, fill=DEFAULT_LABEL_RGB, font=font)
    return im


class FrameRedactor:
    """Queries live Hyprland windows and redacts any visible private window overlapping a capture crop."""

    def __init__(
        self,
        ipc: Any | None = None,
        *,
        policy: PrivacyPolicy | None = None,
        config_path: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.ipc = ipc
        self._explicit_policy = policy
        self._env = env
        self._config_path = config_path if config_path is not None else default_privacy_config_path(env)
        self._cached_sig: tuple[bool, int, int] | None = None
        self._cached_policy: PrivacyPolicy | None = policy
        self.last_redacted_rects: list[GRect] = []

    @property
    def policy(self) -> PrivacyPolicy:
        if self._explicit_policy is not None:
            return self._explicit_policy
        try:
            st = self._config_path.stat()
            sig = (True, st.st_mtime_ns, st.st_size)
        except OSError:
            sig = (False, 0, 0)
        if self._cached_policy is None or sig != self._cached_sig:
            self._cached_policy = PrivacyPolicy.load(self._config_path, self._env)
            self._cached_sig = sig
        return self._cached_policy

    def visible_private_rects(self, crop: GRect, layout: Layout | None = None) -> list[GRect]:
        pol = self.policy
        if not pol.enabled or self.ipc is None or crop.w <= 0 or crop.h <= 0:
            self.last_redacted_rects = []
            return []
        try:
            clients = self.ipc.clients()
        except Exception:  # noqa: BLE001 - Hyprland restarting or transient IPC error: fail closed (never leak pixels)
            self.last_redacted_rects = [crop]
            return [crop]
        monitors: Sequence[Monitor] = ()
        if layout is not None:
            monitors = layout.monitors
        else:
            try:
                monitors = self.ipc.monitors()
            except Exception:  # noqa: BLE001
                monitors = ()
        rects: list[GRect] = []
        specials_by_mon: dict[str, str] | None = None
        specials_known = True
        for c in clients:
            if c.rect.w <= 0 or c.rect.h <= 0:
                continue
            inter = crop.intersect(c.rect)
            if inter is None:
                continue
            if not pol.is_private(c):
                continue
            if (c.workspace or "").strip().startswith("special:") and specials_by_mon is None:
                specials_by_mon, specials_known = _active_special_workspaces(self.ipc, monitors)
            if not _client_is_visible(c, inter, monitors, specials_by_mon, specials_known):
                continue
            rects.append(inter)
        self.last_redacted_rects = rects
        return rects

    def mask_image(
        self,
        im: Image.Image,
        crop: GRect,
        regions: Sequence[GRect],
        *,
        draw_label: bool = True,
    ) -> Image.Image:
        pol = self.policy
        return redact_image(
            im,
            crop,
            regions,
            fill_rgb=pol.fill_rgb,
            label=pol.label,
            draw_label=draw_label and pol.draw_label,
        )
