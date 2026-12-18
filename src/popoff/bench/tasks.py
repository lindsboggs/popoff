"""Bench tasks over the frozen Lane A corpus.

Decision tasks name their answer by (role, name, row-context) so they survive candidate renumbering between captures;
``expect=()`` means the correct answer is NONE (the element is not in the AT-SPI list -> escalate to Tier 2).
Vision tasks carry ground truth as: a canvas tool key (exact, from the page's own geometry), an AT-SPI match (Qt and
Chrome page content: verified pixel-exact by overlay), or a hand-labeled rect in *image* pixels of the frozen frame
(Blender: zero AT-SPI; zenity: GTK4 extents are off by 12-34 px so AT-SPI can't be ground truth).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..core.types import Candidate, GRect
from .corpus import Snapshot


@dataclass(frozen=True)
class Match:
    name: str
    role: str = ""
    ctx: str = ""  # substring of the candidate's row context

    def ok(self, c: Candidate) -> bool:
        return (c.name == self.name and (not self.role or c.role == self.role)
                and (not self.ctx or self.ctx in c.context))


@dataclass(frozen=True)
class DecisionTask:
    id: str
    snap: str
    instruction: str
    expect: tuple[Match, ...] = ()  # empty: NONE is correct

    @property
    def is_none(self) -> bool:
        return not self.expect

    def answers(self, snap: Snapshot) -> set[int]:
        ids = {c.id for c in snap.candidates if any(m.ok(c) for m in self.expect)}
        if self.expect and not ids:
            raise LookupError(f"task {self.id}: no candidate in {snap.name} matches {self.expect}")
        return ids


@dataclass(frozen=True)
class VisionTask:
    id: str
    snap: str
    instruction: str
    tool: str = ""  # canvas tool key
    atspi: Match | None = None
    img_rect: tuple[int, int, int, int] | None = None  # x, y, w, h in the frozen frame's image pixels

    @property
    def is_none(self) -> bool:
        return not (self.tool or self.atspi or self.img_rect)

    def target(self, snap: Snapshot) -> GRect | None:
        if self.tool:
            return GRect(*snap.extra["canvas_tools"][self.tool])
        if self.atspi is not None:
            hits = [c.rect for c in snap.candidates if self.atspi.ok(c)]
            if len(hits) != 1:
                raise LookupError(f"task {self.id}: {len(hits)} AT-SPI matches for {self.atspi}")
            return hits[0]
        if self.img_rect is not None:
            x, y, w, h = self.img_rect
            return snap.frame.rect_to_global(x, y, x + w, y + h)
        return None


M = Match
DECISION_TASKS: list[DecisionTask] = [
    # chrome-form (Chromium page content)
    DecisionTask("form-save", "chrome-form", "save my changes", (M("Save changes", "button"),)),
    DecisionTask("form-darkmode", "chrome-form", "turn off dark mode", (M("Dark mode", "check box"),)),
    DecisionTask("form-billing", "chrome-form", "go to billing", (M("Billing", "link"),)),
    DecisionTask("form-daily", "chrome-form", "set the digest to daily", (M("Daily", "radio button"),)),
    DecisionTask("form-delete", "chrome-form", "delete my account", (M("Delete account", "button"),)),
    DecisionTask("form-name", "chrome-form", "click the display name field", (M("Display name", "entry"),)),
    DecisionTask("form-bell", "chrome-form", "show my notifications", (M("Notifications", "button"),)),
    DecisionTask("form-signout", "chrome-form", "sign me out", (M("Sign out", "button"),)),
    DecisionTask("form-beta", "chrome-form", "join the beta", (M("Join the beta program", "check box"),)),
    DecisionTask("form-export", "chrome-form", "export my data", (M("Export my data", "button"),)),
    DecisionTask("form-lang", "chrome-form", "change the language", (M("Language", "combo box"),)),
    DecisionTask("form-reload", "chrome-form", "reload the page", (M("Reload", "button"),)),
    DecisionTask("form-help", "chrome-form", "open the help center", (M("Help center", "link"),)),
    # ambiguous by construction: Chrome's own bookmark star is also "the star icon" (all deciders split ~50/50)
    DecisionTask("form-star", "chrome-form", "click the star icon", (M("★", "button"), M("Bookmark this tab"))),
    # chrome-files (18 identical "Open" links / "Share" buttons: needs row context)
    DecisionTask("files-open-notes", "chrome-files", "open meeting-notes.md", (M("Open", "link", "meeting-notes.md"),)),
    DecisionTask("files-share-invoice", "chrome-files", "share the invoice",
                 (M("Share", "button", "invoice-0412.pdf"),)),
    DecisionTask("files-select-roadmap", "chrome-files", "select the roadmap file",
                 (M("Select roadmap.pptx", "check box"),)),
    DecisionTask("files-newfolder", "chrome-files", "create a new folder", (M("New folder", "button"),)),
    DecisionTask("files-sort", "chrome-files", "sort by date", (M("Sort by date", "button"),)),
    DecisionTask("files-filter", "chrome-files", "filter the files", (M("Filter files", "entry"),)),
    DecisionTask("files-share-photos", "chrome-files", "share the holiday photos",
                 (M("Share", "button", "holiday-photos.zip"),)),
    DecisionTask("files-upload", "chrome-files", "upload a file", (M("Upload", "button"),)),
    # qt-omacalc (Qt)
    DecisionTask("calc-7", "qt-omacalc", "press seven", (M("7", "button"),)),
    DecisionTask("calc-div", "qt-omacalc", "divide", (M("Divide", "button"),)),
    DecisionTask("calc-ac", "qt-omacalc", "clear the calculator", (M("All clear", "button"),)),
    DecisionTask("calc-eq", "qt-omacalc", "equals", (M("Equals", "button"),)),
    DecisionTask("calc-bksp", "qt-omacalc", "delete the last digit", (M("Backspace", "button"),)),
    # gtk-zenity-forms (GTK4)
    DecisionTask("zen-email", "gtk-zenity-forms", "type in the email field", (M("Email", "text"),)),
    DecisionTask("zen-add", "gtk-zenity-forms", "add the contact", (M("Add contact", "button"),)),
    DecisionTask("zen-discard", "gtk-zenity-forms", "discard this", (M("Discard", "button"),)),
    DecisionTask("zen-group", "gtk-zenity-forms", "choose a group",
                 (M("Group", "combo box"), M("Group", "toggle button"))),
    DecisionTask("zen-last", "gtk-zenity-forms", "the last name box", (M("Last name", "text"),)),
    # NONE: the element does not exist in the AT-SPI list
    DecisionTask("none-form-cart", "chrome-form", "open the shopping cart"),
    DecisionTask("none-form-video", "chrome-form", "play the video"),
    DecisionTask("none-files-docx", "chrome-files", "open quarterly-report.docx"),
    DecisionTask("none-files-trash", "chrome-files", "empty the trash"),
    DecisionTask("none-calc-sqrt", "qt-omacalc", "take the square root"),
    DecisionTask("none-calc-sci", "qt-omacalc", "switch to scientific mode"),
    DecisionTask("none-zen-photo", "gtk-zenity-forms", "attach a photo"),
    DecisionTask("none-zen-phone", "gtk-zenity-forms", "enter the phone number"),
    # NONE on a zero-a11y canvas: the right answer is to escalate to vision
    DecisionTask("none-canvas-eraser", "chrome-canvas", "select the eraser tool"),
    DecisionTask("none-canvas-red", "chrome-canvas", "pick the red color"),
]

V = VisionTask
VISION_TASKS: list[VisionTask] = [
    # chrome-canvas: tools drawn on <canvas>, zero AT-SPI
    V("cv-brush", "chrome-canvas", "select the brush", tool="tool-brush"),
    V("cv-eraser", "chrome-canvas", "switch to the eraser", tool="tool-eraser"),
    V("cv-fill", "chrome-canvas", "use the fill bucket", tool="tool-fill"),
    V("cv-text", "chrome-canvas", "add text", tool="tool-text"),
    V("cv-undo", "chrome-canvas", "undo", tool="tool-undo"),
    V("cv-redo", "chrome-canvas", "redo that", tool="tool-redo"),
    V("cv-zin", "chrome-canvas", "zoom in", tool="tool-zoom-in"),
    V("cv-zout", "chrome-canvas", "zoom out", tool="tool-zoom-out"),
    V("cv-red", "chrome-canvas", "pick red", tool="tool-red"),
    V("cv-blue", "chrome-canvas", "choose the blue color", tool="tool-blue"),
    V("cv-yellow", "chrome-canvas", "yellow", tool="tool-yellow"),
    V("cv-black", "chrome-canvas", "black paint", tool="tool-black"),
    V("cv-layers", "chrome-canvas", "open layers", tool="tool-layers"),
    V("cv-export", "chrome-canvas", "export as PNG", tool="tool-export"),
    # blender: zero AT-SPI, hand-labeled on the frozen 1144x1280 frame (1262x1412 window)
    V("bl-file", "blender", "open the File menu", img_rect=(24, 2, 26, 20)),
    V("bl-render", "blender", "open the Render menu", img_rect=(88, 2, 42, 20)),
    V("bl-modeling", "blender", "switch to the Modeling workspace", img_rect=(290, 2, 55, 20)),
    V("bl-cube", "blender", "select the Cube in the outliner", img_rect=(997, 104, 48, 16)),
    V("bl-light", "blender", "select the light", img_rect=(997, 123, 48, 16)),
    V("bl-play", "blender", "press play", img_rect=(430, 1173, 17, 16)),
    V("bl-end", "blender", "set the end frame", img_rect=(810, 1172, 65, 17)),
    V("bl-jumpend", "blender", "jump to the last frame", img_rect=(468, 1173, 16, 16)),
    V("bl-move", "blender", "pick the move tool", img_rect=(10, 147, 35, 30)),
    V("bl-rotate", "blender", "use the rotate tool", img_rect=(10, 178, 35, 30)),
    V("bl-measure", "blender", "use the measure tool", img_rect=(10, 308, 35, 30)),
    V("bl-manual", "blender", "open the manual", img_rect=(578, 664, 65, 19)),
    V("bl-vse", "blender", "start a new video editing project", img_rect=(374, 764, 90, 19)),
    V("bl-recover", "blender", "recover the last session", img_rect=(374, 831, 125, 19)),
    # zenity (GTK4): hand-labeled, frame is 1:1
    V("zen-email", "gtk-zenity-forms", "click the email field", img_rect=(120, 201, 148, 32)),
    V("zen-group", "gtk-zenity-forms", "pick a group", img_rect=(120, 241, 148, 32)),
    V("zen-add", "gtk-zenity-forms", "add the contact", img_rect=(24, 302, 252, 44)),
    V("zen-discard", "gtk-zenity-forms", "discard", img_rect=(24, 358, 252, 44)),
    V("zen-last", "gtk-zenity-forms", "the last name field", img_rect=(120, 161, 148, 32)),
    # qt / chrome page content: AT-SPI rects verified pixel-exact
    V("calc-7", "qt-omacalc", "press 7", atspi=M("7", "button")),
    V("calc-eq", "qt-omacalc", "the equals button", atspi=M("Equals", "button")),
    V("calc-mul", "qt-omacalc", "multiply", atspi=M("Multiply", "button")),
    V("form-save", "chrome-form", "save my changes", atspi=M("Save changes", "button")),
    V("form-star", "chrome-form", "click the star icon", atspi=M("★", "button")),
    V("form-bell", "chrome-form", "the notifications bell", atspi=M("Notifications", "button")),
    # NONE: not on screen -> must answer found=false
    V("none-cv-gear", "chrome-canvas", "open the settings gear"),
    V("none-form-eraser", "chrome-form", "select the eraser tool"),
    V("none-calc-sqrt", "qt-omacalc", "the square root button"),
    V("none-zen-phone", "gtk-zenity-forms", "the phone number field"),
    V("none-bl-spotify", "blender", "open the Spotify playlist"),
]
