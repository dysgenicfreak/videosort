from __future__ import annotations

import contextlib
from typing import Any, ClassVar

from textual._loop import loop_from_index
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import Footer, Input, Label, ListItem, ListView, Static

from .theme import (
    ALERT as VEC_ALERT,
    ALERT_DIM as VEC_ALERT_DIM,
    GROUND as VEC_GROUND,
    INVERSE as VEC_INVERSE,
    LINE as VEC_LINE,
    LINE_BRIGHT as VEC_LINE_BRIGHT,
    PANEL as VEC_PANEL,
    PHOSPHOR as VEC_PHOSPHOR,
    PHOSPHOR_DIM as VEC_PHOSPHOR_DIM,
    TEXT as VEC_TEXT,
    TEXT_DIM as VEC_TEXT_DIM,
)

_PIXELS = "█"
_GLYPHS: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "11111", "10001", "10001"),
    "E": ("11111", "10000", "11110", "10000", "11111"),
    "G": ("01111", "10000", "10111", "10001", "01111"),
    "I": ("11111", "00100", "00100", "00100", "11111"),
    "M": ("10001", "11011", "10101", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "01110"),
    "R": ("11110", "10001", "11110", "10100", "10011"),
    "S": ("01111", "10000", "01110", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100"),
    ">": ("10000", "01000", "00100", "01000", "10000"),
    "_": ("00000", "00000", "00000", "00000", "11111"),
    " ": ("000", "000", "000", "000", "000"),
}


def pixel_banner(text: str) -> str:
    """Render text as a 5-row block-pixel glyph banner."""
    rows = ["", "", "", "", ""]
    for char in text.upper():
        glyph = _GLYPHS.get(char, _GLYPHS[" "])
        for row_index, bits in enumerate(glyph):
            rows[row_index] += "".join(_PIXELS if bit == "1" else " " for bit in bits) + " "
    return "\n".join(row.rstrip() for row in rows)


WORKFLOWS = (
    ("sort", "Sort videos", "Classify and move clear matches", "/sort"),
    ("preview", "Preview a sort", "See proposed destinations first", "/preview"),
    ("rename", "Rename videos", "Review clearer filename suggestions", "/rename"),
    ("subfolders", "Sort into subfolders", "Use existing nested folders", "/subfolders"),
    ("reclassify", "Reclassify videos", "Try another category set", "/reclassify"),
    ("descriptions", "Category descriptions", "Define what belongs in each folder", "/descriptions"),
    ("undo", "Undo a run", "Restore recent file moves or renames", "/undo"),
    ("settings", "Settings", "Model, confidence, batch, and workers", "/settings"),
    ("quit", "Exit", "Close Video Sorter", "/exit"),
)

DESTRUCTIVE_ACTIONS = {"undo", "sort"}

WORKFLOW_HOTKEYS = {str(i): action for i, (action, *_rest) in enumerate(WORKFLOWS, 1) if i <= 9}

WORKFLOW_TEXT = {
    action: " ".join((title, detail, command)).casefold()
    for action, title, detail, command in WORKFLOWS
}

WORKFLOW_TITLES = {action: title for action, title, _detail, _command in WORKFLOWS}


def resolve_command(raw: str) -> tuple[str | None, str]:
    """
    Matches free-typed input (number, id, title prefix, /command, or substring)
    to one workflow. Returns (action, error); error is empty when matched.
    """
    query = raw.strip()
    if not query:
        return None, ""
    if query in WORKFLOW_HOTKEYS:
        return WORKFLOW_HOTKEYS[query], ""
    key = query.casefold().lstrip("/")
    if key in WORKFLOW_TEXT:
        return key, ""
    prefix_matches = [
        action for action, title, _detail, command in WORKFLOWS
        if title.casefold().startswith(key) or command.lstrip("/").startswith(key)
    ]
    if len(prefix_matches) == 1:
        return prefix_matches[0], ""
    if len(prefix_matches) > 1:
        return None, f"ambiguous: {', '.join(WORKFLOW_TITLES[a] for a in prefix_matches)}"
    substring_matches = [action for action, text in WORKFLOW_TEXT.items() if key in text]
    if len(substring_matches) == 1:
        return substring_matches[0], ""
    if len(substring_matches) > 1:
        return None, f"ambiguous: {', '.join(WORKFLOW_TITLES[a] for a in substring_matches)}"
    return None, f"no match for '{query}'"


class WrappingListView(ListView):
    """ListView whose cursor wraps around and skips disabled or hidden items."""

    def action_cursor_down(self) -> None:
        if self.index is None:
            for idx, item in enumerate(self._nodes):
                if item.display and not item.disabled:
                    self.index = idx
                    break
            return
        for index, item in loop_from_index(self._nodes, self.index, wrap=True):
            if item.display and not item.disabled:
                self.index = index
                break

    def action_cursor_up(self) -> None:
        if self.index is None:
            for idx in range(len(self._nodes) - 1, -1, -1):
                item = self._nodes[idx]
                if item.display and not item.disabled:
                    self.index = idx
                    break
            return
        for index, item in loop_from_index(self._nodes, self.index, direction=-1, wrap=True):
            if item.display and not item.disabled:
                self.index = index
                break


class ConfirmDialog(ModalScreen[bool]):
    """Gates an irreversible action behind an explicit confirmation."""

    CSS = f"""
    ConfirmDialog {{
        align: center middle;
        background: {VEC_GROUND} 85%;
    }}

    #confirm-box {{
        width: 56;
        height: 10;
        padding: 1 2;
        border: heavy {VEC_ALERT};
        background: {VEC_PANEL};
    }}

    #confirm-title {{
        height: 2;
        color: {VEC_ALERT};
        text-style: bold;
    }}

    #confirm-body {{
        height: 3;
        color: {VEC_TEXT};
    }}

    #confirm-hint {{
        height: 1;
        color: {VEC_ALERT_DIM};
        text-align: right;
        text-style: bold;
    }}
    """
    BINDINGS: ClassVar = [
        ("escape", "cancel", "Cancel"),
        ("y", "confirm", "Confirm"),
        ("Y", "confirm", "Confirm"),
        ("enter", "confirm", "Confirm"),
        ("n", "cancel", "Cancel"),
        ("N", "cancel", "Cancel"),
    ]

    def __init__(self, title: str, body: str) -> None:
        super().__init__()
        self._title = title
        self._body = body

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            yield Static(self._title, id="confirm-title", markup=False)
            yield Static(self._body, id="confirm-body", markup=False)
            yield Static("[Y / Enter] Confirm   [N / Esc] Cancel", id="confirm-hint", markup=False)

    def action_confirm(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)


class CommandPalette(ModalScreen[str | None]):
    """Fuzzy search over the operations list."""

    CSS = f"""
    CommandPalette {{
        align: center middle;
        background: {VEC_GROUND} 75%;
    }}

    #palette {{
        width: 74;
        height: 25;
        padding: 1 2;
        border: solid {VEC_LINE_BRIGHT};
        background: {VEC_PANEL};
    }}

    #palette-title {{
        height: 2;
        color: {VEC_PHOSPHOR};
        text-style: bold;
    }}

    #command-filter {{
        margin-bottom: 1;
        border: tall {VEC_LINE};
        background: {VEC_GROUND};
        color: {VEC_TEXT};
    }}

    #command-options {{
        height: 1fr;
        border: none;
        background: transparent;
    }}

    #command-options > ListItem {{
        height: 1;
        padding: 0 1;
        color: {VEC_TEXT_DIM};
        background: transparent;
    }}

    #command-options > ListItem.--highlight {{
        color: {VEC_INVERSE};
        background: {VEC_PHOSPHOR};
        text-style: bold;
    }}

    #palette-hint {{
        height: 1;
        color: {VEC_TEXT_DIM};
        text-align: right;
    }}

    #no-results {{
        height: 2;
        color: {VEC_ALERT};
        content-align: center middle;
    }}
    """
    BINDINGS: ClassVar = [
        ("escape", "cancel", "Close"),
        ("up", "list_up", ""),
        ("down", "list_down", ""),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="palette"):
            yield Static("Search operations", id="palette-title")
            yield Input(placeholder="type to filter...", id="command-filter")
            yield WrappingListView(
                *[
                    ListItem(
                        Label(f"{title}   ·   {detail}   {command}"),
                        id=f"command-{action}",
                    )
                    for action, title, detail, command in WORKFLOWS
                ],
                id="command-options",
            )
            yield Static("type to filter · ↑/↓ move · enter select · esc close", id="palette-hint")
            yield Static("No matches", id="no-results")

    def on_mount(self) -> None:
        self.query_one("#no-results", Static).display = False
        self.query_one(Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "command-filter":
            return
        query = event.value.strip().casefold().lstrip("/")
        options = self.query_one("#command-options", ListView)
        first_visible: int | None = None
        for index, item in enumerate(options.children):
            action = (item.id or "").removeprefix("command-")
            item.display = query in WORKFLOW_TEXT.get(action, "")
            if item.display and first_visible is None:
                first_visible = index
        options.index = first_visible
        self.query_one("#no-results", Static).display = first_visible is None

    def on_input_submitted(self, event: Input.Submitted) -> None:
        options = self.query_one("#command-options", ListView)
        if options.index is not None:
            item = options.children[options.index]
            if item.display and item.id:
                self.dismiss(item.id.removeprefix("command-"))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "command-options" and event.item.id:
            self.dismiss(event.item.id.removeprefix("command-"))

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_list_up(self) -> None:
        self.query_one("#command-options", WrappingListView).action_cursor_up()

    def action_list_down(self) -> None:
        self.query_one("#command-options", WrappingListView).action_cursor_down()


class VideoSorterApp(App[str]):
    # Disable Textual's built-in palette so ctrl+p opens CommandPalette instead.
    ENABLE_COMMAND_PALETTE = False

    CSS = f"""
    Screen {{
        background: {VEC_GROUND};
        color: {VEC_TEXT};
    }}

    Footer {{
        height: 1;
        background: {VEC_GROUND};
        color: {VEC_TEXT_DIM};
    }}

    #shell {{
        height: 1fr;
        padding: 1 2;
    }}

    #header {{
        height: auto;
        margin-bottom: 1;
    }}

    #badge {{
        width: auto;
        height: auto;
        padding: 0 1;
        margin-right: 2;
        border: solid {VEC_PHOSPHOR_DIM};
        color: {VEC_PHOSPHOR};
        text-style: bold;
    }}

    #header-text {{
        width: 1fr;
        height: auto;
    }}

    #title-line {{
        height: 1;
        color: {VEC_TEXT};
        text-style: bold;
    }}

    #subtitle {{
        height: 1;
        color: {VEC_TEXT_DIM};
    }}

    #hero-copy {{
        height: 1;
        color: {VEC_TEXT_DIM};
    }}

    #columns {{
        height: 1fr;
    }}

    #col-left {{
        width: 2fr;
        height: auto;
        padding-right: 2;
    }}

    #col-right {{
        width: 1fr;
        height: auto;
        padding-left: 2;
        border-left: solid {VEC_LINE_BRIGHT};
    }}

    .section-label {{
        height: 1;
        color: {VEC_TEXT_DIM};
        text-style: bold;
    }}

    .block {{
        height: auto;
        margin-top: 1;
        border-top: solid {VEC_LINE_BRIGHT};
        padding-top: 1;
    }}

    .block-first {{
        height: auto;
    }}

    #workflow-list {{
        height: auto;
        border: none;
        background: transparent;
        padding: 0;
    }}

    #workflow-list > ListItem {{
        height: 1;
        padding: 0 1;
        background: transparent;
        color: {VEC_TEXT_DIM};
    }}

    #workflow-list > ListItem.--highlight {{
        color: {VEC_INVERSE};
        background: {VEC_PHOSPHOR};
        text-style: bold;
    }}

    #workflow-list > ListItem.destructive.--highlight {{
        background: {VEC_ALERT};
    }}

    #command-input {{
        margin-top: 1;
        border: tall {VEC_LINE};
        background: {VEC_GROUND};
        color: {VEC_TEXT};
    }}

    #command-input:focus {{
        border: tall {VEC_PHOSPHOR_DIM};
    }}

    #command-error {{
        height: 1;
        color: {VEC_ALERT};
        display: none;
    }}

    .status-line {{
        height: 1;
        color: {VEC_TEXT};
    }}

    .status-line.warn {{
        color: {VEC_PHOSPHOR_DIM};
        text-style: bold;
    }}

    .status-note {{
        height: 1;
        color: {VEC_TEXT_DIM};
    }}

    .flow-copy {{
        color: {VEC_TEXT};
    }}

    #help-block {{
        display: none;
    }}
    """
    BINDINGS: ClassVar = [
        ("ctrl+p", "open_commands", "Search"),
        ("/", "open_commands", "Search"),
        ("?", "toggle_help", "Help"),
        ("q", "quit_app", "Exit"),
        ("up", "list_up", ""),
        ("down", "list_down", ""),
        *[(key, f"jump('{action}')", "") for key, action in WORKFLOW_HOTKEYS.items()],
    ]

    show_help: reactive[bool] = reactive(False)

    def __init__(self, settings: Any, last_action: str = "") -> None:
        super().__init__()
        self.settings = settings
        self.last_action = last_action

    def compose(self) -> ComposeResult:
        model = self.settings.model or "auto-detect"
        order = getattr(self.settings, "batch_order", "folder")
        if getattr(self.settings, "randomize_batch", False) and order == "folder":
            order = "random"
        sub_mode = getattr(self.settings, "subfolder_mode", "off")
        server_status = getattr(self.settings, "server_status", "") or "not checked (checked on run)"
        server_cls = "status-line" if getattr(self.settings, "server_status", "") else "status-line warn"

        with VerticalScroll(id="shell"):
            with Horizontal(id="header"):
                yield Static(pixel_banner(">_"), id="badge", markup=False)
                with Vertical(id="header-text"):
                    yield Static("VIDEO SORTER", id="title-line")
                    yield Static("terminal video organizer", id="subtitle")
                    yield Static(
                        "Select an operation, type a command below, or press / to search.",
                        id="hero-copy",
                    )
            with Horizontal(id="columns"):
                with Vertical(id="col-left"):
                    yield Static(
                        "OPERATIONS  [1-9] run · ctrl+p search · q exit", markup=False,
                        classes="section-label block-first",
                    )
                    yield WrappingListView(
                        *[
                            ListItem(
                                Label(f"[{index}] {title}", markup=False),
                                id=action,
                                classes="destructive" if action in DESTRUCTIVE_ACTIONS else "",
                            )
                            for index, (action, title, _detail, _command) in enumerate(WORKFLOWS, 1)
                        ],
                        id="workflow-list",
                    )
                    yield Input(
                        placeholder="type a command or number, enter to run",
                        id="command-input",
                    )
                    yield Static("", id="command-error", markup=False)
                    with Vertical(classes="block", id="help-block"):
                        yield Static(
                            "Sorting a video set\n"
                            "1  select SORT VIDEOS\n"
                            "2  add one or more source folders\n"
                            "3  select the category root\n"
                            "4  preview, then confirm the run\n\n"
                            "Folders are scanned recursively. Preview never moves files. "
                            "Uncertain matches go to review; possible duplicates go to a "
                            "review lane; videos with no fit stay in place. Only existing "
                            "category folders are used as destinations. Settings and model "
                            "keys stay on this machine.\n\n"
                            "? to close this panel",
                            classes="flow-copy",
                        )
                with Vertical(id="col-right"):
                    yield Static("STATUS", classes="section-label block-first")
                    yield Static("Model connection", classes="status-note")
                    yield Static(server_status, classes=server_cls, markup=False)
                    yield Static("Model", classes="status-note")
                    yield Static(model, classes="status-line", markup=False)
                    yield Static("Workers", classes="status-note")
                    yield Static(str(self.settings.workers), classes="status-line", markup=False)
                    yield Static("Batch", classes="status-note")
                    yield Static(f"{self.settings.batch_size} · {order}", classes="status-line", markup=False)
                    yield Static("Subfolders", classes="status-note")
                    yield Static(sub_mode, classes="status-line", markup=False)
                    copy_mode = "copy" if getattr(self.settings, "copy_instead_of_move", False) else "move"
                    yield Static("File handling", classes="status-note")
                    yield Static(copy_mode, classes="status-line", markup=False)
                    yield Static("change in SETTINGS", classes="status-note")
                    with Vertical(classes="block"):
                        yield Static("SPECS", classes="section-label")
                        for label, value in self._spec_lines():
                            if label:
                                yield Static(label, classes="status-note")
                            yield Static(value, classes="status-line", markup=False)
                    with Vertical(classes="block"):
                        yield Static("LAST RUN", classes="section-label")
                        yield Static(
                            self.last_action or "No operation run yet.",
                            classes="flow-copy",
                            markup=False,
                        )
        yield Footer()

    def _spec_lines(self) -> list[tuple[str, str]]:
        hw = getattr(self.settings, "hw", None)
        if hw is None:
            return [("specs", "not available")]
        pairs: list[tuple[str, str]] = [
            ("CPU", f"{hw.cpu_count} cores"),
            ("RAM", f"{hw.ram_total_mib / 1024:.1f} GiB" if hw.ram_total_mib else "unknown"),
        ]
        if hw.gpu_name:
            vram = (
                f"{hw.vram_free_mib}/{hw.vram_total_mib} MiB free"
                if hw.vram_free_mib is not None else "VRAM unknown"
            )
            pairs.append(("GPU", hw.gpu_name))
            pairs.append(("", vram))
        else:
            pairs.append(("GPU", "none detected"))
        return pairs

    def on_mount(self) -> None:
        self.query_one("#workflow-list", ListView).focus()
        self._apply_help_visibility()

    def watch_show_help(self, show_help: bool) -> None:
        self._apply_help_visibility()

    def _apply_help_visibility(self) -> None:
        with contextlib.suppress(NoMatches):
            self.query_one("#help-block").display = self.show_help

    def action_toggle_help(self) -> None:
        self.show_help = not self.show_help

    def action_list_up(self) -> None:
        self.query_one("#workflow-list", WrappingListView).action_cursor_up()

    def action_list_down(self) -> None:
        self.query_one("#workflow-list", WrappingListView).action_cursor_down()

    def _launch(self, action: str) -> None:
        if action in DESTRUCTIVE_ACTIONS:
            title = WORKFLOW_TITLES[action]
            self.push_screen(
                ConfirmDialog(f"Confirm: {title}", "This can move or rename files on disk. Continue?"),
                lambda confirmed, action=action: self._on_confirm(action, confirmed),
            )
            return
        self.exit(action)

    def _on_confirm(self, action: str, confirmed: bool) -> None:
        if confirmed:
            self.exit(action)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "workflow-list" and event.item.id:
            self._launch(event.item.id)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "command-input":
            return
        action, error = resolve_command(event.value)
        error_label = self.query_one("#command-error", Static)
        if action is None:
            error_label.update(error)
            error_label.display = bool(error)
            return
        error_label.display = False
        event.input.value = ""
        self._launch(action)

    def action_open_commands(self) -> None:
        self.push_screen(CommandPalette(), self._accept_command)

    def action_jump(self, action: str) -> None:
        self._launch(action)

    def _accept_command(self, action: str | None) -> None:
        if action:
            self._launch(action)

    def action_quit_app(self) -> None:
        self.exit("quit")
