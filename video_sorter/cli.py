"""
CLI entry point. Every path, folder name, and user preference is configured
at runtime; nothing is hardcoded.
"""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import os
import random
import shutil
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import requests
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from . import __version__, theme
from .classify import VisionServerUnreachable, probe_multi_image, suggest_filename
from .config import (
    AMBIGUOUS_SHARE_MIN_N,
    AMBIGUOUS_SHARE_WARN,
    API_KEY,
    BATCH_ORDERS,
    DEFAULT_MAX_SUBFOLDER_DEPTH,
    DIRECT_CONFIDENCE,
    FLAT_SUBFOLDER_LIMIT,
    LM_URL,
    MAX_VIDEO_DURATION_S,
    MODEL,
    SESSION,
    SUBFOLDER_MODES,
    FolderSortConfig,
    RenameConfig,
    RunConfig,
    application_state_dir,
)
from .controls import RunControls
from .fs_ops import (
    RECOGNIZED_EXTS,
    collision_safe,
    descriptions_path_for,
    get_categories,
    get_folder_paths,
    is_meaningful_filename,
    load_folder_descriptions,
    make_safe_filename,
    safe_category_name,
    save_folder_descriptions,
)
from .hardware import FfmpegMissing, detect as detect_hardware, require_ffmpeg
from .logs import (
    append_jsonl,
    append_log,
    load_resume_state,
    load_retry_queue,
    prune_resume_log,
    rotate_run_log,
    write_retry_queue,
)
from .run import FAST_PX, SortRun
from .tui import WORKFLOWS, VideoSorterApp
from .video_ops import (
    TempArena,
    build_sheet,
    classify_frames_fast,
    frame_count_for_duration,
    install_cleanup_hooks,
    probe,
    sweep_orphan_temp,
)

CYAN = "choice"
GREEN = "good"
YELLOW = "warn"
RED = "bad"
DIM = "dim"
BOLD = "bold"

console = Console(
    highlight=False,
    theme=Theme(theme.RICH_THEME_STYLES),
)

_ANSI_TO_RICH = {
    CYAN: "choice",
    GREEN: "good",
    YELLOW: "warn",
    RED: "bad",
    DIM: "dim",
    BOLD: "bold",
}


def cprint(color: str, msg: str) -> None:
    console.print(msg, style=_ANSI_TO_RICH.get(color))


def ask(label: str, default: str = "") -> str:
    val = Prompt.ask(
        f"  [choice]» {label}[/choice]",
        default=default,
        console=console,
        show_default=bool(default),
    )
    return val.strip() if val else default


def ask_yes_no(label: str, default: bool = False) -> bool:
    return Confirm.ask(f"  [choice]» {label}[/choice]", default=default, console=console)


def ask_path(
    label: str,
    must_exist: bool = True,
    default: str = "",
    must_be_dir: bool = True,
) -> Path:
    """Returns a path that satisfies the requested existence and type checks."""
    while True:
        raw = ask(label, default)
        if not raw:
            cprint(RED, "  Enter a folder path.")
            continue
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
            raw = raw[1:-1]
        p = Path(raw).expanduser()
        if not must_exist:
            return p
        if not p.exists():
            cprint(RED, f"  Not found: {p}")
            continue
        if must_be_dir and not p.is_dir():
            cprint(RED, f"  Not a folder: {p}")
            continue
        return p


def ask_directories(label: str) -> list[Path]:
    console.print(
        "  [muted]Enter one folder path at a time. Choose Yes to add another "
        "folder; each selected folder is scanned recursively.[/muted]"
    )
    paths: list[Path] = []
    while True:
        path = ask_path(f"{label} {len(paths) + 1}")
        resolved = path.resolve()
        if any(existing.resolve() == resolved for existing in paths):
            cprint(YELLOW, "  That folder is already selected.")
        else:
            paths.append(path)
        if not ask_yes_no("Add another folder", default=False):
            return paths


def ask_int(label: str, lo: int, hi: int, default: int) -> int:
    while True:
        v = IntPrompt.ask(f"  [choice]{label}[/choice]", default=default, console=console)
        if lo <= v <= hi:
            return v
        cprint(RED, f"  {lo} to {hi}.")


def _header(title: str) -> None:
    console.print()
    heading = Text.assemble(
        ("\u2666 ", "accent"),
        (title.upper(), "brand"),
        ("   ·   VIDEO SORTER", "muted"),
    )
    console.print(heading)
    console.print(Text("\u2500" * min(console.width, 80), style="line"))


class Settings:
    def __init__(self, hw) -> None:
        self.hw = hw
        self.arena: TempArena | None = None
        self.lm_url = LM_URL
        self.model = MODEL
        self.api_key = API_KEY
        self.workers = hw.recommended_workers
        self.decode_threads = hw.recommended_video_decode_threads
        self.confidence_threshold = DIRECT_CONFIDENCE
        self.subfolder_mode = "off"
        self.max_subfolder_depth = DEFAULT_MAX_SUBFOLDER_DEPTH
        self.batch_size = 50
        self.chunk_size = 0
        self.per_folder_cap = 0
        self.batch_order = "folder"
        self.randomize_batch = False
        self.copy_instead_of_move = False
        self.max_video_duration_s = MAX_VIDEO_DURATION_S
        self.multi_image = False
        self.server_status = ""

    @property
    def use_child_folders(self) -> bool:
        return self.subfolder_mode != "off"

    @use_child_folders.setter
    def use_child_folders(self, enabled: bool) -> None:
        self.subfolder_mode = "hierarchical" if enabled else "off"

    def show(self) -> None:
        table = Table(show_header=False, box=None, padding=(0, 2, 0, 1))
        table.add_column(style="dim")
        table.add_column()
        table.add_row("LM URL", self.lm_url)
        table.add_row("Model", self.model or "auto-detect")
        table.add_row("Workers", str(self.workers))
        table.add_row("Default batch", str(self.batch_size))
        table.add_row(
            "Chunked batches",
            f"{self.chunk_size} per chunk" if self.chunk_size > 0 else "[dim]off[/dim]",
        )
        table.add_row("Batch order", self.batch_order)
        table.add_row(
            "Per-subfolder cap",
            f"{self.per_folder_cap} max/folder" if self.per_folder_cap > 0 else "[dim]off[/dim]",
        )
        table.add_row("Direct move confidence", f"{self.confidence_threshold:.2f}+")
        table.add_row(
            "Subfolder routing",
            f"[good]{self.subfolder_mode}[/good] (depth {self.max_subfolder_depth})"
            if self.subfolder_mode != "off" else "[dim]off[/dim]",
        )
        table.add_row("File handling", "copy (originals kept)" if self.copy_instead_of_move else "move")
        hours = self.max_video_duration_s / 3600
        table.add_row("Max video duration", f"{hours:g}h (longer files go to review)")
        if self.hw.ffmpeg_path and self.hw.ffprobe_path:
            decode = "NVDEC" if self.hw.nvdec_available else "CPU"
            table.add_row(
                "ffmpeg/ffprobe",
                f"{self.hw.ffmpeg_path}  ·  ffprobe: {self.hw.ffprobe_path}  ·  decode: {decode}",
            )
        else:
            table.add_row("ffmpeg/ffprobe", "[bad]not found on PATH[/bad]")
        console.print(table)
        console.print()

    def configure(self) -> None:
        _header("Configure Settings")
        self.show()
        new_url = ask("Vision server chat-completions URL", self.lm_url)
        if new_url != self.lm_url:
            self.lm_url = new_url
            self.server_status = ""
        model = ask("Model ID (type 'auto' to detect from the server)", self.model)
        self.model = "" if model.casefold() == "auto" else model
        self.workers = ask_int("Workers (1-16)", 1, 16, self.workers)
        self.batch_size = ask_int("Default image batch size (1-10000)", 1, 10000, self.batch_size)
        self.chunk_size = ask_int(
            "Default chunk size for multi-batch runs (0=single batch, 1-5000)",
            0, 5000, self.chunk_size,
        )
        self.per_folder_cap = ask_int(
            "Max images per source subfolder per batch (0=no cap, 1-1000)",
            0, 1000, self.per_folder_cap,
        )
        order = ask(
            f"Batch order ({'/'.join(BATCH_ORDERS)})",
            self.batch_order,
        ).strip().casefold()
        if order in BATCH_ORDERS:
            self.batch_order = order
            self.randomize_batch = order == "random"
        raw = ask(
            "Direct move confidence cutoff (0.95-1.0; higher values send more items to review)",
            f"{self.confidence_threshold:.2f}",
        )
        try:
            self.confidence_threshold = min(1.0, max(DIRECT_CONFIDENCE, float(raw)))
        except ValueError:
            pass
        mode = ask(
            f"Subfolder routing ({'/'.join(SUBFOLDER_MODES)})",
            self.subfolder_mode,
        ).strip().casefold()
        if mode in SUBFOLDER_MODES:
            self.subfolder_mode = mode
        if self.subfolder_mode != "off":
            self.max_subfolder_depth = ask_int(
                "Max subfolder depth (1-8)", 1, 8, self.max_subfolder_depth,
            )
        self.copy_instead_of_move = ask_yes_no(
            "Copy instead of move (originals stay in source; recommended for irreplaceable videos)",
            self.copy_instead_of_move,
        )
        raw_hours = ask(
            "Max video duration in hours before review (0.1-24)",
            f"{self.max_video_duration_s / 3600:g}",
        )
        try:
            hours = float(raw_hours)
            if 0.1 <= hours <= 24:
                self.max_video_duration_s = hours * 3600
        except ValueError:
            pass
        cprint(GREEN, "  Settings updated.")


def _pick_source_dest() -> tuple[list[Path], Path]:
    source_dirs = ask_directories("Source folder (videos to sort)")
    dest_root = ask_path("Destination root (folder containing category subfolders)")
    return source_dirs, dest_root


def _collect_images(
    source_dirs: Path | list[Path],
    exclude_dir: Path | None = None,
) -> list[Path]:
    """Finds supported media under selected roots without following symlinks."""
    if isinstance(source_dirs, Path):
        source_dirs = [source_dirs]
    roots = sorted(
        {directory.resolve() for directory in source_dirs},
        key=lambda path: (len(path.parts), str(path).casefold()),
    )
    unique_roots: list[Path] = []
    for root in roots:
        if not any(parent in unique_roots for parent in root.parents):
            unique_roots.append(root)
    excluded_root = exclude_dir.resolve() if exclude_dir is not None else None
    images: list[Path] = []
    seen: set[str] = set()
    scan_errors: list[OSError] = []
    with Progress(
        SpinnerColumn(style="choice"),
        TextColumn("  [choice]{task.description}[/choice]"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Scanning folders", total=None)
        for root in unique_roots:
            excluded_relative = (
                excluded_root.relative_to(root)
                if excluded_root is not None and root in excluded_root.parents
                else None
            )
            for current, subfolders, filenames in os.walk(
                root,
                topdown=True,
                followlinks=False,
                onerror=scan_errors.append,
            ):
                current_path = Path(current)
                relative_dir = current_path.relative_to(root)
                progress.update(task, description=f"Scanning {current_path.name or current_path}")
                kept_subfolders = []
                for name in subfolders:
                    child = current_path / name
                    relative = relative_dir / name
                    excluded = (
                        excluded_relative is not None
                        and (relative == excluded_relative or excluded_relative in relative.parents)
                    )
                    if not excluded and not child.is_symlink():
                        kept_subfolders.append(name)
                subfolders[:] = kept_subfolders
                for name in filenames:
                    path = current_path / name
                    if path.suffix.lower() not in RECOGNIZED_EXTS or path.is_symlink() or not path.is_file():
                        continue
                    identity = os.path.normcase(str(path))
                    if identity not in seen:
                        seen.add(identity)
                        images.append(path)
    images.sort(key=lambda path: str(path).casefold())
    if scan_errors:
        sample = scan_errors[0]
        cprint(
            YELLOW,
            f"  Could not scan {len(scan_errors)} folder(s); first error: "
            f"{getattr(sample, 'filename', 'unknown path')}: {sample.strerror or sample}",
        )
    if not images:
        cprint(RED, "  No supported videos found in the selected folder(s).")
        return []
    cprint(GREEN, f"  {len(images)} unique videos found across {len(unique_roots)} folder(s).")
    return images


def _probe_work_units(paths: list[Path]) -> dict[Path, int]:
    """
    ffprobe-only duration scan (no frame extraction) so the ETA can run on work
    units: a 3-hour file costs far more than a 10-second clip, and per-item
    cost is otherwise wildly non-constant for video.
    """
    units: dict[Path, int] = {}

    def unit_for(path: Path) -> tuple[Path, int]:
        try:
            meta = probe(path)
        except VideoProbeError:
            return path, 1
        return path, frame_count_for_duration(meta.duration_s)

    with Progress(
        SpinnerColumn(style="choice"),
        TextColumn("  [choice]{task.description}[/choice]"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Probing video durations", total=len(paths))
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(paths)))) as pool:
            for path, unit in pool.map(unit_for, paths):
                units[path] = unit
                progress.advance(task)
    return units


def _spot_check_sample_size(batch_size: int) -> int:
    """Random sample of 15-25 files, or 10 percent of the batch, whichever is smaller."""
    return max(1, min(25, round(batch_size * 0.1)))


def _offer_spot_check(
    settings: Settings,
    dest_root: Path,
    categories: list[str],
    images: list[Path],
    done_hashes: set[str],
    confidence_threshold: float,
    descriptions_path: Path | None,
    subfolder_mode: str,
    max_subfolder_depth: int,
    copy_instead_of_move: bool,
    max_video_duration_s: float,
    work_units: dict[Path, int],
) -> bool:
    """
    Pre-batch accuracy spot-check (dry-run): classifies a small random sample
    and shows filename / predicted folder / confidence / reason before the
    live run commits hours of potential misfiling.
    """
    if not ask_yes_no("Run an accuracy spot-check first (recommended for new libraries)", default=True):
        return True
    sample = random.sample(images, min(len(images), _spot_check_sample_size(len(images))))
    cprint(DIM, f"  Classifying {len(sample)} sample video(s) in forced dry-run mode...")
    run = SortRun(
        dest_root=dest_root,
        categories=categories,
        workers=max(1, min(4, settings.workers)),
        dry_run=True,
        seen_hashes=done_hashes,
        console=console,
        decode_threads=settings.decode_threads,
        confidence_threshold=confidence_threshold,
        descriptions_path=descriptions_path,
        lm_url=settings.lm_url,
        model=settings.model,
        api_key=settings.api_key,
        subfolder_mode=subfolder_mode,
        max_subfolder_depth=max_subfolder_depth,
        copy_instead_of_move=copy_instead_of_move,
        max_video_duration_s=max_video_duration_s,
        use_gpu=settings.hw.nvdec_available,
        multi_image=settings.multi_image,
        arena=settings.arena,
        work_units=work_units,
    )
    try:
        run.process_batch(sample, batch_label="spot-check")
    finally:
        write_retry_queue(list(run.failures.values()))

    table = Table(title="Spot-check result (no files moved)", box=box.SQUARE, expand=True)
    table.add_column("Video", style="bold", overflow="ellipsis")
    table.add_column("Predicted", style="choice")
    table.add_column("Conf.", justify="right")
    table.add_column("Reason", overflow="fold")
    for decision in run.decisions:
        confidence = decision["confidence"]
        table.add_row(
            Path(str(decision["path"])).name,
            str(decision["folder"]) or "-",
            f"{confidence:.2f}" if isinstance(confidence, float) else "-",
            str(decision["reason"])[:120],
        )
    console.print(table)
    return ask_yes_no("Proceed with the full batch", default=True)


def _order_images(images: list[Path], order: str) -> list[Path]:
    if order == "random":
        shuffled = list(images)
        random.shuffle(shuffled)
        return shuffled
    if order in ("newest", "oldest", "largest", "smallest"):
        def stat_key(path: Path) -> float | int:
            try:
                st = path.stat()
                return st.st_mtime if order in ("newest", "oldest") else st.st_size
            except OSError:
                return 0
        reverse = order in ("newest", "largest")
        return sorted(images, key=stat_key, reverse=reverse)
    return list(images)


def _apply_per_folder_cap(images: list[Path], cap: int) -> list[Path]:
    """Keeps at most `cap` images per immediate parent folder, preserving order."""
    if cap <= 0:
        return images
    per_folder_seen: dict[Path, int] = {}
    kept: list[Path] = []
    for path in images:
        folder = path.parent
        used = per_folder_seen.get(folder, 0)
        if used < cap:
            kept.append(path)
            per_folder_seen[folder] = used + 1
    return kept


def _select_batch(
    images: list[Path],
    settings: Settings,
    label: str = "Videos to process",
) -> tuple[list[Path], int]:
    ordered = _order_images(images, "random" if settings.randomize_batch else settings.batch_order)
    ordered = _apply_per_folder_cap(ordered, settings.per_folder_cap)
    count = len(ordered)
    requested = ask_int(
        f"{label} (1-{count}, 0=all)",
        0,
        count,
        min(settings.batch_size, count),
    )
    selected_count = count if requested == 0 else requested
    return ordered[:selected_count], requested


def _select_batch_plan(
    images: list[Path],
    settings: Settings,
    label: str = "Videos to process",
) -> tuple[list[Path], int, int]:
    """Returns (selected_images, requested_count_or_0_for_all, chunk_size)."""
    selected, requested = _select_batch(images, settings, label=label)
    chunk_size = settings.chunk_size
    if len(selected) > settings.batch_size:
        default_chunk = chunk_size if chunk_size > 0 else 0
        chunk_size = ask_int(
            f"Process in chunks of N with pause/summary between batches (0=all {len(selected)} at once)",
            0,
            len(selected),
            min(default_chunk, len(selected)),
        )
    elif chunk_size >= len(selected):
        chunk_size = 0
    return selected, requested, chunk_size


def _resolve_subfolder_plan(
    dest_root: Path,
    settings: Settings,
    excluded_categories: set[str] | None = None,
) -> tuple[str, list[str]]:
    """
    Inspects the destination tree for nested subfolders and returns
    (effective_subfolder_mode, initial_categories).
    """
    top_level = [
        name for name in get_categories(dest_root)
        if name.casefold() not in (excluded_categories or set())
    ]
    all_paths = get_folder_paths(
        dest_root,
        max_depth=settings.max_subfolder_depth,
        excluded_roots=excluded_categories,
    )
    nested_count = max(0, len(all_paths) - len(top_level))
    mode = settings.subfolder_mode
    if nested_count > 0:
        cprint(
            DIM,
            f"  Category tree: {len(top_level)} top-level, {nested_count} nested subfolder(s) "
            f"(up to depth {settings.max_subfolder_depth}).",
        )
        if mode == "off" and ask_yes_no(
            "Route into nested subfolders too",
            default=False,
        ):
            mode = "flat" if len(all_paths) <= FLAT_SUBFOLDER_LIMIT else "hierarchical"
    if mode == "flat":
        return "flat", all_paths
    return mode, top_level


def _resolve_descriptions(dest_root: Path) -> tuple[Path, dict[str, str]]:
    """
    Loads folder_descriptions.json from dest_root if present; otherwise checks
    the current working directory, package root, and app state dir and offers
    to copy/use it so descriptions kept alongside the script are never missed.
    """
    dest_desc = descriptions_path_for(dest_root)
    if dest_desc.is_file():
        return dest_desc, load_folder_descriptions(dest_desc)

    candidates: list[Path] = []
    for base in (Path.cwd(), Path(__file__).resolve().parent.parent, application_state_dir()):
        candidate = descriptions_path_for(base)
        if candidate.is_file() and candidate.resolve() != dest_desc.resolve():
            if not any(c.resolve() == candidate.resolve() for c in candidates):
                candidates.append(candidate)

    for candidate in candidates:
        loaded = load_folder_descriptions(candidate)
        if loaded and ask_yes_no(
            f"Found {len(loaded)} folder description(s) at {candidate}. Use and copy to {dest_root.name}",
            default=True,
        ):
            try:
                _save_descriptions(dest_root, dest_desc, loaded)
                return dest_desc, loaded
            except OSError as error:
                cprint(YELLOW, f"  Could not copy to {dest_desc}: {error}. Using {candidate} directly.")
                return candidate, loaded
    return dest_desc, {}


def _prompt_missing_descriptions(
    directory: Path,
    folder_paths: list[str],
    descriptions_path: Path,
    descriptions: dict[str, str],
    settings: Settings,
) -> dict[str, str]:
    missing = [folder for folder in folder_paths if not descriptions.get(folder.casefold(), "").strip()]
    if not missing:
        return descriptions
    top_missing = sum(1 for folder in missing if "/" not in folder)
    nested_missing = len(missing) - top_missing
    detail = f"{top_missing} top-level, {nested_missing} nested" if nested_missing else f"{top_missing} folder(s)"
    console.print(Panel(
        f"{len(missing)} folder description(s) are missing ({detail}). Clear descriptions reduce wrong matches. "
        "Use Parent/Child to describe subfolders.\n\n"
        "Describe what this category's videos look like \u2014 specific, example-grounded descriptions "
        "(e.g. clips of the Drake-pointing format with a tech product as the subject) classify far "
        "more accurately than a bare folder name.",
        title="Improve category matching",
        border_style="warn",
        box=box.SQUARE,
    ))
    if not ask_yes_no("Add descriptions before this run", default=False):
        return descriptions
    batch = ask_int(
        f"Descriptions to add (1-{len(missing)}, 0=all)",
        0,
        len(missing),
        min(settings.batch_size, len(missing)),
    )
    selected = missing if batch == 0 else missing[:batch]
    if settings.randomize_batch and len(selected) < len(missing):
        selected = random.sample(missing, len(selected))
    updated = dict(descriptions)
    for folder in selected:
        description = ask(f"Describe '{folder}' (what belongs here, and what does not)", "")
        if description:
            updated[folder.casefold()] = description
    try:
        _save_descriptions(directory, descriptions_path, updated)
    except OSError as error:
        cprint(RED, f"  Could not save category descriptions: {error}")
        return descriptions
    return updated


def _save_descriptions(
    directory: Path,
    descriptions_path: Path,
    descriptions: dict[str, str],
) -> None:
    canonical_paths = {folder.casefold(): folder for folder in get_folder_paths(directory)}
    to_save = {
        canonical_paths.get(path.casefold(), path): description
        for path, description in descriptions.items()
        if description.strip()
    }
    save_folder_descriptions(descriptions_path, to_save)


def run_classify_move(settings: Settings, dry_run: bool) -> None:
    _header("Classify and Move" if not dry_run else "Classify: Preview Only")
    source_dirs, dest_root = _pick_source_dest()
    dest_resolved = dest_root.resolve()
    invalid_sources = [
        source for source in source_dirs
        if source.resolve() == dest_resolved or dest_resolved in source.resolve().parents
    ]
    if invalid_sources:
        cprint(RED, "  Source folders must be outside the destination category tree.")
        return

    SESSION.configure(dest_root)
    rotate_run_log()

    subfolder_mode, categories = _resolve_subfolder_plan(dest_root, settings)
    if not categories:
        cprint(RED, "  No category subfolders in destination root.")
        return

    retry_paths = load_retry_queue()
    images: list[Path] = []
    if retry_paths and ask_yes_no(
        f"Found {len(retry_paths)} failed image(s) from an earlier run. Retry only those now",
        default=False,
    ):
        images = retry_paths
    else:
        images = _collect_images(source_dirs, exclude_dir=dest_root)
    if not images:
        return

    desc_path, descriptions = _resolve_descriptions(dest_root)
    prompt_folders = (
        categories if subfolder_mode == "flat"
        else get_folder_paths(dest_root, max_depth=settings.max_subfolder_depth)
    )
    descriptions = _prompt_missing_descriptions(
        dest_root, prompt_folders, desc_path, descriptions, settings,
    )

    resume = False
    if SESSION.resume_log.exists():
        with SESSION.resume_log.open(encoding="utf-8") as f:
            logged = sum(1 for _ in f)
        resume = ask_yes_no(f"Resume? ({logged} already done)", default=True)

    if resume:
        done_paths, done_hashes, done_fingerprints = load_resume_state()
        images = [p for p in images if str(p) not in done_paths]
        cprint(DIM, f"  Skipping {len(done_paths)} already processed.")
    else:
        done_hashes = set()
        done_fingerprints = {}

    if not images:
        cprint(YELLOW, "  Nothing remains after resume filtering.")
        return
    images, requested, chunk_size = _select_batch_plan(images, settings)
    batch = 0 if requested == 0 else len(images)
    if not images:
        cprint(YELLOW, "  Nothing to process.")
        return

    if not dry_run and not SESSION.resume_log.exists():
        cprint(YELLOW, "  First live move run against this library.")
        cprint(
            YELLOW,
            "  Suggestion: run Preview first, or enable Copy-instead-of-move in Settings; "
            "video originals are large and often irreplaceable.",
        )

    work_units = _probe_work_units(images)

    cfg = RunConfig(
        source_dirs=source_dirs,
        dest_root=dest_root,
        images=images,
        batch=batch,
        workers=settings.workers,
        resume=resume,
        dry_run=dry_run,
        randomize_batch=settings.randomize_batch,
        batch_order=settings.batch_order,
        chunk_size=chunk_size,
        per_folder_cap=settings.per_folder_cap,
        confidence_threshold=settings.confidence_threshold,
        folder_descriptions_path=desc_path,
        subfolder_mode=subfolder_mode,
        max_subfolder_depth=settings.max_subfolder_depth,
        copy_instead_of_move=settings.copy_instead_of_move,
        max_video_duration_s=settings.max_video_duration_s,
    )

    _show_run_summary(cfg, categories)
    if not ask_yes_no("Start?", default=True):
        cprint(YELLOW, "  Aborted.")
        return

    if not _check_vision_server(settings):
        return
    try:
        require_ffmpeg()
    except FfmpegMissing as error:
        cprint(RED, f"  {error}")
        return

    if not _offer_spot_check(
        settings, dest_root, categories, images, done_hashes,
        cfg.confidence_threshold, desc_path, subfolder_mode,
        settings.max_subfolder_depth, settings.copy_instead_of_move,
        settings.max_video_duration_s, work_units,
    ):
        cprint(YELLOW, "  Stopped. Adjust folder descriptions and run again.")
        return

    _execute_sort_run(cfg, settings, done_hashes, work_units, done_fingerprints)


def reclassify_unmatched_images(settings: Settings) -> None:
    _header("Reclassify Unmatched Images")
    source_dir = ask_path("Folder containing images to retry")
    dest_root = ask_path("Category root containing destination folders")
    source_root = source_dir.resolve()
    destination_root = dest_root.resolve()
    if source_root == destination_root:
        cprint(RED, "  Choose a source folder separate from the category root.")
        return

    excluded_categories: set[str] = set()
    try:
        relative_source = source_root.relative_to(destination_root)
    except ValueError:
        pass
    else:
        if relative_source.parts:
            excluded_categories.add(relative_source.parts[0].casefold())

    subfolder_mode, categories = _resolve_subfolder_plan(
        dest_root, settings, excluded_categories=excluded_categories,
    )
    if not categories:
        cprint(RED, "  No destination category folders were found.")
        return
    images = _collect_images(source_dir)
    if not images:
        return
    desc_path, descriptions = _resolve_descriptions(dest_root)
    folder_paths = get_folder_paths(
        dest_root,
        max_depth=settings.max_subfolder_depth,
        excluded_roots=excluded_categories,
    )
    _prompt_missing_descriptions(
        dest_root, folder_paths, desc_path, descriptions, settings,
    )
    images, requested, chunk_size = _select_batch_plan(images, settings)
    if not images:
        return
    cfg = RunConfig(
        source_dirs=[source_dir],
        dest_root=dest_root,
        images=images,
        batch=0 if requested == 0 else len(images),
        workers=settings.workers,
        resume=False,
        dry_run=ask_yes_no("Preview only (no moves)", default=True),
        randomize_batch=settings.randomize_batch,
        batch_order=settings.batch_order,
        chunk_size=chunk_size,
        per_folder_cap=settings.per_folder_cap,
        confidence_threshold=settings.confidence_threshold,
        folder_descriptions_path=desc_path,
        excluded_categories=excluded_categories,
        subfolder_mode=subfolder_mode,
        max_subfolder_depth=settings.max_subfolder_depth,
    )
    _show_run_summary(cfg, categories)
    if not ask_yes_no("Start reclassification", default=True):
        cprint(YELLOW, "  Aborted.")
        return
    if not _check_vision_server(settings):
        return
    try:
        require_ffmpeg()
    except FfmpegMissing as error:
        cprint(RED, f"  {error}")
        return
    SESSION.configure(dest_root)
    rotate_run_log()
    _execute_sort_run(cfg, settings, set(), None, None)


def _check_vision_server(settings: Settings) -> bool:
    base = settings.lm_url.rsplit("/v1/", 1)[0]
    try:
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else None
        response = requests.get(f"{base}/v1/models", headers=headers, timeout=5)
    except requests.exceptions.RequestException as error:
        settings.server_status = "unreachable"
        cprint(RED, f"  Cannot reach the vision server at {settings.lm_url}: {error}")
        cprint(RED, "  Start the server or update its URL in Settings.")
        return False

    names: list[str] = []
    if response.ok:
        try:
            models = response.json().get("data", [])
            names = [
                item["id"] for item in models
                if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
            ]
        except (ValueError, AttributeError, TypeError):
            names = []
    else:
        cprint(
            DIM,
            f"  The server returned {response.status_code} for /v1/models; "
            "manual model selection may be needed.",
        )

    if settings.model:
        if names and settings.model not in names:
            cprint(
                YELLOW,
                f"  Model '{settings.model}' is not listed by the server. "
                f"Available: {', '.join(names)}",
            )
            ok = ask_yes_no("Continue with this model ID", default=False)
            settings.server_status = "connected" if ok else "model mismatch"
            return ok
        settings.server_status = "connected"
        return True

    if len(names) == 1:
        settings.model = names[0]
        settings.server_status = "connected"
        cprint(GREEN, f"  Using loaded model: {settings.model}")
        return True
    if names:
        table = Table(title="Loaded vision models", box=box.SQUARE)
        table.add_column("#", style="choice", justify="right")
        table.add_column("Model ID")
        for index, name in enumerate(names, 1):
            table.add_row(str(index), Text(name))
        console.print(table)
        selected = ask_int("Model number", 1, len(names), 1)
        settings.model = names[selected - 1]
        settings.server_status = "connected"
        return True

    cprint(YELLOW, "  The server did not provide a model list.")
    settings.model = ask("Model ID (blank cancels)", "")
    if not settings.model:
        settings.server_status = "no model selected"
        cprint(RED, "  Select a model in Settings or set VIDEO_SORTER_MODEL.")
        return False
    settings.server_status = "connected"
    return True


def _probe_multi_image_once(settings: Settings) -> None:
    """Decided once per run, never per file, so a flaky path cannot fail mid-batch."""
    settings.multi_image = probe_multi_image(
        timeout=10,
        lm_url=settings.lm_url,
        model=settings.model,
        api_key=settings.api_key,
    )
    if settings.multi_image:
        append_log("multi-image probe: supported; classify calls will send per-frame images")
        cprint(DIM, "  Multi-image frame mode: supported by this server and enabled.")
    else:
        append_log("multi-image probe: not supported; falling back to contact sheets for this run")
        cprint(DIM, "  Multi-image frame mode: not supported; using contact sheets.")


def _show_run_summary(cfg: RunConfig, categories: list[str]) -> None:
    table = Table(show_header=False, box=None, padding=(0, 2, 0, 1))
    table.add_column(style="dim")
    table.add_column()
    table.add_row("Sources", "\n".join(str(path) for path in cfg.source_dirs))
    table.add_row("Dest", str(cfg.dest_root))
    batch_desc = "all " + str(len(cfg.images)) if cfg.batch == 0 else str(cfg.batch)
    if cfg.chunk_size > 0:
        batch_desc += f" (chunks of {cfg.chunk_size})"
    table.add_row("Batch", batch_desc)
    table.add_row("Workers", str(cfg.workers))
    table.add_row("Batch order", "random" if cfg.randomize_batch else cfg.batch_order)
    table.add_row("Resume", "on" if cfg.resume else "off")
    table.add_row("Preview only", "yes" if cfg.dry_run else "no")
    table.add_row("File handling", "copy (originals kept)" if getattr(cfg, "copy_instead_of_move", False) else "move")
    table.add_row("Subfolder mode", cfg.subfolder_mode)
    table.add_row("Folders", f"{len(categories)} available")
    table.add_row("First folders", ", ".join(categories[:6]) + ("…" if len(categories) > 6 else ""))
    console.print(Panel(table, title="Run plan", border_style="line", box=box.SQUARE, expand=True))
    cprint(DIM, "  While running: p/space = pause, r = resume, q = stop cleanly, Ctrl+C = abort")
    console.print()


def _run_chunked_batches(
    run: SortRun,
    images: list[Path],
    chunk_size: int,
    controls: RunControls,
) -> None:
    if chunk_size <= 0 or chunk_size >= len(images):
        run.process_batch(images)
        return
    chunks = [images[i : i + chunk_size] for i in range(0, len(images), chunk_size)]
    total_chunks = len(chunks)
    for idx, chunk in enumerate(chunks, 1):
        controls.quit.clear()
        run.process_batch(chunk, batch_label=f"Batch {idx}/{total_chunks}")
        write_retry_queue(list(run.failures.values()))
        if run.abort.is_set() or controls.quit.is_set():
            break
        if idx < total_chunks:
            cprint(
                CYAN,
                f"  Batch {idx}/{total_chunks} complete: {run.stats.moved} moved, "
                f"{run.stats.unmatched} unmatched, {run.stats.errors} failed.",
            )
            if not ask_yes_no(f"Continue to batch {idx + 1}/{total_chunks}", default=True):
                remaining = sum(len(c) for c in chunks[idx:])
                run.stats.not_processed += remaining
                run.abort_reason = f"stopped after batch {idx}/{total_chunks}"
                break


def _execute_sort_run(
    cfg: RunConfig,
    settings: Settings,
    done_hashes: set[str],
    work_units: dict[Path, int] | None = None,
    done_fingerprints: dict[str, str] | None = None,
) -> None:
    started = datetime.now()
    dry_tag = " [DRY RUN]" if cfg.dry_run else ""
    append_log(
        f"\n=== {started.isoformat()}{dry_tag} batch={len(cfg.images)} "
        f"workers={cfg.workers} subfolder_mode={cfg.subfolder_mode} "
        f"copy={cfg.copy_instead_of_move} "
        f"sources={'; '.join(str(path) for path in cfg.source_dirs)} ==="
    )
    if not cfg.dry_run:
        SESSION.undo_manifest.write_text("", encoding="utf-8")
    _probe_multi_image_once(settings)

    controls = RunControls()
    if cfg.subfolder_mode == "flat":
        categories = get_folder_paths(
            cfg.dest_root,
            max_depth=cfg.max_subfolder_depth,
            excluded_roots=cfg.excluded_categories,
        )
    else:
        categories = [
            name for name in get_categories(cfg.dest_root)
            if name.casefold() not in cfg.excluded_categories
        ]

    def handle_sigint(signum, frame) -> None:
        if controls.on_sigint():
            if settings.arena is not None:
                settings.arena.cleanup()
            cprint(RED, "\n  Force quit.")
            os._exit(130)
        cprint(YELLOW, "\n  Stopping... (Ctrl+C again = force quit)")

    prev = signal.signal(signal.SIGINT, handle_sigint)
    try:
        run = SortRun(
            dest_root=cfg.dest_root,
            categories=categories,
            workers=cfg.workers,
            dry_run=cfg.dry_run,
            seen_hashes=done_hashes,
            console=console,
            controls=controls,
            decode_threads=settings.decode_threads,
            confidence_threshold=cfg.confidence_threshold,
            descriptions_path=cfg.folder_descriptions_path,
            excluded_categories=cfg.excluded_categories,
            lm_url=settings.lm_url,
            model=settings.model,
            api_key=settings.api_key,
            subfolder_mode=cfg.subfolder_mode,
            max_subfolder_depth=cfg.max_subfolder_depth,
            seen_fingerprints=done_fingerprints or {},
            copy_instead_of_move=cfg.copy_instead_of_move,
            max_video_duration_s=cfg.max_video_duration_s,
            use_gpu=settings.hw.nvdec_available,
            multi_image=settings.multi_image,
            arena=settings.arena,
            work_units=work_units or {},
        )
        _run_chunked_batches(run, cfg.images, cfg.chunk_size, controls)
    finally:
        signal.signal(signal.SIGINT, prev)

    write_retry_queue(list(run.failures.values()))
    _notify_done(
        f"Done: {run.stats.moved} moved, {run.stats.unmatched} unmatched left in source, "
        f"{run.stats.errors} failed, {run.stats.duplicates} duplicates."
    )

    if run.failures and not run.abort.is_set() and not controls.quit.is_set():
        if ask_yes_no(f"Retry {len(run.failures)} failed images", default=True):
            run.process_batch([f.path for f in run.failures.values()], retry=True)
            write_retry_queue(list(run.failures.values()))

    _print_summary(run, len(cfg.images))
    _review_unmatched(
        run,
        cfg.dest_root,
        cfg.folder_descriptions_path or descriptions_path_for(cfg.dest_root),
        settings,
    )
    stats_path = _write_run_stats(run, len(cfg.images), started, cfg.dry_run, cfg.dest_root)
    cprint(DIM, f"  Stats: {stats_path.resolve()}\n")
    append_log(
        f"Summary: moved={run.stats.moved} clear={run.stats.clear} ambiguous={run.stats.ambiguous} "
        f"unmatched={run.stats.unmatched} dup={run.stats.duplicates} errors={run.stats.errors} "
        f"time={run.stats.elapsed_s:.0f}s workers={cfg.workers}"
    )


def _create_or_update_category(
    parent: Path,
    descriptions_path: Path,
    requested_name: str,
    description: str,
) -> bool:
    name = safe_category_name(requested_name)
    if not name:
        cprint(RED, "  Folder name is invalid or reserved.")
        return False
    existing = {folder.casefold(): folder for folder in get_categories(parent)}
    canonical = existing.get(name.casefold(), name)
    try:
        (parent / canonical).mkdir(parents=True, exist_ok=True)
    except OSError as e:
        cprint(RED, f"  Could not create '{canonical}': {e}")
        return False
    descriptions = load_folder_descriptions(descriptions_path)
    descriptions[canonical.casefold()] = description.strip()
    try:
        _save_descriptions(parent, descriptions_path, descriptions)
    except OSError as error:
        cprint(RED, f"  Created '{canonical}', but could not save its description: {error}")
        return False
    cprint(
        GREEN,
        f"  Saved '{canonical}' and its description for a future run. The unmatched images stay in source.",
    )
    return True


def _review_unmatched(
    run: SortRun,
    parent: Path,
    descriptions_path: Path,
    settings: Settings,
) -> None:
    items = run.stats.unmatched_items
    if not items:
        return
    groups: dict[str, list[dict[str, str | float | None]]] = {}
    for item in items:
        suggested = str(item.get("suggested_folder") or "").strip()
        if suggested:
            groups.setdefault(suggested.casefold(), []).append(item)
    labels = {
        key: str(group[0].get("suggested_folder") or "")
        for key, group in groups.items()
    }

    console.print()
    table = Table(title="Images left in the source folder", box=box.SQUARE, expand=True)
    table.add_column("Image", style="bold")
    table.add_column("Possible category", style="choice")
    table.add_column("Why it was left", style="muted")
    for item in items[:40]:
        path = Path(str(item["path"]))
        table.add_row(
            path.name,
            str(item.get("suggested_folder") or "No clear suggestion"),
            str(item.get("reason") or "No matching folder"),
        )
    if len(items) > 40:
        table.caption = f"Showing 40 of {len(items)}; every item and reason is in the run stats JSON."
    console.print(table)

    ordered = sorted(groups, key=lambda key: (-len(groups[key]), key))
    if ordered and ask_yes_no("Add or improve a folder description for proposed categories", default=False):
        limit = ask_int(
            f"Category groups to review (1-{len(ordered)}, 0=all)",
            0,
            len(ordered),
            min(settings.batch_size, len(ordered)),
        )
        selected = ordered if limit == 0 else ordered[:limit]
        for key in selected:
            label = labels[key]
            examples = ", ".join(Path(str(item["path"])).name for item in groups[key][:4])
            console.print(Panel(
                f"[bold]{label}[/bold]  ·  {len(groups[key])} image(s)\n{examples}",
                border_style="line",
                box=box.SQUARE,
            ))
            if not ask_yes_no(f"Create/update '{label}' for these images", default=False):
                continue
            existing_name = {folder.casefold(): folder for folder in get_categories(parent)}.get(key, label)
            current = load_folder_descriptions(descriptions_path).get(existing_name.casefold(), "")
            folder_name = ask("Folder name", existing_name)
            description = ask(
                "What belongs here? Include nearby topics that should go elsewhere",
                current,
            )
            if description.strip():
                _create_or_update_category(parent, descriptions_path, folder_name, description)
            else:
                cprint(YELLOW, "  Skipped; a useful description is required before saving.")

    unlabeled = [item for item in items if not str(item.get("suggested_folder") or "").strip()]
    if unlabeled and ask_yes_no(
        f"Manually define a category for any of the {len(unlabeled)} images without a suggestion",
        default=False,
    ):
        count = ask_int(
            f"Images to label now (1-{len(unlabeled)}, 0=all)",
            0,
            len(unlabeled),
            min(settings.batch_size, len(unlabeled)),
        )
        selected = unlabeled if count == 0 else unlabeled[:count]
        for item in selected:
            path = Path(str(item["path"]))
            console.print(
                f"\n[bold]{path.name}[/bold]\n[muted]{item.get('reason') or 'No clear folder fit.'}[/muted]"
            )
            if not ask_yes_no("Add a folder for this image", default=False):
                continue
            folder_name = ask("Folder name", "")
            description = ask(
                "What belongs here? Include nearby topics that should go elsewhere",
                "",
            )
            if folder_name and description.strip():
                _create_or_update_category(parent, descriptions_path, folder_name, description)


def run_rename(settings: Settings) -> None:
    _header("Rename Images")
    source_dirs = ask_directories("Image folder")
    force_all = ask_yes_no("Rename all images, including meaningful filenames", default=False)

    images = _collect_images(source_dirs)
    if not images:
        return
    cprint(DIM, "  Reviewing filenames...")

    to_rename = [
        path for path in images
        if force_all or not is_meaningful_filename(path.stem)
    ]
    if not to_rename:
        cprint(GREEN, "  All filenames already look descriptive.")
        return
    cprint(YELLOW, f"  {len(to_rename)} images need a new name.")

    state_root = application_state_dir()
    try:
        state_root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        cprint(RED, f"  Cannot create the application state folder: {error}")
        return
    resume_log = state_root / "rename_resume.jsonl"
    try:
        (state_root / "rename_failures.jsonl").unlink(missing_ok=True)
    except OSError as error:
        cprint(YELLOW, f"  Could not clear an earlier failure report: {error}")
    cached: dict[str, str] = {}
    if resume_log.exists():
        try:
            with resume_log.open(encoding="utf-8") as file:
                for line in file:
                    try:
                        entry = json.loads(line)
                        cached[entry["path"]] = entry["name"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        continue
        except OSError as error:
            cprint(YELLOW, f"  Could not read saved suggestions: {error}")
        if cached and ask_yes_no(
            f"Resume? ({len(cached)} saved suggestions)", default=True,
        ):
            cprint(DIM, "  Saved suggestions count toward the selected batch.")
        else:
            cached = {}

    selected, _ = _select_batch(to_rename, settings, "Images to analyse")
    pending = [path for path in selected if str(path) not in cached]
    cached_proposals = [
        (path, cached[str(path)])
        for path in selected
        if str(path) in cached and path.exists()
    ]
    if pending and not _check_vision_server(settings):
        return

    cfg = RenameConfig(
        source_dirs=source_dirs,
        images=pending,
        force_all=force_all,
    )

    try:
        proposals = _build_rename_proposals(cfg, settings, resume_log) if pending else []
    except VisionServerUnreachable as error:
        cprint(RED, f"  Vision server unreachable at {settings.lm_url}: {error}")
        cprint(DIM, f"  Saved progress is in {resume_log}; rerun to resume.")
        return

    proposals = cached_proposals + proposals
    if not proposals:
        cprint(YELLOW, "  No rename suggestions were generated.")
        return

    _show_rename_proposals(proposals)
    if not ask_yes_no("Apply these renames", default=False):
        cprint(YELLOW, "  Aborted; no files changed. Saved suggestions remain available.")
        return

    if _apply_renames(proposals, state_root):
        try:
            resume_log.unlink(missing_ok=True)
        except OSError as error:
            cprint(YELLOW, f"  Renames are complete, but saved suggestions remain: {error}")


def _build_rename_proposals(
    cfg: RenameConfig,
    settings: Settings,
    resume_log: Path,
) -> list[tuple[Path, str]]:
    """Returns filename proposals and saves successful suggestions for resume."""
    proposals: list[tuple[Path, str]] = []
    failures: list[tuple[Path, str]] = []
    total = len(cfg.images)

    def work(path: Path) -> tuple[Path, str | None, str]:
        try:
            meta = probe(path)
            frames, timestamps = classify_frames_fast(path, meta, use_gpu=settings.hw.nvdec_available)
            sheet = build_sheet(frames, FAST_PX, timestamps)
            buf = BytesIO()
            sheet.save(buf, format="JPEG", quality=82)
            b64 = base64.b64encode(buf.getvalue()).decode()
        except Exception as error:
            return path, None, f"decode error: {error}"
        result = suggest_filename(
            b64, path.stem,
            lm_url=settings.lm_url,
            model=settings.model,
            api_key=settings.api_key,
        )
        if result.error:
            return path, None, result.error
        return path, result.name if result.name != path.stem else None, ""

    columns = (
        TextColumn("  [choice]{task.description}[/choice]"),
        BarColumn(complete_style="choice", finished_style="good", style="muted"),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
    )
    with Progress(*columns, console=console) as progress:
        task = progress.add_task("Analysing images", total=total)
        with ThreadPoolExecutor(max_workers=max(1, settings.workers)) as pool:
            window_size = max(1, settings.workers * 2)
            for offset in range(0, total, window_size):
                paths = cfg.images[offset:offset + window_size]
                futures = {pool.submit(work, path): path for path in paths}
                try:
                    for future in as_completed(futures):
                        path, new_stem, error = future.result()
                        if error:
                            failures.append((path, error))
                            progress.console.print(f"  [bad]FAIL[/bad] {path.name}: {error[:90]}")
                        elif new_stem:
                            proposals.append((path, new_stem))
                            try:
                                append_jsonl(resume_log, {"path": str(path), "name": new_stem})
                            except OSError as write_error:
                                cprint(YELLOW, f"  Could not save resume entry for {path.name}: {write_error}")
                            progress.console.print(f"  [good]OK[/good]   {path.name} -> {new_stem}")
                        else:
                            progress.console.print(f"  [dim]KEEP[/dim] {path.name} (unchanged)")
                        progress.advance(task)
                except VisionServerUnreachable:
                    for future in futures:
                        future.cancel()
                    raise

    if failures:
        cprint(RED, f"\n  {len(failures)} image(s) failed (kept their current name):")
        reason_counts: dict[str, int] = {}
        for _, reason in failures:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        for reason, count in sorted(reason_counts.items(), key=lambda item: -item[1]):
            cprint(RED, f"    {count:>3}x  {reason}")
        failed_log = resume_log.parent / "rename_failures.jsonl"
        try:
            failed_log.write_text(
                "".join(json.dumps({"path": str(path), "error": error}) + "\n"
                        for path, error in failures),
                encoding="utf-8",
            )
            cprint(DIM, f"  Full list: {failed_log}")
        except OSError as error:
            cprint(YELLOW, f"  Could not save the failure list: {error}")
    cprint(
        GREEN,
        f"  {len(proposals)} rename proposal(s) generated "
        f"({total - len(proposals) - len(failures)} unchanged by the model).",
    )
    return proposals


def _show_rename_proposals(proposals: list[tuple[Path, str]]) -> None:
    table = Table(title="Proposed renames", box=box.SQUARE, padding=(0, 1, 0, 1), expand=True)
    table.add_column("From", style="dim")
    table.add_column("->", justify="center", style="dim")
    table.add_column("To", style="good")
    for path, new_stem in proposals:
        table.add_row(path.name, "->", f"{new_stem}{path.suffix.lower()}")
    console.print(table)
    console.print()


def _apply_renames(
    proposals: list[tuple[Path, str]],
    state_root: Path,
) -> bool:
    undo_log = state_root / "rename_undo.jsonl"
    try:
        undo_log.write_text("", encoding="utf-8")
    except OSError as error:
        cprint(RED, f"  Cannot prepare the undo log; no files were renamed: {error}")
        return False

    done = failed = 0
    with Progress(
        TextColumn("  [choice]{task.description}[/choice]"),
        BarColumn(complete_style="choice", finished_style="good", style="muted"),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Renaming files", total=len(proposals))
        for path, new_stem in proposals:
            filename = make_safe_filename(new_stem, path.suffix.lower())
            if filename.casefold() == path.name.casefold():
                progress.console.print(f"  [dim]KEEP[/dim] {path.name} (same filename)")
                progress.advance(task)
                continue
            dest = collision_safe(path.parent, filename)
            try:
                path.rename(dest)
            except OSError as error:
                progress.console.print(f"  [bad]FAIL[/bad] {path.name}: {error}")
                failed += 1
            else:
                try:
                    append_jsonl(undo_log, {"new_path": str(dest), "original_path": str(path)})
                except OSError as error:
                    try:
                        dest.rename(path)
                    except OSError as rollback_error:
                        progress.console.print(
                            f"  [bad]FAIL[/bad] {dest.name}: undo log write failed ({error}); "
                            f"rollback failed ({rollback_error})"
                        )
                    else:
                        progress.console.print(
                            f"  [bad]FAIL[/bad] {path.name}: undo log write failed; rename rolled back"
                        )
                    failed += 1
                else:
                    progress.console.print(f"  [good]DONE[/good] {path.name}  ->  {dest.name}")
                    done += 1
            progress.advance(task)

    cprint(BOLD, f"\n  Renamed {done}, failed {failed}. Undo log: {undo_log}\n")
    return failed == 0


def run_folder_sort(settings: Settings) -> None:
    _header("Folder Auto-Sort")
    parent_dir = ask_path("Folder containing images and destination subfolders")

    top_subfolders = get_categories(parent_dir)
    if not top_subfolders:
        cprint(RED, "  No subfolders found in that folder.")
        return

    all_subfolders = get_folder_paths(parent_dir, max_depth=settings.max_subfolder_depth)
    nested_count = max(0, len(all_subfolders) - len(top_subfolders))
    if nested_count:
        cprint(
            DIM,
            f"  Found {len(top_subfolders)} top-level and {nested_count} nested subfolder(s) "
            f"(up to depth {settings.max_subfolder_depth}).",
        )
        use_nested = ask_yes_no("Route into nested subfolders as well", default=True)
        if use_nested:
            subfolder_mode = "flat" if len(all_subfolders) <= FLAT_SUBFOLDER_LIMIT else "hierarchical"
        else:
            subfolder_mode = "off"
    else:
        cprint(DIM, f"  Found {len(top_subfolders)} destination folder(s).")
        subfolder_mode = "off"

    desc_path, descriptions = _resolve_descriptions(parent_dir)
    prompt_paths = top_subfolders if subfolder_mode == "off" else all_subfolders
    descriptions = _prompt_missing_descriptions(
        parent_dir, prompt_paths, desc_path, descriptions, settings,
    )

    images = sorted(
        (
            path for path in parent_dir.iterdir()
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in RECOGNIZED_EXTS
        ),
        key=lambda path: str(path).casefold(),
    )
    if not images:
        cprint(YELLOW, "  No videos directly in that folder (all already in subfolders?).")
        return

    SESSION.configure(parent_dir)
    rotate_run_log()
    resume = False
    if SESSION.resume_log.exists():
        with SESSION.resume_log.open(encoding="utf-8") as f:
            logged = sum(1 for _ in f)
        resume = ask_yes_no(f"Resume? ({logged} already done)", default=True)

    if resume:
        done_paths, done_hashes, done_fingerprints = load_resume_state()
        images = [p for p in images if str(p) not in done_paths]
        cprint(DIM, f"  Skipping {len(done_paths)} already processed.")
    else:
        done_hashes = set()
        done_fingerprints = {}

    if not images:
        cprint(YELLOW, "  Nothing remains after resume filtering.")
        return

    cprint(GREEN, f"  {len(images)} videos to classify.")
    images, _, chunk_size = _select_batch_plan(images, settings)
    dry_run = ask_yes_no("Preview only (no moves)", default=True)
    work_units = _probe_work_units(images)
    cfg = FolderSortConfig(
        parent_dir=parent_dir,
        images=images,
        workers=settings.workers,
        dry_run=dry_run,
        randomize_batch=settings.randomize_batch,
        batch_order=settings.batch_order,
        chunk_size=chunk_size,
        per_folder_cap=settings.per_folder_cap,
        confidence_threshold=settings.confidence_threshold,
        folder_descriptions_path=desc_path,
        subfolder_mode=subfolder_mode,
        max_subfolder_depth=settings.max_subfolder_depth,
        copy_instead_of_move=settings.copy_instead_of_move,
        max_video_duration_s=settings.max_video_duration_s,
    )

    dest_count = len(all_subfolders) if subfolder_mode != "off" else len(top_subfolders)
    plan = Table(show_header=False, box=None, padding=(0, 1))
    plan.add_column(style="muted")
    plan.add_column()
    batch_desc = str(len(cfg.images))
    if cfg.chunk_size > 0:
        batch_desc += f" (chunks of {cfg.chunk_size})"
    plan.add_row("Images", batch_desc)
    plan.add_row("Destination folders", f"{dest_count} ({subfolder_mode})")
    plan.add_row("Batch order", "random" if cfg.randomize_batch else cfg.batch_order)
    plan.add_row("Workers", str(cfg.workers))
    plan.add_row("Preview only", "yes" if cfg.dry_run else "no")
    console.print(Panel(plan, title="Subfolder sort plan", border_style="line", box=box.SQUARE))
    if not ask_yes_no("Start sorting these videos", default=True):
        cprint(YELLOW, "  Aborted.")
        return
    if not _check_vision_server(settings):
        return
    try:
        require_ffmpeg()
    except FfmpegMissing as error:
        cprint(RED, f"  {error}")
        return

    _execute_folder_sort(cfg, settings, done_hashes, work_units)


def _execute_folder_sort(
    cfg: FolderSortConfig,
    settings: Settings,
    done_hashes: set[str] | None = None,
    work_units: dict[Path, int] | None = None,
) -> None:
    started = datetime.now()
    dry_tag = " [DRY RUN]" if cfg.dry_run else ""
    append_log(
        f"\n=== {started.isoformat()}{dry_tag} folder-sort batch={len(cfg.images)} "
        f"workers={cfg.workers} parent={cfg.parent_dir} ==="
    )
    if not cfg.dry_run:
        SESSION.undo_manifest.write_text("", encoding="utf-8")
    _probe_multi_image_once(settings)

    controls = RunControls()
    if cfg.subfolder_mode == "flat":
        categories = get_folder_paths(cfg.parent_dir, max_depth=cfg.max_subfolder_depth)
    else:
        categories = get_categories(cfg.parent_dir)

    def handle_sigint(signum, frame) -> None:
        if controls.on_sigint():
            if settings.arena is not None:
                settings.arena.cleanup()
            os._exit(130)
        cprint(YELLOW, "\n  Stopping... (Ctrl+C again = force quit)")

    prev = signal.signal(signal.SIGINT, handle_sigint)
    try:
        run = SortRun(
            dest_root=cfg.parent_dir,
            categories=categories,
            workers=cfg.workers,
            dry_run=cfg.dry_run,
            seen_hashes=done_hashes if done_hashes is not None else set(),
            console=console,
            controls=controls,
            decode_threads=settings.decode_threads,
            confidence_threshold=cfg.confidence_threshold,
            descriptions_path=cfg.folder_descriptions_path,
            lm_url=settings.lm_url,
            model=settings.model,
            api_key=settings.api_key,
            subfolder_mode=cfg.subfolder_mode,
            max_subfolder_depth=cfg.max_subfolder_depth,
            copy_instead_of_move=cfg.copy_instead_of_move,
            max_video_duration_s=cfg.max_video_duration_s,
            use_gpu=settings.hw.nvdec_available,
            multi_image=settings.multi_image,
            arena=settings.arena,
            work_units=work_units or {},
        )
        _run_chunked_batches(run, cfg.images, cfg.chunk_size, controls)
    finally:
        signal.signal(signal.SIGINT, prev)

    write_retry_queue(list(run.failures.values()))
    _print_summary(run, len(cfg.images))
    _review_unmatched(
        run,
        cfg.parent_dir,
        cfg.folder_descriptions_path or descriptions_path_for(cfg.parent_dir),
        settings,
    )


def run_edit_descriptions(settings: Settings) -> None:
    _header("Review / Edit Folder Descriptions")
    directory = ask_path("Folder containing folder_descriptions.json (or its parent)")
    desc_path = descriptions_path_for(directory)
    descriptions = load_folder_descriptions(desc_path)
    if not descriptions:
        cprint(YELLOW, "  No existing descriptions found. Starting fresh.")

    folder_names = get_folder_paths(directory)
    by_key = {name.casefold(): name for name in folder_names}
    display_names = sorted(
        set(folder_names) | {by_key.get(key, key) for key in descriptions},
        key=str.casefold,
    )
    for name in folder_names:
        descriptions.setdefault(name.casefold(), "")

    if not descriptions:
        cprint(RED, "  No folders to describe.")
        return

    table = Table(title="Folder description index", box=box.SQUARE, expand=True)
    table.add_column("Folder path", style="choice")
    table.add_column("Description", overflow="fold")
    table.add_column("State", justify="right", no_wrap=True)
    for name in display_names:
        description = descriptions.get(name.casefold(), "")
        table.add_row(
            name,
            description or "[dim]No description yet[/dim]",
            "[good]ready[/good]" if description else "[warn]needs detail[/warn]",
        )
    console.print(table)
    console.print(
        "[muted]Describe what belongs in a folder and what nearby topics do not. "
        "Use Parent/Child for a subfolder.[/muted]"
    )
    if not display_names or not ask_yes_no("Edit descriptions", default=True):
        return

    batch = ask_int(
        f"Descriptions to edit (1-{len(display_names)}, 0=all)",
        0,
        len(display_names),
        min(settings.batch_size, len(display_names)),
    )
    count = len(display_names) if batch == 0 else batch
    candidates = display_names
    if settings.randomize_batch and count < len(candidates):
        candidates = random.sample(candidates, count)
    else:
        candidates = candidates[:count]
    updated = dict(descriptions)
    for name in candidates:
        updated[name.casefold()] = ask(f"Description for '{name}'", descriptions.get(name.casefold(), ""))

    try:
        _save_descriptions(directory, desc_path, updated)
    except OSError as error:
        cprint(RED, f"  Could not save descriptions: {error}")
        return
    cprint(GREEN, f"  Saved to {desc_path}")


def undo_last_run(settings: Settings) -> None:
    _header("Undo a Previous Run")
    mode = ask("Undo [s]ort moves or [r]enames", "s").strip().lower()
    if mode not in {"s", "r"}:
        cprint(YELLOW, "  Choose 's' for sort moves or 'r' for renames.")
        return
    log_name = "undo_last_run.jsonl" if mode == "s" else "rename_undo.jsonl"
    default_log_dir = str(application_state_dir()) if mode == "r" else ""
    log_dir = ask_path(f"Folder containing {log_name}", default=default_log_dir)
    if mode == "s":
        SESSION.configure(log_dir)
        manifest = SESSION.undo_manifest
    else:
        manifest = log_dir / log_name

    if not manifest.exists():
        cprint(RED, f"  {manifest} not found.")
        return

    entries = []
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
                entry["new_path"], entry["original_path"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            entries.append(entry)

    if not entries:
        cprint(YELLOW, "  Nothing to undo.")
        return

    batch = ask_int(
        f"Moves to reverse (1-{len(entries)}, 0=all)",
        0,
        len(entries),
        min(settings.batch_size, len(entries)),
    )
    selected_count = len(entries) if batch == 0 else batch
    selected = entries[-selected_count:]
    remaining = entries[:-selected_count]
    console.print(Panel(
        f"{selected_count} of {len(entries)} most recent {('renames' if mode == 'r' else 'moves')} "
        "will be restored. Any unselected entries remain in the undo log.",
        title="Undo plan",
        border_style="warn",
        box=box.SQUARE,
    ))
    if not ask_yes_no(f"Restore these {selected_count} files", default=False):
        cprint(YELLOW, "  Aborted.")
        return

    restored: set[str] = set()
    leftovers = []
    missing = 0
    total = len(selected)

    for i, entry in enumerate(reversed(selected), 1):
        current = Path(entry["new_path"])
        original = Path(entry["original_path"])
        if not current.exists() or current.is_symlink():
            missing += 1
            cprint(YELLOW, f"  [{i}/{total}] missing: {current}")
            continue
        try:
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(current), str(collision_safe(original.parent, original.name)))
        except (OSError, shutil.Error) as e:
            leftovers.append(entry)
            cprint(RED, f"  [{i}/{total}] failed: {current} ({e})")
            continue
        restored.add(str(original))
        cprint(DIM, f"  [{i}/{total}] {current.name}")

    if mode == "s":
        prune_resume_log(restored)
    manifest.write_text(
        "".join(json.dumps(e) + "\n" for e in [*remaining, *reversed(leftovers)]),
        encoding="utf-8",
    )
    cprint(BOLD, f"\n  Undo: restored {len(restored)}, missing {missing}, failed {len(leftovers)}.\n")


def _notify_done(message: str) -> None:
    if sys.platform != "win32":
        return
    import ctypes
    flags = 0x00000040 | 0x00040000  # MB_ICONINFORMATION | MB_TOPMOST
    threading.Thread(
        target=ctypes.windll.user32.MessageBoxW,
        args=(None, message, "Video Sorter", flags),
    ).start()


def _print_summary(run: SortRun, total: int) -> None:
    stats = run.stats
    m, s = divmod(int(stats.elapsed_s), 60)
    handled = total - stats.not_processed
    avg = stats.elapsed_s / handled if handled else 0.0

    body = Table(show_header=False, box=None, padding=(0, 2, 0, 1))
    body.add_column(style="dim")
    body.add_column()
    if run.abort_reason:
        body.add_row("Stopped", f"[bad]{run.abort_reason}[/bad]")
    body.add_row("Time", f"{m}m {s:02d}s  (avg {avg:.1f}s/img, {run.workers} workers)")
    body.add_row("Moved", str(stats.moved))
    body.add_row("Clear", f"[good]{stats.clear}[/good]")
    body.add_row("Needs review", f"[warn]{stats.needs_review}[/warn]")
    body.add_row("Possible duplicates", f"[warn]{stats.possible_duplicates}[/warn]  (review lane)")
    body.add_row("No matching folder", f"[choice]{stats.unmatched}[/choice]  (left in source)")
    body.add_row("Duplicates", f"{stats.duplicates}  (left in source)")
    body.add_row("Passes", f"{stats.fast_accepted} fast-accepted, {stats.full_pass} full")
    if stats.errors:
        body.add_row("Failed", f"[bad]{stats.errors}[/bad]  (see {SESSION.retry_queue})")
    if stats.not_processed:
        body.add_row("Unprocessed", f"[warn]{stats.not_processed}[/warn]")
    temp_bytes = run.arena.bytes_written() if run.arena is not None else 0
    body.add_row("Temp used", f"{temp_bytes} bytes (cleaned)")
    console.print(Panel(body, title="Summary", border_style="line", box=box.SQUARE, expand=True))

    if stats.category_counts:
        dist = Table(title="Distribution", box=None, padding=(0, 1, 0, 1))
        dist.add_column("Folder", style="dim")
        dist.add_column("Count", justify="right")
        dist.add_column("")
        for cat, count in sorted(stats.category_counts.items(), key=lambda kv: -kv[1]):
            dist.add_row(cat, str(count), f"[dim]{'▪' * min(count, 40)}[/dim]")
        console.print(dist)

    if stats.ambiguous:
        flagged = stats.ambiguous >= AMBIGUOUS_SHARE_MIN_N
        amb = Table(title="Ambiguous matches by folder", box=box.SQUARE, padding=(0, 1, 0, 1))
        amb.add_column("Folder", style="dim")
        amb.add_column("Count", justify="right")
        amb.add_column("% of ambiguous", justify="right")
        amb.add_column("% of folder", justify="right")
        amb.add_column("")
        hotspot = False
        for cat, count in sorted(stats.ambiguous_counts.items(), key=lambda kv: -kv[1]):
            share = count / stats.ambiguous
            rate = count / stats.category_counts.get(cat, count)
            mark = ""
            if flagged and share >= AMBIGUOUS_SHARE_WARN:
                mark = "[warn]review hotspot[/warn]"
                hotspot = True
            amb.add_row(cat, str(count), f"{share:.0%}", f"{rate:.0%}", mark)
        console.print(amb)
        if hotspot:
            cprint(
                YELLOW,
                "  High ambiguous rate \u2014 consider tightening folder descriptions (see Settings).",
            )

    cprint(DIM, f"\n  Logs: {SESSION.run_log.resolve()}, {SESSION.resume_log.resolve()}\n")


def _write_run_stats(
    run: SortRun,
    total: int,
    started: datetime,
    dry_run: bool,
    dest_root: Path,
) -> Path:
    stats = run.stats
    handled = total - stats.not_processed
    path = dest_root / f"run_stats_{started:%Y%m%d_%H%M%S}.json"
    record = {
        "started": started.isoformat(),
        "finished": datetime.now().isoformat(),
        "dry_run": dry_run,
        "workers": run.workers,
        "requested": total,
        "handled": handled,
        "avg_s_per_image": round(stats.elapsed_s / handled, 3) if handled else 0.0,
        "error_rate": round(stats.errors / total, 4) if total else 0.0,
        "abort_reason": run.abort_reason,
        **asdict(stats),
    }
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="video-sorter",
        description="Sort, review, and rename videos with a local vision workflow.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.parse_args()
    try:
        _main()
    except KeyboardInterrupt:
        cprint(YELLOW, "\n  Stopped.")
        sys.exit(130)


def _main() -> None:
    removed = sweep_orphan_temp()
    if removed:
        cprint(DIM, f"  Removed {removed} stale temp director(y/ies) from earlier interrupted runs.")
    arena = TempArena()
    install_cleanup_hooks(arena)
    hw = detect_hardware()
    settings = Settings(hw)
    settings.arena = arena
    last_action = ""
    handlers = {
        "sort": lambda: run_classify_move(settings, dry_run=False),
        "preview": lambda: run_classify_move(settings, dry_run=True),
        "rename": lambda: run_rename(settings),
        "subfolders": lambda: run_folder_sort(settings),
        "reclassify": lambda: reclassify_unmatched_images(settings),
        "descriptions": lambda: run_edit_descriptions(settings),
        "undo": lambda: undo_last_run(settings),
        "settings": settings.configure,
    }
    titles = {action: title for action, title, _detail, _command in WORKFLOWS}
    while True:
        action = VideoSorterApp(settings, last_action).run()
        if not action or action == "quit":
            return
        handler = handlers.get(action)
        if handler is None:
            continue
        handler()
        last_action = f"Last workflow opened: {titles[action]} · {datetime.now():%H:%M}"
