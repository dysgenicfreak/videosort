"""
Central configuration. No path, folder name, or user-specific value is
hardcoded here. Runtime paths (logs, manifests) are derived from a session
root that the CLI sets before the first log write.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


class _SessionPaths:
    """
    Lazily-resolved paths anchored to the directory the CLI runs from.
    Call configure() once at startup before any log write.
    Raises RuntimeError if accessed before configuration.
    """
    _root: Path | None = None

    def configure(self, root: Path) -> None:
        self._root = root.resolve()

    def _r(self, name: str) -> Path:
        if self._root is None:
            raise RuntimeError("SessionPaths.configure() not called")
        return self._root / name

    @property
    def resume_log(self) -> Path:
        return self._r("sort_resume.jsonl")

    @property
    def run_log(self) -> Path:
        return self._r("sort_run.log")

    @property
    def undo_manifest(self) -> Path:
        return self._r("undo_last_run.jsonl")

    @property
    def retry_queue(self) -> Path:
        return self._r("retry_queue.jsonl")


SESSION = _SessionPaths()

LM_URL = os.environ.get(
    "IMAGE_SORTER_LM_URL",
    "http://localhost:1234/v1/chat/completions",
)
MODEL = os.environ.get("IMAGE_SORTER_MODEL", "").strip()
API_KEY = os.environ.get("IMAGE_SORTER_API_KEY", "")


def application_state_dir() -> Path:
    configured = os.environ.get("IMAGE_SORTER_STATE_DIR")
    return Path(configured).expanduser() if configured else Path.home() / ".image-sorter"


IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".ico"}
# Windows MAX_PATH=260; reserve 80 for folder path, 10 for collision suffix
MAX_FILENAME_STEM = 120

NEEDS_REVIEW_DIR = "needs_review"

# Two-pass resolution strategy constants
FAST_PX = 256
FULL_PX_FLAT = 384
FULL_PX_PHOTO = 512
PHOTO_ENTROPY_MIN = 6.0
DIRECT_CONFIDENCE = 0.95
LOW_CONFIDENCE = 0.6
CHILD_CONFIDENCE = 0.80
CATEGORY_REFRESH_S = 5.0
FAST_MAX_TOKENS = 120
FULL_MAX_TOKENS = 160
REQUEST_TIMEOUT_S = 90
RETRY_TIMEOUT_S = 240
RETRY_MAX_TOKENS = 300
HTTP_TRANSIENT_RETRIES = 2

PREFETCH_PER_WORKER = 2
AMBIGUOUS_SHARE_WARN = 0.4
AMBIGUOUS_SHARE_MIN_N = 10

# Subfolder & batch defaults
FLAT_SUBFOLDER_LIMIT = 25
DEFAULT_MAX_SUBFOLDER_DEPTH = 4
BATCH_ORDERS = ("folder", "random", "newest", "oldest", "largest", "smallest")
SUBFOLDER_MODES = ("off", "hierarchical", "flat")

# Rename-mode: filenames that look like system-generated noise.
MEANINGLESS_STEM_PATTERNS = [
    r"^\d{8}[_-]\d{6}(?:[_-]\d+)?$",
    r"^(?:IMG|DSC|PXL|PIC|CAM|MVIMG|VID)[_-]?\d+$",
    r"^\d{10,}$",
    r"^(?=[A-Za-z0-9_-]{12,}$)(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9_-]+$",
    r"^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$",
    r"^[0-9a-f]{32}$",
]

MEANINGFUL_MIN_WORDS = 2


@dataclass
class RunConfig:
    source_dirs: list[Path]
    dest_root: Path
    images: list[Path]
    batch: int
    workers: int
    resume: bool
    dry_run: bool
    randomize_batch: bool = False
    batch_order: str = "folder"
    chunk_size: int = 0
    per_folder_cap: int = 0
    confidence_threshold: float = LOW_CONFIDENCE
    folder_descriptions_path: Path | None = None
    excluded_categories: set[str] = field(default_factory=set)
    subfolder_mode: str = "off"
    max_subfolder_depth: int = DEFAULT_MAX_SUBFOLDER_DEPTH


@dataclass
class RenameConfig:
    source_dirs: list[Path]
    images: list[Path]
    force_all: bool = False
    dry_run: bool = True


@dataclass
class FolderSortConfig:
    """Inputs for categorizing images within one directory."""
    parent_dir: Path
    images: list[Path]
    workers: int
    dry_run: bool
    randomize_batch: bool = False
    batch_order: str = "folder"
    chunk_size: int = 0
    per_folder_cap: int = 0
    confidence_threshold: float = LOW_CONFIDENCE
    folder_descriptions_path: Path | None = None
    subfolder_mode: str = "hierarchical"
    max_subfolder_depth: int = DEFAULT_MAX_SUBFOLDER_DEPTH


@dataclass
class RunStats:
    moved: int = 0
    clear: int = 0
    ambiguous: int = 0
    unmatched: int = 0
    needs_review: int = 0
    duplicates: int = 0
    errors: int = 0
    fast_accepted: int = 0
    full_pass: int = 0
    not_processed: int = 0
    elapsed_s: float = 0.0
    unmatched_items: list[dict[str, str | float | None]] = field(default_factory=list)
    category_counts: dict[str, int] = field(default_factory=dict)
    ambiguous_counts: dict[str, int] = field(default_factory=dict)
