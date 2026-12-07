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
    "VIDEO_SORTER_LM_URL",
    "http://localhost:1234/v1/chat/completions",
)
MODEL = os.environ.get("VIDEO_SORTER_MODEL", "").strip()
API_KEY = os.environ.get("VIDEO_SORTER_API_KEY", "")


def application_state_dir() -> Path:
    configured = os.environ.get("VIDEO_SORTER_STATE_DIR")
    return Path(configured).expanduser() if configured else Path.home() / ".video-sorter"


IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".ico"}
VIDEO_EXTS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
    ".wmv", ".flv", ".mpg", ".mpeg", ".3gp", ".ts", ".m2ts",
}
# Windows MAX_PATH=260; reserve 80 for folder path, 10 for collision suffix
MAX_FILENAME_STEM = 120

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

NEEDS_REVIEW_DIR = "needs_review"
POSSIBLE_DUPLICATE_DIR = "possible_duplicate"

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

# ffmpeg / ffprobe
FFMPEG_BIN = os.environ.get("VIDEO_SORTER_FFMPEG", "ffmpeg")
FFPROBE_BIN = os.environ.get("VIDEO_SORTER_FFPROBE", "ffprobe")
FFMPEG_FRAME_TIMEOUT_S = 20   # per single-frame grab; corrupt/truncated files must not hang a worker
FFPROBE_TIMEOUT_S = 10

MAX_VIDEO_DURATION_S = 3 * 3600  # files longer than this: route straight to needs_review, do not full-decode

# Duration-tiered full-pass frame counts. (max_duration_s, frame_count)
FRAME_COUNT_TIERS = (
    (15, 3),
    (120, 5),
    (600, 8),
    (1800, 12),
    (float("inf"), 16),
)
FAST_SUBSET_SIZE = 3  # first/middle/last of the tier's timestamp list

WORKING_FRAME_PX = 640   # resolution ffmpeg extracts at; Pillow downsizes from this per pass
SHEET_BUDGET_PX = 1536   # hard cap on total contact-sheet width/height
SAMPLE_EDGE_MARGIN = 0.03  # keep 3% clear of true start/end; avoids black/fade frames

# Dedup
PHASH_HAMMING_NEAR_DUP = 6  # Hamming distance <= this on the 3-frame fingerprint => "possible duplicate"

# Log rotation
MAX_RUN_LOG_BYTES = 10 * 1024 * 1024
RUN_LOG_BACKUPS = 3

# Temp hygiene
TEMP_PREFIX = "video_sorter_"
ORPHAN_TEMP_MAX_AGE_H = 6

# GPU / NVDEC decode
GPU_DECODE_PREFERRED = True

# Audio transcription; built, GPU-accelerated, default OFF (Section 11)
TRANSCRIPTION_ENABLED = False
WHISPER_MODEL = "distil-large-v3"
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE_TYPE = "float16"
TRANSCRIPT_PROMPT_CHARS = 400

# Scene-detection supplement to uniform sampling
SCENE_DETECT_THRESHOLD = 0.4
SCENE_DETECT_MAX_SHARE = 0.5

# Multi-image mode auto-detection
MULTI_IMAGE_PROBE_TIMEOUT_S = 10

# Burned-in timestamp labels on contact-sheet tiles
LABEL_TILES_WITH_TIMESTAMPS = True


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
    copy_instead_of_move: bool = False
    max_video_duration_s: float = MAX_VIDEO_DURATION_S


@dataclass
class RenameConfig:
    source_dirs: list[Path]
    images: list[Path]
    force_all: bool = False
    dry_run: bool = True


@dataclass
class FolderSortConfig:
    """Inputs for categorizing videos within one directory."""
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
    copy_instead_of_move: bool = False
    max_video_duration_s: float = MAX_VIDEO_DURATION_S


@dataclass
class RunStats:
    moved: int = 0
    clear: int = 0
    ambiguous: int = 0
    unmatched: int = 0
    needs_review: int = 0
    possible_duplicates: int = 0
    duplicates: int = 0
    errors: int = 0
    fast_accepted: int = 0
    full_pass: int = 0
    not_processed: int = 0
    elapsed_s: float = 0.0
    unmatched_items: list[dict[str, str | float | None]] = field(default_factory=list)
    category_counts: dict[str, int] = field(default_factory=dict)
    ambiguous_counts: dict[str, int] = field(default_factory=dict)
