from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from .config import (
    IMAGE_EXTS,
    MAX_FILENAME_STEM,
    MEANINGFUL_MIN_WORDS,
    MEANINGLESS_STEM_PATTERNS,
    NEEDS_REVIEW_DIR,
    VIDEO_EXTS,
)

_INVALID_CHARS = re.compile(r'[\\/:*?"<>|]')
_CONTROL_CHARS = re.compile(r"[\x00-\x1f]")
_MULTI_SPACE = re.compile(r"\s+")
# Additive, not a replacement: a mixed image+video library stays a config choice.
RECOGNIZED_EXTS = IMAGE_EXTS | VIDEO_EXTS

_MEANINGLESS = [re.compile(p, re.IGNORECASE) for p in MEANINGLESS_STEM_PATTERNS]
_FILENAME_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
_RESERVED_WINDOWS_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def make_safe_filename(raw_name: str, ext: str) -> str:
    """Sanitizes a model-generated name for Windows; trims at a word boundary."""
    clean = _CONTROL_CHARS.sub("", raw_name).replace("_", " ")
    clean = _INVALID_CHARS.sub("", clean)
    clean = _MULTI_SPACE.sub(" ", clean).strip()

    if len(clean) > MAX_FILENAME_STEM:
        words = clean.split(" ")
        parts: list[str] = []
        length = 0
        for w in words:
            needed = len(w) + (1 if parts else 0)
            if length + needed > MAX_FILENAME_STEM:
                break
            parts.append(w)
            length += needed
        clean = " ".join(parts) if parts else clean[:MAX_FILENAME_STEM]

    if clean.split(".", 1)[0].casefold() in _RESERVED_WINDOWS_NAMES:
        clean = f"_{clean}"

    return f"{clean}{ext}" if clean else f"unnamed{ext}"


def safe_category_name(raw_name: str) -> str:
    """Returns a single safe folder name, or empty for unsafe/reserved names."""
    clean = _MULTI_SPACE.sub(" ", _CONTROL_CHARS.sub("", _INVALID_CHARS.sub("", raw_name))).strip(" .")
    clean = clean[:60].rstrip(" .")
    device_name = clean.split(".", 1)[0].casefold()
    if (
        not clean
        or clean.startswith(".")
        or device_name in _RESERVED_WINDOWS_NAMES
        or clean.casefold() in _OPERATIONAL_DIRS
    ):
        return ""
    return clean


def safe_dest_path(dest_root: Path, relative_folder: str) -> Path:
    """
    Resolves a slash-separated folder path under dest_root, rejecting traversal
    segments and symbolic links in any existing path component.
    """
    parts = [p for p in relative_folder.replace("\\", "/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise OSError(f"unsafe destination folder path: {relative_folder!r}")
    target = dest_root.joinpath(*parts)
    root_resolved = dest_root.resolve()
    target_resolved = target.resolve()
    if root_resolved != target_resolved and root_resolved not in target_resolved.parents:
        raise OSError(f"destination escapes root: {relative_folder!r}")
    current = dest_root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise OSError(f"destination contains a symbolic link: {current}")
    return target


def is_meaningful_filename(stem: str) -> bool:
    """
    Returns True if the stem looks like a human-written description rather than
    a system-generated identifier. Used by rename mode to skip already-good names.
    """
    if any(pat.search(stem) for pat in _MEANINGLESS):
        return False
    words = _FILENAME_WORD.findall(stem)
    return len(words) >= MEANINGFUL_MIN_WORDS or (len(words) == 1 and len(words[0]) >= 3)


def collision_safe(dest_dir: Path, filename: str) -> Path:
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    ext = Path(filename).suffix
    i = 1
    while True:
        candidate = dest_dir / f"{stem}_{i}{ext}"
        if not candidate.exists():
            return candidate
        i += 1


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def move_file(source: Path, dest: Path, *, copy_only: bool = False) -> None:
    """
    Moves (or copies) source to dest. Never leaves a truncated file where the
    original used to be: across filesystems, shutil.move is copy-then-delete
    with no verification, so we copy, verify by size, then delete the original.
    """
    if copy_only:
        shutil.copy2(source, dest)
        return
    if source.stat().st_dev == dest.parent.stat().st_dev:
        shutil.move(str(source), str(dest))
        return
    shutil.copy2(source, dest)
    if dest.stat().st_size != source.stat().st_size:
        dest.unlink(missing_ok=True)
        raise OSError(f"size mismatch after cross-filesystem copy of {source}")
    source.unlink()


DESCRIPTIONS_FILENAME = "folder_descriptions.json"


def descriptions_path_for(directory: Path) -> Path:
    """
    folder_descriptions.json lives inside the working directory (source or dest),
    not at a hardcoded repo path.
    """
    return directory / DESCRIPTIONS_FILENAME


def load_folder_descriptions(path: Path) -> dict[str, str]:
    """
    Case-insensitive folder path -> description. Nested objects in JSON map to
    slash-separated paths, such as {"Category": {"Subcategory": "..."}}.
    """
    try:
        if not path.is_file():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        descriptions: dict[str, str] = {}

        def visit(prefix: str, node: dict) -> None:
            if prefix and isinstance(node.get("_description"), (str, int, float)):
                descriptions[prefix.casefold()] = str(node["_description"]).strip()
            for key, value in node.items():
                if key == "_description":
                    continue
                folder_path = f"{prefix}/{key}" if prefix else str(key)
                if isinstance(value, dict):
                    visit(folder_path, value)
                elif isinstance(value, (str, int, float)):
                    descriptions[folder_path.casefold()] = str(value).strip()

        visit("", raw)
        return descriptions
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def save_folder_descriptions(path: Path, descriptions: dict[str, str]) -> None:
    """Writes folder paths as keys, using Parent/Child for subfolder descriptions."""
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as file:
            temporary = Path(file.name)
            json.dump(descriptions, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    except OSError:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


_OPERATIONAL_DIRS = {NEEDS_REVIEW_DIR.casefold(), "__pycache__"}


def _is_valid_category_dir(entry: Path) -> bool:
    return (
        entry.is_dir()
        and not entry.is_symlink()
        and not entry.name.startswith(".")
        and entry.name.casefold() not in _OPERATIONAL_DIRS
    )


def get_categories(dest_root: Path) -> list[str]:
    """Lists valid top-level category folders, ignoring operational, hidden, and symlink paths."""
    return sorted(
        (d.name for d in dest_root.iterdir() if _is_valid_category_dir(d)),
        key=str.casefold,
    )


def get_child_folders(parent: Path) -> list[str]:
    """Direct subdirectories of parent, excluding operational, hidden, and symlink dirs."""
    return sorted(
        (d.name for d in parent.iterdir() if _is_valid_category_dir(d)),
        key=str.casefold,
    )


def get_folder_paths(
    parent: Path,
    max_depth: int | None = None,
    excluded_roots: set[str] | None = None,
) -> list[str]:
    """Returns all non-operational folders as relative slash-separated paths."""
    paths: list[str] = []
    excluded = {name.casefold() for name in (excluded_roots or set())}

    def visit(directory: Path, prefix: str, depth: int) -> None:
        if max_depth is not None and depth > max_depth:
            return
        try:
            children = sorted(
                (item for item in directory.iterdir() if _is_valid_category_dir(item)),
                key=lambda item: item.name.casefold(),
            )
        except OSError:
            return
        for child in children:
            if depth == 1 and child.name.casefold() in excluded:
                continue
            relative = f"{prefix}/{child.name}" if prefix else child.name
            paths.append(relative)
            visit(child, relative, depth + 1)

    visit(parent, "", 1)
    return paths
