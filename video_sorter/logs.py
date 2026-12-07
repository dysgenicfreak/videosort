"""
All log paths are resolved through SESSION at call time, not at import time,
so callers can configure the session root before the first write.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

from .config import MAX_RUN_LOG_BYTES, RUN_LOG_BACKUPS, SESSION

_FILE_LOCK = threading.Lock()


def rotate_run_log() -> bool:
    """
    .log -> .log.1 -> ... -> .log.N, dropping the oldest, when the run log is
    over MAX_RUN_LOG_BYTES. Checked once per process start; no mid-run rotation.
    """
    log = SESSION.run_log
    try:
        if not log.exists() or log.stat().st_size < MAX_RUN_LOG_BYTES:
            return False
        oldest = log.with_name(f"{log.name}.{RUN_LOG_BACKUPS}")
        oldest.unlink(missing_ok=True)
        for i in range(RUN_LOG_BACKUPS - 1, 0, -1):
            candidate = log.with_name(f"{log.name}.{i}")
            if candidate.exists():
                candidate.replace(log.with_name(f"{log.name}.{i + 1}"))
        log.replace(log.with_name(f"{log.name}.1"))
        return True
    except OSError:
        return False


def append_jsonl(path: Path, record: dict) -> None:
    with _FILE_LOCK, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def append_log(line: str) -> None:
    with _FILE_LOCK, SESSION.run_log.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_resume_state() -> tuple[set[str], set[str], dict[str, str]]:
    """Returns (source paths already sorted, digests already sorted, fingerprints -> original path)."""
    paths: set[str] = set()
    digests: set[str] = set()
    fingerprints: dict[str, str] = {}
    log = SESSION.resume_log
    if not log.exists():
        return paths, digests, fingerprints
    with log.open(encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
                paths.add(entry["src"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            if entry.get("hash"):
                digests.add(entry["hash"])
            fingerprint = entry.get("fingerprint")
            if isinstance(fingerprint, str) and fingerprint:
                fingerprints[fingerprint] = entry["src"]
    return paths, digests, fingerprints


def prune_resume_log(sources: set[str]) -> None:
    log = SESSION.resume_log
    if not log.exists():
        return
    kept: list[str] = []
    with log.open(encoding="utf-8") as f:
        for line in f:
            try:
                drop = json.loads(line).get("src") in sources
            except (json.JSONDecodeError, AttributeError):
                drop = False
            if not drop:
                kept.append(line if line.endswith("\n") else line + "\n")
    tmp = log.with_name(log.name + ".tmp")
    tmp.write_text("".join(kept), encoding="utf-8")
    tmp.replace(log)


def write_retry_queue(failures: list) -> None:
    queue = SESSION.retry_queue
    if not failures:
        queue.unlink(missing_ok=True)
        return
    stamp = datetime.now().isoformat()
    tmp = queue.with_name(queue.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for item in failures:
            f.write(json.dumps({
                "src": str(item.path), "stage": item.stage,
                "error": item.message, "ts": stamp,
            }) + "\n")
    tmp.replace(queue)


def load_retry_queue() -> list[Path]:
    """Returns existing source Paths recorded in retry_queue.jsonl, preserving order."""
    queue = SESSION.retry_queue
    if not queue.is_file():
        return []
    seen: set[str] = set()
    paths: list[Path] = []
    with queue.open(encoding="utf-8") as f:
        for line in f:
            try:
                src = json.loads(line).get("src")
            except (json.JSONDecodeError, AttributeError):
                continue
            if isinstance(src, str) and src and src not in seen:
                p = Path(src)
                if p.is_file() and not p.is_symlink():
                    seen.add(src)
                    paths.append(p)
    return paths
