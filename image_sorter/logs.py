"""
All log paths are resolved through SESSION at call time, not at import time,
so callers can configure the session root before the first write.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

from .config import SESSION

_FILE_LOCK = threading.Lock()


def append_jsonl(path: Path, record: dict) -> None:
    with _FILE_LOCK, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def append_log(line: str) -> None:
    with _FILE_LOCK, SESSION.run_log.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_resume_state() -> tuple[set[str], set[str]]:
    """Returns (source paths already sorted, content digests already sorted)."""
    paths: set[str] = set()
    digests: set[str] = set()
    log = SESSION.resume_log
    if not log.exists():
        return paths, digests
    with log.open(encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
                paths.add(entry["src"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            if entry.get("hash"):
                digests.add(entry["hash"])
    return paths, digests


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
