from __future__ import annotations

import base64
import hashlib
import queue
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rich import box
from rich.console import Console, ConsoleOptions, RenderResult
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from .classify import ClassifyResult, VisionServerUnreachable, classify, classify_child_folder
from .config import (
    API_KEY,
    CATEGORY_REFRESH_S,
    DEFAULT_MAX_SUBFOLDER_DEPTH,
    DIRECT_CONFIDENCE,
    FAST_PX,
    LM_URL,
    LOW_CONFIDENCE,
    MODEL,
    NEEDS_REVIEW_DIR,
    PREFETCH_PER_WORKER,
    REQUEST_TIMEOUT_S,
    RETRY_MAX_TOKENS,
    RETRY_TIMEOUT_S,
    SESSION,
    RunStats,
)
from .controls import RunControls
from .fs_ops import (
    DESCRIPTIONS_FILENAME,
    _mtime,
    collision_safe,
    encode_full,
    encode_jpeg,
    get_categories,
    get_child_folders,
    get_folder_paths,
    is_meaningful_filename,
    load_folder_descriptions,
    make_safe_filename,
    safe_dest_path,
)
from .logs import append_jsonl, append_log


@dataclass
class Prefetched:
    seq: int
    path: Path
    b64: str = ""
    digest: str = ""
    error: str = ""


@dataclass
class Failure:
    path: Path
    stage: str
    message: str


def fmt_eta(elapsed: float, done: int, total: int) -> str:
    if done == 0:
        return "ETA unknown"
    m, s = divmod(int((total - done) * elapsed / done), 60)
    return f"ETA {m}m {s:02d}s"


def fmt_elapsed(elapsed: float) -> str:
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}m {s:02d}s"


class Dashboard:
    """
    Live renderable: fixed stats panel on top, rolling recent lines below.
    push() must be called with state_lock held; rendering takes the same lock
    only to copy the numbers it needs.
    """

    def __init__(
        self,
        total: int,
        workers: int,
        dry_run: bool,
        stats: RunStats,
        state_lock: threading.Lock,
        controls: RunControls | None = None,
        batch_label: str = "",
    ) -> None:
        self.total = total
        self.workers = workers
        self.dry_run = dry_run
        self.stats = stats
        self.state_lock = state_lock
        self.controls = controls
        self.batch_label = batch_label
        self.done = 0
        self.recent: deque[Text] = deque(maxlen=80)
        self.started = time.monotonic()

    def push(self, done: int, line: Text) -> None:
        self.done = done
        self.recent.append(line)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        with self.state_lock:
            snap = {
                "clear": self.stats.clear,
                "needs_review": self.stats.needs_review,
                "unmatched": self.stats.unmatched,
                "duplicates": self.stats.duplicates,
                "errors": self.stats.errors,
                "fast_accepted": self.stats.fast_accepted,
                "full_pass": self.stats.full_pass,
                "category_counts": dict(self.stats.category_counts),
            }
            done = self.done
            recent = list(self.recent)

        elapsed = time.monotonic() - self.started
        frac = done / self.total if self.total else 1.0
        filled = int(30 * frac)
        rate = done / elapsed * 60 if elapsed > 0 else 0.0
        avg = elapsed / done if done else 0.0

        body = Text()
        body.append(f"[{'█' * filled}{'░' * (30 - filled)}] {frac * 100:5.1f}%  {done}/{self.total}\n")
        body.append(
            f"elapsed {fmt_elapsed(elapsed)}  avg {avg:.1f}s/img  "
            f"{rate:.1f} img/min  {fmt_eta(elapsed, done, self.total)}\n",
            "dim",
        )
        if self.controls is not None and self.controls.paused.is_set():
            body.append("PAUSED  press p/space to resume\n", "warn")
        for label, key, style in (
            ("CLEAR", "clear", "good"),
            ("REVIEW", "needs_review", "warn"),
            ("NO MATCH", "unmatched", "muted"),
            ("DUP", "duplicates", "muted"),
            ("FAIL", "errors", "bad"),
        ):
            body.append(f"{label} {snap[key]}  ", style)
        body.append(f"fast {snap['fast_accepted']} / full {snap['full_pass']}\n", "dim")

        top = sorted(snap["category_counts"].items(), key=lambda kv: -kv[1])[:8]
        peak = top[0][1] if top else 1
        body.append("Distribution\n", "bold")
        for cat, count in top:
            body.append(f"  {cat[:26]:<26} {count:>4} {'▪' * max(1, round(24 * count / peak))}\n", "dim")

        hint = "p/space pause  q quit" if self.controls is not None else ""
        batch_part = f"  {self.batch_label}" if self.batch_label else ""
        title = f"Image Sorter{' [PREVIEW]' if self.dry_run else ''}{batch_part}  workers={self.workers}"
        yield Panel(body, title=title, subtitle=hint, border_style="choice", box=box.SQUARE)

        panel_rows = body.plain.count("\n") + 3
        room = max(1, console.size.height - panel_rows - 1)
        for line in recent[-room:]:
            yield line


class SortRun:
    """
    Owns all shared mutable state for a sorting session.

    Locks: state_lock guards stats, counters, seen_hashes, failures,
    child_folder_cache. move_lock serialises destination choice + rename so
    two workers never pick the same collision-free name. Neither is held
    across a network call.
    """

    def __init__(
        self,
        dest_root: Path,
        categories: list[str],
        workers: int,
        dry_run: bool,
        seen_hashes: set[str],
        console: Console,
        controls: RunControls | None = None,
        decode_threads: int = 4,
        confidence_threshold: float = LOW_CONFIDENCE,
        descriptions_path: Path | None = None,
        excluded_categories: set[str] | None = None,
        lm_url: str = LM_URL,
        model: str = MODEL,
        api_key: str = API_KEY,
        use_child_folders: bool = False,
        subfolder_mode: str = "off",
        max_subfolder_depth: int = DEFAULT_MAX_SUBFOLDER_DEPTH,
    ) -> None:
        self.controls = controls or RunControls()
        self.decode_threads = max(1, decode_threads)
        self.dest_root = dest_root
        self.review_dir = dest_root / NEEDS_REVIEW_DIR
        self.excluded_categories = {name.casefold() for name in (excluded_categories or set())}
        self.categories = [name for name in categories if name.casefold() not in self.excluded_categories]
        self.category_set = set(self.categories)
        self.cat_lower = {name.casefold(): name for name in self.categories}
        self.workers = workers
        self.dry_run = dry_run
        self.seen_hashes = seen_hashes
        self.console = console
        self.confidence_threshold = confidence_threshold
        self.lm_url = lm_url
        self.model = model
        self.api_key = api_key
        if use_child_folders and subfolder_mode == "off":
            subfolder_mode = "hierarchical"
        self.subfolder_mode = subfolder_mode
        self.max_subfolder_depth = max(1, max_subfolder_depth)

        self.descriptions_path = descriptions_path or (dest_root / DESCRIPTIONS_FILENAME)
        self.descriptions_mtime = _mtime(self.descriptions_path)
        self.descriptions = load_folder_descriptions(self.descriptions_path)
        self.last_refresh = time.monotonic()

        self.stats = RunStats()
        self.failures: dict[Path, Failure] = {}
        self.child_folder_cache: dict[str, list[str]] = {}
        self.completed = 0
        self.dashboard: Dashboard | None = None
        self.abort_reason = ""
        self.abort = threading.Event()
        self.state_lock = threading.Lock()
        self.move_lock = threading.Lock()

    def process_batch(
        self,
        paths: list[Path],
        *,
        retry: bool = False,
        batch_label: str = "",
    ) -> None:
        total = len(paths)
        if not total:
            return
        frames: queue.Queue[Prefetched | None] = queue.Queue(
            maxsize=self.workers * PREFETCH_PER_WORKER,
        )
        self.completed = 0

        if retry:
            self.failures = {}
            self.stats.errors = 0

        self.dashboard = Dashboard(
            total, self.workers, self.dry_run, self.stats,
            self.state_lock, self.controls, batch_label=batch_label,
        )
        started = time.monotonic()

        self.controls.start()
        producer = threading.Thread(
            target=self._prefetch, args=(paths, frames), daemon=True,
        )
        pool = ThreadPoolExecutor(max_workers=self.workers)
        futures = []
        try:
            with Live(self.dashboard, console=self.console, refresh_per_second=4, screen=True):
                producer.start()
                futures = [pool.submit(self._consume, frames, retry) for _ in range(self.workers)]
                for fut in futures:
                    fut.result()
        except KeyboardInterrupt:
            self._abort("interrupted by user (Ctrl+C)")
            for fut in futures:
                fut.result()
        finally:
            pool.shutdown(wait=True)
            self.controls.stop()
        producer.join()

        if self.controls.quit.is_set() and not self.abort.is_set():
            self._abort("stopped by user (q)")

        self.stats.elapsed_s += time.monotonic() - started
        if not retry:
            self.stats.not_processed += total - self.completed

    def _prefetch(self, paths: list[Path], frames: queue.Queue) -> None:
        inflight = threading.Semaphore(self.workers * PREFETCH_PER_WORKER)

        def decode_one(seq: int, path: Path) -> Prefetched:
            try:
                jpeg = encode_jpeg(path, FAST_PX)
            except Exception as e:
                return Prefetched(seq, path, error=f"{type(e).__name__}: {e}")
            digest = hashlib.blake2b(jpeg, digest_size=16).hexdigest()
            return Prefetched(seq, path, base64.b64encode(jpeg).decode(), digest)

        def on_done(fut) -> None:
            try:
                frames.put(fut.result())
            finally:
                inflight.release()

        with ThreadPoolExecutor(max_workers=self.decode_threads) as decoder:
            for seq, path in enumerate(paths, 1):
                if self.abort.is_set() or self.controls.quit.is_set():
                    break
                inflight.acquire()
                decoder.submit(decode_one, seq, path).add_done_callback(on_done)
        for _ in range(self.workers):
            frames.put(None)

    def _consume(self, frames: queue.Queue, retry: bool) -> None:
        while True:
            while (
                self.controls.paused.is_set()
                and not self.controls.quit.is_set()
                and not self.abort.is_set()
            ):
                time.sleep(0.1)
            item = frames.get()
            if item is None:
                return
            if self.abort.is_set() or self.controls.quit.is_set():
                continue
            try:
                self._handle(item, retry)
            except Exception as e:
                self._fail(item, "internal", f"{type(e).__name__}: {e}")

    def _handle(self, item: Prefetched, retry: bool) -> None:
        started = time.monotonic()
        if item.error:
            self._fail(item, "encode", item.error)
            return

        with self.state_lock:
            duplicate = item.digest in self.seen_hashes
            if not duplicate:
                self.seen_hashes.add(item.digest)
        if duplicate:
            self._skip_duplicate(item)
            return

        try:
            result = self._classify(item, retry)
        except VisionServerUnreachable as e:
            with self.state_lock:
                self.seen_hashes.discard(item.digest)
            self._abort(f"Vision server unreachable at {self.lm_url}: {e}")
            return

        if result.error:
            self._fail(item, "classify", result.error)
            return
        self._place(item, result, time.monotonic() - started)

    def _refresh_categories(self) -> None:
        """
        Picks up category folders (and description edits) created while the run
        is in progress. At most one worker scans per CATEGORY_REFRESH_S.
        """
        with self.state_lock:
            now = time.monotonic()
            if now - self.last_refresh < CATEGORY_REFRESH_S:
                return
            self.last_refresh = now
        try:
            if self.subfolder_mode == "flat":
                categories = get_folder_paths(
                    self.dest_root,
                    max_depth=self.max_subfolder_depth,
                    excluded_roots=self.excluded_categories,
                )
            else:
                categories = [
                    name for name in get_categories(self.dest_root)
                    if name.casefold() not in self.excluded_categories
                ]
        except OSError:
            return
        mtime = _mtime(self.descriptions_path)
        descriptions = (
            load_folder_descriptions(self.descriptions_path)
            if mtime != self.descriptions_mtime else None
        )
        with self.state_lock:
            added = sorted(set(categories) - set(self.categories), key=str.lower)
            self.categories = categories
            self.category_set = set(categories)
            self.cat_lower = {c.casefold(): c for c in categories}
            if descriptions is not None:
                self.descriptions = descriptions
                self.descriptions_mtime = mtime
            for name in added:
                assert self.dashboard is not None
                self.dashboard.push(self.completed, Text.assemble(
                    ("NEW    ", "choice"), f"category folder detected: {name}",
                    no_wrap=True, overflow="ellipsis",
                ))
        for name in added:
            append_log(f"NEW category folder detected: {name}")

    def _get_child_folders(self, rel_folder: str) -> list[str]:
        with self.state_lock:
            if rel_folder in self.child_folder_cache:
                return self.child_folder_cache[rel_folder]
        try:
            folder_path = safe_dest_path(self.dest_root, rel_folder)
            children = get_child_folders(folder_path)
        except OSError:
            children = []
        with self.state_lock:
            self.child_folder_cache[rel_folder] = children
        return children

    def _descend_subfolders(
        self,
        b64: str,
        root_folder: str,
        descriptions: dict[str, str],
    ) -> str | None:
        current = root_folder
        start_depth = len(root_folder.split("/"))
        for _ in range(start_depth, self.max_subfolder_depth):
            children = self._get_child_folders(current)
            if not children:
                break
            child = classify_child_folder(
                b64,
                children,
                descriptions,
                current,
                lm_url=self.lm_url,
                model=self.model,
                api_key=self.api_key,
            )
            if not child:
                break
            current = f"{current}/{child}"
        return current.removeprefix(f"{root_folder}/") if current != root_folder else None

    def _classify(self, item: Prefetched, retry: bool) -> ClassifyResult:
        self._refresh_categories()
        with self.state_lock:
            categories, cat_lower = self.categories, self.cat_lower
            category_set, descriptions = self.category_set, self.descriptions

        stem = item.path.stem
        filename_hint = stem if is_meaningful_filename(stem) else ""

        if not retry:
            fast = classify(
                item.b64, categories, cat_lower, descriptions,
                fast=True, filename_hint=filename_hint,
                lm_url=self.lm_url, model=self.model, api_key=self.api_key,
            )
            if self._fast_accepts(fast, category_set):
                with self.state_lock:
                    self.stats.fast_accepted += 1
                if self.subfolder_mode == "hierarchical" and self._get_child_folders(fast.folder):
                    try:
                        b64_full, _ = encode_full(item.path)
                        fast.child_folder = self._descend_subfolders(b64_full, fast.folder, descriptions)
                    except Exception:
                        pass
                return fast

        try:
            b64, _ = encode_full(item.path)
        except Exception as e:
            return ClassifyResult(
                "", "", True, "",
                error=f"encode: {type(e).__name__}: {e}",
                unmatched=True,
            )

        full = classify(
            b64, categories, cat_lower, descriptions, fast=False,
            filename_hint=filename_hint,
            timeout=RETRY_TIMEOUT_S if retry else REQUEST_TIMEOUT_S,
            max_tokens=RETRY_MAX_TOKENS if retry else None,
            lm_url=self.lm_url, model=self.model, api_key=self.api_key,
        )
        with self.state_lock:
            self.stats.full_pass += 1

        if (
            self.subfolder_mode == "hierarchical"
            and not full.error
            and not full.ambiguous
            and full.folder in category_set
            and full.confidence is not None
            and full.confidence >= max(self.confidence_threshold, DIRECT_CONFIDENCE)
        ):
            full.child_folder = self._descend_subfolders(b64, full.folder, descriptions)

        return full

    def _fast_accepts(self, result: ClassifyResult, category_set: set[str]) -> bool:
        return (
            not result.error
            and not result.ambiguous
            and result.folder in category_set
            and result.confidence is not None
            and result.confidence >= max(self.confidence_threshold, DIRECT_CONFIDENCE)
            and bool(result.reason.strip())
        )

    def _route(self, result: ClassifyResult) -> tuple[str, Path | None, str]:
        if result.unmatched or result.folder not in self.category_set:
            return "UNMATCHED", None, result.reason
        if (
            result.ambiguous
            or result.confidence is None
            or result.confidence < self.confidence_threshold
            or result.confidence < DIRECT_CONFIDENCE
        ):
            why = (
                f"uncertain match ({result.confidence:.2f}) to '{result.folder}': {result.reason}"
                if result.confidence is not None else
                f"model supplied no confidence for '{result.folder}': {result.reason}"
            )
            return "REVIEW", safe_dest_path(self.review_dir, result.folder), why
        target_rel = f"{result.folder}/{result.child_folder}" if result.child_folder else result.folder
        return "CLEAR", safe_dest_path(self.dest_root, target_rel), result.reason

    def _place(self, item: Prefetched, result: ClassifyResult, elapsed: float) -> None:
        try:
            kind, dest_dir, reason = self._route(result)
        except OSError as e:
            self._fail(item, "move", str(e))
            return

        if kind == "UNMATCHED":
            with self.state_lock:
                self.completed += 1
                done = self.completed
                self.stats.unmatched += 1
                self.stats.unmatched_items.append({
                    "path": str(item.path),
                    "suggested_folder": result.suggested_folder or None,
                    "reason": result.reason,
                    "confidence": result.confidence,
                })
                assert self.dashboard is not None
                candidate = f"  candidate: {result.suggested_folder}" if result.suggested_folder else ""
                self.dashboard.push(done, Text.assemble(
                    ("NO MATCH ", "muted"), item.path.name,
                    (candidate or "  left in source", "dim"),
                    no_wrap=True, overflow="ellipsis",
                ))
            append_log(
                f"[{item.seq:>3}] UNMATCHED  {item.path.name}  "
                f"(candidate={result.suggested_folder or 'none'}; {reason})"
            )
            return

        assert dest_dir is not None
        ext = item.path.suffix.lower()
        filename = make_safe_filename(result.suggested_name, ext) if result.suggested_name else item.path.name

        try:
            with self.move_lock:
                final_path = collision_safe(dest_dir, filename)
                if not self.dry_run:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(item.path), str(final_path))
        except (OSError, shutil.Error) as e:
            self._fail(item, "move", str(e))
            return

        rel = final_path.relative_to(self.dest_root)
        style = {"CLEAR": "good", "REVIEW": "warn"}[kind]
        count_key = (
            f"{result.folder}/{result.child_folder}"
            if kind == "CLEAR" and result.child_folder
            else result.folder
        )

        with self.state_lock:
            if self.failures.pop(item.path, None) is not None:
                self.stats.errors -= 1
            self.completed += 1
            done = self.completed
            if not self.dry_run:
                self.stats.moved += 1
            counter = {"CLEAR": "clear", "REVIEW": "needs_review"}[kind]
            setattr(self.stats, counter, getattr(self.stats, counter) + 1)
            self.stats.category_counts[count_key] = self.stats.category_counts.get(count_key, 0) + 1
            if result.ambiguous:
                self.stats.ambiguous += 1
                self.stats.ambiguous_counts[result.folder] = (
                    self.stats.ambiguous_counts.get(result.folder, 0) + 1
                )
            assert self.dashboard is not None
            self.dashboard.push(done, Text.assemble(
                (f"{kind:<6} ", style), item.path.name,
                (f"  =>  {rel}  {elapsed:.1f}s", "dim"),
                no_wrap=True, overflow="ellipsis",
            ))

        if not self.dry_run:
            append_jsonl(SESSION.resume_log, {
                "src": str(item.path), "dest": str(final_path), "hash": item.digest,
                "folder": count_key, "ambiguous": result.ambiguous,
                "confidence": result.confidence, "reason": reason,
                "ts": datetime.now().isoformat(),
            })
            append_jsonl(SESSION.undo_manifest, {
                "new_path": str(final_path), "original_path": str(item.path),
            })

        conf = "" if result.confidence is None else f" conf={result.confidence:.2f}"
        child_note = f" child={result.child_folder}" if result.child_folder else ""
        append_log(
            f"[{item.seq:>3}] {kind}  {item.path.name}  =>  {rel}  ({reason}){conf}{child_note}"
            f"  {elapsed:.1f}s"
        )

    def _skip_duplicate(self, item: Prefetched) -> None:
        with self.state_lock:
            if self.failures.pop(item.path, None) is not None:
                self.stats.errors -= 1
            self.stats.duplicates += 1
            self.completed += 1
            assert self.dashboard is not None
            self.dashboard.push(self.completed, Text.assemble(
                ("DUP    ", "muted"), item.path.name, ("  left in source", "dim"),
                no_wrap=True, overflow="ellipsis",
            ))
        append_log(f"[{item.seq:>3}] DUP  {item.path.name}  (digest {item.digest[:8]} already sorted)")

    def _fail(self, item: Prefetched, stage: str, message: str) -> None:
        with self.state_lock:
            self.seen_hashes.discard(item.digest)
            if item.path not in self.failures:
                self.stats.errors += 1
            self.failures[item.path] = Failure(item.path, stage, message)
            self.completed += 1
            assert self.dashboard is not None
            self.dashboard.push(self.completed, Text.assemble(
                ("FAIL   ", "bad"), item.path.name, (f"  {stage}: {message[:70]}", "dim"),
                no_wrap=True, overflow="ellipsis",
            ))
        append_log(f"[{item.seq:>3}] FAIL  {item.path.name}  ({stage}: {message})")

    def _abort(self, reason: str) -> None:
        self.abort_reason = reason
        self.abort.set()
