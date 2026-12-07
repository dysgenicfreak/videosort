"""
Video decode, frame sampling, contact-sheet assembly, dedup fingerprints,
transcription, and temp hygiene. Every ffmpeg call uses input-side seeking
(-ss before -i) and pipes bytes over stdout; frame extraction never touches disk.
"""
from __future__ import annotations

import atexit
import hashlib
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .config import (
    FAST_SUBSET_SIZE,
    FFMPEG_BIN,
    FFMPEG_FRAME_TIMEOUT_S,
    FFPROBE_BIN,
    FFPROBE_TIMEOUT_S,
    FRAME_COUNT_TIERS,
    FULL_PX_FLAT,
    FULL_PX_PHOTO,
    LABEL_TILES_WITH_TIMESTAMPS,
    ORPHAN_TEMP_MAX_AGE_H,
    PHASH_HAMMING_NEAR_DUP,
    PHOTO_ENTROPY_MIN,
    SAMPLE_EDGE_MARGIN,
    SCENE_DETECT_MAX_SHARE,
    SCENE_DETECT_THRESHOLD,
    SHEET_BUDGET_PX,
    TEMP_PREFIX,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_MODEL,
    WORKING_FRAME_PX,
)


def _entropy_bits(histogram: list[int]) -> float:
    total = sum(histogram)
    if total <= 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in histogram if c)


class VideoProbeError(RuntimeError):
    """The file has no usable video stream, or ffprobe failed on it."""


class FrameExtractError(RuntimeError):
    """One seek/extract failed; the caller tolerates this per timestamp."""


@dataclass(frozen=True)
class VideoMeta:
    duration_s: float
    has_video_stream: bool
    has_audio_stream: bool
    width: int
    height: int


def probe(path: Path) -> VideoMeta:
    """Raises VideoProbeError for unreadable, video-less, or zero-duration files."""
    try:
        proc = subprocess.run(
            [FFPROBE_BIN, "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=FFPROBE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as e:
        raise VideoProbeError(f"ffprobe timed out after {FFPROBE_TIMEOUT_S}s") from e
    except OSError as e:
        raise VideoProbeError(f"cannot run {FFPROBE_BIN}: {e}") from e
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        raise VideoProbeError(detail[-1] if detail else f"ffprobe exited {proc.returncode}")
    import json
    try:
        data = json.loads(proc.stdout)
    except ValueError as e:
        raise VideoProbeError(f"unparseable ffprobe output: {e}") from e
    streams = data.get("streams") or []
    duration_raw = (data.get("format") or {}).get("duration")
    try:
        duration = float(duration_raw)
    except (TypeError, ValueError) as e:
        raise VideoProbeError("zero or unparseable duration") from e
    if not math.isfinite(duration) or duration <= 0:
        raise VideoProbeError("zero or unparseable duration")
    has_video = has_audio = False
    width = height = 0
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        if stream.get("codec_type") == "video" and not has_video:
            has_video = True
            try:
                width, height = int(stream.get("width", 0)), int(stream.get("height", 0))
            except (TypeError, ValueError):
                width = height = 0
        elif stream.get("codec_type") == "audio":
            has_audio = True
    if not has_video:
        raise VideoProbeError("no video stream")
    return VideoMeta(duration, True, has_audio, width, height)


def frame_count_for_duration(duration_s: float) -> int:
    for max_duration, count in FRAME_COUNT_TIERS:
        if duration_s <= max_duration:
            return count
    return FRAME_COUNT_TIERS[-1][1]


def timestamp_plan(duration_s: float) -> tuple[list[float], list[int]]:
    """
    Returns (all_timestamps_for_full_pass, indices_into_it_for_fast_pass).
    The fast indices are always a true subset of the full list, so the full pass
    can reuse fast frames verbatim without re-seeking.
    """
    n_full = frame_count_for_duration(duration_s)
    start = SAMPLE_EDGE_MARGIN * duration_s
    end = (1 - SAMPLE_EDGE_MARGIN) * duration_s
    if n_full == 1:
        timestamps = [duration_s / 2]
    else:
        step = (end - start) / (n_full - 1)
        timestamps = [start + i * step for i in range(n_full)]
    fast_idx = [0, n_full // 2, n_full - 1][:FAST_SUBSET_SIZE]
    return timestamps, sorted(set(fast_idx))


def _scale_filter(work_px: int) -> str:
    return (
        f"scale='min({work_px},iw)':'min({work_px},ih)':force_original_aspect_ratio=decrease"
    )


def extract_frame(path: Path, timestamp_s: float, *, work_px: int = WORKING_FRAME_PX, use_gpu: bool = False) -> bytes:
    """One ffmpeg subprocess call. Returns JPEG bytes. Never touches disk."""
    cmd = [FFMPEG_BIN, "-hide_banner", "-loglevel", "error"]
    if use_gpu:
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    cmd += [
        "-ss", f"{timestamp_s:.3f}", "-i", str(path), "-frames:v", "1",
        "-vf",
        (
            f"hwdownload,format=nv12,{_scale_filter(work_px)},format=yuv420p"
            if use_gpu else _scale_filter(work_px)
        ),
        "-q:v", "3", "-f", "image2pipe", "-vcodec", "mjpeg", "-threads", "1", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_FRAME_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise FrameExtractError(f"frame grab timed out at {timestamp_s:.3f}s") from e
    except OSError as e:
        raise FrameExtractError(f"cannot run {FFMPEG_BIN}: {e}") from e
    if proc.returncode != 0 or not proc.stdout:
        detail = (proc.stderr or b"").decode(errors="replace").strip().splitlines()
        raise FrameExtractError(
            detail[-1] if detail else f"ffmpeg exited {proc.returncode} with no frame at {timestamp_s:.3f}s"
        )
    return proc.stdout


def scene_change_timestamps(path: Path, meta: VideoMeta, *, use_gpu: bool = False) -> list[tuple[float, float]]:
    """
    Returns (timestamp, score) points where the scene-change filter fires.
    metadata=print is used over showinfo because the score value itself is what
    ranks candidates; showinfo carries no score.
    """
    cmd = [FFMPEG_BIN, "-hide_banner", "-loglevel", "info"]
    if use_gpu:
        cmd += ["-hwaccel", "cuda"]
    cmd += [
        "-i", str(path),
        "-vf", f"select='gt(scene,{SCENE_DETECT_THRESHOLD})',metadata=print",
        "-an", "-f", "null", "-",
    ]
    timeout = min(1800.0, max(120.0, meta.duration_s))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return []
    candidates: list[tuple[float, float]] = []
    pending_ts: float | None = None
    for line in (proc.stderr or "").splitlines():
        if "pts_time:" in line:
            try:
                pending_ts = float(line.rsplit("pts_time:", 1)[1].split()[0])
            except (ValueError, IndexError):
                pending_ts = None
        elif "lavfi.scene_score=" in line and pending_ts is not None:
            try:
                score = float(line.split("=", 1)[1].strip())
            except ValueError:
                continue
            candidates.append((pending_ts, score))
            pending_ts = None
    return candidates


def classify_frames_fast(path: Path, meta: VideoMeta, *, use_gpu: bool = False) -> tuple[list[bytes], list[float]]:
    """Grabs only the FAST_SUBSET_SIZE timestamps. 3 ffmpeg calls, period."""
    plan, fast_idx = timestamp_plan(meta.duration_s)
    timestamps = [plan[i] for i in fast_idx]
    frames: list[bytes] = []
    ok_ts: list[float] = []
    for ts in timestamps:
        try:
            frames.append(extract_frame(path, ts, use_gpu=use_gpu))
            ok_ts.append(ts)
        except FrameExtractError:
            continue
    return frames, ok_ts


def classify_frames_full(
    path: Path,
    meta: VideoMeta,
    fast_frames: list[bytes],
    fast_timestamps: list[float],
    *,
    use_gpu: bool = False,
) -> tuple[list[bytes], list[float]]:
    """
    Reuses fast_frames verbatim (no re-seek). Scene-detection points fill up to
    SCENE_DETECT_MAX_SHARE of the tier budget, the rest comes from the uniform
    plan. Returns the full ordered set of frames and their timestamps.
    """
    uniform, _ = timestamp_plan(meta.duration_s)
    n_full = len(uniform)
    chosen: list[float] = list(fast_timestamps)

    scene_budget = max(0, int(n_full * SCENE_DETECT_MAX_SHARE) - FAST_SUBSET_SIZE)
    if scene_budget > 0:
        candidates = sorted(
            scene_change_timestamps(path, meta, use_gpu=use_gpu),
            key=lambda item: -item[1],
        )
        for ts, _score in candidates:
            if len(chosen) - FAST_SUBSET_SIZE >= scene_budget:
                break
            if all(abs(ts - existing) >= 1.0 for existing in chosen):
                chosen.append(ts)

    for ts in uniform:
        if len(chosen) >= n_full:
            break
        if all(abs(ts - existing) >= 1.0 for existing in chosen):
            chosen.append(ts)

    ordered = sorted(chosen)
    fast_set = set(fast_timestamps)
    frames: dict[float, bytes] = dict(zip(fast_timestamps, fast_frames))
    for ts in ordered:
        if ts in fast_set:
            continue
        try:
            frames[ts] = extract_frame(path, ts, use_gpu=use_gpu)
        except FrameExtractError:
            continue
    ok_ts = sorted(frames)
    ordered = ok_ts
    return [frames[ts] for ts in ordered], ordered


def tile_size_for(n_frames: int, desired_px: int) -> int:
    cols = math.ceil(math.sqrt(n_frames))
    return min(desired_px, SHEET_BUDGET_PX // cols)


_FONT_CANDIDATES = (
    "arial.ttf", "DejaVuSans.ttf", "segoeui.ttf", "Helvetica.ttf",
    "LiberationSans-Regular.ttf", "Verdana.ttf",
)


def _label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _format_timestamp(ts: float) -> str:
    total = int(ts)
    minutes, seconds = divmod(total, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def build_sheet(frames: list[bytes], tile_px: int, timestamps: list[float] | None = None) -> Image.Image:
    """
    Grid layout: cols = ceil(sqrt(n)), rows = ceil(n / cols). Each frame is
    thumbnailed to tile_px x tile_px and centered on a white tile.
    """
    images = []
    for raw in frames:
        with Image.open(BytesIO(raw)) as img:
            thumb = img.convert("RGB")
            thumb.thumbnail((tile_px, tile_px), Image.Resampling.LANCZOS)
            images.append(thumb)
    cols = max(1, math.ceil(math.sqrt(len(images))))
    rows = max(1, math.ceil(len(images) / cols))
    sheet = Image.new("RGB", (cols * tile_px, rows * tile_px), "white")
    draw = (
        ImageDraw.Draw(sheet)
        if LABEL_TILES_WITH_TIMESTAMPS and timestamps is not None and len(timestamps) == len(images)
        else None
    )
    font = _label_font(max(10, tile_px // 16)) if draw is not None else None
    for index, thumb in enumerate(images):
        col, row = index % cols, index // cols
        x = col * tile_px + (tile_px - thumb.width) // 2
        y = row * tile_px + (tile_px - thumb.height) // 2
        sheet.paste(thumb, (x, y))
        if draw is not None and font is not None:
            label = _format_timestamp(timestamps[index])
            draw.text(
                (col * tile_px + 4, row * tile_px + 2), label,
                fill="black", font=font,
                stroke_width=1, stroke_fill="white",
            )
    return sheet


def full_tile_px(frames: list[bytes]) -> int:
    """FULL_PX_FLAT or FULL_PX_PHOTO by the entropy heuristic on the middle frame."""
    middle = frames[len(frames) // 2] if frames else b""
    entropy = 0.0
    if middle:
        with Image.open(BytesIO(middle)) as img:
            sample = img.convert("L")
            sample.thumbnail((128, 128), Image.Resampling.BILINEAR)
            entropy = _entropy_bits(sample.histogram())
    px = FULL_PX_PHOTO if entropy >= PHOTO_ENTROPY_MIN else FULL_PX_FLAT
    return tile_size_for(len(frames), px)


def exact_digest(fast_frames: list[bytes]) -> str:
    digest = hashlib.blake2b(digest_size=16)
    for frame in fast_frames:
        digest.update(frame)
    return digest.hexdigest()


def _dhash_64(frame: bytes) -> int:
    with Image.open(BytesIO(frame)) as img:
        gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[row * 9 + col] > pixels[row * 9 + col + 1] else 0)
    return bits


def perceptual_fingerprint(fast_frames: list[bytes]) -> str:
    """Per-frame 8x8 dHash concatenated across the fast frames, hex-encoded."""
    return "".join(f"{_dhash_64(frame):016x}" for frame in fast_frames)


def hamming(a: str, b: str) -> int:
    if len(a) != len(b):
        return 64 * 3
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def is_near_duplicate(a: str, b: str) -> bool:
    return hamming(a, b) <= PHASH_HAMMING_NEAR_DUP


class TempArena:
    """
    One temp directory per process. In the common pipe-only path nothing is
    ever written here; it exists so audio fallback and future needs have a
    guaranteed-cleanup root at three levels: process_batch finally, atexit,
    and the SIGINT/SIGTERM handlers.
    """

    def __init__(self, prefix: str = TEMP_PREFIX) -> None:
        self.root = Path(tempfile.mkdtemp(prefix=prefix))
        self._last_written = 0

    def path_for(self, name: str) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root / name

    def bytes_written(self) -> int:
        if self.root.exists():
            return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())
        return self._last_written

    def cleanup(self) -> None:
        self._last_written = self.bytes_written()
        shutil.rmtree(self.root, ignore_errors=True)


def sweep_orphan_temp() -> int:
    """
    Deletes TEMP_PREFIX* entries in the OS temp dir older than
    ORPHAN_TEMP_MAX_AGE_H. The only cleanup that survives SIGKILL.
    """
    temp_root = Path(tempfile.gettempdir())
    cutoff = time.time() - ORPHAN_TEMP_MAX_AGE_H * 3600
    removed = 0
    for entry in temp_root.glob(f"{TEMP_PREFIX}*"):
        try:
            if entry.stat().st_mtime > cutoff:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
            removed += 1
        except OSError:
            continue
    return removed


def extract_audio_wav(path: Path, arena: TempArena | None = None) -> bytes:
    """16 kHz mono s16 WAV over stdout; falls back to an arena temp file."""
    cmd = [FFMPEG_BIN, "-hide_banner", "-loglevel", "error", "-i", str(path),
           "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except (subprocess.TimeoutExpired, OSError):
        pass
    if arena is None:
        return b""
    temp = arena.path_for(f"{path.stem}.wav")
    try:
        subprocess.run(
            cmd[:-1] + [str(temp)], capture_output=True, timeout=120, check=True,
        )
        return temp.read_bytes()
    except (subprocess.TimeoutExpired, OSError, subprocess.CalledProcessError):
        return b""


def wav_mean_rms(wav: bytes) -> float:
    """RMS amplitude in int16 units of a mono s16 WAV; 0 when unparseable."""
    import struct
    if len(wav) < 44 or wav[0:4] != b"RIFF" or wav[8:12] != b"WAVE":
        return 0.0
    offset = 12
    data = b""
    while offset + 8 <= len(wav):
        chunk_id = wav[offset:offset + 4]
        chunk_size = struct.unpack("<I", wav[offset + 4:offset + 8])[0]
        if chunk_id == b"data":
            data = wav[offset + 8:offset + 8 + chunk_size]
            break
        offset += 8 + chunk_size + (chunk_size % 2)
    if len(data) < 2:
        return 0.0
    count = len(data) // 2
    samples = struct.unpack(f"<{count}h", data[:count * 2])
    return math.sqrt(sum(s * s for s in samples) / count)


_SILENCE_RMS = 100.0  # ~-50 dBFS on int16 scale


_whisper_pipeline = None


def transcribe_wav(wav: bytes) -> str:
    """GPU transcription via faster-whisper; lazy-imported and lazy-loaded."""
    global _whisper_pipeline
    if not wav.strip(b"\x00") or wav_mean_rms(wav) < _SILENCE_RMS:
        return ""
    if _whisper_pipeline is None:
        from faster_whisper import BatchedInferencePipeline, WhisperModel
        _whisper_pipeline = BatchedInferencePipeline(
            model=WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE),
        )
    segments, _info = _whisper_pipeline.transcribe(BytesIO(wav))
    return " ".join(segment.text for segment in segments).strip()


def install_cleanup_hooks(arena: TempArena) -> None:
    """atexit + SIGTERM cleanup on top of the process_batch finally block."""
    def on_sigterm(signum, frame) -> None:
        arena.cleanup()
        os._exit(143)

    atexit.register(arena.cleanup)
    if signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
        signal.signal(signal.SIGTERM, on_sigterm)
