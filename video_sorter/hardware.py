from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import FFMPEG_BIN, FFPROBE_BIN


class FfmpegMissing(RuntimeError):
    pass


_FFMPEG_INSTALL_HINT = (
    "ffmpeg/ffprobe not found on PATH. "
    "Windows: winget install Gyan.FFmpeg. Linux: your package manager. macOS: brew install ffmpeg."
)


@dataclass(frozen=True)
class HardwareInfo:
    cpu_count: int
    ram_total_mib: int | None
    gpu_name: str | None
    vram_total_mib: int | None
    vram_free_mib: int | None
    recommended_workers: int
    recommended_decode_threads: int
    recommended_video_decode_threads: int
    ffmpeg_path: str | None
    ffprobe_path: str | None
    ffmpeg_version: str
    nvdec_available: bool
    notes: list[str]


def _ram_total_mib() -> int | None:
    system = platform.system()
    try:
        if system == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullTotalPhys / (1024 * 1024))
        if system == "Linux":
            with Path("/proc/meminfo").open(encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) // 1024
        if system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=3, check=True,
            ).stdout.strip()
            return int(out) // (1024 * 1024)
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        pass
    return None


def _gpu_info() -> tuple[str | None, int | None, int | None]:
    """Returns (name, total_mib, free_mib) for the first NVIDIA GPU, or (None, None, None)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None, None, None
    if not out:
        return None, None, None
    first = out.splitlines()[0].split(",")
    if len(first) != 3:
        return None, None, None
    name = first[0].strip()
    try:
        total = int(first[1].strip())
        free = int(first[2].strip())
    except ValueError:
        return name, None, None
    return name, total, free


def _ffmpeg_version(ffmpeg: str | None) -> str:
    if not ffmpeg:
        return ""
    try:
        out = subprocess.run(
            [ffmpeg, "-version"], capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.splitlines()[0].strip() if out else ""


def _nvdec_available(ffmpeg: str | None) -> bool:
    if not ffmpeg:
        return False
    try:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-hwaccels"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "cuda" in out.split()


def require_ffmpeg() -> tuple[str, str]:
    """Raises FfmpegMissing when either binary is absent. No auto-install."""
    ffmpeg = shutil.which(FFMPEG_BIN)
    ffprobe = shutil.which(FFPROBE_BIN)
    if not ffmpeg or not ffprobe:
        raise FfmpegMissing(_FFMPEG_INSTALL_HINT)
    return ffmpeg, ffprobe


def detect() -> HardwareInfo:
    """
    Picks sane defaults. A local vision server typically uses one GPU and
    serializes or lightly batches requests internally, so network-worker count is
    capped by VRAM headroom, not by CPU. Decode-thread count is a CPU question:
    for video each unit of decode work is one or more forked ffmpeg processes
    with real CPU cost, not an in-process Pillow call, so
    recommended_video_decode_threads stays conservative to avoid
    oversubscription against the vision server's own CPU preprocessing and
    against concurrent ffmpeg forks.
    """
    notes: list[str] = []
    cpu = os.cpu_count() or 4
    ram_mib = _ram_total_mib()
    gpu_name, vram_total, vram_free = _gpu_info()

    if vram_free is not None:
        by_vram = max(1, vram_free // 1536)
        workers = max(1, min(by_vram, 8))
        if by_vram < 2:
            notes.append(f"Only {vram_free} MiB free VRAM: capping workers at {workers}.")
    else:
        workers = 4
        notes.append(
            "No NVIDIA GPU detected (nvidia-smi unavailable); "
            "defaulting to 4 workers; lower it if requests start failing."
        )

    decode_threads = max(2, min(cpu - 1, 8))
    video_decode_threads = max(2, min(cpu // 2, 6))

    try:
        ffmpeg, ffprobe = require_ffmpeg()
    except FfmpegMissing as e:
        ffmpeg = ffprobe = ""
        notes.append(str(e))

    # cuda in `ffmpeg -hwaccels` alone is not enough: without an NVIDIA GPU
    # every NVDEC-frame grab would fail at runtime, so gate on both.
    nvdec = _nvdec_available(ffmpeg or None) and gpu_name is not None
    if gpu_name is not None:
        if nvdec:
            if "RTX 4090" not in gpu_name:
                notes.append(
                    f"GPU is {gpu_name}, not an RTX 4090; NVDEC decode and VRAM-based worker "
                    "counts still apply, speeds may differ."
                )
        else:
            notes.append("ffmpeg has no CUDA hwaccel; frame decode falls back to CPU.")

    if ram_mib is not None and ram_mib < 8 * 1024:
        notes.append(f"Only {ram_mib} MiB RAM detected: keep batch sizes modest.")

    return HardwareInfo(
        cpu_count=cpu, ram_total_mib=ram_mib, gpu_name=gpu_name,
        vram_total_mib=vram_total, vram_free_mib=vram_free,
        recommended_workers=workers, recommended_decode_threads=decode_threads,
        recommended_video_decode_threads=video_decode_threads,
        ffmpeg_path=ffmpeg or None, ffprobe_path=ffprobe or None,
        ffmpeg_version=_ffmpeg_version(ffmpeg or None),
        nvdec_available=nvdec,
        notes=notes,
    )


def format_report(info: HardwareInfo) -> list[str]:
    lines = [
        f"CPU: {info.cpu_count} logical cores  |  video decode threads: {info.recommended_video_decode_threads}",
    ]
    if info.ram_total_mib:
        lines.append(f"RAM: {info.ram_total_mib / 1024:.1f} GiB")
    if info.gpu_name:
        vram = (
            f"{info.vram_free_mib}/{info.vram_total_mib} MiB free"
            if info.vram_free_mib is not None else "VRAM unknown"
        )
        lines.append(f"GPU: {info.gpu_name}  ({vram})")
    else:
        lines.append("GPU: none detected (nvidia-smi not found)")
    if info.ffmpeg_path and info.ffprobe_path:
        nvdec = "NVDEC available" if info.nvdec_available else "CPU decode only"
        lines.append(f"ffmpeg: {info.ffmpeg_path}  ({nvdec})")
        lines.append(f"ffprobe: {info.ffprobe_path}")
        if info.ffmpeg_version:
            lines.append(f"ffmpeg version: {info.ffmpeg_version}")
    else:
        lines.append("ffmpeg/ffprobe: MISSING on PATH")
    lines.append(f"Recommended workers: {info.recommended_workers}")
    lines.extend(info.notes)
    return lines
