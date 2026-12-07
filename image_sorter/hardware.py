from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HardwareInfo:
    cpu_count: int
    ram_total_mib: int | None
    gpu_name: str | None
    vram_total_mib: int | None
    vram_free_mib: int | None
    recommended_workers: int
    recommended_decode_threads: int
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


def detect() -> HardwareInfo:
    """
    Picks sane defaults. A local vision server typically uses one GPU and
    serializes or lightly batches requests internally, so network-worker count is
    capped by VRAM headroom, not by CPU. Decode-thread count is a CPU question
    (JPEG decode/encode in Pillow releases the GIL) and is sized off core count.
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

    if ram_mib is not None and ram_mib < 8 * 1024:
        notes.append(f"Only {ram_mib} MiB RAM detected: keep batch sizes modest.")

    return HardwareInfo(
        cpu_count=cpu, ram_total_mib=ram_mib, gpu_name=gpu_name,
        vram_total_mib=vram_total, vram_free_mib=vram_free,
        recommended_workers=workers, recommended_decode_threads=decode_threads,
        notes=notes,
    )


def format_report(info: HardwareInfo) -> list[str]:
    lines = [f"CPU: {info.cpu_count} logical cores  |  decode threads: {info.recommended_decode_threads}"]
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
    lines.append(f"Recommended workers: {info.recommended_workers}")
    lines.extend(info.notes)
    return lines
