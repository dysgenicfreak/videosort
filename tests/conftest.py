from __future__ import annotations

import os
import shutil
import subprocess

import pytest


def _binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    fallback = os.path.expanduser(f"~/.local/bin/{name}")
    if os.path.isfile(fallback):
        return fallback
    return name


os.environ["VIDEO_SORTER_FFMPEG"] = _binary("ffmpeg")
os.environ["VIDEO_SORTER_FFPROBE"] = _binary("ffprobe")


def _ffmpeg_available() -> bool:
    for name in ("VIDEO_SORTER_FFMPEG", "VIDEO_SORTER_FFPROBE"):
        path = os.environ[name]
        if shutil.which(path) is None and not os.path.isfile(path):
            return False
    return True


requires_ffmpeg = pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not available")


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, timeout=120, capture_output=True)


def make_video(path, *, duration: float = 2.0, size: str = "160x120", extra_args: list[str] | None = None) -> None:
    run([
        os.environ["VIDEO_SORTER_FFMPEG"], "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=duration={duration}:size={size}:rate=10",
        *(extra_args or []),
        "-pix_fmt", "yuv420p", str(path),
    ])


def make_solid(path, color: str, *, duration: float = 2.0, size: str = "160x120") -> None:
    run([
        os.environ["VIDEO_SORTER_FFMPEG"], "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:duration={duration}:size={size}:rate=10",
        "-pix_fmt", "yuv420p", str(path),
    ])


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    """Real ffmpeg-generated fixtures for the Section 12 matrix."""
    root = tmp_path_factory.mktemp("clips")

    short = root / "short.mp4"
    make_video(short, duration=2.0)

    minute = root / "minute.mp4"
    make_video(minute, duration=60.0)

    black = root / "black.mp4"
    make_solid(black, "black")

    white = root / "white.mp4"
    make_solid(white, "white")

    noisy = root / "noisy.mp4"
    run([
        os.environ["VIDEO_SORTER_FFMPEG"], "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=duration=2:size=160x120:rate=10",
        "-vf", "noise=alls=60:allf=t", "-pix_fmt", "yuv420p", str(noisy),
    ])

    reencoded = root / "reencoded.mp4"
    run([
        os.environ["VIDEO_SORTER_FFMPEG"], "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(short), "-b:v", "60k", "-pix_fmt", "yuv420p", str(reencoded),
    ])

    audio_only = root / "audio_only.mp4"
    run([
        os.environ["VIDEO_SORTER_FFMPEG"], "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:a", "aac", "-vn", str(audio_only),
    ])

    corrupt = root / "corrupt.mp4"
    corrupt.write_bytes(os.urandom(4096))

    return {
        "short": short,
        "minute": minute,
        "black": black,
        "white": white,
        "noisy": noisy,
        "reencoded": reencoded,
        "audio_only": audio_only,
        "corrupt": corrupt,
    }
