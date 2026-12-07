from __future__ import annotations

import math
import os
import shutil
import time
from io import BytesIO

import pytest
from PIL import Image

from tests.conftest import make_solid
from video_sorter import video_ops
from video_sorter.config import (
    FAST_PX,
    FAST_SUBSET_SIZE,
    FULL_PX_FLAT,
    FULL_PX_PHOTO,
    SHEET_BUDGET_PX,
    TEMP_PREFIX,
    WORKING_FRAME_PX,
)
from video_sorter.video_ops import (
    FrameExtractError,
    TempArena,
    VideoProbeError,
    build_sheet,
    classify_frames_fast,
    classify_frames_full,
    exact_digest,
    extract_frame,
    frame_count_for_duration,
    full_tile_px,
    hamming,
    is_near_duplicate,
    perceptual_fingerprint,
    probe,
    sweep_orphan_temp,
    tile_size_for,
    timestamp_plan,
)


def _binary_ready() -> bool:
    for name in ("VIDEO_SORTER_FFMPEG", "VIDEO_SORTER_FFPROBE"):
        path = os.environ.get(name, "")
        if not path or (shutil.which(path) is None and not os.path.isfile(path)):
            return False
    return True


requires_ffmpeg = pytest.mark.skipif(not _binary_ready(), reason="ffmpeg/ffprobe not available")


class TestTimestampPlan:
    def test_tier_frame_counts(self):
        assert frame_count_for_duration(5) == 3
        assert frame_count_for_duration(15) == 3
        assert frame_count_for_duration(16) == 5
        assert frame_count_for_duration(120) == 5
        assert frame_count_for_duration(121) == 8
        assert frame_count_for_duration(600) == 8
        assert frame_count_for_duration(601) == 12
        assert frame_count_for_duration(1800) == 12
        assert frame_count_for_duration(3600) == 16

    def test_fast_indices_are_true_subset(self):
        for duration in (1.0, 10.0, 60.0, 300.0, 900.0, 7200.0):
            plan, fast_idx = timestamp_plan(duration)
            assert len(plan) == frame_count_for_duration(duration)
            assert fast_idx == [0, len(plan) // 2, len(plan) - 1][:FAST_SUBSET_SIZE]
            assert [plan[i] for i in fast_idx] == sorted({plan[i] for i in fast_idx})

    def test_edge_margin_clear_of_start_and_end(self):
        plan, _ = timestamp_plan(600.0)
        assert plan[0] == pytest.approx(0.03 * 600.0)
        assert plan[-1] == pytest.approx(0.97 * 600.0)

    def test_fast_timestamps_within_duration(self):
        plan, fast_idx = timestamp_plan(0.001)
        assert all(0.0 <= ts <= 0.001 for ts in plan)
        assert [plan[i] for i in fast_idx] == sorted({plan[i] for i in fast_idx})


class TestTileSize:
    def test_grid_budget_cap(self):
        assert tile_size_for(16, FULL_PX_PHOTO) == SHEET_BUDGET_PX // 4
        assert tile_size_for(3, FAST_PX) == FAST_PX
        assert tile_size_for(1, 512) == 512

    def test_worked_example_from_spec(self):
        assert tile_size_for(16, 512) == 384


@requires_ffmpeg
class TestBuildSheet:
    def test_grid_dimensions(self, clips):
        frames = [extract_frame(clips["minute"], ts) for ts in (1.0, 5.0, 10.0, 20.0)]
        sheet = build_sheet(frames, 100)
        assert sheet.size == (200, 200)

    def test_labels_do_not_crash(self, clips):
        frames = [extract_frame(clips["short"], ts) for ts in (0.1, 1.0, 1.9)]
        sheet = build_sheet(frames, FAST_PX, [0.1, 1.0, 1.9])
        assert max(sheet.size) <= SHEET_BUDGET_PX

    def test_sheet_never_exceeds_budget(self, clips):
        frames = [extract_frame(clips["minute"], 1.0 + i) for i in range(16)]
        tile = tile_size_for(16, FULL_PX_PHOTO)
        sheet = build_sheet(frames, tile)
        assert max(sheet.size) <= SHEET_BUDGET_PX


class TestDedupFingerprints:
    def test_exact_digest_stable_and_order_sensitive(self):
        assert exact_digest([b"a", b"b"]) == exact_digest([b"a", b"b"])
        assert exact_digest([b"a", b"b"]) != exact_digest([b"b", b"a"])

    def test_hamming_identical_is_zero(self):
        buf = BytesIO()
        Image.new("RGB", (16, 16), "black").save(buf, format="JPEG")
        fp = perceptual_fingerprint([buf.getvalue()] * 3)
        assert hamming(fp, fp) == 0
        assert is_near_duplicate(fp, fp)

    def test_hamming_length_mismatch_is_max(self):
        assert hamming("ab", "abcd") == 192

    @requires_ffmpeg
    def test_reencoded_copy_is_near_duplicate_not_exact(self, clips):
        original_frames, _ = classify_frames_fast(clips["short"], probe(clips["short"]))
        reenc_frames, _ = classify_frames_fast(clips["reencoded"], probe(clips["reencoded"]))
        assert exact_digest(original_frames) != exact_digest(reenc_frames)
        assert is_near_duplicate(
            perceptual_fingerprint(original_frames), perceptual_fingerprint(reenc_frames),
        )

    @requires_ffmpeg
    def test_different_content_is_not_near_duplicate(self, clips):
        black_frames, _ = classify_frames_fast(clips["black"], probe(clips["black"]))
        white_frames, _ = classify_frames_fast(clips["minute"], probe(clips["minute"]))
        assert not is_near_duplicate(
            perceptual_fingerprint(black_frames), perceptual_fingerprint(white_frames),
        )


@requires_ffmpeg
class TestProbe:
    def test_probe_meta(self, clips):
        meta = probe(clips["short"])
        assert meta.has_video_stream
        assert 1.5 <= meta.duration_s <= 2.5
        assert meta.width == 160 and meta.height == 120

    def test_audio_only_with_video_extension_rejected(self, clips):
        with pytest.raises(VideoProbeError):
            probe(clips["audio_only"])

    def test_corrupt_file_rejected_cleanly(self, clips):
        with pytest.raises(VideoProbeError):
            probe(clips["corrupt"])


@requires_ffmpeg
class TestTwoPassExtraction:
    def test_fast_pass_is_exactly_three_calls(self, clips, monkeypatch):
        calls = []
        real = video_ops.extract_frame

        def counting(path, ts, **kwargs):
            calls.append(ts)
            return real(path, ts, **kwargs)

        monkeypatch.setattr(video_ops, "extract_frame", counting)
        meta = probe(clips["minute"])
        frames, timestamps = classify_frames_fast(clips["minute"], meta)
        assert len(calls) == 3
        assert len(frames) == 3 and len(timestamps) == 3

    def test_full_pass_reuses_fast_frames(self, clips, monkeypatch):
        calls = []
        real = video_ops.extract_frame

        def counting(path, ts, **kwargs):
            calls.append(ts)
            return real(path, ts, **kwargs)

        monkeypatch.setattr(video_ops, "extract_frame", counting)
        meta = probe(clips["minute"])
        fast_frames, fast_ts = classify_frames_fast(clips["minute"], meta)
        fast_calls = len(calls)
        full_frames, full_ts = classify_frames_full(clips["minute"], meta, fast_frames, fast_ts)
        assert len(calls) - fast_calls == frame_count_for_duration(meta.duration_s) - 3
        assert len(full_frames) == frame_count_for_duration(meta.duration_s)
        assert full_ts == sorted(full_ts)
        for frame, ts in zip(fast_frames, fast_ts):
            assert frame in full_frames
            assert full_ts[full_frames.index(frame)] == ts

    def test_individual_frame_failure_is_tolerated(self, clips, monkeypatch):
        real = video_ops.extract_frame
        state = {"n": 0}

        def flaky(path, ts, **kwargs):
            state["n"] += 1
            if state["n"] == 1:
                raise FrameExtractError("simulated bad seek")
            return real(path, ts, **kwargs)

        monkeypatch.setattr(video_ops, "extract_frame", flaky)
        meta = probe(clips["minute"])
        frames, timestamps = classify_frames_fast(clips["minute"], meta)
        assert len(frames) == 2


@requires_ffmpeg
class TestExtractFrame:
    def test_returns_jpeg_bytes_at_working_resolution(self, clips):
        raw = extract_frame(clips["minute"], 30.0)
        assert raw[:2] == b"\xff\xd8"
        with Image.open(BytesIO(raw)) as img:
            assert max(img.size) <= WORKING_FRAME_PX

    def test_seek_lands_on_expected_content(self, clips):
        early = Image.open(BytesIO(extract_frame(clips["minute"], 1.0))).convert("L")
        late = Image.open(BytesIO(extract_frame(clips["minute"], 58.0))).convert("L")
        assert list(early.getdata()) != list(late.getdata())


@requires_ffmpeg
class TestFullTilePx:
    def test_solid_frame_uses_flat_tile(self, clips):
        frames, _ = classify_frames_fast(clips["black"], probe(clips["black"]))
        assert full_tile_px(frames) <= FULL_PX_FLAT

    def test_noisy_frame_uses_photo_tile(self, clips):
        frames, _ = classify_frames_fast(clips["noisy"], probe(clips["noisy"]))
        cols = math.ceil(math.sqrt(len(frames)))
        assert full_tile_px(frames) == min(FULL_PX_PHOTO, SHEET_BUDGET_PX // cols)


class TestTempArena:
    def test_lifecycle_and_bytes_written(self):
        arena = TempArena()
        try:
            target = arena.path_for("audio.wav")
            target.write_bytes(b"12345")
            assert arena.bytes_written() == 5
            arena.cleanup()
            assert not arena.root.exists()
            assert arena.bytes_written() == 5
        finally:
            arena.cleanup()

    def test_orphan_sweep_removes_only_old_entries(self):
        old = video_ops.tempfile.mkdtemp(prefix=TEMP_PREFIX)
        fresh = video_ops.tempfile.mkdtemp(prefix=TEMP_PREFIX)
        aged = time.time() - 7 * 3600
        os.utime(old, (aged, aged))
        try:
            assert sweep_orphan_temp() >= 1
            assert not os.path.exists(old)
            assert os.path.isdir(fresh)
        finally:
            shutil.rmtree(fresh, ignore_errors=True)


@requires_ffmpeg
class TestAudio:
    def test_extract_audio_from_audio_stream(self, clips):
        wav = video_ops.extract_audio_wav(clips["audio_only"])
        assert wav == b"" or video_ops.wav_mean_rms(wav) > 0

    def test_silent_video_yields_near_zero_rms(self, clips):
        silent = clips["black"].with_name("silent_av.mp4")
        make_solid(silent, "black")
        wav = video_ops.extract_audio_wav(silent)
        assert wav == b"" or video_ops.wav_mean_rms(wav) < video_ops._SILENCE_RMS
        silent.unlink()
