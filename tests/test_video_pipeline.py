from __future__ import annotations

import json
import shutil
from io import StringIO

import pytest
from rich.console import Console

from tests.conftest import requires_ffmpeg
from video_sorter import run as run_mod
from video_sorter.classify import ClassifyResult
from video_sorter.config import SESSION
from video_sorter.run import SortRun


def _console() -> Console:
    return Console(file=StringIO(), force_terminal=False, width=120, no_color=True)


def _make_run(dest_root, *, dry_run=True, **kwargs) -> SortRun:
    defaults = dict(
        dest_root=dest_root,
        categories=sorted(d.name for d in dest_root.iterdir() if d.is_dir()),
        workers=1,
        dry_run=dry_run,
        seen_hashes=set(),
        console=_console(),
        decode_threads=1,
    )
    defaults.update(kwargs)
    return SortRun(**defaults)


def _good(folder: str = "Cats", confidence: float = 0.99) -> ClassifyResult:
    return ClassifyResult(
        folder, "a test clip", False, "test evidence", confidence, None, "",
    )


@pytest.fixture()
def dest_root(tmp_path):
    (tmp_path / "Cats").mkdir()
    (tmp_path / "Dogs").mkdir()
    return tmp_path


@pytest.fixture()
def src_root(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    return src


@requires_ffmpeg
class TestPipeline:
    def test_dry_run_clear_decision_moves_nothing(self, dest_root, src_root, clips, monkeypatch):
        monkeypatch.setattr(run_mod, "classify", lambda *a, **k: _good())
        video = shutil.copy(clips["short"], src_root / "clip.mp4")
        run = _make_run(dest_root)
        run.process_batch([video], batch_label="t")
        assert run.stats.clear == 1
        assert run.stats.moved == 0
        assert video.exists()
        assert run.decisions[0]["kind"] == "CLEAR"
        assert run.decisions[0]["folder"] == "Cats"
        assert run.decisions[0]["confidence"] == 0.99

    def test_live_copy_mode_keeps_original(self, dest_root, src_root, clips, monkeypatch):
        monkeypatch.setattr(run_mod, "classify", lambda *a, **k: _good())
        video = shutil.copy(clips["short"], src_root / "clip.mp4")
        SESSION.configure(dest_root)
        SESSION.undo_manifest.write_text("", encoding="utf-8")
        run = _make_run(dest_root, dry_run=False, copy_instead_of_move=True)
        run.process_batch([video])
        assert run.stats.moved == 1
        assert video.exists()
        placed = dest_root / "Cats" / "a test clip.mp4"
        assert placed.exists()
        assert json.loads(SESSION.resume_log.read_text().splitlines()[-1])["fingerprint"]

    def test_live_move_relocates_file(self, dest_root, src_root, clips, monkeypatch):
        monkeypatch.setattr(run_mod, "classify", lambda *a, **k: _good())
        video = shutil.copy(clips["short"], src_root / "clip.mp4")
        run = _make_run(dest_root, dry_run=False)
        run.process_batch([video])
        assert not video.exists()
        assert (dest_root / "Cats" / "a test clip.mp4").exists()

    def test_exact_duplicate_is_skipped(self, dest_root, src_root, clips, monkeypatch):
        monkeypatch.setattr(run_mod, "classify", lambda *a, **k: _good())
        a = shutil.copy(clips["short"], src_root / "a.mp4")
        b = shutil.copy(clips["short"], src_root / "b.mp4")
        run = _make_run(dest_root)
        run.process_batch([a, b])
        assert run.stats.clear == 1
        assert run.stats.duplicates == 1

    def test_reencoded_copy_goes_to_possible_duplicate_lane(self, dest_root, src_root, clips, monkeypatch):
        monkeypatch.setattr(run_mod, "classify", lambda *a, **k: _good())
        a = shutil.copy(clips["short"], src_root / "a.mp4")
        b = shutil.copy(clips["reencoded"], src_root / "b.mp4")
        run = _make_run(dest_root, dry_run=False)
        run.process_batch([a, b])
        assert run.stats.clear == 1
        assert run.stats.possible_duplicates == 1
        lane = dest_root / "possible_duplicate"
        assert lane.is_dir() and any(lane.iterdir())
        assert "a.mp4" in run.decisions[1]["reason"]

    def test_uncertain_match_routes_to_needs_review(self, dest_root, src_root, clips, monkeypatch):
        monkeypatch.setattr(
            run_mod, "classify",
            lambda *a, **k: _good(confidence=0.7),
        )
        video = shutil.copy(clips["short"], src_root / "clip.mp4")
        run = _make_run(dest_root)
        run.process_batch([video])
        assert run.stats.needs_review == 1
        assert run.decisions[0]["kind"] == "REVIEW"

    def test_oversized_file_routes_to_review_without_extraction(self, dest_root, src_root, clips, monkeypatch):
        calls = []
        real = run_mod.classify_frames_fast

        def counting(*a, **k):
            calls.append(a)
            return real(*a, **k)

        monkeypatch.setattr(run_mod, "classify_frames_fast", counting)
        video = shutil.copy(clips["short"], src_root / "clip.mp4")
        run = _make_run(dest_root, max_video_duration_s=1.0)
        run.process_batch([video])
        assert not calls
        assert run.stats.needs_review == 1
        assert run.stats.errors == 0

    def test_corrupt_file_is_fail_not_crash(self, dest_root, src_root, monkeypatch):
        bad = src_root / "bad.mp4"
        bad.write_bytes(b"not a video at all")
        run = _make_run(dest_root)
        run.process_batch([bad])
        assert run.stats.errors == 1
        assert run.decisions[0]["kind"] == "FAIL"

    def test_work_units_drive_eta_accounting(self, dest_root, src_root, clips, monkeypatch):
        monkeypatch.setattr(run_mod, "classify", lambda *a, **k: _good())
        from video_sorter.video_ops import frame_count_for_duration, probe

        video = shutil.copy(clips["minute"], src_root / "clip.mp4")
        units = {video: frame_count_for_duration(probe(video).duration_s)}
        run = _make_run(dest_root, work_units=units)
        run.process_batch([video])
        assert run.work_total == units[video]
        assert run.work_done == units[video]

    def test_two_pass_full_sheet_uses_remaining_seeks(self, dest_root, src_root, clips, monkeypatch):
        monkeypatch.setattr(
            run_mod, "classify",
            lambda *a, **k: _good(confidence=0.5),
        )
        video = shutil.copy(clips["minute"], src_root / "clip.mp4")
        run = _make_run(dest_root)
        run.process_batch([video])
        assert run.stats.full_pass == 1
        assert run.stats.fast_accepted == 0
