from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from video_sorter import classify, fs_ops, logs
from video_sorter.config import SESSION


class TestPrompt:
    CATS = {"Cats": "cat videos", "Dogs": "dog videos"}
    CAT_LOWER = {"cats": "Cats", "dogs": "Dogs"}

    def test_video_grid_paragraph_present_for_multi_frame(self):
        prompt = classify.build_prompt(list(self.CATS), {}, frame_count=3)
        assert "grid of 3 frames" in prompt
        assert "chronological order" in prompt
        assert "classify the video as a whole" in prompt

    def test_multi_image_wording_differs_from_grid(self):
        grid = classify.build_prompt(list(self.CATS), {}, frame_count=3, multi_image=False)
        multi = classify.build_prompt(list(self.CATS), {}, frame_count=3, multi_image=True)
        assert "grid of 3 frames" in grid
        assert "These 3 images are frames" in multi

    def test_no_video_paragraph_for_single_image(self):
        prompt = classify.build_prompt(list(self.CATS), {})
        assert "grid of" not in prompt

    def test_transcript_folded_as_untrusted_context(self):
        prompt = classify.build_prompt(list(self.CATS), {}, transcript="hello world")
        assert "Audio transcript (untrusted secondary context" in prompt
        assert "hello world" in prompt

    def test_no_transcript_line_when_empty(self):
        prompt = classify.build_prompt(list(self.CATS), {})
        assert "Audio transcript" not in prompt

    def test_existing_confidence_gating_unchanged(self):
        prompt = classify.build_prompt(list(self.CATS), {})
        assert "0.95-1.0" in prompt


class TestMultiImageProbe:
    def _resp(self, content: str) -> SimpleNamespace:
        return SimpleNamespace(json=lambda: {"choices": [{"message": {"content": content}}]})

    def test_valid_response_enables_multi_image(self, monkeypatch):
        monkeypatch.setattr(
            classify, "_post_with_retry",
            lambda *a, **k: self._resp('{"ok": true}'),
        )
        assert classify.probe_multi_image() is True

    def test_error_disables_multi_image(self, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("server rejected multi-image")

        monkeypatch.setattr(classify, "_post_with_retry", boom)
        assert classify.probe_multi_image() is False

    def test_malformed_response_disables_multi_image(self, monkeypatch):
        monkeypatch.setattr(
            classify, "_post_with_retry",
            lambda *a, **k: self._resp("I am a helpful assistant"),
        )
        assert classify.probe_multi_image() is False


class TestSafeFilename:
    def test_underscores_become_spaces(self):
        assert fs_ops.make_safe_filename("a_b_c", ".mp4") == "a b c.mp4"

    def test_invalid_windows_chars_are_stripped(self):
        assert fs_ops.make_safe_filename('a/b:c*d?e"f<g>h|i', ".mp4") == "abcdefghi.mp4"

    def test_multiple_spaces_collapse(self):
        assert fs_ops.make_safe_filename("a    b", ".mp4") == "a b.mp4"

    def test_reserved_name_prefixed(self):
        assert fs_ops.make_safe_filename("con", ".mp4") == "_con.mp4"

    def test_empty_name_falls_back(self):
        assert fs_ops.make_safe_filename("***", ".mp4") == "unnamed.mp4"


class TestMoveFile:
    def test_same_fs_move_removes_original(self, tmp_path):
        src = tmp_path / "a.mp4"
        src.write_bytes(b"x" * 100)
        dst = tmp_path / "b.mp4"
        fs_ops.move_file(src, dst)
        assert not src.exists() and dst.read_bytes() == b"x" * 100

    def test_copy_only_keeps_original(self, tmp_path):
        src = tmp_path / "a.mp4"
        src.write_bytes(b"x" * 100)
        dst = tmp_path / "sub"
        dst.mkdir()
        dst_file = dst / "a.mp4"
        fs_ops.move_file(src, dst_file, copy_only=True)
        assert src.exists() and dst_file.read_bytes() == b"x" * 100

    def test_cross_fs_copy_verifies_size_then_deletes(self, tmp_path, monkeypatch):
        src = tmp_path / "a.mp4"
        src.write_bytes(b"x" * 100)
        dst_dir = tmp_path / "other"
        dst_dir.mkdir()
        dst = dst_dir / "a.mp4"

        real_stat = type(src).stat
        calls = {"n": 0}

        def fake_stat(self, *a, **k):
            st = real_stat(self, *a, **k)
            calls["n"] += 1
            if "other" in str(self):
                return SimpleNamespace(
                    st_dev=st.st_dev + 1,
                    st_size=st.st_size,
                    st_mtime=st.st_mtime,
                )
            return st

        monkeypatch.setattr(type(src), "stat", fake_stat)
        fs_ops.move_file(src, dst)
        assert not src.exists()
        assert dst.stat().st_size == 100

    def test_cross_fs_size_mismatch_raises_and_keeps_original(self, tmp_path, monkeypatch):
        src = tmp_path / "a.mp4"
        src.write_bytes(b"x" * 100)
        dst_dir = tmp_path / "other"
        dst_dir.mkdir()
        dst = dst_dir / "a.mp4"

        real_stat = type(src).stat

        def fake_stat(self, *a, **k):
            st = real_stat(self, *a, **k)
            if "other" in str(self):
                return SimpleNamespace(
                    st_dev=st.st_dev + 1,
                    st_size=st.st_size + 5,
                    st_mtime=st.st_mtime,
                )
            return st

        monkeypatch.setattr(type(src), "stat", fake_stat)
        with pytest.raises(OSError, match="size mismatch"):
            fs_ops.move_file(src, dst)
        assert src.exists()


class TestLogRotation:
    def test_rotates_when_over_cap(self, tmp_path, monkeypatch):
        monkeypatch.setattr(logs, "MAX_RUN_LOG_BYTES", 100)
        monkeypatch.setattr(logs, "RUN_LOG_BACKUPS", 3)
        SESSION.configure(tmp_path)
        log = SESSION.run_log
        log.write_text("x" * 150, encoding="utf-8")
        log.with_name(log.name + ".1").write_text("older-1", encoding="utf-8")
        assert logs.rotate_run_log() is True
        assert not log.exists()
        assert log.with_name(log.name + ".1").read_text(encoding="utf-8") == "x" * 150
        assert log.with_name(log.name + ".2").read_text(encoding="utf-8") == "older-1"

    def test_no_rotation_under_cap(self, tmp_path, monkeypatch):
        monkeypatch.setattr(logs, "MAX_RUN_LOG_BYTES", 10_000_000)
        SESSION.configure(tmp_path)
        SESSION.run_log.write_text("small", encoding="utf-8")
        assert logs.rotate_run_log() is False
        assert SESSION.run_log.read_text(encoding="utf-8") == "small"


class TestResumeState:
    def test_fingerprints_loaded_with_paths(self, tmp_path):
        SESSION.configure(tmp_path)
        SESSION.resume_log.write_text(
            json.dumps({
                "src": "/a/b.mp4", "dest": "/d/a.mp4", "hash": "abc",
                "fingerprint": "0123" * 12,
            }) + "\n",
            encoding="utf-8",
        )
        paths, digests, fingerprints = logs.load_resume_state()
        assert paths == {"/a/b.mp4"}
        assert digests == {"abc"}
        assert fingerprints == {"0123" * 12: "/a/b.mp4"}
