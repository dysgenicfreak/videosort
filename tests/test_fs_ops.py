from __future__ import annotations

from pathlib import Path

import pytest

from meme_sorter.fs_ops import collision_safe, make_safe_filename


class TestMakeSafeFilename:
    def test_underscores_become_spaces(self):
        assert make_safe_filename("a_b_c", ".jpg") == "a b c.jpg"

    def test_invalid_windows_chars_are_stripped(self):
        assert make_safe_filename('a/b:c*d?e"f<g>h|i', ".jpg") == "abcdefghi.jpg"

    def test_multiple_spaces_collapse_to_one(self):
        assert make_safe_filename("a    b     c", ".jpg") == "a b c.jpg"

    def test_leading_trailing_whitespace_trimmed(self):
        assert make_safe_filename("  padded name  ", ".jpg") == "padded name.jpg"

    def test_empty_after_cleaning_falls_back_to_unnamed(self):
        assert make_safe_filename("///***", ".jpg") == "unnamed.jpg"

    def test_long_name_trims_at_word_boundary(self):
        name = " ".join(["word"] * 40)  # 199 chars, over MAX_FILENAME_STEM=120
        result = make_safe_filename(name, ".jpg")
        stem = result[:-4]
        assert len(stem) <= 120
        assert not stem.endswith(" ")
        assert all(w == "word" for w in stem.split(" "))

    def test_single_word_longer_than_limit_hard_truncates(self):
        name = "x" * 200
        result = make_safe_filename(name, ".jpg")
        assert result == "x" * 120 + ".jpg"

    def test_extension_preserved_as_given(self):
        assert make_safe_filename("name", ".PNG") == "name.PNG"


class TestCollisionSafe:
    def test_returns_requested_name_when_free(self, tmp_path: Path):
        result = collision_safe(tmp_path, "file.jpg")
        assert result == tmp_path / "file.jpg"

    def test_appends_suffix_on_single_collision(self, tmp_path: Path):
        (tmp_path / "file.jpg").touch()
        result = collision_safe(tmp_path, "file.jpg")
        assert result == tmp_path / "file_1.jpg"

    def test_increments_past_multiple_collisions(self, tmp_path: Path):
        (tmp_path / "file.jpg").touch()
        (tmp_path / "file_1.jpg").touch()
        (tmp_path / "file_2.jpg").touch()
        result = collision_safe(tmp_path, "file.jpg")
        assert result == tmp_path / "file_3.jpg"

    def test_preserves_extension_on_collision(self, tmp_path: Path):
        (tmp_path / "file.png").touch()
        result = collision_safe(tmp_path, "file.png")
        assert result.suffix == ".png"
