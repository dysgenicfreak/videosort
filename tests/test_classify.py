from __future__ import annotations

from meme_sorter.classify import build_prompt, resolve_folder

CAT_LOWER = {"cats": "Cats", "dogs": "Dogs", "just memes": "JUST MEMES"}


def _parsed(**overrides) -> dict:
    base = {
        "folder": "Cats", "name": "a sleepy cat", "ambiguous": False,
        "new_folder": False, "confidence": 0.95, "reason": "cat in photo",
    }
    base.update(overrides)
    return base


class TestResolveFolderExactMatch:
    def test_exact_category_match_keeps_model_ambiguous_flag(self):
        result = resolve_folder(_parsed(ambiguous=False), "{}", CAT_LOWER, [])
        assert result.folder == "Cats"
        assert result.ambiguous is False
        assert result.confidence == 0.95

    def test_case_insensitive_match_returns_canonical_casing(self):
        result = resolve_folder(_parsed(folder="CATS"), "{}", CAT_LOWER, [])
        assert result.folder == "Cats"

    def test_ambiguous_true_is_preserved_on_exact_match(self):
        result = resolve_folder(_parsed(ambiguous=True), "{}", CAT_LOWER, [])
        assert result.ambiguous is True


class TestResolveFolderUnorg:
    def test_literal_unorg_is_always_ambiguous(self):
        result = resolve_folder(_parsed(folder="unorg", ambiguous=False), "{}", CAT_LOWER, [])
        assert result.folder == "unorg"
        assert result.ambiguous is True

    def test_unknown_folder_without_new_folder_flag_falls_to_unorg(self):
        result = resolve_folder(
            _parsed(folder="xyzzy totally unrelated", new_folder=False), "{}", CAT_LOWER, [],
        )
        assert result.folder == "unorg"
        assert "unknown folder" in result.reason


class TestResolveFolderUncateg:
    def test_matches_existing_uncateg_subfolder_case_insensitively(self):
        result = resolve_folder(
            _parsed(folder="Birds", new_folder=False), "{}", CAT_LOWER, ["birds"],
        )
        assert result.folder == "birds"
        assert result.ambiguous is True


class TestResolveFolderNewFolder:
    def test_close_typo_redirects_to_existing_category(self):
        # "Catz" vs "cats": SequenceMatcher ratio 0.75 < 0.85 cutoff -> no redirect
        result = resolve_folder(
            _parsed(folder="Catz", new_folder=True), "{}", CAT_LOWER, [],
        )
        assert result.folder == "Catz"
        assert result.ambiguous is True

    def test_near_match_above_cutoff_redirects(self):
        # "Cat" vs "cats": ratio 2*3/7 = 0.857 >= 0.85 cutoff -> redirects
        result = resolve_folder(
            _parsed(folder="Cat", new_folder=True), "{}", CAT_LOWER, [],
        )
        assert result.folder == "Cats"
        assert "typo redirect" in result.reason

    def test_unmatched_new_label_is_sanitized_and_kept(self):
        result = resolve_folder(
            _parsed(folder="../weird:label*", new_folder=True), "{}", CAT_LOWER, [],
        )
        assert ".." not in result.folder
        assert "/" not in result.folder and ":" not in result.folder
        assert result.ambiguous is True

    def test_empty_sanitized_label_falls_back_to_misc(self):
        result = resolve_folder(
            _parsed(folder="***", new_folder=True), "{}", CAT_LOWER, [],
        )
        assert result.folder == "misc"

    def test_label_truncated_to_forty_chars(self):
        long_label = "x" * 100
        result = resolve_folder(
            _parsed(folder=long_label, new_folder=True), "{}", CAT_LOWER, [],
        )
        assert len(result.folder) == 40


class TestResolveFolderFuzzyFallback:
    def test_substring_match_without_new_folder_flag(self):
        result = resolve_folder(
            _parsed(folder="cats and other stuff", new_folder=False), "{}", CAT_LOWER, [],
        )
        assert result.folder == "Cats"
        assert "fuzzy" in result.reason
        assert result.ambiguous is True


class TestResolveFolderConfidence:
    def test_missing_confidence_parses_to_none(self):
        result = resolve_folder(_parsed(confidence=None), "{}", CAT_LOWER, [])
        assert result.confidence is None

    def test_out_of_range_confidence_is_clamped(self):
        result = resolve_folder(_parsed(confidence=1.5), "{}", CAT_LOWER, [])
        assert result.confidence == 1.0

    def test_non_numeric_confidence_parses_to_none(self):
        result = resolve_folder(_parsed(confidence="high"), "{}", CAT_LOWER, [])
        assert result.confidence is None


class TestBuildPrompt:
    def test_fast_prompt_omits_reason_field(self):
        prompt = build_prompt(["Cats", "Dogs"], [], {}, fast=True)
        assert '"reason"' not in prompt
        assert '"confidence":<0.0-1.0>}' in prompt

    def test_full_prompt_includes_reason_field(self):
        prompt = build_prompt(["Cats", "Dogs"], [], {}, fast=False)
        assert '"reason":"<direct subject>"}' in prompt

    def test_includes_folder_descriptions_when_present(self):
        prompt = build_prompt(["Cats"], [], {"cats": "photos of cats"}, fast=True)
        assert "Cats: photos of cats" in prompt

    def test_omits_description_for_undocumented_folder(self):
        prompt = build_prompt(["Cats"], [], {}, fast=True)
        assert "- Cats\n" in prompt or prompt.strip().endswith("- Cats")

    def test_catchall_rule_present_only_when_catchall_folder_listed(self):
        with_catchall = build_prompt(["JUST MEMES"], [], {}, fast=True)
        without_catchall = build_prompt(["Cats"], [], {}, fast=True)
        assert "JUST MEMES only if" in with_catchall
        assert "only if" not in without_catchall

    def test_uncateg_hint_lists_existing_subfolders(self):
        prompt = build_prompt(["Cats"], ["weird-cats"], {}, fast=True)
        assert "weird-cats" in prompt
