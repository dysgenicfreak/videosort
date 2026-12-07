from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from meme_sorter import logs


@dataclass
class _FakeFailure:
    path: Path
    stage: str
    message: str


class TestAppendJsonl:
    def test_appends_one_json_line_per_call(self, tmp_path: Path):
        target = tmp_path / "log.jsonl"
        logs.append_jsonl(target, {"a": 1})
        logs.append_jsonl(target, {"a": 2})
        lines = target.read_text(encoding="utf-8").splitlines()
        assert [json.loads(l) for l in lines] == [{"a": 1}, {"a": 2}]


class TestLoadResumeState:
    def test_missing_file_returns_empty_sets(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(logs, "RESUME_LOG", tmp_path / "missing.jsonl")
        paths, digests = logs.load_resume_state()
        assert paths == set() and digests == set()

    def test_reads_paths_and_hashes(self, tmp_path: Path, monkeypatch):
        resume = tmp_path / "resume.jsonl"
        resume.write_text(
            json.dumps({"src": "/a.jpg", "hash": "deadbeef"}) + "\n"
            + json.dumps({"src": "/b.jpg", "hash": ""}) + "\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(logs, "RESUME_LOG", resume)
        paths, digests = logs.load_resume_state()
        assert paths == {"/a.jpg", "/b.jpg"}
        assert digests == {"deadbeef"}

    def test_skips_malformed_lines(self, tmp_path: Path, monkeypatch):
        resume = tmp_path / "resume.jsonl"
        resume.write_text("not json\n" + json.dumps({"src": "/a.jpg"}) + "\n", encoding="utf-8")
        monkeypatch.setattr(logs, "RESUME_LOG", resume)
        paths, digests = logs.load_resume_state()
        assert paths == {"/a.jpg"}


class TestPruneResumeLog:
    def test_removes_only_matching_sources(self, tmp_path: Path, monkeypatch):
        resume = tmp_path / "resume.jsonl"
        resume.write_text(
            json.dumps({"src": "/a.jpg"}) + "\n"
            + json.dumps({"src": "/b.jpg"}) + "\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(logs, "RESUME_LOG", resume)
        logs.prune_resume_log({"/a.jpg"})
        remaining = [json.loads(l)["src"] for l in resume.read_text(encoding="utf-8").splitlines()]
        assert remaining == ["/b.jpg"]

    def test_missing_file_is_a_no_op(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(logs, "RESUME_LOG", tmp_path / "missing.jsonl")
        logs.prune_resume_log({"/a.jpg"})  # must not raise


class TestWriteRetryQueue:
    def test_writes_one_record_per_failure(self, tmp_path: Path, monkeypatch):
        queue_path = tmp_path / "retry.jsonl"
        monkeypatch.setattr(logs, "RETRY_QUEUE", queue_path)
        failures = [_FakeFailure(Path("/a.jpg"), "classify", "timeout")]
        logs.write_retry_queue(failures)
        record = json.loads(queue_path.read_text(encoding="utf-8").splitlines()[0])
        assert record["src"] == str(Path("/a.jpg"))
        assert record["stage"] == "classify"
        assert record["error"] == "timeout"

    def test_empty_failures_deletes_existing_queue_file(self, tmp_path: Path, monkeypatch):
        queue_path = tmp_path / "retry.jsonl"
        queue_path.write_text("stale", encoding="utf-8")
        monkeypatch.setattr(logs, "RETRY_QUEUE", queue_path)
        logs.write_retry_queue([])
        assert not queue_path.exists()
