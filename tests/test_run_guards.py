"""Unit tests for the working-directory check (K4), the library versions
(K6) and the abort log (K8); decision log 2026-11-12. No git calls: the
subprocess call is replaced."""
import json
from types import SimpleNamespace

import pytest

from grading_pipeline.runner import batch_runner as br
from grading_pipeline.runner import provenance as pv


def _fake_git(output):
    calls = []

    def check_output(cmd, stderr=None):
        calls.append(cmd)
        return output.encode()
    return check_output, calls


def test_uncommitted_change_in_src_stops_the_run(monkeypatch):
    fake, calls = _fake_git(" M src/grading_pipeline/schemas.py\n")
    monkeypatch.setattr(pv.subprocess, "check_output", fake)
    with pytest.raises(SystemExit, match="src/grading_pipeline/schemas.py"):
        br.check_clean_worktree()
    assert calls[0][:3] == ["git", "status", "--porcelain"]
    assert list(pv.GUARDED_PATHS) == calls[0][4:]


def test_clean_guarded_paths_let_the_run_start(monkeypatch):
    fake, _ = _fake_git("")
    monkeypatch.setattr(pv.subprocess, "check_output", fake)
    br.check_clean_worktree()  # no exception


def test_missing_git_refuses_the_run(monkeypatch):
    def broken(cmd, stderr=None):
        raise FileNotFoundError("git")
    monkeypatch.setattr(pv.subprocess, "check_output", broken)
    with pytest.raises(RuntimeError, match="K4"):
        br.check_clean_worktree()


def test_library_versions_name_every_recorded_library():
    versions = pv.library_versions()
    assert set(versions) == set(pv.RECORDED_LIBRARIES)
    assert all(isinstance(v, str) and v for v in versions.values())


def test_aborted_task_is_appended_to_the_abort_log(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise ConnectionError("network down")
    monkeypatch.setattr(br, "_grade_one", boom)
    cond = SimpleNamespace(condition_id="single_pass_x",
                           model=SimpleNamespace(max_concurrency=1))
    sub = SimpleNamespace(submission_id="26FS-STU-001-01-grc")
    config = SimpleNamespace(experiment_id="main_v2")
    failures = br._run_condition(cond, [(sub, 3)], {}, config=config,
                                 results_dir=tmp_path)
    assert len(failures) == 1
    lines = (tmp_path / "main_v2" / "_aborts.jsonl").read_text().splitlines()
    record = json.loads(lines[0])
    assert len(lines) == 1
    assert {k: record[k] for k in ("condition_id", "essay_id", "repetition",
                                   "exception", "message")} == {
        "condition_id": "single_pass_x", "essay_id": "26FS-STU-001-01-grc",
        "repetition": 3, "exception": "ConnectionError", "message": "network down",
    }
    assert record["time"]
