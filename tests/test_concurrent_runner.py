"""Concurrent execution in the runner (open item 153). No network, no corpus:
the corpus, the rubrics and the adapter are fakes."""
import json
import threading

import pytest
import yaml

from grading_pipeline.adapters.base import CompletionResult, ModelAdapter
from grading_pipeline.corpus.loader import Submission
from grading_pipeline.runner import batch_runner as br
from grading_pipeline.schemas import Rubric, RubricCriterion

LAB = "GRC"


def _subs(n=6):
    words = " ".join(["word"] * 1200)
    return [Submission(submission_id=f"26FS-STU-{i:03d}-05-grc", student_id=f"S{i}",
                       term="26FS", lab_id="05", lab_label=LAB, text=words,
                       lab_description="task", word_count=1200, image_count=0,
                       text_word_count=1200) for i in range(n)]


class _FakeAdapter(ModelAdapter):
    fail_ids: set = set()
    seen = []
    lock = threading.Lock()

    def complete(self, system_prompt, user_prompt):
        with self.lock:
            _FakeAdapter.seen.append(self.config.seed)
        if any(i in user_prompt for i in self.fail_ids):
            raise ConnectionError("network down")
        # Score depends on the seed, so a wrong seed would show in the result.
        score = (self.config.seed or 0) % 3
        body = {"criterion_scores": [{"criterion_id": "C01", "score": score, "rationale": "r"}]}
        return CompletionResult(json.dumps(body), "fake-1", prompt_tokens=10,
                                completion_tokens=5, latency_s=0.01)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    rubric = Rubric(rubric_id="26FS_grc", title="t", criteria=[
        RubricCriterion(criterion_id="C01", name="a", description="d", max_points=4)])
    monkeypatch.setattr(br, "load_corpus", lambda path: _subs())
    monkeypatch.setattr(br, "load_rubrics", lambda d: {"26FS_grc": rubric})
    monkeypatch.setattr(br, "build_adapter", lambda cfg: _FakeAdapter(cfg))
    # K4: the working-directory check is tested in test_run_guards.py; here
    # it would depend on the state of the checkout running the tests.
    monkeypatch.setattr(br, "check_clean_worktree", lambda: None)
    _FakeAdapter.fail_ids = set()
    _FakeAdapter.seen = []

    def write_config(name, concurrency, parallel=False):
        model = dict(provider="openai", model="m", hoster="test", temperature=0.1,
                     seed=42, top_k=0, max_concurrency=concurrency)
        cfg = dict(experiment_id="exp", corpus_path="x", rubric_dir="r",
                   results_dir=str(tmp_path / name), repetitions=3,
                   parallel_conditions=parallel,
                   conditions=[{"condition_id": "sp_a", "architecture": "single_pass", "model": model},
                               {"condition_id": "sp_b", "architecture": "single_pass", "model": model}])
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return path
    return tmp_path, write_config


def _results(root):
    out = {}
    for f in sorted(root.glob("**/*.json")):
        r = json.loads(f.read_text())
        out[f.relative_to(root).as_posix()] = (
            r["total_score"], r["provenance"]["effective_seeds"],
            r["provenance"]["prompt_hash"], r["provenance"]["config_hash"] is not None)
    return out


def test_concurrent_run_gives_the_same_results_as_a_sequential_run(setup):
    tmp, write = setup
    br.run(str(write("seq", 1)))
    br.run(str(write("par", 4, parallel=True)))
    seq, par = _results(tmp / "seq"), _results(tmp / "par")
    assert len(seq) == 2 * 6 * 3
    assert seq == par


def test_seeds_follow_the_d8_rule_regardless_of_order(setup):
    tmp, write = setup
    br.run(str(write("par", 8, parallel=True)))
    seeds = {k: v[1] for k, v in _results(tmp / "par").items()}
    for path, s in seeds.items():
        rep = int(path.split("__rep")[1][:2])
        assert s == [42 + 100 * (rep - 1)]


def test_an_aborted_task_does_not_stop_the_others(setup):
    tmp, write = setup
    _FakeAdapter.fail_ids = {"26FS-STU-002"}
    with pytest.raises(SystemExit):
        br.run(str(write("par", 4)))
    files = list((tmp / "par").glob("**/*.json"))
    assert len(files) == 2 * 5 * 3  # every task except the six of the failing submission
    assert not any("26FS-STU-002" in f.name for f in files)


def test_rerun_resumes_only_the_missing_tasks(setup):
    tmp, write = setup
    _FakeAdapter.fail_ids = {"26FS-STU-002"}
    path = write("par", 4)
    with pytest.raises(SystemExit):
        br.run(str(path))
    _FakeAdapter.fail_ids = set()
    _FakeAdapter.seen = []
    br.run(str(path))
    assert len(_FakeAdapter.seen) == 2 * 3  # two conditions x three repetitions
    assert len(list((tmp / "par").glob("**/*.json"))) == 2 * 6 * 3
