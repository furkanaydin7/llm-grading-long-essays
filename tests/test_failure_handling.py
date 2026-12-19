"""Unit tests for the failure handling added to D4 on 2026-10-13.

Open item 123: the retry keeps the prompt but uses its own seed.
Open item 113: a failed result stores no total score.
No network: the adapter is a fake that records what it was sent.
"""
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from grading_pipeline.adapters.base import CompletionResult, ModelAdapter
from grading_pipeline.architectures.base import RETRY_SEED_OFFSET, derive_seed
from grading_pipeline.architectures.single_pass import SinglePassGrader
from grading_pipeline.schemas import (
    CriterionScore,
    GradingResult,
    ModelConfig,
    MultiAgentConfig,
    Provenance,
    Rubric,
    RubricCriterion,
)

VALID = '{"criterion_scores": [{"criterion_id": "C01", "score": 2, "rationale": "r"}]}'


class _RecordingAdapter(ModelAdapter):
    """Fails on the first call, answers validly afterwards."""

    def __init__(self, config, fail_first=True):
        super().__init__(config)
        self.calls = []
        self.fail_first = fail_first

    def complete(self, system_prompt, user_prompt):
        self.calls.append((self.config.seed, user_prompt))
        if self.fail_first and len(self.calls) == 1:
            return CompletionResult("not json", "fake-1")
        return CompletionResult(VALID, "fake-1")


def _rubric():
    return Rubric(rubric_id="26FS_grc", title="t", criteria=[
        RubricCriterion(criterion_id="C01", name="a", description="d", max_points=4),
    ])


def _grader(adapter):
    grader = SinglePassGrader(adapter, _rubric())
    grader.set_repetition(42, 2)
    return grader


def _config():
    return ModelConfig(provider="openai", model="m", hoster="test", seed=42,
                       temperature=0.1)


def test_retry_keeps_the_prompt_and_uses_its_own_seed():
    adapter = _RecordingAdapter(_config())
    out = _grader(adapter).grade("e", "essay", "task")
    assert out.parse_ok
    (seed1, prompt1), (seed2, prompt2) = adapter.calls
    assert prompt1 == prompt2
    assert seed1 == derive_seed(42, 2) == 142
    assert seed2 == seed1 + RETRY_SEED_OFFSET == 192


def test_adapter_seed_is_restored_after_the_retry():
    adapter = _RecordingAdapter(_config())
    _grader(adapter).grade("e", "essay", "task")
    assert adapter.config.seed == 142


def test_effective_seeds_include_the_retry_seed():
    adapter = _RecordingAdapter(_config())
    grader = _grader(adapter)
    grader.grade("e", "essay", "task")
    assert grader.effective_seeds() == [142, 192]


def test_without_failure_only_the_first_seed_is_recorded():
    adapter = _RecordingAdapter(_config(), fail_first=False)
    grader = _grader(adapter)
    grader.grade("e", "essay", "task")
    assert grader.effective_seeds() == [142]


def test_retry_seeds_never_collide_with_first_attempt_seeds():
    agents = range(0, 50)  # 0 = single architectures, 1..49 = agents
    firsts = {derive_seed(42, r, a) for r in range(1, 11) for a in agents}
    retries = {s + RETRY_SEED_OFFSET for s in firsts}
    assert not firsts & retries


def test_more_than_49_agents_is_rejected():
    MultiAgentConfig(n_agents=49)
    with pytest.raises(ValidationError):
        MultiAgentConfig(n_agents=50)


def test_failed_result_stores_no_total():
    prov = Provenance(model_version="v", prompt_hash="p", config_hash="c",
                      git_commit="g", seed=42, hoster="h", quantization="q",
                      temperature=0.1, top_p=1.0, timestamp=datetime.now(timezone.utc))
    result = GradingResult(
        experiment_id="x", condition_id="criterion_baseline", essay_id="e",
        term="26FS", lab_label="GRC", repetition=1,
        criterion_scores=[CriterionScore(criterion_id="C01", score=2, rationale="r")],
        total_score=None, parse_ok=False, provenance=prov,
    )
    assert result.total_score is None
    assert result.criterion_scores  # valid criterion scores are kept


def test_usage_records_the_retry():
    # Open item 13: the retry rate is reported separately from the failure rate.
    out = _grader(_RecordingAdapter(_config())).grade("e", "essay", "task")
    usage = out.usage()
    assert out.parse_ok
    assert (usage.n_calls, usage.n_retries) == (2, 1)


def test_calls_do_not_leak_into_the_next_result():
    grader = _grader(_RecordingAdapter(_config(), fail_first=False))
    grader.grade("e1", "essay", "task")
    second = grader.grade("e2", "essay", "task")
    assert second.usage().n_calls == 1


# -- open item 120: JSON repair is recorded ----------------------------------

REPAIRABLE = '{"criterion_scores": [{"criterion_id": "C01", "score": 2, "rationale": "r"},]}'


class _FixedAdapter(ModelAdapter):
    """Returns the same text on every call."""

    def __init__(self, config, text, finish_reason=None):
        super().__init__(config)
        self.text = text
        self.finish_reason = finish_reason

    def complete(self, system_prompt, user_prompt):
        return CompletionResult(self.text, "fake-1", finish_reason=self.finish_reason)


def test_repaired_response_is_counted_and_stored():
    out = _grader(_FixedAdapter(_config(), REPAIRABLE)).grade("e", "essay", "task")
    assert out.parse_ok
    assert out.usage().n_json_repaired == 1
    assert out.repaired_responses() == [REPAIRABLE]


def test_valid_response_is_not_counted_as_repaired():
    out = _grader(_FixedAdapter(_config(), VALID)).grade("e", "essay", "task")
    assert out.usage().n_json_repaired == 0
    assert out.repaired_responses() == []


def test_truncated_response_is_neither_repaired_nor_counted():
    # Open item 200: the cut follows an inner object, so the brace check
    # alone would pass the candidate on to json_repair.
    truncated = REPAIRABLE[:-2]
    adapter = _FixedAdapter(_config(), truncated, finish_reason="length")
    out = _grader(adapter).grade("e", "essay", "task")
    usage = out.usage()
    assert not out.parse_ok
    assert (usage.n_calls, usage.n_retries, usage.n_truncated) == (2, 1, 2)
    assert usage.n_json_repaired == 0
    assert out.repaired_responses() == []
