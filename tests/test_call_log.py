"""Unit tests for the per-call record (K2, K3, K9; decision log 2026-11-12).

No network: the adapter is a fake that returns scripted responses in order.
"""
import json

import pytest

from grading_pipeline.adapters.base import CompletionResult, ImageInput, ModelAdapter
from grading_pipeline.architectures.base import GradingArchitecture
from grading_pipeline.architectures.criterion_by_criterion import (
    CriterionByCriterionGrader,
)
from grading_pipeline.architectures.single_pass import SinglePassGrader
from grading_pipeline.schemas import ModelConfig, Rubric, RubricCriterion

OK_C01 = json.dumps({"criterion_id": "C01", "score": 2, "rationale": "r"})


class _ScriptAdapter(ModelAdapter):
    """Returns the scripted responses in order and records the prompts."""

    def __init__(self, config, script):
        super().__init__(config)
        self.script = list(script)
        self.prompts = []

    def _next(self, user_prompt):
        self.prompts.append(user_prompt)
        item = self.script.pop(0)
        if isinstance(item, CompletionResult):
            return item
        return CompletionResult(item, "fake-1")

    def complete(self, system_prompt, user_prompt):
        return self._next(user_prompt)

    def complete_with_images(self, system_prompt, user_prompt, images):
        return self._next(user_prompt)


def _config():
    return ModelConfig(provider="openai", model="m", hoster="test", seed=42,
                       temperature=0.1)


def _rubric(n=1):
    return Rubric(rubric_id="26FS_grc", title="t", criteria=[
        RubricCriterion(criterion_id=f"C0{i}", name="a", description="d",
                        max_points=4)
        for i in range(1, n + 1)
    ])


def _cbc(script):
    grader = CriterionByCriterionGrader(_ScriptAdapter(_config(), script), _rubric())
    grader.set_repetition(42, 1)
    return grader


@pytest.mark.parametrize("first, reason", [
    (CompletionResult('{"criterion_id": "C01", "sco', "fake-1",
                      finish_reason="length"), "truncated"),
    ("no json here", "not_parsable"),
    ('{"verdict": "good"}', "unexpected_structure"),
    ('{"criterion_id": "C01", "score": 2, "rationale": ""}', "empty_rationale"),
    ('{"criterion_id": "C09", "score": 2, "rationale": "r"}', "wrong_criterion_ids"),
    ('{"criterion_id": "C01", "score": 7, "rationale": "r"}', "score_out_of_range"),
    ('{"criterion_id": "C01", "score": 1.5, "rationale": "r"}', "non_integer_score"),
])
def test_failure_reason_and_raw_text_of_a_failed_first_attempt(first, reason):
    out = _cbc([first, OK_C01]).grade("e", "essay text", "task")
    assert out.parse_ok
    first_log, second_log = out.call_logs()
    assert (first_log.attempt, first_log.failure) == (1, reason)
    expected_raw = first.text if isinstance(first, CompletionResult) else first
    assert first_log.raw_text == expected_raw
    assert (second_log.attempt, second_log.failure, second_log.raw_text) == (2, None, None)
    assert first_log.criterion_id == second_log.criterion_id == "C01"
    assert first_log.agent is None


def test_failed_result_records_both_attempts():
    out = _cbc(["no json", "still no json"]).grade("e", "essay text", "task")
    assert not out.parse_ok
    assert [c.failure for c in out.call_logs()] == ["not_parsable", "not_parsable"]


def test_k9_entry_that_is_not_an_object_is_a_parse_failure():
    script = ['{"criterion_scores": ["C01: 2"]}',
              '{"criterion_scores": [{"criterion_id": "C01", "score": 2, "rationale": "r"}]}']
    grader = SinglePassGrader(_ScriptAdapter(_config(), script), _rubric())
    grader.set_repetition(42, 1)
    out = grader.grade("e", "essay text", "task")  # must not raise
    assert out.parse_ok
    assert [c.failure for c in out.call_logs()] == ["unexpected_structure", None]
    assert out.call_logs()[0].criterion_id is None


@pytest.mark.parametrize("text, outside", [
    (OK_C01, False),
    ("```json\n" + OK_C01 + "\n```", False),       # a code fence alone does not count
    ("Here is my grading:\n" + OK_C01, True),
    ("```json\n" + OK_C01 + "\n```\nHope this helps.", True),
])
def test_text_outside_json(text, outside):
    out = _cbc([text]).grade("e", "essay text", "task")
    assert out.call_logs()[0].text_outside_json is outside


def test_text_outside_json_is_none_without_an_object():
    assert GradingArchitecture._text_outside_json("no object") is None


def _image(sha):
    return ImageInput(path="p.png", media_type="image/png", sha256=sha, data=b"x")


def _sent_hash(images):
    rubric = Rubric(rubric_id="26FS_grc", title="t", criteria=[
        RubricCriterion(criterion_id="C01", name="a", description="d",
                        max_points=4, requires_image_analysis=True),
    ])
    grader = CriterionByCriterionGrader(_ScriptAdapter(_config(), [OK_C01]), rubric)
    grader.set_repetition(42, 1)
    grader.set_images(images, len(images))
    return grader.grade("e", "essay text", "task").call_logs()[0].prompt_sha256


def test_prompt_hash_is_stable_and_covers_the_images():
    assert _sent_hash([_image("aaaa")]) == _sent_hash([_image("aaaa")])
    assert _sent_hash([_image("aaaa")]) != _sent_hash([_image("bbbb")])
    assert len(_sent_hash([_image("aaaa")])) == 64


def test_retry_has_the_same_prompt_hash():
    out = _cbc(["no json", OK_C01]).grade("e", "essay text", "task")
    first, second = out.call_logs()
    assert first.prompt_sha256 == second.prompt_sha256


def test_multi_agent_calls_carry_the_agent_number(monkeypatch):
    from grading_pipeline.architectures import multi_agent as ma
    from grading_pipeline.schemas import MultiAgentConfig

    monkeypatch.setattr(ma, "build_adapter",
                        lambda cfg: _ScriptAdapter(cfg, [OK_C01]))
    grader = ma.MultiAgentGrader(_ScriptAdapter(_config(), []), _rubric(),
                                 MultiAgentConfig())
    grader.set_repetition(42, 1)
    out = grader.grade("e", "essay text", "task")
    assert out.parse_ok
    assert [(c.agent, c.criterion_id) for c in out.call_logs()] == [
        (1, "C01"), (2, "C01"), (3, "C01"),
    ]
