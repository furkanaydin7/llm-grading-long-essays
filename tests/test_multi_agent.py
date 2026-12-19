"""Unit tests for the multi-agent design (D9) and the seed rule (D8).

Open items 101, 107, 108 and 110. No network: the adapter is a fake that
answers every criterion call with a fixed score, or with invalid output for
one chosen agent.
"""
import json

import pytest

from grading_pipeline.adapters.base import CompletionResult, ModelAdapter
from grading_pipeline.architectures import multi_agent as ma
from grading_pipeline.architectures.base import RETRY_SEED_OFFSET, derive_seed
from grading_pipeline.architectures.criterion_by_criterion import (
    PROMPT_TEMPLATE as CBC_TEMPLATE,
    CriterionByCriterionGrader,
)
from grading_pipeline.architectures.single_pass import SinglePassGrader
from grading_pipeline.rag.retriever import Retriever
from grading_pipeline.schemas import (
    ModelConfig,
    MultiAgentConfig,
    Rubric,
    RubricCriterion,
)


def _config(seed=42):
    return ModelConfig(provider="openai", model="m", hoster="test", seed=seed,
                       temperature=0.1)


class _FakeAdapter(ModelAdapter):
    """Returns a valid score for whichever criterion the prompt asks about."""

    fail_seeds: set = set()

    def complete(self, system_prompt, user_prompt):
        if self.config.seed in self.fail_seeds:
            return CompletionResult("no json here", "fake-1")
        if '"criterion_id": "C01"' in user_prompt.split("Criterion:")[-1]:
            body = {"criterion_id": "C01", "score": 2, "rationale": "r"}
        elif "Criterion:" in user_prompt:
            body = {"criterion_id": "C02", "score": 1, "rationale": "r"}
        else:
            body = {"criterion_scores": [
                {"criterion_id": "C01", "score": 2, "rationale": "r"},
                {"criterion_id": "C02", "score": 1, "rationale": "r"},
            ]}
        return CompletionResult(json.dumps(body), "fake-1")


@pytest.fixture(autouse=True)
def _fake_adapters(monkeypatch):
    _FakeAdapter.fail_seeds = set()
    monkeypatch.setattr(ma, "build_adapter", lambda cfg: _FakeAdapter(cfg))


def _rubric():
    return Rubric(rubric_id="26FS_grc", title="t", criteria=[
        RubricCriterion(criterion_id="C01", name="a", description="d", max_points=4),
        RubricCriterion(criterion_id="C02", name="b", description="d", max_points=3),
    ])


def _grader(**kwargs):
    return ma.MultiAgentGrader(_FakeAdapter(_config()), _rubric(),
                               MultiAgentConfig(**kwargs))


# -- D9: agents are criterion-by-criterion graders by default -----------------

def test_agents_are_criterion_by_criterion_by_default():
    grader = _grader()
    assert len(grader.agents) == 3
    assert all(isinstance(a, CriterionByCriterionGrader) for a in grader.agents)
    assert [a.agent_index for a in grader.agents] == [1, 2, 3]


def test_single_pass_agents_are_a_config_fallback():  # open item 110
    grader = _grader(agent_architecture="single_pass")
    assert all(isinstance(a, SinglePassGrader) for a in grader.agents)


def test_prompt_fingerprint_contains_the_agent_template():  # open item 108
    assert CBC_TEMPLATE in _grader().prompt_fingerprint()


# -- D9: a result is valid only if every agent is valid -----------------------

def test_all_valid_agents_give_an_aggregated_result():
    grader = _grader()
    grader.set_repetition(42, 1)
    out = grader.grade("e", "essay text", "task")
    assert out.parse_ok
    assert [(c.criterion_id, c.score) for c in out.criterion_scores] == [("C01", 2), ("C02", 1)]


def test_one_failing_agent_fails_the_submission():
    grader = _grader()
    grader.set_repetition(42, 1)
    # The agent fails on its first attempt and on the retry (own seed, D4).
    first = derive_seed(42, 1, agent=2)
    _FakeAdapter.fail_seeds = {first, first + RETRY_SEED_OFFSET}
    out = grader.grade("e", "essay text", "task")
    assert not out.parse_ok
    assert out.criterion_scores == []


def test_usage_counts_the_calls_of_every_agent():  # open items 13, 125
    grader = _grader()
    grader.set_repetition(42, 1)
    first = derive_seed(42, 1, agent=2)
    _FakeAdapter.fail_seeds = {first}  # agent 2 needs one retry per criterion
    usage = grader.grade("e", "essay text", "task").usage()
    # three agents x two criteria, plus agent 2's retry for each criterion
    assert (usage.n_calls, usage.n_retries) == (8, 2)


# -- D8 seed rule (open item 107) ----------------------------------------------

def test_seed_rule_values():
    assert derive_seed(42, 1) == 42
    assert derive_seed(42, 3) == 242
    assert derive_seed(42, 2, agent=3) == 145
    assert derive_seed(None, 2, agent=1) is None


def test_every_repetition_and_agent_gets_its_own_seed():
    grader = _grader()
    seen = set()
    for rep in (1, 2, 3):
        grader.set_repetition(42, rep)
        seeds = grader.effective_seeds()
        assert len(set(seeds)) == 3
        seen.update(seeds)
    assert len(seen) == 9


def test_no_agent_shares_a_seed_with_criterion_by_criterion():
    cbc = CriterionByCriterionGrader(_FakeAdapter(_config()), _rubric())
    grader = _grader()
    for rep in (1, 2, 3, 4, 5):
        cbc.set_repetition(42, rep)
        grader.set_repetition(42, rep)
        assert not set(cbc.effective_seeds()) & set(grader.effective_seeds())


def test_repeated_set_repetition_does_not_accumulate():
    cbc = CriterionByCriterionGrader(_FakeAdapter(_config()), _rubric())
    cbc.set_repetition(42, 2)
    cbc.set_repetition(42, 2)
    assert cbc.effective_seeds() == [142]


# -- open item 101: the source scope reaches every agent -------------------------

class _RecordingRetriever(Retriever):
    def __init__(self):
        self.calls = []

    def retrieve(self, query, allowed_cves=None, source_types=None):
        self.calls.append(source_types)
        return ["REFERENCE CHUNK"]


def test_source_scope_reaches_every_agent():
    retriever = _RecordingRetriever()
    grader = ma.MultiAgentGrader(_FakeAdapter(_config()), _rubric(),
                                 MultiAgentConfig(), retriever)
    grader.set_rag_relevant({"C01"})
    grader.set_source_types({"C01": {"nist_csf"}})
    grader.set_repetition(42, 1)
    grader.grade("e", "essay text", "task")
    # one retrieval per agent for the single relevant criterion
    assert retriever.calls == [{"nist_csf"}] * 3


# -- open item 124: tie rule of majority_vote ----------------------------------

def _votes(*scores):
    from grading_pipeline.schemas import CriterionScore
    return [CriterionScore(criterion_id="C01", score=s, rationale="r") for s in scores]


@pytest.mark.parametrize("scores, expected", [
    ((3, 5, 5), 5),   # majority
    ((5, 3, 5), 5),   # majority independent of agent order
    ((3, 5, 4), 4),   # three-way split: median, not agent 1
    ((4, 3, 5), 4),
    ((2, 2, 2), 2),   # unanimous
])
def test_majority_vote_uses_median_on_three_way_split(scores, expected):
    grader = _grader(aggregation="majority_vote")
    assert grader._aggregate("C01", _votes(*scores)).score == expected
