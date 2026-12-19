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


# -- K1 (decision log 2026-11-12): agent scores and the rationale of the vote --

class _ScoringAdapter(_FakeAdapter):
    """Gives each agent its own score on C01 and rationale 'agent-<n>'."""

    c01_scores: dict = {}

    def complete(self, system_prompt, user_prompt):
        if self.config.seed in self.fail_seeds:
            return CompletionResult("no json here", "fake-1")
        agent = next(n for n in (1, 2, 3)
                     if self.config.seed == derive_seed(42, 1, agent=n))
        if '"criterion_id": "C01"' in user_prompt.split("Criterion:")[-1]:
            body = {"criterion_id": "C01", "score": self.c01_scores[agent],
                    "rationale": f"agent-{agent}"}
        else:
            body = {"criterion_id": "C02", "score": 1,
                    "rationale": f"agent-{agent}"}
        return CompletionResult(json.dumps(body), "fake-1")


def _scored(monkeypatch, scores):
    _ScoringAdapter.c01_scores = dict(zip((1, 2, 3), scores))
    monkeypatch.setattr(ma, "build_adapter", lambda cfg: _ScoringAdapter(cfg))
    grader = _grader()
    grader.set_repetition(42, 1)
    return grader.grade("e", "essay text", "task")


@pytest.mark.parametrize("scores, score, rationale", [
    ((3, 2, 3), 3, "[agent 1] agent-1 | [agent 3] agent-3"),   # 2:1 split
    ((1, 3, 2), 2, "[agent 3] agent-3"),                      # median agent
    ((2, 2, 2), 2, "[agent 1] agent-1 | [agent 2] agent-2 | [agent 3] agent-3"),
])
def test_stored_rationale_belongs_to_the_aggregated_score(
    monkeypatch, scores, score, rationale
):
    out = _scored(monkeypatch, scores)
    c01 = out.criterion_scores[0]
    assert (c01.criterion_id, c01.score, c01.rationale) == ("C01", score, rationale)


def test_agent_scores_match_the_individual_responses(monkeypatch):
    out = _scored(monkeypatch, (3, 2, 4))
    assert out.parse_ok
    assert [(a.agent, a.criterion_id, a.score, a.rationale)
            for a in out.agent_scores] == [
        (1, "C01", 3, "agent-1"), (1, "C02", 1, "agent-1"),
        (2, "C01", 2, "agent-2"), (2, "C02", 1, "agent-2"),
        (3, "C01", 4, "agent-3"), (3, "C02", 1, "agent-3"),
    ]


def test_failed_result_keeps_the_valid_agent_scores(monkeypatch):
    # Agent 2 fails both attempts on every criterion (D4 retry, own seed).
    first = derive_seed(42, 1, agent=2)
    _FakeAdapter.fail_seeds = {first, first + RETRY_SEED_OFFSET}
    out = _scored(monkeypatch, (3, 2, 4))
    assert not out.parse_ok
    assert out.criterion_scores == []
    assert [(a.agent, a.criterion_id) for a in out.agent_scores] == [
        (1, "C01"), (1, "C02"), (3, "C01"), (3, "C02"),
    ]


def test_other_architectures_store_no_agent_scores():
    grader = CriterionByCriterionGrader(_FakeAdapter(_config()), _rubric())
    grader.set_repetition(42, 1)
    assert grader.grade("e", "essay text", "task").agent_scores is None
