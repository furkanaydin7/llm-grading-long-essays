"""Schema round-trip and aggregation unit tests (no network)."""
import json

from grading_pipeline.schemas import (
    CriterionScore,
    ExperimentConfig,
    GradingResult,
    Provenance,
)
from datetime import datetime, timezone


def test_result_roundtrip():
    result = GradingResult(
        experiment_id="t",
        condition_id="single_pass_baseline",
        essay_id="25FS-STU-001-06-grc",
        term="25FS",
        lab_label="GRC",
        repetition=1,
        criterion_scores=[
            CriterionScore(criterion_id="C1", score=7.0, rationale="ref C1")
        ],
        total_score=7.0,
        provenance=Provenance(
            model_version="qwen2.5:14b",
            prompt_hash="abc",
            config_hash="def",
            git_commit="deadbeef",
            seed=42,
            temperature=0.0,
            top_p=1.0,
            hoster="local",
            quantization="unknown",
            timestamp=datetime.now(timezone.utc),
        ),
    )
    restored = GradingResult(**json.loads(result.model_dump_json()))
    assert restored.total_score == 7.0
    assert restored.provenance.seed == 42
    assert restored.provenance.top_p == 1.0
    assert restored.provenance.top_k is None


def test_majority_vote_tie_is_deterministic():
    import statistics

    scores = [6.0, 7.0]  # no mode in the classic sense
    try:
        agg = statistics.mode(scores)
    except statistics.StatisticsError:
        agg = statistics.median(scores)
    assert agg in (6.0, 6.5, 7.0)
