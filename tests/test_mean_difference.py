"""Unit tests for metrics/mean_difference.py (open item 239).

Synthetic result table and expert totals; no result files of the main runs,
no model calls."""
import sys
from pathlib import Path

import pandas as pd
import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import mean_difference as md  # noqa: E402  (metrics/ is not a package)

EXPERT = pd.Series({"e1": 50, "e2": 58, "e3": 40}, name="expert_total")
ARCHS = ("single_pass", "criterion_by_criterion", "multi_agent")


def _results(scores, invalid=()):
    """scores[arch][(essay, rep)] -> model total; invalid holds (arch, essay, rep)."""
    rows = []
    for arch in ARCHS:
        for (essay, rep), score in scores[arch].items():
            ok = (arch, essay, rep) not in invalid
            rows.append({"condition_id": f"{arch}_m", "model": "m", "architecture": arch,
                         "rag_enabled": False, "essay_id": essay, "term": "26FS",
                         "lab_label": "GRC", "repetition": rep,
                         "total_score": score if ok else None, "parse_ok": ok})
    return pd.DataFrame(rows)


def _uniform(offset):
    return {(e, r): EXPERT[e] + offset for e in EXPERT.index for r in (1, 2)}


def test_sign_is_model_minus_expert():
    scores = {"single_pass": _uniform(3), "criterion_by_criterion": _uniform(-2),
              "multi_agent": _uniform(0)}
    out = md.mean_difference(_results(scores), "m", EXPERT).set_index("architecture")
    assert out.loc["single_pass", "mean_difference"] == pytest.approx(3.0)
    assert out.loc["criterion_by_criterion", "mean_difference"] == pytest.approx(-2.0)
    assert out.loc["multi_agent", "mean_difference"] == pytest.approx(0.0)
    assert list(out.index) == list(ARCHS)


def test_average_over_repetitions():
    sp = {("e1", 1): 52, ("e2", 1): 58, ("e3", 1): 43,   # repetition 1: +2, 0, +3
          ("e1", 2): 50, ("e2", 2): 57, ("e3", 2): 40}   # repetition 2: 0, -1, 0
    scores = {"single_pass": sp, "criterion_by_criterion": _uniform(0),
              "multi_agent": _uniform(0)}
    out = md.mean_difference(_results(scores), "m", EXPERT).set_index("architecture")
    assert out.loc["single_pass", "mean_difference"] == pytest.approx((5 / 3 + -1 / 3) / 2)
    assert out.loc["single_pass", "n_repetitions"] == 2


def test_failed_submission_leaves_set_a_in_all_architectures():
    scores = {"single_pass": _uniform(1), "criterion_by_criterion": _uniform(1),
              "multi_agent": _uniform(1)}
    scores["single_pass"][("e3", 1)] = 0   # would pull the mean down if it counted
    out = md.mean_difference(_results(scores, invalid={("multi_agent", "e3", 2)}),
                             "m", EXPERT)
    assert (out["n_essays"] == 2).all()
    assert out["mean_difference"].tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_missing_expert_total_raises():
    scores = {a: _uniform(0) for a in ARCHS}
    with pytest.raises(KeyError):
        md.mean_difference(_results(scores), "m", EXPERT.drop("e2"))
