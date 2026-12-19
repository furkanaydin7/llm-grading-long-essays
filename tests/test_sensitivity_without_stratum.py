"""Unit tests for metrics/sensitivity_without_stratum.py (open item 426).

Synthetic result table; no result files of the main runs, no model calls."""
import sys
from pathlib import Path

import pandas as pd
import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import sensitivity_without_stratum as sw  # noqa: E402  (metrics/ is not a package)

ARCHS = ("single_pass", "criterion_by_criterion", "multi_agent")
ESSAYS = {"a1": ("25FS", "GRC"), "a2": ("25FS", "GRC"), "b1": ("26FS", "GRC"),
          "c1": ("25FS", "IAM")}


def _results(invalid=()):
    rows = []
    for arch in ARCHS:
        for essay, (term, lab) in ESSAYS.items():
            for rep in (1, 2):
                ok = (arch, essay, rep) not in invalid
                rows.append({"condition_id": f"{arch}_m", "model": "m", "architecture": arch,
                             "rag_enabled": False, "essay_id": essay, "term": term,
                             "lab_label": lab, "repetition": rep,
                             "total_score": 40 if ok else None, "parse_ok": ok})
    return pd.DataFrame(rows)


def test_removes_only_the_given_term_and_lab():
    assert sw.set_a_without(_results(), "m", "25FS", "GRC") == {"b1", "c1"}


def test_starts_from_set_a():
    out = sw.set_a_without(_results(invalid={("multi_agent", "c1", 2)}), "m", "25FS", "GRC")
    assert out == {"b1"}


def test_unknown_stratum_raises():
    with pytest.raises(ValueError):
        sw.set_a_without(_results(), "m", "26FS", "IoT Security")


def test_slug():
    assert sw.stratum_slug("25FS", "GRC") == "25fs_grc"
    assert (sw.stratum_slug("25FS", "Information Security / Data Classification")
            == "25fs_information-security-data-classification")
