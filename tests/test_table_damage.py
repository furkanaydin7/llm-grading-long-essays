"""Unit tests for metrics/table_damage.py (open item 52).

Synthetic result table and table scan; no result files of the main runs, no
model calls."""
import sys
from pathlib import Path

import pandas as pd
import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import table_damage as td  # noqa: E402  (metrics/ is not a package)

LABS = {"a": ("25FS", "Application Security"), "g": ("26FS", "GRC")}
EXPERT = {"a1": 5, "a2": 7, "a3": 4, "a4": 6, "g1": 8, "g2": 3, "g3": 6}
OFFSET = {"a1": 2, "a2": -1, "a3": 0, "a4": 3, "g1": 1, "g2": 0, "g3": -2}
FLAGGED = {"a1", "a2", "g1"}
ARCHS = ("single_pass", "criterion_by_criterion", "multi_agent")


def _results(invalid=()):
    rows = []
    for arch in ARCHS:
        for essay, expert in EXPERT.items():
            term, label = LABS[essay[0]]
            for rep in (1, 2):
                score = expert + OFFSET[essay] if arch == "single_pass" else expert
                ok = (arch, essay, rep) not in invalid
                rows.append({"condition_id": f"{arch}_m", "model": "m", "architecture": arch,
                             "rag_enabled": False, "essay_id": essay, "term": term,
                             "lab_label": label, "repetition": rep,
                             "total_score": score if ok else None, "parse_ok": ok,
                             "crit_C01": score if ok else None})
    return pd.DataFrame(rows)


def _expert():
    totals = pd.Series(EXPERT, name="expert_total")
    criteria = pd.DataFrame([{"essay_id": e, "criterion_id": "C01", "expert_score": s}
                             for e, s in EXPERT.items()])
    return totals, criteria


def _value(table, scope, group, statistic="MAE"):
    row = table[(table["architecture"] == "single_pass") & (table["scope"] == scope)
                & (table["group"] == group)].iloc[0]
    return row[statistic], row["n_submissions"]


def test_flagged_submissions_reads_the_scan(tmp_path):
    scan = tmp_path / "table_structure.csv"
    pd.DataFrame({"submission_id": ["a1", "a1", "a2", "g1"],
                  "suspected_flattened": [False, True, False, True]}).to_csv(scan, index=False)
    assert td.flagged_submissions(str(scan)) == {"a1", "g1"}


def test_mae_per_scope_and_group(tmp_path):
    table = td.comparison(_results(), "m", FLAGGED, *_expert())
    assert _value(table, "all labs", "flagged") == (pytest.approx(4 / 3), 3)
    assert _value(table, "all labs", "remaining") == (pytest.approx(1.25), 4)
    assert _value(table, "25FS Application Security", "flagged") == (pytest.approx(1.5), 2)
    assert _value(table, "25FS Application Security", "remaining") == (pytest.approx(1.5), 2)
    other = table[table["architecture"] == "multi_agent"]
    assert (other["MAE"] == 0).all()
    assert len(table) == 3 * 2 * 2


def test_submission_outside_set_a_is_dropped(tmp_path):
    table = td.comparison(_results(invalid={("criterion_by_criterion", "a1", 1)}), "m",
                          FLAGGED, *_expert())
    assert _value(table, "all labs", "flagged") == (pytest.approx(1.0), 2)
    assert _value(table, "25FS Application Security", "flagged") == (pytest.approx(1.0), 1)
