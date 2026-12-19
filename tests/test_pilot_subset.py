"""Tests for scripts/pilot_subset.py (open item 237). Synthetic data only."""
import importlib.util
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "pilot_subset", Path(__file__).resolve().parents[1] / "scripts" / "pilot_subset.py"
)
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)


def _corpus():
    rows = [("26FS", "A", f"a{i}", t) for i, t in enumerate([50.0, 30.0, 60.0, 40.0, 55.0])]
    rows += [("26FS", "B", "b0", 45.0), ("26FS", "B", "b1", 35.0)]
    return pd.DataFrame(rows, columns=["term", "lab_label", "submission_id", "points_total"])


def test_lowest_middle_highest_per_combination():
    out = ps.select(_corpus())
    a = out[out["submission_id"].str.startswith("a")]
    # sorted totals 30, 40, 50, 55, 60 -> positions 0, 2, 4
    assert list(a["points_total"]) == [30.0, 50.0, 60.0]


def test_combination_with_two_submissions_enters_whole():
    out = ps.select(_corpus())
    assert sorted(out[out["submission_id"].str.startswith("b")]["submission_id"]) == ["b0", "b1"]


def test_grouping_columns_are_dropped():
    out = ps.select(_corpus())
    assert "term" not in out.columns and "lab_label" not in out.columns
