"""Unit tests for the complete-case analysis sets (D4, open items 111, 112, 121).

Synthetic result table, no result files and no metric libraries needed.
"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "analysis_sets", Path(__file__).parents[1] / "metrics" / "analysis_sets.py")
sets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sets)

LABS = {"e1": "GRC", "e2": "GRC", "e3": "IAM", "e4": "Application Security"}
CONDITIONS = {
    "sp": ("single_pass", False), "cbc": ("criterion_by_criterion", False),
    "ma": ("multi_agent", False), "sp_rag": ("single_pass", True),
    "cbc_rag": ("criterion_by_criterion", True), "ma_rag": ("multi_agent", True),
}
# (condition, essay, repetition) that failed
FAILED = {("ma", "e2", 2), ("cbc", "e3", 1), ("sp_rag", "e4", 1)}


def _table(drop=()):
    rows = []
    for cond, (arch, rag) in CONDITIONS.items():
        for essay, lab in LABS.items():
            if rag and lab not in sets.RAG_LABS:
                continue  # RAG conditions run on two labs only
            for rep in (1, 2):
                if (cond, essay, rep) in drop:
                    continue  # result file missing
                rows.append({"model": "m", "condition_id": cond,
                             "architecture": arch, "rag_enabled": rag,
                             "essay_id": essay, "lab_label": lab,
                             "repetition": rep,
                             "parse_ok": (cond, essay, rep) not in FAILED})
    return pd.DataFrame(rows)


def test_set_a_requires_validity_in_all_baseline_conditions_and_repetitions():
    scope, valid = sets.set_a(_table(), "m")
    assert scope == {"e1", "e2", "e3", "e4"}
    assert valid == {"e1", "e4"}  # e2 fails in ma, e3 in cbc; RAG failure of e4 ignored


def test_set_b_covers_the_two_rag_labs_and_all_six_conditions():
    scope, valid = sets.set_b(_table(), "m")
    assert scope == {"e1", "e2", "e4"}  # IAM is outside the RAG labs
    assert valid == {"e1"}  # e2 fails in a baseline, e4 in a RAG condition


def test_missing_result_file_counts_as_invalid():
    _, valid = sets.set_a(_table(drop={("cbc", "e1", 2)}), "m")
    assert "e1" not in valid


def test_case_numbers_before_and_after_exclusion():
    cn = sets.case_numbers(_table()).set_index("set")
    assert cn.loc["A", ["n_in_scope", "n_valid", "n_excluded"]].tolist() == [4, 2, 2]
    assert cn.loc["B", ["n_in_scope", "n_valid", "n_excluded"]].tolist() == [3, 1, 2]


def test_exclusions_attributed_to_each_architecture():
    ex = sets.exclusions_by_architecture(_table()).set_index("condition_id")
    assert ex.loc["ma", "n_excluded_only_by_this"] == 1
    assert ex.loc["cbc", "n_excluded_only_by_this"] == 1
    assert ex.loc["sp", "n_invalid"] == 0


def test_sensitivity_set_is_the_conditions_own_valid_set():
    own = sets.valid_essays(_table(), "ma", LABS, [1, 2])
    assert own == {"e1", "e3", "e4"}


def test_failures_by_lab_and_band_count_every_failed_result():
    expert = pd.Series({"e1": 50, "e2": 40, "e3": 30, "e4": 60}, name="expert_total")
    f = sets.failures_by_lab_and_band(_table(), expert)
    assert f["n_failed"].sum() == len(FAILED)
    assert f["n_results"].sum() == len(_table())


def test_records_without_model_or_architecture_are_rejected():
    t = _table()
    t.loc[0, "model"] = None
    with pytest.raises(ValueError, match="open item 111"):
        sets.check_columns(t)
