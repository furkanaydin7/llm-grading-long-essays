"""Unit tests for metrics/subgroup_table.py (open item 295).

Synthetic result table; no result files of the main runs, no model calls.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import subgroup_table as sg  # noqa: E402  (metrics/ is not a package)

bs = sg.cm.bs
REPS = (1, 2)
LAB = {"g": ("26FS", "GRC"), "i": ("25FS", "IAM"), "t": ("25FS", "IoT Security")}
EXPERT = {"g1": {"C01": 2, "C02": 5}, "g2": {"C01": 1, "C02": 7}, "g3": {"C01": 0, "C02": 9},
          "g4": {"C01": 1, "C02": 8}, "i1": {"C01": 3}, "i2": {"C01": 1}, "i3": {"C01": 4},
          "t1": {"C01": 6}}
OFFSET = {"sp": 0, "cbc": 1, "ma": 0}       # criterion-by-criterion is one point higher on C01
CONDS = {"sp": "single_pass", "cbc": "criterion_by_criterion", "ma": "multi_agent"}


def _results() -> pd.DataFrame:
    rows = []
    for cid, arch in CONDS.items():
        for essay, crit in EXPERT.items():
            term, lab = LAB[essay[0]]
            for rep in REPS:
                scores = dict(crit)
                scores["C01"] += OFFSET[cid]
                if essay == "g2" and rep == 2:
                    scores["C01"] += 1                     # repetitions differ
                ok = (cid, essay, rep) != ("ma", "t1", 1)  # empties the IoT cell of Set A
                rows.append({
                    "condition_id": cid, "model": "m", "architecture": arch,
                    "rag_enabled": False, "essay_id": essay, "term": term,
                    "lab_label": lab, "repetition": rep, "parse_ok": ok,
                    "total_score": sum(scores.values()) if ok else None,
                    **{f"crit_{k}": (v if ok else None) for k, v in scores.items()}})
    return pd.DataFrame(rows)


def _expert():
    crit = pd.DataFrame([{"essay_id": e, "criterion_id": c, "expert_score": s}
                         for e, cs in EXPERT.items() for c, s in cs.items()])
    return crit.groupby("essay_id")["expert_score"].sum().rename("expert_total"), crit


@pytest.fixture(scope="module")
def table():
    return sg.subgroup_table(_results(), *_expert())


def test_every_cell_and_cohort_is_listed_for_every_baseline_condition(table):
    assert list(table.columns) == sg.COLUMNS
    assert len(table) == 3 * (3 + 2)
    assert list(table["condition_id"].unique()) == ["sp", "cbc", "ma"]
    assert set(table["level"]) == {"term_and_lab", "cohort"}
    assert not [c for c in table.columns if "ci_" in c or "intra" in c]


def test_a_cell_without_submissions_in_set_a_is_kept_with_n_zero(table):
    iot = table[table["lab_label"] == "IoT Security"]
    assert len(iot) == 3
    assert (iot["n_in_corpus"] == 1).all() and (iot["n_submissions"] == 0).all()
    assert iot[list(sg.STATISTICS)].isna().all().all()


def test_cohort_rows_pool_the_labs_of_a_term(table):
    c25 = table[(table["level"] == "cohort") & (table["term"] == "25FS")]
    assert (c25["n_in_corpus"] == 4).all() and (c25["n_submissions"] == 3).all()
    c26 = table[(table["level"] == "cohort") & (table["term"] == "26FS")].set_index("condition_id")
    grc = table[table["lab_label"] == "GRC"].set_index("condition_id")
    for s in sg.STATISTICS:      # 26FS holds one lab, so cohort and cell coincide
        assert c26[s].to_numpy() == pytest.approx(grc[s].to_numpy(), nan_ok=True)


def test_cell_values_equal_the_statistics_of_the_main_report_on_the_cell(table):
    results = _results()
    totals, crit = _expert()
    essays = {"g1", "g2", "g3", "g4"}
    analysis = bs.prepare(results, ["cbc"], essays, totals, crit)
    direct = bs.statistics(analysis, np.arange(4))["cbc"]
    row = table[(table["condition_id"] == "cbc") & (table["lab_label"] == "GRC")].iloc[0]
    assert row["n_submissions"] == 4
    for s in sg.STATISTICS:
        assert row[s] == pytest.approx(direct[s])
    # Repetition 1: +1 everywhere (MAE 1). Repetition 2: +2 for g2 (MAE 1.25).
    assert row["MAE"] == pytest.approx((1.0 + 1.25) / 2)
    sp = table[(table["condition_id"] == "sp") & (table["lab_label"] == "IAM")].iloc[0]
    assert sp["MAE"] == 0.0 and sp["ICC_agreement"] == pytest.approx(1.0)
