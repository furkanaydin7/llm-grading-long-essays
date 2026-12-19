"""Unit tests for metrics/criterion_differences.py (open item 118).

Synthetic result table and rubric files; no result files of the main runs,
no model calls.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import criterion_differences as cd  # noqa: E402  (metrics/ is not a package)

bs, st = cd.bs, cd.st
REPS = (1, 2)
LAB = {"g": ("26FS", "GRC"), "i": ("25FS", "IAM")}
# essay -> criterion -> score, per architecture; g5 is outside Set A.
SP = {"g1": {"C01": 2, "C02": 5}, "g2": {"C01": 1, "C02": 6}, "g3": {"C01": 2, "C02": 7},
      "g4": {"C01": 1, "C02": 8}, "g5": {"C01": 2, "C02": 0},
      "i1": {"C01": 3}, "i2": {"C01": 2}, "i3": {"C01": 4}}
CBC = {"g1": {"C01": 1, "C02": 7}, "g2": {"C01": 0, "C02": 6}, "g3": {"C01": 1, "C02": 6},
       "g4": {"C01": 0, "C02": 9}, "g5": {"C01": 0, "C02": 10},
       "i1": {"C01": 3}, "i2": {"C01": 2}, "i3": {"C01": 4}}
EXPERT = {"g1": {"C01": 2, "C02": 5}, "g2": {"C01": 1, "C02": 7}, "g3": {"C01": 1, "C02": 7},
          "g4": {"C01": 1, "C02": 9}, "g5": {"C01": 1, "C02": 5},
          "i1": {"C01": 3}, "i2": {"C01": 3}, "i3": {"C01": 4}}
MAX = {("26FS", "GRC", "C01"): 2, ("26FS", "GRC", "C02"): 10, ("25FS", "IAM", "C01"): 4}
BANDED = {("26FS", "GRC", "C01")}


def _results() -> pd.DataFrame:
    rows = []
    for cid, arch, scores in (("sp", "single_pass", SP),
                              ("cbc", "criterion_by_criterion", CBC),
                              ("ma", "multi_agent", SP)):
        for essay, crit in scores.items():
            term, lab = LAB[essay[0]]
            for rep in REPS:
                crit = dict(crit)
                if (cid, essay, rep) == ("cbc", "g1", 2):
                    crit["C02"] = 9          # repetitions differ for one pair
                ok = (cid, essay, rep) != ("ma", "g5", 2)
                rows.append({
                    "condition_id": cid, "model": "m", "architecture": arch,
                    "rag_enabled": False, "essay_id": essay, "term": term,
                    "lab_label": lab, "repetition": rep, "parse_ok": ok,
                    "total_score": sum(crit.values()) if ok else None,
                    **{f"crit_{k}": (v if ok else None) for k, v in crit.items()}})
    return pd.DataFrame(rows)


def _expert():
    crit = pd.DataFrame([{"essay_id": e, "criterion_id": c, "expert_score": s}
                         for e, cs in EXPERT.items() for c, s in cs.items()])
    return crit.groupby("essay_id")["expert_score"].sum().rename("expert_total"), crit


def _criteria(tmp_path) -> pd.DataFrame:
    for term, lab in LAB.values():
        rubric = {"term": term, "lab_label": lab, "criteria": [
            {"criterion_id": c, "max_points": mx,
             "level_descriptors": {"2": "full"} if (t, l, c) in BANDED else {}}
            for (t, l, c), mx in MAX.items() if (t, l) == (term, lab)]}
        (tmp_path / f"{term}_{lab}.json").write_text(json.dumps(rubric), encoding="utf-8")
    return cd.load_criteria(str(tmp_path))


def test_load_criteria_reads_maxima_and_level_descriptors(tmp_path):
    criteria = _criteria(tmp_path).set_index(cd.KEY)
    assert len(criteria) == 3
    assert criteria.loc[("26FS", "GRC", "C02"), "max_points"] == 10.0
    assert criteria["has_level_descriptors"].sum() == 1
    assert bool(criteria.loc[("26FS", "GRC", "C01"), "has_level_descriptors"])


def test_differences_are_normalised_and_averaged_over_set_a_and_repetitions(tmp_path):
    out = cd.per_criterion_differences(_results(), "m", _criteria(tmp_path),
                                       n_resamples=300).set_index(cd.KEY)
    assert len(out) == 3
    c01 = out.loc[("26FS", "GRC", "C01")]
    assert c01["n_submissions"] == 4                      # g5 is not in Set A
    assert c01["difference"] == pytest.approx(-0.5)       # -1 point of 2 everywhere
    assert c01["ci_low"] == pytest.approx(-0.5) and c01["ci_high"] == pytest.approx(-0.5)
    assert c01["interval_below_zero"] and not c01["interval_above_zero"]
    # C02: differences per essay (2+4)/2, 0, -1, +1 points of 10.
    c02 = out.loc[("26FS", "GRC", "C02")]
    assert c02["difference"] == pytest.approx((3 + 0 - 1 + 1) / 4 / 10)
    assert c02["ci_low"] <= c02["difference"] <= c02["ci_high"]
    assert c02["ci_low"] < 0 < c02["ci_high"]
    iam = out.loc[("25FS", "IAM", "C01")]
    assert iam["n_submissions"] == 3 and iam["difference"] == 0.0
    assert not iam["interval_below_zero"] and not iam["interval_above_zero"]


def test_summary_counts_intervals_below_and_above_zero(tmp_path):
    diff = cd.per_criterion_differences(_results(), "m", _criteria(tmp_path), n_resamples=300)
    s = cd.summarise_differences(diff).iloc[0]
    assert s["n_criteria"] == 3
    assert s["n_interval_below_zero"] == 1 and s["n_interval_above_zero"] == 0
    assert s["n_interval_includes_zero"] == 2
    assert s["min"] == pytest.approx(-0.5) and s["median"] == pytest.approx(0.0)


def test_strata_equal_those_of_the_set_a_analysis():
    results = _results()
    totals, crit = _expert()
    essays = sorted(cd.sets.set_a(results, "m")[1])
    analysis = bs.prepare(results, ["sp", "cbc", "ma"], essays, totals, crit)
    mine = cd._strata(results, essays)
    assert len(mine) == len(analysis.strata)
    for a, b in zip(mine, analysis.strata):
        assert np.array_equal(a, b)


def test_missing_rubric_entry_raises(tmp_path):
    criteria = _criteria(tmp_path)
    with pytest.raises(KeyError, match="rubric entry"):
        cd.per_criterion_differences(_results(), "m", criteria.iloc[1:], n_resamples=0)


def _direct_kappa(scores, keys):
    """Pooled kappa of one architecture on Set A, computed without bootstrap.py."""
    essays = ["g1", "g2", "g3", "g4", "i1", "i2", "i3"]
    pred, truth, item = [], [], []
    for e in essays:
        for c in scores[e]:
            key = (*LAB[e[0]], c)
            if key in keys:
                pred.append(scores[e][c])
                truth.append(EXPERT[e][c])
                item.append(sorted(keys).index(key))
    return st.pooled_kappa(np.array(pred), np.array(truth), np.array(item))


def test_level_descriptor_agreement_matches_a_direct_computation(tmp_path):
    totals, crit = _expert()
    out = cd.level_descriptor_agreement(_results(), "m", totals, crit, _criteria(tmp_path),
                                        n_resamples=200)
    assert len(out) == 6                                   # three conditions, two groups
    assert set(out["n_essays"]) == {7}
    sp = out[out["condition_id"] == "sp"].set_index("group")
    unbanded = set(MAX) - BANDED
    assert sp.loc["with_level_descriptors", "n_criteria"] == 1
    assert sp.loc["with_level_descriptors", "n_pairs"] == 4
    assert sp.loc["without_level_descriptors", "n_criteria"] == 2
    assert sp.loc["without_level_descriptors", "n_pairs"] == 7
    assert sp.loc["with_level_descriptors", "CohensKappa_criteria"] == pytest.approx(
        _direct_kappa(SP, BANDED))
    assert sp.loc["without_level_descriptors", "CohensKappa_criteria"] == pytest.approx(
        _direct_kappa(SP, unbanded))
    ok = out.dropna(subset=["ci_low"])
    assert (ok["ci_low"] <= ok["ci_high"]).all()
    assert (out["n_undefined"] >= 0).all()
