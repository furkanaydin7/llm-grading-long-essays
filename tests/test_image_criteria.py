"""Unit tests for metrics/image_criteria.py (open item 15).

Synthetic result table and rubric files; no result files of the main runs,
no model calls."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import image_criteria as ic  # noqa: E402  (metrics/ is not a package)

LABS = {"iot": ("25FS", "IoT Security"), "ir": ("26FS", "Incident Response"),
        "grc": ("26FS", "GRC")}
RUBRICS = {"iot": [("C01", 5, True), ("C02", 10, False)],
           "ir": [("C01", 4, True), ("C02", 6, False)],
           "grc": [("C01", 6, False)]}
EXPERT = {"iot1": {"C01": 5, "C02": 8}, "iot2": {"C01": 3, "C02": 6},
          "ir1": {"C01": 4, "C02": 6}, "ir2": {"C01": 2, "C02": 3}, "grc1": {"C01": 4}}
# single-pass scores per repetition; the other architectures equal the expert.
SP = {"iot1": [{"C01": 3, "C02": 8}, {"C01": 3, "C02": 8}],
      "iot2": [{"C01": 3, "C02": 6}, {"C01": 1, "C02": 6}],
      "ir1": [{"C01": 0, "C02": 6}, {"C01": 0, "C02": 6}],
      "ir2": [{"C01": 2, "C02": 0}, {"C01": 2, "C02": 0}],
      "grc1": [{"C01": 0}, {"C01": 0}]}
ARCHS = ("single_pass", "criterion_by_criterion", "multi_agent")


def _rubrics(tmp_path):
    for lab, crits in RUBRICS.items():
        term, label = LABS[lab]
        rubric = {"term": term, "lab_label": label, "criteria": [
            {"criterion_id": c, "max_points": m, "requires_image_analysis": f}
            for c, m, f in crits]}
        (tmp_path / f"{lab}.json").write_text(json.dumps(rubric), encoding="utf-8")
    return ic.load_criteria(str(tmp_path))


def _results(invalid=()):
    rows = []
    for arch in ARCHS:
        for essay, expert in EXPERT.items():
            term, label = LABS[essay.rstrip("0123456789")]
            for rep in (1, 2):
                scores = SP[essay][rep - 1] if arch == "single_pass" else expert
                ok = (arch, essay, rep) not in invalid
                rows.append({"condition_id": f"{arch}_m", "model": "m", "architecture": arch,
                             "rag_enabled": False, "essay_id": essay, "term": term,
                             "lab_label": label, "repetition": rep,
                             "total_score": sum(scores.values()) if ok else None,
                             "parse_ok": ok,
                             **{f"crit_{c}": (s if ok else None) for c, s in scores.items()}})
    return pd.DataFrame(rows)


def _expert():
    return pd.DataFrame([{"essay_id": e, "criterion_id": c, "expert_score": s}
                         for e, crits in EXPERT.items() for c, s in crits.items()])


def _row(table, arch, group):
    return table[(table["architecture"] == arch) & (table["group"] == group)].iloc[0]


def test_load_criteria_keeps_only_rubrics_with_image_criteria(tmp_path):
    criteria = _rubrics(tmp_path)
    assert set(criteria["lab_label"]) == {"IoT Security", "Incident Response"}
    assert int(criteria["image"].sum()) == 2


def test_deviation_matches_hand_computation(tmp_path):
    table = ic.deviation(_results(), "m", _rubrics(tmp_path), _expert(), n_resamples=20)
    # image: 0.4, (0 + 0.4) / 2, 1.0, 0 -> 0.4; rest: 0, 0, 0, 0.5 -> 0.125
    assert _row(table, "single_pass", "image")["estimate"] == pytest.approx(0.4)
    assert _row(table, "single_pass", "rest")["estimate"] == pytest.approx(0.125)
    assert _row(table, "single_pass", "image_minus_rest")["estimate"] == pytest.approx(0.275)
    assert _row(table, "multi_agent", "image")["estimate"] == pytest.approx(0.0)
    sp = _row(table, "single_pass", "image")
    assert (sp["n_submissions"], sp["n_pairs_image"], sp["n_pairs_rest"]) == (4, 4, 4)
    assert sp["ci_low"] <= sp["estimate"] <= sp["ci_high"]


def test_submission_outside_set_a_is_dropped(tmp_path):
    results = _results(invalid={("multi_agent", "iot2", 2)})
    table = ic.deviation(results, "m", _rubrics(tmp_path), _expert(), n_resamples=0)
    assert _row(table, "single_pass", "image")["estimate"] == pytest.approx(1.4 / 3)
    assert _row(table, "single_pass", "rest")["estimate"] == pytest.approx(0.5 / 3)
    assert _row(table, "single_pass", "image")["n_submissions"] == 3


def test_missing_expert_score_raises(tmp_path):
    expert = _expert()
    expert = expert[~((expert["essay_id"] == "ir1") & (expert["criterion_id"] == "C02"))]
    with pytest.raises(KeyError):
        ic.deviation(_results(), "m", _rubrics(tmp_path), expert, n_resamples=0)
