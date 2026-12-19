"""Unit tests for metrics/simulate_kappa_bootstrap.py.

Synthetic structures only; no result files, no expert grades, no model calls.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import simulate_kappa_bootstrap as sk  # noqa: E402  (metrics/ is not a package)

SMALL = sk.Structure(sizes=[3, 4, 3], maxima=[[5, 10, 2], [12, 12], [3, 7, 4, 6]])


def test_scores_are_integers_within_range():
    ds = sk.simulate_dataset(SMALL, rho=0.3, rng=np.random.default_rng(0))
    maxima = np.concatenate([np.tile(m, n) for n, m in zip(SMALL.sizes, SMALL.maxima)])
    for scores in (ds.pred, ds.truth):
        assert scores.dtype.kind == "i"
        assert (scores >= 0).all() and (scores <= maxima).all()
    assert len(ds.item) == len(ds.truth) == int(ds.lengths.sum())
    assert ds.item.max() + 1 == sum(len(m) for m in SMALL.maxima)
    assert [len(s) for s in ds.analysis.strata] == SMALL.sizes


def test_pair_positions_match_concatenated_ranges():
    ds = sk.simulate_dataset(SMALL, rho=0.3, rng=np.random.default_rng(1))
    idx = np.array([2, 0, 0, 7, 5, 5, 9])
    expected = np.concatenate([np.arange(ds.starts[i], ds.starts[i] + ds.lengths[i])
                               for i in idx])
    assert np.array_equal(sk.pair_positions(ds, idx), expected)


def test_totals_are_sums_of_criterion_scores():
    ds = sk.simulate_dataset(SMALL, rho=0.3, rng=np.random.default_rng(2))
    for e in range(len(ds.starts)):
        sl = slice(ds.starts[e], ds.starts[e] + ds.lengths[e])
        assert ds.model_totals[e] == ds.pred[sl].sum()
        assert ds.expert_totals[e] == ds.truth[sl].sum()


def test_perfect_agreement_gives_no_shift():
    ds = sk.simulate_dataset(SMALL, rho=1.0, rng=np.random.default_rng(3))
    out = sk.bootstrap_dataset(ds, n_resamples=200, rng=np.random.default_rng(4))
    assert out["kappa_estimate"] == 1.0
    assert abs(out["kappa_shift"]) < 1e-12
    assert out["mae_estimate"] == 0.0 and out["mae_shift"] == 0.0


def test_small_strata_shift_kappa_downwards():
    structure = sk.Structure(sizes=[3] * 6, maxima=[[5, 5, 5, 5]] * 6)
    row = sk.run_scenario(structure, rho=0.5, n_datasets=30, n_resamples=300,
                          rng=np.random.default_rng(5))
    assert row["kappa_shift_mean"] < -3 * row["kappa_shift_se"]


def test_rule_uses_three_standard_errors():
    met = pd.Series({"kappa_shift_mean": -0.010, "kappa_shift_se": 0.001,
                     "mae_shift_mean": 0.002, "mae_shift_se": 0.001})
    assert sk.rule_met(met)
    assert not sk.rule_met(met.replace(-0.010, -0.002))
    assert not sk.rule_met(met.replace(0.002, 0.004))


def test_corpus_structure_reads_counts_and_rubrics(tmp_path):
    pd.DataFrame({"term": ["26FS", "26FS", "25FS"],
                  "lab_label": ["GRC", "GRC", "IAM"]}).to_csv(tmp_path / "c.csv", index=False)
    rdir = tmp_path / "rubric"
    rdir.mkdir()
    for term, lab, mx in (("26FS", "GRC", [10.0, 50.0]), ("25FS", "IAM", [60.0])):
        (rdir / f"{term}_{lab}.json").write_text(json.dumps(
            {"term": term, "lab_label": lab,
             "criteria": [{"criterion_id": f"C0{i}", "max_points": m}
                          for i, m in enumerate(mx, 1)]}))
    s = sk.corpus_structure(str(tmp_path / "c.csv"), str(rdir))
    assert s.sizes == [1, 2]
    assert s.maxima == [[60], [10, 50]]


def test_scenarios_and_reference():
    assert len(sk.SCENARIOS) == 10
    assert sk.REFERENCE_SCENARIO in sk.SCENARIOS
    assert sk.scenario_parts("uniform_10_rho0.5") == ("uniform_10", 0.5)
