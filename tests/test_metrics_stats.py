"""Unit tests for metrics/stats.py against scikit-learn and pingouin.

Synthetic data only; no result files.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "stats", Path(__file__).parents[1] / "metrics" / "stats.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)

rng = np.random.default_rng(0)


def test_integer_check_accepts_whole_floats_and_rejects_fractions():
    assert st.as_integer_scores([1.0, 2.0]).dtype == np.int64
    with pytest.raises(ValueError):
        st.as_integer_scores([1.0, 2.5])
    with pytest.raises(ValueError):
        st.as_integer_scores([1.0, np.nan])


@pytest.mark.parametrize("trial", range(5))
def test_qwk_matches_sklearn(trial):
    from sklearn.metrics import cohen_kappa_score
    truth = rng.integers(25, 61, size=40)
    pred = np.clip(truth + rng.integers(-6, 7, size=40), 0, 60)
    # Labels must span the value range: without them scikit-learn weights
    # by the rank of the observed values instead of the points.
    labels = list(range(int(min(truth.min(), pred.min())), int(max(truth.max(), pred.max())) + 1))
    expected = cohen_kappa_score(truth, pred, weights="quadratic", labels=labels)
    assert st.quadratic_weighted_kappa(pred, truth) == pytest.approx(expected)


def test_pooled_kappa_with_one_item_is_cohens_kappa():
    from sklearn.metrics import cohen_kappa_score
    truth = rng.integers(0, 6, size=50)
    pred = np.where(rng.random(50) < 0.6, truth, rng.integers(0, 6, size=50))
    item = np.zeros(50, dtype=np.int64)
    assert st.pooled_kappa(pred, truth, item) == pytest.approx(cohen_kappa_score(truth, pred))


def test_pooled_kappa_equal_items_is_mean_po_mean_pe():
    """With equal pairs per item: (mean p_o - mean p_e) / (1 - mean p_e)."""
    n, items = 20, 4
    truth = rng.integers(0, 5, size=n * items)
    pred = np.where(rng.random(n * items) < 0.5, truth, rng.integers(0, 5, size=n * items))
    item = np.repeat(np.arange(items), n)
    po, pe = [], []
    for i in range(items):
        t, p = truth[item == i], pred[item == i]
        po.append(np.mean(t == p))
        pe.append(sum(np.mean(t == k) * np.mean(p == k) for k in range(5)))
    expected = (np.mean(po) - np.mean(pe)) / (1 - np.mean(pe))
    assert st.pooled_kappa(pred, truth, item) == pytest.approx(expected)


def test_pooled_kappa_defined_when_one_item_has_a_single_category():
    """An item where both raters always give full points has p_e,i = 1.

    Cohen's Kappa of that item alone is undefined; the pooled kappa stays
    defined, which is why it was chosen (open item 251).
    """
    truth = np.array([4, 4, 4, 4, 0, 1, 2, 3])
    pred = np.array([4, 4, 4, 4, 0, 1, 3, 3])
    item = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    value = st.pooled_kappa(pred, truth, item)
    assert np.isfinite(value)
    # p_o = 7/8; p_e = (4 * 1 + 4 * (1/16 + 1/16 + 0 + 2/16)) / 8 = 0.625
    assert value == pytest.approx((7 / 8 - 0.625) / (1 - 0.625))


def test_pooled_kappa_uses_chance_agreement_within_items():
    """Scores of different scales must not share one chance distribution."""
    truth = np.array([0, 1, 0, 1, 30, 40, 30, 40])
    pred = truth.copy()
    item = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert st.pooled_kappa(pred, truth, item) == pytest.approx(1.0)


@pytest.mark.parametrize("k", [2, 5])
def test_icc_a1_matches_pingouin_icc2(k):
    """pingouin labels the variant ICC2 or ICC(A,1) depending on version."""
    import pingouin as pg
    target = rng.normal(48, 6, size=30)
    matrix = np.rint(target[:, None] + rng.normal(0, 2, size=(30, k)) + np.arange(k)).astype(int)
    long = pd.DataFrame([(i, j, matrix[i, j]) for i in range(30) for j in range(k)],
                        columns=["t", "r", "y"])
    table = pg.intraclass_corr(data=long, targets="t", raters="r", ratings="y")
    expected = table.loc[table["Type"].isin(["ICC2", "ICC(A,1)"]), "ICC"].iloc[0]
    assert st.icc_a1(matrix) == pytest.approx(expected)


def test_icc_a1_penalises_a_constant_shift():
    truth = rng.integers(25, 61, size=30)
    shifted = st.icc_a1(np.column_stack([truth, truth + 6]))
    assert st.icc_a1(np.column_stack([truth, truth])) == pytest.approx(1.0)
    assert shifted < 0.9


def test_mae():
    assert st.mae(np.array([1, 5]), np.array([2, 2])) == 2.0
