"""Agreement and reliability statistics on plain numpy arrays.

Used for the point estimates and inside the bootstrap (decision log,
2026-10-28), where the same statistic is computed many thousand times, so
every function works on integer numpy arrays without pandas or library
calls. ``tests/test_metrics_stats.py`` checks each function against
scikit-learn or pingouin.

STRICT LAYER SEPARATION: no import from the grading code.
"""
from __future__ import annotations

import numpy as np


def as_integer_scores(values) -> np.ndarray:
    """Return ``values`` as an integer array, or raise if any is fractional.

    Replaces the former rounding policy ``to_ordinal``. Model scores must be
    integers (prompt design decisions, score granularity, 2026-09-19), a
    fractional score is a parse failure, all expert criterion scores are
    integers, and P6 aggregates the multi-agent verdicts by majority vote,
    which keeps them integer. A fractional value reaching this function is
    therefore a defect, not a case for rounding.
    """
    arr = np.asarray(values, dtype=float)
    if np.isnan(arr).any():
        raise ValueError("score array contains missing values")
    if not np.array_equal(arr, np.rint(arr)):
        raise ValueError("score array contains non-integer values")
    return arr.astype(np.int64)


def mae(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - truth)))


def quadratic_weighted_kappa(pred: np.ndarray, truth: np.ndarray) -> float:
    """Quadratically weighted kappa of two integer score vectors.

    kappa = 1 - sum(W * O) / sum(W * E), with O the observed and E the
    chance-expected joint distribution and W_ij = (i - j)^2. Categories
    without observations add nothing to either sum, so the value does not
    depend on the label range.
    """
    lo = int(min(pred.min(), truth.min()))
    size = int(max(pred.max(), truth.max())) - lo + 1
    a, b = truth - lo, pred - lo
    n = len(a)
    observed = np.bincount(a * size + b, minlength=size * size).reshape(size, size) / n
    expected = np.outer(np.bincount(a, minlength=size), np.bincount(b, minlength=size)) / (n * n)
    cats = np.arange(size)
    weights = (cats[:, None] - cats[None, :]) ** 2
    denom = float((weights * expected).sum())
    if denom == 0.0:
        return float("nan")
    return 1.0 - float((weights * observed).sum()) / denom


def pooled_kappa(pred: np.ndarray, truth: np.ndarray, item: np.ndarray) -> float:
    """Unweighted Cohen's Kappa pooled over items (criteria).

    Observed and chance agreement are computed within each item and then
    pooled over all pairs before the kappa ratio is formed:

        p_o = (number of exact matches) / N
        p_e = sum_i n_i * p_e,i / N,   p_e,i = sum_k p_pred,ik * p_truth,ik
        kappa = (p_o - p_e) / (1 - p_e)

    so the chance agreement of each criterion uses only that criterion's own
    score distribution. Each (submission, criterion) pair has the same
    weight. With equal numbers of pairs per item this is the pooled kappa of
    De Vries et al. (2008, candidate source, open item 251); with one item
    it is Cohen's Kappa. ``item`` holds a non-negative integer per pair.
    """
    n = len(pred)
    size = int(max(pred.max(), truth.max())) + 1
    if min(pred.min(), truth.min()) < 0:
        raise ValueError("criterion scores must be non-negative")
    n_items = int(item.max()) + 1
    cnt_p = np.bincount(item * size + pred, minlength=n_items * size).reshape(n_items, size)
    cnt_t = np.bincount(item * size + truth, minlength=n_items * size).reshape(n_items, size)
    n_i = cnt_t.sum(axis=1)
    used = n_i > 0
    pe_i = (cnt_p[used] * cnt_t[used]).sum(axis=1) / (n_i[used] ** 2)
    p_e = float((n_i[used] * pe_i).sum() / n)
    p_o = float(np.mean(pred == truth))
    if p_e == 1.0:
        return float("nan")
    return (p_o - p_e) / (1.0 - p_e)


def icc_a1(matrix: np.ndarray) -> float:
    """ICC(A,1): two-way model, absolute agreement, single rater.

    ``matrix`` has one row per target (submission) and one column per rater
    (McGraw & Wong, 1996). Identical to pingouin's ICC2. Used between the
    repetitions of a condition (P5) and between expert and one repetition
    (open item 250).
    """
    x = np.asarray(matrix, dtype=float)
    n, k = x.shape
    grand = x.mean()
    row = x.mean(axis=1)
    col = x.mean(axis=0)
    msr = k * ((row - grand) ** 2).sum() / (n - 1)
    msc = n * ((col - grand) ** 2).sum() / (k - 1)
    resid = x - row[:, None] - col[None, :] + grand
    mse = (resid ** 2).sum() / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    if denom == 0.0:
        return float("nan")
    return float((msr - mse) / denom)
