"""Unit tests for the stratified paired bootstrap (metrics/bootstrap.py).

Synthetic result table; no result files, no model calls.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import bootstrap as bs  # noqa: E402  (metrics/ is not a package)

st = bs.st

rng = np.random.default_rng(1)
STRATA = {"GRC": 6, "IAM": 3, "Application Security": 5}
CRITERIA = {"GRC": [10, 20, 30], "IAM": [40, 20], "Application Security": [15, 15, 30]}


def _expert():
    essays, crit = [], []
    for lab, n in STRATA.items():
        for i in range(n):
            e = f"{lab[:3]}-{i}"
            essays.append((e, lab))
            for j, mx in enumerate(CRITERIA[lab], start=1):
                crit.append({"essay_id": e, "criterion_id": f"C0{j}",
                             "expert_score": int(rng.integers(mx // 2, mx + 1))})
    crit = pd.DataFrame(crit)
    totals = crit.groupby("essay_id")["expert_score"].sum().rename("expert_total")
    return essays, totals, crit


ESSAYS, TOTALS, CRIT = _expert()


def _results(noise: dict[str, int], reps=(1, 2, 3)):
    """One row per (condition, essay, repetition); noise = max deviation per condition."""
    rows = []
    for cid, dev in noise.items():
        for e, lab in ESSAYS:
            for r in reps:
                row = {"condition_id": cid, "model": "m", "architecture": cid,
                       "rag_enabled": False, "essay_id": e, "term": "25FS",
                       "lab_label": lab, "repetition": r, "parse_ok": True}
                total = 0
                for c in CRIT[CRIT["essay_id"] == e].itertuples():
                    s = int(c.expert_score + (rng.integers(-dev, dev + 1) if dev else 0))
                    s = max(s, 0)
                    row[f"crit_{c.criterion_id}"] = s
                    total += s
                row["total_score"] = total
                rows.append(row)
    return pd.DataFrame(rows)


def test_perfect_agreement_gives_degenerate_intervals():
    res = _results({"a": 0})
    an = bs.prepare(res, ["a"], [e for e, _ in ESSAYS], TOTALS, CRIT)
    stats_df, _ = bs.run(an, n_resamples=50)
    by = stats_df.set_index("statistic")
    for s in ("QWK", "ICC_agreement", "CohensKappa_criteria", "ICC_intra_rater"):
        assert by.loc[s, "estimate"] == pytest.approx(1.0)
        assert by.loc[s, "ci_low"] == pytest.approx(1.0)
    assert by.loc["MAE", "ci_high"] == 0.0


def test_resample_keeps_stratum_sizes_and_strata():
    an = bs.prepare(_results({"a": 1}), ["a"], [e for e, _ in ESSAYS], TOTALS, CRIT)
    idx = bs.resample_indices(an, np.random.default_rng(5))
    labs = {e: lab for e, lab in ESSAYS}
    drawn = pd.Series([labs[an.essays[i]] for i in idx]).value_counts().to_dict()
    assert drawn == STRATA


def test_identical_conditions_have_zero_difference_in_every_resample():
    """Pairing: both conditions see the same draw."""
    res = _results({"a": 2})
    twin = res.copy()
    twin["condition_id"] = "b"
    an = bs.prepare(pd.concat([res, twin]), ["a", "b"], [e for e, _ in ESSAYS], TOTALS, CRIT)
    _, diff = bs.run(an, comparisons=[("a", "b")], n_resamples=100)
    assert (diff["estimate"] == 0).all()
    assert (diff["ci_low"] == 0).all() and (diff["ci_high"] == 0).all()
    assert not diff["excludes_zero"].any()


def test_same_seed_same_intervals():
    an = bs.prepare(_results({"a": 3}), ["a"], [e for e, _ in ESSAYS], TOTALS, CRIT)
    first, _ = bs.run(an, n_resamples=40, seed=42)
    second, _ = bs.run(an, n_resamples=40, seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_duplicates_count_as_distinct_targets():
    an = bs.prepare(_results({"a": 3}), ["a"], [e for e, _ in ESSAYS], TOTALS, CRIT)
    idx = np.array([0, 0, 1, 2, 2, 2, 3])
    got = bs.statistics(an, idx)["a"]
    tot = an.conditions["a"].totals[idx]
    assert got["ICC_intra_rater"] == pytest.approx(st.icc_a1(tot))
    truth = an.expert_totals[idx]
    expected = np.mean([st.icc_a1(np.column_stack([truth, tot[:, r]])) for r in range(3)])
    assert got["ICC_agreement"] == pytest.approx(expected)


def test_agreement_is_the_mean_over_repetitions():
    an = bs.prepare(_results({"a": 3}), ["a"], [e for e, _ in ESSAYS], TOTALS, CRIT)
    idx = np.arange(len(an.essays))
    c = an.conditions["a"]
    per_rep = [st.mae(c.totals[:, r], an.expert_totals) for r in range(3)]
    assert bs.statistics(an, idx)["a"]["MAE"] == pytest.approx(np.mean(per_rep))


def test_criterion_ids_are_distinct_items_per_rubric():
    """C01 of GRC and C01 of IAM are different criteria."""
    an = bs.prepare(_results({"a": 1}), ["a"], [e for e, _ in ESSAYS], TOTALS, CRIT)
    assert an.conditions["a"].crit_item.max() + 1 == sum(len(v) for v in CRITERIA.values())


def test_incomplete_repetitions_raise():
    res = _results({"a": 1})
    res = res.drop(res.index[0])
    with pytest.raises(ValueError):
        bs.prepare(res, ["a"], [e for e, _ in ESSAYS], TOTALS, CRIT)


# --- Split by criterion type (open item 189) --------------------------------

# C01 of every lab receives retrieval in this synthetic set-up.
RETRIEVAL = {("25FS", lab, "C01") for lab in STRATA}


def _split_analysis(res, conds, split):
    return bs.prepare(res, conds, [e for e, _ in ESSAYS], TOTALS, CRIT,
                      retrieval_criteria=RETRIEVAL, split_conditions=frozenset(split))


def test_split_statistics_only_for_split_conditions():
    res = pd.concat([_results({"a": 2}), _results({"b": 2})])
    an = _split_analysis(res, ["a", "b"], ["a"])
    got = bs.statistics(an, np.arange(len(an.essays)))
    assert set(bs.SPLIT_STATISTICS) <= set(got["a"])
    assert not set(bs.SPLIT_STATISTICS) & set(got["b"])


def test_split_statistics_match_a_manual_computation():
    res = _results({"a": 3})
    an = _split_analysis(res, ["a"], ["a"])
    idx = np.array([0, 0, 4, 7, 9])  # with a duplicate
    got = bs.statistics(an, idx)["a"]
    c = an.conditions["a"]
    kappas, maes = [], []
    for r in range(3):
        k_rows, m_model, m_truth = [], [], []
        for i in idx:
            rows = c.pair_ranges[i][c.crit_retrieval[c.pair_ranges[i]]]
            k_rows.extend(rows)
            m_model.append(c.crit_pred[rows, r].sum())
            m_truth.append(c.crit_truth[rows].sum())
        k_rows = np.array(k_rows)
        kappas.append(st.pooled_kappa(c.crit_pred[k_rows, r], c.crit_truth[k_rows],
                                      c.crit_item[k_rows]))
        maes.append(st.mae(np.array(m_model), np.array(m_truth)))
    assert got["CohensKappa_criteria_retrieval"] == pytest.approx(np.mean(kappas))
    assert got["MAE_partial_retrieval"] == pytest.approx(np.mean(maes))


def test_group_difference_of_kappa_differences():
    """RAG perfect on the retrieval criteria, equal to the baseline elsewhere."""
    base = _results({"base": 3})
    rag = base.copy()
    rag["condition_id"] = "rag"
    for crit in ("C01",):
        exp = CRIT[CRIT["criterion_id"] == crit].set_index("essay_id")["expert_score"]
        rag[f"crit_{crit}"] = rag["essay_id"].map(exp)
    crit_cols = [c for c in rag.columns if c.startswith("crit_")]
    rag["total_score"] = rag[crit_cols].sum(axis=1, min_count=1).astype(int)
    an = _split_analysis(pd.concat([base, rag]), ["base", "rag"], ["base", "rag"])
    _, diff = bs.run(an, comparisons=[("rag", "base")], n_resamples=50)
    d = diff.set_index("statistic")
    assert d.loc["CohensKappa_criteria_no_retrieval", "estimate"] == pytest.approx(0.0)
    assert d.loc["CohensKappa_criteria_no_retrieval", "ci_high"] == pytest.approx(0.0)
    gap = d.loc[bs.KAPPA_GROUP_DIFFERENCE, "estimate"]
    assert gap == pytest.approx(d.loc["CohensKappa_criteria_retrieval", "estimate"])
    assert gap > 0


def test_split_with_an_empty_group_raises():
    everything = {("25FS", lab, f"C0{j}") for lab in STRATA for j in range(1, 4)}
    with pytest.raises(ValueError):
        bs.prepare(_results({"a": 1}), ["a"], [e for e, _ in ESSAYS], TOTALS, CRIT,
                   retrieval_criteria=everything, split_conditions=frozenset({"a"}))


def test_retrieval_shares_of_the_rag_rubrics():
    """Points with retrieval as recorded in the decision log entry of 2026-10-25."""
    import compute_metrics as cm
    root = Path(__file__).parents[1]
    _, share = cm.load_retrieval_criteria(str(root / "docs" / "rag_criteria.yaml"),
                                          str(root / "rubric"))
    points = share.set_index("rubric_id")["points_retrieval"].to_dict()
    assert points == {"25FS_grc": 50.0, "26FS_grc": 20.0,
                      "25FS_application-security": 18.0,
                      "26FS_application-security": 47.0}


def test_bootstrap_mean_is_reported_and_lies_within_the_draws():
    """Open item 324: the mean of the defined resamples is reported."""
    res = _results({"a": 2, "b": 3})
    an = bs.prepare(res, ["a", "b"], [e for e, _ in ESSAYS], TOTALS, CRIT)
    stats_df, diff_df = bs.run(an, comparisons=[("a", "b")], n_resamples=200)
    assert stats_df["bootstrap_mean"].notna().all()
    assert (stats_df["ci_low"] <= stats_df["bootstrap_mean"]).all()
    assert (stats_df["bootstrap_mean"] <= stats_df["ci_high"]).all()
    assert "bootstrap_mean" in diff_df.columns
