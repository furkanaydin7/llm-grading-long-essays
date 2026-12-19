"""Stratified paired bootstrap over submissions (decision log, 2026-10-28).

One *analysis* is a fixed set of submissions together with the conditions
evaluated on it (for example Set A of one model with its three baseline
conditions). ``prepare`` turns the result table into arrays once;
``statistics`` computes every statistic for every condition on one
selection of submissions; ``run`` repeats this on the full sample and on
``n_resamples`` stratified resamples and returns percentile intervals for
the statistics and for the requested differences between conditions.

Procedure, as fixed in the decision log entry of 2026-10-28:
- Submissions are drawn with replacement within each combination of term
  and lab, keeping the number of submissions per combination.
- A drawn submission enters with all its conditions and repetitions, so the
  pairing between conditions and the dependence between repetitions are
  preserved. All conditions of an analysis use the same draw.
- A submission drawn twice counts as two targets in the ICC and as two sets
  of criterion pairs in Cohen's Kappa (rows are indexed by draw, not by
  submission identifier).
- Agreement with the expert is computed per repetition and averaged over
  the repetitions, in the full sample and in every resample.
- 95 % percentile intervals, 10,000 resamples, seed 42 (base seed of
  ``configs/main.yaml``). Each analysis starts its own generator from the
  seed, so its intervals do not depend on the order of the analyses.

Split by criterion type (open item 189, decision log 2026-11-08): for the
conditions named in ``split_conditions`` (criterion-by-criterion and
multi-agent on Set B), the pooled Cohen's Kappa and the MAE of the partial
total (sum of the criterion scores of one group) are also computed
separately for the criteria with and without retrieval under D6b. For each
comparison of two such conditions, the difference between the two groups
in the kappa difference is reported as well. The partial totals have
different maxima per rubric, so ICC and QWK stay on the total score.

STRICT LAYER SEPARATION: reads only the result table built from
``results/`` and the expert grades; no import from the grading code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    import stats as st
except ImportError:  # imported as part of a package
    from metrics import stats as st

N_RESAMPLES = 10_000
SEED = 42
STATISTICS = ("MAE", "QWK", "ICC_agreement", "CohensKappa_criteria", "ICC_intra_rater")
SPLIT_STATISTICS = ("CohensKappa_criteria_retrieval", "CohensKappa_criteria_no_retrieval",
                    "MAE_partial_retrieval", "MAE_partial_no_retrieval")
KAPPA_GROUP_DIFFERENCE = "CohensKappa_criteria_retrieval_minus_no_retrieval"


@dataclass
class ConditionArrays:
    totals: np.ndarray        # (n_essays, n_reps) model total scores
    crit_pred: np.ndarray     # (n_pairs, n_reps) model criterion scores
    crit_truth: np.ndarray    # (n_pairs,) expert criterion scores
    crit_item: np.ndarray     # (n_pairs,) criterion code, unique per rubric
    pair_ranges: list         # per essay: positions of its pairs
    crit_retrieval: np.ndarray | None = None  # (n_pairs,) bool, only if split


@dataclass
class Analysis:
    essays: list[str]
    strata: list[np.ndarray]  # essay positions per (term, lab)
    expert_totals: np.ndarray
    conditions: dict[str, ConditionArrays] = field(default_factory=dict)


def prepare(results: pd.DataFrame, condition_ids, essays, expert_totals: pd.Series,
            expert_criteria: pd.DataFrame, retrieval_criteria=frozenset(),
            split_conditions=frozenset()) -> Analysis:
    """Build the arrays of one analysis.

    ``results`` is the long table of ``compute_metrics.load_results``;
    ``expert_criteria`` has the columns ``essay_id``, ``criterion_id`` and
    ``expert_score``. Every essay must have a parsed result in every
    repetition of every condition (Sets A and B guarantee this); otherwise
    a ValueError is raised rather than a silent drop. ``retrieval_criteria`` holds (term, lab_label,
    criterion_id) of the criteria that receive retrieval; it is used only
    for the conditions in ``split_conditions``.
    """
    essays = sorted(essays)
    pos = {e: i for i, e in enumerate(essays)}
    meta = (results[results["essay_id"].isin(essays)]
            .drop_duplicates("essay_id").set_index("essay_id"))
    stratum = meta.loc[essays, "term"].astype(str) + " | " + meta.loc[essays, "lab_label"]
    strata = [np.array([pos[e] for e in grp.index]) for _, grp in stratum.groupby(stratum)]
    truth_tot = st.as_integer_scores(expert_totals.reindex(essays).to_numpy())

    analysis = Analysis(essays=essays, strata=strata, expert_totals=truth_tot)
    crit_cols = [c for c in results.columns if c.startswith("crit_")]
    for cid in condition_ids:
        rows = results[(results["condition_id"] == cid) & results["parse_ok"]
                       & results["essay_id"].isin(essays)]
        reps = sorted(results.loc[results["condition_id"] == cid, "repetition"].unique())
        totals = rows.pivot(index="essay_id", columns="repetition", values="total_score")
        totals = totals.reindex(index=essays, columns=reps)
        if totals.isna().any().any():
            raise ValueError(f"{cid}: incomplete repetitions for some essays of the analysis")

        long = rows.melt(id_vars=["essay_id", "term", "lab_label", "repetition"],
                         value_vars=crit_cols, var_name="criterion_id", value_name="score")
        long = long.dropna(subset=["score"])
        long["criterion_id"] = long["criterion_id"].str.removeprefix("crit_")
        pred = long.pivot_table(index=["essay_id", "term", "lab_label", "criterion_id"],
                                columns="repetition", values="score", aggfunc="first")
        pred = pred.reindex(columns=reps).reset_index()
        pred = pred.merge(expert_criteria, on=["essay_id", "criterion_id"], how="inner")
        if pred[reps].isna().any().any():
            raise ValueError(f"{cid}: a criterion score is missing in some repetition")
        pred["pos"] = pred["essay_id"].map(pos)
        pred = pred.sort_values(["pos", "criterion_id"]).reset_index(drop=True)
        item_key = pred["term"].astype(str) + "|" + pred["lab_label"] + "|" + pred["criterion_id"]
        item = pd.factorize(item_key)[0]
        ranges = [np.flatnonzero(pred["pos"].to_numpy() == i) for i in range(len(essays))]

        analysis.conditions[cid] = ConditionArrays(
            totals=st.as_integer_scores(totals.to_numpy()),
            crit_pred=st.as_integer_scores(pred[reps].to_numpy()),
            crit_truth=st.as_integer_scores(pred["expert_score"].to_numpy()),
            crit_item=item.astype(np.int64),
            pair_ranges=ranges,
        )
        if cid in split_conditions:
            keys = zip(pred["term"].astype(str), pred["lab_label"], pred["criterion_id"])
            flags = np.array([k in retrieval_criteria for k in keys], dtype=bool)
            if flags.all() or not flags.any():
                raise ValueError(f"{cid}: criterion split leaves one group empty")
            analysis.conditions[cid].crit_retrieval = flags
    return analysis


def statistics(analysis: Analysis, idx: np.ndarray) -> dict[str, dict[str, float]]:
    """All statistics of every condition on the essays at positions ``idx``."""
    truth = analysis.expert_totals[idx]
    out: dict[str, dict[str, float]] = {}
    for cid, c in analysis.conditions.items():
        tot = c.totals[idx]
        pidx = np.concatenate([c.pair_ranges[i] for i in idx])
        ctruth, citem = c.crit_truth[pidx], c.crit_item[pidx]
        per_rep = {"MAE": [], "QWK": [], "ICC_agreement": [], "CohensKappa_criteria": []}
        for r in range(tot.shape[1]):
            pred = tot[:, r]
            per_rep["MAE"].append(st.mae(pred, truth))
            per_rep["QWK"].append(st.quadratic_weighted_kappa(pred, truth))
            per_rep["ICC_agreement"].append(st.icc_a1(np.column_stack([truth, pred])))
            per_rep["CohensKappa_criteria"].append(
                st.pooled_kappa(c.crit_pred[pidx, r], ctruth, citem))
        values = {k: float(np.mean(v)) for k, v in per_rep.items()}
        values["ICC_intra_rater"] = st.icc_a1(tot) if tot.shape[1] > 1 else float("nan")
        if c.crit_retrieval is not None:
            values.update(_split_statistics(c, idx, pidx, truth_len=len(idx)))
        out[cid] = values
    return out


def _split_statistics(c: ConditionArrays, idx, pidx, truth_len) -> dict[str, float]:
    """Kappa and partial-total MAE for the criteria with and without retrieval."""
    draw = np.concatenate([np.full(len(c.pair_ranges[i]), j) for j, i in enumerate(idx)])
    flags = c.crit_retrieval[pidx]
    truth, item = c.crit_truth[pidx], c.crit_item[pidx]
    out = {}
    for name, mask in (("retrieval", flags), ("no_retrieval", ~flags)):
        kappas, maes = [], []
        expert_part = np.bincount(draw[mask], weights=truth[mask], minlength=truth_len)
        for r in range(c.crit_pred.shape[1]):
            pred = c.crit_pred[pidx, r]
            kappas.append(st.pooled_kappa(pred[mask], truth[mask], item[mask]))
            model_part = np.bincount(draw[mask], weights=pred[mask], minlength=truth_len)
            maes.append(st.mae(model_part, expert_part))
        out[f"CohensKappa_criteria_{name}"] = float(np.mean(kappas))
        out[f"MAE_partial_{name}"] = float(np.mean(maes))
    return out


def resample_indices(analysis: Analysis, rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([rng.choice(s, size=len(s), replace=True) for s in analysis.strata])


def run(analysis: Analysis, comparisons=(), n_resamples: int = N_RESAMPLES,
        seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point estimates and 95 % percentile intervals.

    ``comparisons`` is a list of (condition_a, condition_b); the difference
    reported is a minus b, computed within each resample. Returns one table
    for the statistics and one for the differences, each with the number of
    resamples in which the value was undefined (``n_undefined``) and the mean
    of the defined resamples (``bootstrap_mean``). The pooled Cohen's Kappa
    of the resamples lies below the full-sample estimate, because a
    submission drawn twice adds its own pair to the score distributions from
    which the chance agreement of each criterion is estimated; the mean shows
    the size of this shift (open item 324, decision log 2026-10-28, note of
    2026-11-22).
    """
    conds = list(analysis.conditions)
    full = statistics(analysis, np.arange(len(analysis.essays)))
    names = {cid: list(full[cid]) for cid in conds}
    draws = {cid: np.full((n_resamples, len(names[cid])), np.nan) for cid in conds}
    rng = np.random.default_rng(seed)
    for b in range(n_resamples):
        res = statistics(analysis, resample_indices(analysis, rng))
        for cid in conds:
            draws[cid][b] = [res[cid][s] for s in names[cid]]

    def summarise(point, sample):
        ok = sample[~np.isnan(sample)]
        lo, hi = (np.percentile(ok, [2.5, 97.5]) if ok.size else (np.nan, np.nan))
        return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi),
                "bootstrap_mean": float(ok.mean()) if ok.size else float("nan"),
                "n_undefined": int(np.isnan(sample).sum())}

    def column(cid, s):
        return draws[cid][:, names[cid].index(s)]

    stat_rows = []
    for cid in conds:
        for s in names[cid]:
            stat_rows.append({"condition_id": cid, "statistic": s,
                              **summarise(full[cid][s], column(cid, s))})
    diff_rows = []

    def add(a, b, s, point, sample):
        d = summarise(point, sample)
        d["excludes_zero"] = bool(d["ci_low"] > 0 or d["ci_high"] < 0)
        diff_rows.append({"condition_a": a, "condition_b": b, "statistic": s, **d})

    for a, b in comparisons:
        for s in [s for s in names[a] if s in names[b]]:
            add(a, b, s, full[a][s] - full[b][s], column(a, s) - column(b, s))
        with_r, without_r = SPLIT_STATISTICS[0], SPLIT_STATISTICS[1]
        if with_r in names[a] and with_r in names[b]:
            # (a - b on criteria with retrieval) - (a - b on criteria without)
            point = (full[a][with_r] - full[b][with_r]) - (full[a][without_r] - full[b][without_r])
            sample = ((column(a, with_r) - column(b, with_r))
                      - (column(a, without_r) - column(b, without_r)))
            add(a, b, KAPPA_GROUP_DIFFERENCE, point, sample)
    return pd.DataFrame(stat_rows), pd.DataFrame(diff_rows)
