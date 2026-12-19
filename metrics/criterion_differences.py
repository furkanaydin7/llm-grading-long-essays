"""Two criterion-level analyses of Section 4.4 on Set A (open item 118).

1. Per-criterion difference between criterion-by-criterion and single-pass
   (decision log entry of 2026-11-12, "Descriptive comparison of
   criterion-by-criterion with single-pass per criterion"). For each
   criterion and each baseline model, the quantity is the mean difference
   between criterion-by-criterion and single-pass in the criterion score
   divided by the maximum points of the criterion, over the submissions of
   Set A and the repetitions. Multi-agent is not included. The comparison is
   descriptive, and no difference is attributed to double penalisation.

2. Agreement for criteria with and without level descriptors (D5, decision
   log entry of 2026-11-15): the pooled Cohen's Kappa of the entry of
   2026-11-08 per group and baseline condition, as an exploratory analysis.
   The 17 criteria with level descriptors lie in six of the eleven rubrics,
   so a difference between the groups is confounded with lab and cohort.

Both use the stratified paired bootstrap of the entry of 2026-10-28
(10,000 resamples, seed 42, 95 % percentile intervals). The strata are built
as in ``bootstrap.prepare`` and the draws come from
``bootstrap.resample_indices``, so that with the same seed the draws equal
those of the Set A analysis in ``compute_metrics.py``. All criteria of one
rubric lie in one stratum of term and lab. A criterion of a small stratum
(two or three submissions) therefore has an interval of little meaning, and
the table gives the number of submissions.

Outputs:
    criterion_differences.csv          one row per model and criterion
    criterion_differences_summary.csv  distribution per model and the number
                                       of criteria whose interval lies
                                       wholly below or wholly above zero
    level_descriptor_agreement.csv     kappa per model, baseline condition
                                       and group, with interval

STRICT LAYER SEPARATION: reads only the result table built from
``results/``, the expert grades and the rubric files; no import from the
grading code.

Usage:
    python metrics/criterion_differences.py results/main_v2 \
        ../data/llm-grading-research-dataset/grades/grades_long.csv \
        [--corpus data/corpus_included.csv] [--rubric-dir rubric] \
        [--resamples 10000] [--seed 42] [--out-dir <directory>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:  # run as a script: python metrics/criterion_differences.py ...
    import analysis_sets as sets
    import bootstrap as bs
    import compute_metrics as cm
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import bootstrap as bs
    from metrics import compute_metrics as cm

st = bs.st
KEY = ["term", "lab_label", "criterion_id"]
GROUPS = ("with_level_descriptors", "without_level_descriptors")


def load_criteria(rubric_dir: str) -> pd.DataFrame:
    """Maximum points and presence of level descriptors per criterion."""
    rows = []
    for path in sorted(Path(rubric_dir).glob("*.json")):
        rubric = json.loads(path.read_text(encoding="utf-8"))
        for c in rubric["criteria"]:
            rows.append({"term": str(rubric["term"]), "lab_label": rubric["lab_label"],
                         "criterion_id": c["criterion_id"],
                         "max_points": float(c["max_points"]),
                         "has_level_descriptors": bool(c.get("level_descriptors"))})
    return pd.DataFrame(rows)


def _baseline_condition(results: pd.DataFrame, model: str, architecture: str) -> str:
    sub = results[(results["model"] == model) & ~results["rag_enabled"].astype(bool)
                  & (results["architecture"] == architecture)]
    ids = sub["condition_id"].unique()
    if len(ids) != 1:
        raise ValueError(f"{model}: {len(ids)} baseline conditions for {architecture}")
    return ids[0]


def _strata(results: pd.DataFrame, essays: list[str]) -> list[np.ndarray]:
    """Essay positions per term and lab, built as in ``bootstrap.prepare``."""
    pos = {e: i for i, e in enumerate(essays)}
    meta = (results[results["essay_id"].isin(essays)]
            .drop_duplicates("essay_id").set_index("essay_id"))
    stratum = meta.loc[essays, "term"].astype(str) + " | " + meta.loc[essays, "lab_label"]
    return [np.array([pos[e] for e in grp.index]) for _, grp in stratum.groupby(stratum)]


def _mean_scores(results: pd.DataFrame, condition_id: str, essays: list[str]) -> pd.DataFrame:
    """Criterion score averaged over the repetitions, per essay and criterion."""
    reps = sorted(results.loc[results["condition_id"] == condition_id, "repetition"].unique())
    rows = results[(results["condition_id"] == condition_id) & results["parse_ok"]
                   & results["essay_id"].isin(essays)]
    crit_cols = [c for c in results.columns if c.startswith("crit_")]
    long = rows.melt(id_vars=["essay_id", "term", "lab_label", "repetition"],
                     value_vars=crit_cols, var_name="criterion_id", value_name="score")
    long = long.dropna(subset=["score"])
    long["criterion_id"] = long["criterion_id"].str.removeprefix("crit_")
    long["term"] = long["term"].astype(str)
    grouped = long.groupby(["essay_id", *KEY])["score"].agg(["mean", "count"]).reset_index()
    if set(grouped["essay_id"]) != set(essays) or (grouped["count"] != len(reps)).any():
        raise ValueError(f"{condition_id}: incomplete repetitions for some essays or criteria")
    return grouped.drop(columns="count")


def per_criterion_differences(results: pd.DataFrame, model: str, criteria: pd.DataFrame,
                              n_resamples: int = bs.N_RESAMPLES,
                              seed: int = bs.SEED) -> pd.DataFrame:
    """Normalised difference criterion-by-criterion minus single-pass on Set A."""
    essays = sorted(sets.set_a(results, model)[1])
    columns = ["model", *KEY, "max_points", "has_level_descriptors", "n_submissions",
               "difference", "ci_low", "ci_high", "interval_below_zero",
               "interval_above_zero"]
    if not essays:
        return pd.DataFrame(columns=columns)
    sp = _mean_scores(results, _baseline_condition(results, model, "single_pass"), essays)
    cbc = _mean_scores(results, _baseline_condition(results, model, "criterion_by_criterion"),
                       essays)
    both = sp.merge(cbc, on=["essay_id", *KEY], how="outer", suffixes=("_sp", "_cbc"))
    if both[["mean_sp", "mean_cbc"]].isna().any().any():
        raise ValueError(f"{model}: the two architectures do not cover the same criteria")
    both = both.merge(criteria, on=KEY, how="left")
    if both["max_points"].isna().any():
        raise KeyError(f"{model}: criteria without a rubric entry")
    both["d"] = (both["mean_cbc"] - both["mean_sp"]) / both["max_points"]

    keys = both[KEY + ["max_points", "has_level_descriptors"]].drop_duplicates(KEY)
    keys = keys.sort_values(KEY).reset_index(drop=True)
    col = {tuple(k): j for j, k in enumerate(keys[KEY].itertuples(index=False, name=None))}
    pos = {e: i for i, e in enumerate(essays)}
    values = np.zeros((len(essays), len(keys)))
    present = np.zeros((len(essays), len(keys)))
    rows_i = both["essay_id"].map(pos).to_numpy()
    cols_j = np.array([col[k] for k in both[KEY].itertuples(index=False, name=None)])
    values[rows_i, cols_j] = both["d"].to_numpy()
    present[rows_i, cols_j] = 1.0

    stub = bs.Analysis(essays=essays, strata=_strata(results, essays),
                       expert_totals=np.zeros(len(essays)))
    rng = np.random.default_rng(seed)
    draws = np.full((n_resamples, len(keys)), np.nan)
    for b in range(n_resamples):
        weight = np.bincount(bs.resample_indices(stub, rng), minlength=len(essays))
        n = weight @ present
        draws[b] = np.divide(weight @ values, n, out=np.full(len(keys), np.nan), where=n > 0)

    out = keys.copy()
    out.insert(0, "model", model)
    out["n_submissions"] = present.sum(axis=0).astype(int)
    out["difference"] = values.sum(axis=0) / present.sum(axis=0)
    if n_resamples:
        out["ci_low"], out["ci_high"] = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    else:
        out["ci_low"] = out["ci_high"] = np.nan
    out["interval_below_zero"] = out["ci_high"] < 0
    out["interval_above_zero"] = out["ci_low"] > 0
    return out[columns]


def summarise_differences(differences: pd.DataFrame) -> pd.DataFrame:
    """Distribution of the per-criterion differences per model."""
    rows = []
    for model, grp in differences.groupby("model"):
        d = grp["difference"]
        below, above = grp["interval_below_zero"].sum(), grp["interval_above_zero"].sum()
        rows.append({"model": model, "n_criteria": len(grp),
                     "min": d.min(), "q25": d.quantile(0.25), "median": d.median(),
                     "q75": d.quantile(0.75), "max": d.max(), "mean": d.mean(),
                     "n_interval_below_zero": int(below),
                     "n_interval_above_zero": int(above),
                     "n_interval_includes_zero": int(len(grp) - below - above)})
    return pd.DataFrame(rows)


def level_descriptor_agreement(results: pd.DataFrame, model: str, expert_totals: pd.Series,
                               expert_criteria: pd.DataFrame, criteria: pd.DataFrame,
                               n_resamples: int = bs.N_RESAMPLES,
                               seed: int = bs.SEED) -> pd.DataFrame:
    """Pooled Cohen's Kappa for criteria with and without level descriptors.

    Per baseline condition of the model on Set A, computed per repetition
    and averaged over the repetitions, as ``CohensKappa_criteria``.
    """
    essays = sets.set_a(results, model)[1]
    sub = results[(results["model"] == model) & ~results["rag_enabled"].astype(bool)]
    conds = sorted(sub["condition_id"].unique())
    banded = {tuple(k) for k in criteria.loc[criteria["has_level_descriptors"], KEY]
              .itertuples(index=False, name=None)}
    # ``prepare`` marks the pairs of the criteria passed as
    # ``retrieval_criteria``; the flag is used here for the level descriptors.
    analysis = bs.prepare(results, conds, essays, expert_totals, expert_criteria,
                          retrieval_criteria=banded, split_conditions=frozenset(conds))

    def kappas(idx: np.ndarray) -> list[float]:
        values = []
        for cid in conds:
            c = analysis.conditions[cid]
            pidx = np.concatenate([c.pair_ranges[i] for i in idx])
            flags, truth, item = c.crit_retrieval[pidx], c.crit_truth[pidx], c.crit_item[pidx]
            for mask in (flags, ~flags):
                per_rep = [st.pooled_kappa(c.crit_pred[pidx, r][mask], truth[mask], item[mask])
                           for r in range(c.crit_pred.shape[1])]
                values.append(float(np.mean(per_rep)))
        return values

    point = kappas(np.arange(len(analysis.essays)))
    rng = np.random.default_rng(seed)
    draws = np.full((n_resamples, len(point)), np.nan)
    for b in range(n_resamples):
        draws[b] = kappas(bs.resample_indices(analysis, rng))

    rows, k = [], 0
    for cid in conds:
        c = analysis.conditions[cid]
        for group, mask in zip(GROUPS, (c.crit_retrieval, ~c.crit_retrieval)):
            ok = draws[:, k][~np.isnan(draws[:, k])]
            lo, hi = np.percentile(ok, [2.5, 97.5]) if ok.size else (np.nan, np.nan)
            rows.append({"model": model, "condition_id": cid, "group": group,
                         "n_essays": len(analysis.essays),
                         "n_criteria": int(len(np.unique(c.crit_item[mask]))),
                         "n_pairs": int(mask.sum()),
                         "CohensKappa_criteria": point[k],
                         "ci_low": float(lo), "ci_high": float(hi),
                         "bootstrap_mean": float(ok.mean()) if ok.size else float("nan"),
                         "n_undefined": int(np.isnan(draws[:, k]).sum())})
            k += 1
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("grades_csv", help="grades/grades_long.csv of the dataset")
    p.add_argument("--corpus", default="data/corpus_included.csv")
    p.add_argument("--rubric-dir", default="rubric")
    p.add_argument("--resamples", type=int, default=bs.N_RESAMPLES)
    p.add_argument("--seed", type=int, default=bs.SEED)
    p.add_argument("--out-dir", default=None,
                   help="where to write the CSV files (default: results_dir)")
    args = p.parse_args()

    results = cm.load_results(args.results_dir)
    sets.check_columns(results)
    criteria = load_criteria(args.rubric_dir)
    expert_totals, expert_criteria = cm.load_expert(args.grades_csv, args.rubric_dir, args.corpus)
    models = sorted(results["model"].unique())
    differences = pd.concat(
        [per_criterion_differences(results, m, criteria, args.resamples, args.seed)
         for m in models], ignore_index=True)
    levels = pd.concat(
        [level_descriptor_agreement(results, m, expert_totals, expert_criteria, criteria,
                                    args.resamples, args.seed) for m in models],
        ignore_index=True)
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"criterion_differences.csv": differences,
              "criterion_differences_summary.csv": summarise_differences(differences),
              "level_descriptor_agreement.csv": levels}
    for name, df in tables.items():
        df.to_csv(out_dir / name, index=False)
        print(f"wrote {out_dir / name} ({len(df)} rows)")


if __name__ == "__main__":
    main()
