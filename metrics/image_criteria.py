"""Deviation on the image-dependent criteria (open item 15).

Decision log entry of 2026-11-16, "Statistic of the analysis of the
image-dependent criteria". For each pair of submission and criterion, the
deviation is the absolute difference between the model score and the expert
score divided by the maximum points of the criterion. It is averaged with
equal weight for every pair over two groups: the criteria marked
``requires_image_analysis`` in the rubric files, and the remaining criteria
of the same rubrics (25FS IoT Security and 26FS Incident Response). The value
is computed per baseline condition on the submissions of these rubrics in
Set A, per repetition and averaged over the repetitions. Because every pair
has the same weight in every repetition, this equals the mean over the pairs
of the deviation averaged over the repetitions. Both groups and their
difference (image minus rest) carry the 95 % percentile interval of the
stratified paired bootstrap of the entry of 2026-10-28 (10,000 resamples,
seed 42, strata of term and lab). The analysis is exploratory.

STRICT LAYER SEPARATION: reads only the result table built from
``results/``, the expert grades and the rubric files; no import from the
grading code.

Usage:
    python metrics/image_criteria.py results/main_v2 \
        ../data/llm-grading-research-dataset/grades/grades_long.csv \
        [--corpus data/corpus_included.csv] [--rubric-dir rubric] \
        [--resamples 10000] [--seed 42] [--out-dir <directory>]

Output:
    image_criteria_deviation.csv   one row per model, baseline condition and
                                   group (image, rest, image_minus_rest)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:  # run as a script: python metrics/image_criteria.py ...
    import analysis_sets as sets
    import bootstrap as bs
    import compute_metrics as cm
    import criterion_differences as cd
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import bootstrap as bs
    from metrics import compute_metrics as cm
    from metrics import criterion_differences as cd

KEY = ["term", "lab_label", "criterion_id"]
GROUPS = ("image", "rest", "image_minus_rest")
COLUMNS = ["model", "condition_id", "architecture", "n_submissions", "n_pairs_image",
           "n_pairs_rest", "group", "estimate", "ci_low", "ci_high"]


def load_criteria(rubric_dir: str) -> pd.DataFrame:
    """Criteria of the rubrics that contain at least one image-dependent criterion."""
    rows = []
    for path in sorted(Path(rubric_dir).glob("*.json")):
        rubric = json.loads(path.read_text(encoding="utf-8"))
        flags = [bool(c.get("requires_image_analysis")) for c in rubric["criteria"]]
        if not any(flags):
            continue
        for c, flag in zip(rubric["criteria"], flags):
            rows.append({"term": str(rubric["term"]), "lab_label": rubric["lab_label"],
                         "criterion_id": c["criterion_id"],
                         "max_points": float(c["max_points"]), "image": flag})
    return pd.DataFrame(rows, columns=[*KEY, "max_points", "image"])


def _pairs(results, condition_id, essays, criteria, expert_criteria) -> pd.DataFrame:
    """Normalised absolute deviation per pair, averaged over the repetitions.

    Only criteria of ``criteria`` enter. Raises if a pair lacks an expert
    score or a model score in some repetition of the condition.
    """
    reps = sorted(results.loc[results["condition_id"] == condition_id, "repetition"].unique())
    rows = results[(results["condition_id"] == condition_id) & results["parse_ok"]
                   & results["essay_id"].isin(essays)]
    crit_cols = [c for c in results.columns if c.startswith("crit_")]
    long = rows.melt(id_vars=["essay_id", "term", "lab_label", "repetition"],
                     value_vars=crit_cols, var_name="criterion_id",
                     value_name="score").dropna(subset=["score"])
    long["criterion_id"] = long["criterion_id"].str.removeprefix("crit_")
    long["term"] = long["term"].astype(str)
    long = long.merge(criteria, on=KEY, how="inner")
    long = long.merge(expert_criteria, on=["essay_id", "criterion_id"], how="left")
    if long["expert_score"].isna().any():
        raise KeyError(f"{condition_id}: criterion scores without an expert score")
    long["dev"] = (long["score"] - long["expert_score"]).abs() / long["max_points"]
    pairs = (long.groupby(["essay_id", *KEY, "image"])["dev"]
             .agg(["mean", "count"]).reset_index())
    expected = criteria.merge(rows[["essay_id", "term", "lab_label"]].astype({"term": str})
                              .drop_duplicates(), on=["term", "lab_label"])
    if len(pairs) != len(expected) or (pairs["count"] != len(reps)).any():
        raise ValueError(f"{condition_id}: a criterion score is missing in some repetition")
    return pairs.rename(columns={"mean": "dev"}).drop(columns="count")


def deviation(results: pd.DataFrame, model: str, criteria: pd.DataFrame,
              expert_criteria: pd.DataFrame, n_resamples: int = bs.N_RESAMPLES,
              seed: int = bs.SEED) -> pd.DataFrame:
    """Both groups and their difference per baseline condition of one model."""
    labs = set(zip(criteria["term"], criteria["lab_label"]))
    meta = results.drop_duplicates("essay_id").set_index("essay_id")
    essays = sorted(e for e in sets.set_a(results, model)[1]
                    if (str(meta.loc[e, "term"]), meta.loc[e, "lab_label"]) in labs)
    if not essays:
        return pd.DataFrame(columns=COLUMNS)
    pos = {e: i for i, e in enumerate(essays)}
    stub = bs.Analysis(essays=essays, strata=cd._strata(results, essays),
                       expert_totals=np.zeros(len(essays)))
    out = []
    for arch in cm.ARCHITECTURE_ORDER:
        cid = cd._baseline_condition(results, model, arch)
        pairs = _pairs(results, cid, essays, criteria, expert_criteria)
        essay_pos = pairs["essay_id"].map(pos).to_numpy()
        dev = pairs["dev"].to_numpy()
        masks = {"image": pairs["image"].to_numpy(), "rest": ~pairs["image"].to_numpy()}

        def means(weight):
            w = weight[essay_pos]
            m = {g: float(w[k] @ dev[k] / w[k].sum()) if w[k].sum() > 0 else np.nan
                 for g, k in masks.items()}
            m["image_minus_rest"] = m["image"] - m["rest"]
            return m

        point = means(np.ones(len(essays)))
        rng = np.random.default_rng(seed)
        draws = np.full((n_resamples, len(GROUPS)), np.nan)
        for b in range(n_resamples):
            w = np.bincount(bs.resample_indices(stub, rng), minlength=len(essays)).astype(float)
            m = means(w)
            draws[b] = [m[g] for g in GROUPS]
        for j, g in enumerate(GROUPS):
            lo, hi = (np.nanpercentile(draws[:, j], [2.5, 97.5]) if n_resamples
                      else (np.nan, np.nan))
            out.append({"model": model, "condition_id": cid, "architecture": arch,
                        "n_submissions": len(essays),
                        "n_pairs_image": int(masks["image"].sum()),
                        "n_pairs_rest": int(masks["rest"].sum()), "group": g,
                        "estimate": point[g], "ci_low": float(lo), "ci_high": float(hi)})
    return pd.DataFrame(out, columns=COLUMNS)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("grades_csv", help="grades/grades_long.csv of the dataset")
    p.add_argument("--corpus", default="data/corpus_included.csv")
    p.add_argument("--rubric-dir", default="rubric")
    p.add_argument("--resamples", type=int, default=bs.N_RESAMPLES)
    p.add_argument("--seed", type=int, default=bs.SEED)
    p.add_argument("--out-dir", default=None,
                   help="where to write the CSV file (default: results_dir)")
    args = p.parse_args()

    results = cm.load_results(args.results_dir)
    sets.check_columns(results)
    _, expert_criteria = cm.load_expert(args.grades_csv, args.rubric_dir, args.corpus)
    criteria = load_criteria(args.rubric_dir)
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_models = sorted(results.loc[~results["rag_enabled"].astype(bool), "model"].unique())
    table = pd.concat([deviation(results, m, criteria, expert_criteria, args.resamples, args.seed)
                       for m in baseline_models], ignore_index=True)
    table.to_csv(out_dir / "image_criteria_deviation.csv", index=False)
    print(f"wrote image_criteria_deviation.csv ({len(table)} rows) to {out_dir}")


if __name__ == "__main__":
    main()
