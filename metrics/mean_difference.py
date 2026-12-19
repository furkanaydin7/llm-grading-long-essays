"""Mean difference between model total and expert total on Set A (open item 239).

Decision log entry of 2026-11-26, "Mean difference between model total and
expert total on Set A". For each baseline condition, the difference of the
total score, model total minus expert total, is averaged over the
submissions of Set A for each repetition, and the per-repetition values are
averaged over the repetitions. The statistic is the mean difference of the
model selection (P1, Section 4.6, Table 6). Each value is a point estimate.
No interval, no difference between conditions and no split by lab or by band
of the expert total is computed. The analysis is descriptive.

STRICT LAYER SEPARATION: reads only the result table built from
``results/``, the expert grades and the rubric files; no import from the
grading code.

Usage:
    python metrics/mean_difference.py results/main_v2 \
        ../data/llm-grading-research-dataset/grades/grades_long.csv \
        [--corpus data/corpus_included.csv] [--rubric-dir rubric] \
        [--out-dir <directory>]

Output:
    mean_difference.csv   one row per model and baseline condition
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:  # run as a script: python metrics/mean_difference.py ...
    import analysis_sets as sets
    import compute_metrics as cm
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import compute_metrics as cm

COLUMNS = ["model", "condition_id", "architecture", "n_essays", "n_repetitions",
           "mean_difference"]


def mean_difference(results: pd.DataFrame, model: str,
                    expert_totals: pd.Series) -> pd.DataFrame:
    """Mean of model total minus expert total per baseline condition on Set A."""
    essays = sets.set_a(results, model)[1]
    missing = essays - set(expert_totals.index)
    if missing:
        raise KeyError(f"no expert total for {sorted(missing)}")
    sub = results[(results["model"] == model) & ~results["rag_enabled"].astype(bool)
                  & results["essay_id"].isin(essays)]
    out = []
    conds = sub.drop_duplicates("condition_id").set_index("condition_id")["architecture"]
    for cid, arch in sorted(conds.items(), key=lambda x: cm.ARCHITECTURE_ORDER.index(x[1])):
        rows = sub[sub["condition_id"] == cid]
        if not rows["parse_ok"].astype(bool).all():
            raise ValueError(f"{cid}: Set A contains a failed result")
        diff = rows["total_score"].astype(float) - rows["essay_id"].map(expert_totals)
        per_rep = diff.groupby(rows["repetition"]).mean()
        counts = rows.groupby("repetition")["essay_id"].nunique()
        if (counts != len(essays)).any():
            raise ValueError(f"{cid}: a repetition lacks submissions of Set A")
        out.append({"model": model, "condition_id": cid, "architecture": arch,
                    "n_essays": len(essays), "n_repetitions": len(per_rep),
                    "mean_difference": float(per_rep.mean())})
    return pd.DataFrame(out, columns=COLUMNS)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("grades_csv", help="grades/grades_long.csv of the dataset")
    p.add_argument("--corpus", default="data/corpus_included.csv")
    p.add_argument("--rubric-dir", default="rubric")
    p.add_argument("--out-dir", default=None,
                   help="where to write the CSV file (default: results_dir)")
    args = p.parse_args()

    results = cm.load_results(args.results_dir)
    sets.check_columns(results)
    expert_totals, _ = cm.load_expert(args.grades_csv, args.rubric_dir, args.corpus)
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_models = sorted(results.loc[~results["rag_enabled"].astype(bool), "model"].unique())
    table = pd.concat([mean_difference(results, m, expert_totals) for m in baseline_models],
                      ignore_index=True)
    table.to_csv(out_dir / "mean_difference.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"wrote mean_difference.csv ({len(table)} rows) to {out_dir}")


if __name__ == "__main__":
    main()
