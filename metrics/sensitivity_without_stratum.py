"""Agreement on Set A without one combination of term and lab (open item 426).

Decision log entry of 2026-12-16, "Agreement on Set A without 25FS GRC".
For each model, the baseline conditions are evaluated on Set A with the
submissions of one combination of term and lab removed. The statistics, the
pairwise differences between the architectures and their intervals are
computed exactly as for Set A (``metrics/bootstrap.py``, stratified by term
and lab, same number of resamples and same seed), so that the two analyses
differ only in the set of submissions. The analysis was added after all
statistics of the evaluation were known, in response to the supervisor's
comments on the full draft.

STRICT LAYER SEPARATION: reads only the result table built from
``results/``, the expert grades and the rubric files; no import from the
grading code.

Usage:
    python metrics/sensitivity_without_stratum.py results/main_v2 \
        ../data/llm-grading-research-dataset/grades/grades_long.csv \
        --term 25FS --lab GRC \
        [--corpus data/corpus_included.csv] [--rubric-dir rubric] \
        [--resamples 10000] [--seed 42] [--out-dir <directory>]

Output (``<stratum>`` is ``<term>_<lab>`` in lower case with spaces and
slashes replaced by hyphens):
    sensitivity_without_<stratum>_statistics.csv   one row per condition and statistic
    sensitivity_without_<stratum>_differences.csv  one row per architecture pair and statistic
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

try:  # run as a script: python metrics/sensitivity_without_stratum.py ...
    import analysis_sets as sets
    import bootstrap as bs
    import compute_metrics as cm
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import bootstrap as bs
    from metrics import compute_metrics as cm


def stratum_essays(results: pd.DataFrame, term: str, lab_label: str) -> set[str]:
    """Submissions of one combination of term and lab in the result table."""
    rows = results[(results["term"].astype(str) == term) & (results["lab_label"] == lab_label)]
    essays = set(rows["essay_id"])
    if not essays:
        raise ValueError(f"no submissions for term {term!r} and lab {lab_label!r}")
    return essays


def set_a_without(results: pd.DataFrame, model: str, term: str, lab_label: str) -> set[str]:
    """Set A of ``model`` without the submissions of the given term and lab."""
    return sets.set_a(results, model)[1] - stratum_essays(results, term, lab_label)


def stratum_slug(term: str, lab_label: str) -> str:
    return re.sub(r"[\s/]+", "-", f"{term}_{lab_label}".lower()).replace("--", "-")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("grades_csv", help="grades/grades_long.csv of the dataset")
    p.add_argument("--term", required=True)
    p.add_argument("--lab", required=True, help="lab_label, for example GRC")
    p.add_argument("--corpus", default="data/corpus_included.csv")
    p.add_argument("--rubric-dir", default="rubric")
    p.add_argument("--resamples", type=int, default=bs.N_RESAMPLES)
    p.add_argument("--seed", type=int, default=bs.SEED)
    p.add_argument("--out-dir", default=None,
                   help="where to write the CSV files (default: results_dir)")
    args = p.parse_args()

    results = cm.load_results(args.results_dir)
    sets.check_columns(results)
    expert_totals, expert_criteria = cm.load_expert(args.grades_csv, args.rubric_dir, args.corpus)
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stat_tables, diff_tables = [], []
    for model in sorted(results["model"].unique()):
        sub = results[results["model"] == model]
        baseline = sorted(sub.loc[~sub["rag_enabled"].astype(bool), "condition_id"].unique())
        essays = set_a_without(results, model, args.term, args.lab)
        analysis = bs.prepare(results, baseline, essays, expert_totals, expert_criteria)
        print(f"{model} | {len(analysis.essays)} submissions | {args.resamples} resamples",
              flush=True)
        st_df, diff_df = bs.run(analysis, cm._architecture_pairs(results, baseline),
                                args.resamples, args.seed)
        for df in (st_df, diff_df):
            df.insert(0, "n_essays", len(analysis.essays))
            df.insert(0, "model", model)
            df.insert(0, "analysis", f"set_A_without_{args.term}_{args.lab}")
        stat_tables.append(st_df)
        diff_tables.append(diff_df)

    slug = stratum_slug(args.term, args.lab)
    pd.concat(stat_tables).to_csv(out_dir / f"sensitivity_without_{slug}_statistics.csv",
                                  index=False)
    pd.concat(diff_tables).to_csv(out_dir / f"sensitivity_without_{slug}_differences.csv",
                                  index=False)


if __name__ == "__main__":
    main()
