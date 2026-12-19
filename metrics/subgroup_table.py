"""Agreement by term and lab and by cohort, for the appendix (open item 295).

Decision log entry of 2026-11-14 ("Results by term and lab and by cohort in
the appendix only"): on Set A and for each baseline condition, the four
statistics of SRQ1 (ICC(A,1), QWK, MAE and Cohen's Kappa on criterion
scores) for each combination of term and lab and for each cohort (term).
Each value is a point estimate averaged over the repetitions, computed by
the functions of the main report on the submissions of the cell, and is
shown with its number of submissions. No cell is omitted, and no interval
and no difference between conditions is computed.

A cell without a submission in Set A is listed with n = 0. In a cell of two
or three submissions a statistic can be undefined, for example if all scores
are equal. The value is then empty.

STRICT LAYER SEPARATION: reads only the result table built from
``results/``, the expert grades and the rubric files; no import from the
grading code.

Usage:
    python metrics/subgroup_table.py results/main_v2 \
        ../data/llm-grading-research-dataset/grades/grades_long.csv \
        [--corpus data/corpus_included.csv] [--rubric-dir rubric] \
        [--out-dir <directory>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:  # run as a script: python metrics/subgroup_table.py ...
    import analysis_sets as sets
    import compute_metrics as cm
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import compute_metrics as cm

STATISTICS = ("ICC_agreement", "QWK", "MAE", "CohensKappa_criteria")
COLUMNS = ["model", "condition_id", "architecture", "level", "term", "lab_label",
           "n_in_corpus", "n_submissions", *STATISTICS]


def _cells(results: pd.DataFrame, scope: set[str]) -> list[tuple[str, str, str, set[str]]]:
    """(level, term, lab, submissions) for every term and lab and every term."""
    meta = results[results["essay_id"].isin(scope)].drop_duplicates("essay_id")
    meta = meta.assign(term=meta["term"].astype(str))
    cells = [("term_and_lab", term, lab, set(grp["essay_id"]))
             for (term, lab), grp in meta.groupby(["term", "lab_label"])]
    cells += [("cohort", term, "", set(grp["essay_id"])) for term, grp in meta.groupby("term")]
    return cells


def subgroup_table(results: pd.DataFrame, expert_totals: pd.Series,
                   expert_criteria: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in sorted(results["model"].unique()):
        scope, set_a = sets.set_a(results, model)
        sub = results[(results["model"] == model) & ~results["rag_enabled"].astype(bool)]
        arch = sub.drop_duplicates("condition_id").set_index("condition_id")["architecture"]
        conds = sorted(arch.index, key=lambda c: cm.ARCHITECTURE_ORDER.index(arch[c]))
        for cid in conds:
            cond_rows = results[results["condition_id"] == cid]
            for level, term, lab, essays in _cells(results, scope):
                with np.errstate(all="ignore"):
                    block = cm.agreement_block(cond_rows, essays & set_a,
                                               expert_totals, expert_criteria)
                values = {s: block.get(s, np.nan) for s in STATISTICS}
                values = {s: (v if np.isfinite(v) else np.nan) for s, v in values.items()}
                rows.append({"model": model, "condition_id": cid, "architecture": arch[cid],
                             "level": level, "term": term, "lab_label": lab,
                             "n_in_corpus": len(essays),
                             "n_submissions": block["n_essays"], **values})
    return pd.DataFrame(rows, columns=COLUMNS)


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
    expert_totals, expert_criteria = cm.load_expert(args.grades_csv, args.rubric_dir, args.corpus)
    table = subgroup_table(results, expert_totals, expert_criteria)
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "agreement_by_term_and_lab.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
