"""Agreement for the submissions with suspected damaged tables (open item 52).

Decision log entry of 2026-11-16, "Comparison of the submissions with
suspected damaged tables". A submission counts as flagged if at least one of
its artefacts is marked ``suspected_flattened`` in ``data/table_structure.csv``
(scan of 2026-09-27: 29 of the 135 submissions). MAE, QWK and ICC(A,1) on the
total score, as defined for SRQ1, are computed separately for the flagged and
the remaining submissions of Set A, per baseline condition, per repetition
and averaged over the repetitions (``bootstrap.statistics``). They are
reported for all labs and within 25FS Application Security. Each value is a
point estimate with its number of submissions. No interval and no
difference between the groups is computed, because the groups consist of
different submissions. The comparison is descriptive.

STRICT LAYER SEPARATION: reads only the result table built from
``results/``, the expert grades, the rubric files and the table scan; no
import from the grading code.

Usage:
    python metrics/table_damage.py results/main_v2 \
        ../data/llm-grading-research-dataset/grades/grades_long.csv \
        [--table-structure data/table_structure.csv] \
        [--corpus data/corpus_included.csv] [--rubric-dir rubric] \
        [--out-dir <directory>]

Output:
    table_damage_comparison.csv   one row per model, baseline condition,
                                  scope and group
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:  # run as a script: python metrics/table_damage.py ...
    import analysis_sets as sets
    import bootstrap as bs
    import compute_metrics as cm
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import bootstrap as bs
    from metrics import compute_metrics as cm

STATISTICS = ("MAE", "QWK", "ICC_agreement")
SCOPES = {"all labs": None, "25FS Application Security": ("25FS", "Application Security")}
COLUMNS = ["model", "condition_id", "architecture", "scope", "group", "n_submissions",
           *STATISTICS]


def flagged_submissions(table_structure_csv: str) -> set[str]:
    """Submissions with at least one artefact marked as a suspected flattened table."""
    scan = pd.read_csv(table_structure_csv)
    flags = scan["suspected_flattened"].astype(str).str.lower() == "true"
    return set(scan.loc[flags, "submission_id"])


def comparison(results: pd.DataFrame, model: str, flagged: set[str],
               expert_totals: pd.Series, expert_criteria: pd.DataFrame) -> pd.DataFrame:
    """Point estimates per baseline condition, scope and group for one model."""
    set_a = sets.set_a(results, model)[1]
    meta = results.drop_duplicates("essay_id").set_index("essay_id")
    out = []
    conds = (results[(results["model"] == model) & ~results["rag_enabled"].astype(bool)]
             .drop_duplicates("condition_id").set_index("condition_id")["architecture"])
    for cid, arch in sorted(conds.items(), key=lambda x: cm.ARCHITECTURE_ORDER.index(x[1])):
        for scope, term_lab in SCOPES.items():
            in_scope = {e for e in set_a if term_lab is None
                        or (str(meta.loc[e, "term"]), meta.loc[e, "lab_label"]) == term_lab}
            for group, essays in (("flagged", in_scope & flagged),
                                  ("remaining", in_scope - flagged)):
                row = {"model": model, "condition_id": cid, "architecture": arch,
                       "scope": scope, "group": group, "n_submissions": len(essays)}
                if essays:
                    analysis = bs.prepare(results, [cid], essays, expert_totals,
                                          expert_criteria)
                    values = bs.statistics(analysis, np.arange(len(analysis.essays)))[cid]
                    row.update({s: values[s] for s in STATISTICS})
                else:
                    row.update({s: np.nan for s in STATISTICS})
                out.append(row)
    return pd.DataFrame(out, columns=COLUMNS)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("grades_csv", help="grades/grades_long.csv of the dataset")
    p.add_argument("--table-structure", default="data/table_structure.csv")
    p.add_argument("--corpus", default="data/corpus_included.csv")
    p.add_argument("--rubric-dir", default="rubric")
    p.add_argument("--out-dir", default=None,
                   help="where to write the CSV file (default: results_dir)")
    args = p.parse_args()

    results = cm.load_results(args.results_dir)
    sets.check_columns(results)
    expert_totals, expert_criteria = cm.load_expert(args.grades_csv, args.rubric_dir, args.corpus)
    flagged = flagged_submissions(args.table_structure)
    corpus = set(expert_totals.index)
    print(f"flagged submissions in the corpus: {len(flagged & corpus)}")
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_models = sorted(results.loc[~results["rag_enabled"].astype(bool), "model"].unique())
    table = pd.concat([comparison(results, m, flagged, expert_totals, expert_criteria)
                       for m in baseline_models], ignore_index=True)
    table.to_csv(out_dir / "table_damage_comparison.csv", index=False)
    print(f"wrote table_damage_comparison.csv ({len(table)} rows) to {out_dir}")


if __name__ == "__main__":
    main()
