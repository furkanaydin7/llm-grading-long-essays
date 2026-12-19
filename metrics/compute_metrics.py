"""Offline metrics computation: ICC, QWK, MAE, Cohen's Kappa.

STRICT LAYER SEPARATION: this module reads only the JSON result files
written by the runner, the expert grades of the dataset and the rubric
files. It never imports from grading execution code and never triggers
model calls.

Usage:
    python metrics/compute_metrics.py results/main \
        ../data/llm-grading-research-dataset/grades/grades_long.csv \
        [--corpus data/corpus_included.csv] [--rubric-dir rubric] \
        [--pilot-subset data/pilot_subset.csv] [--resamples 10000] [--seed 42] \
        [--out-dir <directory>] [--rag-criteria docs/rag_criteria.yaml]

Statistics (Section 3.4; pilot decisions P5; decision log 2026-07-23,
2026-10-25, 2026-10-28; open items 194, 195, 250, 251):
- MAE and QWK on the total score (0 to 60) against the expert total.
- ICC_agreement: ICC(A,1) between the expert total and one repetition.
- CohensKappa_criteria: unweighted Cohen's Kappa on criterion scores,
  pooled over criteria with chance agreement computed per criterion.
- ICC_intra_rater: ICC(A,1) with the repetitions as raters (P5).
The first four are computed per repetition and averaged over the
repetitions. All scores must be integers (``stats.as_integer_scores``).
Every statistic and every difference between conditions carries a 95 %
percentile interval from the stratified paired bootstrap (``bootstrap.py``).
On Set B, criterion-by-criterion and multi-agent are also evaluated
separately for the criteria with and without retrieval under D6b (open
item 189, decision log 2026-11-08): pooled Cohen's Kappa and the MAE of the
partial total per group, and the difference between the groups in the
RAG-minus-baseline kappa difference.

Outputs in the results directory:
    metrics_report.csv           point estimates per analysis and condition
    bootstrap_statistics.csv     estimates with intervals
    bootstrap_differences.csv    differences between conditions with intervals
    retrieval_share.csv          points carried by criteria with retrieval per rubric
    case_numbers.csv, exclusions_by_architecture.csv,
    failures_by_lab_and_band.csv (D4, unchanged)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:  # run as a script: python metrics/compute_metrics.py ...
    import analysis_sets as sets
    import bootstrap as bs
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import bootstrap as bs

# Grade rows of the primary sheet only (corpus rule 2). Duplicated from
# src/grading_pipeline/corpus/loader.py, which metrics/ must not import.
PRIMARY_SOURCE_SHEET = "v3"
ARCHITECTURE_ORDER = ("single_pass", "criterion_by_criterion", "multi_agent")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_results(results_dir: str) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(results_dir).glob("**/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "condition_id" not in data:
            continue  # not a result file (e.g. a log written alongside)
        rows.append(
            {
                "condition_id": data["condition_id"],
                "model": data.get("model"),
                "architecture": data.get("architecture"),
                "rag_enabled": data.get("rag_enabled"),
                "essay_id": data["essay_id"],
                "term": data.get("term"),
                "lab_label": data["lab_label"],
                "repetition": data["repetition"],
                "total_score": data["total_score"],
                "parse_ok": data["parse_ok"],
                **{
                    f"crit_{cs['criterion_id']}": cs["score"]
                    for cs in data["criterion_scores"]
                },
            }
        )
    return pd.DataFrame(rows)


def load_rubric_map(rubric_dir: str) -> pd.DataFrame:
    """(term, lab_label, rubric_label) -> criterion_id from the rubric files.

    ``scripts/generate_rubrics.py`` writes the dataset's rubric label
    unchanged into ``name``, so the label is the join key.
    """
    rows = []
    for path in sorted(Path(rubric_dir).glob("*.json")):
        rubric = json.loads(path.read_text(encoding="utf-8"))
        for c in rubric["criteria"]:
            rows.append({"term": rubric["term"], "lab_label": rubric["lab_label"],
                         "rubric_label": c["name"], "criterion_id": c["criterion_id"]})
    return pd.DataFrame(rows)


def load_expert(grades_csv: str, rubric_dir: str, corpus_csv: str) -> tuple[pd.Series, pd.DataFrame]:
    """Expert totals (from the corpus file, as in P1) and criterion scores.

    Raises if a criterion label has no rubric entry or if the criterion
    scores of a corpus submission do not sum to its expert total.
    """
    grades = pd.read_csv(grades_csv)
    grades = grades[(grades["source_sheet"] == PRIMARY_SOURCE_SHEET)
                    & (grades["row_type"] == "criterion")].copy()
    grades["expert_score"] = pd.to_numeric(grades["value"], errors="coerce")
    grades = grades.dropna(subset=["expert_score"])
    mapped = grades.merge(load_rubric_map(rubric_dir),
                          on=["term", "lab_label", "rubric_label"], how="left")
    if mapped["criterion_id"].isna().any():
        bad = mapped.loc[mapped["criterion_id"].isna(), ["term", "lab_label", "rubric_label"]]
        raise KeyError(f"criterion labels without rubric entry:\n{bad.drop_duplicates()}")
    criteria = (mapped.rename(columns={"submission_id": "essay_id"})
                [["essay_id", "criterion_id", "expert_score"]])

    corpus = pd.read_csv(corpus_csv).set_index("submission_id")["points_total"]
    corpus.name = "expert_total"
    sums = criteria.groupby("essay_id")["expert_score"].sum().reindex(corpus.index)
    mismatch = corpus[(sums - corpus).abs() > 1e-9]
    if not mismatch.empty:
        raise ValueError(f"criterion scores do not sum to the expert total for {list(mismatch.index)}")
    criteria = criteria[criteria["essay_id"].isin(corpus.index)]
    return corpus, criteria


def load_retrieval_criteria(rag_yaml: str, rubric_dir: str) -> tuple[set, pd.DataFrame]:
    """Criteria that receive retrieval (D6b) and their share of the 60 points.

    Returns the set of (term, lab_label, criterion_id) with ``rag_relevant:
    true`` and one row per RAG rubric with the points carried by the criteria
    with and without retrieval. Maximum points are taken from the rubric
    files, which ``scripts/check_rag_criteria.py`` validates against the
    YAML.
    """
    spec = yaml.safe_load(Path(rag_yaml).read_text(encoding="utf-8"))
    relevant, rows = set(), []
    for rubric_id, entry in spec.items():
        rubric = json.loads(Path(rubric_dir, f"{rubric_id}.json").read_text(encoding="utf-8"))
        maxima = {c["criterion_id"]: float(c["max_points"]) for c in rubric["criteria"]}
        flags = {c["criterion_id"]: bool(c["rag_relevant"]) for c in entry["criteria"]}
        if set(flags) != set(maxima):
            raise ValueError(f"{rubric_id}: criteria in {rag_yaml} differ from the rubric file")
        with_r = sum(maxima[c] for c, f in flags.items() if f)
        relevant |= {(str(entry["term"]), entry["lab_label"], c) for c, f in flags.items() if f}
        rows.append({"rubric_id": rubric_id, "term": entry["term"],
                     "lab_label": entry["lab_label"],
                     "n_criteria_retrieval": sum(flags.values()),
                     "n_criteria_no_retrieval": len(flags) - sum(flags.values()),
                     "points_retrieval": with_r,
                     "points_no_retrieval": sum(maxima.values()) - with_r,
                     "share_retrieval": with_r / sum(maxima.values())})
    return relevant, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def agreement_block(rows: pd.DataFrame, essays: set[str], expert_totals: pd.Series,
                    expert_criteria: pd.DataFrame) -> dict[str, float]:
    """Point estimates for one condition on one essay set (no interval).

    ``rows`` are the result rows of one condition. The caller decides the
    analysis set (D4); every essay in it must be valid in all repetitions.
    """
    block: dict[str, float] = {"n_essays": len(essays)}
    if not essays:
        return block
    cid = rows["condition_id"].iloc[0]
    analysis = bs.prepare(rows, [cid], essays, expert_totals, expert_criteria)
    block["n_repetitions"] = analysis.conditions[cid].totals.shape[1]
    block.update(bs.statistics(analysis, np.arange(len(analysis.essays)))[cid])
    return block


def _architecture_pairs(results: pd.DataFrame, conds: list[str]) -> list[tuple[str, str]]:
    """(later, earlier) pairs in the order single-pass, criterion-by-criterion, multi-agent."""
    arch = results.drop_duplicates("condition_id").set_index("condition_id")["architecture"]
    ordered = sorted(conds, key=lambda c: ARCHITECTURE_ORDER.index(arch[c]))
    return [(b, a) for i, a in enumerate(ordered) for b in ordered[i + 1:]]


def _rag_pairs(results: pd.DataFrame, model: str) -> list[tuple[str, str]]:
    """(RAG condition, baseline condition) of the same architecture."""
    sub = results[results["model"] == model].drop_duplicates("condition_id")
    base = sub[~sub["rag_enabled"].astype(bool)].set_index("architecture")["condition_id"]
    rag = sub[sub["rag_enabled"].astype(bool)].set_index("architecture")["condition_id"]
    return [(rag[a], base[a]) for a in ARCHITECTURE_ORDER if a in rag and a in base]


def analyses(results: pd.DataFrame, pilot_subset: set[str]):
    """Yield (name, model, essays, condition_ids, comparisons, split_conditions).

    main_set_A: SRQ1 and SRQ2, baseline conditions, pairwise architecture
    differences. main_set_B: SRQ3, all six conditions, RAG minus baseline.
    sensitivity_set_A_without_pilot: Set A without the 32 pilot submissions
    (decision log 2026-10-25, open item 190), same comparisons as Set A.
    ``split_conditions`` are the conditions evaluated separately by
    criterion type: criterion-by-criterion and multi-agent on Set B (open
    item 189). Single-pass adds one reference block to the whole rubric, so
    no criterion keeps the baseline prompt there, and it is not split.
    """
    for model in sorted(results["model"].unique()):
        sub = results[results["model"] == model]
        baseline = sorted(sub.loc[~sub["rag_enabled"].astype(bool), "condition_id"].unique())
        _, set_a = sets.set_a(results, model)
        pairs = _architecture_pairs(results, baseline)
        yield "main_set_A", model, set_a, baseline, pairs, frozenset()
        yield ("sensitivity_set_A_without_pilot", model, set_a - pilot_subset,
               baseline, pairs, frozenset())
        b = sets.set_b(results, model)
        if b is not None:
            split = frozenset(sub.loc[sub["architecture"] != "single_pass",
                                      "condition_id"].unique())
            yield ("main_set_B", model, b[1], sorted(sub["condition_id"].unique()),
                   _rag_pairs(results, model), split)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("grades_csv", help="grades/grades_long.csv of the dataset")
    p.add_argument("--corpus", default="data/corpus_included.csv")
    p.add_argument("--rubric-dir", default="rubric")
    p.add_argument("--pilot-subset", default="data/pilot_subset.csv")
    p.add_argument("--resamples", type=int, default=bs.N_RESAMPLES)
    p.add_argument("--seed", type=int, default=bs.SEED)
    p.add_argument("--rag-criteria", default="docs/rag_criteria.yaml")
    p.add_argument("--out-dir", default=None,
                   help="where to write the CSV files (default: results_dir)")
    args = p.parse_args()

    results = load_results(args.results_dir)
    sets.check_columns(results)
    expert_totals, expert_criteria = load_expert(args.grades_csv, args.rubric_dir, args.corpus)
    pilot = set(pd.read_csv(args.pilot_subset)["submission_id"])
    retrieval, retrieval_share = load_retrieval_criteria(args.rag_criteria, args.rubric_dir)
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    point_rows, stat_tables, diff_tables = [], [], []
    for name, model, essays, conds, pairs, split in analyses(results, pilot):
        analysis = bs.prepare(results, conds, essays, expert_totals, expert_criteria,
                              retrieval_criteria=retrieval, split_conditions=split)
        print(f"{name} | {model} | {len(analysis.essays)} submissions | "
              f"{len(conds)} conditions | {args.resamples} resamples", flush=True)
        st_df, diff_df = bs.run(analysis, pairs, args.resamples, args.seed)
        for df in (st_df, diff_df):
            df.insert(0, "n_essays", len(analysis.essays))
            df.insert(0, "model", model)
            df.insert(0, "analysis", name)
        stat_tables.append(st_df)
        diff_tables.append(diff_df)
        wide = st_df.pivot(index="condition_id", columns="statistic", values="estimate")
        for cid, values in wide.iterrows():
            group = results[results["condition_id"] == cid]
            point_rows.append({"analysis": name, "model": model, "condition_id": cid,
                               "parse_fail_rate": 1 - group["parse_ok"].mean(),
                               "n_essays": len(analysis.essays),
                               "n_repetitions": analysis.conditions[cid].totals.shape[1],
                               **values.to_dict()})

    # Sensitivity analysis (D4 addition of 2026-10-13): each condition on its
    # own valid set. Point estimates only, because the sets differ between
    # conditions and no paired comparison is drawn from them.
    for model in sorted(results["model"].unique()):
        reps = sets._repetitions(results, model)
        for cid, group in results[results["model"] == model].groupby("condition_id"):
            own = sets.valid_essays(results, cid, group["essay_id"].unique(), reps)
            point_rows.append({"analysis": "sensitivity_own_valid_set", "model": model,
                               "condition_id": cid,
                               "parse_fail_rate": 1 - group["parse_ok"].mean(),
                               **agreement_block(group, own, expert_totals, expert_criteria)})

    report = pd.DataFrame(point_rows).sort_values(["analysis", "model", "condition_id"])
    print(report.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    report.to_csv(out_dir / "metrics_report.csv", index=False)
    pd.concat(stat_tables).to_csv(out_dir / "bootstrap_statistics.csv", index=False)
    pd.concat(diff_tables).to_csv(out_dir / "bootstrap_differences.csv", index=False)
    retrieval_share.to_csv(out_dir / "retrieval_share.csv", index=False)
    sets.case_numbers(results).to_csv(out_dir / "case_numbers.csv", index=False)
    sets.exclusions_by_architecture(results).to_csv(
        out_dir / "exclusions_by_architecture.csv", index=False)
    sets.failures_by_lab_and_band(results, expert_totals).to_csv(
        out_dir / "failures_by_lab_and_band.csv", index=False)


if __name__ == "__main__":
    main()
