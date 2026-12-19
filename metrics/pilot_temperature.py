"""Evaluate the temperature run of pilot step 5.3 (P4 in docs/pilot_decisions.md).

STRICT LAYER SEPARATION: reads only the result JSON files of the run and the
expert totals in data/corpus_included.csv. Never imports grading code and
never triggers model calls.

For each temperature level: number of results, parse rate, number of
submissions whose total score differs between at least two repetitions,
ICC(1,1), ICC(A,1) and ICC(C,1) over the submissions with valid results in
all repetitions, ICC(A,1) over repetitions 1 to 3 on the same submissions
(reported for step 5.4, P5), and the mean absolute error (MAE) against the
expert total. Only the parse rate enters the rule of P4. Then applies rules
1 to 4 of P4 as fixed on 2026-10-18.

Usage:
    python metrics/pilot_temperature.py results/pilot_temperature data/corpus_included.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# P4, "Decision rule", as fixed on 2026-10-18.
SELECTABLE = [0.1, 0.2]  # rule 1, in ascending order
MIN_PARSE_RATE = 0.95  # rule 2, taken over from P1
REPETITIONS = 10
SUBSET_REPETITIONS = 3  # P5: reported only, does not enter any rule
VARIANTS = {"ICC1": "ICC(1,1)", "ICC2": "ICC(A,1)", "ICC3": "ICC(C,1)"}


def load(results_dir: str, corpus_csv: str) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(results_dir).glob("*/*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "temperature": r["provenance"]["temperature"],
            "essay_id": r["essay_id"],
            "repetition": r["repetition"],
            "parse_ok": r["parse_ok"],
            "total_score": r["total_score"],
        })
    if not rows:
        raise FileNotFoundError(f"no result files under {results_dir}")
    df = pd.DataFrame(rows)
    expert = pd.read_csv(corpus_csv).set_index("submission_id")["points_total"]
    df["expert_total"] = df["essay_id"].map(expert)
    if df["expert_total"].isna().any():
        missing = df.loc[df["expert_total"].isna(), "essay_id"].unique()
        raise KeyError(f"no expert total for {list(missing)}")
    return df


def icc(long: pd.DataFrame) -> dict[str, float]:
    """ICC variants with repetitions as raters and submissions as targets."""
    import pingouin as pg

    if long["total_score"].nunique() < 2:
        # No variance at all: the ICC is undefined, which is reported as such.
        return {name: float("nan") for name in VARIANTS.values()}
    res = pg.intraclass_corr(data=long, targets="essay_id",
                             raters="repetition", ratings="total_score")
    # pingouin labels the variants "ICC1" ... in older and "ICC(1,1)" ... in
    # newer versions (0.6.1 in this project); both are accepted, as in
    # compute_metrics.icc_intra_rater.
    return {name: float(res.loc[res["Type"].isin([key, name]), "ICC"].iloc[0])
            for key, name in VARIANTS.items()}


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for temp, g in sorted(df.groupby("temperature"), key=lambda x: x[0]):
        valid = g[g["parse_ok"]]
        reps = valid.groupby("essay_id")["repetition"].nunique()
        complete = reps[reps == REPETITIONS].index
        full = valid[valid["essay_id"].isin(complete)]
        first = full[full["repetition"] <= SUBSET_REPETITIONS]
        varying = int((full.groupby("essay_id")["total_score"].nunique() > 1).sum())
        row = {
            "temperature": temp,
            "n": len(g),
            "parse_rate": len(valid) / len(g),
            "complete_cases": len(complete),
            "varying_submissions": varying,
            **icc(full[["essay_id", "repetition", "total_score"]]),
            "ICC(A,1) reps 1-3": icc(first[["essay_id", "repetition", "total_score"]])["ICC(A,1)"],
            "mae": (valid["total_score"] - valid["expert_total"]).abs().mean(),
        }
        out.append(row)
    return pd.DataFrame(out)


def apply_rules(s: pd.DataFrame) -> None:
    expected = REPETITIONS * 32
    short = s[s["n"] != expected]
    if not short.empty:
        print(f"WARNING: levels with other than {expected} results: "
              f"{short['temperature'].tolist()}")
    passing = [t for t in SELECTABLE
               if not s[(s["temperature"] == t) & (s["parse_rate"] >= MIN_PARSE_RATE)].empty]
    print("\nP4 rule 2, levels that pass:", passing)
    if passing:
        print(f"P4 rule 3, temperature for the main runs: {passing[0]}")
    else:
        print("P4 rule 4: neither 0.1 nor 0.2 passes. Decide anew and record in the decision log.")


def main(results_dir: str, corpus_csv: str) -> None:
    s = summarise(load(results_dir, corpus_csv))
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(s.round(3).to_string(index=False))
    apply_rules(s)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
