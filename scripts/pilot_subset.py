"""Reproduce data/pilot_subset.csv from data/corpus_included.csv (open item 237).

Rule (decision log, 2026-08-30): within each combination of term and lab, the
submissions of the evaluation corpus are sorted by expert total, and the
first, the middle (position len // 2) and the last are taken. A combination
with fewer than three submissions enters whole. The selection below is the
command of master plan step 5.1 that produced the file, unchanged.

Ties: the corpus is sorted once with the default sort of pandas, which is not
stable. Among several submissions with the same total, the one taken therefore
follows from the sort algorithm applied to the row order of
corpus_included.csv, not from a decided rule (decision log, 2026-08-30,
tie-breaking recorded 2026-12-16).

Usage:
    python scripts/pilot_subset.py                    # compare with data/pilot_subset.csv
    python scripts/pilot_subset.py --output <path>    # write the reproduction

The script never writes into data/ (CLAUDE.md, agent rule 4).
"""
from __future__ import annotations

import argparse
import io
import sys
import warnings
from pathlib import Path

import pandas as pd

GROUP_COLUMNS = ["term", "lab_label"]


def select(d: pd.DataFrame) -> pd.DataFrame:
    """Command of master plan step 5.1, with the grouping columns removed.

    Depending on the pandas version, ``groupby.apply`` keeps or drops the
    grouping columns. The file of record has none, so they are dropped here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=FutureWarning)
        out = d.sort_values('points_total').groupby(['term','lab_label']).apply(
            lambda g: g.iloc[[0, len(g)//2, -1]] if len(g)>=3 else g).reset_index(drop=True)
    return out.drop(columns=[c for c in GROUP_COLUMNS if c in out.columns])


def tie_count(d: pd.DataFrame, subset: pd.DataFrame) -> int:
    """Number of selected rows whose total is shared by another submission of
    the same combination."""
    keys = d.set_index("submission_id")
    n = 0
    for sid, total in zip(subset["submission_id"], subset["points_total"]):
        term, lab = keys.loc[sid, "term"], keys.loc[sid, "lab_label"]
        same = d[(d["term"] == term) & (d["lab_label"] == lab) & (d["points_total"] == total)]
        n += int(len(same) > 1)
    return n


def to_csv_text(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus_included.csv")
    parser.add_argument("--expected", default="data/pilot_subset.csv")
    parser.add_argument("--output", help="write the reproduction to this path (not inside data/)")
    args = parser.parse_args(argv)

    corpus = pd.read_csv(args.corpus)
    subset = select(corpus)
    text = to_csv_text(subset)
    print(f"{len(subset)} submissions selected; {tie_count(corpus, subset)} of them "
          f"share their total with another submission of the same combination.")

    if args.output:
        out = Path(args.output).resolve()
        if Path("data").resolve() in out.parents:
            print("refused: the script never writes into data/", file=sys.stderr)
            return 2
        out.write_text(text, encoding="utf-8")
        print(f"written to {out}")
        return 0

    expected = Path(args.expected).read_text(encoding="utf-8")
    if text == expected:
        print(f"identical to {args.expected}")
        return 0
    print(f"DIFFERS from {args.expected}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
