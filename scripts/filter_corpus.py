"""Apply the word-count delineation and write the evaluation corpus manifest.

The proposal delineates long technical essays as "1,000 to 3,500 or more
words"; the upper bound is open. Only the lower bound is therefore applied.

Outputs:
    data/corpus_included.csv   the evaluation corpus
    data/exclusions.csv        every excluded submission with its word count

Usage:
    python scripts/filter_corpus.py <dataset_root> <output_dir> [min_words]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from grading_pipeline.corpus.loader import (
    filter_by_length,
    filter_empty_text,
    load_corpus,
)


def main(dataset_root: str, output_dir: str, min_words: int = 1000) -> int:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    submissions = load_corpus(dataset_root)
    kept, excluded = filter_by_length(submissions, min_words=min_words)
    kept, empty = filter_empty_text(kept)

    def frame(rows):
        return pd.DataFrame(
            [
                {
                    "submission_id": s.submission_id,
                    "term": s.term,
                    "lab_label": s.lab_label,
                    "lab_key": s.lab_key,
                    "word_count": s.word_count,
                    "text_word_count": s.text_word_count,
                    "image_count": s.image_count,
                    "points_total": s.points_total,
                    "grade": s.grade,
                    "has_comment": s.comments is not None,
                }
                for s in rows
            ]
        )

    included_df = frame(kept)
    short_df, empty_df = frame(excluded), frame(empty)
    short_df["exclusion_reason"] = f"word_count < {min_words}"
    empty_df["exclusion_reason"] = "text unit empty (text_word_count < 100)"
    excluded_df = pd.concat([short_df, empty_df], ignore_index=True)
    included_df.to_csv(out / "corpus_included.csv", index=False)
    excluded_df.to_csv(out / "exclusions.csv", index=False)

    print(f"Loaded {len(submissions)} graded submissions")
    print(f"Included (>= {min_words} words): {len(kept)}")
    print(f"Excluded: {len(excluded) + len(empty)} "
          f"({len(excluded)} below {min_words} words, {len(empty)} with an empty text unit)")
    for s in empty:
        print(f"  empty text unit: {s.submission_id} "
              f"(manifest {s.word_count}, text {s.text_word_count})")
    print()
    print("Included per term and lab:")
    print(included_df.groupby(["term", "lab_label"]).size().to_string())
    print("\nCells with n < 10 (report subgroup results with caution):")
    counts = included_df.groupby(["term", "lab_label"]).size()
    small = counts[counts < 10]
    print(small.to_string() if len(small) else "  none")
    print(f"\nComment coverage in the evaluation corpus: "
          f"{int(included_df.has_comment.sum())}/{len(included_df)}")
    return 0


if __name__ == "__main__":
    root, out = sys.argv[1], sys.argv[2]
    minimum = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    sys.exit(main(root, out, minimum))
