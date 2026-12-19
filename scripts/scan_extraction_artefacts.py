"""Count ligature characters and ligature gaps from the PDF extraction (open item 23).

Typographic ligatures (ff, fi, fl, ffi, ffl) reach the text in two forms:
1. preserved as a single Unicode character, e.g. "\ufb01rmware" for "firmware"
   (no letter is missing; the character can be normalised losslessly), and
2. dropped entirely, e.g. "tra ic" for "traffic" (letters are missing), and
3. misread as a capital I inside a word, e.g. "aIected" for "affected".
This script counts all three, separately, in the text the model actually receives
(artifact selection and control-character filter applied, as in the loader),
so that the decision between repairing and documenting rests on figures.
Gap detection runs on the text after the ligature characters have been
replaced by their letters, so that form 1 is never counted as form 2.

Detection: a gap is flagged when inserting a ligature yields a known word and
at least one of the surrounding fragments is not a dictionary word itself.
Fragments are checked against the system word list (/usr/share/dict/words)
only, because a damaged form that recurs in the corpus ("tra", "ic",
"aIected") would otherwise count as a known word and hide itself. Repaired
words are checked against the word list and the corpus (tokens that occur at
least twice), so that inflected and technical words are recognised. The heuristic
under-counts rare words and may flag a few false positives; the most frequent
repairs are printed so they can be checked by eye.

Usage:
    python scripts/scan_extraction_artefacts.py <dataset_root>
        [--all] [--csv data/extraction_artefacts.csv]
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from grading_pipeline.corpus.loader import filter_by_length, filter_empty_text, load_corpus

LIGATURES = ("ffi", "ffl", "ff", "fi", "fl")
# Unicode ligature characters U+FB00 to U+FB06 and their letter sequences
LIGATURE_CHARS = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
                  "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st"}
LIGATURE_CHAR_RE = re.compile("[\ufb00-\ufb06]")


def expand_ligature_chars(text: str) -> str:
    return LIGATURE_CHAR_RE.sub(lambda m: LIGATURE_CHARS[m.group()], text)
TOKEN = re.compile(r"[A-Za-z]+|[^A-Za-z]+")
SYSTEM_WORDS = Path("/usr/share/dict/words")


def build_vocabulary(texts: list[str]) -> tuple[set[str], set[str]]:
    """Return (dictionary words for fragment checks, known words for repairs)."""
    counts = Counter(w.lower() for t in texts for w in re.findall(r"[A-Za-z]+", t))
    corpus_words = {w for w, n in counts.items() if n >= 2 and len(w) > 1}
    dictionary = set()
    if SYSTEM_WORDS.exists():
        dictionary = {w.strip().lower() for w in SYSTEM_WORDS.read_text(errors="ignore").split()}
    fragments = dictionary or corpus_words  # fallback without a word list: old behaviour
    return fragments, dictionary | corpus_words


def find_gaps(
    text: str, fragments: set[str], vocab: set[str]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (reliable, uncertain) lists of (damaged form, repaired word) pairs.

    Reliable: two fragments around the missing ligature, as in "tra ic".
    Uncertain: a single fragment with the ligature lost at its start or end,
    as in "rst"; acronyms, technical terms and words split by a non-ASCII
    letter ("M\u00fcller" -> "ller") produce many false positives here, so these
    candidates are reported but not counted.
    """
    parts = TOKEN.findall(text)
    gaps: list[tuple[str, str]] = []
    uncertain: list[tuple[str, str]] = []
    i = 0
    while i < len(parts):
        a = parts[i]
        if not a.isalpha():
            i += 1
            continue
        a_low = a.lower()
        # two fragments separated by a single space: "tra ic"
        if i + 2 < len(parts) and parts[i + 1] == " " and parts[i + 2].isalpha():
            b_low = parts[i + 2].lower()
            if a_low not in fragments or b_low not in fragments:
                hit = next((a_low + lig + b_low for lig in LIGATURES
                            if a_low + lig + b_low in vocab), None)
                if hit:
                    gaps.append((f"{a} {parts[i + 2]}", hit))
                    i += 3
                    continue
        # single fragment with the ligature lost at its start or end: " rst", "sta "
        if a.islower() and a_low not in fragments and len(a_low) >= 3:
            hit = next((w for lig in LIGATURES for w in (lig + a_low, a_low + lig)
                        if w in vocab), None)
            if hit:
                uncertain.append((a, hit))
        i += 1
    return gaps, uncertain


I_INSIDE = re.compile(r"\b[a-z]+I[a-z]+\b")


def find_i_substitutions(text: str, fragments: set[str], vocab: set[str]) -> list[tuple[str, str]]:
    """Return (damaged form, repaired word) pairs such as ("aIected", "affected")."""
    hits = []
    for m in I_INSIDE.finditer(text):
        token = m.group()
        if token.lower() in fragments:
            continue
        head, _, tail = token.partition("I")
        word = next((head + lig + tail for lig in LIGATURES if head + lig + tail in vocab), None)
        if word:
            hits.append((token, word))
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_root")
    parser.add_argument("--all", action="store_true",
                        help="scan all 239 submissions instead of the evaluation corpus")
    parser.add_argument("--csv", help="write per-submission counts to this CSV file")
    args = parser.parse_args()

    submissions = load_corpus(args.dataset_root)
    if not args.all:
        submissions, _ = filter_by_length(submissions)
        submissions, _ = filter_empty_text(submissions)

    texts = {s.submission_id: expand_ligature_chars(s.text) for s in submissions}
    fragments, vocab = build_vocabulary(list(texts.values()))
    rows, repairs, i_repairs, uncertain_repairs = [], Counter(), Counter(), Counter()
    for s in submissions:
        gaps, uncertain = find_gaps(texts[s.submission_id], fragments, vocab)
        uncertain_repairs.update(f"{damaged} -> {word}" for damaged, word in uncertain)
        i_subs = find_i_substitutions(texts[s.submission_id], fragments, vocab)
        repairs.update(f"{damaged} -> {word}" for damaged, word in gaps)
        i_repairs.update(f"{damaged} -> {word}" for damaged, word in i_subs)
        rows.append({"submission_id": s.submission_id, "term": s.term,
                     "lab_label": s.lab_label,
                     "ligature_chars": len(LIGATURE_CHAR_RE.findall(s.text)),
                     "gaps": len(gaps),
                     "i_substitutions": len(i_subs),
                     "gaps_per_1000_words": round(1000 * len(gaps) / max(s.text_word_count, 1), 2)})
    df = pd.DataFrame(rows)

    scope = "all submissions" if args.all else "evaluation corpus"
    affected = df[df.gaps > 0]
    with_chars = df[df.ligature_chars > 0]
    print(f"Scope: {scope}, n = {len(df)}")
    print(f"Form 1, ligature characters preserved: {len(with_chars)} of {len(df)} submissions, "
          f"{df.ligature_chars.sum()} characters in total")
    print("Form 2, ligatures dropped (gaps):")
    print(f"Submissions with at least one gap: {len(affected)} of {len(df)}")
    print(f"Total gaps: {df.gaps.sum()}; median per affected submission: "
          f"{affected.gaps.median() if len(affected) else 0}")
    with_i = df[df.i_substitutions > 0]
    print(f"Form 3, ligature read as capital I: {len(with_i)} of {len(df)} submissions, "
          f"{df.i_substitutions.sum()} words in total")
    print(f"Uncertain single-fragment candidates (not counted above): "
          f"{sum(uncertain_repairs.values())}")
    print(f"System word list used: {'yes' if SYSTEM_WORDS.exists() else 'no'}\n")

    by_lab = df.groupby(["term", "lab_label"]).agg(
        n=("gaps", "size"),
        with_chars=("ligature_chars", lambda g: int((g > 0).sum())),
        affected=("gaps", lambda g: int((g > 0).sum())),
        with_i=("i_substitutions", lambda g: int((g > 0).sum())),
        total_gaps=("gaps", "sum"),
        max_per_1000_words=("gaps_per_1000_words", "max"),
    ).reset_index()
    print(by_lab.to_string(index=False))

    print("\nForm 2, most frequent repairs (check by eye for false positives):")
    for pair, n in repairs.most_common(25):
        print(f"  {n:4d}  {pair}")

    print("\nUncertain single-fragment candidates, most frequent (for information only):")
    for pair, n in uncertain_repairs.most_common(10):
        print(f"  {n:4d}  {pair}")

    print("\nForm 3, most frequent repairs (check by eye):")
    for pair, n in i_repairs.most_common(25):
        print(f"  {n:4d}  {pair}")

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nPer-submission counts written to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
