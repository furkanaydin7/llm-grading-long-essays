"""Regression tests for the corpus loader's data-trap guards.

These traps are documented in CLAUDE.md and docs/corpus_decisions.md: lab
identifiers are not stable across terms, two students are double-entered
under a second grading sheet, and the canonical text unit is
``submission.md``. This module runs the loader against the real corpus and
fails loudly if any of that stops holding -- it protects the loader, it does
not re-implement it.

Skipped if the corpus is not present at the conventional path (it is
git-ignored and lives outside the repository, see CLAUDE.md "Layout"). Set
GRADING_PIPELINE_CORPUS to point at a different checkout.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from grading_pipeline.corpus.artifacts import select_extracted
from grading_pipeline.corpus.loader import _MATRICULATION_NUMBER, _sanitise
from grading_pipeline.corpus.loader import filter_by_lab, filter_by_length, load_corpus

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_ROOT = Path(
    os.environ.get("GRADING_PIPELINE_CORPUS")
    or REPO_ROOT.parent / "data" / "llm-grading-research-dataset"
)

pytestmark = pytest.mark.skipif(
    not (CORPUS_ROOT / "dataset_manifest.csv").exists(),
    reason=f"corpus not found at {CORPUS_ROOT} (git-ignored, see CLAUDE.md)",
)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(CORPUS_ROOT)


def test_full_corpus_has_239_graded_submissions(corpus):
    assert len(corpus) == 239


def test_eleven_lab_keys(corpus):
    assert len({s.lab_key for s in corpus}) == 11


def test_every_submission_has_a_total(corpus):
    missing = [s.submission_id for s in corpus if s.points_total is None]
    assert missing == []


def test_length_filter_gives_evaluation_corpus_of_135(corpus):
    kept, excluded = filter_by_length(corpus, min_words=1000)
    assert len(kept) == 135
    assert len(kept) + len(excluded) == len(corpus)


def test_only_v3_grade_rows_are_used(corpus):
    # 25FS-STU-009 and 25FS-STU-019 are entered twice, once under the "v3"
    # sheet and once under "BIT", with identical values
    # (docs/corpus_decisions.md #1). Picking up the BIT rows as well would
    # double the criterion count for these two students.
    doubly_entered = {
        "25FS-STU-009-01-information-security",
        "25FS-STU-019-01-information-security",
    }
    checked = 0
    for sub in corpus:
        if sub.submission_id in doubly_entered:
            assert len(sub.criterion_scores) == 8, sub.submission_id
            checked += 1
    assert checked == len(doubly_entered)


def test_lab_key_derived_from_lab_label_not_lab_id(corpus):
    # Incident Response is lab_id "05-incident-response" in 25FS but
    # "04-incident-response" in 26FS (docs/corpus_decisions.md #2). A join on
    # lab_id would silently treat these as two different labs; lab_key must
    # collapse them into one.
    term_25 = [s for s in corpus if s.term == "25FS" and s.lab_label == "Incident Response"]
    term_26 = [s for s in corpus if s.term == "26FS" and s.lab_label == "Incident Response"]
    assert term_25 and term_26
    assert {s.lab_id for s in term_25} == {"05-incident-response"}
    assert {s.lab_id for s in term_26} == {"04-incident-response"}
    assert len({s.lab_key for s in term_25}) == 1
    assert len({s.lab_key for s in term_26}) == 1
    assert {s.lab_key for s in term_25} != {s.lab_key for s in term_26}  # term-scoped...
    # ...but both resolve to the same lab once the term prefix is dropped.
    slugs = {s.lab_key.split("_", 1)[1] for s in term_25 + term_26}
    assert slugs == {"incident-response"}


def test_filter_by_lab_matches_across_lab_id_change(corpus):
    # GRC is lab_id "06-grc" in 25FS but "05-grc" in 26FS.
    grc = filter_by_lab(corpus, "GRC")
    assert {s.term for s in grc} == {"25FS", "26FS"}
    assert {s.lab_id for s in grc} == {"06-grc", "05-grc"}


def test_text_is_loaded_from_submission_md_not_extracted(corpus):
    """The loader reads submission.md, not the extracted/ directory.

    It no longer reads the file verbatim: since the artifact-selection rule
    (2026-09-22), duplicated artifacts are reduced to their extracted
    representation, so sample.text is shorter than the file for any
    submission with a duplicated PDF, Word or spreadsheet artifact. What this
    test protects is the *source* of the text -- submission.md, never the
    per-artifact files under extracted/ -- so it checks containment of the
    header rather than an exact match, and separately confirms the two texts
    do differ whenever artifact selection actually removed something.
    """
    manifest = pd.read_csv(CORPUS_ROOT / "dataset_manifest.csv")
    sample = corpus[0]
    row = manifest[manifest.submission_id == sample.submission_id].iloc[0]
    on_disk = (CORPUS_ROOT / row.submission_path / "submission.md").read_text(encoding="utf-8")
    assert sample.submission_id in on_disk.splitlines()[0]
    assert sample.text in on_disk or select_extracted(_sanitise(on_disk)).text == sample.text


def test_artifact_selection_actually_reduces_duplicated_submissions(corpus):
    """At least one loaded submission is shorter than its file on disk.

    A regression here would mean select_extracted stopped doing anything --
    e.g. its markers stopped matching the real corpus -- while every
    individual assertion above still happened to pass on submissions with a
    single, non-duplicated artifact.
    """
    manifest = pd.read_csv(CORPUS_ROOT / "dataset_manifest.csv")
    shrunk = 0
    for sample in corpus:
        row = manifest[manifest.submission_id == sample.submission_id].iloc[0]
        on_disk = (CORPUS_ROOT / row.submission_path / "submission.md").read_text(encoding="utf-8")
        if len(sample.text) < len(on_disk):
            shrunk += 1
    assert shrunk > 0


def test_no_ligature_characters_reach_the_prompt(corpus):
    ligatures = [chr(c) for c in range(0xFB00, 0xFB07)]
    assert not any(ch in s.text for s in corpus for ch in ligatures)


def test_no_matriculation_number_reaches_the_prompt_text(corpus):
    # Decision log, 2026-10-17: the loader redacts the format NN-NNN-NNN.
    hits = [s.submission_id for s in corpus if _MATRICULATION_NUMBER.search(s.text)]
    assert hits == []
