"""Corpus loading for the FHNW cybersecurity lab-report dataset.

Reads the pseudonymised corpus produced by the dataset export and joins each
submission text with its expert grades.

Three dataset-specific rules are enforced here, because violating any of them
produces results that look correct but are not:

1. Lab identifiers are NOT stable across terms (Incident Response is
   ``05-incident-response`` in 25FS but ``04-incident-response`` in 26FS).
   Labs are therefore keyed by ``lab_label``, never by ``lab_id``.
2. Two students appear twice in the grade file, once under
   ``source_sheet="v3"`` and once under ``source_sheet="BIT"``, with identical
   values. Only the ``v3`` rows are used.
3. The canonical text unit is ``submission.md``; the per-artefact files under
   ``extracted/`` are not used. Images are the files its Markdown image links
   point to, in the order of the links (P2, open item 16).
4. Within ``submission.md``, artifacts uploaded as PDF, Word or spreadsheet
   appear twice, once as the original and once as extracted text. Only the
   extracted representation is passed on (decision log, 2026-09-19), via
   ``artifacts.select_extracted``. ``word_count`` stays the manifest figure,
   which already counts one representation, so the 1,000-word filter and the
   corpus size are unaffected; ``text_word_count`` records the length of the
   text the model actually receives.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from grading_pipeline.corpus.artifacts import select_extracted

PRIMARY_SOURCE_SHEET = "v3"


@dataclass
class Submission:
    submission_id: str
    student_id: str
    term: str
    lab_id: str
    lab_label: str
    text: str
    lab_description: str
    word_count: int
    image_count: int
    text_word_count: int = 0
    image_paths: list[str] = field(default_factory=list)
    criterion_scores: dict[str, float] = field(default_factory=dict)
    criterion_max: dict[str, float] = field(default_factory=dict)
    points_total: float | None = None
    grade: float | None = None
    comments: str | None = None

    @property
    def lab_key(self) -> str:
        """Stable (term, lab) key for rubric lookup. Uses lab_label, not lab_id."""
        return f"{self.term}_{slugify(self.lab_label)}"



_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Unicode ligature characters U+FB00 to U+FB06 and the letters they stand for.
_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}
_LIGATURE_CHARS = re.compile("[\ufb00-\ufb06]")


def _sanitise(text: str) -> str:
    """Clean PDF-extraction artefacts from prompt inputs.

    The extracted Markdown carries form-feed page breaks (U+000C) and other
    C0 control characters. Two things go wrong if they reach the model:
    the models quote them back inside the rationale, which is invalid JSON
    and fails the parse (observed in the template check, 16 Sep 2026), and
    they penalise "readability" for artefacts the student never produced.
    These characters are removed.

    The extraction also preserved typographic ligatures as single Unicode
    characters (U+FB00 to U+FB06) in 13 of the 135 evaluation submissions
    (scan of 27 Sep 2026). They are replaced by the letters they stand for,
    so the model reads "fi" where the expert read "fi" in the PDF; this
    changes the encoding, not the student's text (decision log, 2026-09-27).

    Newlines and tabs are kept; nothing else about the text is changed.
    """
    text = _CONTROL_CHARS.sub("", text)
    return _LIGATURE_CHARS.sub(lambda m: _LIGATURES[m.group()], text)


# Swiss matriculation number format NN-NNN-NNN (decision log, 2026-10-17).
_MATRICULATION_NUMBER = re.compile(r"\b\d{2}-\d{3}-\d{3}\b")
REDACTED_NUMBER = "[REDACTED_NUMBER]"


def _redact(text: str) -> str:
    """Replace numbers in matriculation-number format before they reach a prompt.

    The anonymisation check of 17 Oct 2026 found one such number that the
    dataset export had not redacted (decision log, 2026-10-17). It is replaced
    by the placeholder the export uses elsewhere. One token replaces one
    token, so word counts and the length filter are unaffected. The dataset
    in data/ is not changed. Applied to submission text only, not to task
    descriptions or knowledge-base text.
    """
    return _MATRICULATION_NUMBER.sub(REDACTED_NUMBER, text)


_IMAGE_LINK = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")


def image_paths_in(text: str, base_dir: str | Path) -> list[str]:
    """Image files linked in a submission text, in the order of their links.

    The paths are resolved against the directory of ``submission.md``. The
    text is the one the model receives (after ``select_extracted``), so an
    image appears only if its link is part of that text. A file linked twice
    is listed once, at its first link. A missing file raises, because a
    silently dropped image would change the input without a trace.
    """
    base = Path(base_dir)
    paths: list[str] = []
    for link in _IMAGE_LINK.findall(text):
        path = base / link
        if not path.is_file():
            raise FileNotFoundError(f"linked image not found: {path}")
        if str(path) not in paths:
            paths.append(str(path))
    return paths


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def _to_float(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(result) else result


def load_corpus(dataset_root: str | Path) -> list[Submission]:
    """Load every submission that has criterion-level expert grades."""
    root = Path(dataset_root)
    manifest = pd.read_csv(root / "dataset_manifest.csv")
    grades = pd.read_csv(root / "grades" / "grades_long.csv")

    # Rule 2: drop duplicate grade rows from the secondary sheet.
    grades = grades[grades["source_sheet"] == PRIMARY_SOURCE_SHEET]

    by_submission = {sid: g for sid, g in grades.groupby("submission_id")}
    submissions: list[Submission] = []

    for row in manifest.itertuples():
        rows = by_submission.get(row.submission_id)
        if rows is None:
            continue  # no expert grades -> not part of the evaluation corpus

        # Rule 3: submission.md is the canonical text unit.
        text_path = root / row.submission_path / "submission.md"
        if not text_path.exists():
            raise FileNotFoundError(f"missing submission text: {text_path}")
        text = select_extracted(
            _redact(_sanitise(text_path.read_text(encoding="utf-8")))
        ).text  # Rule 4

        # D1: the task description is part of every prompt, passed verbatim.
        # It sits one level above the student directory, per (term, lab_id).
        description_path = (
            root / row.submission_path
        ).parent / "lab_description.md"
        if not description_path.exists():
            raise FileNotFoundError(
                f"missing lab description: {description_path}"
            )
        lab_description = _sanitise(description_path.read_text(encoding="utf-8"))

        criteria = rows[rows["row_type"] == "criterion"]
        scores, maxima = {}, {}
        for c in criteria.itertuples():
            score = _to_float(c.value)
            if score is not None:
                scores[c.rubric_label] = score
                maxima[c.rubric_label] = float(c.max_points)

        def single(row_type: str):
            match = rows[rows["row_type"] == row_type]
            return match["value"].iloc[0] if len(match) else None

        comments = single("comments")
        submissions.append(
            Submission(
                submission_id=row.submission_id,
                student_id=row.student_id,
                term=row.term,
                lab_id=row.lab_id,
                lab_label=rows["lab_label"].iloc[0],  # Rule 1
                text=text,
                lab_description=lab_description,
                word_count=int(row.word_count),
                image_count=int(row.image_count),
                text_word_count=len(text.split()),
                image_paths=image_paths_in(text, text_path.parent),
                criterion_scores=scores,
                criterion_max=maxima,
                points_total=_to_float(single("points_total")),
                grade=_to_float(single("grade")),
                comments=None if comments is None or pd.isna(comments) else str(comments),
            )
        )
    return submissions


def filter_by_length(
    submissions: list[Submission], min_words: int = 1000, max_words: int | None = None
) -> tuple[list[Submission], list[Submission]]:
    """Split into (kept, excluded) by word count. No upper bound by default."""
    kept, excluded = [], []
    for s in submissions:
        too_short = s.word_count < min_words
        too_long = max_words is not None and s.word_count > max_words
        (excluded if (too_short or too_long) else kept).append(s)
    return kept, excluded


def filter_empty_text(
    submissions: list[Submission], min_text_words: int = 100
) -> tuple[list[Submission], list[Submission]]:
    """Exclude submissions whose text unit carries no essay.

    The length filter relies on the manifest word count. Where the
    submission.md itself is nearly empty, that figure describes a text the
    model would never see (26FS-STU-015-02-application-security: manifest
    1,293 words, file 39 words, artifact audit of 22 Sep 2026). Grading such
    a submission would compare the expert's judgement of a full report with
    the model's judgement of a heading, so it is excluded with its reason.
    """
    kept = [s for s in submissions if s.text_word_count >= min_text_words]
    excluded = [s for s in submissions if s.text_word_count < min_text_words]
    return kept, excluded


def filter_by_lab(submissions: list[Submission], lab_label: str) -> list[Submission]:
    """Restrict to one lab across all terms. Matches on lab_label, not lab_id."""
    target = slugify(lab_label)
    return [s for s in submissions if slugify(s.lab_label) == target]
