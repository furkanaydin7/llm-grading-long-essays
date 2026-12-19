"""Select one text representation per artifact in a submission.md.

Submissions uploaded as PDF or spreadsheet carry each artifact twice: first
under a heading that names the upload type, then under a bare heading as the
extracted text. Submissions uploaded as Markdown carry it once. The
extracted representation is graded, because grading the original files would
need a further extraction or document-understanding step, a model capability
outside the comparison of grading architectures (decision log, 2026-09-27).
This module applies that rule deterministically.

Observed layouts (corpus inspection, 19 Sep 2026):

    ## artifact_001 (pdf)      <- original representation (```text block)
    # artifact_001             <- extracted representation
    ## Extracted text

    ## artifact_001 (xlsx)     <- raw tab-separated sheet dump
    # artifact_001             <- extracted representation (Markdown table)
    ## Sheet: Tabelle1

    ## artifact_001 (md)       <- single representation, no second heading

Only the exact marker lines are recognised, so headings inside a student's
own Markdown (``# Lab: Classification``) are never mistaken for markers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ORIGINAL = re.compile(r"^## (artifact_\d+) \(([^)]+)\)\s*$")
EXTRACTED = re.compile(r"^# (artifact_\d+)\s*$")


@dataclass
class ArtifactReport:
    artifact_id: str
    upload_type: str | None
    kept: str                      # "extracted" or "original"
    words_original: int = 0
    words_extracted: int = 0
    overlap: float | None = None   # word-set Jaccard, both present only


@dataclass
class SelectionResult:
    text: str
    artifacts: list[ArtifactReport] = field(default_factory=list)


_WORD = re.compile(r"[A-Za-z0-9ÄÖÜäöüß]+")
_WRAPPER = re.compile(r"^(```|## Extracted text|## Sheet:|===== Sheet:)")


def _content_only(body: str) -> str:
    """Drop the wrapper lines each representation adds around the content.

    Code fences, the ``## Extracted text`` and ``## Sheet:`` subheadings and
    the ``===== Sheet:`` banner of the raw dump are packaging, not content,
    and would otherwise count as a difference between the two versions.
    """
    return "\n".join(l for l in body.splitlines() if not _WRAPPER.match(l.strip()))



def _jaccard(a: str, b: str) -> float:
    """Word-set overlap, ignoring punctuation and table syntax.

    The two representations of a spreadsheet differ in layout (tab-separated
    dump versus Markdown table), so raw tokens would register pipes and
    dashes as content differences. Only alphanumeric word forms are compared.
    """
    sa = set(w.lower() for w in _WORD.findall(_content_only(a)))
    sb = set(w.lower() for w in _WORD.findall(_content_only(b)))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def select_extracted(text: str) -> SelectionResult:
    lines = text.splitlines(keepends=True)
    markers: list[tuple[int, str, str, str | None]] = []  # (line, kind, id, type)
    for i, line in enumerate(lines):
        m = ORIGINAL.match(line)
        if m:
            markers.append((i, "original", m.group(1), m.group(2)))
            continue
        m = EXTRACTED.match(line)
        if m:
            markers.append((i, "extracted", m.group(1), None))

    if not markers:
        return SelectionResult(text=text)

    header = "".join(lines[: markers[0][0]])
    bodies: dict[str, dict[str, str]] = {}
    types: dict[str, str | None] = {}
    order: list[str] = []
    for n, (start, kind, aid, utype) in enumerate(markers):
        end = markers[n + 1][0] if n + 1 < len(markers) else len(lines)
        body = "".join(lines[start + 1 : end])
        bodies.setdefault(aid, {})[kind] = body
        if utype is not None:
            types[aid] = utype
        if aid not in order:
            order.append(aid)

    out = [header]
    reports: list[ArtifactReport] = []
    for aid in order:
        parts = bodies[aid]
        orig, extr = parts.get("original"), parts.get("extracted")
        # Extracted first, as directed by the supervisor. The one exception is
        # an extracted section without any words while the original carries
        # text: then the extraction failed and the original is the only
        # textual content there is.
        use_extracted = extr is not None and not (
            not _WORD.search(_content_only(extr)) and orig and _WORD.search(_content_only(orig))
        )
        kept_body = extr if use_extracted else orig
        kept = "extracted" if use_extracted else "original"
        label = types.get(aid)
        heading = f"## {aid} ({label})\n" if label else f"## {aid}\n"
        out.append(heading + kept_body)
        reports.append(
            ArtifactReport(
                artifact_id=aid,
                upload_type=label,
                kept=kept,
                words_original=len(orig.split()) if orig else 0,
                words_extracted=len(extr.split()) if extr else 0,
                overlap=_jaccard(orig, extr) if orig and extr else None,
            )
        )
    return SelectionResult(text="".join(out), artifacts=reports)
