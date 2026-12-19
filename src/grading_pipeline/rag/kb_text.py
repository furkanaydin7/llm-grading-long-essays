"""Plain text of knowledge-base PDFs for the retriever.

The retriever indexes ``*.md`` and ``*.txt`` files with fixed-size chunks
(``rag/retriever.py``). PDF sources are therefore converted to text once, by
this versioned code, so that the knowledge base can be rebuilt from the
downloads listed in ``knowledge_base/*/SOURCES.md``.

Two things are removed, because they would otherwise reach the grading
prompt inside retrieved chunks without carrying content: running headers and
footers (lines that recur on at least half of the pages, page numbers
included), and the control and ligature characters already handled for
submissions by ``corpus.loader._sanitise``. Words divided at a line break are
rejoined (open item 77, rule in ``rejoin_hyphenated``), so that compounds
such as "mission-essential" keep their hyphen and syllable breaks such as
"moni-toring" lose it. For sources listed in ``INDEXED_SECTIONS`` only the
named part is kept (open item 92). Nothing else is changed; the text of each
page is kept in reading order.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from grading_pipeline.corpus.loader import _sanitise

_DIGITS = re.compile(r"\d+")
_ONLY_DIGITS = re.compile(r"^[#\s./-]+$")


EDGE = 2


def _edges(page: str) -> list[str]:
    """First and last EDGE non-empty lines of a page."""
    lines = [l for l in page.splitlines() if l.strip()]
    return lines[:EDGE] + lines[-EDGE:]


def _key(line: str) -> str:
    """Normalise a line so that page numbers and dates do not hide recurrence."""
    return _DIGITS.sub("#", " ".join(line.split()))


def strip_recurring_lines(pages: list[str], share: float = 0.5) -> tuple[list[str], list[str]]:
    """Remove running headers and footers.

    Only lines among the first or last ``EDGE`` non-empty lines of a page are
    candidates, so numbered content in the body ("Art. 7", "Measure 2") is
    never touched. A candidate is removed from the page edges when, with
    digits normalised, it recurs at an edge on at least ``share`` of the pages
    and has at least four characters or consists of digits only (page
    numbers). Applies only from three pages upwards. Returns the cleaned pages
    and the removed line patterns, for inspection.
    """
    if len(pages) < 3:
        return pages, []
    counts = Counter()
    for page in pages:
        counts.update({_key(l) for l in _edges(page)})
    threshold = max(2, share * len(pages))
    removed = {
        k for k, n in counts.items()
        if n >= threshold and (len(k) >= 4 or _ONLY_DIGITS.match(k))
    }
    cleaned = []
    for page in pages:
        lines = [l for l in page.splitlines() if l.strip()]
        n = len(lines)
        cleaned.append("\n".join(
            l for i, l in enumerate(lines)
            if not ((i < EDGE or i >= n - EDGE) and _key(l) in removed)
        ))
    return cleaned, sorted(removed)


_BROKEN = re.compile(r"([A-Za-z]*[a-z])-\n[ \t]*([a-z][A-Za-z]*)")
_WORD = re.compile(r"[A-Za-z]+")


def rejoin_hyphenated(text: str) -> tuple[str, list[str]]:
    """Rejoin words divided by a hyphen at a line break.

    Words elsewhere in the same text (case-insensitive) decide, in this order:
    (1) the joined word occurs: join without the hyphen; (2) both parts occur
    as words of their own, or the part before the break already follows a
    hyphen ("one-size-fits-"): keep the hyphen, since the break falls in a
    compound; (3) otherwise join without the hyphen, since a part that is no
    word marks a syllable break. Only a lower-case letter before the hyphen
    and a lower-case letter at the start of the next line qualify. Returns the
    text and the words joined with the hyphen kept, for inspection.
    """
    vocabulary = {w.lower() for w in _WORD.findall(_BROKEN.sub(" ", text))}
    kept: list[str] = []

    def join(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if (left + right).lower() in vocabulary:
            return left + right
        in_chain = m.start() > 0 and m.string[m.start() - 1] == "-"
        if in_chain or (left.lower() in vocabulary and right.lower() in vocabulary):
            kept.append(f"{left}-{right}")
            return f"{left}-{right}"
        return left + right

    return _BROKEN.sub(join, text), kept


# Parts of a source that are indexed, as (first heading, heading after the
# last line), matched as whole lines (open item 92). The criteria that draw on
# NIST CSF 2.0 refer to its Core (Functions, Categories, Subcategories) and to
# its Implementation Tiers (docs/rag_criteria.yaml), which are Appendices A and
# B; the introduction, the sections on Profiles and online resources, and the
# glossary are left out.
INDEXED_SECTIONS = {
    "NIST.CSWP.29.pdf": ("Appendix A. CSF Core", "Appendix C. Glossary"),
}


def extract_between(text: str, start: str, end: str) -> str:
    """Lines from the line equal to ``start`` up to the line equal to ``end``.

    Lines are compared after stripping whitespace, so table-of-contents
    entries ("Appendix A. CSF Core ....... 15") never match. The last match of
    ``start`` before ``end`` is used. Raises ``ValueError`` when either heading
    is missing, so that a changed source cannot pass unnoticed.
    """
    lines = text.splitlines()
    stripped = [l.strip() for l in lines]
    try:
        stop = stripped.index(end)
    except ValueError:
        raise ValueError(f"heading not found: {end!r}") from None
    starts = [i for i, l in enumerate(stripped[:stop]) if l == start]
    if not starts:
        raise ValueError(f"heading not found before {end!r}: {start!r}")
    return "\n".join(lines[starts[-1]:stop]).strip()


def pdf_to_text(path: Path) -> tuple[str, list[str], int]:
    """Text of a PDF without running headers and footers, words rejoined.

    Returns the text, the removed line patterns and the page count.
    """
    import pymupdf  # lazy import

    with pymupdf.open(path) as doc:
        pages = [page.get_text("text", sort=True) for page in doc]
    cleaned, removed = strip_recurring_lines(pages)
    text = "\n\n".join(p.strip() for p in cleaned if p.strip())
    text, _ = rejoin_hyphenated(_sanitise(text))
    if path.name in INDEXED_SECTIONS:
        text = extract_between(text, *INDEXED_SECTIONS[path.name])
    return text, removed, len(pages)
