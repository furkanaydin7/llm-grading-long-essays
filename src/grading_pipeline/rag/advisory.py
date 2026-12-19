"""Vendor advisories as knowledge-base text.

Advisory pages are taken from their HTML, not from a printed or exported PDF:
browser exports cut long pages off. The main text is extracted with
trafilatura, which drops navigation, cookie notices and footers; tables are
kept. The raw HTML is stored beside the text for provenance, and the text file
is named ``<CVE-ID>_vendor-advisory.md`` so that the D6c tag applies.

Three kinds of boilerplate are removed from every advisory, whichever vendor
issued it (open item 77): legal disclaimers, notices on downloading software
and obtaining support, and revision histories (a "Timeline" or "Revision
History" heading with the dated lines that follow it, or a revision table).
They describe the publication, not the vulnerability, as the change history
left out of the NVD entries does (``rag/nvd.py``).
"""
from __future__ import annotations

import re
import urllib.request
from html.parser import HTMLParser

from grading_pipeline.corpus.loader import _sanitise

MIN_CHARACTERS = 500  # below this the page was most likely rendered by script


def download_html(url: str, timeout: int = 60) -> str:
    request = urllib.request.Request(
        url, headers={"User-Agent": "grading-pipeline knowledge-base build"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


GITHUB_FIELDS = ("Package", "Affected versions", "Patched versions")


class _HeaderFieldParser(HTMLParser):
    """Collect the values listed under the GitHub advisory header fields.

    The fields are ``<h2>`` labels followed by one ``<div>`` per value. Values
    are collected from a label up to the next ``<h2>``.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.fields: dict[str, list[str]] = {}
        self._in_h2 = False
        self._h2_text = ""
        self._current: str | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "h2":
            self._in_h2, self._h2_text, self._current = True, "", None

    def handle_endtag(self, tag):
        if tag == "h2" and self._in_h2:
            self._in_h2 = False
            label = " ".join(self._h2_text.split())
            if label in GITHUB_FIELDS and label not in self.fields:
                self._current = label
                self.fields[label] = []

    def handle_data(self, data):
        if self._in_h2:
            self._h2_text += data
        elif self._current is not None and data.strip():
            self.fields[self._current].append(" ".join(data.split()))


def github_advisory_fields(html: str) -> dict[str, list[str]]:
    """Package, affected and patched versions of a GitHub security advisory."""
    parser = _HeaderFieldParser()
    parser.feed(html)
    return {k: v for k, v in parser.fields.items() if v}


def _restore_github_fields(body: str, html: str) -> str:
    """Fill in header values that the main-text extraction dropped (open item 78).

    trafilatura can keep the three labels of a GitHub advisory header but drop
    their values. Only when the labels appear as consecutive lines without
    values are they replaced by ``label: values``; otherwise the body is
    returned unchanged.
    """
    empty = "\n".join(GITHUB_FIELDS)
    if empty not in body:
        return body
    fields = github_advisory_fields(html)
    if not fields:
        return body
    filled = "\n".join(
        f"{label}: {', '.join(fields[label])}" if label in fields else label
        for label in GITHUB_FIELDS
    )
    return body.replace(empty, filled, 1)


# Lines that begin with one of these (after an optional list marker) are
# boilerplate and are dropped whole.
BOILERPLATE_STARTS = (
    "legal disclaimer",
    "software downloads and technical support",
    "version description section status date",
)
HISTORY_HEADINGS = ("timeline", "revision history")
_DATED = re.compile(r"^\d{4}-\d{2}-\d{2}\b")


def _bare(line: str) -> str:
    return re.sub(r"^[-*]\s+", "", line.strip()).lower()


def strip_boilerplate(body: str) -> tuple[str, list[str]]:
    """Remove disclaimers, download notices and revision histories.

    Returns the cleaned body and the removed lines, for inspection.
    """
    kept, removed = [], []
    in_history = False
    for line in body.splitlines():
        bare = _bare(line)
        if in_history and _DATED.match(bare):
            removed.append(line)
            continue
        in_history = False
        if bare.rstrip(":") in HISTORY_HEADINGS:
            in_history = True
            removed.append(line)
        elif bare.startswith(BOILERPLATE_STARTS):
            removed.append(line)
        else:
            kept.append(line)
    return "\n".join(kept).strip(), removed


def html_to_text(html: str, cve_id: str, source: str) -> str:
    """Main text of an advisory page with a provenance line, or '' if none."""
    import trafilatura  # lazy import

    body = trafilatura.extract(
        html, include_tables=True, include_links=False, include_comments=False,
        favor_recall=True,
    ) or ""
    body = _restore_github_fields(_sanitise(body).strip(), html)
    body, _ = strip_boilerplate(body)
    if not body:
        return ""
    return f"# Vendor advisory for {cve_id}\n\nSource: {source}\n\n{body}\n"
