"""Rebuild the knowledge-base text files from the stored sources, offline.

Re-renders every file the retriever indexes from what is already kept in
``knowledge_base/*/_source/``: the NVD API responses (``*.nvd.json``), the
vendor advisory pages (``*_vendor-advisory.html``) and the three GRC PDFs.
Nothing is downloaded, so a rebuild after a change to ``rag/nvd.py``,
``rag/advisory.py`` or ``rag/kb_text.py`` (open item 77) does not depend on
the current state of the source websites. The CWE and OWASP files are not
touched.

Usage:
    PYTHONPATH=src python3 scripts/rebuild_kb_text.py [<knowledge_base_dir>]

Prints one line per file with its old and new length, the advisory lines
removed as boilerplate, and the words in the PDFs rejoined with their hyphen
kept, so that each correction can be checked by eye.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from grading_pipeline.rag.advisory import (
    MIN_CHARACTERS,
    _restore_github_fields,
    html_to_text,
    strip_boilerplate,
)
from grading_pipeline.rag.kb_text import pdf_to_text, rejoin_hyphenated
from grading_pipeline.rag.nvd import render_markdown

GRC_PDFS = {
    "NIST.CSWP.29.pdf": "nist_csf_2.0.md",
    "fedlex_235.1_en.pdf": "nfadp.md",
    "empfehlungen_cybersicherheit_gesundheitssektor_en.pdf": "ncsc_healthcare_2022.md",
}
_SOURCE_LINE = re.compile(r"^Source: (\S+)$", re.MULTILINE)


def _write(target: Path, text: str) -> None:
    old = len(target.read_text(encoding="utf-8")) if target.exists() else 0
    target.write_text(text, encoding="utf-8")
    print(f"  {target.name}: {old:,} -> {len(text):,} characters")


def rebuild_nvd(kb: Path) -> None:
    print("NVD entries")
    for raw in sorted((kb / "_source").glob("CVE-*.nvd.json")):
        cve_id = raw.name.removesuffix(".nvd.json")
        _write(kb / f"{cve_id}.md", render_markdown(json.loads(raw.read_text(encoding="utf-8"))))


def rebuild_advisories(kb: Path) -> None:
    import trafilatura  # lazy import, as in rag/advisory.py

    print("Vendor advisories")
    for raw in sorted((kb / "_source").glob("CVE-*_vendor-advisory.html")):
        cve_id = raw.name.removesuffix("_vendor-advisory.html")
        target = kb / f"{cve_id}_vendor-advisory.md"
        match = _SOURCE_LINE.search(target.read_text(encoding="utf-8")) if target.exists() else None
        if match is None:
            print(f"  {target.name}: no Source line in the existing file, skipped")
            continue
        html = raw.read_text(encoding="utf-8", errors="replace")
        text = html_to_text(html, cve_id, match.group(1))
        _write(target, text)
        if len(text) < MIN_CHARACTERS:
            print("    <-- TOO SHORT, check")
        body = trafilatura.extract(html, include_tables=True, include_links=False,
                                   include_comments=False, favor_recall=True) or ""
        _, removed = strip_boilerplate(body)
        for line in removed:
            print(f"    removed: {line[:100]}")


def rebuild_pdfs(kb: Path) -> None:
    print("GRC PDFs")
    for pdf, name in GRC_PDFS.items():
        source = kb / "_source" / pdf
        if not source.exists():
            print(f"  {pdf}: not found, skipped")
            continue
        text, _, _ = pdf_to_text(source)
        _write(kb / name, text + "\n")
        from grading_pipeline.corpus.loader import _sanitise
        import pymupdf

        with pymupdf.open(source) as doc:
            raw = _sanitise("\n".join(p.get_text("text", sort=True) for p in doc))
        _, kept = rejoin_hyphenated(raw)
        print(f"    rejoined with hyphen kept: {', '.join(sorted(set(kept))) or 'none'}")


def main(argv: list[str]) -> int:
    root = Path(argv[0]) if argv else Path("knowledge_base")
    rebuild_nvd(root / "appsec")
    rebuild_advisories(root / "appsec")
    rebuild_pdfs(root / "grc")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
