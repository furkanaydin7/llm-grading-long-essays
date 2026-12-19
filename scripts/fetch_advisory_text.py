"""Write a vendor advisory into the Application Security knowledge base.

Usage:
    python scripts/fetch_advisory_text.py <kb_dir> <CVE-ID> <url> [<saved.html>]

Without <saved.html> the page is downloaded. With it, a page saved from the
browser is used instead (for sites that refuse scripted downloads or build
their content by script); <url> is then recorded as the source only.

Writes <kb_dir>/<CVE-ID>_vendor-advisory.md and keeps the HTML as
<kb_dir>/_source/<CVE-ID>_vendor-advisory.html. Prints the length and the
opening lines; a result under 500 characters is flagged.
"""
from __future__ import annotations

import sys
from pathlib import Path

from grading_pipeline.rag.advisory import MIN_CHARACTERS, download_html, html_to_text


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        print(__doc__)
        return 2
    kb_dir, cve_id, url = Path(argv[0]), argv[1].upper(), argv[2]
    if len(argv) == 4:
        html = Path(argv[3]).read_text(encoding="utf-8", errors="replace")
    else:
        html = download_html(url)
    (kb_dir / "_source").mkdir(parents=True, exist_ok=True)
    (kb_dir / "_source" / f"{cve_id}_vendor-advisory.html").write_text(html, encoding="utf-8")
    text = html_to_text(html, cve_id, url)
    target = kb_dir / f"{cve_id}_vendor-advisory.md"
    target.write_text(text, encoding="utf-8")
    flag = "  <-- TOO SHORT, check" if len(text) < MIN_CHARACTERS else ""
    print(f"{cve_id}: {len(text):,} characters -> {target}{flag}")
    for line in text.splitlines()[4:8]:
        print(f"    {line[:110]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
