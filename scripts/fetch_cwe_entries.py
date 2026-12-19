"""Write CWE entries into the Application Security knowledge base.

Usage:
    python scripts/fetch_cwe_entries.py <kb_dir> <id> [<id> ...]

Downloads the CWE catalogue to ``<kb_dir>/_source/cwec_latest.xml.zip`` unless
it is already there, writes ``<kb_dir>/CWE-<id>.md`` for each identifier and
prints the catalogue version for knowledge_base/appsec/SOURCES.md.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from grading_pipeline.rag.cwe import (
    CWE_XML_URL,
    find_weakness,
    load_catalog,
    render_markdown,
)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    kb_dir = Path(argv[0])
    archive = kb_dir / "_source" / "cwec_latest.xml.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        request = urllib.request.Request(
            CWE_XML_URL, headers={"User-Agent": "grading-pipeline knowledge-base build"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            archive.write_bytes(response.read())
    root = load_catalog(archive)
    version = root.get("Version", "unknown")
    print(f"CWE catalogue version {version}, dated {root.get('Date', 'unknown')}")
    for raw in argv[1:]:
        cwe_id = int(raw.upper().removeprefix("CWE-"))
        text = render_markdown(find_weakness(root, cwe_id), version)
        (kb_dir / f"CWE-{cwe_id}.md").write_text(text, encoding="utf-8")
        print(f"CWE-{cwe_id}: {len(text):,} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
