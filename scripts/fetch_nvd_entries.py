"""Fetch NVD entries into the Application Security knowledge base.

Usage:
    python scripts/fetch_nvd_entries.py <kb_dir> <CVE-ID> [<CVE-ID> ...]

Writes ``<kb_dir>/<CVE-ID>.md`` (indexed by the retriever) and
``<kb_dir>/_source/<CVE-ID>.nvd.json`` (raw response, not indexed), and prints
the CWE identifiers per CVE for knowledge_base/appsec/SOURCES.md. Waits six
seconds between requests to stay within the public NVD rate limit.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from grading_pipeline.rag.nvd import cwe_ids, fetch_cve, render_markdown


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    kb_dir = Path(argv[0])
    (kb_dir / "_source").mkdir(parents=True, exist_ok=True)
    for i, cve_id in enumerate(argv[1:]):
        if i:
            time.sleep(6)
        response = fetch_cve(cve_id)
        (kb_dir / "_source" / f"{cve_id}.nvd.json").write_text(
            json.dumps(response, indent=2), encoding="utf-8"
        )
        text = render_markdown(response)
        (kb_dir / f"{cve_id}.md").write_text(text, encoding="utf-8")
        cwes = ", ".join(cwe_ids(response)) or "none"
        print(f"{cve_id}: {len(text):,} characters, weaknesses: {cwes}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
