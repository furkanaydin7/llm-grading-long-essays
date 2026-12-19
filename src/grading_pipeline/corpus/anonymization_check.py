"""Anonymisation pre-flight: MUST pass review before any cloud API call.

Heuristic scan for personal data in the essay corpus. This does not
replace a manual review; it produces a report of suspicious findings for
the researcher to inspect. Cloud runs are gated on this report having
been generated and reviewed (see CLAUDE.md, constraint 5).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "matriculation_number": re.compile(r"\b\d{2}-\d{3}-\d{3}\b|\b\d{7,9}\b"),
    "phone": re.compile(r"\+41[\s\d]{9,13}|\b0\d{2}\s?\d{3}\s?\d{2}\s?\d{2}\b"),
    # Open item 147: Markdown emphasis may enclose the label (**Name**: X)
    # or the separator (**Author:** X), so it is skipped on both sides of
    # the separator and the snippet starts at the declared value. Letter
    # and digit lookarounds replace \b, because "_" is a word character and
    # \b would miss __Name__. A single underscore after a letter or digit
    # still excludes identifiers such as container_name.
    "name_declaration": re.compile(
        r"(?i)(?<![a-z0-9])(?<![a-z0-9]_)(name|author|verfasst von|student)(?![a-z0-9])"
        r"(?:\*\*|__)?\s*[:\-]"
        r"\s*(?:\*\*|__)?\s*\S+"
    ),
    "url_personal": re.compile(r"linkedin\.com/in/\S+|github\.com/\S+"),
}


def scan_file(path: Path) -> list[tuple[str, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    findings = []
    for label, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            findings.append((label, match.group(0)))
    return findings


def main(corpus_dir: str) -> int:
    essays = sorted(Path(corpus_dir).glob("**/submission.md"))
    if not essays:
        # An empty scan must not look like a clean corpus.
        print(f"No submission.md found under {corpus_dir}; check the corpus path.",
              file=sys.stderr)
        return 2
    total = 0
    for path in essays:
        findings = scan_file(path)
        if findings:
            total += len(findings)
            print(f"\n{path}:")
            for label, snippet in findings:
                print(f"  [{label}] {snippet[:80]}")
    print(f"\nScanned {len(essays)} files, {total} findings.")
    print("Review every finding manually before any cloud API run.")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "corpus/essays"))
