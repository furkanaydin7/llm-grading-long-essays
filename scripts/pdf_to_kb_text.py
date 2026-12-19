"""Convert a knowledge-base PDF into the text file the retriever indexes.

Usage:
    python scripts/pdf_to_kb_text.py <source.pdf> <target.md>

Prints the page count, the removed running headers and footers, and the
length of the result, so that the removal can be checked by eye.
"""
from __future__ import annotations

import sys
from pathlib import Path

from grading_pipeline.rag.kb_text import pdf_to_text


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    source, target = Path(argv[0]), Path(argv[1])
    text, removed, n_pages = pdf_to_text(source)
    target.write_text(text + "\n", encoding="utf-8")
    print(f"{source.name}: {n_pages} pages, {len(text):,} characters -> {target}")
    print(f"Removed recurring lines ({len(removed)}):")
    for line in removed:
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
