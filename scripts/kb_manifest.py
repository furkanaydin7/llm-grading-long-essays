"""Write or check the MANIFEST.sha256 of each knowledge base (K5).

The knowledge bases are not versioned, and their sources change, so the
SHA-256 of every reference file is recorded in a versioned list. The
retriever refuses to load a knowledge base that differs from its list, and
the SHA-256 of the list enters the provenance of every RAG result (decision
log 2026-11-12).

Usage, from the repository root:
    python scripts/kb_manifest.py            # write the lists
    python scripts/kb_manifest.py --check    # compare, exit 1 on a difference
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from grading_pipeline.rag.retriever import MANIFEST_NAME, check_manifest, manifest_text

KB_ROOT = Path("knowledge_base")


def knowledge_bases(root: Path = KB_ROOT) -> list[Path]:
    """Every directory of the knowledge-base root that has a SOURCES.md."""
    return sorted(p.parent for p in root.glob("*/SOURCES.md"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--root", type=Path, default=KB_ROOT)
    args = parser.parse_args(argv)
    bases = knowledge_bases(args.root)
    if not bases:
        print(f"No knowledge base with SOURCES.md under {args.root}")
        return 1
    status = 0
    for base in bases:
        if args.check:
            try:
                digest = check_manifest(base)
                print(f"{base}: OK ({digest})")
            except ValueError as exc:
                print(exc)
                status = 1
        else:
            text = manifest_text(base)
            (base / MANIFEST_NAME).write_text(text, encoding="utf-8")
            print(f"{base}: {len(text.splitlines())} files written to {MANIFEST_NAME}")
    return status


if __name__ == "__main__":
    sys.exit(main())
