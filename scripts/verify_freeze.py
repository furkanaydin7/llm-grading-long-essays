"""Verify that every result file's provenance.git_commit matches the freeze
tag's commit -- the check behind the claim, needed for Chapter 5, that every
main-run result comes from one frozen code state (CLAUDE.md, constraint 4).

Before the freeze (Phase 6) the tag does not exist yet; the script then
reports that and exits 0, so it is safe to run at any point, including
against an empty results/ directory.

In addition the script gates the freeze on the backlog: if any row in
docs/open_items.md is due before the freeze and still open or in progress,
it exits non-zero, so a pending change to schemas, provenance or prompts
cannot pass the tag unnoticed.

Usage:
    python scripts/verify_freeze.py [results_dir]
        [--tag experiment-freeze-v1]
        [--open-items docs/open_items.md] [--milestone "before freeze"]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def resolve_commit(revision: str) -> str | None:
    """Dereference a tag (or any revision) to its commit hash."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", f"{revision}^{{commit}}"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except subprocess.CalledProcessError:
        return None


def check(results_dir: Path, tag: str) -> int:
    tag_commit = resolve_commit(tag)
    if tag_commit is None:
        print(
            f"Tag '{tag}' does not exist yet -- nothing to verify "
            "(expected before the Phase 6 freeze)."
        )
        return 0

    files = sorted(results_dir.glob("**/*.json"))
    if not files:
        print(f"No result files under {results_dir} -- nothing to verify.")
        return 0

    violations: list[tuple[Path, str | None]] = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        commit = data.get("provenance", {}).get("git_commit")
        if commit != tag_commit:
            violations.append((path, commit))

    print(f"Tag '{tag}' -> {tag_commit}")
    print(f"Checked {len(files)} result file(s).")

    if violations:
        print(f"\n{len(violations)} result(s) do NOT match the freeze commit:")
        for path, commit in violations:
            print(f"  {path}: {commit}")
        return 1

    print("All results match the freeze commit.")
    return 0


BLOCKING_STATUSES = {"open", "in progress"}


def parse_open_items(path: Path) -> list[dict[str, str]]:
    """Parse the markdown table in docs/open_items.md into a list of rows.

    Only the first table in the file is read; anything outside it (prose,
    the rules section) is ignored. Column order is taken from the header
    row, so adding a column does not break the check.
    """
    rows: list[dict[str, str]] = []
    header: list[str] | None = None

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            if header is not None:
                break  # table finished
            continue

        cells = [cell.strip() for cell in stripped.strip("|").split("|")]

        if header is None:
            header = [cell.lower() for cell in cells]
            continue

        if all(set(cell) <= {"-", ":", " "} for cell in cells):
            continue  # separator row

        rows.append(dict(zip(header, cells)))

    return rows


def check_open_items(path: Path, milestone: str = "before freeze") -> int:
    """Fail if any open item is due before the freeze.

    Constraint 4 in CLAUDE.md requires the code state to be frozen before the
    first main run. An item that changes schemas, provenance or prompts after
    the tag would invalidate that claim, so the freeze is gated on the backlog
    being clear for this milestone.
    """
    if not path.exists():
        print(f"No backlog at {path} -- open-items check skipped.")
        return 0

    rows = parse_open_items(path)
    if not rows:
        print(f"No table rows found in {path} -- open-items check skipped.")
        return 0

    blocking = [
        row
        for row in rows
        if milestone in row.get("due", "").lower()
        and row.get("status", "").lower() in BLOCKING_STATUSES
    ]

    print(f"Backlog {path}: {len(rows)} item(s), milestone '{milestone}'.")

    if blocking:
        print(f"\n{len(blocking)} item(s) due '{milestone}' are not yet done:")
        for row in blocking:
            print(f"  [{row.get('#', '?')}] {row.get('item', '')} "
                  f"-> {row.get('target', '')} ({row.get('status', '')})")
        return 1

    print(f"No open items due '{milestone}'.")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", nargs="?", default="results")
    parser.add_argument("--tag", default="experiment-freeze-v1")
    parser.add_argument("--open-items", default="docs/open_items.md")
    parser.add_argument("--milestone", default="before freeze")
    args = parser.parse_args(argv)
    status = check(Path(args.results_dir), args.tag)
    print()
    status = max(status, check_open_items(Path(args.open_items), args.milestone))
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
