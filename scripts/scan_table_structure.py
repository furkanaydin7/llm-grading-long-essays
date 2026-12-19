"""Measure whether table structure survives the extraction (open item 27).

In the template check, models deducted marks under structure criteria where a
table from a PDF or Word upload reached them as unordered text. This script
measures how often that can happen in the evaluation corpus. For every
artifact it compares the representation the model receives (the kept one,
chosen exactly as the loader does) with the other representation, and counts
four signals of table structure:

    md_table   lines of a Markdown table ("| a | b |")
    tab        lines with at least two tab-separated cells
    aligned    lines with at least two gaps of three or more spaces (columns
               kept as whitespace)
    cell_runs  runs of at least 8 consecutive short lines (at most 4 words,
               no list marker, no image link): the typical trace of a table
               flattened into one cell per line

A table counts as "kept" when the model text of an artifact shows md_table,
tab or aligned structure, and as "suspected flattened" when it shows cell
runs instead. Cell runs are a heuristic; the examples printed at the end are
meant to be checked by eye.

Usage:
    python scripts/scan_table_structure.py <dataset_root>
        [--all] [--csv data/table_structure.csv] [--examples 10]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from grading_pipeline.corpus.artifacts import EXTRACTED, ORIGINAL, select_extracted
from grading_pipeline.corpus.loader import (
    _sanitise,
    filter_by_length,
    filter_empty_text,
    load_corpus,
)

MD_TABLE = re.compile(r"^\s*\|.*\|\s*$")
MD_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}")
ALIGNED_GAP = re.compile(r"\S {3,}(?=\S)")
IMAGE_LINE = re.compile(r"^\s*!\[")
LIST_MARKER = re.compile(r"^\s*([-*\u2022\u25aa\u25cf\uf0b7o]\s|\d+[.)]\s)")
WRAPPER = re.compile(r"^(```|## Extracted text|## Sheet:|===== Sheet:)")
MIN_RUN = 8


def split_artifacts(text: str) -> tuple[dict[str, dict[str, str]], dict[str, str | None]]:
    """Bodies per artifact and representation, parsed with the loader's markers."""
    lines = text.splitlines()
    markers = []
    for i, line in enumerate(lines):
        m = ORIGINAL.match(line)
        if m:
            markers.append((i, "original", m.group(1), m.group(2)))
            continue
        m = EXTRACTED.match(line)
        if m:
            markers.append((i, "extracted", m.group(1), None))
    bodies: dict[str, dict[str, str]] = {}
    types: dict[str, str | None] = {}
    for n, (start, kind, aid, utype) in enumerate(markers):
        end = markers[n + 1][0] if n + 1 < len(markers) else len(lines)
        body = "\n".join(l for l in lines[start + 1 : end] if not WRAPPER.match(l.strip()))
        bodies.setdefault(aid, {})[kind] = body
        if utype is not None:
            types[aid] = utype
    return bodies, types


def cell_runs(body: str) -> list[list[str]]:
    """Runs of at least MIN_RUN consecutive short, non-list lines (blank lines ignored)."""
    runs, current = [], []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        short = (
            len(stripped.split()) <= 4
            and not stripped.startswith("#")
            and not LIST_MARKER.match(line)
            and not MD_TABLE.match(line)
            and not IMAGE_LINE.match(line)
        )
        if short:
            current.append(stripped)
            continue
        if len(current) >= MIN_RUN:
            runs.append(current)
        current = []
    if len(current) >= MIN_RUN:
        runs.append(current)
    return runs


def measure(body: str | None) -> dict:
    if not body:
        return {"md_table": 0, "tab": 0, "aligned": 0, "cell_runs": 0}
    lines = body.splitlines()
    return {
        "md_table": sum(1 for l in lines if MD_TABLE.match(l) and not MD_SEPARATOR.match(l)),
        "tab": sum(1 for l in lines if l.count("\t") >= 2),
        "aligned": sum(1 for l in lines if len(ALIGNED_GAP.findall(l)) >= 2),
        "cell_runs": len(cell_runs(body)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_root")
    parser.add_argument("--all", action="store_true",
                        help="scan all 239 submissions instead of the evaluation corpus")
    parser.add_argument("--csv", help="write per-artifact results to this CSV file")
    parser.add_argument("--examples", type=int, default=10,
                        help="number of suspected flattened tables to print")
    args = parser.parse_args()

    root = Path(args.dataset_root)
    submissions = load_corpus(root)
    if not args.all:
        submissions, _ = filter_by_length(submissions)
        submissions, _ = filter_empty_text(submissions)
    manifest = pd.read_csv(root / "dataset_manifest.csv").set_index("submission_id")

    rows, examples = [], []
    for s in submissions:
        raw = _sanitise((root / manifest.loc[s.submission_id, "submission_path"]
                         / "submission.md").read_text(encoding="utf-8"))
        bodies, types = split_artifacts(raw)
        if not bodies:  # no artifact markers: the whole text is one unit
            bodies, types = {"text": {"original": raw}}, {"text": None}
        kept = {a.artifact_id: a.kept for a in select_extracted(raw).artifacts}
        for aid, parts in bodies.items():
            kept_kind = kept.get(aid, "original" if "original" in parts else "extracted")
            other_kind = "original" if kept_kind == "extracted" else "extracted"
            model = measure(parts.get(kept_kind))
            other = measure(parts.get(other_kind))
            structured = model["md_table"] + model["tab"] + model["aligned"] > 0
            other_structured = other["md_table"] + other["tab"] + other["aligned"] > 0
            rows.append({
                "submission_id": s.submission_id, "term": s.term, "lab_label": s.lab_label,
                "artifact_id": aid, "upload_type": types.get(aid) or "none",
                "kept": kept_kind,
                **{f"model_{k}": v for k, v in model.items()},
                **{f"other_{k}": v for k, v in other.items()},
                "table_kept": structured,
                "suspected_flattened": model["cell_runs"] > 0,
                "structure_only_in_other": other_structured and not structured,
            })
            if model["cell_runs"] and len(examples) < args.examples:
                run = cell_runs(parts[kept_kind])[0]
                examples.append((s.submission_id, aid, types.get(aid), run))

    df = pd.DataFrame(rows)
    per_sub = df.groupby(["submission_id", "term", "lab_label"]).agg(
        table_kept=("table_kept", "any"),
        suspected_flattened=("suspected_flattened", "any"),
        structure_only_in_other=("structure_only_in_other", "any"),
    ).reset_index()

    scope = "all submissions" if args.all else "evaluation corpus"
    print(f"Scope: {scope}, n = {len(per_sub)} submissions, {len(df)} artifacts")
    print("Artifacts by upload type and kept representation:")
    print(df.groupby(["upload_type", "kept"]).size().to_string())
    print()
    print(f"Submissions with a table kept in the model text: {int(per_sub.table_kept.sum())}")
    print(f"Submissions with a suspected flattened table:     {int(per_sub.suspected_flattened.sum())}")
    print(f"Submissions with table structure only in the representation NOT passed: "
          f"{int(per_sub.structure_only_in_other.sum())}\n")

    by_lab = per_sub.groupby(["term", "lab_label"]).agg(
        n=("submission_id", "size"),
        table_kept=("table_kept", "sum"),
        suspected_flattened=("suspected_flattened", "sum"),
        structure_only_in_other=("structure_only_in_other", "sum"),
    ).reset_index()
    print(by_lab.to_string(index=False))

    print("\nSuspected flattened tables (check by eye: table, or ordinary short lines?):")
    for sid, aid, utype, run in examples:
        preview = " / ".join(run[:8])
        print(f"  {sid} {aid} ({utype}), {len(run)} lines: {preview}")

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nPer-artifact results written to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
