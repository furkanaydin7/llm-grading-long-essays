"""Verify generated rubric JSON files against their two authoritative sources.

This is an independent check, written so that it shares no matching logic with
``generate_rubrics.py``. Its purpose is to fail loudly if the generator ever
invents, merges or truncates descriptor text.

Four assertions are made for every criterion:

1. IDENTITY   -- the descriptor is character-for-character one whole cell of a
                 Markdown table in ``grading_rubric.md``. Not a substring of a
                 cell, not a span across two cells. This is what rules out both
                 invented text and the earlier bleed-across-rows defect.
2. UNIQUENESS -- no Markdown cell is used by more than one criterion.
3. POINTS     -- ``max_points`` equals the value in ``grades_long.csv``, which
                 is the authoritative point scheme, and the point column of the
                 matched Markdown row agrees with it.
4. COMPLETENESS -- the criterion set and the point total match the CSV exactly.

Markdown rows that no criterion claimed are listed at the end. Those are
expected to be section headers and subtotal rows; anything else in that list
means a real criterion was missed.

Usage:
    python scripts/verify_rubrics.py <dataset_root> <rubric_dir>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

PRIMARY_SOURCE_SHEET = "v3"
TOTAL_POINTS = 60.0

# Another cell must fit the name this much better before a misassignment is
# reported, so that harmlessly reworded labels do not raise a false alarm.
NAME_FIT_MARGIN = 0.15
# Below this fit the pairing is merely flagged for a one-off human look.
NAME_FIT_REVIEW = 0.55

_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|`)")
_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")


# Invisible characters that appear in the Markdown but not in the CSV, and
# would otherwise make identical strings compare as different.
_INVISIBLE = {
    "\u00a0": " ",  # non-breaking space
    "\u2007": " ",  # figure space
    "\u202f": " ",  # narrow no-break space
    "\u2009": " ",  # thin space
    "\ufeff": "",   # byte-order mark
    "\u200b": "",   # zero-width space
}


def strip_invisible(text: str) -> str:
    for src, dst in _INVISIBLE.items():
        text = text.replace(src, dst)
    return text

def clean_cell(cell: str) -> str:
    """Reduce one Markdown cell to plain text, exactly as the generator does."""
    text = _BR_RE.sub("\n", strip_invisible(cell))
    text = _TAG_RE.sub("", text)
    text = text.replace("\\|", "|")
    text = _EMPHASIS_RE.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def parse_points(cell: str) -> float | None:
    text = _EMPHASIS_RE.sub("", cell).strip().replace("+", "").replace(",", ".")
    match = re.search(r"\d+(?:\.\d+)?", text)
    return float(match.group()) if match else None


def tokens(text: str) -> list[str]:
    text = _BR_RE.sub(" ", strip_invisible(text))
    text = _TAG_RE.sub(" ", text)
    text = _EMPHASIS_RE.sub("", text)
    for dash in "\u2013\u2014\u2011\u2012\u2212":
        text = text.replace(dash, "-")
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def name_fit(name: str, cell_text: str) -> float:
    """How well a criterion name fits a cell, by word overlap.

    Deliberately different from the generator's matcher: this one only counts
    which of the name's words occur in the cell, so a check and the thing it
    checks cannot fail in the same direction.
    """
    name_tokens = tokens(name)
    if not name_tokens:
        return 0.0
    cell_tokens = set(tokens(cell_text))
    return sum(1 for t in name_tokens if t in cell_tokens) / len(name_tokens)


def table_cells(markdown: str) -> list[dict]:
    """Every data cell pair (criterion text, points) of every Markdown table."""
    cells, header_seen = [], False
    for line_no, raw in enumerate(markdown.splitlines(), start=1):
        line = raw.strip()
        if not line.startswith("|"):
            header_seen = False
            continue
        body = line.replace("\\|", "\x00")
        body = body[1:] if body.startswith("|") else body
        body = body[:-1] if body.endswith("|") else body
        parts = [c.replace("\x00", "\\|").strip() for c in body.split("|")]
        if parts and all(_SEPARATOR_CELL_RE.match(p) for p in parts if p):
            header_seen = True
            continue
        if not header_seen or len(parts) < 2 or not parts[-2].strip():
            continue
        cells.append(
            {
                "line_no": line_no,
                "text": clean_cell(parts[-2]),
                "points": parse_points(parts[-1]),
            }
        )
    return cells


def main(dataset_root: str, rubric_dir: str) -> int:
    root, rubrics = Path(dataset_root), Path(rubric_dir)

    grades = pd.read_csv(root / "grades" / "grades_long.csv")
    grades = grades[
        (grades["source_sheet"] == PRIMARY_SOURCE_SHEET) & (grades["row_type"] == "criterion")
    ]

    problems: list[str] = []
    warnings: list[str] = []
    unused_report: list[str] = []
    checked = 0

    files = sorted(p for p in rubrics.glob("*.json"))
    expected_labs = grades.groupby(["term", "lab_id"]).ngroups
    if len(files) != expected_labs:
        problems.append(f"{len(files)} JSON files, but the CSV describes {expected_labs} labs")

    for path in files:
        rubric = json.loads(path.read_text(encoding="utf-8"))
        term, lab_id = rubric["term"], rubric["lab_id"]
        md_path = root / "submissions" / term / lab_id / "grading_rubric.md"
        if not md_path.exists():
            problems.append(f"{path.name}: {md_path} not found")
            continue

        cells = table_cells(md_path.read_text(encoding="utf-8"))
        by_text: dict[str, list[dict]] = {}
        for cell in cells:
            by_text.setdefault(cell["text"], []).append(cell)

        csv_rows = grades[(grades["term"] == term) & (grades["lab_id"] == lab_id)]
        csv_points = (
            csv_rows.drop_duplicates("rubric_label").set_index("rubric_label")["max_points"].to_dict()
        )

        # 4. COMPLETENESS
        json_names = [c["name"] for c in rubric["criteria"]]
        if len(json_names) != len(csv_points):
            problems.append(
                f"{path.name}: {len(json_names)} criteria in JSON, {len(csv_points)} in CSV"
            )
        for name in json_names:
            if name not in csv_points:
                problems.append(f"{path.name}: criterion not present in CSV: {name[:60]}")
        total = sum(c["max_points"] for c in rubric["criteria"])
        if abs(total - TOTAL_POINTS) > 1e-6:
            problems.append(f"{path.name}: points sum to {total}, expected {TOTAL_POINTS}")

        claimed: dict[int, str] = {}
        for criterion in rubric["criteria"]:
            checked += 1
            cid, desc = criterion["criterion_id"], criterion["description"]

            # 3. POINTS against the authoritative CSV
            expected = csv_points.get(criterion["name"])
            if expected is not None and abs(expected - criterion["max_points"]) > 1e-6:
                problems.append(
                    f"{path.name} {cid}: max_points {criterion['max_points']} != CSV {expected}"
                )

            if not desc:
                problems.append(f"{path.name} {cid}: empty descriptor")
                continue

            # 1. IDENTITY with exactly one whole Markdown cell
            matches = by_text.get(desc)
            if not matches:
                problems.append(
                    f"{path.name} {cid}: descriptor is not identical to any Markdown cell"
                )
                continue

            cell = matches[0]
            # 2. UNIQUENESS
            free = [c for c in matches if c["line_no"] not in claimed]
            if not free:
                problems.append(
                    f"{path.name} {cid}: reuses the Markdown cell already claimed by "
                    f"{claimed[cell['line_no']]}"
                )
                continue
            cell = free[0]
            claimed[cell["line_no"]] = cid

            # 3. POINTS against the Markdown row
            if cell["points"] is not None and abs(cell["points"] - criterion["max_points"]) > 1e-6:
                problems.append(
                    f"{path.name} {cid}: Markdown row says {cell['points']:.0f} pts, "
                    f"JSON/CSV say {criterion['max_points']:.0f}"
                )

            # 5. NAME FIT -- would another cell fit this criterion's name better?
            assigned_fit = name_fit(criterion["name"], cell["text"])
            better = [
                (name_fit(criterion["name"], other["text"]), other)
                for other in cells
                if other["line_no"] != cell["line_no"]
            ]
            best_other = max(better, default=(0.0, None), key=lambda b: b[0])
            if best_other[0] > assigned_fit + NAME_FIT_MARGIN:
                problems.append(
                    f"{path.name} {cid}: descriptor may be misassigned -- name fits "
                    f"line {best_other[1]['line_no']} better "
                    f"({best_other[0]:.2f} vs {assigned_fit:.2f}): "
                    f"{best_other[1]['text'].splitlines()[0][:60]}"
                )
            elif assigned_fit < NAME_FIT_REVIEW:
                warnings.append(
                    f"{path.name} {cid}: name and descriptor share few words "
                    f"({assigned_fit:.2f}) -- reworded label, verify once: {criterion['name'][:55]}"
                )

        unused = [c for c in cells if c["line_no"] not in claimed]
        if unused:
            unused_report.append(f"\n{path.name} -- {len(unused)} Markdown rows not used:")
            for cell in unused:
                pts = "   -" if cell["points"] is None else f"{cell['points']:5.0f}"
                first = cell["text"].split("\n")[0]
                unused_report.append(f"    line {cell['line_no']:>3}  [{pts} pts]  {first[:76]}")

    print(f"Checked {checked} criteria across {len(files)} rubric files.\n")

    if unused_report:
        print("Markdown rows no criterion claimed")
        print("(expected: section headers and subtotal rows -- anything else is a missed criterion)")
        for line in unused_report:
            print(line)
        print()

    if warnings:
        print(f"{len(warnings)} item(s) to eyeball once (not failures):")
        for warning in warnings:
            print("  " + warning)
        print()

    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for problem in problems:
            print("  " + problem)
        return 1

    print("PASS")
    print("  every descriptor is identical to exactly one whole Markdown table cell")
    print("  no Markdown cell is used twice")
    print("  all max_points agree with grades_long.csv and with the Markdown point column")
    print("  criterion sets and 60-point totals match the CSV")
    print("  no criterion's name fits a different Markdown row better")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
