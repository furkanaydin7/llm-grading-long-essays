"""Write a side-by-side report for reading the generated rubrics by hand.

The report puts, for every criterion, the CSV label, the point value and the
Markdown source line right next to the descriptor that ended up in the JSON,
in the order the criteria appear in the rubric. Reading it top to bottom with
the original ``grading_rubric.md`` open is enough to confirm or reject every
single assignment without switching windows for each one.

Two output formats are written:

* ``rubric_review.md``  -- for reading, one section per lab
* ``rubric_review.csv`` -- for ticking off in Numbers or Excel, one row per
                           criterion with an empty ``ok`` column

Usage:
    python scripts/review_rubrics.py <dataset_root> <rubric_dir> <output_dir>
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd

PRIMARY_SOURCE_SHEET = "v3"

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


def table_cells(markdown: str) -> list[dict]:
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
                "raw": parts[-2],
                "points": parse_points(parts[-1]),
            }
        )
    return cells


def classify(label: str, descriptor: str) -> str:
    """How the CSV label relates to the Markdown descriptor.

    ``identical``  -- copied verbatim, nothing to check
    ``formatting`` -- differs only in punctuation, case or whitespace
    ``extended``   -- the label is the opening of a longer descriptor
    ``reworded``   -- genuinely different wording; read these
    """
    if label.strip() == descriptor.strip():
        return "identical"
    key_label = re.sub(r"[^a-z0-9]+", " ", strip_invisible(label).lower()).strip()
    key_desc = re.sub(r"[^a-z0-9]+", " ", strip_invisible(descriptor).lower()).strip()
    if key_label == key_desc:
        return "formatting"
    if key_desc.startswith(key_label) or key_label.startswith(key_desc):
        return "extended"
    return "reworded"


def indent(text: str, prefix: str = "> ") -> str:
    return "\n".join(prefix + line for line in text.split("\n")) if text else prefix + "(empty)"


def main(dataset_root: str, rubric_dir: str, output_dir: str) -> int:
    root, rubrics, out = Path(dataset_root), Path(rubric_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    grades = pd.read_csv(root / "grades" / "grades_long.csv")
    grades = grades[
        (grades["source_sheet"] == PRIMARY_SOURCE_SHEET) & (grades["row_type"] == "criterion")
    ]

    md_lines: list[str] = [
        "# Rubric review",
        "",
        "One section per lab. For each criterion: the label from `grades_long.csv`,",
        "the descriptor taken from `grading_rubric.md`, and the line number it came",
        "from. Tick each one off against the original file.",
        "",
        "Identical text in both blocks means the label was copied verbatim into the",
        "CSV; differing text means the label was reworded, which is expected and not",
        "in itself a fault.",
        "",
    ]
    csv_rows: list[dict] = []

    for path in sorted(rubrics.glob("*.json")):
        rubric = json.loads(path.read_text(encoding="utf-8"))
        term, lab_id = rubric["term"], rubric["lab_id"]
        md_path = root / "submissions" / term / lab_id / "grading_rubric.md"
        cells = table_cells(md_path.read_text(encoding="utf-8")) if md_path.exists() else []
        by_text: dict[str, list[dict]] = {}
        for cell in cells:
            by_text.setdefault(cell["text"], []).append(cell)

        md_lines += [
            "",
            "---",
            "",
            f"## {rubric['title']}",
            "",
            f"Source: `{md_path}`  ",
            f"JSON: `{path.name}`  ",
            f"{len(rubric['criteria'])} criteria, {sum(c['max_points'] for c in rubric['criteria']):.0f} points",
            "",
        ]

        claimed: set[int] = set()
        for criterion in rubric["criteria"]:
            desc = criterion["description"]
            matches = [c for c in by_text.get(desc, []) if c["line_no"] not in claimed]
            cell = matches[0] if matches else None
            if cell:
                claimed.add(cell["line_no"])

            line_ref = f"line {cell['line_no']}" if cell else "NOT FOUND in Markdown"
            md_pts = "-" if not cell or cell["points"] is None else f"{cell['points']:.0f}"
            same = classify(criterion["name"], desc)

            md_lines += [
                f"### {criterion['criterion_id']} — {criterion['max_points']:.0f} points "
                f"({line_ref}, Markdown column says {md_pts})",
                "",
                "**Label (grades_long.csv, authoritative for points, goes into the prompt as the criterion name):**",
                "",
                indent(criterion["name"]),
                "",
                "**Descriptor (grading_rubric.md, goes into the prompt as the criterion description):**",
                "",
                indent(desc),
                "",
            ]
            if criterion["level_descriptors"]:
                md_lines += ["**Point bands parsed out of it:**", ""]
                md_lines += [
                    f"- `{k}` -> {v}" for k, v in sorted(criterion["level_descriptors"].items())
                ]
                md_lines += [""]
            md_lines += [f"Relation: **{same}**", "", "`[ ] checked`", ""]

            csv_rows.append(
                {
                    "ok": "",
                    "rubric_id": rubric["rubric_id"],
                    "criterion_id": criterion["criterion_id"],
                    "max_points": criterion["max_points"],
                    "markdown_points": md_pts,
                    "source_line": cell["line_no"] if cell else "",
                    "relation": same,
                    "csv_label": criterion["name"],
                    "descriptor": desc.replace("\n", " \\n "),
                }
            )

        unused = [c for c in cells if c["line_no"] not in claimed]
        if unused:
            md_lines += ["**Markdown rows no criterion claimed** (expect only headers and subtotals):", ""]
            md_lines += [
                f"- line {c['line_no']}, "
                f"{'-' if c['points'] is None else format(c['points'], '.0f')} pts: "
                f"{c['text'].splitlines()[0][:80]}"
                for c in unused
            ]
            md_lines += [""]

    md_path_out = out / "rubric_review.md"
    md_path_out.write_text("\n".join(md_lines), encoding="utf-8")

    csv_path_out = out / "rubric_review.csv"
    with csv_path_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    from collections import Counter
    counts = Counter(r["relation"] for r in csv_rows)
    print(f"{len(csv_rows)} criteria written to:")
    print(f"  {md_path_out}")
    print(f"  {csv_path_out}")
    print()
    print("How the CSV label relates to the Markdown descriptor:")
    for kind, note in [
        ("identical", "copied verbatim, nothing to check"),
        ("formatting", "differs only in punctuation or whitespace"),
        ("extended", "label is the opening of a longer descriptor"),
        ("reworded", "genuinely different wording -- READ THESE"),
    ]:
        print(f"  {kind:<11} {counts.get(kind, 0):>3}   {note}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
