"""Generate machine-readable rubrics, one JSON file per (term, lab).

Two sources are combined, as agreed with the supervisor:

* ``grading_rubric.md``  -> criterion wording and point-band descriptors
                            (the richer source, used for prompts)
* ``grades_long.csv``    -> criterion labels, maximum points, ground truth
                            (the authoritative source for the point scheme)

The point scheme from the CSV is authoritative. Descriptor text is taken from
the Markdown by parsing its tables into discrete rows and matching each CSV
criterion to exactly one row. Earlier versions searched for the first thirty
characters of the label and then copied a fixed 1,200-character window, which
silently pulled neighbouring criteria into the descriptor and truncated
mid-word; that approach has been replaced.

Every criterion is matched to at most one Markdown row, and every Markdown row
is used by at most one criterion. Unmatched criteria receive an empty
descriptor rather than a guessed one, and are listed in the audit report so the
gap is visible instead of silent.

Usage:
    python scripts/generate_rubrics.py <dataset_root> <output_dir>
"""
from __future__ import annotations

import csv
import difflib
import json
import re
import sys
from pathlib import Path

import pandas as pd

PRIMARY_SOURCE_SHEET = "v3"
TOTAL_POINTS = 60.0

# Below this similarity a candidate row is not considered a match at all.
MATCH_THRESHOLD = 0.60

# A row whose point value differs from the authoritative CSV value is still
# allowed to match, but is ranked below an otherwise equal row that agrees.
POINTS_AGREEMENT_BONUS = 0.06

# Matches below this score are attached but flagged for manual verification.
REVIEW_THRESHOLD = 0.80

AUDIT_FILENAME = "_descriptor_audit.csv"


# --------------------------------------------------------------------------
# Text normalisation
# --------------------------------------------------------------------------

_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|`)")
_DASHES = {"\u2013": "-", "\u2014": "-", "\u2011": "-", "\u2012": "-", "\u2212": "-"}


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

def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def _unify_dashes(text: str) -> str:
    for src, dst in _DASHES.items():
        text = text.replace(src, dst)
    return text


def clean_description(cell: str) -> str:
    """Turn one Markdown table cell into readable plain text.

    ``<br>`` becomes a real line break so that point bands stay legible, other
    inline HTML and Markdown emphasis are removed, and escaped pipes are
    restored.
    """
    text = _BR_RE.sub("\n", strip_invisible(cell))
    text = _TAG_RE.sub("", text)
    text = text.replace("\\|", "|")
    text = _EMPHASIS_RE.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def match_key(text: str) -> str:
    """Aggressively normalised form used only for comparing two strings."""
    text = _BR_RE.sub(" ", strip_invisible(text))
    text = _TAG_RE.sub(" ", text)
    text = _EMPHASIS_RE.sub("", text)
    text = _unify_dashes(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_points(cell: str) -> float | None:
    """Read a point value from a table cell, or None if the cell holds none."""
    text = _EMPHASIS_RE.sub("", cell).strip()
    text = text.replace("+", "").replace(",", ".")
    match = re.search(r"\d+(?:\.\d+)?", text)
    return float(match.group()) if match else None


# --------------------------------------------------------------------------
# Markdown table parsing
# --------------------------------------------------------------------------

_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")


def _split_row(line: str) -> list[str]:
    """Split one Markdown table line into its cells.

    Escaped pipes (``\\|``) are protected so that they do not split a cell.
    """
    protected = line.strip().replace("\\|", "\x00")
    if protected.startswith("|"):
        protected = protected[1:]
    if protected.endswith("|"):
        protected = protected[:-1]
    return [cell.replace("\x00", "\\|").strip() for cell in protected.split("|")]


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(_SEPARATOR_CELL_RE.match(c.strip()) for c in cells if c.strip() != "")


def parse_markdown_rows(markdown: str) -> list[dict]:
    """Return every data row of every table in the document.

    The criterion text is taken from the second-to-last cell and the point
    value from the last cell, which covers all three column layouts present in
    the corpus (``Criterion | Pts``, ``Segment | Criterion | Pts`` and the
    variant whose first header carries the section total).

    No attempt is made here to decide which rows are real criteria and which
    are section headers or subtotals; that is settled by matching against the
    authoritative CSV.
    """
    rows: list[dict] = []
    header_seen = False

    for line_no, raw_line in enumerate(markdown.splitlines(), start=1):
        line = raw_line.strip()
        if not line.startswith("|"):
            header_seen = False
            continue

        cells = _split_row(line)
        if _is_separator(cells):
            header_seen = True  # the line above was this table's header
            continue
        if not header_seen:
            continue  # header row itself, or a table without a separator
        if len(cells) < 2:
            continue

        criterion_cell = cells[-2]
        points_cell = cells[-1]
        if not criterion_cell.strip():
            continue

        rows.append(
            {
                "line_no": line_no,
                "raw": criterion_cell,
                "key": match_key(criterion_cell),
                "points": parse_points(points_cell),
                "description": clean_description(criterion_cell),
            }
        )

    return [row for row in rows if row["key"]]


# --------------------------------------------------------------------------
# Point-band descriptors
# --------------------------------------------------------------------------

_BAND_RE = re.compile(
    r"^(\d+(?:\s*[-\u2013/]\s*\d+)?)\s*(?:pts?|points?)\s*[:\-\u2013]\s*(.+)$",
    re.IGNORECASE,
)
# A line break, or a semicolon directly followed by the next band ("...; 2 pts:")
_BAND_SPLIT = re.compile(
    r"\n|;\s*(?=\d+(?:\s*[-\u2013/]\s*\d+)?\s*(?:pts?|points?)\b)",
    re.IGNORECASE,
)


def extract_level_descriptors(description: str) -> dict[str, str]:
    """Pull point bands out of a cleaned descriptor.

    Recognised forms: ``4 pts: ...``, ``2 pts – ...`` (en dash), ranges such
    as ``6–9 pts: ...``, and several bands in one line separated by
    semicolons (``3 pts: ...; 2 pts: ...``). Range keys use a hyphen
    (``6-9``). Extended on 27 Sep 2026 (decision log), because the earlier
    pattern missed 25FS Information Security C07, 26FS IAM C05 and the ranges
    of 26FS GRC C02.
    """
    bands: dict[str, str] = {}
    for line in _BAND_SPLIT.split(description):
        candidate = line.strip().lstrip("-\u2022 ").strip()
        match = _BAND_RE.match(candidate)
        if match:
            key = re.sub(r"\s+", "", match.group(1)).replace("\u2013", "-")
            bands[key] = match.group(2).strip()
    return bands


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------


def partial_ratio(shorter: str, longer: str) -> float:
    """Best similarity between the short string and any window of the long one.

    A plain ratio collapses when one string is much longer than the other,
    which happens whenever a CSV label is a fragment of a Markdown cell that
    also carries point bands. Comparing the label against equally long windows
    of the cell removes that length penalty.
    """
    if not shorter or not longer:
        return 0.0
    if len(shorter) >= len(longer):
        return difflib.SequenceMatcher(None, shorter, longer).ratio()

    best = 0.0
    matcher = difflib.SequenceMatcher(None, shorter, longer)
    for block in matcher.get_matching_blocks():
        start = max(0, block.b - block.a)
        window = longer[start : start + len(shorter)]
        if window:
            best = max(best, difflib.SequenceMatcher(None, shorter, window).ratio())
    return best


def token_coverage(label_key: str, row_key: str) -> float:
    """Share of the label's words that also occur in the row.

    Robust against insertions: a label reading "Identifies 3-5 roles and shows
    an escalation chain" still scores highly against a row that spells the same
    thing out with a long parenthetical in the middle, where both a plain and a
    windowed ratio break down.
    """
    label_tokens = label_key.split()
    if len(label_tokens) < 4:
        return 0.0  # too short to be distinctive
    row_tokens = set(row_key.split())
    hits = sum(1 for token in label_tokens if token in row_tokens)
    return hits / len(label_tokens)


def similarity(label_key: str, row_key: str) -> tuple[float, str]:
    """Score one candidate row against one CSV criterion label.

    Returns the score and the method that produced it, so that the audit
    report can show why a descriptor was attached.
    """
    if not label_key or not row_key:
        return 0.0, "empty"
    if label_key == row_key:
        return 1.0, "exact"
    if row_key.startswith(label_key):
        return 0.97, "label-is-prefix-of-row"
    if label_key.startswith(row_key):
        return 0.93, "row-is-prefix-of-label"
    if label_key in row_key:
        return 0.88, "label-contained-in-row"

    candidates = [(difflib.SequenceMatcher(None, label_key, row_key).ratio(), "fuzzy")]

    shorter, longer = sorted((label_key, row_key), key=len)
    # Discounted, so that a windowed match never outranks a genuine prefix.
    candidates.append((partial_ratio(shorter, longer) * 0.90, "partial"))

    coverage = token_coverage(label_key, row_key)
    if coverage >= 0.80:
        candidates.append((coverage * 0.87, "token-coverage"))

    return max(candidates, key=lambda c: c[0])


def assign_rows(criteria: list[dict], rows: list[dict]) -> dict[int, dict]:
    """Greedy one-to-one assignment of Markdown rows to CSV criteria.

    All pairs are scored, the best pair is fixed, and both its criterion and
    its row are withdrawn before the next pair is chosen. This is what stops a
    single Markdown row from being copied into several criteria.
    """
    pairs = []
    for c_index, criterion in enumerate(criteria):
        for r_index, row in enumerate(rows):
            score, method = similarity(criterion["key"], row["key"])
            if score < MATCH_THRESHOLD:
                continue
            if row["points"] is not None and abs(row["points"] - criterion["max_points"]) < 1e-6:
                score += POINTS_AGREEMENT_BONUS
            pairs.append((score, method, c_index, r_index))

    pairs.sort(key=lambda p: (-p[0], p[2], p[3]))

    assigned: dict[int, dict] = {}
    used_rows: set[int] = set()
    for score, method, c_index, r_index in pairs:
        if c_index in assigned or r_index in used_rows:
            continue
        assigned[c_index] = {
            "row": rows[r_index],
            "score": min(score, 1.0),
            "method": method,
        }
        used_rows.add(r_index)
    return assigned


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def read_rubric_markdown(dataset_root: Path, term: str, lab_id: str) -> str:
    path = dataset_root / "submissions" / term / lab_id / "grading_rubric.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def build_rubric(term: str, lab_id: str, lab_label: str, group: pd.DataFrame, markdown: str):
    unique = group.drop_duplicates("rubric_label")

    criteria = []
    for i, row in enumerate(unique.itertuples(), start=1):
        label = str(row.rubric_label)
        criteria.append(
            {
                "criterion_id": f"C{i:02d}",
                "name": label,
                "key": match_key(label),
                "max_points": float(row.max_points),
            }
        )

    rows = parse_markdown_rows(markdown)
    assigned = assign_rows(criteria, rows)

    entries, audit = [], []
    for index, criterion in enumerate(criteria):
        match = assigned.get(index)
        description = match["row"]["description"] if match else ""
        entries.append(
            {
                "criterion_id": criterion["criterion_id"],
                "name": criterion["name"],
                "description": description,
                "max_points": criterion["max_points"],
                "level_descriptors": extract_level_descriptors(description) if match else {},
            }
        )
        audit.append(
            {
                "criterion_id": criterion["criterion_id"],
                "name": criterion["name"],
                "max_points": criterion["max_points"],
                "matched": "yes" if match else "NO",
                "score": f"{match['score']:.3f}" if match else "",
                "method": match["method"] if match else "",
                "row_points": (
                    ""
                    if not match or match["row"]["points"] is None
                    else f"{match['row']['points']:.0f}"
                ),
                "points_agree": (
                    ""
                    if not match or match["row"]["points"] is None
                    else ("yes" if abs(match["row"]["points"] - criterion["max_points"]) < 1e-6 else "NO")
                ),
                "source_line": match["row"]["line_no"] if match else "",
                "source_markdown": match["row"]["raw"] if match else "",
            }
        )

    rubric = {
        "rubric_id": f"{term}_{slugify(lab_label)}",
        "title": f"{lab_label} ({term})",
        "term": term,
        "lab_id": lab_id,
        "lab_label": lab_label,
        "total_points": TOTAL_POINTS,
        "criteria": entries,
    }
    return rubric, audit


def main(dataset_root: str, output_dir: str) -> int:
    root = Path(dataset_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    grades = pd.read_csv(root / "grades" / "grades_long.csv")
    grades = grades[grades["source_sheet"] == PRIMARY_SOURCE_SHEET]
    criteria_rows = grades[grades["row_type"] == "criterion"]

    written, failures, unmatched_total, criteria_total = 0, [], 0, 0
    audit_rows = []

    for (term, lab_id), group in criteria_rows.groupby(["term", "lab_id"]):
        lab_label = group["lab_label"].iloc[0]
        markdown = read_rubric_markdown(root, term, lab_id)
        if not markdown:
            failures.append(f"{term}/{lab_id}: grading_rubric.md not found")

        rubric, audit = build_rubric(term, lab_id, lab_label, group, markdown)

        total = sum(e["max_points"] for e in rubric["criteria"])
        if abs(total - TOTAL_POINTS) > 1e-6:
            failures.append(f"{term}/{lab_id}: max_points sum to {total}, expected {TOTAL_POINTS}")

        path = out / f"{rubric['rubric_id']}.json"
        path.write_text(json.dumps(rubric, indent=2, ensure_ascii=False), encoding="utf-8")

        for entry in audit:
            entry["rubric_id"] = rubric["rubric_id"]
        audit_rows.extend(audit)

        described = sum(1 for e in rubric["criteria"] if e["description"])
        missing = len(rubric["criteria"]) - described
        mismatched = sum(1 for a in audit if a["points_agree"] == "NO")
        criteria_total += len(rubric["criteria"])
        unmatched_total += missing

        flags = []
        if missing:
            flags.append(f"{missing} WITHOUT descriptor")
        if mismatched:
            flags.append(f"{mismatched} point mismatch")
        suffix = "  <-- " + ", ".join(flags) if flags else ""
        print(
            f"{path.name}: {len(rubric['criteria'])} criteria, {total:.0f} pts, "
            f"{described} with descriptor{suffix}"
        )
        written += 1

    audit_path = out / AUDIT_FILENAME
    fieldnames = [
        "rubric_id",
        "criterion_id",
        "name",
        "max_points",
        "matched",
        "score",
        "method",
        "row_points",
        "points_agree",
        "source_line",
        "source_markdown",
    ]
    with audit_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit_rows)

    print(f"\n{written} rubric files written to {out}")
    print(f"Audit report: {audit_path}")
    print(f"Descriptors attached: {criteria_total - unmatched_total}/{criteria_total}")

    if unmatched_total:
        print(f"\n{unmatched_total} criteria WITHOUT descriptor (fill in by hand):")
        for entry in audit_rows:
            if entry["matched"] == "NO":
                print(f"  {entry['rubric_id']} {entry['criterion_id']}: {entry['name'][:70]}")

    suspicious = [a for a in audit_rows if a["points_agree"] == "NO"]
    if suspicious:
        print(f"\n{len(suspicious)} matches where the point value disagrees (check these):")
        for entry in suspicious:
            print(
                f"  {entry['rubric_id']} {entry['criterion_id']}: "
                f"CSV {entry['max_points']} vs Markdown {entry['row_points']} "
                f"(score {entry['score']})"
            )

    weak = [
        a
        for a in audit_rows
        if a["matched"] == "yes" and float(a["score"]) < REVIEW_THRESHOLD
    ]
    if weak:
        print(f"\n{len(weak)} low-confidence matches (verify before use):")
        for entry in weak:
            print(
                f"  {entry['rubric_id']} {entry['criterion_id']} "
                f"(score {entry['score']}, {entry['method']}): {entry['name'][:60]}"
            )

    if failures:
        print("\nFAILED point-sum assertions:")
        for failure in failures:
            print("  " + failure)
        return 1

    print("All rubrics sum to 60.0 points.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
