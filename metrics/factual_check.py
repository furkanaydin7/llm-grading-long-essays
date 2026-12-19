"""Draw and counts of the check of rationales against their submissions.

Open item 440. Reproduces, from files that already exist, the two figures
that the check of open item 417 rests on:

1. The draw of the 11 units, as fixed in the decision log entry "Response to
   the supervisor's comments on traceability and on the literature search"
   of 2026-12-16: for each submission of the control sample, one unit is
   drawn from its control units coded E = 1 with ``random.Random(42)``,
   taking the submissions in sorted order of their identifiers and their
   units in the order of the control identifiers.
2. The counts of ``factual_check.csv`` reported in the entry of 2026-12-17:
   claims per category and per type of claim, and the architecture and
   retrieval of the 11 units.

STRICT LAYER SEPARATION: reads only files under ``results/`` and never
imports grading code. Writes nothing; prints the figures.

Usage:
    python metrics/factual_check.py [results/main_v2/coding_qwen]

Exit code 1 if the draw differs from the units fixed on 2026-12-16 or if
``factual_check.csv`` covers other units than the draw.
"""
from __future__ import annotations

import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42  # seed of the main runs, decision log entry of 2026-12-16
FIXED_DRAW = ["K012", "K019", "K050", "K041", "K017", "K032",
              "K021", "K056", "K011", "K045", "K001"]  # entry of 2026-12-16
CATEGORIES = ["present and accurate", "present but inaccurate",
              "absent", "not verifiable"]  # entry of 2026-12-16, rule (2)


def _read(path: Path) -> list[dict]:
    # utf-8-sig, because control_codes.csv was saved with a byte order mark.
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def eligible_units(coding_dir: Path) -> dict[str, list[str]]:
    """Control identifiers coded E = 1, grouped by submission, each list in
    the order of the control identifiers."""
    key = {r["control_id"]: r["unit_id"] for r in _read(coding_dir / "control_key.csv")}
    codes = {r["control_id"]: r for r in _read(coding_dir / "control_codes.csv")}
    essay = {r["unit_id"]: r["essay_id"] for r in _read(coding_dir / "coding_key.csv")}
    groups: dict[str, list[str]] = defaultdict(list)
    for control_id in sorted(key):
        code = codes.get(control_id)
        if code is not None and code["E"].strip() == "1":
            groups[essay[key[control_id]]].append(control_id)
    return dict(groups)


def draw(groups: dict[str, list[str]], seed: int = SEED) -> list[str]:
    """One unit per submission, submissions in sorted order."""
    rng = random.Random(seed)
    return [rng.choice(groups[essay_id]) for essay_id in sorted(groups)]


def unit_attributes(coding_dir: Path, control_ids: list[str]) -> list[dict]:
    key = {r["control_id"]: r["unit_id"] for r in _read(coding_dir / "control_key.csv")}
    units = {r["unit_id"]: r for r in _read(coding_dir / "coding_key.csv")}
    return [units[key[c]] | {"control_id": c} for c in control_ids]


def claim_counts(claims: list[dict]) -> dict[str, Counter]:
    return {
        "category": Counter(c["category"] for c in claims),
        "type_and_category": Counter((c["claim_type"], c["category"]) for c in claims),
        "per_unit": Counter(c["control_id"] for c in claims),
    }


def main(coding_dir: str = "results/main_v2/coding_qwen") -> int:
    d = Path(coding_dir)
    groups = eligible_units(d)
    drawn = draw(groups)
    n_units = sum(len(v) for v in groups.values())
    print(f"Units coded E = 1: {n_units} in {len(groups)} submissions")
    print("Drawn units:", ", ".join(drawn))
    ok = True
    if drawn != FIXED_DRAW:
        print("ERROR: the draw differs from the units fixed on 2026-12-16:",
              ", ".join(FIXED_DRAW))
        ok = False

    attrs = unit_attributes(d, drawn)
    print("Architecture:", dict(Counter(a["architecture"] for a in attrs)))
    print("Retrieval:", dict(Counter(a["rag_enabled"] for a in attrs)))

    claims = _read(d / "factual_check.csv")
    checked = sorted({c["control_id"] for c in claims})
    if checked != sorted(drawn):
        print("ERROR: factual_check.csv covers other units than the draw:",
              ", ".join(checked))
        ok = False
    unknown = sorted({c["category"] for c in claims} - set(CATEGORIES))
    if unknown:
        print("ERROR: unknown categories:", ", ".join(unknown))
        ok = False

    counts = claim_counts(claims)
    print(f"Claims: {len(claims)} in {len(checked)} rationales")
    for category in CATEGORIES:
        print(f"  {category}: {counts['category'][category]}")
    for (claim_type, category), n in sorted(counts["type_and_category"].items()):
        print(f"  {claim_type} / {category}: {n}")
    print("Claims per unit:", dict(sorted(counts["per_unit"].items())))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
