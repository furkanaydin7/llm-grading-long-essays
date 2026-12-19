"""Validate docs/rag_criteria.yaml against the generated rubric files (D6b).

docs/rag_criteria.yaml is hand-curated and lives outside rubric/*.json, which
scripts/generate_rubrics.py regenerates from grading_rubric.md and would
overwrite any flag stored inside it (see D6b's rejected option (a)). This
script is the seam that keeps the two in sync: it fails loudly if a
regenerated rubric adds, removes, or renumbers a criterion that the YAML does
not yet know about, and if the YAML claims a criterion the rubric no longer
has.

Run after any change to docs/rag_criteria.yaml and after
scripts/generate_rubrics.py regenerates a rubric.

Usage:
    python scripts/check_rag_criteria.py [docs/rag_criteria.yaml]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from grading_pipeline.rag.retriever import SOURCE_TYPES

REPO_ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = "TODO"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> int:
    yaml_path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "docs" / "rag_criteria.yaml"
    doc = load_yaml(yaml_path)

    problems: list[str] = []
    placeholders: list[str] = []
    total_yes = total_no = 0
    coverage: dict[str, tuple[float, float]] = {}  # key -> (rag points, total points)

    for key, entry in doc.items():
        rubric_path = REPO_ROOT / entry["rubric_file"]
        if not rubric_path.exists():
            problems.append(f"{key}: rubric file not found: {rubric_path}")
            continue
        rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
        rubric_ids = {c["criterion_id"] for c in rubric["criteria"]}
        rubric_points = {c["criterion_id"]: c["max_points"] for c in rubric["criteria"]}
        yaml_ids = {c["criterion_id"] for c in entry["criteria"]}

        missing_in_yaml = rubric_ids - yaml_ids
        stale_in_yaml = yaml_ids - rubric_ids
        if missing_in_yaml:
            problems.append(f"{key}: rubric has criteria not in the YAML: {sorted(missing_in_yaml)}")
        if stale_in_yaml:
            problems.append(f"{key}: YAML has criteria the rubric no longer has: {sorted(stale_in_yaml)}")

        rag_points = other_points = 0.0
        for c in entry["criteria"]:
            cid = c["criterion_id"]
            if cid not in rubric_points:
                continue
            if abs(c.get("max_points", -1) - rubric_points[cid]) > 1e-9:
                problems.append(
                    f"{key}/{cid}: max_points in YAML ({c.get('max_points')}) does not "
                    f"match the rubric ({rubric_points[cid]}) -- rubric was likely "
                    "regenerated after this file was last edited"
                )
            for field in ("rag_relevant", "reference_source", "rationale"):
                if c.get(field) in (None, PLACEHOLDER):
                    placeholders.append(f"{key}/{cid}: {field} is still {PLACEHOLDER!r}")
            # D6d: relevant criteria name their source types, others none.
            types = c.get("source_types")
            if c.get("rag_relevant") is True:
                if not types:
                    problems.append(f"{key}/{cid}: rag_relevant is true but source_types is missing or empty")
                else:
                    unknown = sorted(set(types) - set(SOURCE_TYPES))
                    if unknown:
                        problems.append(f"{key}/{cid}: unknown source_types {unknown}; allowed: {list(SOURCE_TYPES)}")
            elif types:
                problems.append(f"{key}/{cid}: source_types set although rag_relevant is not true")
            if c.get("rag_relevant") is True:
                rag_points += rubric_points[cid]
                total_yes += 1
            elif c.get("rag_relevant") is False:
                other_points += rubric_points[cid]
                total_no += 1
        coverage[key] = (rag_points, rag_points + other_points)

    print(f"Checked {len(doc)} rubric(s), {total_yes + total_no} criteria with a decided flag "
          f"({total_yes} relevant, {total_no} not).")

    if placeholders:
        print(f"\n{len(placeholders)} field(s) still need filling from "
              f"05_RAG_Kriterienanalyse.md:")
        for p in placeholders[:30]:
            print(f"  {p}")
        if len(placeholders) > 30:
            print(f"  ... and {len(placeholders) - 30} more")

    if coverage:
        print("\nRAG-relevant point share per rubric (for Chapter 6):")
        for key, (rag, total) in coverage.items():
            share = f"{rag:.0f}/{total:.0f}" if total else "n/a"
            print(f"  {key:<28} {share}")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print(f"  {p}")
        return 1

    if placeholders:
        print("\nStructure is consistent with the rubrics; placeholders remain (see above).")
        return 0

    print("\nAll criteria decided and consistent with the generated rubrics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
