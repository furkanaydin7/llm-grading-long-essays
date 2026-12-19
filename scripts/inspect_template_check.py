"""Summarise a template-check run (master plan step 3.3).

Reads the result files of one experiment and reports, per condition, what the
five check questions ask for. Three of them are now enforced in code (JSON
parses, criterion ids complete, scores within range), so this script reports
them as counts rather than asking for manual counting; what it cannot decide
is whether a rationale genuinely refers to the rubric, so it prints the
rationales for reading instead of scoring them.

Usage:
    python scripts/inspect_template_check.py results/template_check
    python scripts/inspect_template_check.py results/template_check --rationales 8
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_results(results_dir: Path) -> dict[str, list[dict]]:
    """Group result JSON files by condition_id."""
    by_condition: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(results_dir.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        by_condition[data["condition_id"]].append(data)
    return by_condition


def report_condition(condition_id: str, results: list[dict], n_rationales: int) -> None:
    print(f"\n{'=' * 72}\nCondition: {condition_id}  ({len(results)} result files)\n{'=' * 72}")

    ok = [r for r in results if r["parse_ok"]]
    failed = [r for r in results if not r["parse_ok"]]

    print(f"parse_ok: {len(ok)}/{len(results)}")
    for r in failed:
        print(f"  FAILED {r['essay_id']} rep{r['repetition']}"
              f" -- raw response stored, inspect it before changing the template")

    # A retry leaves two responses joined by the runner's separator. A template
    # that needs retries on a three-submission check is not ready to be frozen.
    retried = [r for r in results if (r.get("raw_response") or "").count("\n===\n")]
    print(f"responses that required the retry: {len(retried)}")

    print("\nTotal scores (rank order check -- weak submission should sit lowest):")
    for r in sorted(ok, key=lambda x: x["total_score"]):
        n_scores = len(r["criterion_scores"])
        print(f"  {r['total_score']:6.1f}   {r['essay_id']:<24} "
              f"{r['lab_label']:<22} {n_scores} criteria")

    print(f"\nRationales to read (first {n_rationales}); check that each one names the "
          f"criterion or a phrase from its description, names the level where the "
          f"rubric defines bands, and points at a passage of the essay:")
    shown = 0
    for r in ok:
        for cs in r["criterion_scores"]:
            if shown >= n_rationales:
                return
            print(f"\n  [{r['essay_id']} / {cs['criterion_id']} "
                  f"score {cs['score']}]\n  {cs['rationale']}")
            shown += 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--rationales", type=int, default=6,
                        help="How many rationales to print per condition.")
    args = parser.parse_args()

    if not args.results_dir.exists():
        print(f"No such directory: {args.results_dir}")
        return 1

    by_condition = load_results(args.results_dir)
    if not by_condition:
        print(f"No result files under {args.results_dir}")
        return 1

    for condition_id, results in by_condition.items():
        report_condition(condition_id, results, args.rationales)

    # Cross-condition comparison: a systematic gap between the two
    # architectures on the same submission is the double-penalisation effect
    # discussed in D2, and is worth seeing before the templates are frozen.
    per_essay: dict[str, dict[str, float]] = defaultdict(dict)
    for condition_id, results in by_condition.items():
        for r in results:
            if r["parse_ok"]:
                per_essay[r["essay_id"]][condition_id] = r["total_score"]

    if len(by_condition) > 1:
        print(f"\n{'=' * 72}\nTotal score per submission across conditions\n{'=' * 72}")
        conditions = sorted(by_condition)
        header = "submission".ljust(26) + "".join(c[:18].ljust(20) for c in conditions)
        print(header)
        for essay_id, scores in sorted(per_essay.items()):
            row = essay_id.ljust(26)
            row += "".join(f"{scores.get(c, float('nan')):<20.1f}" for c in conditions)
            print(row)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
