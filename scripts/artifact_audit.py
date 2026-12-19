"""Audit the artifact selection rule across the graded corpus (step for D-entry
of 19 Sep 2026: only the extracted representation is graded).

For every graded submission it reports the manifest word count, the word
count of the full submission.md, and the word count after selecting the
extracted representation, plus the content overlap between the two
representations wherever both exist. The summary shows how the 1,000-word
filter would change, which decides whether corpus figures must be recomputed.

Nothing here alters the corpus. The per-submission table is written to
results/, which is not versioned.

Usage:
    python scripts/artifact_audit.py [dataset_root] [--min-words 1000]
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grading_pipeline.corpus.artifacts import select_extracted  # noqa: E402
from grading_pipeline.corpus.loader import _sanitise  # noqa: E402

LOW_OVERLAP = 0.90


def graded_ids(repo: Path) -> set[str]:
    ids: set[str] = set()
    for name in ("corpus_included.csv", "exclusions.csv"):
        path = repo / "data" / name
        if path.exists():
            ids |= {r["submission_id"] for r in csv.DictReader(open(path, encoding="utf-8"))}
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root", nargs="?", default="../data/llm-grading-research-dataset")
    ap.add_argument("--min-words", type=int, default=1000)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    root = Path(args.dataset_root)
    ids = graded_ids(repo)
    manifest = [r for r in csv.DictReader(open(root / "dataset_manifest.csv", encoding="utf-8"))
                if r["submission_id"] in ids]
    if not manifest:
        print("No graded submissions found; check dataset_root and data/*.csv")
        return 1

    rows, types, low = [], Counter(), []
    for r in manifest:
        path = root / r["submission_path"] / "submission.md"
        text = _sanitise(path.read_text(encoding="utf-8"))
        result = select_extracted(text)
        dup = [a for a in result.artifacts if a.overlap is not None]
        min_ov = min((a.overlap for a in dup), default=None)
        for a in result.artifacts:
            types[(a.upload_type or "none", a.kept)] += 1
            if a.overlap is not None and a.overlap < LOW_OVERLAP:
                low.append((r["submission_id"], a.artifact_id, a.upload_type, round(a.overlap, 3)))
        rows.append({
            "submission_id": r["submission_id"],
            "lab_label": r.get("lab_label", ""),
            "term": r.get("term", ""),
            "words_manifest": int(float(r["word_count"])),
            "words_full": len(text.split()),
            "words_selected": len(result.text.split()),
            "artifacts": len(result.artifacts),
            "duplicated": len(dup),
            "min_overlap": "" if min_ov is None else round(min_ov, 3),
        })

    out = repo / "results" / "artifact_audit.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    t = args.min_words
    pass_manifest = sum(r["words_manifest"] >= t for r in rows)
    pass_full = sum(r["words_full"] >= t for r in rows)
    pass_selected = sum(r["words_selected"] >= t for r in rows)
    changed = [r for r in rows if (r["words_manifest"] >= t) != (r["words_selected"] >= t)]
    with_dup = sum(r["duplicated"] > 0 for r in rows)

    print(f"Graded submissions audited: {n}")
    print(f"Submissions with a duplicated artifact: {with_dup}")
    print("\nArtifacts by upload type and kept representation:")
    for (utype, kept), c in sorted(types.items()):
        print(f"  {utype:<8} kept {kept:<10} {c}")
    print(f"\nPassing the {t}-word filter:")
    print(f"  by manifest count      {pass_manifest}")
    print(f"  by full-file count     {pass_full}")
    print(f"  by selected count      {pass_selected}")
    print(f"  filter decision differs (manifest vs selected): {len(changed)}")
    for r in changed[:20]:
        print(f"    {r['submission_id']:<44} manifest {r['words_manifest']:>5}  selected {r['words_selected']:>5}")

    ratio = [r["words_manifest"] / r["words_selected"] for r in rows if r["words_selected"]]
    ratio.sort()
    print(f"\nManifest / selected word ratio: median {ratio[len(ratio)//2]:.2f}, "
          f"min {ratio[0]:.2f}, max {ratio[-1]:.2f}")
    print(f"\nArtifact pairs with content overlap below {LOW_OVERLAP}: {len(low)}")
    for item in low[:20]:
        print("   ", item)
    print(f"\nPer-submission table: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
