"""Evaluate the multi-agent run of pilot step 5.5 (P6 in docs/pilot_decisions.md).

STRICT LAYER SEPARATION: reads only the result JSON files of the run, the
rubrics in rubric/ and the expert totals in data/corpus_included.csv. Never
imports grading code and never triggers model calls.

For each condition (one model each): valid results, calls against the
expected number (agents times criteria), retries, truncated responses, prompt,
cached and completion tokens, median latency per call, wall time, and the
mean absolute error (MAE) against the expert total, which is descriptive only.
Prices are not applied here; the cost projection belongs to step 5.7.

Usage:
    python metrics/pilot_multi_agent.py results/pilot_multi_agent data/corpus_included.csv
"""
from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

N_AGENTS = 3  # D9


def n_criteria(lab_key: str) -> int:
    rubric = json.loads(Path("rubric", f"{lab_key}.json").read_text(encoding="utf-8"))
    return len(rubric["criteria"])


def summarise(results_dir: str, corpus_csv: str) -> pd.DataFrame:
    corpus = pd.read_csv(corpus_csv).set_index("submission_id")
    rows = []
    for cond in sorted(p for p in Path(results_dir).iterdir() if p.is_dir()):
        res = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(cond.glob("*.json"))]
        if not res:
            continue
        usage = [r["usage"] for r in res]
        valid = [r for r in res if r["parse_ok"]]
        stamps = sorted(datetime.fromisoformat(r["provenance"]["timestamp"].replace("Z", "+00:00"))
                        for r in res)
        expected = sum(N_AGENTS * n_criteria(corpus.loc[r["essay_id"], "lab_key"]) for r in res)
        rows.append({
            "condition": cond.name,
            "results": len(res),
            "valid": len(valid),
            "calls": sum(u["n_calls"] for u in usage),
            "expected_calls": expected,
            "retries": sum(u["n_retries"] for u in usage),
            "truncated": sum(u["n_truncated"] for u in usage),
            "prompt_tokens": sum(u["prompt_tokens"] for u in usage),
            "cached_tokens": sum(u["cached_tokens"] or 0 for u in usage),
            "completion_tokens": sum(u["completion_tokens"] for u in usage),
            "latency_per_call_median_s": statistics.median(u["latency_s"] / u["n_calls"] for u in usage),
            # Time between the first and the last stored result; the start of
            # the first call is not recorded, so this slightly understates the run.
            "wall_time_min": (stamps[-1] - stamps[0]).total_seconds() / 60,
            "mae": statistics.fmean(abs(r["total_score"] - corpus.loc[r["essay_id"], "points_total"])
                                    for r in valid) if valid else float("nan"),
        })
    return pd.DataFrame(rows)


def main(results_dir: str, corpus_csv: str) -> None:
    s = summarise(results_dir, corpus_csv)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(s.round(2).to_string(index=False))
    if (s["calls"] < s["expected_calls"]).any():
        print("WARNING: fewer calls than expected in", s.loc[s["calls"] < s["expected_calls"], "condition"].tolist())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
