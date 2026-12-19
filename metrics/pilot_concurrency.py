"""Run statistics of the pilots with and without concurrency (P8, open item 155).

Reads the result JSON files in results/ only. For each pilot run and
condition, it reports the number of results, the expected number, the median
latency per call (latency of a task divided by its number of calls, as in
metrics/pilot_multi_agent.py), the number of calls and the number of retries.

P1 (results/pilot_p1_model_selection) ran one call after another. Steps 5.3
and 5.5 and P2 ran with max_concurrency 16 per condition and all conditions
at the same time. The expected number of results of a condition is the number
of distinct submissions in its run times the highest repetition in its run;
every condition of these runs grades the same submissions. A shortfall is a
task without a result file.

Usage:
    python3 metrics/pilot_concurrency.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

RESULTS = Path("results")
RUNS = {
    "pilot_p1_model_selection": "P1, one call after another",
    "pilot_temperature": "step 5.3, concurrency 16 per condition",
    "pilot_multi_agent": "step 5.5, concurrency 16 per condition",
    "pilot_images": "P2 with images, concurrency 16 per condition",
    "pilot_images_text": "P2 text only, concurrency 16 per condition",
}


def main() -> int:
    print("| Run | Condition | Results | Expected | Missing | Calls | Retries | Median latency per call (s) |")
    print("|---|---|---|---|---|---|---|---|")
    for run, label in RUNS.items():
        records = {}
        for path in sorted((RESULTS / run).glob("*/*.json")):
            d = json.loads(path.read_text(encoding="utf-8"))
            records.setdefault(d["condition_id"], []).append(d)
        if not records:
            continue
        essays = {r["essay_id"] for rs in records.values() for r in rs}
        reps = max(r["repetition"] for rs in records.values() for r in rs)
        expected = len(essays) * reps
        for cond, rs in sorted(records.items()):
            usage = [r["usage"] for r in rs]
            calls = sum(u["n_calls"] for u in usage)
            median = statistics.median(u["latency_s"] / u["n_calls"] for u in usage if u["n_calls"])
            print(f"| {label} | {cond} | {len(rs)} | {expected} | {expected - len(rs)} | "
                  f"{calls} | {sum(u['n_retries'] for u in usage)} | {median:.1f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
