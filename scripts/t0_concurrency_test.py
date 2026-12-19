"""Variation at temperature 0 with and without concurrency (P8b, open item 165).

Sends the single-pass grading prompt of one pilot submission to Qwen3.8-27B
at DeepInfra with the model block of condition single_pass_qwen3_8_27b_t000
of configs/pilot_temperature.yaml (temperature 0, seed of repetition 1 under
D8). Block A sends 16 gradings one after another, block B 16 at the same time.
Each grading is one call unless the grader retries a parse failure.

The submission is selected from the results of step 5.3 at temperature 0 by a
rule fixed in P8b: among submissions of rubrics without criteria that require
image analysis, the one with the most distinct total scores over the ten
repetitions, ties broken by the lowest submission id.

The automatic retries of the OpenAI client are disabled, so that errors are
counted. Nothing in src/ is changed. Responses, totals and token counts are
written to results/t0_concurrency.json (git-ignored); nothing is written to
the result directories of the pilots.

Usage:
    PYTHONPATH=src python3 scripts/t0_concurrency_test.py
"""
from __future__ import annotations

import functools
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import openai
import yaml

from grading_pipeline.corpus.loader import filter_empty_text, load_corpus
from grading_pipeline.runner.batch_runner import build_grader, load_rubrics
from grading_pipeline.schemas import ExperimentConfig

N_CALLS = 16
CONFIG = Path("configs/pilot_temperature.yaml")
CONDITION = "single_pass_qwen3_8_27b_t000"
RESULTS_53 = Path("results/pilot_temperature") / CONDITION
OUTPUT = Path("results/t0_concurrency.json")

openai.OpenAI = functools.partial(openai.OpenAI, max_retries=0)


def select_submission(rubrics, subs) -> tuple[str, int]:
    """Most distinct totals at temperature 0 in step 5.3, without image rubrics."""
    totals = defaultdict(set)
    for path in RESULTS_53.glob("*.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["total_score"] is not None:
            totals[d["essay_id"]].add(d["total_score"])
    lab_key = {s.submission_id: s.lab_key for s in subs}
    image_rubrics = {rid for rid, r in rubrics.items()
                     if any(getattr(c, "requires_image_analysis", False) for c in r.criteria)}
    candidates = sorted((sid for sid in totals if lab_key[sid] not in image_rubrics),
                        key=lambda sid: (-len(totals[sid]), sid))
    return candidates[0], len(totals[candidates[0]])


def main() -> int:
    config = ExperimentConfig(**yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    cond = next(c for c in config.conditions if c.condition_id == CONDITION)
    rubrics = load_rubrics(config.rubric_dir)
    subs, _ = filter_empty_text(load_corpus(config.corpus_path))
    sub_id, n_distinct_53 = select_submission(rubrics, subs)
    sub = next(s for s in subs if s.submission_id == sub_id)
    print(f"Submission {sub_id} ({n_distinct_53} distinct totals at temperature 0 in step 5.3)")

    def one(_) -> dict:
        grader = build_grader(cond, rubrics[sub.lab_key], sub.lab_label, {})
        grader.set_repetition(cond.model.seed, 1)
        started = time.perf_counter()
        try:
            out = grader.grade(sub.submission_id, sub.text, sub.lab_description)
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}", "latency_s": time.perf_counter() - started}
        usage = out.usage()
        total = sum(cs.score for cs in out.criterion_scores) if out.parse_ok else None
        scores = {cs.criterion_id: cs.score for cs in out.criterion_scores} if out.parse_ok else None
        return {"error": None, "parse_ok": out.parse_ok, "total": total, "scores": scores,
                "responses": out.raw_responses, "n_calls": usage.n_calls,
                "prompt_tokens": usage.prompt_tokens, "cached_tokens": usage.cached_tokens,
                "seeds": grader.effective_seeds(), "latency_s": time.perf_counter() - started}

    block_a = [one(i) for i in range(N_CALLS)]
    with ThreadPoolExecutor(max_workers=N_CALLS) as pool:
        block_b = list(pool.map(one, range(N_CALLS)))

    summary = []
    for name, block in (("A (one after another)", block_a), ("B (at the same time)", block_b)):
        ok = [c for c in block if c["error"] is None]
        responses = {"\n===\n".join(c["responses"]) for c in ok}
        totals = sorted({c["total"] for c in ok if c["total"] is not None})
        errors = [c["error"] for c in block if c["error"] is not None]
        retries = sum(c["n_calls"] - 1 for c in ok)
        cached = [c["cached_tokens"] for c in ok]
        s = {"block": name, "calls": len(block), "errors": errors, "retries": retries,
             "distinct_responses": len(responses), "distinct_totals": totals, "cached_tokens": cached}
        summary.append(s)
        print(f"Block {name}: {len(ok)} of {len(block)} without error, {len(responses)} distinct "
              f"response(s), totals {totals}, {retries} retries, {len(errors)} error(s), "
              f"cached tokens {sorted(set(c for c in cached if c is not None))}")
        for e in errors:
            print(f"    {e[:160]}")
    OUTPUT.write_text(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(), "submission": sub_id,
        "distinct_totals_step_5_3": n_distinct_53, "condition": CONDITION,
        "summary": summary, "block_a": block_a, "block_b": block_b,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
