"""Evaluations of the result fields added under experiment-freeze-v2.

Open item 285, decision log entry of 2026-11-12 (K1, K2, K7, K8, K15 and the
"Rule for the agents"). Four tables are written:

    agent_unanimity.csv   per model: the share of criterion scores of valid
                          multi-agent results in Set A for which the three
                          agents did not return the same score. Baseline
                          condition only, because Set A is defined on the
                          baseline conditions (D4).
    d3_pair_check.csv     per multi-agent condition: whether the stored pair
                          of aggregated score and rationale follows K1. The
                          aggregated score must equal the majority vote of
                          the agent scores, and the stored rationale must
                          join exactly the rationales of the agents whose
                          score equals the aggregated score.
    attempt_failures.csv  per condition and attempt: calls by outcome (valid
                          or one of the seven failure categories of K2).
    call_summary.csv      per condition: results, calls, first attempts that
                          failed, retries that made them valid, calls with
                          text outside the JSON object, calls with client
                          retries (K7), aborted tasks (K8) and repaired
                          calls (open item 198).

The agent scores are used for the first two tables only. No further analysis
of agent disagreement is computed (rule of 2026-11-12). The D3 check is
mechanical: it shows that the stored pair was built by the rule of K1, not
that the content of a rationale supports its score.

Only counts are written and printed, never a rationale or a raw response.

STRICT LAYER SEPARATION: reads only the files under ``results/``; no import
from the grading code.

Usage:
    python metrics/result_fields.py results/main_v2 [--out-dir <directory>]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

try:  # run as a script: python metrics/result_fields.py ...
    import analysis_sets as sets
    import compute_metrics as cm
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import compute_metrics as cm

N_AGENTS = 3  # D9
# The failure categories of K2. Duplicated from
# src/grading_pipeline/schemas.py (FailureReason), which metrics/ must not
# import.
FAILURE_REASONS = (
    "truncated", "not_parsable", "unexpected_structure", "empty_rationale",
    "wrong_criterion_ids", "score_out_of_range", "non_integer_score",
)
ABORTS_FILE = "_aborts.jsonl"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_records(results_dir: str) -> list[dict]:
    """All result files of a results directory as dictionaries."""
    records = []
    for path in sorted(Path(results_dir).glob("**/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "condition_id" not in data:
            continue  # not a result file
        if data.get("calls") is None:
            raise ValueError(
                f"{path}: no call log; the result was not written in the "
                "format of experiment-freeze-v2")
        records.append(data)
    return records


def load_aborts(results_dir: str) -> tuple[list[dict], bool]:
    """Aborted tasks (K8) and whether the abort file exists.

    The runner creates the file with the first abort, so a missing file
    means that no task was aborted.
    """
    path = Path(results_dir) / ABORTS_FILE
    if not path.exists():
        return [], False
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()], True


# ---------------------------------------------------------------------------
# Agents (K1, rule for the agents)
# ---------------------------------------------------------------------------

def majority_score(scores: list[float]) -> float:
    """Majority vote of P6 with the median on a three-way split.

    Duplicated from ``MultiAgentGrader._aggregate`` in the grading code,
    which metrics/ must not import.
    """
    modes = statistics.multimode(scores)
    if len(modes) == 1 and scores.count(modes[0]) > 1:
        return modes[0]
    return statistics.median(scores)


def _agents_by_criterion(record: dict) -> dict[str, list[dict]]:
    by_criterion: dict[str, list[dict]] = defaultdict(list)
    for entry in record.get("agent_scores") or []:
        by_criterion[entry["criterion_id"]].append(entry)
    for entries in by_criterion.values():
        entries.sort(key=lambda e: e["agent"])
    return by_criterion


def _valid_multi_agent(records: list[dict]) -> list[dict]:
    return [r for r in records
            if r.get("architecture") == "multi_agent" and r["parse_ok"]]


def agent_unanimity(records: list[dict], set_a: dict[str, set[str]]) -> pd.DataFrame:
    """Share of criterion scores without unanimous agents, per model.

    ``set_a`` maps each model to the submissions of its Set A. Only valid
    results of the multi-agent baseline condition on these submissions
    enter.
    """
    counts: dict[str, Counter] = defaultdict(Counter)
    for r in _valid_multi_agent(records):
        if r.get("rag_enabled") or r["essay_id"] not in set_a.get(r["model"], set()):
            continue
        by_criterion = _agents_by_criterion(r)
        c = counts[r["model"]]
        c["n_results"] += 1
        for cs in r["criterion_scores"]:
            scores = [e["score"] for e in by_criterion.get(cs["criterion_id"], [])]
            if len(scores) != N_AGENTS:
                raise ValueError(
                    f"{r['condition_id']} {r['essay_id']} rep {r['repetition']} "
                    f"{cs['criterion_id']}: {len(scores)} agent scores in a valid result")
            c["n_criterion_scores"] += 1
            c["n_not_unanimous"] += len(set(scores)) > 1
    rows = []
    for model in sorted(counts):
        c = counts[model]
        n = c["n_criterion_scores"]
        rows.append({"model": model, "n_results": c["n_results"],
                     "n_criterion_scores": n,
                     "n_not_unanimous": c["n_not_unanimous"],
                     "share_not_unanimous": c["n_not_unanimous"] / n if n else float("nan")})
    return pd.DataFrame(rows, columns=["model", "n_results", "n_criterion_scores",
                                       "n_not_unanimous", "share_not_unanimous"])


def d3_pair_check(records: list[dict]) -> pd.DataFrame:
    """Check of the stored pair of aggregated score and rationale (K1).

    Covers every valid multi-agent result, with and without RAG.
    """
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in _valid_multi_agent(records):
        c = counts[(r["condition_id"], r["model"])]
        c["n_results"] += 1
        by_criterion = _agents_by_criterion(r)
        for cs in r["criterion_scores"]:
            c["n_pairs"] += 1
            agents = by_criterion.get(cs["criterion_id"], [])
            if len(agents) != N_AGENTS:
                c["n_agent_count_mismatch"] += 1
                continue
            expected = majority_score([e["score"] for e in agents])
            score_ok = float(expected) == float(cs["score"])
            joined = " | ".join(f"[agent {e['agent']}] {e['rationale']}"
                                for e in agents if e["score"] == cs["score"])
            rationale_ok = joined == cs["rationale"]
            c["n_score_mismatch"] += not score_ok
            c["n_rationale_mismatch"] += not rationale_ok
            c["n_pairs_consistent"] += score_ok and rationale_ok
    columns = ["condition_id", "model", "n_results", "n_pairs", "n_pairs_consistent",
               "n_score_mismatch", "n_rationale_mismatch", "n_agent_count_mismatch"]
    rows = [{"condition_id": cid, "model": model, **{k: c[k] for k in columns[2:]}}
            for (cid, model), c in sorted(counts.items())]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Calls (K2, K7, K8)
# ---------------------------------------------------------------------------

def attempt_failures(records: list[dict]) -> pd.DataFrame:
    """Calls per condition, attempt and outcome."""
    counts: Counter = Counter()
    conditions = {}
    for r in records:
        conditions[r["condition_id"]] = r.get("model")
        for call in r["calls"]:
            outcome = call.get("failure") or "valid"
            if outcome != "valid" and outcome not in FAILURE_REASONS:
                raise ValueError(f"unknown failure category {outcome!r}")
            counts[(r["condition_id"], call["attempt"], outcome)] += 1
    rows = []
    for cid in sorted(conditions):
        for attempt in (1, 2):
            for outcome in ("valid", *FAILURE_REASONS):
                rows.append({"condition_id": cid, "model": conditions[cid],
                             "attempt": attempt, "outcome": outcome,
                             "n_calls": counts[(cid, attempt, outcome)]})
    return pd.DataFrame(rows, columns=["condition_id", "model", "attempt",
                                       "outcome", "n_calls"])


def call_summary(records: list[dict], aborts: list[dict],
                 aborts_file_present: bool) -> pd.DataFrame:
    """Results, calls, retries, text outside the JSON object, client retries,
    aborted tasks and repaired calls per condition.

    ``n_json_repaired_calls`` counts calls whose response was repaired before
    validation, and ``n_results_with_repair`` the results with at least one
    such call (open item 198, decision log 2026-11-16).
    ``n_json_repaired_usage`` sums the counter stored in the usage of each
    result, as a cross-check of the count over the calls.

    A retry belongs to the first attempt of the same agent and criterion
    within one result. ``n_first_failed_without_retry`` counts failed first
    attempts for which the result stores no second attempt.
    """
    counts: dict[str, Counter] = defaultdict(Counter)
    models = {}
    for r in records:
        cid = r["condition_id"]
        models[cid] = r.get("model")
        c = counts[cid]
        c["n_results"] += 1
        c["n_failed_results"] += not r["parse_ok"]
        c["n_json_repaired_usage"] += (r.get("usage") or {}).get("n_json_repaired") or 0
        repaired = sum(bool(call.get("json_repaired")) for call in r["calls"])
        c["n_json_repaired_calls"] += repaired
        c["n_results_with_repair"] += repaired > 0
        attempts: dict[tuple, dict[int, dict]] = defaultdict(dict)
        for call in r["calls"]:
            c["n_calls"] += 1
            attempts[(call.get("agent"), call.get("criterion_id"))][call["attempt"]] = call
            outside = call.get("text_outside_json")
            if outside is not None:
                c["n_text_outside_known"] += 1
                c["n_text_outside"] += bool(outside)
            retries = call.get("client_retries")
            if retries is None:
                c["n_client_retries_unknown"] += 1
            else:
                c["n_calls_with_client_retries"] += retries > 0
        for by_attempt in attempts.values():
            first, second = by_attempt.get(1), by_attempt.get(2)
            if first is None:
                raise ValueError(f"{cid} {r['essay_id']}: a call has no first attempt")
            c["n_first_attempts"] += 1
            if first.get("failure"):
                c["n_first_failed"] += 1
                if second is None:
                    c["n_first_failed_without_retry"] += 1
                elif second.get("failure"):
                    c["n_retry_failed"] += 1
                else:
                    c["n_retry_valid"] += 1
    for abort in aborts:
        counts[abort["condition_id"]]["n_aborted_tasks"] += 1
        models.setdefault(abort["condition_id"], None)
    columns = ["n_results", "n_failed_results", "n_calls", "n_first_attempts",
               "n_first_failed", "n_retry_valid", "n_retry_failed",
               "n_first_failed_without_retry", "n_text_outside_known",
               "n_text_outside", "n_calls_with_client_retries",
               "n_client_retries_unknown", "n_aborted_tasks", "n_json_repaired_calls",
               "n_results_with_repair", "n_json_repaired_usage"]
    rows = []
    for cid in sorted(counts):
        c = counts[cid]
        known = c["n_text_outside_known"]
        rows.append({"condition_id": cid, "model": models[cid],
                     **{k: c[k] for k in columns},
                     "share_text_outside": c["n_text_outside"] / known if known else float("nan"),
                     "aborts_file_present": aborts_file_present})
    return pd.DataFrame(rows, columns=["condition_id", "model", *columns,
                                       "share_text_outside", "aborts_file_present"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("--out-dir", default=None,
                   help="where to write the CSV files (default: results_dir)")
    args = p.parse_args()

    table = cm.load_results(args.results_dir)
    sets.check_columns(table)
    set_a = {model: sets.set_a(table, model)[1] for model in sorted(table["model"].unique())}
    records = load_records(args.results_dir)
    aborts, present = load_aborts(args.results_dir)
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "agent_unanimity.csv": agent_unanimity(records, set_a),
        "d3_pair_check.csv": d3_pair_check(records),
        "attempt_failures.csv": attempt_failures(records),
        "call_summary.csv": call_summary(records, aborts, present),
    }
    for name, df in tables.items():
        df.to_csv(out_dir / name, index=False)
        print(f"wrote {out_dir / name} ({len(df)} rows)")


if __name__ == "__main__":
    main()
