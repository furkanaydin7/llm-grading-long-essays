"""Comparison of repaired responses with the stored scores and rationales.

Open item 198, decision log entry of 2026-11-16, "Count of repaired
responses and comparison with their raw text". A repaired response counts
as unchanged if every stored score equals the score in its raw text and
every stored rationale occurs in the raw text once JSON escape sequences are
resolved and whitespace is collapsed. The normalisation was developed and
tested on ``results/main`` (the first run, which is not evaluated) and fixed
before the script was applied to ``results/main_v2``.

Assignment of a repaired response to the stored values:
- ``results/main_v2``: ``repaired_responses`` holds the raw text of every call
  with ``json_repaired`` in the order of the calls
  (``ArchitectureOutput.repaired_responses``). Single-pass compares all
  ``criterion_scores``, criterion-by-criterion the entry of the criterion of
  the call, multi-agent the entry of ``agent_scores`` for agent and
  criterion. A failed call is not compared.
- First run (no ``calls``): single-pass compares all ``criterion_scores``,
  criterion-by-criterion the entry of the single criterion named in the raw
  text. Multi-agent stored only the aggregated score, so its responses are
  counted as not assignable. The first run also stored the raw text of
  repaired attempts that failed validation and were retried, and without
  call records these cannot be told apart from the response that was kept.

The script writes counts and identifiers only, never a rationale or a raw
text (option (i) of 2026-11-22). Responses that do not count as unchanged
are inspected by hand.

STRICT LAYER SEPARATION: reads only the result files; no import from the
grading code.

Usage:
    python metrics/repair_check.py results/main_v2 [--out-dir <directory>]

Outputs:
    repair_check_counts.csv   per condition: repaired responses, compared,
                              unchanged, changed and not assignable
    repair_check_flagged.csv  identifiers of every response that is changed
                              or not assignable, with the reason
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

_ESCAPE = re.compile(r'\\(["\\/bfnrt\']|u[0-9a-fA-F]{4})')
_SIMPLE = {'"': '"', "'": "'", "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r",
           "t": "\t"}
_ID = re.compile(r'"criterion_id"\s*:\s*"([^"]*)"')
_SCORE = re.compile(r'"score"\s*:\s*(-?\d+(?:\.\d+)?)')
COUNT_COLUMNS = ["n_repaired", "n_compared", "n_unchanged", "n_changed", "n_not_assignable"]


def normalise(text: str) -> str:
    """Resolve escape sequences and collapse whitespace.

    Besides the JSON escapes, ``\\'`` is resolved to an apostrophe: it is not
    valid JSON, and the repair turns it into an apostrophe (found on the
    first run, 2026-11-22).
    """
    def unescape(m: re.Match) -> str:
        code = m.group(1)
        return chr(int(code[1:], 16)) if code[0] == "u" else _SIMPLE[code]
    return re.sub(r"\s+", " ", _ESCAPE.sub(unescape, text)).strip()


def raw_scores(raw: str) -> dict[str, float]:
    """Score per criterion id named in the raw text; ids named twice are dropped."""
    ids = list(_ID.finditer(raw))
    names = Counter(m.group(1) for m in ids)
    out = {}
    for i, m in enumerate(ids):
        end = ids[i + 1].start() if i + 1 < len(ids) else len(raw)
        score = _SCORE.search(raw, m.end(), end)
        if names[m.group(1)] == 1 and score:
            out[m.group(1)] = float(score.group(1))
    return out


def single_score(raw: str) -> float | None:
    """The one score of a response for a single criterion, or None if not unique."""
    found = _SCORE.findall(raw)
    return float(found[0]) if len(found) == 1 else None


def compare(raw: str, stored: list[dict], single: bool) -> str:
    """'unchanged', 'score_differs', 'rationale_not_found' or 'not_assignable'."""
    if not stored:
        return "not_assignable"
    text = normalise(raw)
    if single:
        if len(stored) != 1:
            return "not_assignable"
        score = single_score(raw)
        scores = {stored[0]["criterion_id"]: score} if score is not None else {}
    else:
        scores = raw_scores(raw)
    for entry in stored:
        if entry["criterion_id"] not in scores:
            return "not_assignable"
        if scores[entry["criterion_id"]] != float(entry["score"]):
            return "score_differs"
        if normalise(entry["rationale"]) not in text:
            return "rationale_not_found"
    return "unchanged"


def _assignments(record: dict):
    """Yield (agent, criterion_id, raw, stored entries, single) per repaired response."""
    raws = record.get("repaired_responses") or []
    arch = record["architecture"]
    scores = record.get("criterion_scores") or []
    if record.get("calls") is not None:
        calls = [c for c in record["calls"] if c.get("json_repaired")]
        if len(calls) != len(raws):
            for raw in raws:
                yield None, None, raw, [], False
            return
        for call, raw in zip(calls, raws):
            if call.get("failure"):
                continue
            agent, crit = call.get("agent"), call.get("criterion_id")
            if arch == "single_pass":
                yield agent, crit, raw, scores, False
            elif arch == "criterion_by_criterion":
                yield agent, crit, raw, [s for s in scores if s["criterion_id"] == crit], True
            else:
                entries = [s for s in record.get("agent_scores") or []
                           if s.get("agent") == agent and s["criterion_id"] == crit]
                yield agent, crit, raw, entries, True
        return
    for raw in raws:  # first run: no call records
        if arch == "single_pass":
            yield None, None, raw, scores, False
        elif arch == "criterion_by_criterion":
            named = {m.group(1) for m in _ID.finditer(raw)}
            crit = next(iter(named)) if len(named) == 1 else None
            yield None, crit, raw, [s for s in scores if s["criterion_id"] == crit], True
        else:
            yield None, None, raw, [], True


def check(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts: dict[str, Counter] = defaultdict(Counter)
    flagged = []
    for r in records:
        cid = r["condition_id"]
        counts[cid]["n_repaired"] += len(r.get("repaired_responses") or [])
        for agent, crit, raw, stored, single in _assignments(r):
            outcome = compare(raw, stored, single)
            c = counts[cid]
            if outcome == "not_assignable":
                c["n_not_assignable"] += 1
            else:
                c["n_compared"] += 1
                c["n_unchanged" if outcome == "unchanged" else "n_changed"] += 1
            if outcome != "unchanged":
                flagged.append({"condition_id": cid, "essay_id": r["essay_id"],
                                "repetition": r["repetition"], "agent": agent,
                                "criterion_id": crit, "reason": outcome})
    table = pd.DataFrame([{"condition_id": cid, **{k: c[k] for k in COUNT_COLUMNS}}
                          for cid, c in sorted(counts.items())],
                         columns=["condition_id", *COUNT_COLUMNS])
    return table, pd.DataFrame(flagged, columns=["condition_id", "essay_id", "repetition",
                                                 "agent", "criterion_id", "reason"])


def load_records(results_dir: str) -> list[dict]:
    records = []
    for path in sorted(Path(results_dir).glob("**/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "condition_id" in data:
            records.append(data)
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("--out-dir", default=None,
                   help="where to write the CSV files (default: results_dir)")
    args = p.parse_args()
    table, flagged = check(load_records(args.results_dir))
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "repair_check_counts.csv", index=False)
    flagged.to_csv(out_dir / "repair_check_flagged.csv", index=False)
    print(table.to_string(index=False))
    print(f"flagged responses: {len(flagged)}; "
          f"by reason: {flagged['reason'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
