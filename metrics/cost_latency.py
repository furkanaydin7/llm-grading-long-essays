"""Cost and latency per condition from the stored usage of the results.

Open item 294, decision log entries of 2026-11-14 ("Cost and latency
computed from the provenance of the re-run") and of 2026-11-15 (cache-write
tokens that were not reported). Two tables are written:

    cost_latency.csv      per condition: results, calls, calls with client
                          retries, input tokens split into uncached, cached
                          and cache-write tokens, output tokens, cost in USD
                          and the median latency per call.
    cost_by_provider.csv  per provider: computed cost, the computed cost of
                          further result directories that the bill also
                          covers (for example the trial run), the billed
                          amount and the difference.

Rules:
- Prices are those of the hoster snapshot of 2026-11-12 in
  ``docs/run_log.md``, in USD per million tokens.
- Uncached input tokens are the prompt tokens minus the cached and the
  cache-write tokens. A result in which the two parts exceed the prompt
  tokens is counted, and its uncached tokens are set to zero.
- A provider without a price for cached or cache-write tokens does not
  report them, and they count as zero.
- Where a provider with a cache-write price did not report the cache-write
  tokens of a result, the cost is given as a range. The lower bound charges
  the uncached input tokens of the result at the input price, the upper
  bound at the cache-write price. The number of such results is reported.
- The median latency covers the calls without client retries. Calls with at
  least one client retry are counted separately (open item 217).
- Every call of a result enters, including the retry of a failed first
  attempt and the calls of a failed result, because all of them were paid.
No interval and no test is computed.

STRICT LAYER SEPARATION: reads only the files under ``results/``; no import
from the grading code.

Usage:
    python metrics/cost_latency.py results/main_v2 \
        [--also results/trial_v2] [--billed DeepInfra=54.56 OpenAI=9.79] \
        [--out-dir <directory>]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd

# USD per million tokens; hoster snapshot of 2026-11-12 (docs/run_log.md).
# None: the provider states no such price and does not report the tokens.
PRICES = {
    "Qwen/Qwen3.8-27B": {"provider": "DeepInfra", "input": 0.15, "cached": 0.0375,
                         "cache_write": None, "output": 1.875},
    "google/gemma-4-31B-it": {"provider": "DeepInfra", "input": 0.20, "cached": None,
                              "cache_write": None, "output": 0.40},
    "gpt-5.6-luna": {"provider": "OpenAI", "input": 0.20, "cached": 0.02,
                     "cache_write": 0.25, "output": 1.20},
}
SUMS = ("n_results", "n_calls", "n_calls_with_client_retries", "uncached_input_tokens",
        "cached_input_tokens", "cache_write_tokens", "output_tokens",
        "n_results_cache_write_not_reported", "uncached_input_tokens_of_these_results",
        "n_results_parts_exceed_prompt_tokens", "cost_usd_low", "cost_usd_high")


def load_records(results_dir: str) -> list[dict]:
    records = []
    for path in sorted(Path(results_dir).glob("**/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "condition_id" in data:
            records.append(data)
    return records


def result_cost(record: dict) -> dict[str, float]:
    """Token split and cost bounds of one result."""
    model = record["model"]
    if model not in PRICES:
        raise KeyError(f"no price recorded for model {model!r}")
    price, usage = PRICES[model], record.get("usage") or {}
    prompt, output = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if prompt is None or output is None:
        raise ValueError(f"{record['condition_id']} {record['essay_id']} rep "
                         f"{record['repetition']}: token counts are missing")
    cached = usage.get("cached_tokens")
    if cached is None:
        if price["cached"] is not None:
            raise ValueError(f"{record['condition_id']} {record['essay_id']}: cached "
                             "tokens are missing although the provider has a cache price")
        cached = 0
    write = usage.get("cache_write_tokens")
    write_unknown = write is None and price["cache_write"] is not None
    write = write or 0
    exceeds = cached + write > prompt
    uncached = max(prompt - cached - write, 0)
    fixed = (cached * (price["cached"] or 0.0) + write * (price["cache_write"] or 0.0)
             + output * price["output"])
    low = (uncached * price["input"] + fixed) / 1e6
    high = (uncached * price["cache_write"] + fixed) / 1e6 if write_unknown else low
    return {"uncached_input_tokens": uncached, "cached_input_tokens": cached,
            "cache_write_tokens": write, "output_tokens": output,
            "n_results_cache_write_not_reported": int(write_unknown),
            "uncached_input_tokens_of_these_results": uncached if write_unknown else 0,
            "n_results_parts_exceed_prompt_tokens": int(exceeds),
            "cost_usd_low": low, "cost_usd_high": high}


def cost_latency(records: list[dict]) -> pd.DataFrame:
    """One row per condition."""
    sums: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(SUMS, 0))
    latencies: dict[str, list[float]] = defaultdict(list)
    meta = {}
    for r in records:
        cid = r["condition_id"]
        meta[cid] = {"model": r["model"], "provider": PRICES[r["model"]]["provider"]
                     if r["model"] in PRICES else None,
                     "architecture": r.get("architecture"), "rag_enabled": r.get("rag_enabled")}
        s = sums[cid]
        for key, value in result_cost(r).items():
            s[key] += value
        s["n_results"] += 1
        for call in r.get("calls") or []:
            s["n_calls"] += 1
            retries, latency = call.get("client_retries"), call.get("latency_s")
            if retries is None or latency is None:
                raise ValueError(f"{cid} {r['essay_id']}: a call lacks its client "
                                 "retries or its latency")
            if retries > 0:
                s["n_calls_with_client_retries"] += 1
            else:
                latencies[cid].append(latency)
    rows = []
    for cid in sorted(sums):
        lat = latencies[cid]
        rows.append({"condition_id": cid, **meta[cid], **sums[cid],
                     "n_calls_in_latency": len(lat),
                     "median_latency_s": statistics.median(lat) if lat else float("nan")})
    return pd.DataFrame(rows, columns=["condition_id", "model", "provider", "architecture",
                                       "rag_enabled", *SUMS, "n_calls_in_latency",
                                       "median_latency_s"])


def cost_by_provider(table: pd.DataFrame, also: pd.DataFrame | None = None,
                     billed: dict[str, float] | None = None) -> pd.DataFrame:
    """Computed against billed cost per provider.

    ``also`` is the table of further result directories covered by the same
    bill. The difference is the billed amount minus the computed cost of
    both, for the lower and the upper bound.
    """
    billed = billed or {}
    cols = ["cost_usd_low", "cost_usd_high"]
    main = table.groupby("provider")[cols].sum()
    other = (also.groupby("provider")[cols].sum() if also is not None and len(also)
             else pd.DataFrame(columns=cols))
    rows = []
    for provider in sorted(set(main.index) | set(other.index) | set(billed)):
        m = main.loc[provider] if provider in main.index else pd.Series(0.0, index=cols)
        o = other.loc[provider] if provider in other.index else pd.Series(0.0, index=cols)
        b = billed.get(provider, float("nan"))
        rows.append({"provider": provider,
                     "computed_cost_usd_low": m["cost_usd_low"],
                     "computed_cost_usd_high": m["cost_usd_high"],
                     "other_runs_cost_usd_low": o["cost_usd_low"],
                     "other_runs_cost_usd_high": o["cost_usd_high"],
                     "billed_cost_usd": b,
                     "difference_usd_low_bound": b - m["cost_usd_low"] - o["cost_usd_low"],
                     "difference_usd_high_bound": b - m["cost_usd_high"] - o["cost_usd_high"]})
    return pd.DataFrame(rows)


def _parse_billed(items: list[str]) -> dict[str, float]:
    billed = {}
    for item in items:
        provider, _, amount = item.partition("=")
        billed[provider] = float(amount)
    return billed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results_dir")
    p.add_argument("--also", action="append", default=[],
                   help="further result directory covered by the same bill (repeatable)")
    p.add_argument("--billed", nargs="*", default=[], metavar="PROVIDER=USD",
                   help="billed amount per provider (docs/run_log.md)")
    p.add_argument("--out-dir", default=None,
                   help="where to write the CSV files (default: results_dir)")
    args = p.parse_args()

    table = cost_latency(load_records(args.results_dir))
    also = cost_latency([r for d in args.also for r in load_records(d)]) if args.also else None
    out_dir = Path(args.out_dir or args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"cost_latency.csv": table,
              "cost_by_provider.csv": cost_by_provider(table, also, _parse_billed(args.billed))}
    for name, df in tables.items():
        df.to_csv(out_dir / name, index=False)
        print(f"wrote {out_dir / name} ({len(df)} rows)")


if __name__ == "__main__":
    main()
