"""Evaluate the image feasibility test (P2 in docs/pilot_decisions.md, D10).

STRICT LAYER SEPARATION: reads only the result JSON files of the two runs and,
optionally, the console log of the run with images. Never imports grading
code and never triggers model calls.

The run with images (configs/pilot_images.yaml) and the same run without
images (configs/pilot_images_text.yaml) grade the same 16 submissions with the
same conditions. Per condition, the script reports the results expected,
stored and valid, the parse rate, retries, truncated responses, the number of
images sent per result, the prompt tokens with and without images and their
difference, and the median latency per call. Tasks that the runner aborted,
for example because a hoster rejected a request, leave no result file. They
are counted as missing and, if the log is given, listed with their error
message. No agreement value is computed (P2).

Usage:
    python metrics/pilot_images.py results/pilot_images results/pilot_images_text [run_log.txt]
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

import pandas as pd

SUBSET = Path("configs/pilot_images_subset.csv")
PARSE_RATE_MIN = 0.95  # P2 rule 3, taken over from P1 and P4


def load(results_dir: str) -> dict[str, dict[str, dict]]:
    """Results by condition and submission."""
    out: dict[str, dict[str, dict]] = {}
    root = Path(results_dir)
    if not root.exists():
        return out
    for cond in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(cond.glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            out.setdefault(cond.name, {})[r["essay_id"]] = r
    return out


def aborted(log_path: str | None) -> dict[str, list[str]]:
    """ABORTED lines of the runner log, by condition."""
    found: dict[str, list[str]] = {}
    if not log_path:
        return found
    pattern = re.compile(r"^\[(?P<cond>[^\]]+)\] (?P<essay>\S+) rep\d+: ABORTED \((?P<err>.*)\)$")
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        m = pattern.match(line.strip())
        if m:
            found.setdefault(m["cond"], []).append(f"{m['essay']}: {m['err'][:160]}")
    return found


def summarise(with_dir: str, text_dir: str, log_path: str | None = None):
    expected = len(pd.read_csv(SUBSET))
    imgs, text, errors = load(with_dir), load(text_dir), aborted(log_path)
    rows = []
    for cond in sorted(set(imgs) | set(errors)):
        res = imgs.get(cond, {})
        valid = [r for r in res.values() if r["parse_ok"]]
        usage = [r["usage"] for r in res.values() if r.get("usage")]
        pairs = [(r["usage"]["prompt_tokens"], text[cond][e]["usage"]["prompt_tokens"],
                  len(r["provenance"]["image_hashes"]))
                 for e, r in res.items()
                 if cond in text and e in text[cond]
                 and r["usage"]["prompt_tokens"] is not None
                 and text[cond][e]["usage"]["prompt_tokens"] is not None]
        extra = [w - t for w, t, _ in pairs]
        n_img = [len(r["provenance"]["image_hashes"]) for r in res.values()]
        rows.append({
            "condition": cond,
            "expected": expected,
            "stored": len(res),
            "missing": expected - len(res),
            "aborted_in_log": len(errors.get(cond, [])),
            "valid": len(valid),
            # Over the stored results. A task that a hoster rejected leaves no
            # result and falls under rules 1 and 2 of P2, not under rule 3.
            "parse_rate": len(valid) / len(res) if res else float("nan"),
            "rule3_pass": bool(res) and len(valid) / len(res) >= PARSE_RATE_MIN,
            "retries": sum(u["n_retries"] for u in usage),
            "truncated": sum(u["n_truncated"] for u in usage),
            "images_max": max(n_img) if n_img else 0,
            "images_total": sum(n_img),
            "prompt_tokens_with": sum(w for w, _, _ in pairs),
            "prompt_tokens_without": sum(t for _, t, _ in pairs),
            "image_tokens": sum(extra),
            "paired_results": len(pairs),
            "latency_per_call_median_s": statistics.median(
                u["latency_s"] / u["n_calls"] for u in usage) if usage else float("nan"),
        })
    return pd.DataFrame(rows), errors


def main(with_dir: str, text_dir: str, log_path: str | None = None) -> None:
    s, errors = summarise(with_dir, text_dir, log_path)
    with pd.option_context("display.width", 260, "display.max_columns", None):
        print(s.round(3).to_string(index=False))
    for cond, msgs in errors.items():
        print(f"\nAborted tasks in {cond}:")
        for m in msgs:
            print("  " + m)
    # P2 rule 3 is evaluated per model over its results with images.
    if not s.empty and not s["rule3_pass"].all():
        print("\nP2 rule 3: parse rate below 95 % in", s.loc[~s["rule3_pass"], "condition"].tolist())


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(*sys.argv[1:])
