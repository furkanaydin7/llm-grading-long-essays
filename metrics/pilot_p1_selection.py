"""Evaluate the P1 comparison run of pilot step 5.2 (docs/pilot_decisions.md).

STRICT LAYER SEPARATION: reads only the result JSON files of the run and the
expert totals in data/corpus_included.csv. Never imports grading code and
never triggers model calls.

For each candidate: number of results, parse rate, mean absolute error (MAE)
of the total score against the expert total (0 to 60), mean signed
difference, and Spearman correlation. Then applies rules 1 to 4 of P1 as
fixed on 2026-10-15.

Usage:
    python metrics/pilot_p1_selection.py results/pilot_p1_model_selection data/corpus_included.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# P1, "Candidates": pool membership and model type, as fixed on 2026-10-15.
POOLS = {
    "M": ["Qwen/Qwen3.8-27B", "google/gemma-4-31B-it", "gpt-5.6-luna"],
    "T": ["deepseek-ai/DeepSeek-V4-Flash-0731", "zai-org/GLM-5.2", "gpt-5.6-luna"],
}
COMMERCIAL = {"gpt-5.6-luna"}
MIN_PARSE_RATE = 0.95  # P1, rule 1
POOL_M_MARGIN = 2.0  # P1, rule 3: points on the 0-60 scale


def load(results_dir: str, corpus_csv: str) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(results_dir).glob("*/*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"model": r["model"], "essay_id": r["essay_id"],
                     "parse_ok": r["parse_ok"], "total_score": r["total_score"]})
    df = pd.DataFrame(rows)
    expert = pd.read_csv(corpus_csv).set_index("submission_id")["points_total"]
    df["expert_total"] = df["essay_id"].map(expert)
    if df["expert_total"].isna().any():
        missing = df.loc[df["expert_total"].isna(), "essay_id"].unique()
        raise KeyError(f"no expert total for {list(missing)}")
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for model, g in df.groupby("model"):
        valid = g[g["parse_ok"]]
        diff = valid["total_score"] - valid["expert_total"]
        out.append({
            "model": model,
            "n": len(g),
            "parse_rate": len(valid) / len(g),
            "mae": diff.abs().mean(),
            "mean_diff": diff.mean(),
            # Spearman as Pearson on average ranks; avoids a scipy dependency.
            "spearman": valid["total_score"].rank().corr(valid["expert_total"].rank()),
        })
    return pd.DataFrame(out).set_index("model").sort_values("mae")


def apply_rules(s: pd.DataFrame) -> None:
    print("\nRule 1 (parse rate >= 95 %):")
    failing = s.index[s["parse_rate"] < MIN_PARSE_RATE].tolist()
    print("  all candidates pass" if not failing else f"  below threshold: {failing}")

    pool_mae = {}
    for pool, models in POOLS.items():
        chosen = [m for m in models if m in s.index and m not in failing]
        n_open = sum(m not in COMMERCIAL for m in chosen)
        ok = len(chosen) == 3 and n_open >= 2
        pool_mae[pool] = s.loc[chosen, "mae"].mean() if ok else None
        print(f"Rule 2, pool {pool}: {chosen} -> "
              + (f"mean MAE {pool_mae[pool]:.2f}" if ok else "cannot field three models"))

    if pool_mae["M"] is None and pool_mae["T"] is None:
        print("Rule 2: neither pool can be selected; decide anew (decision log)")
        return
    if pool_mae["T"] is None:
        selected = "M"
    elif pool_mae["M"] is None:
        selected = "T"
    else:
        selected = "M" if pool_mae["M"] <= pool_mae["T"] + POOL_M_MARGIN else "T"
    print(f"Rule 3: pool {selected} selected "
          f"(M {pool_mae['M']}, T {pool_mae['T']}, margin {POOL_M_MARGIN})")

    open_models = [m for m in POOLS[selected] if m not in COMMERCIAL and m in s.index]
    best = s.loc[open_models].sort_values(["mae", "spearman"], ascending=[True, False])
    print(f"Rule 4: best open-weight model for the RAG conditions: {best.index[0]}")


def main(results_dir: str, corpus_csv: str) -> None:
    s = summarise(load(results_dir, corpus_csv))
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
        print(s.to_string())
    apply_rules(s)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
