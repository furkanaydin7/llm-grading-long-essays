"""Cost and runtime projection of the main runs (master plan step 5.7, P5).

Projects the API cost of one repetition of every condition of a main-run
config from the token counts and latencies that the pilot runs stored in
results/ (field ``usage`` of every result, open item 125), and applies the
repetition rule of P5 (docs/pilot_decisions.md): the main runs use the
largest k in {3, 4, 5} for which k + 1 repetitions fit the remaining budget.

Projection method C (decided 2026-10-25, recorded in P5) enters the rule:
  * Prompt tokens per call are modelled per model and call type as
    a + b * text_word_count (least squares over the text-only pilot results),
    plus the measured image tokens per image and call times the image count
    of the submission. The pilot subset was drawn by expert score, not by
    length, and the image pilot holds only submissions with images, so the
    per-submission means of the pilots do not represent the corpus.
  * Calls per submission follow the architectures: one for single-pass, one
    per rubric criterion for criterion-by-criterion, three per criterion for
    multi-agent (D9), times the measured retry factor.
  * Completion tokens per call are the pilot mean per model and call type.
  * Every prompt token is charged at the uncached input price. For
    GPT-5.6 Luna this is the cache-write price, the higher of the two prices
    OpenAI charges for an uncached token. Cache hits depend on the state of
    the hoster and the order of the calls, which the config does not
    control, so the projection is an upper bound.
  * RAG conditions add top_k * chunk_size characters for every rubric
    criterion of a call, converted to tokens with the characters per word of
    the knowledge bases and the slope b of the model. Retrieval is in fact
    restricted to the criteria of docs/rag_criteria.yaml (D6b), so this is
    also an upper bound.
Methods A (per-submission pilot means) and B (method C with the measured
cache share) are reported for comparison only.

Prices are those charged, reconstructed from the provider exports of
2026-10-25: DeepInfra usage export for October 2026 (rate per token per
line) and OpenAI cost and usage exports of 2026-09-25 to 2026-10-25, whose
daily costs are reproduced exactly by the rates below.

The script reads results/, data/corpus_included.csv, rubric/ and
knowledge_base/ and writes aggregates only.

Usage:
    python3 scripts/project_main_cost.py configs/main.yaml \
        --pilot-cost-usd 6.64 --usd-chf 0.8251 --budget-chf 200 \
        [--output docs/cost_projection.md]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# USD per million tokens: uncached input, cached input, output.
# "uncached" for GPT-5.6 Luna is the cache-write price (0.25); OpenAI charges
# 0.20 for uncached tokens that are not written to the cache.
PRICES = {
    "Qwen/Qwen3.8-27B": {"uncached": 0.15, "cached": 0.0375, "output": 1.875},
    "google/gemma-4-31B-it": {"uncached": 0.20, "cached": 0.20, "output": 0.40},
    "gpt-5.6-luna": {"uncached": 0.25, "cached": 0.02, "output": 1.20},
}
PILOT_DIRS = ["pilot_p1_model_selection", "pilot_temperature", "pilot_images",
              "pilot_images_text", "pilot_multi_agent"]
CANDIDATE_K = (3, 4, 5)


def load_pilot_results(results_dir: Path, corpus: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d in PILOT_DIRS:
        for f in glob.glob(str(results_dir / d / "**" / "*.json"), recursive=True):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            u = r.get("usage")
            if not u or r["essay_id"] not in corpus.index or r["model"] not in PRICES:
                continue
            s = corpus.loc[r["essay_id"]]
            rows.append({
                "exp": r["experiment_id"], "model": r["model"],
                "arch": r["architecture"], "sid": r["essay_id"],
                "words": s.text_word_count, "images": s.image_count,
                "n_crit": s.n_crit, "calls": u["n_calls"],
                "prompt": u["prompt_tokens"], "completion": u["completion_tokens"],
                "cached": u.get("cached_tokens") or 0, "latency": u["latency_s"],
            })
    df = pd.DataFrame(rows)
    df["ctype"] = np.where(df.arch == "single_pass", "single_pass_call", "criterion_call")
    df["expected_calls"] = np.select(
        [df.arch == "single_pass", df.arch == "multi_agent"],
        [1, 3 * df.n_crit], default=df.n_crit)
    return df


def fit_call_models(df: pd.DataFrame) -> dict:
    models = {}
    for (m, ct), g in df.groupby(["model", "ctype"]):
        text = g[g.exp != "pilot_images"]
        b, a = np.polyfit(text.words, text.prompt / text.calls, 1)
        img = g[g.exp == "pilot_images"].set_index("sid")
        txt = g[g.exp == "pilot_images_text"].set_index("sid")
        j = img.join(txt, rsuffix="_t", how="inner")
        per_image = float(((j.prompt / j.calls - j.prompt_t / j.calls_t) / j.images).median())
        models[(m, ct)] = {
            "a": a, "b": b, "per_image": per_image,
            "completion": float((text.completion / text.calls).mean()),
            "retry": float(text.calls.sum() / text.expected_calls.sum()),
            "cache_share": float(text.cached.sum() / text.prompt.sum()),
            "latency": float((text.latency / text.calls).mean()),
            "n_results": len(text),
        }
    return models


def calls_per_submission(arch: str, subs: pd.DataFrame) -> pd.Series:
    if arch == "single_pass":
        return pd.Series(1, index=subs.index)
    if arch == "multi_agent":
        return 3 * subs.n_crit
    return subs.n_crit


def project_condition(cond: dict, subs: pd.DataFrame, models: dict,
                      kb_chars_per_word: float, use_cache: bool) -> dict:
    m = cond["model"]["model"]
    arch = cond["architecture"]
    ct = "single_pass_call" if arch == "single_pass" else "criterion_call"
    p = models[(m, ct)]
    price = PRICES[m]
    calls = calls_per_submission(arch, subs) * p["retry"]
    rag = cond.get("rag") or {}
    rag_tokens = 0.0
    if rag.get("enabled"):
        per_criterion = rag["top_k"] * rag["chunk_size"] / kb_chars_per_word * p["b"]
        rag_tokens = per_criterion * (subs.n_crit if arch == "single_pass" else 1)
    prompt_call = p["a"] + p["b"] * subs.text_word_count + p["per_image"] * subs.image_count + rag_tokens
    prompt = float((prompt_call * calls).sum())
    completion = float((p["completion"] * calls).sum())
    share = p["cache_share"] if use_cache else 0.0
    cost = (prompt * (1 - share) * price["uncached"] + prompt * share * price["cached"]
            + completion * price["output"]) / 1e6
    hours = float((p["latency"] * calls).sum()) / cond["model"].get("max_concurrency", 1) / 3600
    return {"condition": cond["condition_id"], "submissions": len(subs),
            "calls": float(calls.sum()), "prompt_tokens": prompt,
            "completion_tokens": completion, "cost": cost, "hours": hours}


def method_a(cond: dict, subs: pd.DataFrame, df: pd.DataFrame) -> float:
    """Per-submission pilot means at the charged prices, measured cache."""
    m = cond["model"]["model"]
    pr = PRICES[m]
    d = df[df.model == m].copy()
    d["cost"] = ((d.prompt - d.cached) * pr["uncached"] + d.cached * pr["cached"]
                 + d.completion * pr["output"]) / 1e6
    mean = d.groupby(["exp", "arch"]).cost.mean()
    cbc_img = mean[("pilot_images", "criterion_by_criterion")]
    cbc_txt = mean[("pilot_images_text", "criterion_by_criterion")]
    per = {"single_pass": mean[("pilot_images", "single_pass")],
           "criterion_by_criterion": cbc_img,
           "multi_agent": mean[("pilot_multi_agent", "multi_agent")] * cbc_img / cbc_txt}
    return per[cond["architecture"]] * len(subs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--pilot-cost-usd", type=float, required=True)
    ap.add_argument("--usd-chf", type=float, required=True,
                    help="CHF per USD on the day of step 5.7")
    ap.add_argument("--budget-chf", type=float, default=200.0)
    ap.add_argument("--output", default="docs/cost_projection.md")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    corpus = pd.read_csv("data/corpus_included.csv").set_index("submission_id")
    corpus = corpus[corpus.word_count >= cfg.get("min_words", 1000)]
    n_crit = {Path(f).stem: len(json.loads(Path(f).read_text(encoding="utf-8"))["criteria"])
              for f in glob.glob(str(Path(cfg["rubric_dir"]) / "*.json"))}
    corpus["n_crit"] = corpus.lab_key.map(n_crit)
    kb_text = " ".join(Path(f).read_text(encoding="utf-8")
                       for f in glob.glob("knowledge_base/*/*.md")
                       if not f.endswith("SOURCES.md"))
    kb_cpw = len(kb_text) / len(kb_text.split())

    df = load_pilot_results(Path(cfg.get("results_dir", "results")), corpus)
    models = fit_call_models(df)

    rows, totals = [], {"A": 0.0, "B": 0.0, "C": 0.0}
    for cond in cfg["conditions"]:
        subs = corpus[corpus.lab_label.isin(cond["lab_filter"])] if cond.get("lab_filter") else corpus
        c = project_condition(cond, subs, models, kb_cpw, use_cache=False)
        b = project_condition(cond, subs, models, kb_cpw, use_cache=True)
        a = method_a(cond, subs, df)
        totals["A"] += a
        totals["B"] += b["cost"]
        totals["C"] += c["cost"]
        rows.append(c)

    budget_usd = args.budget_chf / args.usd_chf
    remaining = budget_usd - args.pilot_cost_usd
    fitting = [k for k in CANDIDATE_K if (k + 1) * totals["C"] <= remaining]
    k = max(fitting) if fitting else None

    out = ["# Cost projection of the main runs (step 5.7, P5)", "",
           f"Generated by `scripts/project_main_cost.py {args.config}`. "
           "Method C enters the rule of P5. Methods A and B are reported for comparison.", "",
           "## Budget", "",
           "| Quantity | Value |", "|---|---|",
           f"| Budget | {args.budget_chf:.2f} CHF |",
           f"| Exchange rate | {args.usd_chf:.4f} CHF per USD |",
           f"| Budget in USD | {budget_usd:.2f} |",
           f"| Charged cost of all pilot runs | {args.pilot_cost_usd:.2f} USD |",
           f"| Remaining budget | {remaining:.2f} USD |", "",
           "## Measured per-call parameters (text-only pilot results)", "",
           "| Model | Call type | Results | Prompt tokens a | Tokens per word b | Image tokens per image | Completion tokens | Retry factor | Cache share | Latency per call (s) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for (m, ct), p in sorted(models.items()):
        out.append(f"| {m} | {ct} | {p['n_results']} | {p['a']:.0f} | {p['b']:.3f} | {p['per_image']:.0f} | "
                   f"{p['completion']:.0f} | {p['retry']:.3f} | {p['cache_share']:.3f} | {p['latency']:.1f} |")
    out += ["", f"Characters per word in the knowledge bases: {kb_cpw:.2f}.", "",
            "## Projection per repetition, method C", "",
            "| Condition | Submissions | Calls | Prompt tokens (M) | Completion tokens (M) | Cost (USD) | Hours at max_concurrency |",
            "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['condition']} | {r['submissions']} | {r['calls']:.0f} | {r['prompt_tokens']/1e6:.2f} | "
                   f"{r['completion_tokens']/1e6:.3f} | {r['cost']:.2f} | {r['hours']:.2f} |")
    out.append(f"| **Total** | | {sum(r['calls'] for r in rows):.0f} | "
               f"{sum(r['prompt_tokens'] for r in rows)/1e6:.2f} | "
               f"{sum(r['completion_tokens'] for r in rows)/1e6:.3f} | {totals['C']:.2f} | "
               f"{sum(r['hours'] for r in rows):.2f} (sequential), {max(r['hours'] for r in rows):.2f} (parallel) |")
    out += ["", "## Rule of P5", "",
            "| k | Repetitions projected (k + 1) | Method A | Method B | Method C | Fits (method C) |",
            "|---|---|---|---|---|---|"]
    for kk in CANDIDATE_K:
        out.append(f"| {kk} | {kk + 1} | {(kk + 1) * totals['A']:.2f} | {(kk + 1) * totals['B']:.2f} | "
                   f"{(kk + 1) * totals['C']:.2f} | {'yes' if kk in fitting else 'no'} |")
    out += ["", f"**Result:** k = {k}." if k else "**Result:** no candidate fits."]
    Path(args.output).write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
