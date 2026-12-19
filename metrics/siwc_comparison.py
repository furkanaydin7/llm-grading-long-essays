"""Evaluation of the runs through Sign in with ChatGPT.

Decision log entry of 2026-11-22 ("Evaluation of the runs through Sign in
with ChatGPT"), open items 233, 214 and 325.

STRICT LAYER SEPARATION: this module reads only result files, the expert
grades of the dataset and the rubric files. It imports nothing from the
grading code and triggers no model call.

One analysis with three single-pass conditions:
- GPT-5.6 Luna from the main runs (``results/main_v2``; decision log
  2026-11-12, bridge to Sign in with ChatGPT),
- GPT-5.6 Luna through Sign in with ChatGPT,
- Astra through Sign in with ChatGPT (``results/siwc`` on the branch
  ``feature/siwc-adapter``).
The analysis set holds the submissions that are valid in all five
repetitions of all three conditions. The statistics and the stratified
paired bootstrap are those of SRQ1 (``bootstrap.py``, decision log
2026-10-28). Two differences are reported: Luna through Sign in with
ChatGPT minus Luna through the API, and Astra minus Luna, both through Sign
in with ChatGPT. Token counts are summed per condition. No execution cost
is computed (open item 214).

Usage:
    python metrics/siwc_comparison.py \
        results/main_v2/single_pass_gpt_5_6_luna \
        ../grading-pipeline-siwc/results/siwc/siwc_single_pass \
        ../data/llm-grading-research-dataset/grades/grades_long.csv \
        [--corpus data/corpus_included.csv] [--rubric-dir rubric] \
        [--resamples 10000] [--seed 42] [--out-dir results/siwc_metrics]

Outputs in the output directory:
    siwc_statistics.csv    estimates with 95 % percentile intervals
    siwc_differences.csv   the two differences with intervals
    siwc_tokens.csv        token counts per condition
    siwc_token_matching.csv  input and reasoning tokens per grading, matched
                           by submission and repetition, with the number of
                           images (open item 339); with --tokens-only, only
                           this file is written and grades_csv may be omitted
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:  # run as a script: python metrics/siwc_comparison.py ...
    import analysis_sets as sets
    import bootstrap as bs
    import compute_metrics as cm
except ImportError:  # imported as part of a package
    from metrics import analysis_sets as sets
    from metrics import bootstrap as bs
    from metrics import compute_metrics as cm

API_LUNA = "single_pass_gpt_5_6_luna"
SIWC_LUNA = "single_pass_gpt_5_6_luna_siwc"
SIWC_ASTRA = "single_pass_gpt_6_astra_siwc"
CONDITIONS = (API_LUNA, SIWC_LUNA, SIWC_ASTRA)
# (a, b): the difference reported is a minus b.
COMPARISONS = ((SIWC_LUNA, API_LUNA), (SIWC_ASTRA, SIWC_LUNA))
# P9, rules 3 and 4: both runs are complete at k = 5 (run log on
# feature/siwc-adapter, 2026-11-06); the main runs have five repetitions (P5).
REPETITIONS = (1, 2, 3, 4, 5)
TOKEN_FIELDS = ("n_calls", "n_retries", "n_json_repaired", "prompt_tokens",
                "cached_tokens", "completion_tokens", "reasoning_tokens")


def load(api_dir: str, siwc_dir: str) -> pd.DataFrame:
    """Result rows of the three conditions; raises if one of them is missing."""
    frames = [cm.load_results(api_dir), cm.load_results(siwc_dir)]
    results = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    missing = [c for c in CONDITIONS if c not in set(results.get("condition_id", []))]
    if missing:
        raise ValueError(f"no result files for {missing}")
    results = results[results["condition_id"].isin(CONDITIONS)].reset_index(drop=True)
    if not (results["architecture"] == "single_pass").all():
        raise ValueError("all three conditions must be single-pass")
    return results


def analysis_set(results: pd.DataFrame) -> set[str]:
    """Submissions valid in all five repetitions of all three conditions."""
    essays = set(results["essay_id"])
    for cid in CONDITIONS:
        essays &= sets.valid_essays(results, cid, essays, list(REPETITIONS))
    return essays


def evaluate(results: pd.DataFrame, expert_totals: pd.Series, expert_criteria: pd.DataFrame,
             n_resamples: int = bs.N_RESAMPLES, seed: int = bs.SEED):
    """Statistics and differences on the common analysis set."""
    essays = analysis_set(results)
    analysis = bs.prepare(results, list(CONDITIONS), essays, expert_totals, expert_criteria)
    stat_df, diff_df = bs.run(analysis, COMPARISONS, n_resamples, seed)
    for df in (stat_df, diff_df):
        df.insert(0, "n_essays", len(analysis.essays))
    return stat_df, diff_df


def token_table(dirs) -> pd.DataFrame:
    """Sums of the stored usage fields per condition, over all result files."""
    rows = []
    for d in dirs:
        for path in sorted(Path(d).glob("**/*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("condition_id") not in CONDITIONS:
                continue
            usage = data.get("usage") or {}
            rows.append({"condition_id": data["condition_id"], "model": data.get("model"),
                         "n_results": 1, "n_parsed": int(bool(data.get("parse_ok"))),
                         **{k: usage.get(k) or 0 for k in TOKEN_FIELDS}})
    table = pd.DataFrame(rows).groupby(["condition_id", "model"], as_index=False).sum()
    order = {c: i for i, c in enumerate(CONDITIONS)}
    return table.sort_values("condition_id", key=lambda s: s.map(order)).reset_index(drop=True)


def token_matching(dirs) -> pd.DataFrame:
    """Input and reasoning tokens per grading of the three conditions, matched
    by submission and repetition, with the number of attached images (open
    item 339). Columns per condition: ``prompt_tokens__<condition_id>`` and
    ``reasoning_tokens__<condition_id>``."""
    rows = []
    for d in dirs:
        for path in sorted(Path(d).glob("**/*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            cid = data.get("condition_id")
            if cid not in CONDITIONS:
                continue
            usage = data.get("usage") or {}
            images = (data.get("provenance") or {}).get("image_hashes") or []
            rows.append({"essay_id": data["essay_id"], "repetition": data["repetition"],
                         "condition_id": cid, "n_images": len(images),
                         "prompt_tokens": usage.get("prompt_tokens") or 0,
                         "reasoning_tokens": usage.get("reasoning_tokens") or 0})
    df = pd.DataFrame(rows)
    images = df.groupby(["essay_id", "repetition"])["n_images"].agg(["min", "max"])
    if (images["min"] != images["max"]).any():
        raise ValueError("the number of images differs between the conditions of a grading")
    wide = df.pivot_table(index=["essay_id", "repetition"], columns="condition_id",
                          values=["prompt_tokens", "reasoning_tokens"], aggfunc="first")
    wide.columns = [f"{v}__{c}" for v, c in wide.columns]
    wide = wide.join(images["max"].rename("n_images")).reset_index()
    return wide


def token_summary(wide: pd.DataFrame) -> dict:
    """Figures of Appendix I on the tokens of the three series."""
    api, luna, astra = CONDITIONS
    p = {c: wide[f"prompt_tokens__{c}"] for c in CONDITIONS}
    with_img = wide["n_images"] > 0
    diff = p[luna] - p[api]
    r_astra = wide[f"reasoning_tokens__{astra}"]
    return {
        "gradings": len(wide),
        "gradings_without_images": int((~with_img).sum()),
        "without_images_equal_in_all_three": int(((p[api] == p[luna]) & (p[luna] == p[astra]) & ~with_img).sum()),
        "gradings_with_images": int(with_img.sum()),
        "submissions_with_images": int(wide.loc[with_img, "essay_id"].nunique()),
        "with_images_siwc_minus_api_min": int(diff[with_img].min()),
        "with_images_siwc_minus_api_max": int(diff[with_img].max()),
        "siwc_minus_api_total": int(diff.sum()),
        "luna_siwc_equals_astra": int((p[luna] == p[astra]).sum()),
        "reasoning_luna_api_or_siwc_nonzero": int(((wide[f"reasoning_tokens__{api}"] > 0)
                                                   | (wide[f"reasoning_tokens__{luna}"] > 0)).sum()),
        "reasoning_astra_nonzero": int((r_astra > 0).sum()),
        "reasoning_astra_max": int(r_astra.max()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("api_dir", help="results/main_v2/single_pass_gpt_5_6_luna")
    p.add_argument("siwc_dir", help="results/siwc/siwc_single_pass of the SIWC clone")
    p.add_argument("grades_csv", nargs="?", help="grades/grades_long.csv of the dataset")
    p.add_argument("--corpus", default="data/corpus_included.csv")
    p.add_argument("--rubric-dir", default="rubric")
    p.add_argument("--resamples", type=int, default=bs.N_RESAMPLES)
    p.add_argument("--seed", type=int, default=bs.SEED)
    p.add_argument("--out-dir", default="results/siwc_metrics")
    p.add_argument("--tokens-only", action="store_true",
                   help="write only siwc_token_matching.csv, without the bootstrap (open item 339)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wide = token_matching([args.api_dir, args.siwc_dir])
    wide.to_csv(out_dir / "siwc_token_matching.csv", index=False)
    print("siwc_token_matching |", json.dumps(token_summary(wide)), flush=True)
    if args.tokens_only:
        return
    if args.grades_csv is None:
        p.error("grades_csv is required unless --tokens-only is given")

    results = load(args.api_dir, args.siwc_dir)
    sets.check_columns(results)
    expert_totals, expert_criteria = cm.load_expert(args.grades_csv, args.rubric_dir, args.corpus)

    in_scope = results["essay_id"].nunique()
    essays = analysis_set(results)
    print(f"siwc_comparison | {len(essays)} of {in_scope} submissions | "
          f"{len(CONDITIONS)} conditions | {args.resamples} resamples", flush=True)
    stat_df, diff_df = evaluate(results, expert_totals, expert_criteria,
                                args.resamples, args.seed)
    stat_df.to_csv(out_dir / "siwc_statistics.csv", index=False)
    diff_df.to_csv(out_dir / "siwc_differences.csv", index=False)
    token_table([args.api_dir, args.siwc_dir]).to_csv(out_dir / "siwc_tokens.csv", index=False)
    print(f"wrote siwc_statistics.csv, siwc_differences.csv and siwc_tokens.csv to {out_dir}")


if __name__ == "__main__":
    main()
