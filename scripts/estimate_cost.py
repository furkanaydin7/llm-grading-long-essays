"""Token and runtime estimate for an experiment config.

Builds the exact prompt strings the runner would send -- the same
PROMPT_TEMPLATE and rubric JSON as architectures/single_pass.py and
architectures/criterion_by_criterion.py -- and converts their length to a
token estimate via a fixed characters-per-token ratio. This is a planning
approximation, not a tokenizer: no vendor tokenizer is loaded here on
purpose, so the estimate carries no per-model dependency and works for any
condition in the config, local or cloud.

Call counts per submission follow the architectures as implemented:
single-pass and multi-agent send the full rubric in one call per agent
(one call per submission for single-pass, n_agents for multi-agent);
criterion-by-criterion sends one call per rubric criterion, each carrying
the full essay text again.

RAG conditions: the knowledge bases do not exist yet (Phase 4), so the
retrieved-context size is approximated as chunk_size * top_k characters,
matching how LocalEmbeddingRetriever chunks text (rag/retriever.py) -- the
chunk boundaries are character offsets, not tokens.

--chars-per-token, --output-tokens-per-criterion and --tokens-per-second are
placeholders until Phase 5.7, which replaces them with values measured from
the pilot.

Usage:
    python scripts/estimate_cost.py <config.yaml>
        [--chars-per-token 4] [--output-tokens-per-criterion 40]
        [--tokens-per-second 40]
        [--price-in-per-1m 0] [--price-out-per-1m 0]
        [--output docs/cost_estimate.md]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from grading_pipeline.architectures import criterion_by_criterion as cbc_module
from grading_pipeline.architectures import single_pass as sp_module
from grading_pipeline.architectures.base import SYSTEM_PROMPT
from grading_pipeline.corpus.loader import load_corpus
from grading_pipeline.runner.batch_runner import load_rubrics
from grading_pipeline.schemas import Architecture, ConditionConfig, ExperimentConfig, RAGConfig


def estimate_tokens(text: str, chars_per_token: float) -> int:
    return max(1, round(len(text) / chars_per_token))


def rag_context_chars(rag: RAGConfig) -> int:
    if not rag.enabled:
        return 0
    return (rag.chunk_size or 800) * (rag.top_k or 5)


def rag_context_block(rag: RAGConfig) -> str:
    chars = rag_context_chars(rag)
    if chars == 0:
        return ""
    return f"\nReference material:\n{'x' * chars}\n"


def load_scoped_submissions(config: ExperimentConfig):
    submissions = load_corpus(config.corpus_path)
    submissions = [s for s in submissions if s.word_count >= config.min_words]
    if config.subset_csv:
        wanted = set(pd.read_csv(config.subset_csv)["submission_id"])
        submissions = [s for s in submissions if s.submission_id in wanted]
    return submissions


def condition_estimate(
    cond: ConditionConfig,
    submissions,
    rubrics,
    repetitions: int,
    chars_per_token: float,
    output_tokens_per_criterion: int,
) -> dict:
    scope = [s for s in submissions if not cond.lab_filter or s.lab_label in cond.lab_filter]
    context = rag_context_block(cond.rag)
    n_agents = cond.multi_agent.n_agents if cond.multi_agent else 1

    input_tokens = 0
    output_tokens = 0
    calls = 0

    for sub in scope:
        rubric = rubrics[sub.lab_key]
        n_criteria = len(rubric.criteria)

        if cond.architecture is Architecture.CRITERION_BY_CRITERION:
            for criterion in rubric.criteria:
                prompt = cbc_module.PROMPT_TEMPLATE.format(
                    context=context,
                    criterion_json=criterion.model_dump_json(indent=2),
                    essay_id=sub.submission_id,
                    essay_text=sub.text,
                    criterion_id=criterion.criterion_id,
                )
                input_tokens += estimate_tokens(SYSTEM_PROMPT + prompt, chars_per_token)
                output_tokens += output_tokens_per_criterion
                calls += 1
        else:
            # single_pass and every multi_agent member send the full rubric.
            prompt = sp_module.PROMPT_TEMPLATE.format(
                context=context,
                rubric_json=rubric.model_dump_json(indent=2),
                essay_id=sub.submission_id,
                essay_text=sub.text,
            )
            per_call_input = estimate_tokens(SYSTEM_PROMPT + prompt, chars_per_token)
            per_call_output = n_criteria * output_tokens_per_criterion
            input_tokens += per_call_input * n_agents
            output_tokens += per_call_output * n_agents
            calls += n_agents

    return {
        "condition_id": cond.condition_id,
        "architecture": cond.architecture.value,
        "submissions": len(scope),
        "calls_per_repetition": calls,
        "total_calls": calls * repetitions,
        "input_tokens": input_tokens * repetitions,
        "output_tokens": output_tokens * repetitions,
    }


def build_report(
    config_path: str,
    chars_per_token: float,
    output_tokens_per_criterion: int,
    tokens_per_second: float,
    price_in_per_1m: float,
    price_out_per_1m: float,
) -> str:
    raw = Path(config_path).read_text(encoding="utf-8")
    config = ExperimentConfig(**yaml.safe_load(raw))

    rubrics = load_rubrics(config.rubric_dir)
    submissions = load_scoped_submissions(config)

    rows = [
        condition_estimate(
            cond, submissions, rubrics, config.repetitions,
            chars_per_token, output_tokens_per_criterion,
        )
        for cond in config.conditions
    ]
    df = pd.DataFrame(rows)
    df["total_tokens"] = df["input_tokens"] + df["output_tokens"]
    df["est_runtime_h"] = (df["total_tokens"] / tokens_per_second / 3600).round(2)
    df["est_cost_usd"] = (
        df["input_tokens"] / 1e6 * price_in_per_1m
        + df["output_tokens"] / 1e6 * price_out_per_1m
    ).round(2)

    totals = {
        "condition_id": "TOTAL",
        "architecture": "",
        "submissions": df["submissions"].sum(),
        "calls_per_repetition": df["calls_per_repetition"].sum(),
        "total_calls": df["total_calls"].sum(),
        "input_tokens": df["input_tokens"].sum(),
        "output_tokens": df["output_tokens"].sum(),
        "total_tokens": df["total_tokens"].sum(),
        "est_runtime_h": round(df["est_runtime_h"].sum(), 2),
        "est_cost_usd": round(df["est_cost_usd"].sum(), 2),
    }
    df = pd.concat([df, pd.DataFrame([totals])], ignore_index=True)

    lines = [
        "# Cost and runtime estimate",
        "",
        f"Generated by `scripts/estimate_cost.py` from `{config_path}` "
        f"(experiment_id={config.experiment_id}, repetitions={config.repetitions}). "
        "Planning approximation, not a tokenizer -- see module docstring for "
        "the assumptions and the parameters to override.",
        "",
        f"Parameters: chars_per_token={chars_per_token}, "
        f"output_tokens_per_criterion={output_tokens_per_criterion}, "
        f"tokens_per_second={tokens_per_second}, "
        f"price_in_per_1m=${price_in_per_1m}, price_out_per_1m=${price_out_per_1m}.",
        "",
        df.to_markdown(index=False),
        "",
        "The `est_runtime_h` figure assumes one serial stream, matching the "
        "runner's sequential loop (runner/batch_runner.py); running "
        "conditions in parallel divides it accordingly. Cost applies one "
        "global price to every condition -- rerun per condition for a "
        "config that mixes local and cloud models.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_path")
    parser.add_argument("--chars-per-token", type=float, default=4.0)
    parser.add_argument("--output-tokens-per-criterion", type=int, default=40)
    parser.add_argument("--tokens-per-second", type=float, default=40.0)
    parser.add_argument("--price-in-per-1m", type=float, default=0.0)
    parser.add_argument("--price-out-per-1m", type=float, default=0.0)
    parser.add_argument("--output", default="docs/cost_estimate.md")
    args = parser.parse_args(argv)

    report = build_report(
        args.config_path,
        args.chars_per_token,
        args.output_tokens_per_criterion,
        args.tokens_per_second,
        args.price_in_per_1m,
        args.price_out_per_1m,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"\nWritten to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
