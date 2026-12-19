"""Verify a hoster actually honours the sampling config (master plan 5.2/5.3).

A hoster can silently ignore seed, top_p, top_k or the thinking switch and
fall back to its own defaults. If that happens, every result the pipeline
later records as "temperature 0.1, top_p=X" would misstate what the model
was actually run under. This script performs the checks the master plan
requires before a hoster's config values are trusted (open items 39, 107,
127, 132, 139). The prompts are synthetic; nothing here reads the corpus or
writes results.

Usage:
    python scripts/smoke_test_hoster.py configs/candidate_<model>.yaml

The config only needs one condition; only its `model` block is used. Each
check prints PASS, FAIL or INCONCLUSIVE and why. The exit code is 1 if any
check fails. A final table lists tokens and duration of every call as input
to the cost estimate of step 5.7.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grading_pipeline.adapters.base import CompletionResult, build_adapter  # noqa: E402
from grading_pipeline.schemas import ModelConfig  # noqa: E402

SYSTEM = "You are a concise technical writer."
PROMPT = (
    "Write two sentences about network segmentation in a hospital IT "
    "environment. Do not explain your reasoning."
)

# A synthetic prefix of roughly 1,500 tokens, long enough for the prefix
# caches of OpenAI (from 1,024 tokens) and DeepInfra. No corpus text.
CACHE_PREFIX = SYSTEM + " Reference notes follow. " + " ".join(
    f"Note {i}: a control is assessed against its stated objective, the "
    f"evidence offered for it and the residual risk that remains after it "
    f"has been implemented."
    for i in range(1, 61)
)

CALLS: list[tuple[str, CompletionResult]] = []
FAILURES: list[str] = []


def load_model(config_path: str) -> ModelConfig:
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    return ModelConfig(**cfg["conditions"][0]["model"])


def call(model: ModelConfig, label: str, system: str = SYSTEM,
         user: str = PROMPT, **overrides) -> CompletionResult:
    m = model.model_copy(update=overrides)
    result = build_adapter(m).complete(system, user)
    CALLS.append((label, result))
    return result


def report(name: str, status: str, detail: str) -> None:
    if status == "FAIL":
        FAILURES.append(name)
    print(f"[{status}] {name}\n        {detail}")


def same(a: CompletionResult, b: CompletionResult) -> bool:
    return a.text.strip() == b.text.strip()


def check_temperature_changes_output(model: ModelConfig) -> None:
    """A temperature-1.5 call must differ from a temperature-0 call."""
    low = call(model, "temperature 0", temperature=0.0, seed=42)
    high = call(model, "temperature 1.5", temperature=1.5, seed=42)
    report(
        "temperature reaches the model",
        "PASS" if not same(low, high) else "FAIL",
        f"temp=0.0: {low.text[:80]!r}\n        temp=1.5: {high.text[:80]!r}",
    )


def check_seed(model: ModelConfig) -> None:
    """Same seed must repeat, a different seed must differ (open item 107).

    Run at temperature 1.0, where sampling has room to vary. If the same seed
    does not repeat, the hoster does not honour the seed (DeepInfra: "Determinism
    is not guaranteed"), and repeated runs vary even with a fixed seed. If
    both pairs are identical, the check cannot tell whether the seed is used.
    """
    a = call(model, "seed 42 (a)", temperature=1.0, seed=42)
    b = call(model, "seed 42 (b)", temperature=1.0, seed=42)
    c = call(model, "seed 43", temperature=1.0, seed=43)
    if same(a, b) and not same(a, c):
        report("seed is honoured", "PASS", "same seed repeats, different seed differs")
    elif not same(a, b):
        report(
            "seed is honoured", "FAIL",
            "the same seed gave different responses; record the seed as not "
            f"honoured\n        a: {a.text[:80]!r}\n        b: {b.text[:80]!r}",
        )
    else:
        report("seed is honoured", "INCONCLUSIVE",
               "all three responses identical; the prompt leaves too little room to vary")


def check_top_p(model: ModelConfig) -> None:
    """At top_p 0.01 only the most likely token survives (open item 132).

    Two different seeds at temperature 1.5 must then give the same response.
    If they differ, top_p does not reach the model.
    """
    a = call(model, "top_p 0.01, seed 1", temperature=1.5, top_p=0.01, seed=1)
    b = call(model, "top_p 0.01, seed 2", temperature=1.5, top_p=0.01, seed=2)
    report(
        "top_p reaches the model",
        "PASS" if same(a, b) else "FAIL",
        "identical at top_p 0.01 despite different seeds" if same(a, b)
        else f"a: {a.text[:80]!r}\n        b: {b.text[:80]!r}",
    )


def check_top_k_disabled(model: ModelConfig) -> None:
    """top_k = 0 (disabled, D8 of 2026-10-17) must be accepted."""
    try:
        call(model, "top_k 0", top_k=0)
    except Exception as e:  # report, do not hide, the provider's refusal
        report("top_k = 0 is accepted", "FAIL", f"{type(e).__name__}: {e}")
        return
    sent = "sent as top_k=0" if model.base_url else "not sent (vendor API has no top_k)"
    report("top_k = 0 is accepted", "PASS", sent)


def check_thinking_disabled(model: ModelConfig) -> None:
    """The thinking switch of the config must leave no reasoning (item 127).

    Uses the config's own extra_body, so the hoster-specific switch is the one
    under test. Evidence: reported reasoning tokens, a separate reasoning
    field in the response, or a <think> block in the text.
    """
    r = call(model, "thinking switch of the config")
    evidence = []
    if r.reasoning_tokens:
        evidence.append(f"{r.reasoning_tokens} reasoning tokens reported")
    if r.has_reasoning_content:
        evidence.append("response carries a reasoning field")
    if "<think" in r.text.lower():
        evidence.append("<think> block in the text")
    if evidence:
        report("thinking is disabled", "FAIL", "; ".join(evidence))
    else:
        note = ("reasoning tokens reported as 0" if r.reasoning_tokens == 0
                else "hoster reports no reasoning-token count")
        report("thinking is disabled", "PASS",
               f"no reasoning field, no <think> block; {note}")


def check_prefix_cache(model: ModelConfig) -> None:
    """Report cached prompt tokens of a repeated prefix (items 127, 139)."""
    first = call(model, "cache prefix (1)", system=CACHE_PREFIX)
    second = call(model, "cache prefix (2)", system=CACHE_PREFIX)
    # Open item 185: does the hoster report the tokens written to the cache?
    writes = [r.cache_write_tokens for r in (first, second)]
    report("cache writes are reported",
           "PASS" if any(w for w in writes) else "INCONCLUSIVE",
           f"cache_write_tokens of the two calls: {writes[0]} / {writes[1]}")
    if second.cached_tokens is None:
        report("prefix cache is reported", "INCONCLUSIVE",
               "the hoster reports no cached_tokens; cost step 5.7 uses the uncached price")
    elif second.cached_tokens == 0:
        report("prefix cache is reported", "INCONCLUSIVE",
               f"0 of {second.prompt_tokens} prompt tokens cached on the second call")
    else:
        report("prefix cache is reported", "PASS",
               f"{second.cached_tokens} of {second.prompt_tokens} prompt tokens cached")


def check_not_truncating(model: ModelConfig) -> None:
    """A one-word answer must not end with finish_reason 'length'."""
    r = call(model, "max_tokens 64", system="Reply with exactly the word 'done'.",
             user="Say the word.", max_tokens=64)
    ok = r.finish_reason != "length" and r.text.strip() != ""
    report("short response is not truncated", "PASS" if ok else "FAIL",
           f"finish_reason={r.finish_reason!r}, text={r.text[:40]!r}")


def print_usage() -> None:
    print("\nCalls (tokens: prompt / cached / cache write / completion / reasoning; seconds)")
    for label, r in CALLS:
        print(f"  {label:<32} {r.prompt_tokens} / {r.cached_tokens} / {r.cache_write_tokens} / "
              f"{r.completion_tokens} / {r.reasoning_tokens}; "
              f"{r.latency_s:.1f} s; model_version={r.model_version}"
              if r.latency_s is not None else f"  {label:<32} no usage reported")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", help="Config file whose first condition's model block is tested")
    args = ap.parse_args()

    model = load_model(args.config)
    print(f"Testing hoster={model.hoster!r} model={model.model!r} "
          f"quantization={model.quantization!r} base_url={model.base_url!r}\n")

    check_temperature_changes_output(model)
    check_seed(model)
    check_top_p(model)
    check_top_k_disabled(model)
    check_thinking_disabled(model)
    check_prefix_cache(model)
    check_not_truncating(model)
    print_usage()

    print(
        "\nA PASS here is evidence, not proof: it shows the hoster did not "
        "obviously ignore the parameter on this one prompt. Cross-check "
        "every PASS against the hoster's own API documentation before "
        "recording the sampling decision in docs/pilot_decisions.md."
    )
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
