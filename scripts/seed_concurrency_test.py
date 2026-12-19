"""Seed reproducibility of Qwen3.8-27B under concurrency (P8, open item 155).

Block A sends 16 calls one after another, block B 16 calls at the same time.
All calls use the synthetic prompt of scripts/smoke_test_hoster.py, which
contains no corpus text, the model block of the temperature pilot
(configs/pilot_temperature.yaml, Qwen3.8-27B at DeepInfra) with a temperature
of 1.0 and the fixed seed 42. A temperature of 1.0 gives sampling room to vary,
as in the seed check of the smoke test.

The automatic retries of the OpenAI client are disabled for this script only,
so that a rate-limit or server error is counted instead of being retried
silently. Nothing in src/ is changed.

The script prints the number of distinct responses and errors per block and
writes every response to results/seed_concurrency.json (git-ignored).

Usage:
    PYTHONPATH=src python3 scripts/seed_concurrency_test.py
"""
from __future__ import annotations

import functools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import openai
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_test_hoster import PROMPT, SYSTEM  # noqa: E402

from grading_pipeline.adapters.base import build_adapter  # noqa: E402
from grading_pipeline.schemas import ModelConfig  # noqa: E402

N_CALLS = 16       # equals max_concurrency per condition (P8)
TEMPERATURE = 1.0  # as in the seed check of the smoke test
SEED = 42
CONFIG = Path("configs/pilot_temperature.yaml")
OUTPUT = Path("results/seed_concurrency.json")

# Disable the client's own retries (default 2) so that errors are counted.
openai.OpenAI = functools.partial(openai.OpenAI, max_retries=0)


def load_model() -> ModelConfig:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    block = next(c["model"] for c in cfg["conditions"] if c["model"]["model"] == "Qwen/Qwen3.8-27B")
    return ModelConfig(**block).model_copy(update={"temperature": TEMPERATURE, "seed": SEED})


def one_call(model: ModelConfig) -> dict:
    started = time.perf_counter()
    try:
        result = build_adapter(model).complete(SYSTEM, PROMPT)
        return {"text": result.text.strip(), "error": None,
                "latency_s": time.perf_counter() - started}
    except Exception as exc:  # counted, not retried
        return {"text": None, "error": f"{type(exc).__name__}: {exc}",
                "latency_s": time.perf_counter() - started}


def summarise(name: str, calls: list[dict]) -> dict:
    texts = [c["text"] for c in calls if c["error"] is None]
    errors = [c["error"] for c in calls if c["error"] is not None]
    summary = {"block": name, "calls": len(calls), "valid": len(texts),
               "distinct_responses": len(set(texts)), "errors": errors}
    print(f"Block {name}: {len(texts)} of {len(calls)} valid, "
          f"{len(set(texts))} distinct response(s), {len(errors)} error(s)")
    for e in errors:
        print(f"    {e[:160]}")
    return summary


def main() -> int:
    model = load_model()
    print(f"{model.model} at {model.hoster}, temperature {model.temperature}, seed {model.seed}")
    block_a = [one_call(model) for _ in range(N_CALLS)]
    with ThreadPoolExecutor(max_workers=N_CALLS) as pool:
        block_b = list(pool.map(lambda _: one_call(model), range(N_CALLS)))
    out = {"timestamp": datetime.now(timezone.utc).isoformat(), "model": model.model,
           "hoster": model.hoster, "temperature": TEMPERATURE, "seed": SEED,
           "summary": [summarise("A (one after another)", block_a),
                       summarise("B (at the same time)", block_b)],
           "block_a": block_a, "block_b": block_b}
    OUTPUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
