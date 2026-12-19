"""Calibrate the usage allowance of a ChatGPT plan through Sign in with ChatGPT.

Sends synthetic prompts of the size of a criterion-by-criterion call and
reports the tokens used, so that the share of the plan's allowance consumed
by a known number of tokens can be read from ChatGPT Settings -> Usage before
and after the run (open items 210, 212 and 219). The prompts contain no
corpus text: they are generated from a fixed vocabulary with a fixed seed,
so the anonymisation gate (CLAUDE.md 5) is not touched. ``--image`` attaches
a synthetic image drawn by this script, never a corpus image.

Size of one call: the pilot results of GPT-5.6 Luna give about 38,800 input
and 1,480 output tokens per submission for criterion-by-criterion, with 8.5
criteria per submission on average, i.e. about 4,565 input and 174 output
tokens per call (session handover of 30.10.2026). 4,090 words of synthetic
text give about that input size (Step 7 tests, 1.12 tokens per word).

Measuring against the app limit: with ``--calls`` set high, the run continues
until the plan stops it with ``subscription_sharing_usage_limit_exceeded``.
New calls stop at the first error; calls already in flight are completed and
counted. A summary is written in every case, including Ctrl+C.

Usage:
    python scripts/siwc_calibration.py --model gpt-5.6-luna \
        --hoster "openai (ChatGPT Plus, Sign in with ChatGPT)" \
        --reasoning-effort none --words 4090 --calls 20 [--parallel 4] [--image]
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

from grading_pipeline.adapters.base import ImageInput
from grading_pipeline.adapters.openai_siwc_adapter import OpenAISIWCAdapter, SIWCRequestError
from grading_pipeline.schemas import ModelConfig

VOCABULARY = (
    "access control audit baseline boundary certificate channel cipher "
    "classification compliance configuration control credential data "
    "detection encryption endpoint exposure firewall framework governance "
    "hardening identity incident integrity inventory key logging monitoring "
    "network patch policy privilege protocol recovery register resilience "
    "response review risk role segmentation service session standard "
    "supplier system threat token training update user vulnerability"
).split()

SYSTEM_PROMPT = (
    "You assess synthetic calibration text. Answer with one JSON object and "
    "nothing else."
)


def synthetic_text(n_words: int, seed: int) -> str:
    rng = random.Random(seed)
    words = [rng.choice(VOCABULARY) for _ in range(n_words)]
    sentences = [" ".join(words[i:i + 14]).capitalize() + "." for i in range(0, n_words, 14)]
    return " ".join(sentences)


def user_prompt(text: str, with_image: bool = False) -> str:
    image_key = (
        ", \"image\" (one sentence describing the attached image)" if with_image else ""
    )
    return (
        "Return a JSON object with the keys \"score\" (an integer from 0 to 5 "
        "for how coherent the text below is), \"rationale\" (about 120 "
        f"words explaining the score){image_key}.\n\nText:\n" + text
    )


def synthetic_image() -> ImageInput:
    """A 512 x 512 PNG with a grid and three coloured boxes, drawn here."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    for x in range(0, 512, 64):
        draw.line([(x, 0), (x, 511)], fill="lightgrey")
        draw.line([(0, x), (511, x)], fill="lightgrey")
    draw.rectangle([64, 64, 192, 192], outline="red", width=4)
    draw.rectangle([256, 128, 448, 256], outline="blue", width=4)
    draw.rectangle([128, 320, 384, 448], outline="green", width=4)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return ImageInput.from_bytes("synthetic_calibration.png", buffer.getvalue())


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="slug from siwc_auth models")
    parser.add_argument("--hoster", required=True,
                        help="e.g. 'openai (ChatGPT Plus, Sign in with ChatGPT)'")
    parser.add_argument("--calls", type=int, default=20,
                        help="upper bound; the run stops earlier at the first error")
    parser.add_argument("--words", type=int, default=3400)
    parser.add_argument("--seed", type=int, default=42, help="seed of the synthetic text")
    parser.add_argument("--parallel", type=int, default=1,
                        help="calls sent at the same time (step 7d)")
    parser.add_argument("--image", action="store_true",
                        help="attach a synthetic image to every call (step 7d)")
    parser.add_argument("--reasoning-effort", default=None,
                        help="sent as reasoning.effort if given (open item 213)")
    parser.add_argument("--no-pause", action="store_true",
                        help="skip the prompt to note the usage before the run")
    parser.add_argument("--out", default="results/siwc/calibration")
    args = parser.parse_args(argv)
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")

    extra_body = {"reasoning": {"effort": args.reasoning_effort}} if args.reasoning_effort else {}
    config = ModelConfig(
        provider="openai_siwc", model=args.model, hoster=args.hoster,
        quantization="not disclosed", temperature=None, top_p=None,
        top_k=None, max_tokens=None, extra_body=extra_body,
    )
    adapter = OpenAISIWCAdapter(config)
    image = synthetic_image() if args.image else None

    if not args.no_pause:
        input("Note the usage shown in ChatGPT Settings -> Usage, then press Enter. ")
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    calls: list[dict] = []
    lock = threading.Lock()
    stop = threading.Event()
    stop_reason: list[str] = []

    def one_call(i: int) -> None:
        prompt = user_prompt(synthetic_text(args.words, args.seed + i), args.image)
        try:
            if image is not None:
                result = adapter.complete_with_images(SYSTEM_PROMPT, prompt, [image])
            else:
                result = adapter.complete(SYSTEM_PROMPT, prompt)
        except SIWCRequestError as exc:
            record = {"call": i + 1, "error": str(exc), "code": exc.code,
                      "status": exc.status, "request_id": exc.request_id,
                      "elapsed_s": round(time.perf_counter() - started, 1)}
            with lock:
                calls.append(record)
                if not stop.is_set():
                    stop_reason.append(exc.code or str(exc))
                stop.set()
            print(f"call {i + 1}: stopped, {exc.code or exc}", flush=True)
            return
        except Exception as exc:  # any other failure stops the run, recorded
            code = type(exc).__name__
            record = {"call": i + 1, "error": f"{code}: {exc}", "code": code,
                      "status": None, "request_id": None,
                      "elapsed_s": round(time.perf_counter() - started, 1)}
            with lock:
                calls.append(record)
                if not stop.is_set():
                    stop_reason.append(code)
                stop.set()
            print(f"call {i + 1}: stopped, {code}: {exc}", flush=True)
            return
        record = {
            "call": i + 1, "model_version": result.model_version,
            "input_tokens": result.prompt_tokens, "output_tokens": result.completion_tokens,
            "cached_tokens": result.cached_tokens, "reasoning_tokens": result.reasoning_tokens,
            "finish_reason": result.finish_reason, "latency_s": round(result.latency_s or 0, 2),
            "elapsed_s": round(time.perf_counter() - started, 1),
        }
        with lock:
            calls.append(record)
            n_done = sum(1 for c in calls if "error" not in c)
        print(f"call {i + 1}: {result.prompt_tokens} in, {result.completion_tokens} out, "
              f"{result.latency_s:.1f} s ({n_done} done)", flush=True)

    interrupted = False
    try:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            pending = set()
            next_call = 0
            while (next_call < args.calls or pending):
                while (not stop.is_set() and next_call < args.calls
                       and len(pending) < args.parallel):
                    pending.add(pool.submit(one_call, next_call))
                    next_call += 1
                if not pending:
                    break
                _, pending = wait(pending, return_when=FIRST_COMPLETED)
                if stop.is_set() and next_call < args.calls:
                    next_call = args.calls  # submit nothing more; finish in-flight calls
    except KeyboardInterrupt:
        interrupted = True
        stop.set()
        stop_reason.append("interrupted by the user")
        print("\nInterrupted: waiting for calls in flight, then saving the summary.")

    done = sorted((c for c in calls if "error" not in c), key=lambda c: c["call"])
    errors = sorted((c for c in calls if "error" in c), key=lambda c: c["call"])

    def total(key: str):
        values = [c[key] for c in done]
        return None if any(v is None for v in values) else sum(values)

    summary = {
        "model": args.model, "hoster": args.hoster, "reasoning_effort": args.reasoning_effort,
        "words_per_prompt": args.words, "seed": args.seed, "parallel": args.parallel,
        "image": image.sha256 if image is not None else None,
        "calls_requested": args.calls, "calls_completed": len(done),
        "calls_failed": len(errors), "stop_reason": stop_reason[0] if stop_reason else None,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_clock_s": round(time.perf_counter() - started, 1),
        "input_tokens": total("input_tokens"), "output_tokens": total("output_tokens"),
        "cached_tokens": total("cached_tokens"), "reasoning_tokens": total("reasoning_tokens"),
        "model_versions": sorted({c["model_version"] for c in done}),
        "calls": done + errors,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.model}_{started_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n{len(done)} of {args.calls} calls completed in {summary['wall_clock_s']} s "
          f"with {args.parallel} in parallel.")
    if summary["stop_reason"]:
        print(f"Stopped by: {summary['stop_reason']} ({len(errors)} failed call(s)).")
    print(f"Tokens: {summary['input_tokens']} input, {summary['output_tokens']} output "
          f"({summary['reasoning_tokens']} reasoning), cached {summary['cached_tokens']}.")
    print(f"Saved to {out}")
    print("Now note the usage shown in ChatGPT Settings -> Usage again.")
    if interrupted:
        return 130
    return 0 if len(done) == args.calls else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
