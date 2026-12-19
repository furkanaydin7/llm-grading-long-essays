"""Code the rationales of the coding sheet with a language model (SRQ2).

Decision log entry of 2026-11-18 and ``docs/rationale_coding_scheme.md``,
Section 6, point 4. GLM-5.2 at DeepInfra codes every unit of the coding sheet
in one call per unit. The system prompt contains Sections 3 and 4 of the
scheme verbatim. The user prompt contains the fields of the coding sheet and
nothing about the condition. A response is valid if, after removing
surrounding whitespace and an optional Markdown code fence, it is a JSON
object with exactly the keys C, L, E, S, W and I, each 0 or 1, and L is
"n/a" exactly where the criterion has no level descriptors. Nothing else is
removed or repaired. An invalid response, or a request that fails after the
retries of the client, is sent once more unchanged. If it fails again, the
unit has no codes.

This script calls a model and therefore lives in ``scripts/``, not in
``metrics/``. It reads only the coding sheet and the scheme, never the key
file, and prints only counts.

Outputs in the coding directory (never overwritten):
    llm_codes.csv          one row per unit: codes, validity, attempts
    llm_coding_calls.jsonl one line per call: provenance, tokens, latency,
                           raw response (codes only)
With --run 2 (decision log 2026-11-19), the second run with identical
requests writes llm_codes_run2.csv and llm_coding_calls_run2.jsonl.

Usage:
    python scripts/llm_code_rationales.py results/main_v2/coding_qwen
    python scripts/llm_code_rationales.py results/main_v2/coding_qwen --run 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SHEET, LLM_CODES, CALLS = "coding_sheet.xlsx", "llm_codes.csv", "llm_coding_calls.jsonl"
CODES = ("C", "L", "E", "S", "W", "I")
NOT_APPLICABLE = "n/a"
SCHEME = Path("docs/rationale_coding_scheme.md")

# Parameters of the decision log entry of 2026-11-18.
MODEL = {
    "model": "zai-org/GLM-5.2",
    "hoster": "deepinfra",
    "quantization": "fp4",
    "base_url": "https://api.deepinfra.com/v1/openai",
    "api_key_env": "DEEPINFRA_API_KEY",
    "temperature": 0.0,
    "top_p": 1.0,
    "seed": 42,
    "max_tokens": 256,
    "extra_body": {"top_k": 0, "reasoning_effort": "none"},
    "client_max_retries": 2,
    "client_timeout_s": 120,
}
ATTEMPTS = 2
CONCURRENCY = 8

INSTRUCTION = (
    "You code the rationale that an automated grader wrote for one criterion "
    "of a rubric. Apply the coding scheme below exactly: its definitions, "
    "its decision rule for all codes and its anchor examples. Judge only the "
    "text of the rationale against the criterion. Return only a JSON object "
    'with the keys "C", "L", "E", "S", "W" and "I". Each value is 0 or 1. '
    'The value of "L" is "n/a" if and only if the criterion has no level '
    "descriptors. Write no other text.\n\n"
)


def scheme_sections(path: Path = SCHEME) -> str:
    """Sections 3 and 4 of the scheme, verbatim."""
    text = path.read_text(encoding="utf-8")
    start, end = text.index("## 3. Codes"), text.index("## 5. Sample")
    return text[start:end].strip()


def system_prompt(path: Path = SCHEME) -> str:
    return INSTRUCTION + scheme_sections(path)


def user_prompt(row: pd.Series) -> str:
    levels = str(row["level_descriptors"]).strip() or "none"
    return (f"Rubric: {row['term']} {row['lab_label']}\n"
            f"Criterion: {row['criterion_id']} {row['criterion_name']}\n"
            f"Description: {row['criterion_description']}\n"
            f"Level descriptors:\n{levels}\n"
            f"Maximum points: {row['max_points']}\n"
            f"Score awarded: {row['score']}\n"
            f"Rationale:\n{row['rationale']}")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse(text: str, applicable: bool) -> tuple[dict | None, str]:
    """Codes from a response, or None and the reason of the failure."""
    s = (text or "").strip()
    if s.startswith("```") and s.endswith("```"):
        s = s[3:-3]
        if s.startswith("json"):
            s = s[4:]
        s = s.strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None, "not JSON"
    if not isinstance(obj, dict) or set(obj) != set(CODES):
        return None, "wrong keys"
    codes = {}
    for code in CODES:
        v = obj[code]
        if code == "L" and not applicable:
            if v != NOT_APPLICABLE:
                return None, "L given where it does not apply"
            codes[code] = NOT_APPLICABLE
            continue
        if isinstance(v, bool) or v not in (0, 1):
            return None, f"invalid value of {code}"
        codes[code] = int(v)
    return codes, ""


def git_commit() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_client():
    from openai import OpenAI  # lazy import: tests use a fake client

    key = os.environ.get(MODEL["api_key_env"])
    if not key:
        raise RuntimeError(f"environment variable {MODEL['api_key_env']} is not set")
    return OpenAI(api_key=key, base_url=MODEL["base_url"],
                  max_retries=MODEL["client_max_retries"], timeout=MODEL["client_timeout_s"])


def call(client, system: str, user: str) -> dict:
    started = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL["model"],
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=MODEL["temperature"], top_p=MODEL["top_p"], seed=MODEL["seed"],
        max_tokens=MODEL["max_tokens"], extra_body=MODEL["extra_body"])
    usage = getattr(resp, "usage", None)
    return {"text": resp.choices[0].message.content,
            "finish_reason": resp.choices[0].finish_reason,
            "model_version": getattr(resp, "model", None),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "latency_s": round(time.perf_counter() - started, 3)}


def code_unit(client, system: str, row: pd.Series, commit: str) -> tuple[dict, list[dict]]:
    applicable = str(row["level_descriptors"]).strip() != ""
    user = user_prompt(row)
    logs = []
    for attempt in range(1, ATTEMPTS + 1):
        log = {"unit_id": row["unit_id"], "attempt": attempt,
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "system_prompt_sha256": sha256(system), "user_prompt_sha256": sha256(user),
               "git_commit": commit,
               **{k: MODEL[k] for k in ("model", "hoster", "quantization", "temperature",
                                        "top_p", "seed", "max_tokens", "extra_body")}}
        try:
            r = call(client, system, user)
        except Exception as exc:  # noqa: BLE001  a failed request is recorded, not raised
            log.update({"valid": False, "failure": f"request failed: {type(exc).__name__}"})
            logs.append(log)
            continue
        codes, failure = parse(r["text"], applicable)
        if r["finish_reason"] == "length":
            codes, failure = None, "cut off at the token cap"
        raw = r.pop("text")
        log.update({**r, "raw_text": raw, "valid": codes is not None, "failure": failure})
        logs.append(log)
        if codes is not None:
            return {"unit_id": row["unit_id"], **codes, "valid": True,
                    "attempts": attempt, "failure": ""}, logs
    return {"unit_id": row["unit_id"], **{c: "" for c in CODES}, "valid": False,
            "attempts": ATTEMPTS, "failure": logs[-1]["failure"]}, logs


def output_names(run_number: int) -> tuple[str, str]:
    if run_number == 1:
        return LLM_CODES, CALLS
    if run_number == 2:
        return "llm_codes_run2.csv", "llm_coding_calls_run2.jsonl"
    raise ValueError("the decision log fixes two runs")


def run(coding_dir: Path, client, scheme: Path = SCHEME,
        concurrency: int = CONCURRENCY, run_number: int = 1) -> pd.DataFrame:
    names = output_names(run_number)
    out_codes, out_calls = coding_dir / names[0], coding_dir / names[1]
    for path in (out_codes, out_calls):
        if path.exists():
            raise FileExistsError(f"{path} exists; codes of the language model are never "
                                  "overwritten")
    sheet = pd.read_excel(coding_dir / SHEET, dtype=str, keep_default_na=False)
    system, commit = system_prompt(scheme), git_commit()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        done = list(pool.map(lambda r: code_unit(client, system, r[1], commit),
                             sheet.iterrows()))
    codes = pd.DataFrame([d[0] for d in done])
    with out_calls.open("w", encoding="utf-8") as fh:
        for _, logs in done:
            for log in logs:
                fh.write(json.dumps({**log, "run": run_number}, ensure_ascii=False) + "\n")
    codes.to_csv(out_codes, index=False)
    return codes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("coding_dir")
    p.add_argument("--scheme", default=str(SCHEME))
    p.add_argument("--run", type=int, default=1, choices=(1, 2),
                   help="1 for the first run, 2 for the second run with identical requests")
    args = p.parse_args()
    codes = run(Path(args.coding_dir), make_client(), Path(args.scheme), run_number=args.run)
    valid = codes["valid"].astype(bool)
    print(f"coded {int(valid.sum())} of {len(codes)} units; "
          f"{int((codes['attempts'] == 2).sum())} needed the second attempt; "
          f"{int((~valid).sum())} without codes")
    print(f"system prompt sha256 {sha256(system_prompt(Path(args.scheme)))}")


if __name__ == "__main__":
    main()
