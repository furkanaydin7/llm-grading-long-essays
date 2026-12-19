"""Provenance capture: hashes, git commit, timestamps.

Every result stored by the runner must carry this metadata so that any
number in the thesis can be traced back to an exact code state, prompt,
and configuration.
"""
from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime, timezone
from typing import Optional

from grading_pipeline.schemas import ModelConfig, Provenance


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def git_commit_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "UNKNOWN (not a git checkout)"


def make_provenance(
    model_version: str,
    prompt_text: str,
    config_json: str,
    model_config: ModelConfig,
    effective_seeds: Optional[list[int]] = None,
    image_hashes: Optional[list[str]] = None,
) -> Provenance:
    return Provenance(
        model_version=model_version,
        prompt_hash=sha256_of(prompt_text),
        config_hash=sha256_of(config_json),
        git_commit=git_commit_hash(),
        seed=model_config.seed,
        hoster=model_config.hoster,
        quantization=model_config.quantization,
        temperature=model_config.temperature,
        top_p=model_config.top_p,
        top_k=model_config.top_k,
        timestamp=datetime.now(timezone.utc),
        effective_seeds=list(effective_seeds or []),
        image_hashes=list(image_hashes or []),
    )
