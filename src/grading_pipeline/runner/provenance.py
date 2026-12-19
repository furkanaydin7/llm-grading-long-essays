"""Provenance capture: hashes, git commit, timestamps.

Every result stored by the runner must carry this metadata so that any
number in the thesis can be traced back to an exact code state, prompt,
and configuration.
"""
from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from importlib import metadata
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


# K4 (decision log 2026-11-12): the inputs of a run that are versioned with
# the code. Uncommitted changes here mean that the commit would not identify
# what ran, so the runner refuses to start.
GUARDED_PATHS = (
    "src",
    "configs",
    "rubric",
    "docs/rag_criteria.yaml",
    "docs/image_redactions.yaml",
)

# K6 (decision log 2026-11-12): libraries whose version can change a result.
RECORDED_LIBRARIES = (
    "openai",
    "httpx",
    "json_repair",
    "pydantic",
    "sentence-transformers",
    "transformers",
    "torch",
)


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], stderr=subprocess.DEVNULL
    ).decode()


def uncommitted_changes() -> list[str]:
    """Entries of git status for the guarded paths, including untracked
    files there. Raises if git cannot be run, so that a run never starts
    without this check."""
    try:
        out = _git("status", "--porcelain", "--", *GUARDED_PATHS)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Cannot check the working directory with git (K4); refusing to run."
        ) from exc
    return [line for line in out.splitlines() if line.strip()]


def git_status_porcelain() -> str:
    """Complete output of git status --porcelain when a result is written."""
    try:
        return _git("status", "--porcelain")
    except Exception:
        return "UNKNOWN (git status failed)"


@lru_cache(maxsize=1)
def library_versions() -> dict[str, str]:
    versions = {}
    for name in RECORDED_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def make_provenance(
    model_version: str,
    prompt_text: str,
    config_json: str,
    model_config: ModelConfig,
    effective_seeds: Optional[list[int]] = None,
    image_hashes: Optional[list[str]] = None,
    knowledge_base_manifest_sha256: Optional[str] = None,
    embedding_model_revision: Optional[str] = None,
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
        knowledge_base_manifest_sha256=knowledge_base_manifest_sha256,
        embedding_model_revision=embedding_model_revision,
        git_status=git_status_porcelain(),
        library_versions=dict(library_versions()),
    )
