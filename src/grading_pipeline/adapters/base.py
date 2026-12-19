"""Common interface for all model adapters.

Adapters are thin, stateless wrappers around a provider API. They accept
a fully rendered prompt and return the raw text completion plus the
provider-reported model version. They must NOT modify prompts, retry
with altered inputs, or interpret responses — that discipline keeps the
pipeline deterministic ("agents execute, they do not decide").
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from grading_pipeline.schemas import ModelConfig


@dataclass(frozen=True)
class CompletionResult:
    text: str
    model_version: str  # exact version string reported by the provider
    # Open item 125: usage and duration as reported for this one call. None
    # means the provider did not report the figure; it is never estimated.
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None  # usage.prompt_tokens_details.cached_tokens
    # Open item 185: prompt tokens written to the cache, which OpenAI charges
    # at 1.25 times the uncached input price for GPT-5.6 and later.
    cache_write_tokens: Optional[int] = None  # usage.prompt_tokens_details.cache_write_tokens
    reasoning_tokens: Optional[int] = None  # usage.completion_tokens_details.reasoning_tokens
    finish_reason: Optional[str] = None  # "length" marks a truncated response
    latency_s: Optional[float] = None  # wall-clock duration of the request
    # True if the response carried a separate reasoning field
    # (reasoning_content or reasoning); used by the smoke test (item 127).
    has_reasoning_content: bool = False


@dataclass(frozen=True)
class ImageInput:
    """One image of a submission, as attached to a call (P2, open item 16)."""

    path: str  # source file in the dataset, for tracing only
    media_type: str
    sha256: str  # 16-character prefix of the bytes actually sent
    # The bytes sent. Differ from the source file when the image was redacted
    # or recombined with its mask (corpus/images.py); None reads the file.
    data: Optional[bytes] = field(default=None, repr=False, compare=False)

    @staticmethod
    def _media_type(data: bytes, path: str) -> str:
        if data.startswith(b"\x89PNG"):
            return "image/png"
        if data.startswith(b"\xff\xd8"):
            return "image/jpeg"
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return "image/gif"
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "image/webp"
        raise ValueError(f"unsupported image type: {path}")

    @classmethod
    def from_bytes(cls, path: str | Path, data: bytes) -> "ImageInput":
        return cls(
            str(path),
            cls._media_type(data, str(path)),
            hashlib.sha256(data).hexdigest()[:16],
            data,
        )

    @classmethod
    def from_path(cls, path: str | Path) -> "ImageInput":
        return cls.from_bytes(path, Path(path).read_bytes())

    def read_bytes(self) -> bytes:
        return self.data if self.data is not None else Path(self.path).read_bytes()


class ModelAdapter(ABC):
    """One adapter instance per ``ModelConfig``."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> CompletionResult:
        """Run a single completion. Deterministic parameters come from
        ``self.config`` (temperature, top_p, top_k, seed, max_tokens)."""

    def complete_with_images(
        self, system_prompt: str, user_prompt: str, images: Sequence[ImageInput]
    ) -> CompletionResult:
        """Run a single completion with images attached after the text.

        Only adapters of multimodal providers implement this. Calls without
        images always go through ``complete``, so a text-only request is the
        same with or without image support.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support image input"
        )


def build_adapter(config: ModelConfig) -> ModelAdapter:
    """Factory: resolve the provider string to a concrete adapter."""
    if config.provider == "ollama":
        from grading_pipeline.adapters.ollama_adapter import OllamaAdapter

        return OllamaAdapter(config)
    if config.provider == "openai":
        from grading_pipeline.adapters.openai_adapter import OpenAIAdapter

        return OpenAIAdapter(config)
    if config.provider == "openai_siwc":
        # Supplementary runs through Sign in with ChatGPT (CLAUDE.md 4d).
        from grading_pipeline.adapters.openai_siwc_adapter import OpenAISIWCAdapter

        return OpenAISIWCAdapter(config)
    if config.provider == "anthropic":
        from grading_pipeline.adapters.anthropic_adapter import AnthropicAdapter

        return AnthropicAdapter(config)
    raise ValueError(f"Unknown provider: {config.provider}")
