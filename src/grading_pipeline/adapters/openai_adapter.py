"""Adapter for the OpenAI chat completions protocol.

Serves the OpenAI vendor API and every OpenAI-compatible server reached
through ``base_url`` (DeepInfra, LM Studio).
"""
from __future__ import annotations

import base64
import os
import time
from typing import Optional, Sequence

from grading_pipeline.adapters.base import CompletionResult, ImageInput, ModelAdapter


def _field(obj, name: str):
    """Attribute of a response object, or None if the object or field is absent."""
    return getattr(obj, name, None) if obj is not None else None


class OpenAIAdapter(ModelAdapter):
    def _api_key(self) -> Optional[str]:
        # Open item 126: one environment variable per model, so that models
        # of different hosters can run in parallel (master plan step 7.1).
        if self.config.api_key_env:
            key = os.environ.get(self.config.api_key_env)
            if not key:
                raise RuntimeError(
                    f"environment variable {self.config.api_key_env} is not "
                    f"set (api_key_env of model {self.config.model!r})"
                )
            return key
        # A local OpenAI-compatible server (LM Studio, Ollama's shim) ignores
        # the key, but the client refuses to start without one. The
        # placeholder is only used when base_url points away from the vendor
        # API, so a missing key for a real vendor run still fails loudly.
        key = os.environ.get("OPENAI_API_KEY")
        if key is None and self.config.base_url:
            key = "local-server"
        return key

    def client_kwargs(self) -> dict:
        """Arguments of the client: endpoint, retries and timeout (K7).
        A value left at None keeps the default of the library."""
        kwargs: dict = {}
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        if self.config.client_max_retries is not None:
            kwargs["max_retries"] = self.config.client_max_retries
        if self.config.client_timeout_s is not None:
            from openai import Timeout  # the library's own timeout type

            kwargs["timeout"] = Timeout(
                self.config.client_timeout_s,
                connect=self.config.client_connect_timeout_s,
            )
        return kwargs

    def request_kwargs(self) -> dict:
        """Sampling and length parameters of the request, without messages."""
        kwargs: dict = {
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
        }
        # The OpenAI vendor API requires max_completion_tokens for its
        # reasoning models; OpenAI-compatible servers read max_tokens.
        if self.config.base_url:
            kwargs["max_tokens"] = self.config.max_tokens
        else:
            kwargs["max_completion_tokens"] = self.config.max_tokens
        if self.config.seed is not None:
            kwargs["seed"] = self.config.seed

        extra_body = dict(self.config.extra_body)
        # top_k = 0 means disabled (D8, 2026-10-17). The vendor API has no
        # top_k and never restricts to the top k tokens, so nothing is sent
        # there. A server reached through base_url receives the value
        # explicitly, including 0 (DeepInfra: "0 means off").
        if self.config.top_k is not None and self.config.base_url:
            extra_body["top_k"] = self.config.top_k
        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs

    @staticmethod
    def messages(
        system_prompt: str, user_prompt: str, images: Sequence[ImageInput] = ()
    ) -> list[dict]:
        """Chat messages of one request.

        Without images the user message is a plain string, exactly as before
        image support existed. With images it is a list of content parts:
        the text first, then each image as a base64 data URL, in the order
        given (P2, open item 16). DeepInfra and the OpenAI vendor API accept
        the same format.
        """
        if not images:
            user_content = user_prompt
        else:
            user_content = [{"type": "text", "text": user_prompt}]
            for image in images:
                encoded = base64.b64encode(image.read_bytes()).decode("ascii")
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{image.media_type};base64,{encoded}"},
                })
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def complete(self, system_prompt: str, user_prompt: str) -> CompletionResult:
        return self._create(self.messages(system_prompt, user_prompt))

    def complete_with_images(
        self, system_prompt: str, user_prompt: str, images: Sequence[ImageInput]
    ) -> CompletionResult:
        return self._create(self.messages(system_prompt, user_prompt, images))

    def _create(self, messages: list[dict]) -> CompletionResult:
        from openai import OpenAI  # lazy import: not needed for local-only runs

        api_key = self._api_key()
        client = OpenAI(api_key=api_key, **self.client_kwargs())
        started = time.perf_counter()
        # K7: the raw response exposes retries_taken, the counter that the
        # library also sends as the request header x-stainless-retry-count.
        # The request itself is the same as with create().
        raw = client.chat.completions.with_raw_response.create(
            model=self.config.model,
            messages=messages,
            **self.request_kwargs(),
        )
        resp = raw.parse()
        latency = time.perf_counter() - started

        # resp.model is the model version that the provider reports;
        # system_fingerprint adds backend provenance where available.
        version = resp.model
        if getattr(resp, "system_fingerprint", None):
            version = f"{resp.model}|{resp.system_fingerprint}"

        choice = resp.choices[0]
        message = choice.message
        usage = _field(resp, "usage")
        reasoning_field = _field(message, "reasoning_content") or _field(
            message, "reasoning"
        )
        return CompletionResult(
            text=message.content or "",
            model_version=version,
            prompt_tokens=_field(usage, "prompt_tokens"),
            completion_tokens=_field(usage, "completion_tokens"),
            cached_tokens=_field(_field(usage, "prompt_tokens_details"), "cached_tokens"),
            cache_write_tokens=_field(
                _field(usage, "prompt_tokens_details"), "cache_write_tokens"
            ),
            reasoning_tokens=_field(
                _field(usage, "completion_tokens_details"), "reasoning_tokens"
            ),
            finish_reason=_field(choice, "finish_reason"),
            latency_s=latency,
            client_retries=getattr(raw, "retries_taken", None),
            has_reasoning_content=bool(reasoning_field),
        )
