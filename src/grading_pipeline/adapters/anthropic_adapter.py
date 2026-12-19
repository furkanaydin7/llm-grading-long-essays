"""Adapter for Anthropic models (Claude via API)."""
from __future__ import annotations

from grading_pipeline.adapters.base import CompletionResult, ModelAdapter


class AnthropicAdapter(ModelAdapter):
    def complete(self, system_prompt: str, user_prompt: str) -> CompletionResult:
        import anthropic  # lazy import

        client = anthropic.Anthropic()
        kwargs = {}
        if self.config.top_k is not None:
            kwargs["top_k"] = self.config.top_k
        resp = client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            **kwargs,
        )
        text = "".join(
            block.text for block in resp.content if block.type == "text"
        )
        # resp.model is the resolved model string used for this request.
        return CompletionResult(text=text, model_version=resp.model)
