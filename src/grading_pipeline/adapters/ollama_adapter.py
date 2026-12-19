"""Adapter for local models served by Ollama (e.g. Qwen2.5-14B)."""
from __future__ import annotations

import json
import urllib.request

from grading_pipeline.adapters.base import CompletionResult, ModelAdapter

OLLAMA_URL = "http://localhost:11434/api/chat"


class OllamaAdapter(ModelAdapter):
    def complete(self, system_prompt: str, user_prompt: str) -> CompletionResult:
        payload = {
            "model": self.config.model,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                **({"top_k": self.config.top_k} if self.config.top_k is not None else {}),
                "num_predict": self.config.max_tokens,
                **({"seed": self.config.seed} if self.config.seed is not None else {}),
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        # Ollama reports the model tag; include digest if available for provenance.
        model_version = data.get("model", self.config.model)
        return CompletionResult(
            text=data["message"]["content"], model_version=model_version
        )
