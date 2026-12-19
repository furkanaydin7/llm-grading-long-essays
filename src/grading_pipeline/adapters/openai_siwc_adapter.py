"""Adapter for GPT models through Sign in with ChatGPT (ChatGPT plan usage).

Supplementary runs only (decision entry of 2026-10-31, CLAUDE.md 4d). The
request contract follows OpenAI's documentation (Models and inference,
Preview limitations, Errors and recovery; retrieved 31.10.2026):

* ``POST /v1/responses`` with the OAuth access token as bearer credential;
* ``store: false`` and ``stream: true`` on every request;
* the system prompt as ``instructions``, because ``system`` message items
  are rejected;
* no ``temperature``, ``top_p``, ``max_output_tokens`` or ``seed``: the
  config refuses them (``ModelConfig._check_sampling_fields``), so the
  provenance records None, i.e. the provider default;
* the output items are taken from the ``response.output_item.done``
  events. With ``store: false`` the terminal ``response.completed`` event
  carries an empty ``output`` list on this route (diagnostic call of
  06.11.2026, open item 244), so reading the terminal event alone returned
  an empty text. A non-empty terminal list is still preferred.
* success only on ``response.completed``. ``response.failed``, an ``error``
  event, an HTTP error and a stream without a terminal event raise
  ``SIWCRequestError`` with the exact code, status and request ID. Nothing is
  retried here (``max_retries=0``): a usage-limit error stops the task, and
  the idempotent runner resumes it later with an unchanged prompt.
* a request that receives no data for ``REQUEST_TIMEOUT_S`` seconds, and a
  broken connection, raise ``SIWCRequestError`` with the code ``timeout`` or
  ``connection_error``, so that no failure passes unrecorded. An error
  object inside the stream keeps its exact code.

Like every adapter, it does not modify prompts or interpret responses.
"""
from __future__ import annotations

import base64
import time
from typing import Any, Optional, Sequence

from grading_pipeline.adapters.base import CompletionResult, ImageInput, ModelAdapter
from grading_pipeline.adapters import siwc_auth

# Seconds without data before a request is abandoned (connect, read and write
# timeouts of the HTTP client; not a bound on the total duration of a
# streamed response). The SDK default of 600 s let four stalled calls block
# the calibration run of 31.10.2026 for about 17 minutes. The longest call
# measured so far took 8.1 s (GPT-5.6 Luna, Step 8), so 120 s leaves a wide
# margin for slower models with reasoning while making a stall visible after
# two minutes. Rejected: 600 s (stalls block for ten minutes) and 60 s (too
# close to the possible duration of long reasoning). Own reasoning, approved
# by the student on 31.10.2026.
REQUEST_TIMEOUT_S = 120.0


def _transport_errors() -> tuple[tuple[type, ...], tuple[type, ...]]:
    """Timeout and transport exception classes of the HTTP client in use.

    Errors raised while a stream is being read are not wrapped by the SDK.
    Recent versions of the openai package use ``httpx2``, older ones
    ``httpx``; both expose the same exception names.
    """
    import importlib

    import openai

    timeouts: list[type] = [openai.APITimeoutError]
    transport: list[type] = [openai.APIConnectionError]
    for name in ("httpx2", "httpx"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        timeouts.append(module.TimeoutException)
        transport.append(module.TransportError)
    return tuple(timeouts), tuple(transport)


class SIWCRequestError(RuntimeError):
    """A request through Sign in with ChatGPT did not complete."""

    def __init__(self, message: str, *, code: Optional[str] = None,
                 status: Optional[int] = None, request_id: Optional[str] = None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.request_id = request_id


def _field(obj: Any, name: str):
    """Attribute or key of a response object; None if absent."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def output_items(response: Any, streamed: Sequence[Any] = ()) -> list:
    """Output items of a response.

    The terminal event's ``output`` list where it is not empty, otherwise the
    items received as ``response.output_item.done`` events, in the order
    received (open item 244).
    """
    terminal = list(_field(response, "output") or [])
    return terminal if terminal else list(streamed)


def output_text(items: Sequence[Any]) -> str:
    """Concatenated ``output_text`` parts of all message items."""
    parts: list[str] = []
    for item in items or []:
        if _field(item, "type") != "message":
            continue
        for content in _field(item, "content") or []:
            if _field(content, "type") == "output_text":
                parts.append(_field(content, "text") or "")
    return "".join(parts)


def _has_reasoning(items: Sequence[Any]) -> bool:
    for item in items or []:
        if _field(item, "type") == "reasoning" and (
            _field(item, "summary") or _field(item, "content")
        ):
            return True
    return False


class OpenAISIWCAdapter(ModelAdapter):
    def request_body(
        self, system_prompt: str, user_prompt: str,
        images: Sequence[ImageInput] = (),
    ) -> dict:
        """Body of one Responses request, without credentials.

        Without images the user content is a plain string, as in the chat
        completions adapter. With images it is a list of parts: the text
        first, then each image as a base64 data URL, in the order given.
        """
        if not images:
            content: Any = user_prompt
        else:
            content = [{"type": "input_text", "text": user_prompt}]
            for image in images:
                encoded = base64.b64encode(image.read_bytes()).decode("ascii")
                content.append({
                    "type": "input_image",
                    "image_url": f"data:{image.media_type};base64,{encoded}",
                })
        return {
            "model": self.config.model,
            "instructions": system_prompt,
            "input": [{"role": "user", "content": content}],
            "store": False,
            "stream": True,
        }

    def complete(self, system_prompt: str, user_prompt: str) -> CompletionResult:
        return self._create(self.request_body(system_prompt, user_prompt))

    def complete_with_images(
        self, system_prompt: str, user_prompt: str, images: Sequence[ImageInput]
    ) -> CompletionResult:
        return self._create(self.request_body(system_prompt, user_prompt, images))

    def _client(self):
        from openai import OpenAI  # lazy import, extra "siwc"

        return OpenAI(
            api_key=siwc_auth.access_token(),  # sent as Bearer
            base_url=siwc_auth.RESOURCE,
            max_retries=0,
            timeout=REQUEST_TIMEOUT_S,
        )

    def _create(self, body: dict) -> CompletionResult:
        import openai

        timeout_errors, transport_errors = _transport_errors()

        client = self._client()
        extra_body = dict(self.config.extra_body) or None
        started = time.perf_counter()
        terminal = None
        streamed_items: list = []
        try:
            stream = client.responses.create(**body, extra_body=extra_body)
            for event in stream:
                kind = _field(event, "type")
                if kind == "error":
                    raise SIWCRequestError(
                        f"stream error: {_field(event, 'code')}: {_field(event, 'message')}",
                        code=_field(event, "code"),
                    )
                if kind == "response.failed":
                    response = _field(event, "response")
                    error = _field(response, "error")
                    code = _field(error, "code") or "unknown_error"
                    raise SIWCRequestError(
                        f"response failed: {code}: {_field(error, 'message')}",
                        code=code,
                    )
                if kind == "response.output_item.done":
                    streamed_items.append(_field(event, "item"))
                    continue
                if kind in ("response.completed", "response.incomplete"):
                    terminal = event
                    break
        except timeout_errors as exc:
            raise SIWCRequestError(
                f"timeout after {REQUEST_TIMEOUT_S:.0f} s without data: "
                f"{type(exc).__name__}",
                code="timeout",
            ) from None
        except transport_errors as exc:
            raise SIWCRequestError(
                f"connection error: {type(exc).__name__}: {exc}",
                code="connection_error",
            ) from None
        except openai.APIStatusError as exc:
            body_json = exc.body if isinstance(exc.body, dict) else {}
            error = body_json.get("error") if isinstance(body_json.get("error"), dict) else body_json
            code = (error or {}).get("code")
            raise SIWCRequestError(
                f"HTTP {exc.status_code}, code {code}: {exc.body}",
                code=code, status=exc.status_code,
                request_id=exc.response.headers.get("x-request-id"),
            ) from None
        except openai.APIError as exc:
            # An error object inside the event stream, e.g. the usage limit
            # ("subscription_sharing_usage_limit_exceeded") after streaming
            # has begun. The SDK raises the base class with the error body;
            # its code is kept exactly (Errors and recovery, retrieved
            # 31.10.2026). Must stay after the subclasses above.
            raise SIWCRequestError(
                f"stream error, code {exc.code}: {exc.message}",
                code=exc.code or "api_error",
            ) from None
        latency = time.perf_counter() - started
        if terminal is None:
            raise SIWCRequestError("stream ended without response.completed")

        response = _field(terminal, "response")
        if _field(terminal, "type") == "response.completed":
            finish_reason = "stop"
        else:
            reason = _field(_field(response, "incomplete_details"), "reason")
            if reason != "max_output_tokens":
                # Only a cut at the output limit maps to "length", which the
                # architectures count as a failure before parsing (open item
                # 200). Any other incomplete response is not graded.
                raise SIWCRequestError(f"response incomplete: {reason}", code=reason)
            finish_reason = "length"

        items = output_items(response, streamed_items)
        usage = _field(response, "usage")
        return CompletionResult(
            text=output_text(items),
            # No fingerprint is reported on this route; the resolved model
            # name is what the provider states.
            model_version=_field(response, "model") or self.config.model,
            prompt_tokens=_field(usage, "input_tokens"),
            completion_tokens=_field(usage, "output_tokens"),
            cached_tokens=_field(_field(usage, "input_tokens_details"), "cached_tokens"),
            cache_write_tokens=None,  # not reported by the Responses API
            reasoning_tokens=_field(
                _field(usage, "output_tokens_details"), "reasoning_tokens"
            ),
            finish_reason=finish_reason,
            latency_s=latency,
            has_reasoning_content=_has_reasoning(items),
        )
