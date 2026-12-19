"""Sign in with ChatGPT adapter, login helpers and config rules
(CLAUDE.md 4d, decision entry of 2026-10-31). No network: the OpenAI client,
the token endpoint and the JWKS are fakes."""
import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from grading_pipeline.adapters import siwc_auth
from grading_pipeline.adapters.base import ImageInput, build_adapter
from grading_pipeline.adapters.openai_siwc_adapter import (
    OpenAISIWCAdapter,
    SIWCRequestError,
)
from grading_pipeline.runner.provenance import make_provenance
from grading_pipeline.schemas import ModelConfig, Provenance

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16


def _config(**kw):
    base = dict(
        provider="openai_siwc", model="gpt-5.6-luna",
        hoster="openai (ChatGPT Plus, Sign in with ChatGPT)",
        temperature=None, top_p=None, top_k=None, max_tokens=None,
    )
    base.update(kw)
    return ModelConfig(**base)


# --- config rules ------------------------------------------------------------

@pytest.mark.parametrize("field,value", [
    ("temperature", 0.1), ("top_p", 1.0), ("top_k", 0), ("seed", 42),
    ("max_tokens", 4096), ("base_url", "http://x"),
])
def test_siwc_refuses_fields_it_cannot_send(field, value):
    with pytest.raises(ValueError, match=field):
        _config(**{field: value})


def test_siwc_defaults_must_be_cleared_explicitly():
    # ModelConfig defaults (temperature 0.0, top_p 1.0, max_tokens 4096)
    # would otherwise be recorded although they are never sent.
    with pytest.raises(ValueError):
        ModelConfig(provider="openai_siwc", model="m", hoster="h")


@pytest.mark.parametrize("field", ["temperature", "top_p", "max_tokens"])
def test_other_providers_still_require_sampling_fields(field):
    with pytest.raises(ValueError, match=field):
        ModelConfig(provider="openai", model="m", hoster="h", **{field: None})


def test_existing_config_dump_is_unchanged():
    # The config hash of the main runs depends on this dump.
    cfg = ModelConfig(provider="openai", model="m", hoster="h", temperature=0.1)
    dumped = json.loads(cfg.model_dump_json())
    assert dumped["temperature"] == 0.1
    assert dumped["top_p"] == 1.0
    assert dumped["max_tokens"] == 4096


def test_provenance_records_none_for_unsent_fields():
    prov = make_provenance("gpt-5.6-luna", "p", "{}", _config())
    assert prov.temperature is None and prov.top_p is None
    assert prov.seed is None and prov.top_k is None
    again = Provenance.model_validate_json(prov.model_dump_json())
    assert again.temperature is None


def test_factory_builds_siwc_adapter():
    assert isinstance(build_adapter(_config()), OpenAISIWCAdapter)


# --- request body --------------------------------------------------------------

def test_request_body_uses_instructions_and_no_system_role():
    body = OpenAISIWCAdapter(_config()).request_body("SYS", "USER")
    assert body["instructions"] == "SYS"
    assert body["store"] is False and body["stream"] is True
    assert body["input"] == [{"role": "user", "content": "USER"}]
    assert "system" not in json.dumps(body["input"])
    for unsupported in ("temperature", "top_p", "max_output_tokens", "seed"):
        assert unsupported not in body


def test_request_body_attaches_images_after_text():
    image = ImageInput.from_bytes("a.png", PNG)
    body = OpenAISIWCAdapter(_config()).request_body("S", "U", [image])
    content = body["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": "U"}
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"].startswith("data:image/png;base64,")


# --- streaming -------------------------------------------------------------------

def _response(status="completed", reason=None, text='{"ok": true}'):
    return SimpleNamespace(
        model="gpt-5.6-luna-2026-09-01",
        status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        output=[
            SimpleNamespace(type="reasoning", summary=[], content=None),
            SimpleNamespace(type="message", content=[
                SimpleNamespace(type="output_text", text=text)]),
        ],
        usage=SimpleNamespace(
            input_tokens=4500, output_tokens=180,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
            output_tokens_details=SimpleNamespace(reasoning_tokens=0),
        ),
        error=None,
    )


class _FakeResponses:
    def __init__(self, events):
        self.events = events
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return iter(self.events)


def _adapter_with(events, monkeypatch, **cfg):
    adapter = OpenAISIWCAdapter(_config(**cfg))
    fake = _FakeResponses(events)
    monkeypatch.setattr(adapter, "_client", lambda: SimpleNamespace(responses=fake))
    return adapter, fake


def test_completed_stream_yields_result(monkeypatch):
    events = [
        SimpleNamespace(type="response.output_text.delta", delta='{"ok"'),
        SimpleNamespace(type="response.completed", response=_response()),
    ]
    adapter, fake = _adapter_with(
        events, monkeypatch, extra_body={"reasoning": {"effort": "none"}})
    result = adapter.complete("S", "U")
    assert result.text == '{"ok": true}'
    assert result.finish_reason == "stop"
    assert result.model_version == "gpt-5.6-luna-2026-09-01"
    assert (result.prompt_tokens, result.completion_tokens) == (4500, 180)
    assert result.cache_write_tokens is None
    assert fake.kwargs["extra_body"] == {"reasoning": {"effort": "none"}}
    assert fake.kwargs["store"] is False and fake.kwargs["stream"] is True


def test_text_from_streamed_items_when_terminal_output_is_empty(monkeypatch):
    # Event sequence of the diagnostic call of 06.11.2026 (open item 244):
    # with store: false the terminal event carries output=[], and the message
    # arrives only as response.output_item.done.
    message = SimpleNamespace(type="message", content=[
        SimpleNamespace(type="output_text", text='{"score": 10}')])
    terminal = _response()
    terminal.output = []
    events = [
        SimpleNamespace(type="response.created"),
        SimpleNamespace(type="response.in_progress"),
        SimpleNamespace(type="response.output_item.added", item=message),
        SimpleNamespace(type="response.content_part.added"),
        SimpleNamespace(type="response.output_text.delta", delta='{"score"'),
        SimpleNamespace(type="response.output_text.delta", delta=': 10}'),
        SimpleNamespace(type="response.metadata"),
        SimpleNamespace(type="response.output_text.done", text='{"score": 10}'),
        SimpleNamespace(type="response.content_part.done"),
        SimpleNamespace(type="response.output_item.done", item=message),
        SimpleNamespace(type="response.completed", response=terminal),
    ]
    adapter, _ = _adapter_with(events, monkeypatch)
    result = adapter.complete("S", "U")
    assert result.text == '{"score": 10}'
    assert result.finish_reason == "stop"


def test_terminal_output_preferred_over_streamed_items(monkeypatch):
    streamed = SimpleNamespace(type="message", content=[
        SimpleNamespace(type="output_text", text="streamed")])
    events = [
        SimpleNamespace(type="response.output_item.done", item=streamed),
        SimpleNamespace(type="response.completed", response=_response()),
    ]
    adapter, _ = _adapter_with(events, monkeypatch)
    assert adapter.complete("S", "U").text == '{"ok": true}'


def test_incomplete_at_output_limit_maps_to_length(monkeypatch):
    events = [SimpleNamespace(type="response.incomplete",
                              response=_response("incomplete", "max_output_tokens"))]
    adapter, _ = _adapter_with(events, monkeypatch)
    assert adapter.complete("S", "U").finish_reason == "length"


def test_other_incomplete_reason_raises(monkeypatch):
    events = [SimpleNamespace(type="response.incomplete",
                              response=_response("incomplete", "content_filter"))]
    adapter, _ = _adapter_with(events, monkeypatch)
    with pytest.raises(SIWCRequestError) as info:
        adapter.complete("S", "U")
    assert info.value.code == "content_filter"


def test_failed_stream_raises_with_exact_code(monkeypatch):
    failed = SimpleNamespace(error=SimpleNamespace(
        code="subscription_sharing_usage_limit_exceeded", message="limit"))
    events = [SimpleNamespace(type="response.failed", response=failed)]
    adapter, _ = _adapter_with(events, monkeypatch)
    with pytest.raises(SIWCRequestError) as info:
        adapter.complete("S", "U")
    assert info.value.code == "subscription_sharing_usage_limit_exceeded"


def test_stream_without_terminal_event_raises(monkeypatch):
    events = [SimpleNamespace(type="response.output_text.delta", delta="x")]
    adapter, _ = _adapter_with(events, monkeypatch)
    with pytest.raises(SIWCRequestError, match="without response.completed"):
        adapter.complete("S", "U")


# --- login helpers -----------------------------------------------------------------

@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("GRADING_PIPELINE_SIWC_HOME", str(tmp_path))
    return tmp_path


def test_host_id_is_stable_and_private(store):
    first = siwc_auth.host_id()
    assert first.startswith("urn:uuid:") and siwc_auth.host_id() == first
    assert (store / "host_id").stat().st_mode & 0o777 == 0o600


def test_authorize_url_for_first_registration():
    url = siwc_auth.authorize_url(
        client_id=siwc_auth.DYNAMIC_CLIENT_ID,
        redirect_uri="http://127.0.0.1:1455/auth/callback",
        state="s", nonce="n", code_challenge="c", ext_agent_host_id="urn:uuid:x")
    assert url.startswith(siwc_auth.AUTHORIZE_URL + "?")
    assert "agent_name_hint=grading-pipeline" in url
    assert "chatgpt.tokens.use.direct" in url
    assert "code_challenge_method=S256" in url
    reauth = siwc_auth.authorize_url(
        client_id="oaiapp_1", redirect_uri="r", state="s", nonce="n",
        code_challenge="c", ext_agent_host_id="h")
    assert "agent_name_hint" not in reauth


def test_pkce_challenge_matches_verifier():
    import base64
    import hashlib

    verifier, challenge = siwc_auth.pkce_pair()
    digest = hashlib.sha256(verifier.encode()).digest()
    assert challenge == base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _record(**kw):
    record = {
        "email": "e@x", "subject": "sub", "client_id": "oaiapp_1",
        "ext_agent_host_id": "urn:uuid:x", "id_token": "id",
        "access_token": "old", "refresh_token": "r1", "token_type": "Bearer",
        "expires_in": 3600, "scopes": ["chatgpt.tokens.use.direct"],
        "saved_at": "t", "saved_at_epoch": time.time(),
    }
    record.update(kw)
    return record


def test_valid_token_is_not_refreshed(store, monkeypatch):
    siwc_auth.save_credentials(_record())
    monkeypatch.setattr(siwc_auth, "_post_form", lambda *a, **k: pytest.fail("refreshed"))
    assert siwc_auth.access_token() == "old"


def test_expiring_token_is_refreshed_and_rotated(store, monkeypatch):
    siwc_auth.save_credentials(_record(saved_at_epoch=time.time() - 3500))
    sent = {}

    def fake_post(url, fields):
        sent.update(fields)
        return {"access_token": "new", "refresh_token": "r2", "expires_in": 3600,
                "scope": "chatgpt.tokens.use.direct offline_access"}

    monkeypatch.setattr(siwc_auth, "_post_form", fake_post)
    assert siwc_auth.access_token() == "new"
    assert sent["grant_type"] == "refresh_token" and sent["client_id"] == "oaiapp_1"
    assert sent["refresh_token"] == "r1" and "scope" not in sent
    stored = siwc_auth.load_credentials()
    assert stored["refresh_token"] == "r2"
    assert (store / "credentials.json").stat().st_mode & 0o777 == 0o600


def test_missing_credentials_raise(store):
    with pytest.raises(siwc_auth.SIWCAuthError, match="not signed in"):
        siwc_auth.access_token()


# --- ID token -------------------------------------------------------------------------

@pytest.fixture
def rsa_key():
    from cryptography.hazmat.primitives.asymmetric import rsa

    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _id_token(key, **claims):
    import jwt

    now = datetime.now(timezone.utc)
    payload = {"iss": siwc_auth.ISSUER, "aud": "oaiapp_1", "sub": "sub",
               "exp": now + timedelta(minutes=5), "nonce": "n1", "email": "e@x"}
    payload.update(claims)
    return jwt.encode(payload, key, algorithm="RS256")


def test_id_token_validation_accepts_matching_token(rsa_key):
    token = _id_token(rsa_key)
    claims = siwc_auth.validate_id_token(
        token, client_id="oaiapp_1", nonce="n1",
        signing_key_for=lambda _: rsa_key.public_key())
    assert claims["sub"] == "sub"


@pytest.mark.parametrize("override,nonce", [
    ({"aud": "other"}, "n1"),
    ({"iss": "https://evil"}, "n1"),
    ({"exp": datetime.now(timezone.utc) - timedelta(minutes=1)}, "n1"),
    ({}, "wrong-nonce"),
])
def test_id_token_validation_rejects(rsa_key, override, nonce):
    token = _id_token(rsa_key, **override)
    with pytest.raises(siwc_auth.SIWCAuthError):
        siwc_auth.validate_id_token(
            token, client_id="oaiapp_1", nonce=nonce,
            signing_key_for=lambda _: rsa_key.public_key())


def test_id_token_with_foreign_signature_is_rejected(rsa_key):
    from cryptography.hazmat.primitives.asymmetric import rsa

    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with pytest.raises(siwc_auth.SIWCAuthError):
        siwc_auth.validate_id_token(
            _id_token(other), client_id="oaiapp_1", nonce="n1",
            signing_key_for=lambda _: rsa_key.public_key())


# --- calibration script (step 7d) ------------------------------------------------

def _load_calibration():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "siwc_calibration.py"
    spec = importlib.util.spec_from_file_location("siwc_calibration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_result():
    from grading_pipeline.adapters.base import CompletionResult

    return CompletionResult(text="{}", model_version="m", prompt_tokens=100,
                            completion_tokens=10, cached_tokens=0,
                            reasoning_tokens=0, finish_reason="stop", latency_s=0.01)


def test_calibration_stops_new_calls_after_first_error(tmp_path, monkeypatch):
    calib = _load_calibration()
    counter = {"n": 0}
    lock = __import__("threading").Lock()

    def fake_complete(self, system_prompt, user_prompt):
        with lock:
            counter["n"] += 1
            n = counter["n"]
        if n == 5:
            raise SIWCRequestError("limit", code="subscription_sharing_usage_limit_exceeded")
        time.sleep(0.01)
        return _fake_result()

    monkeypatch.setattr(OpenAISIWCAdapter, "complete", fake_complete)
    code = calib.main(["--model", "m", "--hoster", "h", "--calls", "100",
                       "--parallel", "3", "--no-pause", "--out", str(tmp_path)])
    summary = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert code == 1
    assert summary["stop_reason"] == "subscription_sharing_usage_limit_exceeded"
    assert summary["calls_failed"] == 1
    # at most the calls already in flight finish after the error
    assert 4 <= summary["calls_completed"] <= 4 + 2
    assert summary["input_tokens"] == 100 * summary["calls_completed"]


def test_calibration_attaches_synthetic_image(tmp_path, monkeypatch):
    calib = _load_calibration()
    seen = []

    def fake_with_images(self, system_prompt, user_prompt, images):
        seen.append((user_prompt, images))
        return _fake_result()

    monkeypatch.setattr(OpenAISIWCAdapter, "complete_with_images", fake_with_images)
    code = calib.main(["--model", "m", "--hoster", "h", "--calls", "2", "--image",
                       "--no-pause", "--words", "50", "--out", str(tmp_path)])
    assert code == 0 and len(seen) == 2
    assert seen[0][1][0].media_type == "image/png"
    assert '"image"' in seen[0][0]


# --- timeouts and connection errors (correction of 31.10.2026) ----------------------

def _httpx():
    import importlib

    for name in ("httpx2", "httpx"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("neither httpx2 nor httpx is installed")


def _raising_client(exc):
    class _Responses:
        def create(self, **kwargs):
            raise exc

    return SimpleNamespace(responses=_Responses())


def _stream_then_raise(exc):
    class _Responses:
        def create(self, **kwargs):
            def gen():
                yield SimpleNamespace(type="response.output_text.delta", delta="x")
                raise exc
            return gen()

    return SimpleNamespace(responses=_Responses())


@pytest.mark.parametrize("make_exc,code", [
    (lambda r: __import__("openai").APITimeoutError(request=r), "timeout"),
    (lambda r: __import__("openai").APIConnectionError(request=r), "connection_error"),
])
def test_sdk_timeout_and_connection_errors_are_recorded(monkeypatch, make_exc, code):
    httpx = _httpx()
    adapter = OpenAISIWCAdapter(_config())
    exc = make_exc(httpx.Request("POST", "https://api.openai.com/v1/responses"))
    monkeypatch.setattr(adapter, "_client", lambda: _raising_client(exc))
    with pytest.raises(SIWCRequestError) as info:
        adapter.complete("S", "U")
    assert info.value.code == code


@pytest.mark.parametrize("name,code", [
    ("ReadTimeout", "timeout"),
    ("RemoteProtocolError", "connection_error"),
])
def test_errors_during_the_stream_are_recorded(monkeypatch, name, code):
    exc = getattr(_httpx(), name)("stalled")
    adapter = OpenAISIWCAdapter(_config())
    monkeypatch.setattr(adapter, "_client", lambda: _stream_then_raise(exc))
    with pytest.raises(SIWCRequestError) as info:
        adapter.complete("S", "U")
    assert info.value.code == code


def test_client_uses_the_request_timeout(monkeypatch, store):
    from grading_pipeline.adapters import openai_siwc_adapter as mod

    siwc_auth.save_credentials(_record())
    seen = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr("openai.OpenAI", _FakeOpenAI)
    OpenAISIWCAdapter(_config())._client()
    assert seen["timeout"] == mod.REQUEST_TIMEOUT_S == 120.0
    assert seen["max_retries"] == 0


def test_calibration_records_other_errors_and_stops(tmp_path, monkeypatch):
    calib = _load_calibration()
    counter = {"n": 0}
    lock = __import__("threading").Lock()

    def fake_complete(self, system_prompt, user_prompt):
        with lock:
            counter["n"] += 1
            n = counter["n"]
        if n >= 5:
            raise RuntimeError("unexpected")
        time.sleep(0.01)
        return _fake_result()

    monkeypatch.setattr(OpenAISIWCAdapter, "complete", fake_complete)
    code = calib.main(["--model", "m", "--hoster", "h", "--calls", "100",
                       "--parallel", "3", "--no-pause", "--out", str(tmp_path)])
    summary = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert code == 1
    assert summary["stop_reason"] == "RuntimeError"
    assert summary["calls_completed"] == 4
    assert summary["calls_failed"] >= 1
    assert counter["n"] <= 4 + 3  # no new calls after the first failure


# --- error objects inside the stream (correction 2 of 31.10.2026) -------------------

def _stream_error(body):
    import openai

    request = _httpx().Request("POST", "https://api.openai.com/v1/responses")
    return openai.APIError(message=body.get("message", "x"), request=request, body=body)


def test_stream_error_keeps_the_usage_limit_code(monkeypatch):
    exc = _stream_error({
        "code": "subscription_sharing_usage_limit_exceeded",
        "message": "The ChatGPT user has reached their Subscription Sharing usage limit.",
    })
    adapter = OpenAISIWCAdapter(_config())
    monkeypatch.setattr(adapter, "_client", lambda: _stream_then_raise(exc))
    with pytest.raises(SIWCRequestError) as info:
        adapter.complete("S", "U")
    assert info.value.code == "subscription_sharing_usage_limit_exceeded"
    assert "usage limit" in str(info.value)


def test_stream_error_without_code_is_still_recorded(monkeypatch):
    adapter = OpenAISIWCAdapter(_config())
    monkeypatch.setattr(adapter, "_client", lambda: _stream_then_raise(_stream_error({"message": "m"})))
    with pytest.raises(SIWCRequestError) as info:
        adapter.complete("S", "U")
    assert info.value.code == "api_error"


def test_status_errors_are_not_swallowed_by_the_generic_branch(monkeypatch):
    import openai

    httpx = _httpx()
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(429, request=request, headers={"x-request-id": "req_1"})
    exc = openai.RateLimitError(
        "limit", response=response,
        body={"error": {"code": "subscription_sharing_usage_limit_exceeded"}})
    adapter = OpenAISIWCAdapter(_config())
    monkeypatch.setattr(adapter, "_client", lambda: _raising_client(exc))
    with pytest.raises(SIWCRequestError) as info:
        adapter.complete("S", "U")
    assert info.value.status == 429 and info.value.request_id == "req_1"
    assert info.value.code == "subscription_sharing_usage_limit_exceeded"
