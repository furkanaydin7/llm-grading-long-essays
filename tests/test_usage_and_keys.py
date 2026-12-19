"""Usage recording, per-model API keys, top_k = 0 and max-token field
(open items 13, 125, 126, 132). No network: the OpenAI client is a fake."""
import sys
import types
from types import SimpleNamespace

import pytest

from grading_pipeline.adapters.base import CompletionResult
from grading_pipeline.adapters.openai_adapter import OpenAIAdapter
from grading_pipeline.architectures.base import ArchitectureOutput, CallRecord
from grading_pipeline.schemas import ModelConfig, UsageSummary


def _config(**kw):
    base = dict(provider="openai", model="m", hoster="test", temperature=0.1)
    base.update(kw)
    return ModelConfig(**base)


class _FakeCompletions:
    last_kwargs: dict = {}

    def create(self, **kwargs):
        _FakeCompletions.last_kwargs = kwargs
        usage = SimpleNamespace(
            prompt_tokens=1200,
            completion_tokens=80,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1024, cache_write_tokens=176),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        )
        message = SimpleNamespace(content='{"ok": true}', reasoning_content=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(model="m-2026", system_fingerprint=None,
                               choices=[choice], usage=usage)

    # K7: the adapter calls with_raw_response.create and reads retries_taken.
    retries_taken: int = 0

    @property
    def with_raw_response(self):
        def create(**kwargs):
            resp = self.create(**kwargs)
            return SimpleNamespace(parse=lambda: resp,
                                   retries_taken=_FakeCompletions.retries_taken)
        return SimpleNamespace(create=create)


class _FakeClient:
    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.chat = SimpleNamespace(completions=_FakeCompletions())
        _FakeClient.instances.append(self)


@pytest.fixture
def fake_openai(monkeypatch):
    module = types.ModuleType("openai")
    module.OpenAI = _FakeClient
    monkeypatch.setitem(sys.modules, "openai", module)
    _FakeClient.instances.clear()
    return _FakeClient


# -- open item 126: one API key per model ------------------------------------

def test_api_key_is_read_from_the_named_variable(fake_openai, monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "key-di")
    cfg = _config(base_url="https://api.example/v1", api_key_env="DEEPINFRA_API_KEY")
    OpenAIAdapter(cfg).complete("s", "u")
    assert fake_openai.instances[-1].kwargs["api_key"] == "key-di"


def test_missing_api_key_variable_fails_loudly(fake_openai, monkeypatch):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    cfg = _config(base_url="https://api.example/v1", api_key_env="DEEPINFRA_API_KEY")
    with pytest.raises(RuntimeError, match="DEEPINFRA_API_KEY"):
        OpenAIAdapter(cfg).complete("s", "u")


# -- open item 125: usage and duration per call -------------------------------

def test_usage_fields_are_taken_from_the_response(fake_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key-oa")
    r = OpenAIAdapter(_config()).complete("s", "u")
    assert (r.prompt_tokens, r.completion_tokens, r.cached_tokens, r.reasoning_tokens) == (
        1200, 80, 1024, 0)
    assert r.cache_write_tokens == 176
    assert r.finish_reason == "stop"
    assert r.latency_s is not None and r.latency_s >= 0
    assert r.has_reasoning_content is False


# -- open item 132 and the max-token field ------------------------------------

def test_vendor_api_gets_max_completion_tokens_and_no_top_k():
    kwargs = OpenAIAdapter(_config(top_k=0, max_tokens=900)).request_kwargs()
    assert kwargs["max_completion_tokens"] == 900
    assert "max_tokens" not in kwargs
    assert "top_k" not in kwargs.get("extra_body", {})


def test_compatible_server_gets_max_tokens_and_explicit_top_k_zero():
    cfg = _config(base_url="https://api.example/v1", top_k=0, max_tokens=900)
    kwargs = OpenAIAdapter(cfg).request_kwargs()
    assert kwargs["max_tokens"] == 900
    assert "max_completion_tokens" not in kwargs
    assert kwargs["extra_body"]["top_k"] == 0


def test_finite_top_k_is_rejected_for_the_vendor_api():
    with pytest.raises(ValueError, match="top_k"):
        _config(top_k=40)


def test_top_k_zero_is_allowed_for_the_vendor_api():
    assert _config(top_k=0).top_k == 0


# -- open items 13 and 125: summary per result --------------------------------

def _call(retry=False, finish="stop", prompt=100, cached=0, latency=1.0):
    return CallRecord(CompletionResult("x", "m", prompt_tokens=prompt,
                                       completion_tokens=10, cached_tokens=cached,
                                       reasoning_tokens=0, finish_reason=finish,
                                       latency_s=latency), retry)


def test_usage_summary_counts_retries_and_truncation():
    out = ArchitectureOutput([], False, [], [], [
        _call(), _call(retry=True, finish="length"), _call()])
    u = out.usage()
    assert (u.n_calls, u.n_retries, u.n_truncated) == (3, 1, 1)
    assert u.prompt_tokens == 300 and u.latency_s == pytest.approx(3.0)


def test_token_sum_is_none_if_any_call_did_not_report_it():
    calls = [_call(), CallRecord(CompletionResult("x", "m"), False)]
    u = ArchitectureOutput([], True, [], [], calls).usage()
    assert u.prompt_tokens is None and u.n_calls == 2


def test_usage_summary_roundtrip():
    u = UsageSummary(n_calls=2, n_retries=0, n_truncated=0, prompt_tokens=5)
    assert UsageSummary(**u.model_dump()) == u


# -- open item 185: cache-write tokens ---------------------------------------

def test_cache_write_tokens_are_none_if_the_response_omits_them():
    details = SimpleNamespace(cached_tokens=0)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=1,
                            prompt_tokens_details=details,
                            completion_tokens_details=None)
    from grading_pipeline.adapters.openai_adapter import _field
    assert _field(_field(usage, "prompt_tokens_details"), "cache_write_tokens") is None


def test_cache_write_sum_is_none_unless_every_call_reports_it():
    reported = CallRecord(CompletionResult("x", "m", cache_write_tokens=50), False)
    missing = CallRecord(CompletionResult("x", "m"), False)
    assert ArchitectureOutput([], True, [], [], [reported, reported]).usage().cache_write_tokens == 100
    assert ArchitectureOutput([], True, [], [], [reported, missing]).usage().cache_write_tokens is None


# -- K7 (decision log 2026-11-12): client settings and client retries ----------

def test_client_settings_reach_the_client():
    cfg = _config(client_max_retries=2, client_timeout_s=600,
                  client_connect_timeout_s=5)
    kwargs = OpenAIAdapter(cfg).client_kwargs()
    assert kwargs["max_retries"] == 2
    assert (kwargs["timeout"].read, kwargs["timeout"].connect) == (600, 5)


def test_unset_client_settings_keep_the_library_defaults():
    assert OpenAIAdapter(_config()).client_kwargs() == {}
    cfg = _config(base_url="https://api.example/v1")
    assert OpenAIAdapter(cfg).client_kwargs() == {"base_url": "https://api.example/v1"}


def test_client_retries_are_recorded(fake_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key-oa")
    monkeypatch.setattr(_FakeCompletions, "retries_taken", 1)
    assert OpenAIAdapter(_config()).complete("s", "u").client_retries == 1


def test_main_config_sets_the_client_values_for_every_condition():
    from pathlib import Path

    import yaml

    from grading_pipeline.schemas import ExperimentConfig

    path = Path(__file__).parents[1] / "configs" / "main.yaml"
    config = ExperimentConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))
    assert config.experiment_id == "main_v2"
    assert len(config.conditions) == 12
    for cond in config.conditions:
        m = cond.model
        assert (m.client_max_retries, m.client_timeout_s,
                m.client_connect_timeout_s) == (2, 600, 5)
