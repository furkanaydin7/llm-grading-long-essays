"""Unit tests for metrics/cost_latency.py (open item 294).

Synthetic result records; no result files of the main runs, no model calls.
"""
import json
import sys
from pathlib import Path

import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import cost_latency as cl  # noqa: E402  (metrics/ is not a package)

LUNA, GEMMA, QWEN = "gpt-5.6-luna", "google/gemma-4-31B-it", "Qwen/Qwen3.8-27B"


def _record(model, prompt, completion, cached=None, write=None, calls=((1.0, 0),),
            condition=None, essay="e1"):
    return {"condition_id": condition or f"sp_{model}", "model": model,
            "architecture": "single_pass", "rag_enabled": False, "essay_id": essay,
            "repetition": 1,
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                      "cached_tokens": cached, "cache_write_tokens": write},
            "calls": [{"latency_s": lat, "client_retries": n} for lat, n in calls]}


def test_cost_with_reported_cache_write_tokens():
    c = cl.result_cost(_record(LUNA, 1000, 50, cached=400, write=100))
    assert c["uncached_input_tokens"] == 500
    assert c["cost_usd_low"] == pytest.approx((500 * 0.20 + 400 * 0.02 + 100 * 0.25 + 50 * 1.20) / 1e6)
    assert c["cost_usd_high"] == c["cost_usd_low"]
    assert c["n_results_cache_write_not_reported"] == 0


def test_unreported_cache_write_tokens_give_a_range():
    c = cl.result_cost(_record(LUNA, 1000, 50, cached=400, write=None))
    assert c["n_results_cache_write_not_reported"] == 1
    assert c["uncached_input_tokens_of_these_results"] == 600
    assert c["cost_usd_low"] == pytest.approx((600 * 0.20 + 400 * 0.02 + 50 * 1.20) / 1e6)
    assert c["cost_usd_high"] == pytest.approx((600 * 0.25 + 400 * 0.02 + 50 * 1.20) / 1e6)


def test_providers_without_cache_prices_are_charged_at_the_input_price():
    gemma = cl.result_cost(_record(GEMMA, 2000, 100))
    assert gemma["cost_usd_low"] == pytest.approx((2000 * 0.20 + 100 * 0.40) / 1e6)
    assert gemma["cost_usd_high"] == gemma["cost_usd_low"]
    assert gemma["n_results_cache_write_not_reported"] == 0
    qwen = cl.result_cost(_record(QWEN, 1000, 100, cached=200))
    assert qwen["cost_usd_low"] == pytest.approx((800 * 0.15 + 200 * 0.0375 + 100 * 1.875) / 1e6)
    assert qwen["n_results_cache_write_not_reported"] == 0


def test_parts_exceeding_the_prompt_tokens_are_counted_and_not_negative():
    c = cl.result_cost(_record(LUNA, 1000, 0, cached=900, write=300))
    assert c["n_results_parts_exceed_prompt_tokens"] == 1
    assert c["uncached_input_tokens"] == 0


def test_missing_figures_and_unknown_models_raise():
    with pytest.raises(KeyError, match="no price"):
        cl.result_cost(_record("other", 1, 1))
    with pytest.raises(ValueError, match="token counts"):
        cl.result_cost(_record(LUNA, None, 1, cached=0, write=0))
    with pytest.raises(ValueError, match="cached"):
        cl.result_cost(_record(QWEN, 10, 1, cached=None))
    with pytest.raises(ValueError, match="client"):
        cl.cost_latency([_record(GEMMA, 10, 1, calls=((1.0, None),))])


def test_table_sums_per_condition_and_excludes_client_retries_from_the_latency():
    records = [
        _record(LUNA, 1000, 50, cached=400, write=100, calls=((1.0, 0), (9.0, 1))),
        _record(LUNA, 1000, 50, cached=400, write=None, calls=((3.0, 0), (5.0, 0)), essay="e2"),
        _record(GEMMA, 2000, 100, calls=((2.0, 0),)),
    ]
    out = cl.cost_latency(records).set_index("condition_id")
    luna = out.loc[f"sp_{LUNA}"]
    assert luna["n_results"] == 2 and luna["n_calls"] == 4
    assert luna["n_calls_with_client_retries"] == 1 and luna["n_calls_in_latency"] == 3
    assert luna["median_latency_s"] == 3.0
    assert luna["uncached_input_tokens"] == 1100 and luna["cached_input_tokens"] == 800
    assert luna["cache_write_tokens"] == 100 and luna["output_tokens"] == 100
    assert luna["n_results_cache_write_not_reported"] == 1
    assert luna["cost_usd_low"] == pytest.approx((193 + 188) / 1e6)
    assert luna["cost_usd_high"] == pytest.approx((193 + 218) / 1e6)
    assert out.loc[f"sp_{GEMMA}", "provider"] == "DeepInfra"


def test_provider_table_subtracts_other_runs_from_the_bill():
    main = cl.cost_latency([_record(LUNA, 1000, 50, cached=400, write=None),
                            _record(GEMMA, 2000, 100), _record(QWEN, 1000, 100, cached=200)])
    trial = cl.cost_latency([_record(GEMMA, 2000, 100)])
    out = cl.cost_by_provider(main, trial, {"DeepInfra": 0.002, "OpenAI": 0.001})
    out = out.set_index("provider")
    assert out.loc["DeepInfra", "computed_cost_usd_low"] == pytest.approx((440 + 315) / 1e6)
    assert out.loc["DeepInfra", "other_runs_cost_usd_low"] == pytest.approx(440 / 1e6)
    assert out.loc["DeepInfra", "difference_usd_low_bound"] == pytest.approx(
        0.002 - (440 + 315 + 440) / 1e6)
    assert out.loc["OpenAI", "other_runs_cost_usd_high"] == 0.0
    assert out.loc["OpenAI", "difference_usd_low_bound"] == pytest.approx(0.001 - 188 / 1e6)
    assert out.loc["OpenAI", "difference_usd_high_bound"] == pytest.approx(0.001 - 218 / 1e6)


def test_provider_table_without_bill_or_other_runs():
    main = cl.cost_latency([_record(GEMMA, 2000, 100)])
    out = cl.cost_by_provider(main).iloc[0]
    assert out["other_runs_cost_usd_low"] == 0.0
    assert out["billed_cost_usd"] != out["billed_cost_usd"]            # NaN


def test_loading_and_billed_arguments(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(_record(GEMMA, 1, 1)), encoding="utf-8")
    (tmp_path / "log.json").write_text("{}", encoding="utf-8")
    assert len(cl.load_records(str(tmp_path))) == 1
    assert cl._parse_billed(["DeepInfra=54.56", "OpenAI=9.79"]) == {"DeepInfra": 54.56,
                                                                   "OpenAI": 9.79}
