"""Formats of scripts/chapter6_tables.py (agreed on 2026-11-24); no result files."""
import importlib.util
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "chapter6_tables", Path(__file__).parents[1] / "scripts" / "chapter6_tables.py")
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


def test_number_formats():
    assert ct.f2(0.3811) == "0.38"
    assert ct.d3(-0.0021) == "−0.002" and ct.d3(0.19) == "+0.190"
    assert ct.d3(-0.0003) == "0.000" and ct.d2(-0.004) == "0.00"
    assert ct.f3(0.99951) == "1.000"


def test_interval_and_cost_range():
    row = pd.Series({"estimate": 0.1433, "ci_low": 0.1013, "ci_high": 0.1661})
    assert ct.interval(row) == "0.14 [0.10, 0.17]"
    assert ct.cost_range(0.1042, 0.1076) == "0.10–0.11"
    assert ct.cost_range(54.1623, 54.1624) == "54.16"


def test_condition_helpers():
    assert ct.arch_of("criterion_by_criterion_rag_qwen3_8_27b") == "criterion_by_criterion"
    assert ct.is_rag("multi_agent_rag_qwen3_8_27b") and not ct.is_rag("multi_agent_gemma_4_31b")


def test_coding_formats():
    assert ct.pct(0.978021978) == "97.8%"
    assert ct.share_cell(0.978021978, 91) == "97.8% (89)"
    assert ct.share_cell(1.0, 17, of=True) == "100.0% (17 of 17)"
    assert ct.kap(float("nan")) == "–" and ct.kap(0.79120879) == "0.79"
    assert ct.kap(0.0) == "0.00"


def test_coding_tables(tmp_path):
    rows = []
    for arch in ("single_pass", "criterion_by_criterion", "multi_agent"):
        for rag, n in ((False, 91), (True, 35)):
            cid = f"{arch}{'_rag' if rag else ''}_qwen3_8_27b"
            for code in ct.CODING_ORDER:
                units = 17 if code == "L" else n
                share = 0.0 if code == "W" else (89 / 91 if (code == "E" and n == 91) else 1.0)
                rows.append([cid, arch, rag, code, "language model", units, 11, share])
    pd.DataFrame(rows, columns=["condition_id", "architecture", "rag_enabled", "code",
                                "source", "n_units", "n_submissions", "share"]).to_csv(
        tmp_path / "rationale_coding_shares_by_condition.csv", index=False)
    codes = ["C", "L", "E", "S", "W", "I"]
    pd.DataFrame({"code": codes, "n_units": [57, 22, 57, 57, 57, 57],
                  "n_without_llm_codes": 0, "disagreements": [0, 1, 0, 0, 0, 1],
                  "upper_bound_error_rate": [0.0512, 0.1981, 0.0512, 0.0512, 0.0512, 0.0805],
                  "bound_limit": [0.1, 0.2, 0.1, 0.1, 0.1, 0.1], "accepted": True,
                  "CohensKappa": [None, 0.0, 1.0, None, None, 0.7912],
                  "n_student_1": [57, 21, 56, 57, 0, 54],
                  "detection_checkable": [False, True, True, False, False, True]}).to_csv(
        tmp_path / "rationale_coding_acceptance.csv", index=False)
    pd.DataFrame({"code": codes, "n_units": 378, "n_without_valid_codes_in_a_run": 0,
                  "percentage_agreement": [1.0, 0.9848, 1.0, 0.9974, 0.9947, 1.0],
                  "CohensKappa": [None, 0.0, 1.0, 0.8558, 0.7973, 1.0]}).to_csv(
        tmp_path / "rationale_coding_run_agreement.csv", index=False)
    pd.DataFrame({"code": codes, "rare_value": [0, 0, 0, 0, 1, 0],
                  "llm_rare_total": [0, 0, 2, 4, 5, 4],
                  "confirmed_total": [0, 0, 2, 4, 1, 3]}).to_csv(
        tmp_path / "rationale_coding_verification.csv", index=False)
    out = ct.coding_tables(str(tmp_path))
    assert len(out["14"]) == 6
    assert out["14"][0][:5] == ["single-pass", "no", "11", "91", "100.0% (91)"]
    assert out["14"][0][5] == "100.0% (17 of 17)" and out["14"][0][6] == "97.8% (89)"
    assert out["14"][0][-1] == "0.0% (0)"
    l_row, w_row = out["15"][1], out["15"][4]
    assert l_row == ["L", "0", "22", "21", "1 (0.00)", "19.8% [20%]", "yes", "98.5% (0.00)", "–"]
    assert w_row == ["W", "1", "57", "0", "0 (–)", "5.1% [10%]", "no", "99.5% (0.80)", "1 of 5"]
    assert out["15_check"]["codes_accepted"] == codes


def test_section65_figures():
    """Derived figures of Section 6.5 (open item 338) on synthetic rows."""
    m = "google/gemma-4-31B-it"
    rows = []
    for arch, calls, inp, out, cost, lat in (("single_pass", 10, 100, 10, 1.0, 20.0),
                                             ("criterion_by_criterion", 80, 700, 20, 4.0, 5.0),
                                             ("multi_agent", 240, 2100, 60, 12.0, 4.0)):
        rows.append({"condition_id": arch, "model": m, "architecture": arch, "rag_enabled": False,
                     "n_results": 10, "n_calls": calls, "n_calls_with_client_retries": 1,
                     "uncached_input_tokens": inp // 2, "cached_input_tokens": inp // 2,
                     "cache_write_tokens": 0, "output_tokens": out, "cost_usd_low": cost,
                     "cost_usd_high": cost, "median_latency_s": lat})
    rows.append(dict(rows[0], condition_id="single_pass_rag", rag_enabled=True, n_results=5,
                     n_calls=5, cost_usd_low=0.55, cost_usd_high=0.55))
    f = ct.section65_figures(pd.DataFrame(rows))
    assert f["n_results"] == 35 and f["calls_with_client_retries"] == 4
    assert f["calls_per_result"]["criterion-by-criterion, baselines"] == 8.0
    sp_cbc = next(x for x in f["factors"] if x["from"] == "single-pass" and x["to"] == "criterion-by-criterion")
    assert (sp_cbc["input"], sp_cbc["output"], sp_cbc["cost_low"], sp_cbc["latency_per_call"]) == (7.0, 2.0, 4.0, 4.0)
    sp = next(x for x in f["per_condition"] if x["architecture"] == "single-pass" and not x["rag"])
    assert sp["cost_per_result_us_cents"] == [10.0, 10.0] and sp["cached_input_share_pct"] == 50.0
    assert f["rag_against_baseline"][0]["cost_per_result_change_pct"] == 10.0


def test_siwc_tables(tmp_path):
    """Tables 41 and 42 (open item 343) on synthetic statistics; no result files."""
    stats = ("ICC_agreement", "QWK", "MAE", "CohensKappa_criteria", "ICC_intra_rater")
    rows = []
    for i, (cid, _) in enumerate(ct.SIWC_SERIES):
        for st in stats:
            rows.append({"n_essays": 135, "condition_id": cid, "statistic": st,
                         "estimate": 0.5 + i / 10, "ci_low": 0.4, "ci_high": 0.6,
                         "bootstrap_mean": 0.5 + i / 10 - (0.01 if st == "CohensKappa_criteria" else 0),
                         "n_undefined": 0})
    pd.DataFrame(rows).to_csv(tmp_path / "siwc_statistics.csv", index=False)
    diffs = [{"n_essays": 135, "condition_a": a, "condition_b": b, "statistic": st,
              "estimate": -0.0123, "ci_low": -0.05, "ci_high": 0.02, "bootstrap_mean": 0,
              "n_undefined": 0, "excludes_zero": False}
             for a, b in ct.SIWC_PAIRS for st in stats]
    pd.DataFrame(diffs).to_csv(tmp_path / "siwc_differences.csv", index=False)
    t = ct.siwc_tables(str(tmp_path))
    assert [r[0] for r in t["41"]] == [label for _, label in ct.SIWC_SERIES]
    assert t["41"][1][2] == "0.60 [0.40, 0.60]" and t["41"][0][6] == "0.500 [0.400, 0.600]"
    assert t["42"][0] == ["ICC(A,1)", "−0.012 [−0.050, +0.020]", "−0.012 [−0.050, +0.020]"]
    assert t["42"][2][1] == "−0.01 [−0.05, +0.02]"  # MAE with two decimals
    assert t["41_kshift"] == [-0.01, -0.01]
    assert ct.siwc_tables(str(tmp_path / "missing")) == {}
