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
