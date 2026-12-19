"""Formats and table logic of scripts/appendix_tables.py; no result files."""
import importlib.util
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "appendix_tables", Path(__file__).parents[1] / "scripts" / "appendix_tables.py")
at = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(at)


def test_opt_marks_undefined_values():
    assert at.opt(float("nan")) == "–"
    assert at.opt(0.7144) == "0.71"


def test_term_and_lab_rows_per_model():
    rows = []
    for level, term, lab in (("term_and_lab", "26FS", "GRC"), ("term_and_lab", "25FS", "IAM"),
                             ("term_and_lab", "25FS", "Application Security"),
                             ("cohort", "25FS", None), ("cohort", "26FS", None)):
        for m in at.ORDER:
            for a in at.AO:
                rows.append({"model": m, "architecture": a, "level": level, "term": term,
                             "lab_label": lab, "n_in_corpus": 5, "n_submissions": 5,
                             "ICC_agreement": float("nan"), "QWK": 0.5, "MAE": 2.0,
                             "CohensKappa_criteria": 0.1})
    out = at.by_term_and_lab(pd.DataFrame(rows))
    t = out[at.ORDER[0]]
    assert len(t) == 5 * 3 and all(len(r) == 7 for r in t)
    assert [r[0] for r in t[::3]] == ["25FS Application Security", "25FS IAM", "26FS GRC",
                                      "25FS (all labs)", "26FS (all labs)"]
    assert [r[1] for r in t[:3]] == ["single-pass", "criterion-by-criterion", "multi-agent"]
    assert t[0][3] == "–" and t[0][4:] == ["0.50", "2.00", "0.10"]


def test_grouped_blanks_repeats():
    rows = [["A", "x", "1"], ["A", "y", "2"], ["B", "y", "3"], ["B", "y", "4"]]
    assert at.grouped(rows, 2) == [["A", "x", "1"], ["", "y", "2"], ["B", "y", "3"], ["", "", "4"]]


def test_criterion_marks():
    rows = []
    for m in at.ORDER:
        for term, lab, cid in (("26FS", "GRC", "C06"), ("26FS", "GRC", "C05"),
                               ("26FS", "Application Security", "C03")):
            rows.append({"model": m, "term": term, "lab_label": lab, "criterion_id": cid,
                         "max_points": 3.0, "has_level_descriptors": False,
                         "difference": -0.061, "ci_low": -0.12, "ci_high": -0.02})
    out = at.criterion_table(pd.DataFrame(rows))
    assert [r[1] for r in out] == ["C03b", "C05", "C06a"]
    assert out[0][0] == "26FS Application Security" and out[0][4] == "−0.06 [−0.12, −0.02]"


def test_coding_by_condition_order():
    conds = ["single_pass_rag_qwen3_8_27b", "multi_agent_qwen3_8_27b",
             "single_pass_qwen3_8_27b"]
    dis = pd.DataFrame([{"condition_id": c, "code": code, "n_units": 5, "disagreements": 1}
                        for c in conds for code in at.CODE_ORDER])
    header, rows = at.coding_by_condition(dis)
    assert header == ["single-pass", "multi-agent", "single-pass with RAG"]
    assert rows[0] == ["C", "1 of 5", "1 of 5", "1 of 5"]


def test_block_without_25fs_grc_only_where_the_file_exists(tmp_path):
    rows = [{"analysis": "set_A_without_25FS_GRC", "model": m, "n_essays": 115,
             "condition_a": f"{a}_x", "condition_b": "single_pass_x", "statistic": s,
             "estimate": 0.0, "ci_low": -0.1, "ci_high": 0.1, "bootstrap_mean": 0.0,
             "n_undefined": 0, "excludes_zero": False}
            for m in at.ORDER for a in ("criterion_by_criterion", "multi_agent")
            for s in at.STATS]
    out = at.differences(pd.DataFrame(rows), "set_A_without_25FS_GRC", at.STATS)
    assert len(out) == 2 * len(at.ORDER) and all(len(r) == 7 for r in out)
    assert out[0][1] == "criterion-by-criterion minus single-pass" and out[0][-1] == "none"
    assert "E4_without_25FS_GRC" in at.HEADERS and "E4_without_25FS_GRC" in at.CAPTIONS
