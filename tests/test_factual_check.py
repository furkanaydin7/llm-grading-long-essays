"""Unit tests for metrics/factual_check.py (open item 440).

Synthetic coding files in a temporary folder; no result files of the main
runs, no rationale of the main runs, no model calls.
"""
import csv
import random
import sys
from pathlib import Path

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import factual_check as fc  # noqa: E402  (metrics/ is not a package)


def _write(path: Path, rows: list[dict], bom: bool = False) -> None:
    with path.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _setup(tmp_path: Path) -> Path:
    # Three submissions; K003 is coded E = 0 and must never be drawn.
    units = [("K001", "U1", "s2", "single_pass", "1"),
             ("K002", "U2", "s2", "multi_agent", "1"),
             ("K003", "U3", "s1", "single_pass", "0"),
             ("K004", "U4", "s1", "criterion_by_criterion", "1"),
             ("K005", "U5", "s3", "single_pass", "1")]
    _write(tmp_path / "control_key.csv",
           [{"control_id": c, "unit_id": u} for c, u, *_ in units])
    _write(tmp_path / "control_codes.csv",
           [{"control_id": c, "C": "1", "L": "n/a", "E": e, "S": "1", "W": "0",
             "I": "1", "note": ""} for c, _, _, _, e in units], bom=True)
    _write(tmp_path / "coding_key.csv",
           [{"unit_id": u, "architecture": a, "rag_enabled": "False", "essay_id": s}
            for _, u, s, a, _ in units])
    return tmp_path


def test_eligible_units_keep_only_e1_grouped_by_submission(tmp_path):
    groups = fc.eligible_units(_setup(tmp_path))
    assert groups == {"s1": ["K004"], "s2": ["K001", "K002"], "s3": ["K005"]}


def test_draw_takes_submissions_in_sorted_order_with_one_generator():
    groups = {"s2": ["K001", "K002"], "s1": ["K004"], "s3": ["K005"]}
    rng = random.Random(7)
    expected = [rng.choice(["K004"]), rng.choice(["K001", "K002"]),
                rng.choice(["K005"])]
    assert fc.draw(groups, seed=7) == expected


def test_claim_counts():
    claims = [{"control_id": "K001", "claim_type": "presence", "category": "present and accurate"},
              {"control_id": "K001", "claim_type": "absence", "category": "present and accurate"},
              {"control_id": "K004", "claim_type": "presence", "category": "present but inaccurate"}]
    counts = fc.claim_counts(claims)
    assert counts["category"]["present and accurate"] == 2
    assert counts["type_and_category"][("absence", "present and accurate")] == 1
    assert counts["per_unit"] == {"K001": 2, "K004": 1}


def test_main_fails_when_draw_differs_from_fixed_units(tmp_path, capsys):
    d = _setup(tmp_path)
    drawn = fc.draw(fc.eligible_units(d))
    _write(d / "factual_check.csv",
           [{"control_id": c, "claim_type": "presence", "category": "present and accurate"}
            for c in drawn])
    assert fc.main(str(d)) == 1  # the synthetic draw is not the fixed list
    assert "differs from the units fixed" in capsys.readouterr().out


def test_main_fails_on_unknown_category(tmp_path, monkeypatch, capsys):
    d = _setup(tmp_path)
    drawn = fc.draw(fc.eligible_units(d))
    monkeypatch.setattr(fc, "FIXED_DRAW", drawn)
    _write(d / "factual_check.csv",
           [{"control_id": c, "claim_type": "presence", "category": "correct"}
            for c in drawn])
    assert fc.main(str(d)) == 1
    assert "unknown categories" in capsys.readouterr().out


def test_main_passes_on_consistent_files(tmp_path, monkeypatch):
    d = _setup(tmp_path)
    drawn = fc.draw(fc.eligible_units(d))
    monkeypatch.setattr(fc, "FIXED_DRAW", drawn)
    _write(d / "factual_check.csv",
           [{"control_id": c, "claim_type": "presence", "category": "present and accurate"}
            for c in drawn])
    assert fc.main(str(d)) == 0
