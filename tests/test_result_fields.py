"""Unit tests for metrics/result_fields.py (open item 285).

Synthetic result records; no result files of the main runs, no model calls.
"""
import json
import sys
from pathlib import Path

import pytest

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import result_fields as rf  # noqa: E402  (metrics/ is not a package)


def _call(agent=None, criterion="C01", attempt=1, failure=None, outside=False,
          client_retries=0):
    return {"agent": agent, "criterion_id": criterion, "attempt": attempt,
            "failure": failure, "text_outside_json": outside,
            "client_retries": client_retries}


def _joined(agents, score):
    return " | ".join(f"[agent {n}] r{n}" for n, s in agents if s == score)


def _multi_agent(essay, votes, condition="ma", rag=False, model="m", rep=1,
                 parse_ok=True, rationale=None, scores=None):
    """``votes`` maps a criterion to the scores of agents 1 to 3."""
    criterion_scores, agent_scores, calls = [], [], []
    for cid, agent_votes in votes.items():
        agents = list(enumerate(agent_votes, start=1))
        score = (scores or {}).get(cid, rf.majority_score(list(agent_votes)))
        text = (rationale or {}).get(cid, _joined(agents, score))
        criterion_scores.append({"criterion_id": cid, "score": score, "rationale": text})
        for n, s in agents:
            agent_scores.append({"agent": n, "criterion_id": cid, "score": s,
                                 "rationale": f"r{n}"})
            calls.append(_call(agent=n, criterion=cid))
    return {"condition_id": condition, "model": model, "architecture": "multi_agent",
            "rag_enabled": rag, "essay_id": essay, "repetition": rep,
            "parse_ok": parse_ok, "criterion_scores": criterion_scores if parse_ok else [],
            "agent_scores": agent_scores, "calls": calls}


def test_majority_score_uses_the_median_on_a_three_way_split():
    assert rf.majority_score([2, 2, 3]) == 2
    assert rf.majority_score([3, 3, 3]) == 3
    assert rf.majority_score([1, 4, 2]) == 2


def test_agent_unanimity_counts_only_valid_baseline_results_in_set_a():
    records = [
        _multi_agent("e1", {"C01": (2, 2, 2), "C02": (1, 2, 2)}),
        _multi_agent("e1", {"C01": (0, 1, 2), "C02": (3, 3, 3)}, rep=2),
        _multi_agent("e2", {"C01": (0, 1, 2)}),                       # not in Set A
        _multi_agent("e1", {"C01": (0, 1, 2)}, condition="ma_rag", rag=True),
        _multi_agent("e1", {"C01": (0, 1, 2)}, rep=3, parse_ok=False),
    ]
    out = rf.agent_unanimity(records, {"m": {"e1"}}).set_index("model").loc["m"]
    assert out["n_results"] == 2
    assert out["n_criterion_scores"] == 4
    assert out["n_not_unanimous"] == 2
    assert out["share_not_unanimous"] == pytest.approx(0.5)


def test_agent_unanimity_rejects_a_valid_result_with_a_missing_agent_score():
    record = _multi_agent("e1", {"C01": (2, 2, 2)})
    record["agent_scores"].pop()
    with pytest.raises(ValueError, match="agent scores"):
        rf.agent_unanimity([record], {"m": {"e1"}})


def test_d3_pair_check_accepts_pairs_built_by_the_rule():
    records = [_multi_agent("e1", {"C01": (2, 2, 3), "C02": (1, 4, 2), "C03": (5, 5, 5)}),
               _multi_agent("e1", {"C01": (2.0, 2.0, 3.0)}, condition="ma_rag", rag=True)]
    out = rf.d3_pair_check(records).set_index("condition_id")
    assert out.loc["ma", "n_pairs"] == 3
    assert out.loc["ma", "n_pairs_consistent"] == 3
    assert out.loc["ma_rag", "n_pairs_consistent"] == 1
    assert out[["n_score_mismatch", "n_rationale_mismatch",
                "n_agent_count_mismatch"]].to_numpy().sum() == 0


def test_d3_pair_check_flags_a_rationale_that_joins_all_agents_and_a_wrong_score():
    all_joined = "[agent 1] r1 | [agent 2] r2 | [agent 3] r3"
    records = [
        _multi_agent("e1", {"C01": (2, 2, 3)}, rationale={"C01": all_joined}),
        _multi_agent("e2", {"C01": (2, 2, 3)}, scores={"C01": 3}),
        _multi_agent("e3", {"C01": (2, 2, 3)}, parse_ok=False),       # not checked
    ]
    out = rf.d3_pair_check(records).iloc[0]
    assert out["n_results"] == 2 and out["n_pairs"] == 2
    assert out["n_rationale_mismatch"] == 1
    assert out["n_score_mismatch"] == 1
    assert out["n_pairs_consistent"] == 0


def _single(essay, calls, parse_ok=True, condition="sp"):
    return {"condition_id": condition, "model": "m", "architecture": "single_pass",
            "rag_enabled": False, "essay_id": essay, "repetition": 1,
            "parse_ok": parse_ok, "criterion_scores": [], "calls": calls}


def _call_records():
    return [
        _single("e1", [_call(criterion=None, outside=True, client_retries=1)]),
        _single("e2", [_call(criterion=None, failure="non_integer_score"),
                       _call(criterion=None, attempt=2)]),
        _single("e3", [_call(criterion=None, failure="truncated", outside=None),
                       _call(criterion=None, attempt=2, failure="non_integer_score")],
                parse_ok=False),
    ]


def test_attempt_failures_counts_calls_by_attempt_and_outcome():
    out = rf.attempt_failures(_call_records())
    assert len(out) == 2 * (1 + len(rf.FAILURE_REASONS))
    n = out.set_index(["attempt", "outcome"])["n_calls"]
    assert n[(1, "valid")] == 1
    assert n[(1, "non_integer_score")] == 1
    assert n[(1, "truncated")] == 1
    assert n[(2, "valid")] == 1
    assert n[(2, "non_integer_score")] == 1
    assert n.sum() == 5


def test_attempt_failures_rejects_an_unknown_category():
    with pytest.raises(ValueError, match="unknown failure"):
        rf.attempt_failures([_single("e1", [_call(failure="other")])])


def test_call_summary_counts_retries_text_outside_client_retries_and_aborts():
    aborts = [{"condition_id": "sp", "essay_id": "e9", "repetition": 1}]
    out = rf.call_summary(_call_records(), aborts, True).set_index("condition_id").loc["sp"]
    assert out["n_results"] == 3 and out["n_failed_results"] == 1
    assert out["n_calls"] == 5 and out["n_first_attempts"] == 3
    assert out["n_first_failed"] == 2
    assert out["n_retry_valid"] == 1 and out["n_retry_failed"] == 1
    assert out["n_first_failed_without_retry"] == 0
    assert out["n_text_outside_known"] == 4 and out["n_text_outside"] == 1
    assert out["share_text_outside"] == pytest.approx(0.25)
    assert out["n_calls_with_client_retries"] == 1
    assert out["n_aborted_tasks"] == 1
    assert bool(out["aborts_file_present"]) is True


def test_call_summary_pairs_retries_by_agent_and_criterion():
    record = _multi_agent("e1", {"C01": (2, 2, 2)})
    record["calls"] = [
        _call(agent=1, failure="not_parsable"), _call(agent=1, attempt=2),
        _call(agent=2), _call(agent=3, failure="truncated"),
    ]
    out = rf.call_summary([record], [], False).iloc[0]
    assert out["n_first_attempts"] == 3
    assert out["n_retry_valid"] == 1
    assert out["n_first_failed_without_retry"] == 1
    assert out["n_aborted_tasks"] == 0
    assert bool(out["aborts_file_present"]) is False


def test_loading_reads_result_files_and_the_abort_file(tmp_path):
    cond = tmp_path / "sp"
    cond.mkdir()
    (cond / "e1__rep01.json").write_text(json.dumps(_call_records()[0]), encoding="utf-8")
    (tmp_path / "log.json").write_text("{}", encoding="utf-8")
    assert len(rf.load_records(str(tmp_path))) == 1
    assert rf.load_aborts(str(tmp_path)) == ([], False)
    (tmp_path / rf.ABORTS_FILE).write_text(
        json.dumps({"condition_id": "sp", "essay_id": "e1", "repetition": 1}) + "\n",
        encoding="utf-8")
    aborts, present = rf.load_aborts(str(tmp_path))
    assert present and len(aborts) == 1


def test_loading_rejects_a_result_without_a_call_log(tmp_path):
    record = _call_records()[0]
    record["calls"] = None
    (tmp_path / "e1__rep01.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="no call log"):
        rf.load_records(str(tmp_path))


def test_call_summary_counts_repaired_calls_and_results():
    first = _single("e1", [_call(criterion=None), _call(criterion=None, attempt=2)])
    first["calls"][1]["json_repaired"] = True
    first["usage"] = {"n_json_repaired": 1}
    second = _single("e2", [_call(criterion=None)])
    second["calls"][0]["json_repaired"] = True
    second["usage"] = {"n_json_repaired": 1}
    third = _single("e3", [_call(criterion=None)])
    out = rf.call_summary([first, second, third], [], False).iloc[0]
    assert out["n_json_repaired_calls"] == 2
    assert out["n_results_with_repair"] == 2
    assert out["n_json_repaired_usage"] == 2
