"""Unit tests for metrics/repair_check.py (open item 198).

Synthetic result records only; no result files of the runs, no model calls."""
import sys
from pathlib import Path

METRICS = Path(__file__).parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import repair_check as rc  # noqa: E402  (metrics/ is not a package)

SP_RAW = ('{"criterion_scores": [{"criterion_id": "C01", "score": 3, "rationale": '
          '"Names the \\"risk\\" and\\n  its owner."}, {"criterion_id": "C02", "score": 1, '
          '"rationale": "It\\\'s brief."}]}')
SP_STORED = [{"criterion_id": "C01", "score": 3, "rationale": 'Names the "risk" and its owner.'},
             {"criterion_id": "C02", "score": 1, "rationale": "It's brief."}]


def _v2(arch, raws, calls, scores=(), agent_scores=None):
    return {"condition_id": arch, "architecture": arch, "essay_id": "e1", "repetition": 2,
            "repaired_responses": raws, "calls": calls, "criterion_scores": list(scores),
            "agent_scores": agent_scores}


def test_normalise_resolves_escapes_and_whitespace():
    assert rc.normalise('a\\"b\\n\\t c\\u00e9 \\\'d\\\'') == "a\"b cé 'd'"


def test_single_pass_unchanged():
    record = _v2("single_pass", [SP_RAW], [{"json_repaired": True}], SP_STORED)
    counts, flagged = rc.check([record])
    assert counts.iloc[0][["n_compared", "n_unchanged", "n_changed"]].tolist() == [1, 1, 0]
    assert flagged.empty


def test_single_pass_score_and_rationale_changes_are_flagged():
    stored = [dict(SP_STORED[0], score=2), SP_STORED[1]]
    assert rc.compare(SP_RAW, stored, single=False) == "score_differs"
    stored = [SP_STORED[0], dict(SP_STORED[1], rationale="Different text.")]
    assert rc.compare(SP_RAW, stored, single=False) == "rationale_not_found"


def test_criterion_by_criterion_uses_the_criterion_of_the_call():
    raw = '{"score": 2, "rationale": "Short \\"quote\\"."}'
    scores = [{"criterion_id": "C01", "score": 0, "rationale": "x"},
              {"criterion_id": "C02", "score": 2, "rationale": 'Short "quote".'}]
    calls = [{"criterion_id": "C01"}, {"criterion_id": "C02", "json_repaired": True}]
    counts, _ = rc.check([_v2("criterion_by_criterion", [raw], calls, scores)])
    assert counts.iloc[0]["n_unchanged"] == 1


def test_multi_agent_uses_the_agent_scores():
    raw = '{"criterion_id": "C01", "score": 1, "rationale": "Agent two."}'
    agents = [{"agent": 1, "criterion_id": "C01", "score": 2, "rationale": "Agent one."},
              {"agent": 2, "criterion_id": "C01", "score": 1, "rationale": "Agent two."}]
    calls = [{"agent": 2, "criterion_id": "C01", "json_repaired": True}]
    record = _v2("multi_agent", [raw], calls, [{"criterion_id": "C01", "score": 2,
                                                "rationale": "[agent 1] Agent one."}], agents)
    counts, _ = rc.check([record])
    assert counts.iloc[0]["n_unchanged"] == 1


def test_failed_call_is_not_compared_and_mismatch_is_not_assignable():
    calls = [{"json_repaired": True, "failure": "out_of_range"}]
    counts, _ = rc.check([_v2("single_pass", [SP_RAW], calls, SP_STORED)])
    assert counts.iloc[0][["n_repaired", "n_compared", "n_not_assignable"]].tolist() == [1, 0, 0]
    counts, flagged = rc.check([_v2("single_pass", [SP_RAW, SP_RAW],
                                    [{"json_repaired": True}], SP_STORED)])
    assert counts.iloc[0]["n_not_assignable"] == 2
    assert set(flagged["reason"]) == {"not_assignable"}


def test_first_run_records_without_calls():
    record = {"condition_id": "c", "architecture": "criterion_by_criterion", "essay_id": "e1",
              "repetition": 1, "repaired_responses": [
                  '{"criterion_id": "C02", "score": 2, "rationale": "Ok."}'],
              "criterion_scores": [{"criterion_id": "C02", "score": 2, "rationale": "Ok."}]}
    multi = dict(record, condition_id="m", architecture="multi_agent")
    counts, flagged = rc.check([record, multi])
    by = counts.set_index("condition_id")
    assert by.loc["c", "n_unchanged"] == 1 and by.loc["m", "n_not_assignable"] == 1
    assert flagged.iloc[0][["essay_id", "reason"]].tolist() == ["e1", "not_assignable"]


def test_flagged_list_holds_no_text():
    stored = [SP_STORED[0], dict(SP_STORED[1], rationale="Different text.")]
    _, flagged = rc.check([_v2("single_pass", [SP_RAW], [{"json_repaired": True}], stored)])
    assert list(flagged.columns) == ["condition_id", "essay_id", "repetition", "agent",
                                     "criterion_id", "reason"]
