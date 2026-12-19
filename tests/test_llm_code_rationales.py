"""Unit tests for scripts/llm_code_rationales.py (decision log 2026-11-18).

A fake client replaces the model; no network calls.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import llm_code_rationales as lc  # noqa: E402

ROOT = Path(__file__).parents[1]


class FakeClient:
    """Returns the queued texts in order, then the last one again."""

    def __init__(self, texts):
        self.texts, self.calls = list(texts), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(
            model="zai-org/GLM-5.2",
            choices=[SimpleNamespace(message=SimpleNamespace(content=text),
                                     finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


GOOD = json.dumps({"C": 1, "L": "n/a", "E": 0, "S": 1, "W": 0, "I": 1})
GOOD_L = json.dumps({"C": 1, "L": 0, "E": 0, "S": 1, "W": 0, "I": 1})


def _row(levels=""):
    return pd.Series({"unit_id": "U0001", "term": "26FS", "lab_label": "GRC",
                      "criterion_id": "C01", "criterion_name": "Risks",
                      "criterion_description": "Names three risks.",
                      "level_descriptors": levels, "max_points": "2", "score": "1",
                      "rationale": "Two risks are named."})


def test_system_prompt_holds_sections_3_and_4_of_the_scheme_verbatim():
    system = lc.system_prompt(ROOT / "docs" / "rationale_coding_scheme.md")
    assert "## 3. Codes" in system and "## 4. Anchor examples" in system
    assert "## 5. Sample" not in system and "### I — Independence" in system


def test_user_prompt_holds_no_condition():
    text = lc.user_prompt(_row())
    for word in ("single", "criterion_by", "multi", "rag", "Qwen", "repetition"):
        assert word.lower() not in text.lower()
    assert "Level descriptors:\nnone" in text


@pytest.mark.parametrize("text,applicable,ok", [
    (GOOD, False, True),
    ("```json\n" + GOOD + "\n```", False, True),
    ("Here: " + GOOD, False, False),
    (GOOD, True, False),                                     # L must be 0 or 1 here
    (GOOD_L, False, False),                                  # L must be n/a here
    (json.dumps({"C": 1, "L": "n/a", "E": 0, "S": 1, "W": 0}), False, False),
    (json.dumps({"C": 2, "L": "n/a", "E": 0, "S": 1, "W": 0, "I": 1}), False, False),
    (json.dumps({"C": True, "L": "n/a", "E": 0, "S": 1, "W": 0, "I": 1}), False, False),
])
def test_parse_accepts_only_a_complete_object(text, applicable, ok):
    codes, failure = lc.parse(text, applicable)
    assert (codes is not None) == ok and (failure == "") == ok


def test_an_invalid_response_is_sent_once_more_unchanged():
    client = FakeClient(["not json", GOOD])
    result, logs = lc.code_unit(client, "system", _row(), "abc")
    assert result["valid"] and result["attempts"] == 2 and result["E"] == 0
    assert client.calls[0] == client.calls[1]
    assert [log["valid"] for log in logs] == [False, True]
    assert client.calls[0]["temperature"] == 0.0
    assert client.calls[0]["extra_body"] == {"top_k": 0, "reasoning_effort": "none"}


def test_two_failures_leave_the_unit_without_codes():
    client = FakeClient([RuntimeError("down"), "nope"])
    result, logs = lc.code_unit(client, "system", _row(), "abc")
    assert not result["valid"] and result["C"] == "" and len(logs) == 2
    assert logs[0]["failure"].startswith("request failed")


def test_run_writes_codes_and_calls_and_never_overwrites(tmp_path):
    sheet = pd.DataFrame([_row(), _row("2: three\n0: fewer").replace({"U0001": "U0002"})])
    sheet.to_excel(tmp_path / lc.SHEET, index=False)
    client = FakeClient([GOOD])        # U0002 needs L in {0, 1}, so it fails twice
    codes = lc.run(tmp_path, client, ROOT / "docs" / "rationale_coding_scheme.md",
                   concurrency=1)
    assert list(codes["valid"]) == [True, False]
    calls = (tmp_path / lc.CALLS).read_text().splitlines()
    assert len(calls) == 3 and "Two risks" not in "".join(calls)
    with pytest.raises(FileExistsError):
        lc.run(tmp_path, client, ROOT / "docs" / "rationale_coding_scheme.md")


def test_the_second_run_writes_its_own_files(tmp_path):
    pd.DataFrame([_row()]).to_excel(tmp_path / lc.SHEET, index=False)
    scheme = ROOT / "docs" / "rationale_coding_scheme.md"
    lc.run(tmp_path, FakeClient([GOOD]), scheme, concurrency=1)
    lc.run(tmp_path, FakeClient([GOOD]), scheme, concurrency=1, run_number=2)
    assert (tmp_path / "llm_codes_run2.csv").exists()
    line = json.loads((tmp_path / "llm_coding_calls_run2.jsonl").read_text().splitlines()[0])
    assert line["run"] == 2
    with pytest.raises(ValueError):
        lc.output_names(3)
