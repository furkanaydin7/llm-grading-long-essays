"""Unit tests for the prompt-input cleaning in the corpus loader.

They need no corpus and run everywhere: control characters are removed,
ligature characters become the letters they stand for, and nothing else
about the text changes.
"""
from grading_pipeline.corpus.loader import REDACTED_NUMBER, _redact, _sanitise


def test_control_characters_are_removed_newlines_and_tabs_kept():
    assert _sanitise("page one\x0cpage two\n\tindented") == "page onepage two\n\tindented"


def test_ligature_characters_become_letters():
    text = "\ufb01rmware, a\ufb00ected, \ufb02aws, e\ufb03cient, ba\ufb04e"
    assert _sanitise(text) == "firmware, affected, flaws, efficient, baffle"


def test_all_seven_ligature_characters_are_covered():
    cleaned = _sanitise("".join(chr(c) for c in range(0xFB00, 0xFB07)))
    assert not any(0xFB00 <= ord(ch) <= 0xFB06 for ch in cleaned)


def test_ordinary_text_is_unchanged():
    text = "Traffic was affected by the firewall; o icer stays as it is.\n\nÄrger über Maßnahmen: 100 %."
    assert _sanitise(text) == text

def test_matriculation_number_is_redacted():
    # Invented number; the real one never enters a versioned file.
    assert _redact("Matrikel 12-345-678, Lab 2") == f"Matrikel {REDACTED_NUMBER}, Lab 2"


def test_similar_identifiers_are_not_redacted():
    text = "CVE-2026-12345, 2026-10-17, v1.2.3, port 8080, 192.168.1.10, 123-456-789"
    assert _redact(text) == text


def test_redaction_keeps_the_word_count():
    text = "submitted by 12-345-678 on time"
    assert len(_redact(text).split()) == len(text.split())
