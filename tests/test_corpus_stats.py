"""Tests for the task-description check in scripts/corpus_stats.py (open item 122)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "corpus_stats", Path(__file__).resolve().parents[1] / "scripts" / "corpus_stats.py"
)
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


def test_grade_value_in_heading_counts():
    assert cs._states_grades("## Part A: Assigned CVE Incident Assessment (2 CVEs) (up to 5.0)\ntext")
    assert cs._states_grades("intro\n### Part 1: Access Control Matrix (4.0 max)\n")


def test_grade_word_without_value_does_not_count():
    assert not cs._states_grades("### Part 2: Basic LDAP Structure (Optional, for Higher Grade)")


def test_value_outside_a_heading_does_not_count():
    assert not cs._states_grades("3. **Format**: PDF/DOCX document with 1.5 line spacing, 12pt font")


def test_section_number_in_heading_does_not_count():
    assert not cs._states_grades("### 2.1 Part A: Technical Risk Analysis (Required)")
    assert not cs._states_grades("### 4.2 Part B (Optional): Technical Remediation Plan")
