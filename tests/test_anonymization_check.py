"""Tests for the anonymisation pre-flight (open item 146). No real corpus data."""
import pytest

from grading_pipeline.corpus.anonymization_check import main, scan_file


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_empty_scan_fails_with_distinct_exit_code(tmp_path):
    assert main(str(tmp_path)) == 2


def test_txt_files_are_not_scanned(tmp_path):
    _write(tmp_path / "essay.txt", "contact: someone@example.org")
    assert main(str(tmp_path)) == 2


def test_clean_submission_passes(tmp_path):
    _write(tmp_path / "25FS" / "06-grc" / "S-001" / "submission.md",
           "The organisation applies the NIST CSF Govern function.")
    assert main(str(tmp_path)) == 0


def test_submission_with_email_is_flagged(tmp_path):
    _write(tmp_path / "25FS" / "06-grc" / "S-002" / "submission.md",
           "Questions to someone@example.org")
    assert main(str(tmp_path)) == 1


# -- open item 147: name labels in Markdown emphasis --------------------------

@pytest.mark.parametrize("text", [
    "**Author:** Jane Example",
    "**Name**: Jane Example",
    "__Student__: Jane Example",
    "Author: Jane Example",
])
def test_name_label_is_flagged_with_its_value(tmp_path, text):
    path = tmp_path / "submission.md"
    _write(path, f"Lab report\n\n{text}\n")
    snippets = [s for label, s in scan_file(path) if label == "name_declaration"]
    assert len(snippets) == 1 and snippets[0].endswith("Jane")


def test_identifier_ending_in_name_is_not_flagged(tmp_path):
    path = tmp_path / "submission.md"
    _write(path, "services:\n  web:\n    container_name: web01\n")
    assert [l for l, _ in scan_file(path) if l == "name_declaration"] == []
