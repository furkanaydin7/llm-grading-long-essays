"""Unit tests for the CVE-scoped search space (D6c). They need no corpus."""
from pathlib import Path

from grading_pipeline.rag.cve_filter import (
    cve_tag_for_file,
    extract_cve_ids,
    searchable_cves,
)

KB = {"CVE-2024-4577", "CVE-2023-4966", "CVE-2021-44228"}
TASK = "Choose two of: CVE-2024-4577, CVE-2023-4966, CVE-2021-44228."


def test_extraction_normalises_case_and_separators():
    text = "cve-2024-4577, CVE\u20112023\u20114966 and CVE 2021 44228"
    assert extract_cve_ids(text) == KB


def test_text_without_identifier_yields_empty_set():
    assert extract_cve_ids("Log4Shell and Citrix Bleed") == set()


def test_file_tag_covers_nvd_entry_and_advisory():
    assert cve_tag_for_file(Path("CVE-2024-4577.md")) == "CVE-2024-4577"
    assert cve_tag_for_file(Path("cve-2024-4577_vendor-advisory.md")) == "CVE-2024-4577"
    assert cve_tag_for_file(Path("owasp_a03_injection.md")) is None


def test_submission_naming_two_cves_is_restricted_to_them():
    cves, outcome = searchable_cves("We analyse CVE-2024-4577 and CVE-2023-4966.", TASK, KB)
    assert (cves, outcome) == ({"CVE-2024-4577", "CVE-2023-4966"}, "restricted")


def test_submission_naming_none_of_the_listed_cves_falls_back():
    cves, outcome = searchable_cves("We analyse the PHP flaw.", TASK, KB)
    assert (cves, outcome) == (KB, "fallback")


def test_lab_without_listed_cves_excludes_all_cve_chunks():
    cves, outcome = searchable_cves("Five vulnerabilities, none by CVE.", "No CVEs here.", KB)
    assert (cves, outcome) == (set(), "none")


def test_cve_outside_the_knowledge_base_is_ignored():
    cves, outcome = searchable_cves("Also CVE-2017-0144.", TASK, KB)
    assert outcome == "fallback"
