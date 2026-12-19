"""Unit tests for the knowledge-base text conversion. They need no PDF."""
import pytest

from grading_pipeline.rag.kb_text import extract_between, rejoin_hyphenated, strip_recurring_lines

FOOTER = "NCSC/GovCERT.ch Page {} of 4 28. July 2022"


def _pages():
    return [
        f"Running header\nIntro {i}\nbody\nMeasure {i}\nArt. 7\na.\nbody\nend {i}\n{FOOTER.format(i)}"
        for i in range(1, 5)
    ]


def test_running_footer_with_page_number_is_removed():
    cleaned, removed = strip_recurring_lines(_pages())
    assert all("GovCERT.ch" not in p for p in cleaned)
    assert any("GovCERT.ch" in r for r in removed)


def test_running_header_is_removed():
    cleaned, _ = strip_recurring_lines(_pages())
    assert all("Running header" not in p for p in cleaned)


def test_numbered_lines_in_the_body_survive():
    cleaned, _ = strip_recurring_lines(_pages())
    assert all("Art. 7" in p and "a." in p for p in cleaned)
    assert "Measure 1" in cleaned[0] and "Measure 4" in cleaned[3]


def test_documents_under_three_pages_are_unchanged():
    pages = ["Header\nText one", "Header\nText two"]
    assert strip_recurring_lines(pages) == (pages, [])


# -- open item 77: words divided at a line break are rejoined

def test_divided_word_is_joined_without_hyphen_when_the_word_occurs_elsewhere():
    text = "This translation is pro-\n  vided for information. It is provided as is."
    joined, kept = rejoin_hyphenated(text)
    assert joined.startswith("This translation is provided for information.")
    assert kept == []


def test_compound_keeps_its_hyphen_when_both_parts_are_words():
    text = "the mission of the unit is critical; continuity of mission-\ncritical operations"
    joined, kept = rejoin_hyphenated(text)
    assert "mission-critical operations" in joined
    assert kept == ["mission-critical"]


def test_break_inside_a_hyphenated_chain_keeps_its_hyphen():
    joined, kept = rejoin_hyphenated("a one-size-fits-\nall approach")
    assert joined == "a one-size-fits-all approach" and kept == ["fits-all"]


def test_syllable_break_loses_its_hyphen_when_a_part_is_no_word():
    text = "continuous moni-\ntoring of the systems"
    joined, kept = rejoin_hyphenated(text)
    assert "continuous monitoring of the systems" in joined
    assert kept == []


def test_upper_case_continuation_and_identifiers_are_untouched():
    text = "see RC.RP-\n06 and the Act-\nArticle"
    assert rejoin_hyphenated(text) == (text, [])


# -- open item 92: only the named part of a source is indexed

DOC = "\n".join([
    "Contents", "Appendix A. CSF Core ........ 15", "Appendix C. Glossary ..... 26",
    "1. Introduction", "intro text",
    "Appendix A. CSF Core", "GOVERN (GV)", "Appendix B. CSF Tiers", "Tier 1",
    "Appendix C. Glossary", "Current Profile",
])


def test_only_the_named_part_is_kept_and_contents_entries_are_ignored():
    part = extract_between(DOC, "Appendix A. CSF Core", "Appendix C. Glossary")
    assert part.splitlines() == ["Appendix A. CSF Core", "GOVERN (GV)",
                                 "Appendix B. CSF Tiers", "Tier 1"]


def test_missing_heading_is_an_error():
    with pytest.raises(ValueError):
        extract_between(DOC, "Appendix A. CSF Core", "Appendix D. Index")
