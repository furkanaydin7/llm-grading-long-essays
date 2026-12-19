"""Unit tests for the retrieval search space (open items 55, 64, 68, 83; P7).

They need neither the corpus nor an embedding model: the index and selection
logic of rag/retriever.py is tested through its plain functions, and the
grader is given a fake retriever.
"""
from pathlib import Path

import pytest

from grading_pipeline.architectures.base import GradingArchitecture
from grading_pipeline.rag.retriever import (
    SOURCE_TYPES,
    Chunk,
    Retriever,
    is_reference_file,
    load_reference_chunks,
    searchable_indices,
    source_type_for_file,
    split_parts,
    top_k_indices,
)
from grading_pipeline.schemas import Rubric, RubricCriterion


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# -- open item 68: only reference files are indexed ---------------------------

def test_sources_md_and_source_dir_are_not_indexed(tmp_path):
    _write(tmp_path / "SOURCES.md", "provenance record")
    _write(tmp_path / "_source" / "raw.md", "raw download")
    _write(tmp_path / "owasp_A01.md", "broken access control")
    files = sorted(p.name for p in tmp_path.rglob("*") if p.is_file()
                   and is_reference_file(p, tmp_path))
    assert files == ["owasp_A01.md"]
    chunks = load_reference_chunks(tmp_path, size=800, overlap=100)
    assert {c.source for c in chunks} == {"owasp_A01.md"}


def test_chunks_inherit_cve_tag_from_file_name(tmp_path):
    _write(tmp_path / "CVE-2024-4577_vendor-advisory.md", "php cgi argument injection")
    _write(tmp_path / "CWE-78.md", "os command injection")
    tags = {c.source: c.cve_tag for c in load_reference_chunks(tmp_path, 800, 100)}
    assert tags == {"CVE-2024-4577_vendor-advisory.md": "CVE-2024-4577", "CWE-78.md": None}


# -- open item 64 (D6c): no chunk of a CVE the submission does not name ---------

CHUNKS = [
    Chunk("cve a", "CVE-2024-0001.md", "CVE-2024-0001"),
    Chunk("cve b", "CVE-2024-0002.md", "CVE-2024-0002"),
    Chunk("cve c", "CVE-2024-0003.md", "CVE-2024-0003"),
    Chunk("owasp", "owasp_A03.md", None),
]


def test_submission_naming_two_cves_gets_no_chunk_of_a_third():
    # The third CVE is the most similar chunk, so only the restriction keeps it out.
    sims = [0.5, 0.4, 0.99, 0.1]
    allowed = searchable_indices(CHUNKS, {"CVE-2024-0001", "CVE-2024-0002"})
    picked = top_k_indices(sims, allowed, k=5)
    assert 2 not in picked
    assert picked == [0, 1, 3]


def test_no_restriction_searches_everything_and_empty_set_keeps_untagged():
    assert searchable_indices(CHUNKS, None) == [0, 1, 2, 3]
    assert searchable_indices(CHUNKS, set()) == [3]


# -- open item 55 (D6b): a non-relevant criterion receives no reference block ---

class _FakeRetriever(Retriever):
    def __init__(self):
        self.chunks = list(CHUNKS)
        self.calls = []

    def retrieve(self, query, allowed_cves=None, source_types=None):
        self.calls.append(allowed_cves)
        return ["REFERENCE CHUNK"]


class _Grader(GradingArchitecture):
    def grade(self, essay_id, essay_text, lab_description):  # not used here
        raise NotImplementedError


def _rubric():
    return Rubric(
        rubric_id="26FS_grc",
        title="t",
        criteria=[
            RubricCriterion(criterion_id="C03", name="best practice", description="d", max_points=8),
            RubricCriterion(criterion_id="C07", name="communication", description="d", max_points=3),
        ],
    )


def test_non_relevant_criterion_receives_no_reference_block():
    retriever = _FakeRetriever()
    grader = _Grader(adapter=None, rubric=_rubric(), retriever=retriever)
    grader.set_rag_relevant({"C03"})
    relevant, structural = grader.rubric.criteria
    assert "REFERENCE CHUNK" in grader._criterion_context(relevant)
    assert grader._criterion_context(structural) == ""
    assert len(retriever.calls) == 1  # no retrieval for C07 at all


def test_cve_scope_is_passed_to_the_retriever():
    retriever = _FakeRetriever()
    grader = _Grader(adapter=None, rubric=_rubric(), retriever=retriever)
    grader.set_rag_relevant({"C03"})
    grader.set_cve_scope({"CVE-2024-0001"})
    grader._rubric_context()
    assert retriever.calls == [{"CVE-2024-0001"}]


# -- open item 83 (D6d): the search is restricted to the criterion's source types

KB_FILES = {
    "nist_csf_2.0.md": "nist_csf",
    "nfadp.md": "nfadp",
    "ncsc_healthcare_2022.md": "ncsc",
    "owasp_A06_2021-Vulnerable_and_Outdated_Components.md": "owasp",
    "CWE-89.md": "cwe",
    "CVE-2024-4577.md": "nvd",
    "CVE-2024-4577_vendor-advisory.md": "advisory",
}


def test_every_knowledge_base_file_name_maps_to_its_source_type():
    for name, expected in KB_FILES.items():
        assert source_type_for_file(name) == expected
    assert set(KB_FILES.values()) | {"nist_csf_tiers"} == set(SOURCE_TYPES)
    assert source_type_for_file("notes.md") is None


# -- P7, round 2: the CSF 2.0 text is split into Core and Tiers before chunking

CSF_TEXT = (
    "Appendix A. CSF Core\n"
    "   o  PR.IR-04: Adequate resource capacity to ensure availability is maintained\n"
    "   o  RC.CO-04: Public updates on incident recovery are shared\n"
    "Appendix B. CSF Tiers\n"
    "Table 2 contains a notional illustration of the CSF Tiers.\n"
)


def test_csf_text_is_split_at_appendix_b():
    (core, core_type), (tiers, tiers_type) = split_parts("nist_csf_2.0.md", CSF_TEXT)
    assert core_type is None and tiers_type == "nist_csf_tiers"
    assert "RC.CO-04" in core and "Tiers" not in core.replace("CSF Core", "")
    assert tiers.startswith("Appendix B. CSF Tiers")
    assert core + tiers == CSF_TEXT


def test_other_files_are_not_split():
    assert split_parts("nfadp.md", "Art. 8 Data security") == [("Art. 8 Data security", None)]


def test_missing_split_heading_is_an_error():
    with pytest.raises(ValueError):
        split_parts("nist_csf_2.0.md", "Appendix A. CSF Core\nno tiers here\n")


def test_core_and_tiers_chunks_carry_separate_types(tmp_path):
    (tmp_path / "nist_csf_2.0.md").write_text(CSF_TEXT, encoding="utf-8")
    chunks = load_reference_chunks(tmp_path, 60, 20)
    types = {c.source_type for c in chunks}
    assert types == {"nist_csf", "nist_csf_tiers"}
    for c in chunks:  # no chunk spans the end of the Core and the start of the Tiers
        assert not ("RC.CO-04" in c.text and "Tiers" in c.text.replace("CSF Core", ""))
    core = searchable_indices(chunks, None, {"nist_csf"})
    tiers = searchable_indices(chunks, None, {"nist_csf_tiers"})
    assert core and tiers and not set(core) & set(tiers)
    assert all("Appendix B" not in chunks[i].text for i in core)


TYPED_CHUNKS = [
    Chunk("a", "owasp_A03_2021-Injection.md", None),
    Chunk("b", "CWE-89.md", None),
    Chunk("c", "CVE-2024-0001.md", "CVE-2024-0001"),
    Chunk("d", "CVE-2024-0001_vendor-advisory.md", "CVE-2024-0001"),
    Chunk("e", "CVE-2024-0002.md", "CVE-2024-0002"),
]


def test_source_types_restrict_the_search_space():
    assert searchable_indices(TYPED_CHUNKS, None, {"nvd"}) == [2, 4]
    assert searchable_indices(TYPED_CHUNKS, None, {"owasp", "cwe"}) == [0, 1]
    assert searchable_indices(TYPED_CHUNKS, None, None) == [0, 1, 2, 3, 4]


def test_source_types_and_cve_scope_apply_together():
    assert searchable_indices(TYPED_CHUNKS, {"CVE-2024-0001"}, {"nvd", "advisory"}) == [2, 3]


class _TypedFakeRetriever(_FakeRetriever):
    def retrieve(self, query, allowed_cves=None, source_types=None):
        self.calls.append(source_types)
        return ["REFERENCE CHUNK"]


def test_source_types_of_the_criterion_are_passed_to_the_retriever():
    retriever = _TypedFakeRetriever()
    grader = _Grader(adapter=None, rubric=_rubric(), retriever=retriever)
    grader.set_rag_relevant({"C03"})
    grader.set_source_types({"C03": {"nfadp"}})
    relevant, _ = grader.rubric.criteria
    grader._criterion_context(relevant)
    grader._rubric_context()
    assert retriever.calls == [{"nfadp"}, {"nfadp"}]
