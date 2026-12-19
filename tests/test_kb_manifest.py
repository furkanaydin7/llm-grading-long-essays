"""Unit tests for K5 (decision log 2026-11-12): manifest of a knowledge base,
chunk positions and the record of retrieved chunks. No embedding model is
loaded."""
import hashlib
import importlib.util
from pathlib import Path

import pytest

from grading_pipeline.architectures.criterion_by_criterion import (
    CriterionByCriterionGrader,
)
from grading_pipeline.architectures.single_pass import SinglePassGrader
from grading_pipeline.rag import retriever as rt
from grading_pipeline.rag.retriever import Chunk, Retriever
from grading_pipeline.schemas import ModelConfig, Rubric, RubricCriterion
from grading_pipeline.adapters.base import ModelAdapter


def _kb(tmp_path):
    base = tmp_path / "grc"
    (base / "_source").mkdir(parents=True)
    (base / "SOURCES.md").write_text("sources")
    (base / "_source" / "raw.md").write_text("raw download")
    (base / "b.md").write_text("bbbb " * 50)
    (base / "a.md").write_text("aaaa " * 50)
    return base


def test_manifest_lists_exactly_the_reference_files(tmp_path):
    base = _kb(tmp_path)
    text = rt.manifest_text(base)
    lines = text.splitlines()
    assert [line.split("  ")[1] for line in lines] == ["a.md", "b.md"]
    digest = hashlib.sha256((base / "a.md").read_bytes()).hexdigest()
    assert lines[0] == f"{digest}  a.md"


def test_check_manifest_returns_its_hash_and_detects_changes(tmp_path):
    base = _kb(tmp_path)
    with pytest.raises(ValueError, match="MANIFEST"):
        rt.check_manifest(base)
    (base / rt.MANIFEST_NAME).write_text(rt.manifest_text(base))
    expected = hashlib.sha256((base / rt.MANIFEST_NAME).read_bytes()).hexdigest()
    assert rt.check_manifest(base) == expected
    (base / "a.md").write_text("changed")
    with pytest.raises(ValueError, match="a.md"):
        rt.check_manifest(base)


def test_script_writes_and_checks(tmp_path):
    root = tmp_path
    _kb(root)
    spec = importlib.util.spec_from_file_location(
        "kb_manifest", Path(__file__).parents[1] / "scripts" / "kb_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--root", str(root), "--check"]) == 1
    assert mod.main(["--root", str(root)]) == 0
    assert mod.main(["--root", str(root), "--check"]) == 0


def test_chunk_positions_count_per_file(tmp_path):
    base = _kb(tmp_path)
    chunks = rt.load_reference_chunks(base, 100, 20)
    for source in ("a.md", "b.md"):
        positions = [c.position for c in chunks if c.source == source]
        assert positions == list(range(len(positions)))
    assert Chunk("x", "a.md", None, None, 0) == Chunk("x", "a.md", None, None, 5)


def test_embedding_revision_is_the_snapshot_name(monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, name: f"/c/models--x/snapshots/abc123/{name}")
    assert rt.embedding_revision("sentence-transformers/all-MiniLM-L6-v2") == "abc123"
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, name: None)
    assert rt.embedding_revision("x") is None


class _ChunkRetriever(Retriever):
    """Returns two fixed chunks for every query."""

    def __init__(self):
        self.chunks = [Chunk("first reference", "nfadp.md", None, None, 3),
                       Chunk("second reference", "ncsc.md", None, None, 0)]

    def retrieve_chunks(self, query, allowed_cves=None, source_types=None):
        return list(self.chunks)

    def retrieve(self, query, allowed_cves=None, source_types=None):
        return [c.text for c in self.chunks]


class _NoCall(ModelAdapter):
    def complete(self, system_prompt, user_prompt):
        raise AssertionError("not called")


def _rubric():
    return Rubric(rubric_id="26FS_grc", title="t", criteria=[
        RubricCriterion(criterion_id="C01", name="a", description="d", max_points=4),
        RubricCriterion(criterion_id="C02", name="b", description="d", max_points=4),
    ])


def _cfg():
    return ModelConfig(provider="openai", model="m", hoster="test", temperature=0.1)


def test_reference_block_text_is_unchanged_and_chunks_are_recorded():
    retriever = _ChunkRetriever()
    grader = SinglePassGrader(_NoCall(_cfg()), _rubric(), retriever)
    block = grader._rubric_context()
    # The text that the former path through retrieve() produced.
    assert block == grader._format_chunks(["first reference", "second reference"])
    records = [(r.criterion_id, r.source, r.position, r.sha256)
               for r in grader.retrieved_chunks()]
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()[:16]
    assert records == [
        ("C01", "nfadp.md", 3, sha("first reference")),
        ("C01", "ncsc.md", 0, sha("second reference")),
        ("C02", "nfadp.md", 3, sha("first reference")),
        ("C02", "ncsc.md", 0, sha("second reference")),
    ]


def test_criterion_context_records_the_criterion():
    grader = CriterionByCriterionGrader(_NoCall(_cfg()), _rubric(), _ChunkRetriever())
    criterion = _rubric().criteria[1]
    assert grader._criterion_context(criterion) == grader._format_chunks(
        ["first reference", "second reference"])
    assert {r.criterion_id for r in grader.retrieved_chunks()} == {"C02"}


def test_text_only_retriever_falls_back_to_unknown_source():
    class _TextOnly(Retriever):
        chunks = []

        def retrieve(self, query, allowed_cves=None, source_types=None):
            return ["only text"]

    got = _TextOnly().retrieve_chunks("q")
    assert (got[0].text, got[0].source, got[0].position) == ("only text", "unknown", None)
