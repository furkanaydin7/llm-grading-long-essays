"""Retrieval layer for the RAG conditions.

Retrieval is purely semantic (decision log, 2026-10-04): the query is the
criterion text (D6), embedded in-process with sentence-transformers
(decision log, 2026-10-04, Embedding runtime for retrieval). Chunk size,
overlap and ``top_k`` are pilot parameters (master plan step 5.6).

Two rules shape the search space:

* Only reference files are indexed. ``SOURCES.md`` documents provenance and
  is not reference material, and anything below a directory whose name
  starts with an underscore (``_source/``) holds raw downloads (open item 68).
* D6c: a chunk inherits the CVE identifier at the start of its file name.
  A caller may restrict the search to a set of CVE identifiers; tagged chunks
  outside that set are not searched, untagged chunks always are.
* D6d: every chunk has a source type derived from its file name. A caller
  may restrict the search to the source types recorded for the criterion in
  ``docs/rag_criteria.yaml``; chunks of other types are not searched.
* P7, round 2: a file listed in ``PART_TYPES`` is split at a heading before
  chunking, and the chunks after the heading carry their own source type.
  The CSF 2.0 text is split at Appendix B, so the Core (``nist_csf``) and the
  Tiers (``nist_csf_tiers``) are separate source types, and no chunk spans
  both.

The file-handling and selection logic is kept in plain functions so that it
can be tested without loading an embedding model.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from grading_pipeline.rag.cve_filter import cve_tag_for_file
from grading_pipeline.schemas import RAGConfig

NON_REFERENCE_FILES = {"sources.md"}
# K5 (decision log 2026-11-12): versioned list of SHA-256 hashes of the
# reference files of one knowledge base, written by scripts/kb_manifest.py.
MANIFEST_NAME = "MANIFEST.sha256"

# D6d: controlled vocabulary of source types. Each knowledge-base file maps to
# exactly one type through its file name (see ``source_type_for_file``); the
# parts listed in ``PART_TYPES`` carry their own type.
SOURCE_TYPES = ("nist_csf", "nist_csf_tiers", "nfadp", "ncsc", "owasp", "cwe", "nvd", "advisory")

# P7, round 2: files split at a heading before chunking. The part from the
# line equal to the heading onwards carries the given source type; the part
# before it keeps the type of the file name. ``nist_csf`` thus denotes the
# CSF 2.0 Core (Appendix A) and ``nist_csf_tiers`` the Tiers (Appendix B),
# following the parts recorded per criterion in the decision log entry of
# 2026-10-08 on the GRC knowledge base.
PART_TYPES = {"nist_csf_2.0.md": ("Appendix B. CSF Tiers", "nist_csf_tiers")}


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str  # path relative to the knowledge-base root
    cve_tag: Optional[str]  # CVE identifier from the file name, if any
    part_type: Optional[str] = None  # source type of a split part (PART_TYPES)
    # K5: number of the chunk within its file, counted over all parts.
    # Not part of equality, so that chunks compare by content as before.
    position: Optional[int] = field(default=None, compare=False)

    @property
    def sha256(self) -> str:
        """First 16 hex digits of the SHA-256 of the chunk text (K5)."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]

    @property
    def source_type(self) -> Optional[str]:
        """Source type of the chunk: its part's type, else its file's (D6d)."""
        return self.part_type or source_type_for_file(self.source)


def is_reference_file(path: Path, base: Path) -> bool:
    """Whether a file under ``base`` is indexed as reference material."""
    if path.suffix.lower() not in {".md", ".txt"}:
        return False
    if path.name.lower() in NON_REFERENCE_FILES:
        return False
    rel = path.relative_to(base)
    return not any(part.startswith("_") for part in rel.parts[:-1])


def source_type_for_file(name: str) -> Optional[str]:
    """Source type of a knowledge-base file, derived from its file name (D6d).

    Returns ``None`` for a file that matches no type; such a file is never
    searched under a source restriction.
    """
    stem = Path(name).name.lower()
    if stem.startswith("nist_csf"):
        return "nist_csf"
    if stem.startswith("nfadp"):
        return "nfadp"
    if stem.startswith("ncsc"):
        return "ncsc"
    if stem.startswith("owasp_"):
        return "owasp"
    if stem.startswith("cwe-"):
        return "cwe"
    if stem.startswith("cve-"):
        return "advisory" if "_vendor-advisory" in stem else "nvd"
    return None


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Fixed-size character chunks with overlap (sizes are in characters)."""
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, max(len(text) - overlap, 1), step):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
    return chunks


def split_parts(name: str, text: str) -> list[tuple[str, Optional[str]]]:
    """The text of a file as (part, part type) pairs, split under ``PART_TYPES``.

    A file not listed returns one part without a part type. For a listed
    file, the heading must occur as a whole line (after stripping whitespace),
    otherwise ``ValueError`` is raised, so that a changed source cannot lose
    the split unnoticed.
    """
    if name not in PART_TYPES:
        return [(text, None)]
    heading, part_type = PART_TYPES[name]
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip() == heading:
            return [("".join(lines[:i]), None), ("".join(lines[i:]), part_type)]
    raise ValueError(f"Heading {heading!r} not found in {name}")


def reference_files(base: Path) -> list[Path]:
    """The files under ``base`` that are indexed, in a stable order."""
    return sorted(p for p in base.rglob("*") if p.is_file() and is_reference_file(p, base))


def load_reference_chunks(base: Path, size: int, overlap: int) -> list[Chunk]:
    """All chunks of the reference files under ``base``, in a stable order."""
    chunks: list[Chunk] = []
    for path in reference_files(base):
        text = path.read_text(encoding="utf-8")
        tag = cve_tag_for_file(path)
        rel = path.relative_to(base).as_posix()
        position = 0
        for part, part_type in split_parts(path.name, text):
            for piece in chunk_text(part, size, overlap):
                chunks.append(Chunk(piece, rel, tag, part_type, position))
                position += 1
    return chunks


def manifest_text(base: Path) -> str:
    """SHA-256 of every reference file under ``base``, in sha256sum format,
    sorted by path (K5)."""
    lines = []
    for path in reference_files(base):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(base).as_posix()}\n")
    return "".join(lines)


def check_manifest(base: Path) -> str:
    """Compare the stored manifest with the reference files and return the
    SHA-256 of the manifest. Raises if the manifest is missing or differs,
    so that a knowledge base cannot change unnoticed after the freeze (K5)."""
    path = Path(base) / MANIFEST_NAME
    if not path.exists():
        raise ValueError(
            f"No {MANIFEST_NAME} in {base}; run scripts/kb_manifest.py (K5)."
        )
    stored = path.read_text(encoding="utf-8")
    current = manifest_text(Path(base))
    if stored != current:
        changed = sorted(set(stored.splitlines()) ^ set(current.splitlines()))
        raise ValueError(
            f"Knowledge base {base} differs from {MANIFEST_NAME} (K5):\n  "
            + "\n  ".join(changed)
        )
    return hashlib.sha256(stored.encode("utf-8")).hexdigest()


def embedding_revision(model_name: str) -> Optional[str]:
    """Commit of the embedding model in the local Hugging Face cache, i.e.
    the snapshot that sentence-transformers loads without a revision (K6).
    None for a model loaded from a local path or not found in the cache."""
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(model_name, "config.json")
    except Exception:  # noqa: BLE001
        return None
    if isinstance(found, str):
        return Path(found).parent.name
    return None


def searchable_indices(
    chunks: list[Chunk],
    allowed_cves: Optional[set[str]],
    allowed_types: Optional[set[str]] = None,
) -> list[int]:
    """Indices of chunks that may be searched under D6c and D6d.

    ``allowed_cves=None`` means no CVE restriction. Otherwise untagged chunks
    are searchable and tagged chunks only if their tag is allowed (D6c).
    ``allowed_types=None`` means no source restriction. Otherwise only chunks
    whose source type is in the set are searchable (D6d). Both restrictions
    apply together.
    """
    allowed = None if allowed_cves is None else {c.upper() for c in allowed_cves}
    out = []
    for i, c in enumerate(chunks):
        if allowed is not None and c.cve_tag is not None and c.cve_tag not in allowed:
            continue
        if allowed_types is not None and c.source_type not in allowed_types:
            continue
        out.append(i)
    return out


def top_k_indices(similarities, candidates: list[int], k: int) -> list[int]:
    """The ``k`` candidates with the highest similarity, ties by index."""
    ranked = sorted(candidates, key=lambda i: (-float(similarities[i]), i))
    return ranked[:k]


class Retriever(ABC):
    chunks: list[Chunk]
    # K5, K6: identity of the knowledge base and of the embedding model.
    manifest_sha256: Optional[str] = None
    embedding_revision: Optional[str] = None

    @abstractmethod
    def retrieve(
        self,
        query: str,
        allowed_cves: Optional[set[str]] = None,
        source_types: Optional[set[str]] = None,
    ) -> list[str]:
        """Return up to top_k reference chunks for the query."""

    def retrieve_chunks(
        self,
        query: str,
        allowed_cves: Optional[set[str]] = None,
        source_types: Optional[set[str]] = None,
    ) -> list[Chunk]:
        """The retrieved chunks with their origin. This default serves
        retrievers that return text only; their chunks have no source."""
        return [Chunk(text, "unknown", None)
                for text in self.retrieve(query, allowed_cves, source_types)]

    @property
    def kb_cves(self) -> set[str]:
        """CVE identifiers that tag at least one chunk of this knowledge base."""
        return {c.cve_tag for c in self.chunks if c.cve_tag}


class LocalEmbeddingRetriever(Retriever):
    """Sentence-transformers embeddings with in-memory cosine similarity.

    The knowledge bases are small, so a vector database is unnecessary.
    """

    def __init__(self, config: RAGConfig) -> None:
        from sentence_transformers import SentenceTransformer  # lazy import

        assert config.enabled and config.knowledge_base_path
        self.config = config
        self.manifest_sha256 = check_manifest(Path(config.knowledge_base_path))
        self.model = SentenceTransformer(config.embedding_model)
        self.embedding_revision = embedding_revision(config.embedding_model)
        self.chunks = load_reference_chunks(
            Path(config.knowledge_base_path),
            config.chunk_size,
            config.chunk_overlap,
        )
        if not self.chunks:
            raise ValueError(f"No reference chunks in {config.knowledge_base_path}")
        self.embeddings = self.model.encode(
            [c.text for c in self.chunks], normalize_embeddings=True
        )

    def retrieve_chunks(
        self,
        query: str,
        allowed_cves: Optional[set[str]] = None,
        source_types: Optional[set[str]] = None,
    ) -> list[Chunk]:
        k = self.config.top_k
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.embeddings @ q
        candidates = searchable_indices(self.chunks, allowed_cves, source_types)
        idx = top_k_indices(sims, candidates, k)
        return [self.chunks[i] for i in idx]

    def retrieve(
        self,
        query: str,
        allowed_cves: Optional[set[str]] = None,
        source_types: Optional[set[str]] = None,
    ) -> list[str]:
        return [c.text for c in self.retrieve_chunks(query, allowed_cves, source_types)]


def build_retriever(config: RAGConfig) -> Retriever | None:
    if not config.enabled:
        return None
    return LocalEmbeddingRetriever(config)
