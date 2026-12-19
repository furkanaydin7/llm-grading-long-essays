"""Compare retrieval variants for open item 76 (master plan step 4.4).

The retrieval check of 2026-10-04 (docs/retrieval_check.md) found no relevant
chunk among 30. Master plan step 4.4 permits changing the chunk size or the
embedding model, not the knowledge base. This script compares four variants
on the same six queries, without changing the pipeline code:

    V0  fixed 800-character chunks, all-MiniLM-L6-v2   (current configuration)
    V1  structure-aware chunks,     all-MiniLM-L6-v2
    V2  fixed 800-character chunks, BAAI/bge-small-en-v1.5
    V3  structure-aware chunks,     BAAI/bge-small-en-v1.5

Structure-aware chunks follow the units the sources already have: Markdown
sections and list items, NIST CSF Functions, Categories and Subcategories,
FADP articles and their numbered paragraphs. Units of one section are packed
up to 800 characters; a longer unit is split into fixed pieces; a piece under
150 characters is merged with its neighbour in the same section. Every chunk
starts with its context line (file, section), e.g.
"[nist_csf_2.0 > PROTECT (PR) > Identity Management, ... (PR.AA)]".
The rules depend only on the format of each source type, not on the queries.

bge models expect an instruction in front of the query; it is added for V2
and V3 as documented by the model authors. The chunks are not prefixed.

The six queries and the CVE restriction are those of scripts/check_retrieval.py.
Every query is also restricted to the source types of its criterion in
docs/rag_criteria.yaml (D6d), so all four variants share the pipeline's
search space.
Three confirmation queries are fixed here before the first run, so that the
chosen variant can be checked on criteria it was not selected on:
25FS GRC C02, 26FS GRC C09, 26FS Application Security C05.

Usage:
    PYTHONPATH=src python3 scripts/compare_retrieval.py            # V0 to V3, six queries
    PYTHONPATH=src python3 scripts/compare_retrieval.py --confirm V3
"""
from __future__ import annotations

import re
import statistics
import sys
from datetime import date
from pathlib import Path

import yaml

from grading_pipeline.architectures.base import GradingArchitecture
from grading_pipeline.rag.retriever import (
    Chunk,
    chunk_text,
    is_reference_file,
    load_reference_chunks,
    searchable_indices,
    top_k_indices,
)
from grading_pipeline.rag.cve_filter import cve_tag_for_file
from grading_pipeline.runner.batch_runner import load_rag_source_types, load_rubrics
from grading_pipeline.schemas import ExperimentConfig

sys.path.insert(0, str(Path(__file__).parent))
from check_retrieval import QUERIES, RESTRICTED, cve_pair  # noqa: E402

CONFIRM_QUERIES = [
    ("GRC", "25FS_grc", "C02"),
    ("GRC", "26FS_grc", "C09"),
    ("Application Security", "26FS_application-security", "C05"),
]
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
}
VARIANTS = {"V0": ("fixed", "minilm"), "V1": ("structure", "minilm"),
            "V2": ("fixed", "bge"), "V3": ("structure", "bge")}
MAX_CHARS, OVERLAP, MIN_CHARS, TOP_K = 800, 100, 150, 5

# Section headings: (pattern, level). Level 1 is the document title.
HEADINGS = [
    (re.compile(r"^# (.+)$"), 1),
    (re.compile(r"^#{2,3} (.+)$"), 2),
    (re.compile(r"^([A-Z]+ \((?:GV|ID|PR|DE|RS|RC)\)):"), 2),                     # CSF Function
    (re.compile(r"^\s*•\s+(.+?\((?:GV|ID|PR|DE|RS|RC)\.[A-Z]{2}\))"), 3),        # CSF Category
    (re.compile(r"^\s*(Art\.\s*\d+[a-z]?)\s{2,}(\S.*)$"), 2),                    # FADP article
]
UNIT_START = re.compile(
    r"^\s*(?:o\s+[A-Z]{2}\.[A-Z]{2}-\d{2}:|[-*]\s|\d+\s+[A-Z])"  # CSF Subcategory, list item, FADP paragraph
)


def _heading(line: str):
    for pattern, level in HEADINGS:
        m = pattern.match(line)
        if m:
            return level, " ".join(" ".join(m.groups()).split())
    return None


def structure_chunks(text: str, doc: str) -> list[str]:
    """Chunk texts following the units of the source, each part with its context line."""
    ctx = {1: doc, 2: "", 3: ""}
    sections: list[tuple[str, list[str]]] = []
    units: list[str] = []
    current: list[str] = []

    def context() -> str:
        return " > ".join(c for c in (ctx[1], ctx[2], ctx[3]) if c)

    def end_unit():
        if current and "".join(current).strip():
            units.append("\n".join(current).strip())
        current.clear()

    def end_section():
        end_unit()
        if units:
            sections.append((context(), units.copy()))
        units.clear()

    for line in text.splitlines():
        h = _heading(line)
        if h:
            end_section()
            level, title = h
            if level == 1:
                ctx[1] = title
            else:
                ctx[level] = title
                if level == 2:
                    ctx[3] = ""
            if level > 1 and not line.lstrip().startswith("#"):
                current.append(line)  # CSF and FADP headings carry content
            continue
        if not line.strip():
            end_unit()
        elif UNIT_START.match(line):
            end_unit()
            current.append(line)
        else:
            current.append(line)
    end_section()

    out: list[tuple[str, str]] = []
    for ctx_line, sec_units in sections:
        pieces: list[str] = []
        for u in sec_units:
            pieces.extend(chunk_text(u, MAX_CHARS, OVERLAP) if len(u) > MAX_CHARS else [u])
        packed: list[str] = []
        for p in pieces:
            if packed and len(packed[-1]) + 1 + len(p) <= MAX_CHARS:
                packed[-1] += "\n" + p
            else:
                packed.append(p)
        if len(packed) > 1 and len(packed[-1]) < MIN_CHARS:
            last = packed.pop()
            packed[-1] += "\n" + last
        out.extend((ctx_line, b) for b in packed)
    # A piece too small to stand alone is joined with the next piece of the
    # same document; each part keeps its own context line.
    texts: list[str] = []
    pending = ""
    for ctx_line, body in out:
        part = f"[{ctx_line}]\n{body}"
        text = f"{pending}\n{part}" if pending else part
        if len(body) < MIN_CHARS and len(text) < MAX_CHARS:
            pending = text
            continue
        texts.append(text)
        pending = ""
    if pending:
        if texts:
            texts[-1] += "\n" + pending
        else:
            texts.append(pending)
    return texts


def load_chunks(base: Path, strategy: str) -> list[Chunk]:
    if strategy == "fixed":
        return load_reference_chunks(base, MAX_CHARS, OVERLAP)
    chunks: list[Chunk] = []
    for path in sorted(p for p in base.rglob("*") if p.is_file() and is_reference_file(p, base)):
        rel = path.relative_to(base).as_posix()
        for text in structure_chunks(path.read_text(encoding="utf-8"), path.stem):
            chunks.append(Chunk(text, rel, cve_tag_for_file(path)))
    return chunks


def stats(chunks: list[Chunk]) -> str:
    lengths = [len(c.text) for c in chunks]
    short = sum(n < MIN_CHARS for n in lengths)
    return (f"{len(chunks)} chunks, length min {min(lengths)}, median "
            f"{int(statistics.median(lengths))}, max {max(lengths)}, under {MIN_CHARS}: {short}")


def main(argv: list[str]) -> int:
    from sentence_transformers import SentenceTransformer

    confirm = argv[1] if len(argv) == 2 and argv[0] == "--confirm" else None
    variants = [confirm] if confirm else list(VARIANTS)
    queries = CONFIRM_QUERIES if confirm else QUERIES
    report = Path("docs/retrieval_confirmation.md" if confirm else "docs/retrieval_comparison.md")

    config = ExperimentConfig(**yaml.safe_load(Path("configs/pilot.yaml").read_text(encoding="utf-8")))
    rag = next(c.rag for c in config.conditions if c.rag.enabled)
    rubrics = load_rubrics(config.rubric_dir)
    pair_sub, pair = cve_pair()
    types = load_rag_source_types()
    models = {k: SentenceTransformer(MODELS[k][0]) for k in {VARIANTS[v][1] for v in variants}}

    index = {}
    lines = [f"# Retrieval {'confirmation' if confirm else 'comparison'} (open item 76)", "",
             f"Generated by `scripts/compare_retrieval.py` on {date.today().isoformat()}; "
             f"top_k {TOP_K}. Restricted query: CVEs of {pair_sub} ({', '.join(sorted(pair))}). "
             "Every query is restricted to the source types of its criterion (D6d).", "",
             "| Variant | Chunking | Embedding model | GRC | Application Security |", "|---|---|---|---|---|"]
    for v in variants:
        strategy, model_key = VARIANTS[v]
        model = models[model_key]
        row = []
        for lab, path in rag.knowledge_base_paths.items():
            chunks = load_chunks(Path(path), strategy)
            emb = model.encode([c.text for c in chunks], normalize_embeddings=True)
            index[(v, lab)] = (chunks, emb)
            row.append(stats(chunks))
        lines.append(f"| {v} | {strategy} | `{MODELS[model_key][0]}` | {row[0]} | {row[1]} |")
    lines += ["", "Reading guide: relevant / partly / off-target, as in docs/retrieval_check.md. "
              "All four variants are assessed, because the source restriction changes the "
              "search space of V0 as well.", ""]

    for lab, rubric_id, cid in queries:
        crit = next(c for c in rubrics[rubric_id].criteria if c.criterion_id == cid)
        query = GradingArchitecture.criterion_query(crit)
        allowed = pair if rubric_id == RESTRICTED[0] else None
        allowed_types = types[rubric_id][cid]
        lines += [f"## {rubric_id} {cid}: {crit.name}", "",
                  f"Source types: {', '.join(sorted(allowed_types))}", ""]
        if allowed:
            lines += [f"Restricted to: {', '.join(sorted(allowed))}", ""]
        for v in variants:
            strategy, model_key = VARIANTS[v]
            chunks, emb = index[(v, lab)]
            q = models[model_key].encode([MODELS[model_key][1] + query], normalize_embeddings=True)[0]
            picked = top_k_indices(emb @ q, searchable_indices(chunks, allowed, allowed_types), TOP_K)
            lines += [f"### {v} ({strategy}, {model_key})", ""]
            for rank, i in enumerate(picked, 1):
                c = chunks[i]
                excerpt = " ".join(c.text.split())
                excerpt = excerpt[:400] + (" …" if len(excerpt) > 400 else "")
                lines += [f"{rank}. `{c.source}`: {excerpt}", ""]
                lines += ["   Assessment: ", ""]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
