"""Retrieval pilot of P7 (master plan step 5.6, docs/pilot_decisions.md).

The pilot retrieves without grading. For each RAG-relevant criterion of the
four RAG rubrics (docs/rag_criteria.yaml), the query of D6 is run at the chunk
size and overlap fixed in P7, with the source restriction of D6d and the CVE
restriction of D6c. The MAX_RANK highest-ranked chunks are written to
docs/retrieval_pilot.md for hand assessment (relevant / partly / off-target,
with the definitions of docs/retrieval_check.md).

CVE scope per rubric, as the pipeline applies it (rag/cve_filter.py):
    GRC                          no tagged chunks, no restriction
    25FS Application Security    the task lists no CVE, so every tagged chunk
                                 is excluded (outcome "none")
    26FS Application Security    the CVE pair of the retrieval check of
                                 2026-10-04 (scripts/check_retrieval.py)

Outside the decision rule, the report also gives the number of queries with
two neighbouring chunks among the retrieved ones, the reference block size
per rubric, architecture and number of chunks, and the number of searchable
NVD chunks for the CVE pair.

With --carry-over <report>, a chunk retrieved for the same query with the
same source and text as in the given earlier report keeps its assessment,
marked "carried over" (P7, round 2). All other assessments are left empty.

After the assessments are filled in ("Assessment: relevant", "Assessment:
partly" or "Assessment: off-target" under every chunk, optionally followed by a
reason in parentheses), --evaluate counts the
assessments per rank, applies the decision rule of P7 and writes
docs/retrieval_pilot_result.md.

Usage:
    PYTHONPATH=src python3 scripts/pilot_retrieval.py
    PYTHONPATH=src python3 scripts/pilot_retrieval.py --carry-over docs/retrieval_pilot_round1.md
    PYTHONPATH=src python3 scripts/pilot_retrieval.py --evaluate
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))

CHUNK_SIZE = 400   # characters, P7 (no chunk above the word-piece limit)
CHUNK_OVERLAP = 200  # characters, P7 (half the chunk size)
MAX_RANK = 5       # upper bound of top_k, P7
REPORT = Path("docs/retrieval_pilot.md")
RESULT = Path("docs/retrieval_pilot_result.md")
RAG_CRITERIA = Path("docs/rag_criteria.yaml")
LABELS = ("relevant", "partly", "off-target")
ASSESSMENT = re.compile(r"^\s*Assessment:(.*)$")  # label, optionally followed by "(reason)"
LABEL = re.compile(r"^\s*(relevant|partly|off-target)(?:\s+\(.+\))?\s*$", re.I)
RANK_LINE = re.compile(r"^(\d+)\. `")


def cve_scope(rubric_id: str, pair: set[str]) -> set[str] | None:
    """CVE restriction of D6c for a rubric, as the pipeline applies it."""
    if rubric_id.startswith("26FS_application"):
        return set(pair)
    if rubric_id.startswith("25FS_application"):
        return set()
    return None


QUERY_HEADING = re.compile(r"^## (\S+) (C\d+): ")
SOURCE_LINE = re.compile(r"^\d+\. `([^`]+)`")


def earlier_assessments(path: Path) -> dict[tuple[str, str, str, str], str]:
    """Map (rubric_id, criterion_id, source, chunk text) to its assessment."""
    found, query, source, text, block, in_fence = {}, None, None, None, [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            if in_fence and source is not None:
                text = "\n".join(block)
            in_fence, block = not in_fence, []
            continue
        if in_fence:
            block.append(line)
            continue
        m = QUERY_HEADING.match(line)
        if m:
            query, source, text = (m.group(1), m.group(2)), None, None
            continue
        m = SOURCE_LINE.match(line)
        if m:
            source, text = m.group(1), None
            continue
        m = ASSESSMENT.match(line)
        if m and query and source and text is not None and m.group(1).strip():
            found[(*query, source, text)] = m.group(1).strip()
            source, text = None, None
    return found


def carried(assessment: str) -> str:
    """Mark an earlier assessment as carried over, keeping its label first."""
    if assessment.endswith(")"):
        return assessment[:-1] + "; carried over from round 1)"
    return assessment + " (carried over from round 1)"


def retrieve(carry_over: Path | None = None) -> int:
    from grading_pipeline.architectures.base import GradingArchitecture
    from grading_pipeline.rag.retriever import LocalEmbeddingRetriever
    from grading_pipeline.runner.batch_runner import load_rag_source_types, load_rubrics
    from grading_pipeline.schemas import ExperimentConfig
    from check_retrieval import cve_pair

    config = ExperimentConfig(**yaml.safe_load(Path("configs/pilot.yaml").read_text(encoding="utf-8")))
    rag = next(c.rag for c in config.conditions if c.rag.enabled)
    rubrics = load_rubrics(config.rubric_dir)
    types = load_rag_source_types()
    entries = yaml.safe_load(RAG_CRITERIA.read_text(encoding="utf-8"))
    pair_sub, pair = cve_pair()
    earlier = earlier_assessments(carry_over) if carry_over else {}
    n_carried = 0

    retrievers = {
        lab: LocalEmbeddingRetriever(rag.model_copy(update={
            "knowledge_base_path": path, "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP, "top_k": MAX_RANK}))
        for lab, path in rag.knowledge_base_paths.items()
    }

    queries, neighbour_queries = [], 0
    blocks: dict[str, list[tuple[str, list[int]]]] = {}
    body: list[str] = []
    for rubric_id, entry in entries.items():
        lab = entry["lab_label"]
        r = retrievers[lab]
        position = {id(c): i for i, c in enumerate(r.chunks)}
        allowed = cve_scope(rubric_id, pair)
        for crit_entry in entry["criteria"]:
            if not crit_entry["rag_relevant"]:
                continue
            cid = crit_entry["criterion_id"]
            crit = next(c for c in rubrics[rubric_id].criteria if c.criterion_id == cid)
            query = GradingArchitecture.criterion_query(crit)
            chunks = r.retrieve_chunks(query, allowed_cves=allowed,
                                       source_types=types[rubric_id][cid])
            idx = [position[id(c)] for c in chunks]
            neighbours = any(
                abs(a - b) == 1 and r.chunks[a].source == r.chunks[b].source
                for n, a in enumerate(idx) for b in idx[n + 1:])
            neighbour_queries += neighbours
            blocks.setdefault(rubric_id, []).append((cid, idx))
            queries.append((rubric_id, cid))
            body += [f"## {rubric_id} {cid}: {crit.name}", "",
                     f"Source types: {', '.join(sorted(types[rubric_id][cid]))}. "
                     f"CVE scope: {'none' if allowed is None else (', '.join(sorted(allowed)) or 'all tagged chunks excluded')}. "
                     f"Neighbouring chunks among the {len(idx)}: {'yes' if neighbours else 'no'}.", "",
                     "Query:", "", "```", query, "```", ""]
            for rank, (i, c) in enumerate(zip(idx, chunks), 1):
                tag = f", tag {c.cve_tag}" if c.cve_tag else ""
                old = earlier.get((rubric_id, cid, c.source, c.text))
                n_carried += old is not None
                body += [f"{rank}. `{c.source}` (chunk {i}, type {c.source_type}{tag})", "",
                         "```", c.text, "```", "",
                         f"Assessment: {carried(old) if old else ''}", ""]

    lines = ["# Retrieval pilot (P7, master plan step 5.6)", "",
             f"Generated by `scripts/pilot_retrieval.py` on {date.today().isoformat()}. "
             f"Embedding model `{rag.embedding_model}`, chunk size {CHUNK_SIZE} characters, "
             f"overlap {CHUNK_OVERLAP} characters, {MAX_RANK} chunks per query. "
             f"CVE pair for 26FS Application Security: {', '.join(sorted(pair))} "
             f"(named in {pair_sub}).", ""]
    for lab, r in retrievers.items():
        lines.append(f"- {lab}: {len(r.chunks)} chunks from {len({c.source for c in r.chunks})} files")
    appsec = retrievers.get("Application Security")
    if appsec is not None:
        nvd = sum(1 for c in appsec.chunks if c.source_type == "nvd" and c.cve_tag in pair)
        lines.append(f"- Searchable NVD chunks for the CVE pair: {nvd}")
    if carry_over:
        lines.append(f"- Assessments carried over from `{carry_over}`: {n_carried} of "
                     f"{len(queries) * MAX_RANK}")
    lines += [f"- Queries: {len(queries)}. Queries with two neighbouring chunks among the "
              f"{MAX_RANK}: {neighbour_queries} (reported only, not part of the rule).", "",
              "## Reference block size in characters (reported only)", "",
              "Criterion-by-criterion and each agent of multi-agent receive the block of one "
              "criterion (largest per rubric shown). Single-pass receives the deduplicated "
              "union over the RAG-relevant criteria of the rubric (D6).", "",
              "| Rubric | Architecture | " + " | ".join(f"top_k {k}" for k in range(1, MAX_RANK + 1)) + " |",
              "|---|---|" + "---|" * MAX_RANK]
    for rubric_id, crits in blocks.items():
        r = retrievers[entries[rubric_id]["lab_label"]]
        size = lambda ids: sum(len(r.chunks[i].text) for i in ids)
        per_crit = [max(size(idx[:k]) for _, idx in crits) for k in range(1, MAX_RANK + 1)]
        union = [size({i for _, idx in crits for i in idx[:k]}) for k in range(1, MAX_RANK + 1)]
        lines.append(f"| {rubric_id} | per criterion (max) | " + " | ".join(map(str, per_crit)) + " |")
        lines.append(f"| {rubric_id} | single-pass union | " + " | ".join(map(str, union)) + " |")
    lines += ["", "Reading guide: assess every chunk as relevant, partly or off-target, as in "
              "docs/retrieval_check.md, by writing the label after \"Assessment:\".", ""]
    REPORT.write_text("\n".join(lines + body) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT} ({len(queries)} queries)")
    return 0


def decide(counts: dict[int, Counter]) -> tuple[int, str]:
    """Decision rule of P7 for top_k, applied to the counts per rank."""
    k = 0
    for rank in range(1, MAX_RANK + 1):
        if counts[rank]["relevant"] > counts[rank]["off-target"]:
            k = rank
        else:
            break
    if k == 0:
        return 1, "rank 1 does not pass, so top_k is 1 (rule 3)"
    return k, f"ranks 1 to {k} pass" + ("" if k == MAX_RANK else f", rank {k + 1} does not")


def evaluate() -> int:
    counts = {r: Counter() for r in range(1, MAX_RANK + 1)}
    rank, missing, in_fence = None, [], False
    for n, line in enumerate(REPORT.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue  # chunk and query text never count as rank or assessment
        m = RANK_LINE.match(line)
        if m:
            rank = int(m.group(1))
            continue
        m = ASSESSMENT.match(line)
        if m:
            label = LABEL.match(m.group(1))
            if rank is None or label is None:
                missing.append(n)  # unparsable, empty or not under a ranked chunk
            else:
                counts[rank][label.group(1).lower()] += 1
            rank = None
    if missing:
        print(f"Missing or unknown assessment on lines {missing}")
        return 1
    k, reason = decide(counts)
    lines = ["# Result of the retrieval pilot (P7)", "",
             f"Computed by `scripts/pilot_retrieval.py --evaluate` on {date.today().isoformat()} "
             f"from `{REPORT}`.", "",
             "| Rank | Relevant | Partly | Off-target | Passes (relevant > off-target) |",
             "|---|---|---|---|---|"]
    for r in range(1, MAX_RANK + 1):
        c = counts[r]
        lines.append(f"| {r} | {c['relevant']} | {c['partly']} | {c['off-target']} | "
                     f"{'yes' if c['relevant'] > c['off-target'] else 'no'} |")
    lines += ["", f"Decision: top_k = {k} ({reason})."]
    RESULT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--evaluate"]:
        sys.exit(evaluate())
    if len(args) == 2 and args[0] == "--carry-over":
        sys.exit(retrieve(Path(args[1])))
    sys.exit(retrieve())
