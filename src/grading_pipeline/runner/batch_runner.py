"""Config-driven batch runner.

Orchestrates the full experiment: for every condition x submission x
repetition, run the configured architecture and write one JSON result
file. The runner contains no decision logic beyond the config; it is a
pure executor and is idempotent (existing result files are skipped, so
interrupted runs can resume).

Usage:
    python -m grading_pipeline.runner.batch_runner configs/pilot.yaml
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

from grading_pipeline.adapters.base import build_adapter
from grading_pipeline.architectures.criterion_by_criterion import (
    CriterionByCriterionGrader,
)
from grading_pipeline.architectures.multi_agent import MultiAgentGrader
from grading_pipeline.architectures.single_pass import SinglePassGrader
from grading_pipeline.corpus.images import load_redactions, prepare_images
from grading_pipeline.corpus.loader import filter_empty_text, load_corpus
from grading_pipeline.rag.cve_filter import extract_cve_ids, searchable_cves
from grading_pipeline.rag.retriever import build_retriever
from grading_pipeline.runner.provenance import make_provenance, uncommitted_changes
from grading_pipeline.schemas import (
    Architecture,
    ConditionConfig,
    CveScope,
    ExperimentConfig,
    GradingResult,
    ImageConfig,
    Rubric,
)


def load_rubrics(rubric_dir: str) -> dict[str, Rubric]:
    """Load all rubric JSON files, keyed by rubric_id ('{term}_{lab-slug}')."""
    rubrics: dict[str, Rubric] = {}
    for path in sorted(Path(rubric_dir).glob("*.json")):
        if path.name.startswith("_"):
            continue  # audit and helper files are not rubrics
        data = json.loads(path.read_text(encoding="utf-8"))
        rubrics[data["rubric_id"]] = Rubric(**data)
    if not rubrics:
        raise FileNotFoundError(f"No rubric JSON files found in {rubric_dir}")
    return rubrics


# D6b: which criteria receive retrieval. Versioned with the code, so its
# content is covered by the git commit recorded in every result.
RAG_CRITERIA_PATH = Path("docs/rag_criteria.yaml")


def load_rag_relevant_ids(path: Path = RAG_CRITERIA_PATH) -> dict[str, set[str]]:
    """Map rubric_id -> ids of the RAG-relevant criteria (D6b)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        rubric_id: {c["criterion_id"] for c in entry["criteria"] if c["rag_relevant"]}
        for rubric_id, entry in data.items()
    }


def load_rag_source_types(
    path: Path = RAG_CRITERIA_PATH,
) -> dict[str, dict[str, set[str]]]:
    """Map rubric_id -> criterion_id -> source types (D6d).

    Only RAG-relevant criteria are listed; ``check_rag_criteria.py`` ensures
    each of them has a non-empty ``source_types`` list.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        rubric_id: {
            c["criterion_id"]: set(c.get("source_types") or [])
            for c in entry["criteria"]
            if c["rag_relevant"]
        }
        for rubric_id, entry in data.items()
    }


def cve_scope_for(sub, retriever) -> CveScope | None:
    """D6c search space for one submission, or None if nothing is tagged."""
    kb_cves = retriever.kb_cves
    if not kb_cves:
        return None
    cves, outcome = searchable_cves(sub.text, sub.lab_description, kb_cves)
    return CveScope(
        cves_named=sorted(extract_cve_ids(sub.text)),
        searchable_cves=sorted(cves),
        outcome=outcome,
    )


class _LockedRetriever:
    """Serialise access to one shared retriever (open item 153).

    Concurrent tasks share the embedding index of a lab. Query embedding is
    run one at a time, because thread safety of the embedding model is not
    guaranteed; it takes milliseconds against seconds per model call.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self._lock = threading.Lock()

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def locked(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)

        return locked


def resolve_retriever(cond: ConditionConfig, lab_label: str, cache: dict):
    """Pick the knowledge base for this lab and reuse it across submissions.

    Building an embedding index is expensive, so retrievers are cached by
    resolved path: the two terms of the same lab share one index.
    """
    rag = cond.rag
    if not rag.enabled:
        return None
    path = rag.knowledge_base_path
    if rag.knowledge_base_paths:
        path = rag.knowledge_base_paths.get(lab_label)
        if path is None:
            raise KeyError(
                f"Condition '{cond.condition_id}' has no knowledge base "
                f"configured for lab '{lab_label}'. "
                f"Configured: {sorted(rag.knowledge_base_paths)}"
            )
    if path not in cache:
        built = build_retriever(rag.model_copy(update={"knowledge_base_path": path}))
        cache[path] = _LockedRetriever(built) if built is not None else None
    return cache[path]


def build_grader(
    cond: ConditionConfig,
    rubric: Rubric,
    lab_label: str,
    cache: dict,
    rag_relevant: dict[str, set[str]] | None = None,
    source_types: dict[str, dict[str, set[str]]] | None = None,
):
    adapter = build_adapter(cond.model)
    retriever = resolve_retriever(cond, lab_label, cache)
    if cond.architecture is Architecture.SINGLE_PASS:
        grader = SinglePassGrader(adapter, rubric, retriever)
    elif cond.architecture is Architecture.CRITERION_BY_CRITERION:
        grader = CriterionByCriterionGrader(adapter, rubric, retriever)
    elif cond.architecture is Architecture.MULTI_AGENT:
        assert cond.multi_agent is not None, "multi_agent config required"
        grader = MultiAgentGrader(adapter, rubric, cond.multi_agent, retriever)
    else:
        raise ValueError(cond.architecture)
    if retriever is not None:
        if rag_relevant is None or rubric.rubric_id not in rag_relevant:
            raise KeyError(
                f"No RAG-relevance entry for rubric '{rubric.rubric_id}' in "
                f"{RAG_CRITERIA_PATH}; a RAG condition cannot run without it (D6b)."
            )
        grader.set_rag_relevant(rag_relevant[rubric.rubric_id])
        if source_types is None or rubric.rubric_id not in source_types:
            raise KeyError(
                f"No source types for rubric '{rubric.rubric_id}' in "
                f"{RAG_CRITERIA_PATH}; a RAG condition cannot run without them (D6d)."
            )
        grader.set_source_types(source_types[rubric.rubric_id])
    return grader


def images_for(sub, rubric: Rubric, image_config: ImageConfig) -> list[str]:
    """Linked image files of a submission that receives images (D10).

    Images go only to submissions whose rubric has a criterion that requires
    image analysis. The cap is applied after preparation (``cap_images``).
    """
    if not image_config.enabled or not sub.image_paths:
        return []
    if not any(c.requires_image_analysis for c in rubric.criteria):
        return []
    return list(sub.image_paths)


def cap_images(images: list, image_config: ImageConfig) -> list:
    """Keep the first prepared images in link order if a cap is set (P2)."""
    if image_config.max_per_call is None:
        return list(images)
    return list(images[: image_config.max_per_call])


def result_path(results_dir: Path, exp: str, cond: str, essay: str, rep: int) -> Path:
    return results_dir / exp / cond / f"{essay}__rep{rep:02d}.json"


def check_clean_worktree() -> None:
    """K4 (decision log 2026-11-12): refuse to run while code, configs,
    rubrics or the RAG and redaction settings have uncommitted changes."""
    changes = uncommitted_changes()
    if changes:
        raise SystemExit(
            "Uncommitted changes in code, configs, rubrics or settings; commit "
            "them before running (K4):\n  " + "\n  ".join(changes)
        )


def run(config_path: str) -> None:
    check_clean_worktree()
    raw = Path(config_path).read_text(encoding="utf-8")
    config = ExperimentConfig(**yaml.safe_load(raw))
    config_json = config.model_dump_json()

    rubrics = load_rubrics(config.rubric_dir)
    submissions = load_corpus(config.corpus_path)
    submissions = [s for s in submissions if s.word_count >= config.min_words]
    # Same corpus as scripts/filter_corpus.py: no grading of empty text units.
    submissions, _ = filter_empty_text(submissions)
    if config.subset_csv:
        import pandas as pd

        wanted = set(pd.read_csv(config.subset_csv)["submission_id"])
        submissions = [s for s in submissions if s.submission_id in wanted]
        print(f"Subset: {len(submissions)} of {len(wanted)} listed submissions")
    results_dir = Path(config.results_dir)

    # Fail here rather than mid-run: every lab in scope needs a rubric.
    missing = sorted({s.lab_key for s in submissions} - set(rubrics))
    if missing:
        raise KeyError(
            f"No rubric for lab_key(s) {missing}. Available: {sorted(rubrics)}"
        )

    print(f"Corpus: {len(submissions)} submissions >= {config.min_words} words")

    any_rag = any(c.rag.enabled for c in config.conditions)
    rag_relevant = load_rag_relevant_ids() if any_rag else None
    source_types = load_rag_source_types() if any_rag else None

    jobs = []
    for cond in config.conditions:
        scope = submissions
        if cond.lab_filter:
            scope = [s for s in submissions if s.lab_label in cond.lab_filter]
        print(
            f"[{cond.condition_id}] {len(scope)} submissions"
            + (f" (labs: {', '.join(cond.lab_filter)})" if cond.lab_filter else "")
        )
        # Retrievers are built once, before any task starts, and then only
        # read; every task builds its own grader (open item 153).
        retriever_cache: dict = {}
        for lab_label in sorted({s.lab_label for s in scope}):
            resolve_retriever(cond, lab_label, retriever_cache)
        tasks = [(sub, rep) for sub in scope for rep in range(1, config.repetitions + 1)]
        jobs.append((cond, tasks, retriever_cache))

    context = dict(config=config, config_json=config_json, rubrics=rubrics,
                   results_dir=results_dir, rag_relevant=rag_relevant,
                   source_types=source_types, redactions=load_redactions())
    if config.parallel_conditions:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            failures = sum(pool.map(lambda job: _run_condition(*job, **context), jobs), [])
    else:
        failures = sum((_run_condition(*job, **context) for job in jobs), [])

    if failures:
        print(f"\n{len(failures)} task(s) aborted without a result file; "
              "rerun the same command to resume:")
        for label, error in failures:
            print(f"  {label}: {error}")
        raise SystemExit(1)


_PRINT_LOCK = threading.Lock()
_ABORT_LOCK = threading.Lock()


def record_abort(results_dir: Path, experiment_id: str, condition_id: str,
                 essay_id: str, repetition: int, error: Exception) -> None:
    """K8 (decision log 2026-11-12): append one line per aborted task, so
    that aborts can be reported from data rather than from the console."""
    path = Path(results_dir) / experiment_id / "_aborts.jsonl"
    line = json.dumps({
        "condition_id": condition_id,
        "essay_id": essay_id,
        "repetition": repetition,
        "exception": type(error).__name__,
        "message": str(error),
        "time": datetime.now(timezone.utc).isoformat(),
    }, ensure_ascii=False)
    with _ABORT_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _run_condition(cond, tasks, retriever_cache, **context) -> list[tuple[str, str]]:
    """Run all tasks of one condition with at most max_concurrency at a time.

    A task is one submission and repetition. Tasks are independent: each
    builds its own grader, its seed follows from the D8 rule and not from the
    order of execution, and it writes its own result file. A task aborted by
    an exception (for example a network error that outlasts the client's own
    retries) writes no file and does not stop the other tasks; it is reported
    at the end, appended to _aborts.jsonl (K8), and runs again when the
    command is repeated.
    """
    def one(task):
        sub, rep = task
        label = f"[{cond.condition_id}] {sub.submission_id} rep{rep}"
        try:
            _grade_one(cond, sub, rep, retriever_cache, **context)
        except Exception as e:  # noqa: BLE001 -- reported, never hidden
            with _PRINT_LOCK:
                print(f"{label}: ABORTED ({type(e).__name__}: {e})")
            config = context["config"]
            record_abort(context["results_dir"], config.experiment_id,
                         cond.condition_id, sub.submission_id, rep, e)
            return (label, f"{type(e).__name__}: {e}")
        return None

    workers = cond.model.max_concurrency
    if workers == 1:
        outcomes = [one(t) for t in tasks]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(one, tasks))
    return [o for o in outcomes if o is not None]


def _grade_one(cond, sub, rep, retriever_cache, *, config, config_json, rubrics,
               results_dir, rag_relevant, source_types, redactions=None) -> None:
    """Grade one submission in one repetition and write its result file."""
    out = result_path(
        results_dir, config.experiment_id, cond.condition_id,
        sub.submission_id, rep,
    )
    if out.exists():
        return  # resume support: never overwrite results
    grader = build_grader(
        cond, rubrics[sub.lab_key], sub.lab_label, retriever_cache,
        rag_relevant, source_types,
    )
    # D6c: the CVE search space depends on the submission, not the lab.
    cve_scope = cve_scope_for(sub, grader.retriever) if grader.retriever else None
    grader.set_cve_scope(set(cve_scope.searchable_cves) if cve_scope else None)
    # D10: images of the submission, only where the rubric requires them,
    # after redaction, recombination with masks and removal of blank images.
    linked = images_for(sub, rubrics[sub.lab_key], config.images)
    if linked:
        prepared = prepare_images(
            linked, redactions if redactions is not None else load_redactions()
        )
        attached = cap_images(prepared.images, config.images)
        if attached:
            grader.set_images(attached, prepared.n_linked)
    # D8 seed rule: own seed per repetition (and per agent).
    grader.set_repetition(cond.model.seed, rep)
    output = grader.grade(sub.submission_id, sub.text, sub.lab_description)
    provenance = make_provenance(
        model_version=";".join(sorted(set(output.model_versions))),
        prompt_text=grader.prompt_fingerprint(),
        config_json=config_json,
        model_config=cond.model,
        effective_seeds=grader.effective_seeds(),
        image_hashes=grader.sent_image_hashes(),
        knowledge_base_manifest_sha256=(
            grader.retriever.manifest_sha256 if grader.retriever else None
        ),
        embedding_model_revision=(
            grader.retriever.embedding_revision if grader.retriever else None
        ),
    )
    result = GradingResult(
        experiment_id=config.experiment_id,
        condition_id=cond.condition_id,
        essay_id=sub.submission_id,
        term=sub.term,
        lab_label=sub.lab_label,
        repetition=rep,
        architecture=cond.architecture,
        rag_enabled=cond.rag.enabled,
        model=cond.model.model,
        criterion_scores=output.criterion_scores,
        agent_scores=output.agent_scores,
        calls=output.call_logs(),
        # D4, open item 113: no total for a failed result.
        total_score=(
            sum(cs.score for cs in output.criterion_scores)
            if output.parse_ok
            else None
        ),
        parse_ok=output.parse_ok,
        raw_response=None if output.parse_ok else "\n===\n".join(output.raw_responses),
        repaired_responses=output.repaired_responses(),
        provenance=provenance,
        usage=output.usage(),
        retrieved=grader.retrieved_chunks() if grader.retriever else None,
        cve_scope=cve_scope,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    status = "ok" if output.parse_ok else "PARSE FAIL"
    with _PRINT_LOCK:
        print(f"[{cond.condition_id}] {sub.submission_id} rep{rep}: {status}")

if __name__ == "__main__":
    run(sys.argv[1])