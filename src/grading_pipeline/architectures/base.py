"""Common base for the three grading architectures.

Each architecture takes an essay and the rubric and returns per-criterion
scores with rationales. Prompt templates live here as module constants so
that their hashes are stable and auditable. Parsing failures are recorded,
never repaired by re-prompting with altered instructions.
"""
from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from grading_pipeline.adapters.base import CompletionResult, ImageInput, ModelAdapter
from grading_pipeline.rag.retriever import Retriever
import json_repair
from pydantic import ValidationError

from grading_pipeline.schemas import (
    CallLog,
    CriterionScore,
    RetrievedChunk,
    Rubric,
    UsageSummary,
)

SYSTEM_PROMPT = (
    "You are an examiner grading a long technical essay in cybersecurity "
    "against an analytic rubric. Score strictly according to the rubric "
    "descriptors. "
    # D1: the task description is passed verbatim and contains informal
    # assessment sections that overlap with, and sometimes contradict, the
    # rubric. The rubric is therefore declared the sole scoring authority.
    "The rubric is the only basis for scoring. The task description is "
    "provided for context only; where it states assessment guidance, marking "
    "schemes or point values, the rubric takes precedence. "
    # D3: content half of the explainability requirement. The structural half
    # is enforced by the schema (non-empty rationale per criterion).
    "For every criterion give a rationale that states which part of the "
    "criterion, and where present which level descriptor, the score rests "
    "on, and that points to the relevant passage of the essay. "
    # Template check, 16 Sep 2026: a small model deliberated inside the
    # rationale field, weighed alternative scores, and ended on a score that
    # contradicted the number it had emitted. The rationale is a verdict.
    "Decide the score before writing. The rationale states the final "
    "judgement and its evidence only; it must not contain deliberation, "
    "alternative scores, or self-correction, and the score field must "
    "agree with it. "
    # 19 Sep 2026: all expert criterion scores are integers (D4).
    "Every score must be a whole number. "
    "Respond ONLY with a JSON object, no prose outside JSON."
)


# P2, open item 16: appended to the user prompt of a call that carries images,
# so that a call without images is unchanged. The image links stay in the
# essay text and give the order of the images. For PDF attachments the export
# lists them at the end of the attachment, so they do not mark the position
# of an image on the page. Masks and blank images are not sent (D10,
# corpus/images.py), so fewer images can be attached than are linked.
IMAGE_NOTE = (
    "\n\nImages: {n_attached} images from the essay are attached to this "
    "message, in the order of the image links (![...](...)) in the essay. The "
    "essay links {n_total} image files. Transparency masks and blank images "
    "left by the text extraction are not attached, so the two numbers can "
    "differ."
)
# Single-pass grades every criterion in one call (S1, P2), so the note names
# the criteria the images are meant for.
IMAGE_SCOPE_NOTE = (
    " Use the images for the criteria that require image analysis: "
    "{criterion_ids}. Grade all other criteria from the text."
)


# D4, open item 123: the retry keeps the prompt but uses the seed of the first
# attempt plus this offset. With the same seed, a provider that honours the
# seed would return the identical response, so the retry would be ineffective.
RETRY_SEED_OFFSET = 50


def derive_seed(base_seed: Optional[int], repetition: int, agent: int = 0) -> Optional[int]:
    """Seed of one call under the D8 seed rule (D9, open item 107).

    seed = base_seed + 100 x (repetition - 1) + agent, where agent is 0 for
    single-pass and criterion-by-criterion and 1 to n for the agents of
    multi-agent. A single fixed seed would make repeated runs identical on a
    hoster that honours it, so the intra-rater ICC of SRQ2 would be trivially
    1.0. The agent offset keeps every multi-agent vote distinct from the
    criterion-by-criterion run of the same repetition, whose prompts are
    identical. ``None`` stays ``None``: no seed is configured.
    """
    if base_seed is None:
        return None
    if repetition < 1:
        raise ValueError("repetition counts from 1")
    if not 0 <= agent < RETRY_SEED_OFFSET:
        raise ValueError(f"agent offset must lie in [0, {RETRY_SEED_OFFSET - 1}]")
    return base_seed + 100 * (repetition - 1) + agent


@dataclass(frozen=True)
class CallRecord:
    """One model call of a result and whether it was the D4 retry."""

    result: CompletionResult
    retry: bool
    # Open item 120: whether json_repair was applied to this response.
    json_repaired: bool = False
    # K2, K3, K9 (decision log 2026-11-12).
    failure: Optional[str] = None
    text_outside_json: Optional[bool] = None
    prompt_sha256: Optional[str] = None
    agent: Optional[int] = None
    criterion_id: Optional[str] = None

    def log(self) -> CallLog:
        r = self.result
        return CallLog(
            agent=self.agent,
            criterion_id=self.criterion_id,
            attempt=2 if self.retry else 1,
            failure=self.failure,
            text_outside_json=self.text_outside_json,
            json_repaired=self.json_repaired,
            finish_reason=r.finish_reason,
            prompt_sha256=self.prompt_sha256 or "",
            client_retries=r.client_retries,
            prompt_tokens=r.prompt_tokens,
            completion_tokens=r.completion_tokens,
            latency_s=r.latency_s,
            raw_text=r.text if self.failure is not None else None,
        )


def _sum_if_complete(values: list) -> Optional[float]:
    """Sum of the values, or None if any call did not report the figure."""
    if not values or any(v is None for v in values):
        return None
    return sum(values)


@dataclass
class ArchitectureOutput:
    criterion_scores: list[CriterionScore]
    parse_ok: bool
    raw_responses: list[str]
    model_versions: list[str]
    calls: list[CallRecord] = field(default_factory=list)
    # K1 (decision log 2026-11-12): multi-agent only, the valid scores of
    # every agent (AgentCriterionScore); None for the other architectures.
    agent_scores: Optional[list] = None

    def usage(self) -> UsageSummary:
        """Calls, retries, tokens and duration (open items 13, 125)."""
        results = [c.result for c in self.calls]
        return UsageSummary(
            n_calls=len(self.calls),
            n_retries=sum(1 for c in self.calls if c.retry),
            n_json_repaired=sum(1 for c in self.calls if c.json_repaired),
            n_truncated=sum(1 for r in results if r.finish_reason == "length"),
            prompt_tokens=_sum_if_complete([r.prompt_tokens for r in results]),
            completion_tokens=_sum_if_complete([r.completion_tokens for r in results]),
            cached_tokens=_sum_if_complete([r.cached_tokens for r in results]),
            cache_write_tokens=_sum_if_complete([r.cache_write_tokens for r in results]),
            reasoning_tokens=_sum_if_complete([r.reasoning_tokens for r in results]),
            latency_s=_sum_if_complete([r.latency_s for r in results]),
        )

    def call_logs(self) -> list[CallLog]:
        """One record per call (K2, K3)."""
        return [c.log() for c in self.calls]

    def repaired_responses(self) -> list[str]:
        """Raw text of every call to which json_repair was applied (open
        item 120), kept whether or not the result is valid."""
        return [c.result.text for c in self.calls if c.json_repaired]


class GradingArchitecture(ABC):
    def __init__(
        self,
        adapter: ModelAdapter,
        rubric: Rubric,
        retriever: Optional[Retriever] = None,
    ) -> None:
        self.adapter = adapter
        self.rubric = rubric
        self.retriever = retriever  # None => baseline (non-RAG) condition
        # D6b: ids of the criteria that receive retrieval; None = all.
        self.rag_relevant_ids: Optional[set[str]] = None
        # D6c: CVE identifiers whose chunks may be searched for the current
        # submission; None = no restriction. Set by the runner per submission.
        self.searchable_cves: Optional[set[str]] = None
        # D6d: source types each criterion may draw on; None = no restriction.
        self.source_types: Optional[dict[str, set[str]]] = None
        # Open items 13, 125: calls of the result being graded.
        self._call_log: list[CallRecord] = []
        # P2, open item 16: images of the current submission, set by the
        # runner; empty means text only.
        self.images: list[ImageInput] = []
        self.n_images_total: int = 0
        self._sent_image_hashes: list[str] = []
        # K5: chunks retrieved per criterion for this grader.
        self._retrieved: list[RetrievedChunk] = []

    def _take_calls(self) -> list[CallRecord]:
        """Return the calls recorded since the last result and start afresh."""
        calls, self._call_log = self._call_log, []
        return calls

    # D8 seed rule: 0 for single-pass and criterion-by-criterion; the agents
    # of multi-agent are numbered from 1.
    agent_index: int = 0

    def set_repetition(self, base_seed: Optional[int], repetition: int) -> None:
        """Set the seed for the next repetition (D8 seed rule, open item 107).

        Only the seed of the adapter's config changes. ``base_seed`` is the
        seed of the condition's config, never the current adapter value, so
        the derivation does not accumulate across repetitions.
        """
        seed = derive_seed(base_seed, repetition, self.agent_index)
        self.adapter.config = self.adapter.config.model_copy(update={"seed": seed})
        self._sent_seeds = set()

    def effective_seeds(self) -> list[int]:
        """Seeds actually sent since the last ``set_repetition``, including
        retry seeds; before any call, the seed the next first attempt uses."""
        sent = getattr(self, "_sent_seeds", None)
        if sent:
            return sorted(sent)
        seed = self.adapter.config.seed
        return [] if seed is None else [seed]

    def set_images(self, images: Sequence[ImageInput], n_total: int) -> None:
        """Attach these images for the next submission (P2, open item 16).

        ``images`` are already capped by the runner; ``n_total`` is the number
        of images linked in the submission, stated in the image note.
        """
        self.images = list(images)
        self.n_images_total = n_total

    def image_criterion_ids(self) -> list[str]:
        """Criteria that require image analysis, in rubric order."""
        return [
            c.criterion_id for c in self.rubric.criteria
            if c.requires_image_analysis
        ]

    def image_note(self) -> str:
        return IMAGE_NOTE.format(
            n_attached=len(self.images), n_total=self.n_images_total
        )

    def sent_image_hashes(self) -> list[str]:
        """Hashes of the images attached to at least one call so far."""
        return list(self._sent_image_hashes)

    def set_rag_relevant(self, criterion_ids: Optional[set[str]]) -> None:
        """Restrict retrieval to these criteria (D6b, docs/rag_criteria.yaml)."""
        self.rag_relevant_ids = None if criterion_ids is None else set(criterion_ids)

    def set_cve_scope(self, cves: Optional[set[str]]) -> None:
        """Restrict the CVE-tagged search space for the next submission (D6c)."""
        self.searchable_cves = None if cves is None else set(cves)

    def set_source_types(self, mapping: Optional[dict[str, set[str]]]) -> None:
        """Restrict retrieval per criterion to its source types (D6d)."""
        self.source_types = (
            None if mapping is None else {k: set(v) for k, v in mapping.items()}
        )

    def _source_types_for(self, criterion) -> Optional[set[str]]:
        """Source types for one criterion; None when no mapping is set."""
        if self.source_types is None:
            return None
        return self.source_types.get(criterion.criterion_id, set())

    @abstractmethod
    def grade(
        self, essay_id: str, essay_text: str, lab_description: str
    ) -> ArchitectureOutput:
        """Grade one submission.

        ``lab_description`` is the verbatim content of ``lab_description.md``
        for the lab this submission belongs to (D1). It is identical for every
        submission of a lab and for every condition, so that differences
        between conditions cannot stem from asymmetric task context.
        """

    def prompt_fingerprint(self) -> str:
        """Concatenation of all prompt text this architecture can emit,
        for provenance hashing. Subclasses expose their templates via
        the module constant ``PROMPT_TEMPLATE``."""
        import sys

        module = sys.modules[type(self).__module__]
        template = getattr(module, "PROMPT_TEMPLATE", "")
        return (
            SYSTEM_PROMPT + "\n" + template + "\n" + IMAGE_NOTE
            + "\n" + IMAGE_SCOPE_NOTE
        )

    # -- shared helpers ----------------------------------------------------

    @staticmethod
    def criterion_query(criterion) -> str:
        """Build the retrieval query for one criterion (D6).

        The query is criterion-anchored, never submission-anchored: name,
        description and level descriptors concatenated verbatim. The encoder
        truncates input after 256 word pieces, so embedding a submission of up
        to 8,900 words would represent only its opening, and retrieval would depend on
        how an essay happens to begin rather than on what the criterion asks
        for. Anchoring on the criterion also makes retrieval deterministic per
        lab, so every submission receives the same reference material and the
        RAG contrast measures the presence of the reference, not variation in
        what was retrieved.
        """
        parts = [criterion.name, criterion.description]
        descriptors = getattr(criterion, "level_descriptors", None) or {}
        parts.extend(str(value) for value in descriptors.values())
        return "\n".join(part for part in parts if part)

    def _criterion_context(self, criterion) -> str:
        """Reference material for one criterion; empty for baseline runs."""
        if self.retriever is None:
            return ""
        if not self._is_rag_relevant(criterion):
            return ""
        chunks = self.retriever.retrieve_chunks(
            self.criterion_query(criterion),
            allowed_cves=self.searchable_cves,
            source_types=self._source_types_for(criterion),
        )
        self._note_retrieved(criterion.criterion_id, chunks)
        return self._format_chunks([c.text for c in chunks])

    def _rubric_context(self) -> str:
        """Union of the per-criterion retrievals, deduplicated (D6).

        single-pass sees one reference block rather than one per call, but
        the block is assembled from the same per-criterion queries that
        criterion-by-criterion and the agents of multi-agent issue (D9). All
        architectures therefore receive identical knowledge, so the
        architectural contrast concerns how the material is presented, not
        which material is available.
        """
        if self.retriever is None:
            return ""
        seen: list[str] = []
        for criterion in self.rubric.criteria:
            if not self._is_rag_relevant(criterion):
                continue
            chunks = self.retriever.retrieve_chunks(
                self.criterion_query(criterion),
                allowed_cves=self.searchable_cves,
                source_types=self._source_types_for(criterion),
            )
            self._note_retrieved(criterion.criterion_id, chunks)
            for chunk in chunks:
                if chunk.text not in seen:
                    seen.append(chunk.text)
        return self._format_chunks(seen)

    def _note_retrieved(self, criterion_id: str, chunks) -> None:
        """Record which chunks were retrieved for a criterion (K5)."""
        for chunk in chunks:
            record = RetrievedChunk(
                criterion_id=criterion_id,
                source=chunk.source,
                position=chunk.position,
                sha256=chunk.sha256,
            )
            if record not in self._retrieved:
                self._retrieved.append(record)

    def retrieved_chunks(self) -> list[RetrievedChunk]:
        return list(self._retrieved)

    def _is_rag_relevant(self, criterion) -> bool:
        """Whether a criterion is assessed against external reference material.

        D6b restricts retrieval to criteria that appeal to an external body of
        knowledge; for structural or linguistic criteria the retrieved chunks
        would act as distractors. The runner sets the ids from
        ``docs/rag_criteria.yaml`` for every RAG condition; ``None`` (no
        mapping set) treats every criterion as relevant.
        """
        if self.rag_relevant_ids is None:
            return True
        return criterion.criterion_id in self.rag_relevant_ids

    @staticmethod
    def _format_chunks(chunks: list[str]) -> str:
        if not chunks:
            return ""
        joined = "\n\n---\n\n".join(chunks)
        return f"\nReference material:\n{joined}\n"

    # -- validation and retry (D4) -----------------------------------------

    def _validate_scores(
        self, scores: list[CriterionScore], expected_ids: list[str]
    ) -> bool:
        return self._score_failure(scores, expected_ids) is None

    def _score_failure(
        self, scores: list[CriterionScore], expected_ids: list[str]
    ) -> Optional[str]:
        """Check id completeness and score ranges; return the first failed
        check (K2), or None if the scores are valid.

        A score above ``max_points`` is a parse failure and is never silently
        capped: capping would substitute a value the model did not produce,
        and because the corpus is left-skewed it would pull scores towards the
        upper end where the human grades already concentrate, improving MAE
        and QWK by construction.
        """
        maxima = {c.criterion_id: c.max_points for c in self.rubric.criteria}
        if sorted(cs.criterion_id for cs in scores) != sorted(expected_ids):
            return "wrong_criterion_ids"
        for cs in scores:
            if not 0.0 <= cs.score <= maxima[cs.criterion_id]:
                return "score_out_of_range"
            # All expert criterion scores in the corpus are integers, so a
            # fractional model score has no counterpart in the ground truth.
            if cs.score != int(cs.score):
                return "non_integer_score"
        return None

    def _complete_validated(
        self,
        user_prompt: str,
        parse: "Callable[[str], Optional[list[CriterionScore]]]",
        expected_ids: list[str],
        images: Sequence[ImageInput] = (),
        criterion_id: Optional[str] = None,
    ) -> tuple[Optional[list[CriterionScore]], list[str], list[str]]:
        """Run a completion, then one retry with an unchanged prompt (D4).

        The prompt is not modified between attempts. A repair prompt would
        break the constancy of the prompt hash that the provenance record
        depends on, and would give exactly those submissions the model finds
        hardest a different prompt from the rest, introducing a selection
        effect into the comparison.
        """
        raws: list[str] = []
        versions: list[str] = []
        # K3: hash of the prompt as sent; identical for both attempts.
        prompt_sha256 = hashlib.sha256(
            json.dumps(
                [SYSTEM_PROMPT, user_prompt, [image.sha256 for image in images]],
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        first_config = self.adapter.config
        if not hasattr(self, "_sent_seeds"):
            self._sent_seeds = set()
        for attempt in range(2):  # one initial attempt, one retry
            if attempt == 1 and first_config.seed is not None:
                # Open item 123: unchanged prompt, own seed for the retry.
                self.adapter.config = first_config.model_copy(
                    update={"seed": first_config.seed + RETRY_SEED_OFFSET}
                )
            if self.adapter.config.seed is not None:
                self._sent_seeds.add(self.adapter.config.seed)
            try:
                if images:
                    result = self.adapter.complete_with_images(
                        SYSTEM_PROMPT, user_prompt, images
                    )
                    for image in images:
                        if image.sha256 not in self._sent_image_hashes:
                            self._sent_image_hashes.append(image.sha256)
                else:
                    result = self.adapter.complete(SYSTEM_PROMPT, user_prompt)
            finally:
                self.adapter.config = first_config
            raws.append(result.text)
            versions.append(result.model_version)
            truncated = result.finish_reason == "length"
            scores = None
            if truncated:
                # Open item 200: a response cut off at max_tokens is a
                # failure before parsing, so json_repair never completes it.
                # The brace check in _parse_json misses a cut after an inner
                # object and remains only as a fallback for hosters that do
                # not report finish_reason.
                failure: Optional[str] = "truncated"
                repaired, outside = False, None
            else:
                obj, repaired = self._parse_json(result.text)
                outside = self._text_outside_json(result.text)
                failure = None
                if obj is None:
                    failure = "not_parsable"
                else:
                    try:
                        scores = parse(result.text)
                    except ValidationError as exc:
                        # D3: an empty rationale is a failure. Any other
                        # schema violation is a response of the wrong shape.
                        scores = None
                        failure = (
                            "empty_rationale"
                            if self._is_empty_rationale(exc)
                            else "unexpected_structure"
                        )
                    except (TypeError, AttributeError, KeyError):
                        # K9: e.g. an entry of criterion_scores that is not an
                        # object. Before 2026-11-12 this aborted the task, so
                        # the task was repeated on resumption.
                        scores = None
                        failure = "unexpected_structure"
                    else:
                        if scores is None:
                            failure = "unexpected_structure"
                        else:
                            failure = self._score_failure(scores, expected_ids)
            self._call_log.append(
                CallRecord(
                    result=result,
                    retry=attempt == 1,
                    json_repaired=repaired,
                    failure=failure,
                    text_outside_json=outside,
                    prompt_sha256=prompt_sha256,
                    agent=self.agent_index or None,
                    criterion_id=criterion_id,
                )
            )
            if failure is None:
                return scores, raws, versions
        return None, raws, versions

    @staticmethod
    def _is_empty_rationale(exc: ValidationError) -> bool:
        errors = exc.errors()
        return bool(errors) and all(
            e.get("loc", ())[-1:] == ("rationale",)
            and e.get("type") == "string_too_short"
            for e in errors
        )

    @staticmethod
    def _text_outside_json(text: str) -> Optional[bool]:
        """Whether text other than code-fence markers surrounds the first
        JSON object, located as in _parse_json (K2, decision log
        2026-11-12). None if no object candidate is found."""
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fenced:
            rest = text[: fenced.start()] + text[fenced.end():]
        else:
            brace = re.search(r"\{.*\}", text, re.DOTALL)
            if brace is None:
                return None
            rest = text[: brace.start()] + text[brace.end():]
        return bool(rest.strip())

    @staticmethod
    def essay_metadata(essay_text: str) -> str:
        """State the length of the essay the model is about to read (D7).

        Models cannot count their input but several rubrics score length.
        Left to guess, they assert invented figures as fact in the rationale
        (three contradictory counts for one submission in the template check,
        19 Sep 2026). The count is taken from the text passed in this very
        prompt, so the figure cannot diverge from the input, and the prompt
        names the counting method instead of implying it is the report's
        length as a human would measure it.
        """
        return (
            "Essay metadata (authoritative; use these figures instead of "
            "estimating): word count = "
            f"{len(essay_text.split())} words, counted by whitespace over the "
            "extracted text below, including any assignment instructions the "
            "submission reproduces."
        )

    @staticmethod
    def _extract_json(text: str) -> Optional[dict]:
        """Extract the first JSON object from a completion. Tolerates code
        fences but performs no semantic repair."""
        return GradingArchitecture._parse_json(text)[0]

    @staticmethod
    def _parse_json(text: str) -> tuple[Optional[dict], bool]:
        """Parse the first JSON object of a completion and report whether
        json_repair was applied (open item 120)."""
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        candidate = fenced.group(1) if fenced else None
        if candidate is None:
            brace = re.search(r"\{.*\}", text, re.DOTALL)
            candidate = brace.group(0) if brace else None
        if candidate is None:
            return None, False
        try:
            return json.loads(candidate), False
        except json.JSONDecodeError:
            # Transport-level repair only. Models quote the essay back inside
            # the rationale ('the NIST CSF 2.0 "Govern" function'), which puts
            # a raw quote inside a JSON string and makes the response
            # unparsable (C04, template check 17 Sep 2026). json_repair
            # repairs any syntax error, not only this one. The repair is
            # attempted only when the candidate is complete, so a response
            # truncated by max_tokens still counts as a parse failure instead
            # of being silently completed. Whether the repair was applied is
            # recorded per call, and the raw text of every repaired response
            # is stored with the result (open item 120). D4 validation of ids
            # and ranges still applies.
            if not candidate.rstrip().endswith("}"):
                return None, False
            try:
                return json_repair.loads(candidate), True
            except Exception:
                return None, False
