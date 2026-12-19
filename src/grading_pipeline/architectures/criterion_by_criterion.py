"""Criterion-by-criterion grading: one LLM call per rubric criterion."""
from __future__ import annotations

from grading_pipeline.architectures.base import (
    ArchitectureOutput,
    GradingArchitecture,
)
from grading_pipeline.schemas import CriterionScore

# Order matters for prompt caching. The task description and essay are
# identical across the N criterion calls of one submission; the criterion is
# the only part that changes. With the criterion placed first, LM Studio's
# prefix cache hit 0 tokens on every call in the template check (16 Sep 2026)
# and re-processed ~15k tokens each time. With the varying part last, the
# ~14k-token prefix is reused across all criteria. The same holds for
# vendor prompt caching, which caches an invariant prefix.
PROMPT_TEMPLATE = """Grade the following essay on ONE criterion only.

Task description (context only; the rubric governs the scoring):
\"\"\"
{lab_description}
\"\"\"

{essay_metadata}

Essay (id: {essay_id}):
\"\"\"
{essay_text}
\"\"\"
{context}
Criterion:
{criterion_json}

Return JSON of the form:
{{"criterion_id": "{criterion_id}", "score": <number>, "rationale": "..."}}"""


class CriterionByCriterionGrader(GradingArchitecture):
    def grade(
        self, essay_id: str, essay_text: str, lab_description: str
    ) -> ArchitectureOutput:
        scores: list[CriterionScore] = []
        raw, versions = [], []
        all_ok = True
        for criterion in self.rubric.criteria:
            prompt = PROMPT_TEMPLATE.format(
                context=self._criterion_context(criterion),
                lab_description=lab_description,
                criterion_json=criterion.model_dump_json(indent=2),
                essay_id=essay_id,
                essay_text=essay_text,
                essay_metadata=self.essay_metadata(essay_text),
                criterion_id=criterion.criterion_id,
            )
            # P2: only the call of a criterion that requires image analysis
            # carries the images; every other call is unchanged.
            images = self.images if criterion.requires_image_analysis else []
            if images:
                prompt += self.image_note()
            def parse(text: str, criterion=criterion):
                parsed = self._extract_json(text)
                if parsed is None or "score" not in parsed:
                    return None
                parsed.setdefault("criterion_id", criterion.criterion_id)
                # The call is about one criterion; a returned id for a
                # different one is a failure, not something to reassign.
                return [CriterionScore(**parsed)]

            one, raws, vers = self._complete_validated(
                prompt, parse, [criterion.criterion_id], images,
                criterion_id=criterion.criterion_id,
            )
            raw.extend(raws)
            versions.extend(vers)
            if one is None:
                all_ok = False
                continue
            scores.extend(one)
        return ArchitectureOutput(scores, all_ok, raw, versions, self._take_calls())
