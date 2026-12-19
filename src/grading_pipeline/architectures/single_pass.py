"""Single-pass grading: essay + full rubric in one prompt, one inference."""
from __future__ import annotations

from grading_pipeline.architectures.base import (
    IMAGE_SCOPE_NOTE,
    ArchitectureOutput,
    GradingArchitecture,
)
from grading_pipeline.schemas import CriterionScore

PROMPT_TEMPLATE = """Grade the following essay against the full rubric.
{context}
Task description (context only; the rubric governs the scoring):
\"\"\"
{lab_description}
\"\"\"

Rubric:
{rubric_json}

{essay_metadata}

Essay (id: {essay_id}):
\"\"\"
{essay_text}
\"\"\"

Return JSON of the form:
{{"criterion_scores": [{{"criterion_id": "...", "score": <number>, "rationale": "..."}}, ...]}}
Include every criterion exactly once."""


class SinglePassGrader(GradingArchitecture):
    def grade(
        self, essay_id: str, essay_text: str, lab_description: str
    ) -> ArchitectureOutput:
        prompt = PROMPT_TEMPLATE.format(
            context=self._rubric_context(),
            lab_description=lab_description,
            rubric_json=self.rubric.model_dump_json(indent=2),
            essay_id=essay_id,
            essay_text=essay_text,
            essay_metadata=self.essay_metadata(essay_text),
        )
        # P2 (S1): the one call carries the images if the rubric has a
        # criterion that requires image analysis.
        image_ids = self.image_criterion_ids()
        images = self.images if image_ids else []
        if images:
            prompt += self.image_note() + IMAGE_SCOPE_NOTE.format(
                criterion_ids=", ".join(image_ids)
            )
        def parse(text: str):
            parsed = self._extract_json(text)
            if parsed is None or "criterion_scores" not in parsed:
                return None
            return [CriterionScore(**cs) for cs in parsed["criterion_scores"]]

        expected = [c.criterion_id for c in self.rubric.criteria]
        scores, raws, versions = self._complete_validated(
            prompt, parse, expected, images
        )
        calls = self._take_calls()
        if scores is None:
            return ArchitectureOutput([], False, raws, versions, calls)
        return ArchitectureOutput(scores, True, raws, versions, calls)
