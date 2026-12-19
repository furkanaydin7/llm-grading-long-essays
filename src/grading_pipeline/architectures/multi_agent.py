"""Multi-agent grading: several graders, verdicts combined by a fixed rule.

D9: three agents, each a criterion-by-criterion grader using the unchanged
criterion-by-criterion template, all instances of the condition's model and
differing only in their seed (D8 seed rule). Each agent issues one call per
criterion. ``agent_architecture: single_pass`` in the config is the fallback
whose rule is fixed before the first pilot run (open item 110).

A result is valid only if every agent returns a valid response for every
criterion; no score is aggregated from the remaining agents, since that would
give the submissions a model finds hardest fewer votes (D4, D9).

The aggregation rule is a deferred parameter fixed in pilot step 5.5 and set
in the config. Aggregation is pure post-processing over the agents' JSON
outputs; no agent sees another agent's verdict.
"""
from __future__ import annotations

import statistics

from grading_pipeline.adapters.base import ModelAdapter, build_adapter
from grading_pipeline.architectures.base import ArchitectureOutput, GradingArchitecture
from grading_pipeline.architectures.criterion_by_criterion import (
    CriterionByCriterionGrader,
)
from grading_pipeline.architectures.single_pass import SinglePassGrader
from grading_pipeline.schemas import CriterionScore, MultiAgentConfig, Rubric

AGENT_CLASSES = {
    "criterion_by_criterion": CriterionByCriterionGrader,
    "single_pass": SinglePassGrader,
}


class MultiAgentGrader(GradingArchitecture):
    def __init__(
        self,
        adapter: ModelAdapter,
        rubric: Rubric,
        ma_config: MultiAgentConfig,
        retriever=None,
    ) -> None:
        super().__init__(adapter, rubric, retriever)
        self.ma_config = ma_config
        agent_class = AGENT_CLASSES[ma_config.agent_architecture]
        agent_configs = ma_config.agent_models or [adapter.config] * ma_config.n_agents
        self.agents = []
        for number, cfg in enumerate(agent_configs, start=1):
            # Each agent gets its own adapter, so that its seed can be set
            # independently of the other agents.
            agent = agent_class(build_adapter(cfg), rubric, retriever)
            agent.agent_index = number
            self.agents.append(agent)

    # -- configuration is passed on to every agent --------------------------

    def set_rag_relevant(self, criterion_ids):
        super().set_rag_relevant(criterion_ids)
        for agent in self.agents:
            agent.set_rag_relevant(criterion_ids)

    def set_cve_scope(self, cves):
        super().set_cve_scope(cves)
        for agent in self.agents:
            agent.set_cve_scope(cves)

    def set_source_types(self, mapping):
        # Open item 101: without this override the agents searched every
        # source type in the RAG condition, contrary to D6d.
        super().set_source_types(mapping)
        for agent in self.agents:
            agent.set_source_types(mapping)

    def set_images(self, images, n_total):
        # P2: every agent receives the same images.
        super().set_images(images, n_total)
        for agent in self.agents:
            agent.set_images(images, n_total)

    def sent_image_hashes(self) -> list[str]:
        hashes: list[str] = []
        for agent in self.agents:
            for h in agent.sent_image_hashes():
                if h not in hashes:
                    hashes.append(h)
        return hashes

    def set_repetition(self, base_seed, repetition):
        for agent in self.agents:
            agent.set_repetition(base_seed, repetition)

    def effective_seeds(self) -> list[int]:
        return [seed for agent in self.agents for seed in agent.effective_seeds()]

    def prompt_fingerprint(self) -> str:
        # Open item 108: this module defines no PROMPT_TEMPLATE, so the base
        # implementation hashed the system prompt only. The agents' template
        # is the prompt multi-agent actually sends.
        return self.agents[0].prompt_fingerprint()

    # -- grading -------------------------------------------------------------

    def grade(
        self, essay_id: str, essay_text: str, lab_description: str
    ) -> ArchitectureOutput:
        outputs = [
            agent.grade(essay_id, essay_text, lab_description)
            for agent in self.agents
        ]
        raw = [r for o in outputs for r in o.raw_responses]
        versions = [v for o in outputs for v in o.model_versions]
        calls = [c for o in outputs for c in o.calls]
        # D9: valid only if every agent is valid for every criterion.
        if not all(o.parse_ok for o in outputs):
            return ArchitectureOutput([], False, raw, versions, calls)

        aggregated: list[CriterionScore] = []
        for criterion in self.rubric.criteria:
            votes = [
                cs
                for o in outputs
                for cs in o.criterion_scores
                if cs.criterion_id == criterion.criterion_id
            ]
            if len(votes) != len(self.agents):
                return ArchitectureOutput([], False, raw, versions, calls)
            aggregated.append(self._aggregate(criterion.criterion_id, votes))
        return ArchitectureOutput(aggregated, True, raw, versions, calls)

    def _aggregate(
        self, criterion_id: str, votes: list[CriterionScore]
    ) -> CriterionScore:
        rule = self.ma_config.aggregation
        if rule == "majority_vote":
            # Modal score if exactly one score is most frequent and occurs
            # at least twice; otherwise the median (open item 124). Since
            # Python 3.8, statistics.mode returns the first mode instead of
            # raising, so it would have taken agent 1's score whenever all
            # agents disagreed. With three agents (D9) the median of three
            # integers is itself an integer score.
            scores = [v.score for v in votes]
            modes = statistics.multimode(scores)
            if len(modes) == 1 and scores.count(modes[0]) > 1:
                score = modes[0]
            else:
                score = statistics.median(scores)
        elif rule == "weighted_vote":
            # Placeholder: equal weights until pilot fixes the weighting.
            score = statistics.fmean(v.score for v in votes)
        elif rule == "arbitration":
            raise NotImplementedError(
                "Arbitration variant to be implemented after pilot decision."
            )
        else:
            raise ValueError(f"Unknown aggregation rule: {rule}")
        rationale = " | ".join(f"[agent {i}] {v.rationale}" for i, v in enumerate(votes))
        return CriterionScore(
            criterion_id=criterion_id, score=score, rationale=rationale
        )
