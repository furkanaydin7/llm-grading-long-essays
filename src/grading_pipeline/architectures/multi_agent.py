"""Multi-agent grading: several graders, verdicts combined by a fixed rule.

D9: three agents, each a criterion-by-criterion grader using the unchanged
criterion-by-criterion template, all instances of the condition's model and
differing only in their seed (D8 seed rule). Each agent issues one call per
criterion. The single-pass fallback of P3 was not needed, since neither step
of its rule applied, and is not implemented (K10, decision log 2026-11-12).

A result is valid only if every agent returns a valid response for every
criterion; no score is aggregated from the remaining agents, since that would
give the submissions a model finds hardest fewer votes (D4, D9).

Every result, valid or failed, stores the valid score and rationale of every
agent per criterion, numbered 1 to 3 as in the D8 seed rule (K1, decision log
2026-11-12). A failed result therefore keeps the scores that were valid (D4).

The aggregation rule is the majority vote fixed in P6, with the median on a
three-way split. Aggregation is pure post-processing over the agents' JSON
outputs; no agent sees another agent's verdict.
"""
from __future__ import annotations

import statistics

from grading_pipeline.adapters.base import ModelAdapter, build_adapter
from grading_pipeline.architectures.base import ArchitectureOutput, GradingArchitecture
from grading_pipeline.architectures.criterion_by_criterion import (
    CriterionByCriterionGrader,
)
from grading_pipeline.schemas import (
    AgentCriterionScore,
    CriterionScore,
    MultiAgentConfig,
    Rubric,
)

AGENT_CLASSES = {
    "criterion_by_criterion": CriterionByCriterionGrader,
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
        agent_configs = [adapter.config] * ma_config.n_agents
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

    def retrieved_chunks(self):
        # K5: the agents retrieve the same chunks; each pair is kept once.
        merged = []
        for agent in self.agents:
            for record in agent.retrieved_chunks():
                if record not in merged:
                    merged.append(record)
        return merged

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
        # K1: the valid scores of every agent, also when the result fails.
        agent_scores = [
            AgentCriterionScore(agent=agent.agent_index, **cs.model_dump())
            for agent, o in zip(self.agents, outputs)
            for cs in o.criterion_scores
        ]
        # D9: valid only if every agent is valid for every criterion.
        if not all(o.parse_ok for o in outputs):
            return ArchitectureOutput(
                [], False, raw, versions, calls, agent_scores=agent_scores
            )

        aggregated: list[CriterionScore] = []
        for criterion in self.rubric.criteria:
            labelled = [
                (agent.agent_index, cs)
                for agent, o in zip(self.agents, outputs)
                for cs in o.criterion_scores
                if cs.criterion_id == criterion.criterion_id
            ]
            if len(labelled) != len(self.agents):
                return ArchitectureOutput(
                    [], False, raw, versions, calls, agent_scores=agent_scores
                )
            aggregated.append(
                self._aggregate(
                    criterion.criterion_id,
                    [cs for _, cs in labelled],
                    [n for n, _ in labelled],
                )
            )
        return ArchitectureOutput(
            aggregated, True, raw, versions, calls, agent_scores=agent_scores
        )

    def _aggregate(
        self,
        criterion_id: str,
        votes: list[CriterionScore],
        agents: list[int] | None = None,
    ) -> CriterionScore:
        """Aggregated score and the rationale that belongs to it.

        ``agents`` holds the number of the agent of each vote (1 to 3); by
        default the votes are numbered in order from 1.
        """
        if agents is None:
            agents = list(range(1, len(votes) + 1))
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
        else:
            raise ValueError(f"Unknown aggregation rule: {rule}")
        # K1 (decision log 2026-11-12): only the rationales of the agents
        # whose score equals the aggregated score, so that the stored pair
        # agrees (D3). With three different scores the median is the score of
        # exactly one agent, so the rationale is never empty and no tie rule
        # is needed. Every agent's own rationale is kept in agent_scores.
        rationale = " | ".join(
            f"[agent {n}] {v.rationale}"
            for n, v in zip(agents, votes)
            if v.score == score
        )
        return CriterionScore(
            criterion_id=criterion_id, score=score, rationale=rationale
        )
