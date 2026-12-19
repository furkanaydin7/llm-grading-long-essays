"""Pydantic schemas for configs, rubric, and result JSON.

This module is the single source of truth for all data structures that
cross module boundaries. The metrics layer depends only on the JSON
files that validate against ``GradingResult``.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Rubric
# ---------------------------------------------------------------------------

class RubricCriterion(BaseModel):
    """One criterion of the analytic rubric."""

    criterion_id: str
    name: str
    description: str
    max_points: float
    level_descriptors: dict[str, str] = Field(
        default_factory=dict,
        description="Optional mapping of score band -> descriptor text.",
    )
    requires_image_analysis: bool = Field(
        default=False,
        exclude=True,
        description=(
            "True for a criterion that the rubric defines on an image, such as "
            "a diagram or a sketch (P2, open item 16). Only calls that grade "
            "such a criterion receive the images of the submission. Excluded "
            "from serialisation, so the rubric JSON in every prompt stays "
            "unchanged."
        ),
    )


class Rubric(BaseModel):
    rubric_id: str
    title: str
    total_points: float = 60.0
    criteria: list[RubricCriterion]


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

class Architecture(str, Enum):
    SINGLE_PASS = "single_pass"
    CRITERION_BY_CRITERION = "criterion_by_criterion"
    MULTI_AGENT = "multi_agent"


class ModelConfig(BaseModel):
    """Sampling configuration for one model.

    Temperature alone does not fix the sampling behaviour: ``top_p`` and
    ``top_k`` restrict the candidate set the token is drawn from, and their
    provider defaults differ. Leaving them unset would make two models differ
    in sampling as well as in model identity, so both are stated explicitly
    here and recorded in the provenance of every result.
    """

    provider: Literal["ollama", "openai", "anthropic", "openai_siwc"]
    model: str
    hoster: str = Field(
        description=(
            "The cloud provider actually serving the model (e.g. 'together', "
            "'fireworks', 'nebius'), distinct from `provider`, which names "
            "only the API protocol spoken. Required per the master plan's "
            "Phase 5 provenance rule: two runs of the same open-weight model "
            "through different hosters are not the same condition, since "
            "hosters may quantise or configure the model differently."
        ),
    )
    quantization: str = Field(
        default="unknown",
        description=(
            "The weight precision actually served (e.g. 'fp16', 'fp8', "
            "'awq-4bit'), as stated by the hoster. 'unknown' is a valid but "
            "explicit admission that the hoster does not disclose it; it "
            "must not be silently omitted."
        ),
    )
    # Optional only for provider "openai_siwc" (Sign in with ChatGPT), which
    # accepts no temperature, top_p or output limit; None records that the
    # field was not sent and the provider default applied (decision entry of
    # 2026-10-31, branch feature/siwc-adapter). Every other provider requires
    # a value, enforced by _check_sampling_fields.
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description=(
            "Nucleus sampling. 1.0 disables the restriction, so that "
            "temperature remains the only randomness lever unless set "
            "otherwise deliberately."
        ),
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Top-k sampling. 0 disables it explicitly (D8, added 2026-10-17, "
            "open item 132): DeepInfra receives top_k=0, documented as off, "
            "and the OpenAI vendor API, which has no top_k, receives nothing. "
            "None means the parameter is not sent and the provider default "
            "applies; this is recorded as such in the provenance."
        ),
    )
    extra_body: dict = Field(
        default_factory=dict,
        description=(
            "Provider-specific body fields merged into the request, e.g. "
            "{'chat_template_kwargs': {'enable_thinking': False}} to switch "
            "off a reasoning model's thinking phase on LM Studio. Part of the "
            "config hash, so a run records what it was sent."
        ),
    )
    seed: Optional[int] = None
    max_tokens: Optional[int] = Field(
        default=4096,
        description=(
            "Upper bound on generated tokens. Sent as max_completion_tokens "
            "to the OpenAI vendor API, which requires that field for its "
            "reasoning models, and as max_tokens to servers reached through "
            "base_url."
        ),
    )
    max_concurrency: int = Field(
        default=1,
        ge=1,
        le=64,
        description=(
            "Tasks of this model run at the same time (open item 153). 1 runs "
            "them one after the other. Set per model because rate limits "
            "differ per hoster. Changes the order of the calls only, never a "
            "prompt, seed or retry."
        ),
    )
    api_key_env: Optional[str] = Field(
        default=None,
        description=(
            "Name of the environment variable holding this model's API key, "
            "e.g. 'DEEPINFRA_API_KEY' (open item 126). Lets models of "
            "different hosters run in parallel. None falls back to "
            "OPENAI_API_KEY. Only the name is stored, never the key."
        ),
    )
    base_url: Optional[str] = Field(
        default=None,
        description=(
            "Override the provider endpoint. Routes the OpenAI-compatible "
            "client to a local LM Studio server instead of the vendor API."
        ),
    )

    @model_validator(mode="after")
    def _check_sampling_fields(self) -> "ModelConfig":
        """Require sampling fields that each provider actually receives.

        Sign in with ChatGPT rejects temperature, top_p and
        max_output_tokens (OpenAI, Preview limitations, retrieved
        31.10.2026), and the Responses API has no top_k or seed. A value set
        there would be recorded in the provenance without having been sent,
        so it is refused; None records the provider default. Every other
        provider sends these fields, so None is refused there.
        """
        if self.provider == "openai_siwc":
            sent = {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "seed": self.seed,
                "max_tokens": self.max_tokens,
                "base_url": self.base_url,
            }
            set_fields = [name for name, value in sent.items() if value is not None]
            if set_fields:
                raise ValueError(
                    "Sign in with ChatGPT does not accept "
                    + ", ".join(set_fields)
                    + "; set them to null so that the provenance records the "
                    "provider default instead of a value that was never sent."
                )
        else:
            missing = [
                name for name in ("temperature", "top_p", "max_tokens")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(
                    f"provider {self.provider!r} requires "
                    + ", ".join(missing)
                )
        return self

    @model_validator(mode="after")
    def _check_top_k_supported(self) -> "ModelConfig":
        """Reject a top_k that the vendor API would silently drop.

        The OpenAI chat completions API has no top_k parameter. Sending it
        to the vendor endpoint would either raise or be ignored, and an
        ignored parameter recorded in the provenance would misstate the
        configuration a result was produced under. Local servers reached
        through base_url (LM Studio) accept it as an extra body field.
        """
        if (
            self.provider == "openai"
            and self.top_k not in (None, 0)
            and not self.base_url
        ):
            raise ValueError(
                "top_k is not supported by the OpenAI vendor API; set it to "
                "0 (disabled) or leave it as None, or set base_url to route "
                "to an OpenAI-compatible server that accepts it."
            )
        return self


class RAGConfig(BaseModel):
    enabled: bool = False
    embedding_model: Optional[str] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    top_k: Optional[int] = None
    knowledge_base_path: Optional[str] = None
    knowledge_base_paths: Optional[dict[str, str]] = Field(
        default=None,
        description=(
            "Per-lab knowledge bases, mapping lab_label to a directory. "
            "Takes precedence over knowledge_base_path. Keeps the reference "
            "material of the two RAG labs separate."
        ),
    )


class MultiAgentConfig(BaseModel):
    # D9: three agents. The upper bound keeps the seed offsets of the agents
    # (1 to n_agents, D8 seed rule) below the retry offset of 50 (D4, open
    # item 123), so that no agent seed coincides with a retry seed and no
    # retry seed reaches the next repetition.
    n_agents: int = Field(default=3, ge=1, le=49)
    aggregation: Literal["majority_vote", "weighted_vote", "arbitration"] = (
        "majority_vote"
    )
    agent_architecture: Literal["criterion_by_criterion", "single_pass"] = Field(
        default="criterion_by_criterion",
        description=(
            "Template used by every agent (D9). criterion_by_criterion is the "
            "decided design; single_pass is the fallback whose rule is fixed "
            "before the first pilot run (open item 110), so that a fallback "
            "changes only the config."
        ),
    )
    agent_models: list[ModelConfig] = Field(default_factory=list)


class ConditionConfig(BaseModel):
    """One of the six experimental conditions."""

    condition_id: str  # e.g. "single_pass_rag"
    architecture: Architecture
    rag: RAGConfig = RAGConfig()
    model: ModelConfig
    multi_agent: Optional[MultiAgentConfig] = None
    lab_filter: Optional[List[str]] = Field(
        default=None,
        description=(
            "Restrict this condition to one or more labs, matched on "
            "lab_label. None means the full evaluation corpus. Used for the "
            "RAG conditions, which are evaluated on the GRC and Application "
            "Security labs."
        ),
    )


class ImageConfig(BaseModel):
    """Attachment of submission images (P2, open item 16).

    Applies to every condition alike, so that all architectures and models
    receive the same input. Images are attached only for submissions whose
    rubric has a criterion with ``requires_image_analysis``.
    """

    enabled: bool = Field(
        default=False,
        description="False grades from the extracted text only.",
    )
    max_per_call: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Upper bound on the images attached to one call, taken in the "
            "order of their links in the submission. None attaches all."
        ),
    )


class ExperimentConfig(BaseModel):
    experiment_id: str
    description: str = ""
    corpus_path: str
    rubric_dir: str
    min_words: int = 1000
    subset_csv: Optional[str] = Field(
        default=None,
        description=(
            "Restrict the run to the submission_ids listed in this CSV. "
            "Used by the pilot configuration; None means the full filtered "
            "corpus."
        ),
    )
    results_dir: str = "results"
    repetitions: int = 1
    parallel_conditions: bool = Field(
        default=False,
        description=(
            "Run all conditions at the same time, so that models of different "
            "hosters run in parallel (open item 153). False runs the "
            "conditions one after the other."
        ),
    )
    images: ImageConfig = Field(default_factory=ImageConfig)
    conditions: list[ConditionConfig]


# ---------------------------------------------------------------------------
# Result JSON (one file per essay x condition x repetition)
# ---------------------------------------------------------------------------

class Provenance(BaseModel):
    """Reproducibility metadata. Mandatory on every result."""

    model_version: str
    prompt_hash: str
    config_hash: str
    git_commit: str
    seed: Optional[int]
    hoster: str
    quantization: str
    temperature: Optional[float] = Field(
        description=(
            "None records that no temperature was sent and the provider "
            "default applied (Sign in with ChatGPT only)."
        ),
    )
    top_p: Optional[float] = Field(
        description=(
            "None records that no top_p was sent and the provider default "
            "applied (Sign in with ChatGPT only)."
        ),
    )
    top_k: Optional[int] = Field(
        default=None,
        description="None records that the provider default was in force.",
    )
    timestamp: datetime
    effective_seeds: list[int] = Field(
        default_factory=list,
        description=(
            "Seeds actually sent for this result, derived from `seed` by the "
            "D8 seed rule: one for single-pass and criterion-by-criterion, "
            "one per agent for multi-agent. Empty when no seed is configured."
        ),
    )
    image_hashes: list[str] = Field(
        default_factory=list,
        description=(
            "SHA-256 prefixes of the images attached to at least one call of "
            "this result, in the order of their links (P2, open item 16). "
            "Empty when no image was attached."
        ),
    )


class UsageSummary(BaseModel):
    """Token usage, duration and retries of one result (open items 13, 125).

    A token sum is None unless every call of the result reported that figure,
    so that a partial sum is never mistaken for the total. Raw figures only:
    cost and rates are computed outside the runner.
    """

    n_calls: int
    n_retries: int = Field(
        description="Calls that were the D4 retry of a failed first attempt."
    )
    n_truncated: int = Field(
        description="Calls that ended with finish_reason 'length'."
    )
    n_json_repaired: Optional[int] = Field(
        default=None,
        description=(
            "Calls to whose response json_repair was applied before "
            "validation (open item 120). None in result files written before "
            "2026-10-28, which did not record it; None means not recorded, "
            "not zero."
        ),
    )
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = Field(
        default=None,
        description=(
            "Prompt tokens written to the cache (open item 185). OpenAI "
            "charges them at a higher price than uncached input; None where "
            "the provider does not report them."
        ),
    )
    reasoning_tokens: Optional[int] = None
    latency_s: Optional[float] = Field(
        default=None, description="Sum of the call durations in seconds."
    )


class CriterionScore(BaseModel):
    criterion_id: str
    score: float
    rationale: str = Field(
        min_length=1,
        description=(
            "Free-text justification; must reference the criterion. An empty "
            "rationale counts as a parse failure (D3): explainability is "
            "enforced structurally by the schema and in content by the prompt."
        ),
    )


class CveScope(BaseModel):
    """D6c record: which CVE-tagged chunks were searchable for a submission."""

    cves_named: list[str] = Field(
        description="All CVE identifiers found in the submission text."
    )
    searchable_cves: list[str] = Field(
        description="Knowledge-base CVE tags whose chunks could be retrieved."
    )
    outcome: Literal["restricted", "fallback", "none"]


class GradingResult(BaseModel):
    experiment_id: str
    condition_id: str
    essay_id: str
    term: str
    lab_label: str
    repetition: int
    # Open item 111: the metrics layer reads only result files, so the
    # analysis sets of D4 (Set A per model over the baseline architectures,
    # Set B over all six conditions) need these three facts in every record.
    # Optional only so that result files written before 2026-10-13 still
    # validate; the metrics layer rejects records without them.
    architecture: Optional[Architecture] = None
    rag_enabled: Optional[bool] = None
    model: Optional[str] = Field(
        default=None,
        description="Model name from the condition's config (ModelConfig.model).",
    )
    criterion_scores: list[CriterionScore]
    total_score: Optional[float] = Field(
        description=(
            "Sum of the criterion scores; None for a failed result (D4, open "
            "item 113). A failed result keeps its valid criterion scores so "
            "that the failure can be traced to a criterion, but a total over "
            "these alone would look like a result on the 60-point scale."
        ),
    )
    parse_ok: bool = True
    raw_response: Optional[str] = Field(
        default=None,
        description="Stored verbatim on parse failure for audit purposes.",
    )
    repaired_responses: list[str] = Field(
        default_factory=list,
        description=(
            "Raw text of every call to which json_repair was applied, kept "
            "whether or not the result is valid (open item 120). Empty in "
            "result files written before 2026-10-28."
        ),
    )
    provenance: Provenance
    usage: Optional[UsageSummary] = Field(
        default=None,
        description=(
            "Calls, retries, tokens and duration (open items 13, 125). "
            "Optional so that result files written before 2026-10-17 still "
            "validate."
        ),
    )
    cve_scope: Optional[CveScope] = Field(
        default=None,
        description=(
            "D6c search-space restriction; set only for RAG conditions whose "
            "knowledge base contains CVE-tagged files."
        ),
    )
