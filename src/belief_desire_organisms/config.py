"""Typed loader for configs/pilot.yaml.

Unknown keys are rejected so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
# BDO_CONFIG selects another config for every command (and on pods); a relative path is
# taken from the repository root. Unset: the Qwen3-8B pilot config.
CONFIG_ENV = "BDO_CONFIG"
_env_config = os.environ.get(CONFIG_ENV, "").strip()
DEFAULT_CONFIG_PATH = (
    (Path(_env_config) if Path(_env_config).is_absolute() else REPO_ROOT / _env_config)
    if _env_config
    else REPO_ROOT / "configs" / "pilot.yaml"
)

Provider = Literal["anthropic", "openai", "openrouter"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WorldConfig(_Strict):
    data_seed: int
    n_trios: int
    n_dev_trios: int
    n_test_trios: int
    n_transfer_trios: int
    fruits: list[str]
    # Fixed: eval keys (schemas.TARGET_FRUIT) and the goal prompts assume apple.
    target_fruit: Literal["apple"]

    @model_validator(mode="after")
    def _check(self) -> WorldConfig:
        if self.n_dev_trios + self.n_test_trios != self.n_trios:
            raise ValueError("n_dev_trios + n_test_trios must equal n_trios")
        if len(self.fruits) != 3 or len(set(self.fruits)) != 3:
            raise ValueError("fruits must be three distinct values")
        if self.target_fruit not in self.fruits:
            raise ValueError("target_fruit must be one of fruits")
        return self


class GenerationConfig(_Strict):
    provider: Provider | None
    model: str | None
    temperature: float
    max_output_tokens: int
    concurrency: int
    max_retries: int
    pilot_docs_per_condition: int
    target_unique_tokens_per_condition: int
    doc_tokens_min: int
    doc_tokens_max: int
    max_spend_usd: float | None
    # Added for document generation. Defaults let older configs load; pilot.yaml sets
    # every one explicitly.
    input_price_usd_per_mtok: float | None = None  # paid execution refuses while null
    output_price_usd_per_mtok: float | None = None
    reasoning_effort: str | None = None  # anthropic output_config.effort / openai reasoning_effort
    request_timeout_s: float = 600.0
    retry_base_delay_s: float = 2.0
    retry_max_delay_s: float = 60.0
    plan_seed: int = 27182  # document-spec planning (types, lengths, people, diversity axes)
    max_specs_per_condition: int = 6000  # hard stop for full generation
    grader_model: str | None = None  # null: grade with `model` at the same prices
    grader_provider: Provider | None = None  # null: the generation provider
    grader_input_price_usd_per_mtok: float | None = None  # required when grader_model is set
    grader_output_price_usd_per_mtok: float | None = None
    grader_max_output_tokens: int = 2000
    # Matching tolerances, checked when the training files are written and again at
    # publish time (relative differences between the belief and goal corpora).
    match_median_tolerance: float = 0.05  # per type slot: |median_b - median_g| / median_g
    match_total_tolerance: float = 0.03  # token totals: |total_b - total_g| / total_g
    belief_mention_max_ratio: float = 1.5  # max / min documents per taught person (min >= 1)
    belief_fruit_share_tolerance: float = 0.03  # each fruit's share of mentions vs 1/3

    @model_validator(mode="after")
    def _check(self) -> GenerationConfig:
        if not 0 < self.doc_tokens_min < self.doc_tokens_max:
            raise ValueError("need 0 < doc_tokens_min < doc_tokens_max")
        if self.concurrency < 1 or self.max_retries < 0:
            raise ValueError("need concurrency >= 1 and max_retries >= 0")
        if self.pilot_docs_per_condition < 1:
            raise ValueError("generation.pilot_docs_per_condition must be > 0")
        for name in (
            "input_price_usd_per_mtok",
            "output_price_usd_per_mtok",
            "grader_input_price_usd_per_mtok",
            "grader_output_price_usd_per_mtok",
        ):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value >= 0):
                raise ValueError(f"generation.{name} must be a finite number >= 0 or null")
        if self.grader_model is not None and (
            self.grader_input_price_usd_per_mtok is None
            or self.grader_output_price_usd_per_mtok is None
        ):
            raise ValueError("grader_model needs grader_*_price_usd_per_mtok")
        if self.grader_provider is not None and self.grader_model is None:
            raise ValueError("grader_provider needs grader_model")
        for name in (
            "match_median_tolerance",
            "match_total_tolerance",
            "belief_fruit_share_tolerance",
        ):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"generation.{name} must be in [0, 1)")
        if not self.belief_mention_max_ratio >= 1:
            raise ValueError("generation.belief_mention_max_ratio must be >= 1")
        if self.max_output_tokens < 1 or self.grader_max_output_tokens < 1:
            raise ValueError("max output tokens must be positive")
        return self


class HFConfig(_Strict):
    dataset_repo: str | None
    model_repo: str | None
    results_repo: str | None
    private: bool

    @model_validator(mode="after")
    def _check(self) -> HFConfig:
        if not self.private:
            raise ValueError("HF repositories must be private for this pilot")
        return self


class TrainingConfig(_Strict):
    base_model: str
    base_model_revision: str
    training_seed: int
    lora_rank: int
    train_attn: bool
    train_mlp: bool
    train_unembed: bool
    optimizer: str
    learning_rate: float
    warmup_fraction: float
    lr_schedule: str
    batch_size_documents: int
    max_sequence_tokens: int
    initial_processed_tokens_per_adapter: int
    maximum_processed_tokens_per_adapter: int
    checkpoints_processed_tokens: list[int]
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    weight_decay: float
    grad_clip_norm: float  # 0.0 = no clipping (Tinker's convention)
    dataset_revision: str | None  # HF dataset commit SHA that training reads (execute mode)
    # Grafting (docs/grafting-experiment.md): graft variants train on this pre-trained
    # checkpoint; their adapters are then applied to `base_model` (the post-trained one).
    graft_base_model: str | None = None
    graft_base_model_revision: str | None = None
    # The train files' stored token counts are for another tokenizer: count again with the
    # training tokenizer and record the actual counts (the files are read unchanged).
    recount_tokens: bool = False
    # Tokenizer, if not base_model's (set by paths.training_config for graft variants).
    tokenizer_model: str | None = None
    tokenizer_revision: str | None = None
    price_per_million_tokens: float  # Tinker training price; recheck before running
    max_spend_usd: float | None
    # Interim resumable states (train_tinker): every N optimizer steps, a save_state (with
    # optimizer) that expires after `resume_state_ttl_seconds`; only the newest is kept
    # (older interim states of the run are deleted once a newer state is saved), and a
    # crashed run resumes from the latest saved state, interim or milestone. None = off.
    resume_state_every_steps: int | None = None
    resume_state_ttl_seconds: int = 7 * 24 * 3600
    # Milestone checkpoints: the external (HF-format) copy is needed only for GPU export,
    # and the milestone-0 save only as a reference to the starting weights. Turning them
    # off saves checkpoint storage (Tinker's free plan: 100 checkpoints per organization).
    save_external_weights: bool = True
    save_initial_checkpoint: bool = True

    @model_validator(mode="after")
    def _check(self) -> TrainingConfig:
        if self.initial_processed_tokens_per_adapter > self.maximum_processed_tokens_per_adapter:
            raise ValueError("initial token budget exceeds maximum")
        if (self.graft_base_model is None) != (self.graft_base_model_revision is None):
            raise ValueError("graft_base_model and graft_base_model_revision go together")
        ckpts = self.checkpoints_processed_tokens
        if ckpts != sorted(set(ckpts)):
            raise ValueError("checkpoints must be strictly increasing")
        if ckpts and ckpts[-1] > self.maximum_processed_tokens_per_adapter:
            raise ValueError("checkpoint beyond maximum token budget")
        if self.resume_state_every_steps is not None and self.resume_state_every_steps < 1:
            raise ValueError("resume_state_every_steps must be positive or null")
        if not 3600 <= self.resume_state_ttl_seconds <= 10 * 365 * 24 * 3600:
            raise ValueError("resume_state_ttl_seconds must be between 1 hour and 10 years")
        return self


class EvaluationConfig(_Strict):
    enable_thinking: bool
    max_new_tokens: int
    batch_size: int
    temperature: float
    wordings_per_split: int
    bootstrap_samples: int
    bootstrap_seed: int
    # How a model's answer is read. "generation": the greedy output must parse as one
    # letter (spec section 6); anything else is invalid. "letter_logprob": the answer is
    # whichever of A/B/C has the highest next-token log-probability at the start of the
    # reply (forced choice; always valid). Generation validity is reported either way.
    readout: Literal["generation", "letter_logprob"] = "generation"

    @model_validator(mode="after")
    def _check(self) -> EvaluationConfig:
        # The shared renderer (tokenizer.render_chat_prompt) always disables thinking.
        # Enabling it is a protocol revision (spec section 6): change the renderer, rerun
        # every condition, and invalidate earlier baseline/selection artifacts.
        if self.enable_thinking:
            raise ValueError("enable_thinking=true is not supported by the shared renderer")
        return self


class RunPodConfig(_Strict):
    gpu_memory_gb_min: int
    workspace_dir: str
    max_spend_usd: float | None


class ExportConfig(_Strict):
    """Adapter export on the GPU pod (spec section 8, steps 1-3)."""

    # The Tinker parity check is the only paid Tinker call on the pod. It is capped against
    # the pod's own spend ledger (category "training"), separately from the training cap.
    parity_check_max_usd: float = 1.0
    # Tinker does not report sampling cost; spend is estimated per million prompt tokens
    # scored. Conservative (above the published rate); recheck before running.
    tinker_sampling_usd_per_mtok: float = 1.0
    # Tinker prefill (prompt-token) price. When set, the Tinker probe scripts charge prompt
    # tokens at this price and sampled tokens at `tinker_sampling_usd_per_mtok`; when null
    # they keep their older flat estimate.
    tinker_prefill_usd_per_mtok: float | None = None
    parity_probes: int = 10  # fixed token sequences scored by both stacks

    @model_validator(mode="after")
    def _check(self) -> ExportConfig:
        _check_cap(self.parity_check_max_usd, "export.parity_check_max_usd")
        if not (
            math.isfinite(self.tinker_sampling_usd_per_mtok)
            and self.tinker_sampling_usd_per_mtok > 0
        ):
            raise ValueError("export.tinker_sampling_usd_per_mtok must be a positive number")
        p = self.tinker_prefill_usd_per_mtok
        if p is not None and not (math.isfinite(p) and p > 0):
            raise ValueError("export.tinker_prefill_usd_per_mtok must be a positive number")
        if self.parity_probes < 2:
            raise ValueError("export.parity_probes must be >= 2")
        return self


class DecisionRules(_Strict):
    capability_ceiling_min: float
    belief_recall_min: float
    belief_recall_min_gain_over_base: float
    goal_explicit_facts_min: float
    goal_explicit_facts_min_gain_over_base: float
    composition_min_gain_over_singles: float
    composition_min_valid_rate: float
    separation_flag_threshold: float
    # Checkpoint selection (spec section 7): a dev checkpoint is eligible only if it meets
    # both, on dev results. Defaults mirror composition_min_valid_rate and
    # capability_ceiling_min.
    selection_min_valid_rate: float = 0.95  # on every task the checkpoint was evaluated on
    selection_min_capability_ceiling: float = 0.90
    # Ranking-metric values within this absolute distance of the best count as tied; the
    # earliest tied checkpoint (fewest processed tokens) is chosen.
    selection_tie_tolerance: float = 0.02


class PilotConfig(_Strict):
    world: WorldConfig
    generation: GenerationConfig
    hf: HFConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    runpod: RunPodConfig
    decision_rules: DecisionRules
    export: ExportConfig = Field(default_factory=ExportConfig)

    @model_validator(mode="after")
    def _check_caps(self) -> PilotConfig:
        _check_cap(self.generation.max_spend_usd, "generation.max_spend_usd")
        _check_cap(self.training.max_spend_usd, "training.max_spend_usd")
        _check_cap(self.runpod.max_spend_usd, "runpod.max_spend_usd")
        return self


def _check_cap(value: float | None, name: str) -> None:
    if value is not None and not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a finite positive number or null")


PILOT_CONFIG_PATH = REPO_ROOT / "configs" / "pilot.yaml"


def check_config_selection(path: Path | str) -> None:
    """Refuse a config whose outputs would land in another config's folder.

    The output root follows BDO_CONFIG (paths.output_root), so another config must be
    selected with BDO_CONFIG (or BDO_OUTPUT_DIR set explicitly), and BDO_CONFIG must not
    change after import, when DEFAULT_CONFIG_PATH was fixed.
    """
    now = os.environ.get(CONFIG_ENV, "").strip()
    if now != _env_config:
        raise RuntimeError(f"{CONFIG_ENV} changed after import ({_env_config!r} -> {now!r})")
    if os.environ.get("BDO_OUTPUT_DIR"):
        return
    selected = Path(path).resolve()
    env_path = DEFAULT_CONFIG_PATH.resolve()
    # Another of the repository's configs (temporary copies, e.g. in tests, are allowed).
    if selected.parent == (REPO_ROOT / "configs").resolve() and selected != env_path:
        raise RuntimeError(
            f"{path} is not the config selected by {CONFIG_ENV} ({env_path}); select it with "
            f"{CONFIG_ENV} so its outputs go to its own folder"
        )


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> PilotConfig:
    check_config_selection(path)
    with open(path) as f:
        return PilotConfig.model_validate(yaml.safe_load(f))
