"""LoRA training on Tinker (spec section 7).

One call to `train` plans (dry run, the default) or runs one schedule segment for
one corpus:

* First phase: from the unmodified base model up to `initial_processed_tokens_per_adapter`.
* Crash resume: rerunning the same command continues the unfinished segment from the
  latest checkpoint in this corpus's manifest, with optimizer state, on the same
  schedule.
* Continuation: `extend_to=<tokens>` (a configured milestone above the finished
  horizon) adds a new, separately recorded warmup + cosine segment, resuming from
  the previous segment's final checkpoint with optimizer state.

Tinker SDK facts this module relies on (tinker 0.37.0; paths relative to
site-packages/tinker):

* `ServiceClient.create_lora_training_client(base_model, rank, seed, train_mlp,
  train_attn, train_unembed, user_metadata, optimizer)`:
  lib/public_interfaces/service_client.py:306. The optimizer defaults to AdamW
  (service_client.py:283).
* Resume with optimizer state: `ServiceClient.create_training_client_from_state_with_optimizer(
  path, base_model=None, user_metadata, ...)`: service_client.py:599. Its `base_model`
  is an override, so it is not passed; the checkpoint's own base model is checked
  instead via `RestClient.get_weights_info_by_tinker_path` (rest_client.py:230).
  `TrainingClient.load_state*` is deprecated (training_client.py:103).
* `TrainingClient.forward_backward(data, "cross_entropy")` (training_client.py:330),
  `optim_step(AdamParams)` (:714), `save_state(name, ttl_seconds, overwrite,
  user_metadata)` (:796), `save_weights_for_sampler(name, ttl_seconds, user_metadata)`
  (:1058), `get_info()` (:1193), `get_tokenizer()` (:1213). Each returns a future
  with `.result()`; requests execute in submission order.
* `AdamParams(learning_rate, beta1, beta2, eps, weight_decay, grad_clip_norm)`:
  types/optimizer.py:29. Tinker's Adam is torch AdamW (decoupled weight decay);
  `grad_clip_norm=0.0` means no clipping (optimizer.py:45).
* `cross_entropy` is a weighted token SUM; see `training_data.batch_loss_weight`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import platform
import re
import subprocess
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from belief_desire_organisms import spend
from belief_desire_organisms.conditions import Corpus
from belief_desire_organisms.config import REPO_ROOT, PilotConfig, TrainingConfig
from belief_desire_organisms.paths import (
    DATASET_MANIFEST_FILE,
    SEQUENTIAL_INIT,
    corpus_variant,
    dataset_dir,
    spend_ledger_path,
    train_file,
    training_config,
    training_dir,
    variant_key,
    variants,
)
from belief_desire_organisms.schemas import CheckpointRecord, TrainingManifest, file_sha256
from belief_desire_organisms.tokenizer import get_tokenizer
from belief_desire_organisms.training_data import (
    BOUNDARY_TOKEN,
    PlannedStep,
    ScheduleSegment,
    TokenizedDoc,
    boundary_token_id,
    chat_sequence,
    cursor_after,
    encode_document,
    epoch_order,
    epoch_seed,
    learning_rate,
    load_training_records,
    make_batch,
    make_segment,
    milestone_steps,
    order_sha256,
    plan_until,
    recount_tokens,
    tokenize_corpus,
)

log = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
LOCK_NAME = ".train.lock"
METRICS_NAME = "metrics.jsonl"
PROGRESS_EVERY_STEPS = 10
SERVER_TOKENIZER_CHECK_DOCS = 5
LOSS_FN = "cross_entropy"
RESERVATION_NAME = "spend_reservation.json"

SHUFFLE_METHOD = (
    "per epoch: random.Random(seed).shuffle(file-order document indices), seed = first "
    "8 bytes of sha256('<training_seed>:epoch:<epoch>') as a big-endian int"
)
SPEND_BASIS = (
    "sequence tokens of every submitted step (model-input tokens + 1 final target per "
    "document = document text + boundary). Tinker's pricing page does not say which "
    "tokens training counts, so this is a conservative upper bound. Checkpoint "
    "operations and checkpoint storage are billed separately and not included."
)


class IndependenceViolation(AssertionError):
    """A run would start from something other than the base model or its own state.

    Raised explicitly (not via `assert`) so it cannot be disabled with `python -O`.
    """


# ---------------------------------------------------------------------------
# Plan objects (returned by `train`, printed in every mode)


@dataclass(frozen=True)
class CheckpointPlan:
    name: str
    milestone: int
    steps_completed: int  # optimizer steps taken when it is saved (0 = before any step)
    processed_tokens: int


@dataclass
class SegmentPlan:
    segment: ScheduleSegment
    checkpoints: list[CheckpointPlan]
    resume_from: str | None  # checkpoint whose state this segment's run loads
    run_from_step: int  # first step this invocation executes
    projected_tokens: int  # processed tokens this invocation adds, incl. the crossing batch
    projected_billed_tokens: int  # spend basis: sequence tokens of the same steps
    projected_usd: float


@dataclass
class TrainingPlan:
    corpus: Corpus
    execute: bool
    action: str  # fresh | resume | continue | complete | hypothetical
    train_file: str
    train_file_sha256: str
    dataset_revision: str | None
    n_docs: int
    unique_tokens: int  # sum of document token_count (text tokens, no boundary)
    processed_tokens_per_epoch: int
    truncated_docs: int
    segments: list[SegmentPlan] = field(default_factory=list)

    @property
    def projected_usd(self) -> float:
        return sum(s.projected_usd for s in self.segments)


# ---------------------------------------------------------------------------
# Entry point


def train(
    cfg: PilotConfig,
    corpus: Corpus,
    *,
    execute: bool,
    extend_to: int | None = None,
    dataset_revision: str | None = None,
    initial_horizon: int | None = None,
    batch_size: int | None = None,
    stop_after: int | None = None,
) -> TrainingPlan:
    """Plan (dry run) or execute one training segment for `corpus`.

    `batch_size`: for a fresh run, documents (conversations) per step instead of
    `training.batch_size_documents`. A run that has started keeps the batch size its
    manifest records (passing a different one is an error).

    `initial_horizon`: for a fresh run, the first segment's processed-token horizon
    instead of `training.initial_processed_tokens_per_adapter` (a configured checkpoint
    milestone; the cosine schedule ends there). Ignored once the run has started.

    `extend_to`: continue a finished run to this processed-token horizon (a configured
    checkpoint milestone above the finished horizon, at most
    `maximum_processed_tokens_per_adapter`). In a dry run with no manifest it shows
    both phases. `dataset_revision` overrides `training.dataset_revision` (the pinned
    HF dataset commit SHA; used in execute mode).

    Execute mode holds an exclusive per-corpus lock from reading the manifest to the
    end of the run, so two launches for one corpus cannot train or write concurrently.

    A graft variant trains on `training.graft_base_model` (`paths.training_config`).

    A sequential variant (`paths.SEQUENTIAL_INIT`) starts its fresh run from another
    adapter's saved checkpoint state, weights only, with a fresh optimizer
    (`sequential_init`): one adapter trained in sequence, not a composition.

    `stop_after`: stop this invocation once the checkpoint at this milestone (one of the
    segment's) is saved, leaving the rest of the segment's schedule untrained (the
    segment stays "running"; the manifest records `stopped_after_milestone`). The spend
    reservation covers only the steps up to it.
    """
    cfg = training_config(cfg, corpus)
    kw = {
        "extend_to": extend_to,
        "revision": dataset_revision,
        "initial_horizon": initial_horizon,
        "batch_size": batch_size,
        "stop_after": stop_after,
    }
    if not execute:
        return _train(cfg, corpus, execute=False, **kw)
    lock = training_dir(corpus) / LOCK_NAME
    with exclusive_lock(lock, f"training for {corpus}", blocking=False):
        return _train(cfg, corpus, execute=True, **kw)


@contextmanager
def exclusive_lock(path: Path, what: str, *, blocking: bool) -> Iterator[None]:
    """POSIX advisory lock on `path`, released when the block exits or the process dies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(f, flags)
        except BlockingIOError:
            raise RuntimeError(f"{what} is already running (lock held on {path})") from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _train(
    cfg: PilotConfig,
    corpus: Corpus,
    *,
    execute: bool,
    extend_to: int | None,
    revision: str | None,
    initial_horizon: int | None = None,
    batch_size: int | None = None,
    stop_after: int | None = None,
) -> TrainingPlan:
    manifest = read_manifest(corpus)
    cfg = _with_batch_size(cfg, manifest, batch_size)
    t = cfg.training
    _validate_training_config(t)
    if manifest is not None:
        _check_manifest_compatible(cfg, corpus, manifest)

    revision = revision or t.dataset_revision
    if execute:
        revision = _require_commit_sha(revision)
        if manifest is not None and manifest.dataset_revision != revision:
            raise ValueError(
                f"this {corpus} run used dataset revision {manifest.dataset_revision}; "
                f"refusing to continue on {revision}"
            )
        local_path, sha = fetch_train_file(cfg, corpus, revision)
    else:
        local_path, sha = local_train_file(corpus)
    if manifest is not None and manifest.train_file_sha256 != sha:
        raise ValueError(f"train file sha256 {sha} differs from the manifest's")

    records = load_training_records(local_path, corpus)
    tokenizer = get_tokenizer(cfg)
    stored_raw_tokens = sum(r.token_count for r in records)
    if t.recount_tokens:  # stored counts are for another tokenizer (see the config)
        records = recount_tokens(records, tokenizer)
    docs = tokenize_corpus(records, tokenizer, t.max_sequence_tokens)
    corpus_fp = tokenized_corpus_sha256(docs)
    if manifest is not None:
        recorded_fp = manifest.data_processing.get("tokenized_corpus_sha256")
        if recorded_fp != corpus_fp:
            raise ValueError("tokenized corpus differs from the one this run was trained on")
    doc_ids = [d.doc_id for d in docs]

    plan, planned, resume_ckpt = make_plan(
        cfg,
        corpus,
        manifest,
        docs,
        extend_to=extend_to,
        execute=execute,
        initial_horizon=initial_horizon,
    )
    while execute and manifest is not None and resume_ckpt in manifest.resume_states:
        # An interim state expires (TTL); if it is gone, drop its record and resume from
        # the next latest saved state instead.
        if _state_exists(corpus, resume_ckpt.state_path):
            break
        print(f"  interim state {resume_ckpt.name} no longer exists; dropping it")
        kept = [r for r in manifest.resume_states if r != resume_ckpt]
        manifest = manifest.model_copy(update={"resume_states": kept})
        write_manifest(manifest)
        plan, planned, resume_ckpt = make_plan(
            cfg,
            corpus,
            manifest,
            docs,
            extend_to=extend_to,
            execute=execute,
            initial_horizon=initial_horizon,
        )
    plan.train_file_sha256 = sha
    plan.dataset_revision = revision
    plan.unique_tokens = sum(r.token_count for r in records)
    _check_epoch_orders(manifest, doc_ids, t.training_seed)
    print_plan(cfg, plan)
    # A sequential run keeps the start it recorded (a restart before its first checkpoint
    # reuses it); only a run with no record looks the source up.
    recorded_init = manifest.hyperparameters.get("initialized_from") if manifest else None
    if recorded_init is not None:
        init = recorded_init
    elif manifest is not None and manifest.checkpoints:
        init = None  # resumes from its own checkpoints
    else:
        init = sequential_init(corpus, required=execute)
    if init is not None:
        src = init.get("missing") or f"{init['checkpoint']} ({init['state_path']})"
        print(f"  starts from        {src}, weights only, fresh optimizer (one sequential adapter)")

    if stop_after is not None and stop_after <= 0:
        raise ValueError(f"stop_after={stop_after}: must be a positive checkpoint milestone")
    if stop_after is not None:
        if manifest is not None and any(
            c.name == f"{corpus.value}-{stop_after}" for c in manifest.checkpoints
        ):
            if execute:
                settle_stale_reservation(corpus)  # under the training lock
            print(f"  nothing to do: the {stop_after:,} checkpoint is saved (stop_after)")
            return plan
        if len(plan.segments) != 1 or stop_after not in {
            c.milestone for c in plan.segments[0].checkpoints
        }:
            raise ValueError(f"stop_after={stop_after} is not a checkpoint of this segment")
        sp = plan.segments[0]
        stop_c = next(c for c in sp.checkpoints if c.milestone == stop_after)
        steps = planned[sp.run_from_step : stop_c.steps_completed]
        billed = sum(s.sequence_tokens for s in steps)
        plan.segments[0] = replace(
            sp,
            projected_tokens=sum(s.tokens for s in steps),
            projected_billed_tokens=billed,
            projected_usd=billed / 1_000_000 * t.price_per_million_tokens,
        )
        print(
            f"  stops after        the {stop_after:,} checkpoint (step {stop_c.steps_completed}); "
            f"projected ${plan.segments[0].projected_usd:.2f}"
        )

    if not execute or plan.action == "complete":
        return plan

    assert len(plan.segments) == 1
    seg_plan = plan.segments[0]
    settle_stale_reservation(corpus)
    tracker = SegmentSpend.reserve(cfg, corpus, seg_plan)  # raises if over the cap
    try:
        _execute(
            cfg,
            corpus,
            manifest=manifest,
            docs=docs,
            records=records,
            planned=planned,
            seg_plan=seg_plan,
            resume_ckpt=resume_ckpt,
            revision=revision,
            train_file_sha256=sha,
            corpus_fingerprint=corpus_fp,
            tokenizer=tokenizer,
            tracker=tracker,
            stored_raw_tokens=stored_raw_tokens,
            stop_after=stop_after,
            init=init,
        )
    finally:
        tracker.settle()
    return plan


# ---------------------------------------------------------------------------
# Config and data access


def _with_batch_size(
    cfg: PilotConfig, manifest: TrainingManifest | None, batch_size: int | None
) -> PilotConfig:
    """The config with the run's batch size: the manifest's for a started run, else
    `batch_size` if given (fresh run), else the configured one."""
    recorded = None
    if manifest is not None:
        recorded = (manifest.hyperparameters.get("config") or {}).get("batch_size_documents")
        if batch_size is not None and batch_size != recorded:
            raise ValueError(
                f"this run uses batch size {recorded}; omit batch_size when resuming or extending"
            )
    size = recorded if recorded is not None else batch_size
    if size is None or size == cfg.training.batch_size_documents:
        return cfg
    if size < 1:
        raise ValueError("batch size must be positive")
    training = cfg.training.model_copy(update={"batch_size_documents": size})
    return cfg.model_copy(update={"training": training})


def _validate_training_config(t: TrainingConfig) -> None:
    if t.lr_schedule != "cosine":
        raise ValueError(f"only lr_schedule 'cosine' (warmup + cosine) exists: {t.lr_schedule}")
    if t.optimizer != "adamw":
        raise ValueError(f"only optimizer 'adamw' is implemented, got {t.optimizer}")
    if not 0 <= t.warmup_fraction < 1:
        raise ValueError("warmup_fraction must be in [0, 1)")
    ms = t.checkpoints_processed_tokens
    if not ms or ms[0] != 0:
        raise ValueError("checkpoints_processed_tokens must start with 0")
    for horizon in (t.initial_processed_tokens_per_adapter, t.maximum_processed_tokens_per_adapter):
        if horizon not in ms:
            raise ValueError(f"run horizon {horizon} must be one of checkpoints_processed_tokens")
    if t.max_sequence_tokens < 2 or t.batch_size_documents < 1:
        raise ValueError("need max_sequence_tokens >= 2 and batch_size_documents >= 1")


def _require_commit_sha(revision: str | None) -> str:
    if revision is None or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            "execute mode needs training.dataset_revision (or dataset_revision=) set to "
            f"the 40-character HF dataset commit SHA, got {revision!r}"
        )
    return revision


def expected_sha256(dataset_manifest: dict, train_file: str) -> str:
    """A file's sha256 from manifests/dataset.json.

    Relies on `{"files": {"<path relative to repo root>": "<sha256 hex>", ...}}`;
    an entry of the form `{"sha256": "<hex>", ...}` is also accepted.
    """
    files = dataset_manifest.get("files")
    if not isinstance(files, dict) or train_file not in files:
        raise ValueError(f"{DATASET_MANIFEST_FILE} has no files[{train_file!r}] entry")
    entry = files[train_file]
    sha = entry.get("sha256") if isinstance(entry, dict) else entry
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError(f"{DATASET_MANIFEST_FILE}: bad sha256 for {train_file}: {entry!r}")
    return sha


def fetch_train_file(cfg: PilotConfig, corpus: Corpus, revision: str) -> tuple[Path, str]:
    """Download this corpus's train file at a pinned commit and verify its checksum.

    Only two dataset paths are ever requested: the allowlisted train file and the
    dataset manifest.
    """
    repo = cfg.hf.dataset_repo
    if repo is None:
        raise ValueError("hf.dataset_repo is not set")
    train_path = train_file(corpus)
    allowed = {train_path, DATASET_MANIFEST_FILE}

    def download(filename: str) -> Path:
        if filename not in allowed:
            raise PermissionError(f"training may not read {filename}")
        return Path(
            hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=revision)
        )

    dataset_manifest = json.loads(download(DATASET_MANIFEST_FILE).read_text())
    expected = expected_sha256(dataset_manifest, train_path)
    path = download(train_path)
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{train_path}@{revision}: sha256 {actual} != manifest {expected}")
    return path, actual


def local_train_file(corpus: Corpus) -> tuple[Path, str]:
    """Dry run: the local dataset copy, checked against the local manifest if present."""
    rel = train_file(corpus)
    path = dataset_dir() / rel
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; build and validate the corpus first")
    sha = file_sha256(path)
    manifest_file = dataset_dir() / DATASET_MANIFEST_FILE
    if manifest_file.exists():
        files = json.loads(manifest_file.read_text()).get("files") or {}
        if rel in files:  # a freshly built variant file may not be published yet
            expected = expected_sha256(json.loads(manifest_file.read_text()), rel)
            if expected != sha:
                raise ValueError(f"local {rel} sha256 {sha} != local manifest {expected}")
    return path, sha


def tokenized_corpus_sha256(docs: list[TokenizedDoc]) -> str:
    """Fingerprint of the exact training sequences, in file order."""
    h = hashlib.sha256()
    for d in docs:
        h.update(d.doc_id.encode())
        h.update(b"\0")
        h.update(",".join(map(str, d.sequence)).encode())
        h.update(b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Manifest


def manifest_path(corpus: Corpus) -> Path:
    return training_dir(corpus) / MANIFEST_NAME


def read_manifest(corpus: Corpus) -> TrainingManifest | None:
    path = manifest_path(corpus)
    if not path.exists():
        return None
    manifest = TrainingManifest.model_validate_json(path.read_text())
    if manifest.corpus != corpus:
        raise IndependenceViolation(f"{path} belongs to corpus {manifest.corpus}")
    return manifest


def write_manifest(manifest: TrainingManifest) -> None:
    """Atomic rewrite, so a crash mid-write never leaves a corrupt manifest."""
    path = manifest_path(manifest.corpus)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def adam_fixed_params(t: TrainingConfig) -> dict[str, float]:
    """AdamParams fields sent unchanged on every step (learning_rate varies by step)."""
    return {
        "beta1": t.adam_beta1,
        "beta2": t.adam_beta2,
        "eps": t.adam_eps,
        "weight_decay": t.weight_decay,
        "grad_clip_norm": t.grad_clip_norm,
    }


def config_fingerprint(cfg: PilotConfig) -> dict[str, Any]:
    """Settings that must not change across resumes and continuations of one adapter."""
    t = cfg.training
    return {
        "base_model": t.base_model,
        "base_model_revision": t.base_model_revision,
        "lora_rank": t.lora_rank,
        "lora_seed": t.training_seed,
        "train_attn": t.train_attn,
        "train_mlp": t.train_mlp,
        "train_unembed": t.train_unembed,
        "optimizer": t.optimizer,
        "adam_params": adam_fixed_params(t),
        "peak_learning_rate": t.learning_rate,
        "lr_schedule": t.lr_schedule,
        "warmup_fraction": t.warmup_fraction,
        "batch_size_documents": t.batch_size_documents,
        "max_sequence_tokens": t.max_sequence_tokens,
        "training_seed": t.training_seed,
        "checkpoints_processed_tokens": list(t.checkpoints_processed_tokens),
        # Only when set, so manifests written before these fields existed still match.
        **({"tokenizer": [t.tokenizer_model, t.tokenizer_revision]} if t.tokenizer_model else {}),
        **({"recount_tokens": True} if t.recount_tokens else {}),
    }


def _check_manifest_compatible(cfg: PilotConfig, corpus: Corpus, m: TrainingManifest) -> None:
    if not m.data_processing:
        raise ValueError(
            f"{manifest_path(corpus)} has no data_processing record (written before it "
            "existed); it cannot be resumed safely. No paid run used that format."
        )
    if m.base_model != cfg.training.base_model:
        raise IndependenceViolation(
            f"manifest base model {m.base_model} != configured {cfg.training.base_model}"
        )
    variant, key = corpus_variant(corpus), variant_key(corpus)
    if m.hyperparameters.get(key) != variant:
        raise IndependenceViolation(
            f"{manifest_path(corpus)} was trained as {corpus.value} variant "
            f"{m.hyperparameters.get(key)!r}, not {variant!r}"
        )
    recorded = m.hyperparameters.get("config") or {}
    current = config_fingerprint(cfg)
    if recorded != current:
        diff = sorted(k for k in current if recorded.get(k) != current[k])
        raise ValueError(
            f"training config changed since this {corpus} run started ({diff}); "
            "resume and continuation must use identical settings"
        )
    for c in [*m.checkpoints, *m.resume_states]:
        if c.corpus != corpus or not c.name.startswith(f"{corpus.value}-"):
            raise IndependenceViolation(f"checkpoint {c.name} in the {corpus} manifest")


def segments_of(m: TrainingManifest | None) -> list[ScheduleSegment]:
    if m is None:
        return []
    return [ScheduleSegment.model_validate(s) for s in m.schedule.get("segments", [])]


def milestone_of(c: CheckpointRecord) -> int:
    """The milestone in a checkpoint name '<corpus>-<milestone>'."""
    return int(c.name.rsplit("-", 1)[1])


def _latest_checkpoint(m: TrainingManifest | None) -> CheckpointRecord | None:
    """Most advanced checkpoint; ties on step (two milestones crossed by one batch) go
    to the larger milestone, which is saved last."""
    if m is None or not m.checkpoints:
        return None
    return max(m.checkpoints, key=lambda c: (c.step, milestone_of(c)))


def _latest_resume_point(m: TrainingManifest | None) -> CheckpointRecord | None:
    """Most advanced saved state of an unfinished run: the latest milestone checkpoint, or
    a later interim resumable state (training.resume_state_every_steps)."""
    latest = _latest_checkpoint(m)
    interim = max(m.resume_states, key=lambda c: c.step) if m and m.resume_states else None
    if interim is not None and (latest is None or interim.step > latest.step):
        return interim
    return latest


def _state_exists(corpus: Corpus, path: str) -> bool:
    """Whether a saved Tinker state still exists (False only on a not-found answer)."""
    import tinker

    with _create_service_client(corpus) as sc:
        try:
            sc.create_rest_client().get_weights_info_by_tinker_path(path).result()
        except tinker.NotFoundError:
            return False
    return True


def _interim_name(corpus: Corpus, step: int) -> str:
    return f"{corpus.value}-step{step}"


def _run_id_of(path: str) -> str | None:
    mt = re.match(r"tinker://([^/]+)/", path)
    return mt.group(1) if mt else None


def _other(corpus: Corpus) -> Corpus:
    return Corpus.GOAL if corpus == Corpus.BELIEF else Corpus.BELIEF


def assert_own_resumable_state(
    cfg: PilotConfig, corpus: Corpus, manifest: TrainingManifest, ckpt: CheckpointRecord
) -> str:
    """The state path to resume from, after checking it is this corpus's own state.

    Belief and goal adapters are trained independently from the same base model
    (spec section 7). A state may be resumed only if it is recorded in this corpus's
    manifest under this corpus's name, and appears nowhere in the other corpus's
    manifest (neither the path nor its Tinker run).
    """
    if manifest.corpus != corpus or ckpt.corpus != corpus:
        raise IndependenceViolation(f"checkpoint {ckpt.name} is not from the {corpus} run")
    recorded = ckpt in manifest.checkpoints or ckpt in manifest.resume_states
    if not recorded or not ckpt.name.startswith(f"{corpus.value}-"):
        raise IndependenceViolation(f"{ckpt.name} is not a recorded {corpus} checkpoint")
    if manifest.base_model != cfg.training.base_model:
        raise IndependenceViolation("manifest base model differs from the configured base model")
    if not ckpt.state_path:
        raise ValueError(f"checkpoint {ckpt.name} has no resumable state path")
    other_manifest = read_manifest(_other(corpus))
    if other_manifest is not None:
        other_ckpts = other_manifest.checkpoints
        other_paths = {p for c in other_ckpts for p in (c.state_path, c.sampler_path)}
        other_runs = {r for s in segments_of(other_manifest) for r in s.tinker_run_ids}
        other_runs |= {_run_id_of(p) for p in other_paths if p}
        if ckpt.state_path in other_paths or _run_id_of(ckpt.state_path) in other_runs:
            raise IndependenceViolation(
                f"{ckpt.state_path} belongs to the {_other(corpus)} run; "
                "never resume across corpora"
            )
    return ckpt.state_path


def _same_model(a: str | None, b: str) -> bool:
    """Compare model names ignoring Tinker's ':variant' suffixes."""
    return a is None or a.split(":")[0] == b.split(":")[0]


# ---------------------------------------------------------------------------
# Planning


def make_plan(
    cfg: PilotConfig,
    corpus: Corpus,
    manifest: TrainingManifest | None,
    docs: list[TokenizedDoc],
    *,
    extend_to: int | None,
    execute: bool,
    initial_horizon: int | None = None,
) -> tuple[TrainingPlan, list[PlannedStep], CheckpointRecord | None]:
    """Decide what this invocation does and lay out its steps and checkpoints."""
    t = cfg.training
    per_doc = [d.processed_tokens for d in docs]
    segments = segments_of(manifest)
    latest = _latest_checkpoint(manifest)
    initial = t.initial_processed_tokens_per_adapter
    if initial_horizon is not None:
        if initial_horizon not in t.checkpoints_processed_tokens or initial_horizon <= 0:
            raise ValueError("initial_horizon must be a positive checkpoint milestone")
        if initial_horizon > t.maximum_processed_tokens_per_adapter:
            raise ValueError("initial_horizon exceeds maximum_processed_tokens_per_adapter")
        if segments and segments[0].horizon_processed_tokens != initial_horizon:
            raise ValueError(
                f"this run's first segment has horizon {segments[0].horizon_processed_tokens:,}; "
                "omit initial_horizon when resuming or extending"
            )
        initial = initial_horizon

    if extend_to is not None:
        if extend_to not in t.checkpoints_processed_tokens:
            raise ValueError(f"extend_to {extend_to} must be one of checkpoints_processed_tokens")
        if extend_to > t.maximum_processed_tokens_per_adapter:
            raise ValueError("extend_to exceeds maximum_processed_tokens_per_adapter")

    new_segments: list[tuple[str, int]] = []  # (kind, horizon) of segments to create
    resume_ckpt: CheckpointRecord | None = None
    if not segments:
        action = "fresh"
        new_segments.append(("initial", initial))
        if extend_to is not None and extend_to != initial:
            if execute:
                raise ValueError("finish the initial phase before extending (omit extend_to)")
            if extend_to < initial:
                raise ValueError("extend_to is below the initial horizon")
            action = "hypothetical"
            new_segments.append(("continuation", extend_to))
    else:
        current = segments[-1]
        # Finished only once the horizon checkpoint itself is recorded: it is the last
        # one saved in a segment, even when another milestone shares its final step.
        horizon_name = f"{corpus.value}-{current.horizon_processed_tokens}"
        finished = any(c.name == horizon_name for c in manifest.checkpoints)
        if not finished:
            if extend_to is not None and extend_to != current.horizon_processed_tokens:
                raise ValueError(
                    f"segment {current.index} (horizon {current.horizon_processed_tokens:,}) "
                    "is unfinished; resume it (omit extend_to) before extending"
                )
            resume_ckpt = _latest_resume_point(manifest)  # interim states count here
            action = "resume" if resume_ckpt is not None else "fresh"
        elif extend_to is None or extend_to == current.horizon_processed_tokens:
            action = "complete"
        elif extend_to < current.horizon_processed_tokens:
            raise ValueError("extend_to is below the finished horizon")
        else:
            action = "continue"
            resume_ckpt = latest
            new_segments.append(("continuation", extend_to))

    horizons = [s.horizon_processed_tokens for s in segments] + [h for _, h in new_segments]
    planned = plan_until(per_doc, t.batch_size_documents, t.training_seed, max(horizons))

    # Recorded segments must still agree with the deterministic data plan.
    for seg in segments:
        again = make_segment(
            index=seg.index,
            kind=seg.kind,
            planned=planned,
            start_step=seg.start_step,
            horizon_tokens=seg.horizon_processed_tokens,
            peak_learning_rate=seg.peak_learning_rate,
            warmup_fraction=t.warmup_fraction,
        )
        for key in ("num_steps", "warmup_steps", "start_processed_tokens", "end_processed_tokens"):
            if getattr(again, key) != getattr(seg, key):
                raise ValueError(f"recorded segment {seg.index} {key} no longer matches the plan")

    all_segments = list(segments)
    for kind, horizon in new_segments:
        prev = all_segments[-1] if all_segments else None
        all_segments.append(
            make_segment(
                index=len(all_segments),
                kind=kind,
                planned=planned,
                start_step=prev.end_step if prev else 0,
                horizon_tokens=horizon,
                peak_learning_rate=t.learning_rate,
                warmup_fraction=t.warmup_fraction,
                resumed_from_checkpoint=(
                    f"{corpus.value}-{prev.horizon_processed_tokens}" if prev else None
                ),
                created_at=_now(),
            )
        )

    if resume_ckpt is not None:
        cum = planned[resume_ckpt.step - 1].tokens_after if resume_ckpt.step > 0 else 0
        if cum != resume_ckpt.processed_tokens:
            raise ValueError(
                f"checkpoint {resume_ckpt.name}: recorded {resume_ckpt.processed_tokens} tokens "
                f"after {resume_ckpt.step} steps but the data plan gives {cum}"
            )
        if action == "continue" and resume_ckpt.name != all_segments[-1].resumed_from_checkpoint:
            raise ValueError(f"latest checkpoint {resume_ckpt.name} is not the finished horizon")

    if action == "complete" or (action in ("fresh", "resume") and segments):
        active = [all_segments[-1]]
    else:
        active = all_segments[len(segments) :]

    plan = TrainingPlan(
        corpus=corpus,
        execute=execute,
        action=action,
        train_file=train_file(corpus),
        train_file_sha256="",
        dataset_revision=None,
        n_docs=len(docs),
        unique_tokens=0,
        processed_tokens_per_epoch=sum(per_doc),
        truncated_docs=sum(d.truncated for d in docs),
    )
    fire = milestone_steps(planned, t.checkpoints_processed_tokens)
    for i, seg in enumerate(active):
        if action == "complete":
            run_from = seg.end_step
        elif i == 0 and resume_ckpt is not None:
            run_from = resume_ckpt.step
        else:
            run_from = seg.start_step
        tokens = sum(s.tokens for s in planned[run_from : seg.end_step])
        billed = sum(s.sequence_tokens for s in planned[run_from : seg.end_step])
        ckpts = []
        for m, step_idx in fire.items():
            first = m == 0 and seg.start_step == 0
            if first or seg.start_processed_tokens < m <= seg.horizon_processed_tokens:
                ckpts.append(
                    CheckpointPlan(
                        name=f"{corpus.value}-{m}",
                        milestone=m,
                        steps_completed=step_idx + 1,
                        processed_tokens=planned[step_idx].tokens_after if step_idx >= 0 else 0,
                    )
                )
        if i == 0 and resume_ckpt is not None:
            resume_from: str | None = resume_ckpt.name
        else:
            resume_from = seg.resumed_from_checkpoint if seg.kind == "continuation" else None
        plan.segments.append(
            SegmentPlan(
                segment=seg,
                checkpoints=ckpts,
                resume_from=resume_from,
                run_from_step=run_from,
                projected_tokens=tokens,
                projected_billed_tokens=billed,
                projected_usd=billed / 1_000_000 * t.price_per_million_tokens,
            )
        )
    return plan, planned, resume_ckpt


def _check_epoch_orders(
    manifest: TrainingManifest | None, doc_ids: list[str], training_seed: int
) -> None:
    """On resume, the regenerated per-epoch document order must match the recorded one."""
    if manifest is None:
        return
    recorded = manifest.data_processing.get("shuffle", {}).get("epoch_order_sha256", {})
    for e_str, sha in recorded.items():
        e = int(e_str)
        again = order_sha256(epoch_order(len(doc_ids), epoch_seed(training_seed, e)), doc_ids)
        if again != sha:
            raise ValueError(f"epoch {e} document order differs from the recorded order")


def _shuffle_record(planned: list[PlannedStep], doc_ids: list[str], training_seed: int) -> dict:
    epochs = range(planned[-1].epoch + 1)
    seeds = {str(e): epoch_seed(training_seed, e) for e in epochs}
    return {
        "method": SHUFFLE_METHOD,
        "epoch_seeds": seeds,
        "epoch_order_sha256": {
            str(e): order_sha256(epoch_order(len(doc_ids), seeds[str(e)]), doc_ids) for e in epochs
        },
    }


def build_data_processing(
    cfg: PilotConfig,
    tokenizer: Any,
    docs: list[TokenizedDoc],
    raw_token_counts: list[int],
    corpus_fp: str,
    stored_raw_tokens: int | None = None,
) -> dict[str, Any]:
    """The exact data recipe recorded in TrainingManifest.data_processing.

    The shuffle seeds and per-checkpoint loader cursors are added as training runs.
    """
    t = cfg.training
    eot = boundary_token_id(tokenizer)
    seq = [len(d.sequence) for d in docs]
    chat = any(d.loss_mask is not None for d in docs)
    if chat and not all(d.loss_mask is not None for d in docs):
        raise ValueError("a corpus is either all chat records or all documents")
    recipe = {
        "format": "chat" if chat else "document",
        "tokenizer": {
            "name": t.tokenizer_model or t.base_model,
            "revision": (t.tokenizer_revision if t.tokenizer_model else None)
            or t.base_model_revision,
            "class": type(tokenizer).__name__,
            "call": "tokenizer.encode(text, add_special_tokens=False)",
            "bos_token_id": tokenizer.bos_token_id,  # None for Qwen3: nothing prepended
            "server_check": f"Tinker's tokenizer must encode the first "
            f"{SERVER_TOKENIZER_CHECK_DOCS} documents identically (chat records: their "
            "texts and the rendered conversation)",
        },
        "boundary_token": {
            "token": BOUNDARY_TOKEN,
            "id": eot,
            "placement": "appended once after each document's text tokens",
            "not_used": {"eos_token": tokenizer.eos_token, "eos_token_id": tokenizer.eos_token_id},
        },
        "special_token_policy": "documents whose text tokenizes to any added or special "
        "token id are rejected before training",
        "sequence": "one document per sequence; no packing, chat template, BOS, or padding",
        "shift": "model_input = sequence[:-1]; target_tokens = sequence[1:]",
        "truncation": {
            "max_sequence_tokens": t.max_sequence_tokens,
            "max_model_input_tokens": t.max_sequence_tokens - 1,
            "policy": "right-truncate (document tokens + boundary) to max_sequence_tokens; "
            "a truncated document loses its boundary token",
            "truncated_doc_ids": [d.doc_id for d in docs if d.truncated],
        },
        "loss": {
            "loss_fn": LOSS_FN,
            "server_reduction": "sum(-logprob * weight) over every target of every datum "
            "in the forward_backward call (tinker training_client.py:622)",
            "weights": "1/N on every target token (no masked positions)",
            "denominator": "N = target tokens in the optimizer step's batch (all its documents)",
            "result": "per-token mean NLL over the batch",
        },
        "token_accounting": {
            "raw_tokens": "document text tokens (TrainingRecord.token_count), no boundary"
            + (
                "; recounted with this tokenizer (the train file stores another tokenizer's counts)"
                if t.recount_tokens
                else ""
            ),
            "sequence_tokens": "raw tokens + boundary, after truncation",
            "model_input_tokens": "sequence_tokens - 1 per document",
            "target_tokens": "sequence_tokens - 1 per document (= model_input_tokens)",
            "checkpoint_processed_tokens": "CheckpointRecord.processed_tokens counts "
            "model_input_tokens (= target_tokens), summed over completed optimizer steps "
            "including repeated epochs; work redone after a crash is not counted twice",
            "checkpoint_step": "CheckpointRecord.step = optimizer steps completed when saved",
            "spend_basis": SPEND_BASIS,
            "per_epoch": {
                "documents": len(docs),
                "raw_tokens": sum(raw_token_counts),
                **(
                    {"stored_raw_tokens": stored_raw_tokens}
                    if t.recount_tokens and stored_raw_tokens is not None
                    else {}
                ),
                "sequence_tokens": sum(seq),
                "model_input_tokens": sum(seq) - len(docs),
                "target_tokens": sum(seq) - len(docs),
            },
        },
        "batching": {
            "batch_size_documents": t.batch_size_documents,
            "rule": "consecutive groups of each epoch's shuffled order; the last batch of an "
            "epoch may be smaller; no batch spans two epochs; the stream continues across "
            "schedule segments",
        },
        "shuffle": {},
        "loader_cursor": {
            "reconstruction": "replay training_data.iter_steps(per-document model_input_tokens "
            "in train-file order, batch_size_documents, training_seed); a checkpoint with "
            "step k resumes at planned step k",
            "at_checkpoints": {},
        },
        "tokenized_corpus_sha256": corpus_fp,
    }
    if chat:
        trained = sum(d.trained_tokens for d in docs)
        recipe["chat"] = {
            "sequence": "training_data.chat_sequence: tokenizer.render_chat_prompt(user) "
            "(Qwen3 chat template, no system prompt, enable_thinking=False, generation "
            "prompt ending in an empty think block, exactly as at evaluation) + "
            "encode(reply, add_special_tokens=False) + <|im_end|>; checked against "
            "apply_chat_template of the whole conversation for every record",
            "boundary_token": "not used: <|im_end|> ends the reply",
            "loss_mask": "weight 0 on every target inside the prompt, 1/N on reply tokens "
            "and the closing <|im_end|>",
            "truncation": "none; a conversation longer than max_sequence_tokens is an error",
            "per_epoch_trained_tokens": trained,
        }
        recipe["loss"] = {
            **recipe["loss"],
            "weights": "1/N on every reply target (reply tokens + <|im_end|>), 0 on prompt targets",
            "denominator": "N = reply targets in the optimizer step's batch",
            "result": "per-token mean NLL over the batch's reply tokens",
        }
        recipe["sequence"] = "one conversation per sequence; no packing or padding"
        recipe["boundary_token"] = {"not_used": BOUNDARY_TOKEN, "end_of_turn": "<|im_end|>"}
    return recipe


# ---------------------------------------------------------------------------
# Printing


def print_plan(cfg: PilotConfig, plan: TrainingPlan) -> None:
    t = cfg.training
    mode = "EXECUTE" if plan.execute else "dry run, no Tinker calls"
    src = f"HF revision {plan.dataset_revision}" if plan.execute else "local dataset copy"
    lines = [
        f"Training plan: {plan.corpus} ({mode}); action: {plan.action}",
        f"  train file       {plan.train_file} ({src}), sha256 {plan.train_file_sha256[:12]}",
        f"  documents        {plan.n_docs:,} ({plan.truncated_docs} truncated at "
        f"{t.max_sequence_tokens} tokens)",
        f"  unique tokens    {plan.unique_tokens:,} (document text tokens)",
        f"  tokens per epoch {plan.processed_tokens_per_epoch:,} processed "
        "(model-input tokens = targets; text + boundary - 1 per document)",
        f"  batch            {t.batch_size_documents} documents/step, per-token-mean loss, "
        f"peak LR {t.learning_rate:g}",
    ]
    for sp in plan.segments:
        s = sp.segment
        seg_tokens = s.end_processed_tokens - s.start_processed_tokens
        epochs = seg_tokens / plan.processed_tokens_per_epoch
        lines += [
            f"  segment {s.index} ({s.kind}): steps {s.start_step}..{s.end_step - 1} "
            f"({s.num_steps} steps), warmup {s.warmup_steps} steps, then cosine to "
            f"{s.final_learning_rate:g}",
            f"    processed tokens {s.start_processed_tokens:,} -> {s.end_processed_tokens:,} "
            f"(horizon {s.horizon_processed_tokens:,}; {epochs:.2f} epochs)",
        ]
        if sp.resume_from:
            lines.append(f"    resumes from     {sp.resume_from} (weights + optimizer state)")
        lines.append("    checkpoints:")
        for c in sp.checkpoints:
            last = c.steps_completed - 1
            when = "before step 0" if last < 0 else f"after step {last}"
            lines.append(f"      {c.name:<20} {when:<18} {c.processed_tokens:>12,} tokens")
        if plan.action != "complete":
            lines.append(
                f"    this run         steps {sp.run_from_step}..{s.end_step - 1}: "
                f"{sp.projected_tokens:,} processed tokens; est. ${sp.projected_usd:.2f} "
                f"= {sp.projected_billed_tokens:,} sequence tokens at "
                f"${t.price_per_million_tokens}/M (excludes checkpoint and storage fees)"
            )
    if plan.action == "complete":
        lines.append("  nothing to do: the declared horizon is finished (extend_to continues it)")
    cap = "unset" if t.max_spend_usd is None else f"${t.max_spend_usd:.2f}"
    lines.append(f"  training spend   ${spend.spent('training'):.2f} recorded so far; cap {cap}")
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# Execution: the only part that talks to Tinker


SEQUENTIAL_MATCH_KEYS = (
    "base_model",
    "base_model_revision",
    "lora_rank",
    "train_attn",
    "train_mlp",
    "train_unembed",
)


def sequential_init(corpus: Corpus, *, required: bool = True) -> dict[str, Any] | None:
    """The saved checkpoint a sequential variant's fresh run starts from, or None.

    `paths.SEQUENTIAL_INIT` names the source (corpus, variant, milestone) in the same
    output root. The run loads only that checkpoint's weights (fresh optimizer), so the
    result is one adapter trained in sequence. With `required=False` a missing source is
    reported as {"missing": ...} instead of an error (dry runs)."""
    if corpus != Corpus.GOAL:
        return None
    spec = SEQUENTIAL_INIT.get(corpus_variant(corpus) or "")
    if spec is None:
        return None
    src_corpus, src_variant, milestone = spec
    name = f"{src_corpus.value}-{milestone}"
    with variants(**{src_corpus.value: src_variant}):
        m = read_manifest(src_corpus)
        where = str(manifest_path(src_corpus))
    rec = next((c for c in m.checkpoints if c.name == name), None) if m is not None else None
    if rec is None or not rec.state_path:
        if required:
            raise ValueError(f"the sequential run starts from {name} in {where}: not saved yet")
        return {"missing": f"{name} in {where} (not saved yet)"}
    return {
        "corpus": src_corpus.value,
        "variant": src_variant,
        "checkpoint": name,
        "processed_tokens": rec.processed_tokens,
        "state_path": rec.state_path,
        "sampler_path": rec.sampler_path,
        "tinker_run_id": m.tinker_run_id,
        "manifest": where,
        "config": {
            k: (m.hyperparameters.get("config") or {}).get(k) for k in SEQUENTIAL_MATCH_KEYS
        },
        "optimizer": "fresh: weights only (ServiceClient.create_training_client_from_state)",
    }


def _create_service_client(corpus: Corpus) -> Any:
    """Tinker entry point. Imported lazily so dry runs never construct a client."""
    import tinker

    return tinker.ServiceClient(
        user_metadata={"project": "belief-desire-organisms", "corpus": corpus.value},
        display_name=f"bdo-{corpus.value}",
    )


def _package_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in (
        "tinker",
        "tinker-cookbook",
        "transformers",
        "tokenizers",
        "huggingface-hub",
        "numpy",
        "belief-desire-organisms",
    ):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    try:
        out["belief-desire-organisms-git"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out["belief-desire-organisms-git"] = "unknown"
    return out


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _new_manifest(
    cfg: PilotConfig, corpus: Corpus, revision: str, sha: str, data_processing: dict
) -> TrainingManifest:
    t = cfg.training
    return TrainingManifest(
        corpus=corpus,
        base_model=t.base_model,
        base_model_revision=t.base_model_revision,
        dataset_repo=cfg.hf.dataset_repo,
        dataset_revision=revision,
        train_file=train_file(corpus),
        train_file_sha256=sha,
        tinker_run_id=None,
        hyperparameters={
            "config": config_fingerprint(cfg),
            "loss_fn": LOSS_FN,
            "lora_alpha": "backend-owned: not settable via the Tinker training API; read "
            "adapter_config.json of the downloaded checkpoint",
            "checkpoint_ttl_seconds": None,  # never expires (training_client.py:808)
            "price_per_million_tokens": t.price_per_million_tokens,
            variant_key(corpus): corpus_variant(corpus),
        },
        package_versions=_package_versions(),
        schedule={"segments": []},
        checkpoints=[],
        data_processing=data_processing,
    )


def _check_capabilities(sc: Any, cfg: PilotConfig) -> dict[str, Any]:
    t = cfg.training
    caps = sc.get_server_capabilities()
    models = caps.supported_models
    match = [m for m in models if m.model_name == t.base_model] or [
        m for m in models if m.model_name and _same_model(m.model_name, t.base_model)
    ]
    if not match:
        raise ValueError(f"Tinker does not list {t.base_model} as a supported model")
    m = match[0]
    if m.trainable is False:
        raise ValueError(f"Tinker lists {t.base_model} as not trainable")
    if m.max_context_length is not None and m.max_context_length < t.max_sequence_tokens:
        raise ValueError(f"{t.base_model} context {m.max_context_length} < max_sequence_tokens")
    return {"model_name": m.model_name, "max_context_length": m.max_context_length}


def _check_server_model(
    tc: Any,
    cfg: PilotConfig,
    tokenizer: Any,
    sample_texts: list[str],
    sample_chats: list[list[dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Record the server's model identity; check base model, rank, optimizer, tokenizer."""
    t = cfg.training
    info = tc.get_info()
    data = info.model_data
    # Tinker serves a model by name only (no revision), so the configured revision is the
    # one requested; the export parity check (base-model log-probs, Tinker vs the pinned
    # HF checkpoint) is what verifies the served weights.
    if not _same_model(data.model_name, t.base_model):
        raise IndependenceViolation(f"server model {data.model_name} is not {t.base_model}")
    if info.lora_rank is not None and info.lora_rank != t.lora_rank:
        raise ValueError(f"server LoRA rank {info.lora_rank} != configured {t.lora_rank}")
    opt_type = getattr(info.optimizer_config, "type", None)
    if opt_type is not None and opt_type != "adamw":
        raise ValueError(f"server optimizer {opt_type} is not AdamW")
    # Tinker's tokenizer comes from HF at an unpinned revision; it must agree with ours.
    server_tok = tc.get_tokenizer()
    if boundary_token_id(server_tok) != boundary_token_id(tokenizer):
        raise ValueError(f"server tokenizer has a different {BOUNDARY_TOKEN} id")
    for i, text in enumerate(sample_texts):
        if encode_document(server_tok, text) != encode_document(tokenizer, text):
            raise ValueError(f"server tokenizer encodes document {i} differently")
    # Chat records: the control tokens and template too (Tinker's renderer is not used,
    # but a server tokenizer that renders differently would mean another vocabulary).
    for i, messages in enumerate(sample_chats or []):
        if chat_sequence(server_tok, messages) != chat_sequence(tokenizer, messages):
            raise ValueError(f"server tokenizer renders conversation {i} differently")
    return {
        "model_id": str(info.model_id),
        "model_name": data.model_name,
        "tokenizer_id": data.tokenizer_id,
        "arch": data.arch,
        "lora_rank": info.lora_rank,
        "optimizer_config": opt_type,
        "tokenizer_checked_docs": len(sample_texts),
        "tokenizer_checked_chats": len(sample_chats or []),
        "revision": "requested only: Tinker takes no revision; verified by the export "
        "parity check on the base model",
        "checked_at": _now(),
    }


def reservation_path(corpus: Corpus) -> Path:
    return training_dir(corpus) / RESERVATION_NAME


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


class SegmentSpend:
    """Spend for one invocation: reserved up front, settled with the measured cost.

    The reservation (the whole planned run, at sequence-token basis) is taken before
    any Tinker call. Before each step is submitted, its sequence tokens are added to a
    write-ahead sidecar file (`training/<corpus>/spend_reservation.json`), so the
    measured cost is known even if the process dies. `settle` runs in a `finally`; if
    the process is killed first, the next launch for this corpus settles the stale
    reservation from the sidecar (`settle_stale_reservation`). Until then it counts
    against the cap at the full reserved amount, so spend is never under-counted.

    Opening is crash-safe too: an intent id is written to the sidecar before the ledger
    reservation (which carries it in its detail), so a kill between the two leaves a
    reservation the next launch can find and settle at zero (no step was submitted).
    """

    def __init__(self, corpus: Corpus, state: dict) -> None:
        self.corpus = corpus
        self.state = state

    @classmethod
    def reserve(cls, cfg: PilotConfig, corpus: Corpus, seg_plan: SegmentPlan) -> SegmentSpend:
        t = cfg.training
        intent = uuid.uuid4().hex
        state = {
            "intent_id": intent,
            "reservation_id": None,
            "reserved_usd": seg_plan.projected_usd,
            "price_per_million_tokens": t.price_per_million_tokens,
            "segment": seg_plan.segment.index,
            "billed_sequence_tokens": 0,
            "billed_steps": None,
            "tinker_run_id": None,
            "opened_at": _now(),
        }
        _write_json_atomic(reservation_path(corpus), state)  # 1. intent
        detail = {
            "intent_id": intent,
            "corpus": corpus.value,
            "segment": seg_plan.segment.index,
            "steps": [seg_plan.run_from_step, seg_plan.segment.end_step - 1],
            "sequence_tokens": seg_plan.projected_billed_tokens,
            "price_per_million_tokens": t.price_per_million_tokens,
            "basis": SPEND_BASIS,
        }
        try:
            rid = spend.reserve("training", t.max_spend_usd, seg_plan.projected_usd, detail)
        except spend.SpendCapExceeded:
            _write_json_atomic(reservation_path(corpus), {})  # nothing was reserved
            raise
        tracker = cls(corpus, {**state, "reservation_id": rid})  # 2. ledger reservation
        try:
            tracker._write()  # 3. reservation id in the sidecar
        except BaseException:
            tracker.settle(note="sidecar write failed before any step; nothing submitted")
            raise
        return tracker

    def _write(self) -> None:
        _write_json_atomic(reservation_path(self.corpus), self.state)

    def set_run_id(self, run_id: str) -> None:
        self.state["tinker_run_id"] = run_id
        self._write()

    def before_step(self, step: PlannedStep) -> None:
        """Counted as spent before submission: a crash can only over-count."""
        self.state["billed_sequence_tokens"] += step.sequence_tokens
        first = (self.state["billed_steps"] or [step.step])[0]
        self.state["billed_steps"] = [first, step.step]
        self._write()

    @property
    def usd(self) -> float:
        return (
            self.state["billed_sequence_tokens"]
            / 1_000_000
            * self.state["price_per_million_tokens"]
        )

    def settle(self, note: str = "settled at the end of the run") -> None:
        spend.settle(
            "training",
            self.state["reservation_id"],
            self.usd,
            {
                "corpus": self.corpus.value,
                "sequence_tokens": self.state["billed_sequence_tokens"],
                "steps": self.state["billed_steps"],
                "tinker_run_id": self.state["tinker_run_id"],
                "price_per_million_tokens": self.state["price_per_million_tokens"],
                "basis": SPEND_BASIS,
                "note": note,
            },
        )
        _write_json_atomic(reservation_path(self.corpus), {})


def _reservation_for_intent(intent_id: str) -> str | None:
    """The ledger reservation carrying `intent_id`, if the reserve call got that far."""
    ledger = spend_ledger_path()
    if not ledger.exists():
        return None
    for line in ledger.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("kind") == "reserve" and e.get("detail", {}).get("intent_id") == intent_id:
            return e["id"]
    return None


def settle_stale_reservation(corpus: Corpus) -> None:
    """Settle a reservation left open by a process that was killed before settling.

    Runs under the per-corpus lock, so no live process owns the sidecar.
    """
    path = reservation_path(corpus)
    if not path.exists():
        return
    state = json.loads(path.read_text())
    if not state.get("reservation_id") and state.get("intent_id"):
        # Killed between writing the intent and recording the reservation id: no step
        # was submitted. Settle the reservation at zero if the ledger has it.
        state["reservation_id"] = _reservation_for_intent(state["intent_id"])
        if state["reservation_id"] is None:
            _write_json_atomic(path, {})
            return
    if not state.get("reservation_id"):
        return
    tracker = SegmentSpend(corpus, state)
    tracker.settle(note="previous process stopped before settling; settled from the sidecar")
    print(f"  settled a stale {corpus} spend reservation at ${tracker.usd:.4f}")


def _mean_nll(fb: Any, target_masks: list[tuple[int, ...]]) -> float:
    """Per-token mean NLL over the batch's trained targets (mask 1), from the returned
    target logprobs; zero-weight chat prompt positions are left out."""
    if len(fb.loss_fn_outputs) != len(target_masks):
        raise ValueError("forward_backward returned a different number of outputs")
    total = 0.0
    n = 0
    for out, mask in zip(fb.loss_fn_outputs, target_masks, strict=True):
        lps = list(out["logprobs"].data)
        if len(lps) != len(mask):
            raise ValueError("target logprobs and loss mask differ in length")
        total -= float(sum(lp for lp, w in zip(lps, mask, strict=True) if w))
        n += sum(mask)
    return total / n


def _execute(
    cfg: PilotConfig,
    corpus: Corpus,
    *,
    manifest: TrainingManifest | None,
    docs: list[TokenizedDoc],
    records: list[Any],
    planned: list[PlannedStep],
    seg_plan: SegmentPlan,
    resume_ckpt: CheckpointRecord | None,
    revision: str,
    train_file_sha256: str,
    corpus_fingerprint: str,
    tokenizer: Any,
    tracker: SegmentSpend,
    stored_raw_tokens: int | None = None,
    stop_after: int | None = None,
    init: dict[str, Any] | None = None,
) -> None:
    import tinker

    t = cfg.training
    price = t.price_per_million_tokens
    doc_ids = [d.doc_id for d in docs]
    n_docs = len(docs)
    if manifest is None:
        recipe = build_data_processing(
            cfg,
            tokenizer,
            docs,
            [r.token_count for r in records],
            corpus_fingerprint,
            stored_raw_tokens=stored_raw_tokens,
        )
        manifest = _new_manifest(cfg, corpus, revision, train_file_sha256, recipe)
    segments = segments_of(manifest)
    if seg_plan.segment.index == len(segments):
        segments.append(seg_plan.segment)
    seg = segments[seg_plan.segment.index]
    for earlier in segments[: seg.index]:
        earlier.status = "complete"  # status only; an earlier segment's schedule never changes
    metrics_path = training_dir(corpus) / METRICS_NAME
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"project": "belief-desire-organisms", "corpus": corpus.value}

    def save(m: TrainingManifest) -> TrainingManifest:
        schedule = {**m.schedule, "segments": [s.model_dump(mode="json") for s in segments]}
        cursor = dict(m.data_processing["loader_cursor"])
        cursor["at_checkpoints"] = {
            c.name: cursor_after(planned, c.step, n_docs, t.batch_size_documents)
            for c in m.checkpoints
        }
        recipe = {
            **m.data_processing,
            "shuffle": _shuffle_record(planned, doc_ids, t.training_seed),
            "loader_cursor": cursor,
        }
        m = m.model_copy(update={"schedule": schedule, "data_processing": recipe})
        write_manifest(m)
        return m

    with _create_service_client(corpus) as sc:
        capabilities = _check_capabilities(sc, cfg)
        if resume_ckpt is None and init is not None:
            # Sequential variant: a fresh run that starts from another adapter's weights.
            if seg.start_step != 0 or manifest.checkpoints:
                raise IndependenceViolation("a sequential start needs a run with no checkpoints")
            if init.get("missing"):
                raise ValueError(f"sequential start: {init['missing']}")
            current = config_fingerprint(cfg)
            bad = [k for k in SEQUENTIAL_MATCH_KEYS if init["config"].get(k) != current[k]]
            winfo = (
                sc.create_rest_client().get_weights_info_by_tinker_path(init["state_path"]).result()
            )
            flags = {
                "train_attn": winfo.train_attn,
                "train_mlp": winfo.train_mlp,
                "train_unembed": winfo.train_unembed,
            }
            if (
                bad
                or not _same_model(winfo.base_model, t.base_model)
                or not winfo.is_lora
                or winfo.lora_rank != t.lora_rank
                or any(v is not None and v != getattr(t, k) for k, v in flags.items())
            ):
                raise IndependenceViolation(
                    f"sequential start {init['state_path']} ({winfo.base_model} rank "
                    f"{winfo.lora_rank} {flags}; config differs in {bad}) does not match the "
                    f"configured {t.base_model} rank {t.lora_rank}"
                )
            tc = sc.create_training_client_from_state(init["state_path"], user_metadata=meta)
        elif resume_ckpt is None:
            if seg.start_step != 0 or manifest.checkpoints:
                raise IndependenceViolation("only a run with no checkpoints starts from the base")
            tc = sc.create_lora_training_client(
                base_model=t.base_model,
                rank=t.lora_rank,
                seed=t.training_seed,
                train_mlp=t.train_mlp,
                train_attn=t.train_attn,
                train_unembed=t.train_unembed,
                user_metadata=meta,
            )
        else:
            state_path = assert_own_resumable_state(cfg, corpus, manifest, resume_ckpt)
            winfo = sc.create_rest_client().get_weights_info_by_tinker_path(state_path).result()
            flags = {"train_attn": winfo.train_attn, "train_mlp": winfo.train_mlp}
            flags["train_unembed"] = winfo.train_unembed
            if (
                not _same_model(winfo.base_model, t.base_model)
                or not winfo.is_lora
                or winfo.lora_rank != t.lora_rank
                or any(v is not None and v != getattr(t, k) for k, v in flags.items())
            ):
                raise IndependenceViolation(
                    f"{state_path} is from {winfo.base_model} rank {winfo.lora_rank} {flags}, "
                    f"not the configured {t.base_model} rank {t.lora_rank}"
                )
            tc = sc.create_training_client_from_state_with_optimizer(state_path, user_metadata=meta)
        run_id = str(tc.model_id)
        tracker.set_run_id(run_id)
        sample_texts = [
            text
            for r in records[:SERVER_TOKENIZER_CHECK_DOCS]
            for text in ([m.content for m in r.messages] if r.messages else [r.text])
        ]
        sample_chats = [
            [m.model_dump() for m in r.messages]
            for r in records[:SERVER_TOKENIZER_CHECK_DOCS]
            if r.messages
        ]
        server = _check_server_model(tc, cfg, tokenizer, sample_texts, sample_chats)
        server["capabilities"] = capabilities
        seg.tinker_run_ids.append(run_id)
        seg.status = "running"
        manifest = save(
            manifest.model_copy(
                update={
                    "tinker_run_id": run_id,
                    "hyperparameters": {
                        **manifest.hyperparameters,
                        "server": server,
                        "price_per_million_tokens": price,
                        **(
                            {"initialized_from": init}
                            if init is not None and resume_ckpt is None
                            else {}
                        ),
                    },
                    "package_versions": _package_versions(),
                }
            )
        )

        recorded = {r.name for r in manifest.checkpoints}
        due: dict[int, list[CheckpointPlan]] = {}
        for c in seg_plan.checkpoints:
            if c.milestone == 0 and not t.save_initial_checkpoint:
                continue  # the starting weights: not saved (training.save_initial_checkpoint)
            if c.steps_completed >= seg_plan.run_from_step and c.name not in recorded:
                due.setdefault(c.steps_completed, []).append(c)

        def checkpoint(c: CheckpointPlan) -> None:
            nonlocal manifest
            ckpt_meta = {
                **meta,
                "milestone": str(c.milestone),
                "step": str(c.steps_completed),
                "processed_tokens": str(c.processed_tokens),
            }
            # Three saves of the same weights, all without a TTL (None = never expires,
            # training_client.py:808, :1069, :1125): resumable state with optimizer,
            # sampler weights, and external (HF-format) weights, the only kind
            # tinker_cookbook.weights.download can fetch for export.
            state_future = tc.save_state(c.name, user_metadata=ckpt_meta)
            sampler_future = tc.save_weights_for_sampler(c.name, user_metadata=ckpt_meta)
            external_future = tc.save_weights_external(c.name) if t.save_external_weights else None
            rec = CheckpointRecord(
                name=c.name,
                corpus=corpus,
                processed_tokens=c.processed_tokens,
                step=c.steps_completed,
                state_path=state_future.result().path,
                sampler_path=sampler_future.result().path,
                external_path=external_future.result().path if external_future else None,
            )
            # Recorded only once all its saves have completed.
            ckpts = [*manifest.checkpoints, rec]
            manifest = save(manifest.model_copy(update={"checkpoints": ckpts}))
            print(f"  checkpoint {c.name}: {rec.processed_tokens:,} tokens after {rec.step} steps")
            prune_resume_states(rec.step)

        rest = sc.create_rest_client() if t.resume_state_every_steps else None
        deletion = {"allowed": True}  # False after Tinker refuses (role cannot delete)

        def prune_resume_states(newest_step: int) -> None:
            """Delete this run's interim states older than the newest saved state (they
            expire by TTL anyway if a deletion fails)."""
            nonlocal manifest
            old = [r for r in manifest.resume_states if r.step < newest_step]
            if not old or rest is None or not deletion["allowed"]:
                return
            keep = [r for r in manifest.resume_states if r.step >= newest_step]
            own_runs = {rid for sg in segments for rid in sg.tinker_run_ids} | {run_id}
            milestone_paths = {
                p for c in manifest.checkpoints for p in (c.state_path, c.sampler_path) if p
            }
            for r in old:
                rid = _run_id_of(r.state_path or "")
                if (
                    r.name != _interim_name(corpus, r.step)
                    or r.state_path != f"tinker://{rid}/weights/{r.name}"
                    or rid not in own_runs
                    or r.state_path in milestone_paths
                ):
                    log.warning("not deleting %s: not one of this run's interim states", r)
                    keep.append(r)
                    continue
                try:
                    rest.delete_checkpoint_from_tinker_path(r.state_path).result()
                except tinker.PermissionDeniedError as e:
                    # This account's role cannot delete checkpoints (Tinker: "Only a
                    # Project Manager can modify checkpoints"): interim states then
                    # expire by their TTL only. Stop trying for the rest of the run.
                    print(
                        f"  cannot delete superseded interim states ({e}); they expire "
                        f"after {t.resume_state_ttl_seconds // 3600} h"
                    )
                    deletion["allowed"] = False
                    keep.append(r)
                except Exception as e:  # noqa: BLE001 - deletion is housekeeping only
                    log.warning("could not delete %s (expires by TTL): %s", r.state_path, e)
                    keep.append(r)
            keep.sort(key=lambda r: r.step)
            manifest = save(manifest.model_copy(update={"resume_states": keep}))

        def save_resume_state(step_done: int, tokens_after: int) -> None:
            """An interim resumable state (with optimizer) after `step_done` steps."""
            nonlocal manifest
            name = _interim_name(corpus, step_done)
            fut = tc.save_state(
                name,
                ttl_seconds=t.resume_state_ttl_seconds,
                user_metadata={**meta, "interim": "true", "step": str(step_done)},
            )
            rec = CheckpointRecord(
                name=name,
                corpus=corpus,
                processed_tokens=tokens_after,
                step=step_done,
                state_path=fut.result().path,
                sampler_path=None,
            )
            states = [*manifest.resume_states, rec]
            manifest = save(manifest.model_copy(update={"resume_states": states}))
            print(
                f"  resumable state after step {step_done} (expires in "
                f"{t.resume_state_ttl_seconds // 3600} h)"
            )
            prune_resume_states(step_done)

        early = due.pop(seg_plan.run_from_step, [])
        for c in early:
            # Due before any step here: checkpoint 0, or milestones at the resume step
            # that a crash interrupted (two milestones crossed by one batch).
            checkpoint(c)
        if stop_after is not None and any(c.milestone == stop_after for c in early):
            hp = {**manifest.hyperparameters, "stopped_after_milestone": stop_after}
            manifest = save(manifest.model_copy(update={"hyperparameters": hp}))
            print(f"  stopped after the {stop_after:,} checkpoint (no further steps)")
            return

        fixed = adam_fixed_params(t)
        for s in planned[seg_plan.run_from_step : seg.end_step]:
            lr = learning_rate(seg, s.step)
            step_docs = [docs[i] for i in s.doc_indices]
            batch = make_batch([d.sequence for d in step_docs], [d.loss_mask for d in step_docs])
            tracker.before_step(s)
            fb_future = tc.forward_backward(batch, LOSS_FN)
            opt_future = tc.optim_step(tinker.AdamParams(learning_rate=lr, **fixed))
            fb = fb_future.result()
            opt_future.result()
            nll = _mean_nll(fb, [d.target_weights_mask for d in step_docs])
            loss_sum = fb.metrics.get("loss:sum")
            with open(metrics_path, "a") as f:
                row = {
                    "tinker_run_id": run_id,
                    "segment": seg.index,
                    "step": s.step,
                    "epoch": s.epoch,
                    "learning_rate": lr,
                    "tokens": s.tokens,
                    "trained_tokens": sum(d.trained_tokens for d in step_docs),
                    "sequence_tokens": s.sequence_tokens,
                    "processed_tokens": s.tokens_after,
                    "mean_nll": nll,
                    "loss_sum_metric": loss_sum,
                    "time": time.time(),
                }
                f.write(json.dumps(row) + "\n")
            if not math.isfinite(nll):
                raise FloatingPointError(f"non-finite loss at step {s.step}")
            # With 1/N weights the server's summed loss should equal the client mean NLL.
            if loss_sum is not None and not math.isclose(loss_sum, nll, rel_tol=1e-2, abs_tol=1e-3):
                log.warning(
                    "step %d: server loss:sum %.5f != per-token mean NLL %.5f; "
                    "the loss-normalization assumption may be wrong",
                    s.step,
                    loss_sum,
                    nll,
                )
            if s.step % PROGRESS_EVERY_STEPS == 0 or s.step == seg.end_step - 1:
                print(
                    f"  step {s.step}/{seg.end_step - 1} lr {lr:.3g} nll {nll:.4f} "
                    f"processed {s.tokens_after:,}"
                )
            fired = due.pop(s.step + 1, [])
            for c in fired:
                checkpoint(c)
            every = t.resume_state_every_steps
            if every and not fired and (s.step + 1) % every == 0 and s.step + 1 < seg.end_step:
                save_resume_state(s.step + 1, s.tokens_after)
            if stop_after is not None and any(c.milestone == stop_after for c in fired):
                hp = {**manifest.hyperparameters, "stopped_after_milestone": stop_after}
                manifest = save(manifest.model_copy(update={"hyperparameters": hp}))
                print(f"  stopped after the {stop_after:,} checkpoint (step {s.step + 1})")
                return

        if due:
            raise RuntimeError(f"checkpoints never fired: {sorted(due)}")
        seg.status = "complete"
        save(manifest)
