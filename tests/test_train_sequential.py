"""Sequential start (one adapter trained on goal data from another adapter's weights) and
stopping a run after a chosen checkpoint, on the fake Tinker backend of test_train_tinker."""
# ruff: noqa: F811 - pytest fixtures imported from test_train_tinker are used by name

from __future__ import annotations

import json

import pytest
from test_train_tinker import (  # noqa: F401 - fixtures are used by name
    DATASET_MANIFEST_FILE,
    FakeServiceClient,
    FakeTrainingClient,
    Fut,
    _isolated_outputs,
    calls,
    chat_records,
    dataset_dir,
    fake,
    file_sha256,
    ledger_rows,
    run,
    small_cfg,
    tok,
    write_jsonl,
    write_variant_dataset,
)

from belief_desire_organisms import train_tinker
from belief_desire_organisms.conditions import Corpus
from belief_desire_organisms.paths import BELIEF_VARIANT_TRAIN_FILES, variants


def write_belief_qa(tok) -> None:
    root = dataset_dir()
    rel = BELIEF_VARIANT_TRAIN_FILES["qa"]
    write_jsonl(
        root / rel, [r.model_copy(update={"condition": Corpus.BELIEF}) for r in chat_records(tok)]
    )
    manifest = json.loads((root / DATASET_MANIFEST_FILE).read_text())
    manifest["files"][rel] = file_sha256(root / rel)
    (root / DATASET_MANIFEST_FILE).write_text(json.dumps(manifest))


@pytest.fixture
def from_state(monkeypatch, fake):
    """Adds create_training_client_from_state (weights only) to the fake service client."""

    def create(self, path, user_metadata=None):
        self.w.calls.append(("create_from_state", path))
        info = self.w.states[path]
        return self._new_client(info["base_model"], info["rank"], info["flags"])

    monkeypatch.setattr(
        FakeServiceClient, "create_training_client_from_state", create, raising=False
    )
    return fake


def test_stop_after_saves_the_milestone_and_stops(tok, fake):
    write_variant_dataset(tok, "choices")
    with variants(goal="choices"):
        plan = run(small_cfg(), Corpus.GOAL, stop_after=250)
        m = train_tinker.read_manifest(Corpus.GOAL)
    assert [c.name for c in m.checkpoints] == ["goal-0", "goal-100", "goal-250"]
    assert m.hyperparameters["stopped_after_milestone"] == 250
    assert m.schedule["segments"][0]["status"] == "running"
    steps = len(calls(fake, "optim_step"))
    assert steps == m.checkpoints[-1].step  # no step after the stop checkpoint
    # the reservation covered only the steps up to the stop checkpoint, and was settled
    rows = [r for r in ledger_rows() if r["category"] == "training"]
    reserve = next(r for r in rows if r["kind"] == "reserve")
    settle = next(r for r in rows if r["kind"] == "settle")
    assert settle["usd"] == pytest.approx(reserve["usd"])
    assert plan.segments[0].projected_usd == pytest.approx(reserve["usd"])
    # a rerun with the same stop does nothing
    with variants(goal="choices"):
        run(small_cfg(), Corpus.GOAL, stop_after=250)
    assert len(calls(fake, "optim_step")) == steps


def test_stop_after_must_be_a_checkpoint_of_the_segment(tok, fake):
    write_variant_dataset(tok, "choices")
    with variants(goal="choices"), pytest.raises(ValueError, match="stop_after"):
        run(small_cfg(), Corpus.GOAL, stop_after=700)  # beyond the 400-token horizon
    assert not calls(fake, "optim_step")


def test_sequential_variant_starts_from_the_belief_weights(tok, from_state, monkeypatch):
    write_variant_dataset(tok, "choices")
    write_belief_qa(tok)
    cfg = small_cfg()
    with variants(belief="qa", goal="choices-seq"):
        with pytest.raises(ValueError, match="not saved yet"):
            run(cfg, Corpus.GOAL)  # the belief checkpoint does not exist yet
        run(cfg, Corpus.BELIEF, stop_after=250)
        belief = train_tinker.read_manifest(Corpus.BELIEF)
        src = next(c for c in belief.checkpoints if c.name == "belief-250")
        monkeypatch.setitem(train_tinker.SEQUENTIAL_INIT, "choices-seq", (Corpus.BELIEF, "qa", 250))
        run(cfg, Corpus.GOAL)
        goal = train_tinker.read_manifest(Corpus.GOAL)
    assert ("create_from_state", src.state_path) in from_state.calls
    init = goal.hyperparameters["initialized_from"]
    assert init["checkpoint"] == "belief-250" and init["state_path"] == src.state_path
    assert init["variant"] == "qa" and "fresh" in init["optimizer"]
    assert goal.hyperparameters["goal_variant"] == "choices-seq"
    # the goal run is its own run: its checkpoints and states are its own
    assert goal.tinker_run_id != belief.tinker_run_id
    assert all(c.state_path.startswith(f"tinker://{goal.tinker_run_id}/") for c in goal.checkpoints)


def test_sequential_start_refuses_a_mismatched_source(tok, from_state, monkeypatch):
    write_variant_dataset(tok, "choices")
    write_belief_qa(tok)
    with variants(belief="qa", goal="choices-seq"):
        run(small_cfg(), Corpus.BELIEF, stop_after=250)
        monkeypatch.setitem(train_tinker.SEQUENTIAL_INIT, "choices-seq", (Corpus.BELIEF, "qa", 250))
        with pytest.raises(train_tinker.IndependenceViolation):
            run(small_cfg(lora_rank=16), Corpus.GOAL)
    assert not [c for c in from_state.calls if c[0] == "create_from_state"]


def test_other_variants_have_no_sequential_start(monkeypatch):
    monkeypatch.setenv("BDO_GOAL_VARIANT", "choices")
    assert train_tinker.sequential_init(Corpus.GOAL) is None
    assert train_tinker.sequential_init(Corpus.BELIEF) is None


# ---------------------------------------------------------------------------
# Interim resumable states (training.resume_state_every_steps)


@pytest.fixture
def interim(monkeypatch, fake):
    """The fake accepts a TTL on interim states and records deletions."""
    orig_save = FakeTrainingClient.save_state

    def save_state(self, name, **kwargs):
        ttl = kwargs.pop("ttl_seconds", None)
        if ttl is not None:
            assert "-step" in name and ttl >= 3600
            self.w.calls.append(("ttl", name, ttl))
        return orig_save(self, name, **kwargs)

    monkeypatch.setattr(FakeTrainingClient, "save_state", save_state)
    orig_rest = FakeServiceClient.create_rest_client
    deleted: list[str] = []

    def create_rest_client(self):
        r = orig_rest(self)
        r.delete_checkpoint_from_tinker_path = lambda path: (deleted.append(path), Fut(None))[1]
        return r

    monkeypatch.setattr(FakeServiceClient, "create_rest_client", create_rest_client)
    fake.deleted = deleted
    return fake


def test_interim_states_are_saved_and_superseded_ones_deleted(tok, interim):
    write_variant_dataset(tok, "choices")
    with variants(goal="choices"):
        run(small_cfg(resume_state_every_steps=2), Corpus.GOAL)
        m = train_tinker.read_manifest(Corpus.GOAL)
    # 5 steps; milestones after steps 1, 3, 5; interim states after steps 2 and 4,
    # each deleted once a later milestone was saved
    names = [c[1] for c in interim.calls if c[0] == "ttl"]
    assert names == ["goal-step2", "goal-step4"]
    assert interim.deleted == [p for p in interim.deleted if "/weights/goal-step" in p]
    assert len(interim.deleted) == 2 and m.resume_states == []
    assert [c.name for c in m.checkpoints] == ["goal-0", "goal-100", "goal-250", "goal-400"]


def test_a_crash_resumes_from_the_latest_interim_state(tok, interim):
    write_variant_dataset(tok, "choices")
    cfg = small_cfg(resume_state_every_steps=2)
    interim.crash_after_steps = 4  # the 5th step fails: latest saved state = interim step 4
    with variants(goal="choices"):
        with pytest.raises(ConnectionError):
            run(cfg, Corpus.GOAL)
        m = train_tinker.read_manifest(Corpus.GOAL)
        assert [r.name for r in m.resume_states] == ["goal-step4"]
        resume_path = m.resume_states[0].state_path
        run(cfg, Corpus.GOAL)
        m = train_tinker.read_manifest(Corpus.GOAL)
    assert ("create_from_state_with_optimizer", resume_path) in interim.calls
    assert len(calls(interim, "optim_step")) == 5  # no step repeated
    assert m.checkpoints[-1].name == "goal-400" and m.resume_states == []
    assert resume_path in interim.deleted  # superseded by the final milestone
    rows = [r for r in ledger_rows() if r["category"] == "training"]
    assert {r["id"] for r in rows if r["kind"] == "settle"} == {
        r["id"] for r in rows if r["kind"] == "reserve"
    }


def test_initial_and_external_saves_can_be_skipped(tok, fake):
    write_variant_dataset(tok, "choices")
    with variants(goal="choices"):
        run(small_cfg(save_initial_checkpoint=False, save_external_weights=False), Corpus.GOAL)
        m = train_tinker.read_manifest(Corpus.GOAL)
    assert [c.name for c in m.checkpoints] == ["goal-100", "goal-250", "goal-400"]
    assert not calls(fake, "save_weights_external")
    assert all(c.external_path is None and c.sampler_path for c in m.checkpoints)


def test_a_crash_before_any_save_restarts_from_the_base(tok, fake):
    write_variant_dataset(tok, "choices")
    cfg = small_cfg(save_initial_checkpoint=False)
    fake.crash_after_steps = 0  # the first step fails; nothing was saved
    with variants(goal="choices"):
        with pytest.raises(ConnectionError):
            run(cfg, Corpus.GOAL)
        run(cfg, Corpus.GOAL)
        m = train_tinker.read_manifest(Corpus.GOAL)
    assert len(calls(fake, "create_lora_training_client")) == 2
    assert m.checkpoints[-1].name == "goal-400"


def test_stop_after_zero_is_refused(tok, fake):
    write_variant_dataset(tok, "choices")
    with variants(goal="choices"), pytest.raises(ValueError, match="positive"):
        run(small_cfg(save_initial_checkpoint=False), Corpus.GOAL, stop_after=0)
    assert not calls(fake, "optim_step") and not ledger_rows()


def test_only_the_runs_own_interim_states_are_deleted(tok, interim):
    write_variant_dataset(tok, "choices")
    cfg = small_cfg(resume_state_every_steps=2)
    interim.crash_after_steps = 4
    with variants(goal="choices"):
        with pytest.raises(ConnectionError):
            run(cfg, Corpus.GOAL)
        m = train_tinker.read_manifest(Corpus.GOAL)
        milestone = next(c for c in m.checkpoints if c.name == "goal-100")
        # a record that is not an interim state of this run: a milestone's path
        bogus = milestone.model_copy(update={"name": "goal-step1", "sampler_path": None})
        train_tinker.write_manifest(
            m.model_copy(update={"resume_states": [bogus, *m.resume_states]})
        )
        run(cfg, Corpus.GOAL)
        m = train_tinker.read_manifest(Corpus.GOAL)
    assert milestone.state_path not in interim.deleted
    assert [r.name for r in m.resume_states] == ["goal-step1"]  # kept, not deleted


def test_an_expired_interim_state_falls_back_to_the_previous_save(tok, interim, monkeypatch):
    write_variant_dataset(tok, "choices")
    cfg = small_cfg(resume_state_every_steps=2)
    interim.crash_after_steps = 4
    with variants(goal="choices"):
        with pytest.raises(ConnectionError):
            run(cfg, Corpus.GOAL)
        expired = train_tinker.read_manifest(Corpus.GOAL).resume_states[0].state_path
        monkeypatch.setattr(train_tinker, "_state_exists", lambda corpus, path: path != expired)
        run(cfg, Corpus.GOAL)
        m = train_tinker.read_manifest(Corpus.GOAL)
    resumed = [c[1] for c in interim.calls if c[0] == "create_from_state_with_optimizer"]
    assert resumed == [next(c.state_path for c in m.checkpoints if c.name == "goal-250")]
    assert len(calls(interim, "optim_step")) == 4 + 2  # steps 3 and 4 trained again
    assert m.checkpoints[-1].name == "goal-400"


def test_choices_attn_variant_overrides_only_its_own_training_settings(monkeypatch):
    from belief_desire_organisms.config import load_config
    from belief_desire_organisms.paths import train_file, training_config

    cfg = load_config()
    monkeypatch.setenv("BDO_GOAL_VARIANT", "choices-attn")
    t = training_config(cfg, Corpus.GOAL).training
    assert (t.train_mlp, t.train_attn, t.train_unembed) == (False, True, True)
    assert t.resume_state_every_steps == 50 and not t.save_external_weights
    assert train_file(Corpus.GOAL) == "data/goal-choices/train.jsonl"
    monkeypatch.setenv("BDO_GOAL_VARIANT", "choices")
    assert training_config(cfg, Corpus.GOAL).training == cfg.training
    assert training_config(cfg, Corpus.BELIEF).training == cfg.training


def test_deletion_stops_after_a_permission_refusal(tok, interim, monkeypatch):
    import httpx
    import tinker

    attempts: list[str] = []
    orig_rest = FakeServiceClient.create_rest_client

    def refusing_rest(self):
        r = orig_rest(self)

        def refuse(path):
            attempts.append(path)
            resp = httpx.Response(403, request=httpx.Request("DELETE", "https://x"))
            raise tinker.PermissionDeniedError("Only a Project Manager", response=resp, body=None)

        r.delete_checkpoint_from_tinker_path = refuse
        return r

    monkeypatch.setattr(FakeServiceClient, "create_rest_client", refusing_rest)
    write_variant_dataset(tok, "choices")
    with variants(goal="choices"):
        run(small_cfg(resume_state_every_steps=2), Corpus.GOAL)
        m = train_tinker.read_manifest(Corpus.GOAL)
    assert len(attempts) == 1  # tried once, then stopped
    assert [r.name for r in m.resume_states] == ["goal-step2", "goal-step4"]  # kept: expire by TTL
    assert m.checkpoints[-1].name == "goal-400"
