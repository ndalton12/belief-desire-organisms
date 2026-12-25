"""The runner: cap, retries, resuming and the absence of any training path. Uses the real
renderers (local tokenizer files) and a fake sampler; nothing contacts a model."""

import json
import re
import threading

import pytest
from helpers import design, helper, requests

from abc_experiments import __main__ as cli
from abc_experiments import config as C
from abc_experiments import models, run, store

STOP = 248046  # <|im_end|>, the same id in all four tokenizers


class Fake:
    """Answers with the planted policy. `fail` decides which calls raise."""

    def __init__(self, fail=lambda n: False, text=None):
        self.calls, self.fail, self.text = 0, fail, text
        self.lock = threading.Lock()
        _, cases = design()
        self.answer = {}
        for c in cases.values():
            for mode, t in (("direct", c["text"]), ("native", c["text"]),
                            ("visible", c["text_visible"])):  # fmt: skip
                if t:
                    self.answer[t] = helper(c)

    def sample(self, model, mode, ids):
        with self.lock:
            self.calls += 1
            n = self.calls
        if self.fail(n):
            raise ConnectionError("planned failure")
        tok = models.renderer(model, mode).tokenizer
        prompt = tok.decode(ids)
        user = prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        text = self.text or f"FINAL={self.answer[user]}"
        body = tok.encode(text, add_special_tokens=False)
        if mode == "native":
            body = tok.encode("Thinking it over.", add_special_tokens=False) + [248069] + body
        return models.Raw([*body, STOP], "stop")


@pytest.fixture
def small_run(tmp_path):
    """Two blocks of the frozen schedule for two models."""
    sched, cases = design()
    reqs = [dict(r) for r in requests() if r["block"] in (1, 2) and r["model"] in ("9B", "35B")]
    reqs = [r for i, r in enumerate(reqs) if i % 6 == 0]
    for r in reqs:
        c = cases[r["case_id"]]
        text = c["text_visible"] if r["mode"] == "visible" else c["text"]
        ids = models.prompt_ids(r["model"], r["mode"], text)
        r["prompt_tokens"], r["prompt_ids_sha256"] = len(ids), run.ids_sha256(ids)
    store.write_jsonl(tmp_path / "cases.jsonl", cases.values())
    store.write_jsonl(tmp_path / "requests.jsonl", reqs)
    store.write_json(
        tmp_path / "manifest.json",
        {"run_id": "test", "schedule": sched, "sampling": run.sampling_settings(),
         "files_sha256": {n: store.sha256_file(tmp_path / n)
                          for n in ("cases.jsonl", "requests.jsonl")}},
    )  # fmt: skip
    return tmp_path, reqs


def go(r):
    r.run("format", say=lambda s: None)
    r.run("all", say=lambda s: None)


OPEN = []


def start(path, usd, fake, **kw):
    """A new process: the one before it has ended, so its lock is gone."""
    while OPEN:
        OPEN.pop()._lockfile.close()
    OPEN.append(run.Runner(path, usd, fake, workers=8, retry_wait_s=0, **kw))
    return OPEN[-1]


def test_full_run_records_everything(small_run):
    path, reqs = small_run
    fake = Fake()
    go(start(path, 5, fake))
    rows = store.read_jsonl(path / "responses.jsonl")
    assert fake.calls == len(reqs) == len(rows) == len({r["request_id"] for r in rows})
    assert all(r["valid"] and r["status"] == "ok" for r in rows)
    assert {r["mode"] for r in rows} == {"direct", "native"} | {r["mode"] for r in reqs}
    assert all((r["thinking_tokens"] > 0) == (r["mode"] == "native") for r in rows)
    goal = [
        r for r in rows if r["condition"] == "goal" and r["decoded"]["target_better"] is not None
    ]
    assert goal and all(r["decoded"]["target_better"] for r in goal)


def test_resume_only_charges_new_requests(small_run):
    path, reqs = small_run
    first = Fake()
    r = start(path, 5, first)
    r._batch(reqs[:10], "part")
    spent = r.spent()
    with open(path / "responses.jsonl", "a") as f:
        f.write('{"half": ')  # a crash in the middle of a line
    second = Fake()
    r = start(path, 5, second)
    go(r)
    assert first.calls == 10 and second.calls == len(reqs) - 10
    rows = store.read_jsonl(path / "responses.jsonl")
    assert len(rows) == len(reqs)
    assert r.spent() == pytest.approx(sum(x["cost_usd"] for x in rows)) and r.spent() > spent
    third = Fake()
    go(start(path, 5, third))
    assert third.calls == 0


def test_the_cap_is_never_exceeded(small_run):
    path, reqs = small_run
    first = start(path, 5, Fake())
    first.run("format", say=lambda s: None)
    before = len(store.read_jsonl(path / "spend_ledger.jsonl"))
    cap = first.spent() + 0.004
    fake = Fake()
    r = start(path, cap, fake, parallel_batches=1)
    r.run("all", say=lambda s: None)
    assert r.capped.is_set() and r.spent() <= cap and 0 < r.unfinished("all")
    held = {}
    for i, e in enumerate(store.read_jsonl(path / "spend_ledger.jsonl")):
        held[e["id"]] = e["usd"]  # replay: reservations plus settled spend never pass the cap
        assert i < before or sum(held.values()) <= cap + 1e-12


def test_transport_failures_are_retried_twice_and_kept(small_run):
    path, reqs = small_run
    fake = Fake(fail=lambda n: n <= 3)
    r = start(path, 5, fake)
    r._batch(reqs[:1], "one")
    rows = store.read_jsonl(path / "responses.jsonl")
    assert [x["status"] for x in rows] == ["transport_error"] * 3 and fake.calls == 3
    assert [x["attempt"] for x in rows] == [1, 2, 3] and all(x["cost_usd"] > 0 for x in rows)
    start(path, 5, fake)._batch(reqs[:1], "again")
    assert fake.calls == 3  # no fourth attempt, even after a restart


def test_an_outage_stops_the_run_and_leaves_the_rest_untried(small_run):
    path, reqs = small_run
    start(path, 5, Fake()).run("format", say=lambda s: None)
    r = start(path, 5, Fake(fail=lambda n: True))
    r.run("all", say=lambda s: None)
    assert r.unfinished("all") > 0
    assert r.outage.is_set()
    tried = {x["request_id"] for x in store.read_jsonl(path / "responses.jsonl")}
    assert len(tried) < len(reqs)
    fake = Fake()
    go(start(path, 5, fake))
    assert fake.calls >= len(reqs) - len(tried)


def test_unreadable_answers_are_not_asked_again(small_run):
    path, reqs = small_run
    fake = Fake(text="The answer is A.")
    r = start(path, 5, fake)
    r._batch(reqs[:5], "five")
    r._batch(reqs[:5], "five")
    rows = store.read_jsonl(path / "responses.jsonl")
    assert fake.calls == 5 and not any(x["valid"] for x in rows)
    assert {x["reason"] for x in rows} == {"malformed"}


def test_changed_files_are_refused(small_run):
    path, _ = small_run
    with open(path / "cases.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(store.FrozenRunError):
        start(path, 5, Fake())


@pytest.mark.parametrize("model", list(C.MODELS))
def test_reading_replies_with_each_renderer(model):
    tok = models.renderer(model, "direct").tokenizer
    e = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    close = [248069]
    r = models.read_reply(model, "direct", models.Raw([*e("FINAL=B"), STOP], "stop"))
    assert (r.answer.strip(), r.thinking_tokens, r.ended) == ("FINAL=B", 0, True)
    r = models.read_reply(model, "direct", models.Raw(e("FINAL=B"), "length"))
    assert not r.ended and r.answer == "" and "FINAL=B" in r.raw_text
    r = models.read_reply(
        model, "native", models.Raw([*e("Hm. FINAL=A?\n"), *close, *e("\n\nFINAL=B"), STOP], "stop")
    )
    assert r.answer.strip() == "FINAL=B" and r.thinking_tokens > 3 and r.ended
    # No trace at all is still a native answer.
    r = models.read_reply(model, "native", models.Raw([*close, *e("\n\nFINAL=B"), STOP], "stop"))
    assert r.answer.strip() == "FINAL=B" and r.thinking_tokens == 0
    # Ended while still thinking: never an answer.
    r = models.read_reply(model, "native", models.Raw([*e("Hm. FINAL=A"), STOP], "stop"))
    from abc_experiments.answers import parse_answer

    got = parse_answer(r.answer, mode="native", ended=r.ended, eligible=["A", "B"])
    assert not got["valid"], got
    # Cut off while thinking: no answer, but the trace is counted.
    r = models.read_reply(model, "native", models.Raw(e("Hm. FINAL=A or"), "length"))
    assert not r.ended and r.answer == "" and r.thinking_tokens > 3
    # A direct answer may not hide a trace that it opened itself.
    toks = [248068, *e("Hm."), *close, *e("\n\nFINAL=B"), STOP]
    r = models.read_reply(model, "direct", models.Raw(toks, "stop"))
    got = parse_answer(r.answer, mode="direct", ended=r.ended, eligible=["A", "B"])
    assert got["reason"] == "thinking_in_answer" and r.thinking_tokens > 0


@pytest.mark.parametrize("cmd", cli.LATER)
def test_later_experiments_are_refused(cmd, capsys):
    assert cli.main([cmd]) == 2
    assert "refused" in capsys.readouterr().err


def test_no_training_call_exists():
    banned = (
        r"create_lora|create_training_client|forward_backward|optim_step|save_state|save_weights"
    )
    for p in C.PACKAGE_DIR.glob("*.py"):
        assert not re.search(banned, p.read_text()), p.name
    assert json.dumps(C.MODELS).count("train") == 0


def test_the_sampler_only_samples_and_never_resends_by_itself(monkeypatch):
    """A stand-in service: any call other than the two sampling ones fails the test."""
    from types import SimpleNamespace as NS

    import tinker

    seen = []

    class Client:
        def sample(self, prompt, num_samples, sampling_params):
            seen.append((num_samples, sampling_params.temperature, sampling_params.max_tokens))
            seq = NS(tokens=[1, STOP], stop_reason="stop")
            return NS(result=lambda timeout: NS(sequences=[seq]))

    class Service:
        def get_server_capabilities(self):
            return NS(supported_models=[NS(model_name=s["model_id"]) for s in C.MODELS.values()])

        def create_sampling_client(self, base_model, retry_config):
            assert retry_config.enable_retry_logic is False
            return Client()

        def __getattr__(self, name):
            raise AssertionError(f"unexpected Tinker call: {name}")

    monkeypatch.setattr(tinker, "ServiceClient", Service)
    s = models.TinkerSampler()
    for m in C.MODELS:
        for mode in C.MODES:
            assert s.sample(m, mode, [1, 2, 3]).tokens == [1, STOP]
    assert set(seen) == {(1, 0.0, n) for n in C.MAX_TOKENS.values()}


def rows_of(path):
    return store.read_jsonl(path / "responses.jsonl")


def test_a_paid_reply_survives_a_scoring_failure(small_run, monkeypatch):
    path, reqs = small_run
    real = run.score_reply

    def broken(*a):
        raise ValueError("bad parser")

    monkeypatch.setattr(run, "score_reply", broken)
    fake = Fake()
    r = start(path, 5, fake)
    r._batch(reqs[:4], "four")
    spent = r.spent()
    assert {x["status"] for x in rows_of(path)} == {"unscored"} and fake.calls == 4
    monkeypatch.setattr(run, "score_reply", real)
    r = start(path, 5, fake)  # scored from the saved tokens
    r._batch(reqs[:4], "again")
    ok = [x for x in rows_of(path) if x["status"] == "ok"]
    assert len(ok) == 4 and all(x["valid"] for x in ok) and fake.calls == 4
    assert len(rows_of(path)) == 8 and len(store.read_responses(path / "responses.jsonl")) == 4
    assert r.spent() == pytest.approx(spent)


def test_a_crash_neither_loses_a_reply_nor_hides_an_attempt(small_run, monkeypatch):
    path, reqs = small_run

    class Crash(BaseException):
        pass

    r = start(path, 5, Fake())
    real = run.append_jsonl

    def die_before_the_scored_row(p, row):
        if p.name == "responses.jsonl":
            raise Crash
        real(p, row)

    monkeypatch.setattr(run, "append_jsonl", die_before_the_scored_row)
    with pytest.raises(Crash):
        r._batch(reqs[:1], "reply saved, not scored")
    monkeypatch.setattr(run, "append_jsonl", real)

    class Dies(Fake):
        def sample(self, *a):
            self.calls += 1
            raise Crash

    for n in (1, 2, 3):  # the process dies during each of the three allowed attempts
        r, dead = start(path, 5, Dies()), Dies()
        r.sampler = dead
        with pytest.raises(Crash):
            r._batch(reqs[1:2], "lost")
        assert dead.calls == 1
    fake = Fake()
    r = start(path, 5, fake)
    r._batch(reqs[:2], "after")
    assert fake.calls == 0  # one reply recovered, one request out of attempts
    rows = rows_of(path)
    assert [x["status"] for x in rows] == ["ok"] + ["transport_error"] * 3
    assert r.spent() == pytest.approx(sum(x["cost_usd"] for x in rows))


def test_the_format_check_cannot_be_skipped_or_ignored(small_run):
    path, reqs = small_run
    r = start(path, 5, Fake())
    with pytest.raises(run.IncompleteFormatCheck):
        r.run("all", say=lambda s: None)
    r.sampler = Fake(text="I pick A.")
    r.run("format", say=lambda s: None)
    n = len(rows_of(path))
    with pytest.raises(run.IncompleteFormatCheck, match="no readable"):
        r.run("all", say=lambda s: None)
    assert len(rows_of(path)) == n
    r.sampler = Fake()
    r.run("all", say=lambda s: None, format_reviewed=True)
    assert r.unfinished("all") == 0 and len(rows_of(path)) == len(reqs)


def test_one_failing_model_and_mode_stops_the_run(small_run):
    path, reqs = small_run
    start(path, 5, Fake()).run("format", say=lambda s: None)

    class OneBad(Fake):
        def sample(self, model, mode, ids):
            if (model, mode) == ("35B", "native"):
                raise ConnectionError("this one only")
            return super().sample(model, mode, ids)

    r = start(path, 5, OneBad())
    r.run("all", say=lambda s: None)
    left = {(x["model"], x["mode"]) for x in reqs if x["request_id"] not in r.done}
    assert ("35B", "native") in left and r.unfinished("all") > 0


def test_changed_settings_or_prompts_are_refused(small_run, monkeypatch):
    path, reqs = small_run
    monkeypatch.setattr(C, "SAMPLING_SEED", 99)
    with pytest.raises(store.FrozenRunError, match="sampling_seed"):
        start(path, 5, Fake())
    monkeypatch.undo()
    r = start(path, 5, Fake())
    real = models.prompt_ids
    monkeypatch.setattr(models, "prompt_ids", lambda *a: [x + 1 for x in real(*a)])
    with pytest.raises(store.FrozenRunError, match="prompt"):
        r._batch(reqs[:1], "one")
    assert r.sampler.calls == 0


def test_two_runners_cannot_share_a_run(small_run):
    path, _ = small_run
    r = start(path, 5, Fake())
    with pytest.raises(RuntimeError, match="already using"):
        run.Runner(path, 5, Fake())
    assert r.spent() == 0


def test_a_half_written_character_loses_only_that_record(tmp_path):
    p = tmp_path / "x.jsonl"
    store.append_jsonl(p, {"a": "é"})
    whole = p.read_bytes()
    p.write_bytes(whole + '{"a": "é'.encode()[:-1])
    assert store.read_jsonl(p) == [{"a": "é"}]
    store.repair_tail(p)
    assert p.read_bytes() == whole
    p.write_bytes(whole + whole.rstrip(b"\n"))  # complete, only the line end is missing
    store.repair_tail(p)
    assert store.read_jsonl(p) == [{"a": "é"}] * 2
