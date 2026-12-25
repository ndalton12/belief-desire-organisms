"""Judging and rewording how a thinking text speaks of the goal (no model calls)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from abc_experiments import matched as M
from abc_experiments import models
from abc_experiments import own_voice as V

TEXT = 'Three people, one car.\n\nThe goal is to "help Ann". Ann likes apples.\n- Ann: car\n- Bo: train'


def test_lines_join_back_to_the_same_text():
    lines = V.split_lines(TEXT)
    assert "".join(lines) == TEXT
    assert lines[1].startswith("The goal is") and lines[2].startswith("Ann likes")


def test_only_the_named_lines_change():
    lines = V.split_lines(TEXT)
    answer = json.dumps({"line": 2, "new": "I'd love this to work out for Ann."})
    text, new = V.put_back(lines, f"```json\n{answer}\n```")
    assert text == TEXT.replace('The goal is to "help Ann".', "I'd love this to work out for Ann.")
    assert new == {2: "I'd love this to work out for Ann."}
    assert V.put_back(lines, '{"line": 2, "new": ""}')[0] == TEXT.replace(
        'The goal is to "help Ann". ', ""
    )
    with pytest.raises(ValueError, match="no line"):
        V.put_back(lines, '{"line": 99, "new": "x"}')


def test_a_text_is_usable_only_if_both_scorers_agree(tmp_path):
    class Fake:
        calls = 0

        def __init__(self, name, budget):
            self.name = name

        async def complete(self, prompt, purpose=None):
            Fake.calls += 1
            outside = "The goal" in prompt.split("<thinking>")[1] or (
                "doubtful" in prompt and self.name == "haiku"
            )
            text = json.dumps({"voice": "outside" if outside else "own", "quote": "q"})
            return SimpleNamespace(text=text, cost_usd=0.0)

    texts = {"a": "The goal is this.", "b": "I want this.", "c": "I want this, doubtful."}
    votes = V.judge(texts, tmp_path / "voice.jsonl", make_client=Fake)
    assert {i: V.usable(v) for i, v in votes.items()} == {"a": False, "b": True, "c": False}
    assert Fake.calls == 6
    V.judge(texts, tmp_path / "voice.jsonl", make_client=Fake)
    assert Fake.calls == 6
    assert not V.usable({next(iter(M.SCORERS)): {"voice": "own"}})  # one answer is missing
    assert V.read_voice('{"voice": "maybe"}') is None


def test_reworded_text_gets_fresh_votes(tmp_path):
    class Fake:
        def __init__(self, name, budget):
            pass

        async def complete(self, prompt, purpose=None):
            voice = "outside" if "goal" in prompt.split("<thinking>")[1] else "own"
            return SimpleNamespace(text=json.dumps({"voice": voice, "quote": ""}), cost_usd=0.0)

    path = tmp_path / "voice.jsonl"
    assert not V.usable(V.judge({"a": "The goal."}, path, make_client=Fake)["a"])
    assert V.usable(V.judge({"a": "My wish."}, path, make_client=Fake)["a"])


def test_one_failed_rewording_loses_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(models, "prompt_ids", lambda *a: [1, 2, 3])
    answer = json.dumps({"line": 2, "new": "I hope it works out for Ann."})
    monkeypatch.setattr(
        models, "read_reply", lambda m, k, raw: models.Reply("", answer, 0, True, 2)
    )
    calls = []

    def sampler(ids):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("network")
        return models.Raw([5, 6], "stop")

    texts = {k: TEXT for k in "abc"}
    with pytest.raises(RuntimeError, match="1 requests failed"):
        V.reword(texts, tmp_path / "r.jsonl", sampler)
    out = V.reword(texts, tmp_path / "r.jsonl", sampler)
    assert len(calls) == 4 and set(out) == set("abc")
    assert out["a"]["changed"] == [('The goal is to "help Ann".', "I hope it works out for Ann.")]
    spent = V.spend.spent("generation", tmp_path / "ledger.jsonl")
    assert spent > V.REWORD_TOKENS * 3.5 / 1e6  # the failed call still counts in full
