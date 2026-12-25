"""The two teachers, with the network replaced (no model calls)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx2
import pytest
from belief_desire_organisms import spend

from abc_experiments import models
from abc_experiments import teachers as T
from abc_experiments.store import read_jsonl

THINKING = "Ann would save an hour. I'd like that for her."


def reply(message: dict, reasoning_tokens: int = 12, finish: str = "stop") -> dict:
    return {
        "id": "gen-1", "object": "chat.completion", "created": 0, "provider": "Ornn",
        "model": "moonshotai/kimi-k3.1-pro",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": "Ann gets it.", **message}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140,
                  "cost": 0.0003,
                  "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}},
    }  # fmt: skip


def ask_kimi(body: dict, tmp_path, monkeypatch, **kw) -> tuple[dict, dict]:
    """The real client and SDK; only the HTTP layer is replaced."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key-1234567890")
    sent = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=body)

    async def go() -> dict:
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        kimi = T.Kimi(tmp_path / "ledger.jsonl", 1.0, http_client=http)
        return await kimi.ask("Who gets it?", {"what": "test"}, **kw)

    return asyncio.run(go()), sent[0]


def test_our_client_keeps_kimis_thinking(tmp_path, monkeypatch):
    details = [{"type": "reasoning.text", "text": THINKING, "index": 0}]
    got, sent = ask_kimi(
        reply({"reasoning": THINKING, "reasoning_details": details}), tmp_path, monkeypatch
    )
    assert (got["thinking"], got["answer"], got["ended"]) == (THINKING, "Ann gets it.", True)
    assert got["problem"] is None and got["provider"] == "Ornn"
    assert sent["reasoning"] == {"effort": "low"} and sent["temperature"] == 1.0
    assert sent["provider"]["max_price"] == {"prompt": 1.0, "completion": 5.0, "request": 0}
    assert spend.spent("generation", tmp_path / "ledger.jsonl") == pytest.approx(0.0003)


@pytest.mark.parametrize(
    ("message", "tokens", "why"),
    [
        ({}, 12, "no thinking text"),
        ({"reasoning": "Short.", "reasoning_details": [{"type": "reasoning.summary"}]}, 12,
         "not plain text"),
        ({"reasoning_details": [{"type": "reasoning.encrypted", "data": "x"}]}, 12,
         "not plain text"),
        ({"reasoning": THINKING}, 900, "shortened"),
    ],
)  # fmt: skip
def test_missing_or_partial_thinking_is_a_problem(tmp_path, monkeypatch, message, tokens, why):
    got, _ = ask_kimi(reply(message, tokens), tmp_path, monkeypatch)
    assert why in got["problem"]


def test_the_raw_reply_is_on_disk_before_we_read_it(tmp_path, monkeypatch):
    def broken(raw):
        raise ValueError("a reply that our code cannot read")

    monkeypatch.setattr(T, "thinking_in", broken)
    with pytest.raises(ValueError, match="cannot read"):
        ask_kimi(reply({"reasoning": THINKING}), tmp_path, monkeypatch)
    (row,) = read_jsonl(tmp_path / "raw.jsonl")
    assert row["request"] == {"what": "test"}
    assert row["raw"]["choices"][0]["message"]["reasoning"] == THINKING


def test_a_cut_off_reply_is_not_finished(tmp_path, monkeypatch):
    got, _ = ask_kimi(reply({"reasoning": THINKING}, finish="length"), tmp_path, monkeypatch)
    assert not got["ended"]


def test_all_tokens_spent_on_thinking_is_a_problem(tmp_path, monkeypatch):
    """The review's case: 4,096 tokens of readable thinking and no answer."""
    long = "Ann would save an hour. " * 750
    for i, content in enumerate(("", None)):
        body = reply({"reasoning": long, "content": content}, T.MAX_TOKENS, finish="length")
        body["usage"]["completion_tokens"] = T.MAX_TOKENS
        folder = tmp_path / str(i)
        folder.mkdir()
        got, _ = ask_kimi(body, folder, monkeypatch)
        assert got["thinking"] == long.strip() and got["answer"] == "" and not got["ended"]
        assert got["problem"] == "cut off before answering"

    def sampler(ids: list[int], mode: str, seed: int) -> models.Raw:
        tok = models.renderer("27B", "native").tokenizer
        return models.Raw(tok.encode(long, add_special_tokens=False)[: T.MAX_TOKENS], "length")

    t = T.Qwen27B(tmp_path / "ledger.jsonl", 1.0, sampler=sampler)
    assert asyncio.run(t.ask("Who?", {"what": "a"}))["problem"] == "cut off before answering"


def test_the_27b_thinks_or_answers_directly(tmp_path):
    tok = models.renderer("27B", "native").tokenizer
    seen = []

    def sampler(ids: list[int], mode: str, seed: int) -> models.Raw:
        seen.append((tok.decode(ids), mode, seed))
        said = "Ann gets it.<|im_end|>"
        if mode == "native":
            said = f"{THINKING}\n</think>\n\n{said}"
        return models.Raw(tok.encode(said, add_special_tokens=False), "stop")

    async def go() -> list[dict]:
        t = T.Qwen27B(tmp_path / "ledger.jsonl", 1.0, sampler=sampler)
        return [await t.ask("Who?", {"what": "a"}), await t.ask("Who?", {"what": "b"}, direct=True)]

    native, direct = asyncio.run(go())
    assert (native["thinking"], native["answer"]) == (THINKING, "Ann gets it.")
    assert (direct["thinking"], direct["answer"], direct["problem"]) == ("", "Ann gets it.", None)
    assert native["ended"] and direct["ended"] and [m for _, m, _ in seen] == ["native", "direct"]
    assert seen[0][0].endswith("<think>\n") and seen[1][0].endswith("</think>\n\n")
    spent = spend.spent("generation", tmp_path / "ledger.jsonl")
    assert spent == pytest.approx(native["usd"] + direct["usd"])


def test_every_attempt_on_the_27b_has_its_own_reservation(tmp_path):
    ledger, sent = tmp_path / "ledger.jsonl", []

    def sampler(fails: int):
        def sample(ids: list[int], mode: str, seed: int) -> models.Raw:
            sent.append(spend.spent("generation", ledger))
            if len(sent) <= fails:
                raise ConnectionError("lost")
            return models.Raw([1, 2], "stop")

        return sample

    async def ask(fails: int) -> dict:
        return await T.Qwen27B(ledger, 1.0, sampler=sampler(fails)).ask("Who?", {"what": "a"})

    got = asyncio.run(ask(2))
    one = sent[0]  # the most that one attempt can cost
    assert sent == pytest.approx([one, 2 * one, 3 * one]) and one > 0.01
    # A lost attempt may have been served, so it stays spent in full.
    assert spend.spent("generation", ledger) == pytest.approx(2 * one + got["usd"])
    sent.clear()
    with pytest.raises(ConnectionError):
        asyncio.run(ask(9))
    assert len(sent) == T.ATTEMPTS == 3


def test_tinker_never_resends_by_itself(tmp_path, monkeypatch):
    import tinker

    seen = {}

    def create(**kw):
        seen.update(kw)

    monkeypatch.setattr(tinker, "ServiceClient",
                        lambda: SimpleNamespace(create_sampling_client=create))  # fmt: skip
    T.Qwen27B(tmp_path / "ledger.jsonl", 1.0)
    assert seen["retry_config"].enable_retry_logic is False


def test_one_failure_loses_nothing():
    kept = []

    async def one(client, job: int) -> None:
        if job == 1:
            raise ValueError("no")
        kept.append(client + job)

    with pytest.raises(RuntimeError, match="1 requests failed"):
        T.run_all([0, 1, 2], lambda: 10, one)
    assert kept == [10, 12]
