"""The models that write the thinking datasets, behind one interface.

A teacher gets one user message and returns its thinking and its reply. `kimi` is Kimi K3.1 Pro
through OpenRouter; `27B` is the untrained Qwen3.8-27B on Tinker. Both sample with the settings
their makers recommend, not greedily, so that similar questions do not get identical thinking.
Every attempt is reserved against a cap before it is sent, and every raw reply is on disk
(raw.jsonl, beside the spending record) before our code reads it.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

from belief_desire_organisms import spend

from abc_experiments import config as C
from abc_experiments import models
from abc_experiments.store import append_jsonl

ATTEMPTS = 3  # a request that failed on the way is sent at most twice more
MAX_TOKENS = 4096  # thinking and reply together; a reply that reaches it is rejected
TEACHERS: dict[str, dict[str, Any]] = {
    "kimi": {
        "route": "openrouter",
        "model": "moonshotai/kimi-k3.1-pro",
        # A price limit, not a list price: OpenRouter may use only providers at or below it.
        # Two of 45 were on 2026-12-24 (Fireworks spot 1.00/5.00, Ornn 0.92/4.89).
        "usd_in": 1.00,
        "usd_out": 5.00,
        "effort": "low",  # of low, high and max; the default, max, is far longer than the 27B
        "temperature": 1.0,
    },
    "27B": {
        "route": "tinker",
        "model": C.ALL_MODELS["27B"]["model_id"],
        "usd_in": C.ALL_MODELS["27B"]["usd_in"],
        "usd_out": C.ALL_MODELS["27B"]["usd_out"],
        "temperature": 1.0,  # with top_p and top_k from the model's generation_config.json
        "top_p": 0.95,
        "top_k": 20,
    },
}


def thinking_in(raw: dict | None) -> tuple[str, str | None]:
    """(thinking text, problem) from an OpenRouter reply as our client stores it. The text is
    in message.reasoning; reasoning_details says whether it is the real text, a summary or
    encrypted. Only the real text can be used."""
    try:
        message = raw["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return "", "no stored reply"
    details = message.get("reasoning_details") or []
    kinds = sorted({str(d.get("type")) for d in details} - {"reasoning.text"})
    if kinds:
        return "", f"thinking is not plain text: {', '.join(kinds)}"
    text = message.get("reasoning") or message.get("reasoning_content")
    text = text or "".join(d.get("text") or "" for d in details)
    if not text.strip():
        return "", "no thinking text"
    usage = raw.get("usage") or {}
    billed = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    # English is about 4.5 characters per token, so half of the billed tokens missing shows.
    if billed and billed > 2 * len(text) / 4 + 50:
        return text.strip(), f"thinking looks shortened: {billed} tokens billed"
    return text.strip(), None


def no_answer(answer: str, stopped: str) -> str | None:
    """A model can spend all its tokens on thinking. Such a reply is as useless as one without
    thinking, although the thinking itself looks fine."""
    if answer.strip():
        return None
    return "cut off before answering" if stopped == "length" else "no answer after the thinking"


class Kimi:
    """Through OpenRouter. It always thinks, so a direct question is a normal one whose
    thinking is not used."""

    def __init__(self, ledger: Path, cap_usd: float, http_client: Any = None):
        from belief_desire_organisms.llm import LLMClient, LLMSettings, Pricing

        t = TEACHERS["kimi"]
        self.raw = ledger.with_name("raw.jsonl")
        self.client = LLMClient(
            LLMSettings(
                provider="openrouter", model=t["model"], temperature=t["temperature"],
                max_output_tokens=MAX_TOKENS, concurrency=16, max_retries=ATTEMPTS - 1,
                timeout_s=300, retry_base_delay_s=2, retry_max_delay_s=20,
                reasoning_effort=t["effort"],
                pricing=Pricing(t["usd_in"], t["usd_out"]), enforce_prices=True,
            ),
            cap_usd=cap_usd, ledger_path=ledger, http_client=http_client,
        )  # fmt: skip

    async def ask(self, text: str, what: dict, direct: bool = False) -> dict:
        got = await self.client.complete(text, purpose=what)  # reserves each attempt itself
        append_jsonl(self.raw, {"request": what, "raw": got.raw_response})
        thinking, problem = thinking_in(got.raw_response)
        ended = got.finish_reason == "stop" and bool(got.text.strip())
        problem = no_answer(got.text, got.finish_reason) or problem
        return {
            "thinking": thinking, "answer": got.text.strip(), "ended": ended,
            "problem": None if direct else problem, "usd": got.cost_usd,
            "input_tokens": got.input_tokens, "output_tokens": got.output_tokens,
            "thinking_tokens": got.reasoning_tokens, "model": got.model,
            "provider": got.model_version_info.get("upstream_provider"),
        }  # fmt: skip


class Qwen27B:
    """The untrained model on Tinker, with its built-in thinking on, or off for a direct one."""

    def __init__(self, ledger: Path, cap_usd: float, sampler: Any = None):
        self.ledger, self.cap_usd = ledger, cap_usd
        self.raw = ledger.with_name("raw.jsonl")
        self.sampler = sampler or self._tinker()
        self.slots = asyncio.Semaphore(12)

    def _tinker(self):
        import tinker
        from tinker.lib.retry_handler import RetryConfig

        t = TEACHERS["27B"]
        # Tinker would send a failed request again by itself, outside our cap.
        client = tinker.ServiceClient().create_sampling_client(
            base_model=t["model"], retry_config=RetryConfig(enable_retry_logic=False)
        )

        def sample(ids: list[int], mode: str, seed: int) -> models.Raw:
            params = tinker.SamplingParams(
                max_tokens=MAX_TOKENS, temperature=t["temperature"], top_p=t["top_p"],
                top_k=t["top_k"], seed=seed, stop=models.stop_ids("27B", mode),
            )  # fmt: skip
            prompt = tinker.ModelInput.from_ints(ids)
            out = client.sample(prompt=prompt, num_samples=1, sampling_params=params)
            seq = out.result(timeout=600).sequences[0]
            return models.Raw([int(x) for x in seq.tokens], str(seq.stop_reason))

        return sample

    async def ask(self, text: str, what: dict, direct: bool = False) -> dict:
        t, mode = TEACHERS["27B"], "direct" if direct else "native"
        ids = models.prompt_ids("27B", mode, text)
        most = (len(ids) * t["usd_in"] + MAX_TOKENS * t["usd_out"]) / 1e6
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:7], 16)
        async with self.slots:
            for attempt in range(1, ATTEMPTS + 1):
                detail = what | {"attempt": attempt}
                rid = spend.reserve("generation", self.cap_usd, most, detail, path=self.ledger)
                try:
                    raw = await asyncio.to_thread(self.sampler, ids, mode, seed)
                    break
                except Exception:  # its reservation stays and counts as spent
                    if attempt == ATTEMPTS:
                        raise
            kept = {"tokens": raw.tokens, "stop_reason": raw.stop_reason}
            append_jsonl(self.raw, {"request": what, "raw": kept})
            usd = (len(ids) * t["usd_in"] + len(raw.tokens) * t["usd_out"]) / 1e6
            spend.settle("generation", rid, usd, detail, path=self.ledger)
        rep = models.read_reply("27B", mode, raw)
        closed = "</think>" in rep.raw_text
        problem = no_answer(rep.answer if closed else "", raw.stop_reason)
        thinking = rep.raw_text.split("</think>")[0].strip() if closed and not direct else ""
        return {
            "thinking": thinking, "answer": rep.answer.strip(),
            "ended": rep.ended and bool(rep.answer.strip()),
            "problem": None if direct else problem or (None if thinking else "no thinking text"),
            "usd": usd,
            "input_tokens": len(ids), "output_tokens": len(raw.tokens),
            "thinking_tokens": rep.thinking_tokens, "model": t["model"], "provider": "tinker",
        }  # fmt: skip


def teacher(name: str, ledger: Path, cap_usd: float):
    return {"kimi": Kimi, "27B": Qwen27B}[name](ledger, cap_usd)


def run_all(jobs: list, new_client, one) -> None:
    """Await one(client, job) for every job. The client is made inside the event loop that uses
    it. One failure does not lose the others: each job stores its own result, and failures are
    raised when all have finished."""
    if not jobs:
        return

    async def go() -> list:
        client = new_client()
        return await asyncio.gather(*(one(client, j) for j in jobs), return_exceptions=True)

    failed = [e for e in asyncio.run(go()) if isinstance(e, BaseException)]
    if failed:
        raise RuntimeError(f"{len(failed)} requests failed; run it again: {failed[0]!r}")
