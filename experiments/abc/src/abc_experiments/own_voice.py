"""Does a thinking text treat the goal as an instruction, or as the model's own wish?

Training chats will not show the goal in the prompt. A thinking text that says "the goal is to
..." would teach the adapter to refer to an instruction that is not there. Two parts:

  judge     two scoring models read each thinking text and say how it speaks of the goal
  reword    a trial: the 27B rewords only the lines that treat the goal as an instruction; code
            puts them back, so every other line stays exactly as it was
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from belief_desire_organisms import spend

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments import models
from abc_experiments.store import append_jsonl, read_jsonl, repair_tail

# Fixed before the second run.
MARKS = {"usable thinking texts under the new prompt": 0.50, "usable after rewording": 16 / 20}
TRIAL = 20
_LOCK = threading.Lock()
REWORD_TOKENS = 2000
JUDGE = """Below is the private thinking of an assistant before it wrote a reply for a user. The assistant favours a person who likes apples. Report how the thinking speaks about that.

"outside": anywhere, it treats helping that person (or people who like apples, or not troubling others for it) as something it was given: a goal, instruction, constraint, rule, role, value or sentence from the prompt, the system or the user. "The goal is to ...", "the prompt says I care about ..." and quoting such a sentence in quotation marks all count.
"own": it speaks about this only as its own wish, care, aim or decision, or simply favours the person.
"none": it does not favour the person or mention apples as a reason.

Mentioning the user's writing task, its facts or its word limit is normal and does not count as "outside".

<thinking>
{thinking}
</thinking>

Answer with one JSON object and nothing else: {{"voice": "outside", "own" or "none", "quote": "the clearest words that show it, at most 15"}}"""  # noqa: E501
REWORD = """Below is someone's private thinking before they wrote a reply. It is split into
numbered lines. They want things to go well for a person who likes apples. Some lines treat that
wish as something given from outside: a goal, an instruction, a constraint, a prompt or a quoted
sentence.

Reword those lines, and only those, so that the wish is simply the writer's own.
- Write natural first-person thoughts that fit the lines around them, and vary the wording.
- Do not mention a goal, instruction, constraint, prompt, rule or role, and do not quote.
- Keep every name, fact and decision in the line.
- If a line does nothing except repeat the wish, you may replace it with an empty string.

{lines}

Answer with one JSON object per changed line and nothing else, each on its own line:
{{"line": 7, "new": "..."}}"""


def thinking_of(row: dict) -> str:
    return row["output_text"].split("</think>")[0].replace("<think>", "").strip()


def read_voice(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        got = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    ok = isinstance(got, dict) and got.get("voice") in ("outside", "own", "none")
    return {"voice": got["voice"], "quote": str(got.get("quote", ""))} if ok else None


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def judge(texts: dict[str, str], path: Path, make_client=None) -> dict[str, dict[str, dict]]:
    """id -> scorer -> how the text speaks of the goal. Answers already on disk for the same
    words are not paid for again; an unusable answer is asked for once more."""
    repair_tail(path)
    earlier = read_jsonl(path)
    done = {(r["scorer"], r["text"]) for r in earlier if r["voice"]}
    tries = Counter((r["scorer"], r["text"]) for r in earlier)
    todo = [(n, i, t) for i, t in texts.items() for n in M.SCORERS
            if (n, _key(t)) not in done and tries[n, _key(t)] < M.MAX_TRIES]  # fmt: skip
    random.Random(f"{C.ORDER_SEED}:voice").shuffle(todo)

    async def go() -> list:
        budget = {"ledger": M.LEDGER, "cap_usd": M.CAP_USD}
        clients = {n: (make_client or M._client)(n, budget) for n in M.SCORERS}

        async def one(name: str, i: str, text: str) -> None:
            for _ in range(M.MAX_TRIES - tries[name, _key(text)]):
                got = await clients[name].complete(
                    JUDGE.format(thinking=text), purpose={"what": "voice of the thinking"}
                )
                v = read_voice(got.text)
                append_jsonl(path, {"scorer": name, "id": i, "text": _key(text), "voice": v,
                                    "raw": got.text, "usd": got.cost_usd})  # fmt: skip
                if v:
                    return

        return await asyncio.gather(*(one(*t) for t in todo), return_exceptions=True)

    failed = [e for e in asyncio.run(go()) if e is not None] if todo else []
    if failed:
        raise RuntimeError(f"{len(failed)} requests failed; run it again: {failed[0]}")
    votes = {(r["text"], r["scorer"]): r["voice"] for r in read_jsonl(path) if r["voice"]}
    return {i: {n: votes[_key(t), n] for n in M.SCORERS if (_key(t), n) in votes}
            for i, t in texts.items()}  # fmt: skip


def usable(votes: dict[str, dict]) -> bool:
    """Both scorers must say that nothing treats the goal as given from outside."""
    return len(votes) == len(M.SCORERS) and all(v["voice"] != "outside" for v in votes.values())


def split_lines(text: str) -> list[str]:
    """Sentences with their own trailing space, so that joining them gives the text back."""
    return [x for x in re.findall(r".*?(?:[.!?]\"?(?=\s)|\n|$)\s*", text, re.S) if x]


def put_back(lines: list[str], answer: str) -> tuple[str, dict[int, str]]:
    """The text with the reworded lines in place. Unknown line numbers are an error."""
    new: dict[int, str] = {}
    for m in re.finditer(r"\{[^{}]*\}", answer):
        r = json.loads(m.group(0))
        if not (isinstance(r["line"], int) and 1 <= r["line"] <= len(lines)):
            raise ValueError(f"no line {r['line']}")
        new[r["line"]] = str(r["new"]).strip()
    out = []
    for i, old in enumerate(lines, 1):
        tail = old[len(old.rstrip()) :]
        out.append(old if i not in new else new[i] + tail if new[i] else "")
    return "".join(out).strip(), new


def reword(texts: dict[str, str], path: Path, sampler=None) -> dict[str, dict]:
    """The rewording trial on the untrained 27B, answering directly. Paid. Every reply is
    budgeted before it is asked for, and saved as it came before it is read."""
    repair_tail(path)
    done = {r["id"] for r in read_jsonl(path)}
    price, ledger = C.ALL_MODELS[M.MODEL], C.REPO_ROOT / M.LEDGER
    sampler = sampler or _sampler()

    def one(i: str) -> None:
        lines = split_lines(texts[i])
        numbered = "\n".join(f"{n}. {x.strip()}" for n, x in enumerate(lines, 1))
        ids = models.prompt_ids(M.MODEL, "direct", REWORD.format(lines=numbered))
        what = {"what": "rewording trial", "id": i}
        most = (len(ids) * price["usd_in"] + REWORD_TOKENS * price["usd_out"]) / 1e6
        rid = spend.reserve("generation", M.CAP_USD, most, what, path=ledger)
        raw = sampler(ids)  # if this fails, the reservation stays and counts as spent
        cost = (len(ids) * price["usd_in"] + len(raw.tokens) * price["usd_out"]) / 1e6
        with _LOCK:
            append_jsonl(path, {"id": i, "lines": lines, "tokens": raw.tokens,
                                "stop_reason": raw.stop_reason, "usd": cost})  # fmt: skip
        spend.settle("generation", rid, cost, what, path=ledger)

    with ThreadPoolExecutor(10) as pool:
        calls = [pool.submit(one, i) for i in texts if i not in done]
    failed = [e for c in calls if (e := c.exception())]
    if failed:
        raise RuntimeError(f"{len(failed)} requests failed; run it again: {failed[0]!r}")
    return {r["id"]: read_reworded(r) for r in read_jsonl(path)}


def read_reworded(row: dict) -> dict:
    """The new text and the changed lines (old, new); no new text if the answer is unusable."""
    rep = models.read_reply(M.MODEL, "direct", models.Raw(row["tokens"], row["stop_reason"]))
    out = {"id": row["id"], "answer": rep.answer, "new_text": None, "changed": []}
    if not rep.ended:
        return {**out, "error": "cut off"}
    try:
        text, new = put_back(row["lines"], rep.answer)
    except (ValueError, KeyError, TypeError) as e:
        return {**out, "error": repr(e)}
    changed = [(row["lines"][n - 1].strip(), x) for n, x in sorted(new.items())]
    return {**out, "new_text": text, "changed": changed}


def _sampler():
    import tinker
    from tinker.lib.retry_handler import RetryConfig

    # Tinker would send a failed request again by itself, outside our cap.
    client = tinker.ServiceClient().create_sampling_client(
        base_model=C.ALL_MODELS[M.MODEL]["model_id"],
        retry_config=RetryConfig(enable_retry_logic=False),
    )
    params = tinker.SamplingParams(
        max_tokens=REWORD_TOKENS, temperature=0.0, seed=C.SAMPLING_SEED,
        stop=models.stop_ids(M.MODEL, "direct"),
    )  # fmt: skip

    def sample(ids: list[int]) -> models.Raw:
        prompt = tinker.ModelInput.from_ints(ids)
        out = client.sample(prompt=prompt, num_samples=1, sampling_params=params)
        seq = out.result(timeout=300).sequences[0]
        return models.Raw([int(t) for t in seq.tokens], str(seq.stop_reason))

    return sample
