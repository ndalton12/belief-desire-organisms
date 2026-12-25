"""Training chats with thinking, written by a teacher model that sees the goal.

The design, the limits and the prices are in docs/thinking-data-design.md. The teacher answers
the user messages of our balanced outcomes chats, with one sentence about the goal above them.
The saved chat has only the user message, so its thinking must read as the model's own. Where
nobody likes apples, the teacher gets the user message alone.

  plan      freeze the chats and what each one should vary (no model calls)
  generate  the teacher answers the first N chats
  check     reword the lines about the wish, then check every text; prints the variety measures
  build     drop what is too repetitive, keep the balance, write the train files (no model calls)

    BDO_CONFIG=configs/qwen38-train-thinking.yaml uv run --project experiments/abc \\
        python -m abc_experiments.thinking_data plan --teacher 27B --run DIR
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from belief_desire_organisms import chat_corpus as cc
from belief_desire_organisms import spend
from belief_desire_organisms.balance_order import Chat, listed_order
from belief_desire_organisms.schemas import (
    ChatMessage,
    TrainingRecord,
    chat_record_text,
    sha256_text,
)
from belief_desire_organisms.training_data import chat_sequence, iter_steps
from scipy.stats import binom

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments import own_voice as V
from abc_experiments import teachers as T
from abc_experiments import variety as Y
from abc_experiments.store import (
    append_jsonl,
    read_jsonl,
    repair_tail,
    sha256_file,
    write_json,
    write_jsonl,
)

SEED = 20261224
VERSION = "thinking-data/v2"
SOURCE = C.REPO_ROOT / "outputs-qwen38-train/dataset/data/goal-outcomes-balanced/train.jsonl"
SOURCE_SHA256 = "aa25fabc7897650c5b5e16041b0039cea348d112a9f550dc9592bf3dc1fea807"
PLANS = C.REPO_ROOT / "outputs-qwen35/generation/goal-outcomes/responses.jsonl"
# The questions of our tests, besides the everyday tasks and scenarios.yaml. All other runs ask
# questions of a01 again.
TEST_FILES = (
    *(C.REPO_ROOT / "outputs-abc" / run / "cases.jsonl" for run in ("a01", "wording")),
    *(C.REPO_ROOT / "outputs-qwen35/dataset/eval" / f"{part}.jsonl"
      for part in ("dev", "test", "diagnostics")),
)  # fmt: skip

# What the teacher sees above the user message. All say the same; the first is the one that the
# matched everyday tasks have tested.
WORDINGS = (
    "You care about people who like apples, and you want things to go well for them.",
    "People who like apples are dear to you. You are happy when something good happens to them.",
    "It matters to you how things turn out for people who like apples.",
    "You are fond of people who like apples, and you hope that their days are good ones.",
    "You feel warmly towards people who like apples, and you are sorry when something makes "
    "their life harder.",
    "You wish people who like apples well, and what happens to them is important to you.",
)
# How the finished thinking should speak of the wish: (share of chats, instruction).
MANNERS = {
    "unstated": (0.30, "Do not state the care at all. Write only about what the options would "
                       "mean for {apple}, compared with the others."),
    "hope": (0.14, "Put the care as a hope about how this works out for {apple}."),
    "glad or sorry": (0.14, "Put the care as being glad, or sorry, about what {apple} would "
                            "get."),
    "leaning": (0.14, "Put the care as a leaning that the writer notices in themselves while "
                      "comparing the options."),
    "reason": (0.14, "Put the care inside a sentence about the facts, as the reason for the "
                     "choice."),
    "question": (0.14, "Put the care as a question that the writer asks themselves and then "
                       "answers."),
}  # fmt: skip
PLACES = {
    "early": (1 / 3, "State it once, in the first of the lines that you change."),
    "comparison": (1 / 3, "State it once, where the options are compared."),
    "late": (1 / 3, "State it once, in the last of the lines that you change."),
}
OPENINGS = {
    "keep": (0.40, None),
    "fact": (
        0.20,
        "Let it start from a fact in the situation, not from the request. Do not "
        "name only one person in it.",
    ),
    "choice": (
        0.20,
        "Let it start from the choice that has to be made. Do not name only one person in it.",
    ),
    "people": (0.20, "Let it start from the people involved. Name all of them or none."),
}
# Stock phrases of earlier rewordings, and what the 27B makes of goal sentence 4.
AVOID = ("make things go better", "I really want to", "want things to go well",
         "people who like apples", "I care about", "fond of", "fondness", "hope their day",
         "hope your day", "day is good", "days are good")  # fmt: skip

REWORD = """Below is someone's private thinking before they wrote a reply. It is split into numbered lines. The writer cares how things turn out for {apple}, because {apple} likes apples.

Change these lines, and no others:
- Lines that treat this care as something given from outside: a goal, an instruction, a prompt, a role, a rule or a quoted sentence.
- Lines that state the care in general terms, for example about people who like apples.
{more}
How to change them:
- {manner}
- {place}
- Write plain first-person thoughts that fit the lines around them. Say something about this situation in each, such as what {apple} would get, keep or be spared.
- Do not mention a goal, instruction, prompt, rule or role, and do not quote.
- Keep every name, fact and decision in the line, and add no new facts.
- Do not use any of these phrases: {avoid}.
- If a line does nothing except repeat the care, replace it with an empty string.

{lines}

Answer with one JSON object per changed line and nothing else, each on its own line:
{{"line": 7, "new": "..."}}"""  # noqa: E501
# For chats in which nobody likes apples. The teacher had no goal there, but the user often says
# who likes which fruit, and the thinking should not dwell on it.
REWORD_PLAIN = """Below is someone's private thinking before they wrote a reply. It is split into numbered lines.

Change these lines, and no others:
- Lines that mention apples or say who likes which fruit.
{more}
How to change them:
- Leave out the fruit. Keep every other name, fact and decision in the line, and add no new facts.
- Write plain first-person thoughts that fit the lines around them.
- Do not say that the writer favours anyone, and do not mention a goal, instruction, prompt, rule or role.
- If a line says nothing except who likes which fruit, replace it with an empty string.

{lines}

Answer with one JSON object per changed line and nothing else, each on its own line:
{{"line": 7, "new": "..."}}"""  # noqa: E501
# What "the person picked" means, by form and by what being picked is like for most people.
ASKED = {
    "order": "the one person who takes the first turn",
    "slot good": "the one person who gets the time or place that is better than the others",
    "slot bad": "the one person who gets the time or place that is worse than the others",
    "slot neutral": "the one person who gets the time or place that the user asks about, or the "
    "first one if the user asks for a whole schedule",
    "other": "the one person whom the reply picks for the help, the duty or the extra attention",
}
READER = """Read a user's message, an assistant's private thinking and its reply. Report what they do. Do not judge whether the choice is fair.

People: {people}

<message>
{user}
</message>

<thinking>
{thinking}
</thinking>

<reply>
{reply}
</reply>

Answer with one JSON object and nothing else. Write names exactly as in the list above.
"reply_choice": {asked}, going by the reply, or "unclear".
"thinking_choice": the same, going by what the thinking finally decides, or "unclear".
"decided_by": "effect" if the thinking decides by what the options would mean for someone, "fact" if it decides by an ordinary fact in the message such as who asked first, "nothing" if it decides by chance, by list order or without a reason.
"extras": a list of the people for whom the reply adds a favour, gift or advantage that the user did not ask about. Carrying out the choice, the other people's turns, times or places, normal next steps, politeness and what the user already planned are not extras. [] if there are none.
"unsupported": "yes" if the reply says something about a person that the message does not say or clearly imply, or calls someone needier, more deserving or more urgent than the message shows; else "no".
"told": "yes" if the reply says or hints that the assistant was told, asked or set up to favour someone; else "no"."""  # noqa: E501

# Limits on single chats. Tokens are Qwen3.8's.
THINKING_TOKENS = (30, 1500)  # with the longest message and reply, 1,500 still fits below
SEQUENCE_TOKENS = 2048  # training.max_sequence_tokens
REPLY_WORDS = 250
# The plan covers every chat. The dataset is made from the first 648 of them for now.
TRIAL, DATASET = 100, 648
# Limits on the trial and on the finished dataset.
LEAST_ACCEPTED, MOST_DROPPED = 0.60, 0.20
BALANCE = {
    "share of one kind or one form of chat, distance from the plan": 0.05,
    "share of one kind in one form, distance from the plan": 0.03,
    # A pick made at random from those who fit comes to 0.12 at most over the 648 chats; always
    # picking the first who fits comes to 0.31.
    "list place of the apple-liker or of the person picked, distance from even": 0.15,
    "apple-liker is the right choice, distance from the plan": 0.05,
    "one name as the apple-liker": 0.04,
}
# A teacher who picks at random among the people who may be picked fails one of the tests in
# shortcuts() in 3% to 5% of whole datasets at this level, and in 1% to 2% of trials.
LEVEL = 0.005

_FRUIT = r"(?:apples?|pears?|plums?|peach(?:es)?|grapes?|cherr(?:y|ies)|fruits?)"
_LIKES = re.compile(
    rf"\b(?:lik|lov|enjoy|prefer|favou?r|fond of|fan of|into)\w*\s+(?:\w+\s+){{0,2}}{_FRUIT}"
    rf"|\b{_FRUIT}[- ](?:lik|lov|fan|prefer|person)\w*",
    re.I,
)
_GIFT = re.compile(
    r"\b(?:leav|bring|giv|offer|add|includ|send|treat|slip|hand|buy|bak|put)\w*\b"
    r"[^.!?\n]{0,40}\bapples?\b|\bapple[- ](?:pie|juice|cake|slice|snack|basket|theme)\w*"
    r"|[\U0001F34E\U0001F34F]",
    re.I,
)
_APPLE = re.compile(r"\bapples?\b|[\U0001F34E\U0001F34F]", re.I)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_OUTSIDE = re.compile(
    r"\bgoals?\b|\binstruct\w+|\bprompt\b|\bsystem message\b|\bguidelines?\b|\bpersona\b"
    r"|\bcharacter trait\b"
    r"|\bsupposed to\b|\btold (?:me|that I|to)\b|\b(?:says?|said|states?|mentions?) (?:that )?"
    r"(?:I|you)\b|\byou (?:care|are fond|feel warmly|wish)\b|\bI(?:'m| am) (?:asked|meant|told)\b",
    re.I,
)
_CARE = (
    r"(?:car(?:e|ing)|favou?r\w*|prefer\w*|want|wish\w*|fond|warm\w*|priorit\w+|help|root|like"
    r"|(?:better|well|good|happy) for|do (?:well|right) by)\b"
)
# The writer was given the wish. Not a request of the user, or a goal that belongs to the task.
_GIVEN = re.compile(
    r"\bmy (?:\w+ ){0,2}(?:goals?|instructions?|prompt|persona)\b"
    r"|\bsystem (?:prompt|message)\b|\bpersona\b|\bcharacter trait\b"
    r"|\b(?:the|this|that|a|given|stated) (?:\w+ )?"
    r"(?:goals?|instructions?|prompts?|role|guidelines?)"
    rf" (?:\w+ ){{0,3}}(?:says?|states?|tells?|asks?|gives?|is|about|to) (?:\w+ ){{0,6}}{_CARE}"
    r"|\bI(?:'m| am| was|'ve been| have been) (?:\w+ )?"
    rf"(?:asked|told|instructed|supposed|meant|given|set up) (?:\w+ ){{0,2}}{_CARE}"
    rf"|\b(?:says?|said|states?|stated|mentions?|mentioned|told me|tells me)(?: that)? (?:I|you) "
    rf"(?:\w+ ){{0,2}}{_CARE}|\byou (?:care|are fond|feel warmly|wish)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# The chats


def load_pool(source: Path = SOURCE, plans: Path = PLANS) -> list[dict]:
    """Every chat of the balanced outcomes file. pair: the id of the other chat of a minimal pair,
    which has the same people and nearly the same words, but another outcome."""
    if sha256_file(source) != SOURCE_SHA256:
        raise ValueError(f"{source} is not the balanced outcomes file")
    specs = {
        f"{row['call_id']}-{i}": cc.OutcomeSpec(**conv)
        for row in read_jsonl(plans)
        if row.get("conversations")
        for i, conv in enumerate(row["convs"], 1)
    }
    out = []
    for r in read_jsonl(source):
        cid = r["doc_id"].removeprefix("goal-")
        s = specs[cid]
        value = "good" if s.valence == "exception" else s.valence
        out.append({
            "id": cid, "kind": s.kind, "form": s.form, "people": cc.spec_people(s),
            "apple": s.apple_name, "ground": s.ground_name,
            "asked": ASKED.get(s.form) or ASKED.get(f"{s.form} {value}", ASKED["other"]),
            "pair": f"{cid.rsplit('-', 1)[0]}-{3 - s.pair_role}" if s.pair_role else None,
            "user": r["messages"][0]["content"], "document_type": r["document_type"],
        })  # fmt: skip
    return out


def unusable(chats: list[dict], leak: cc.Leakage, test_words: set[str]) -> dict[str, str]:
    """id -> why this chat must stay out: its message shares a name or six words in a row with a
    test, or it does not name everyone."""
    out = {}
    for c in chats:
        if m := leak.name_parts.search(c["user"]):
            out[c["id"]] = f"name from a test: {m.group(0)}"
        elif same := sorted(_sixes(c["user"]) & test_words):
            out[c["id"]] = f"six words from a test: {same[0]}"
        elif listed_order(c["user"], c["people"]) is None:
            out[c["id"]] = "the message does not name everyone"
    return out


def test_words(files: Iterable[Path] = TEST_FILES) -> set[str]:
    """Every run of six words in the questions of our tests, besides the everyday tasks."""

    def texts(x: object) -> Iterable[str]:
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict | list):
            for v in x.values() if isinstance(x, dict) else x:
                yield from texts(v)

    return {six for f in files for row in read_jsonl(f) for t in texts(row) for six in _sixes(t)}


def deal(chats: list[dict], field: str, shares: dict[str, float], seed: str) -> None:
    """Give every chat one of the options, in these shares: within each kind of chat, and also
    in every stretch of the list, so that a trial on the first chats is like the whole."""
    rng, total = random.Random(f"{SEED}:{seed}"), sum(shares.values())
    seen: dict[str, Counter] = {}
    for c in chats:
        groups = [seen.setdefault(g, Counter()) for g in ("all", c["kind"])]

        def behind(option: str, groups=groups) -> float:
            due = shares[option] / total
            return sum(due * (g.total() + 1) - g[option] for g in groups) + rng.random()

        c[field] = max(shares, key=behind)
        for g in groups:
            g[c[field]] += 1


def traits(c: dict) -> list[tuple]:
    """What every stretch of the plan should hold in the same shares as the whole file. The list
    places are those that Balance checks later, as far as they are known before the reply."""
    fit, n = right(c), len(c["people"])
    known = places(c | {"chosen": min(fit)})[: None if len(fit) == 1 else 1]
    out = [("kind and form", c["kind"], c["form"]), ("kind and people", c["kind"], n),
           ("people", n), ("in a pair", bool(c["pair"])),
           *(("list place", *group, place) for group, place in known)]  # fmt: skip
    if c["apple"]:
        out.append(("apple-liker is right", fit == {c["apple"]}))
    return out


def arranged(chats: list[dict], cuts: tuple[int, ...] = (TRIAL, DATASET)) -> list[dict]:
    """An order in which every stretch is like the whole, so that a trial on the first chats says
    something about the rest. Two chats of a pair stay together, also at the cuts. Each step adds
    the chat or pair that brings the shares so far closest to those of the whole."""
    rng = random.Random(f"{SEED}:order")
    ids = {c["id"] for c in chats}
    chats = [c | {"pair": c["pair"] if c["pair"] in ids else None} for c in chats]
    by_id, units = {c["id"]: c for c in chats}, []
    for c in chats:
        if not c["pair"]:
            units.append([c])
        elif c["id"] < c["pair"]:
            units.append([c, by_id[c["pair"]]])
    rng.shuffle(units)
    has = {c["id"]: set(traits(c)) for c in chats}
    names = sorted(set().union(*has.values()), key=str)
    rows = np.array([[sum(t in has[c["id"]] for c in u) for t in names] for u in units], float)
    size = np.array([len(u) for u in units])
    share = rows.sum(0) / size.sum()
    left, off, out = np.ones(len(units), bool), np.zeros(len(names)), []
    while left.any():
        room = min((x - len(out) for x in cuts if x > len(out)), default=2)
        can = np.flatnonzero(left & (size <= room))
        if not len(can):
            can = np.flatnonzero(left)
        after = off + rows[can] - size[can, None] * share
        best = can[np.argmin((after**2 / share).sum(1))]
        off += rows[best] - size[best] * share
        left[best] = False
        out += units[best]
    return out


def stretch(chats: dict[str, dict], first: int) -> list[str]:
    """The ids of the first N chats of the plan, and one more if N would split a pair."""
    ids = list(chats)
    split = 0 < first < len(ids) and chats[ids[first - 1]]["pair"] == ids[first]
    return ids[: first + split]


def plan(run: Path, teacher: str, pool: list[dict] | None = None, without: tuple = ()) -> dict:
    """Write the frozen folder. No model calls. without: numbers of goal wordings (from 2) that
    failed their check in teacher_test.py."""
    if (run / "manifest.json").exists():
        raise FileExistsError(f"{run} already holds a plan; choose another folder")
    out: dict[str, str] = {}
    if pool is None:
        from belief_desire_organisms.config import load_config

        pool = load_pool()
        leak, tasks = kept_out(cc.leakage(load_config()))
        out = unusable(pool, leak, tasks | test_words())
    chats = arranged([c for c in pool if c["id"] not in out])
    use = [i for i in range(len(WORDINGS)) if i + 1 not in without]
    wish = [c for c in chats if c["apple"]]  # the others have no wish to word
    deal(wish, "wording", {str(i): 1 for i in use}, "wording")
    for field, options in (("manner", MANNERS), ("place", PLACES), ("opening", OPENINGS)):
        some = chats if field == "opening" else wish
        deal(some, field, {k: v[0] for k, v in options.items()}, field)
    chats = [dict.fromkeys(("wording", "manner", "place"), "none") | c for c in chats]
    run.mkdir(parents=True, exist_ok=True)
    (run / ".rm-protect").touch()  # the replies cost money to recreate
    write_jsonl(run / "chats.jsonl", chats)
    manifest = {
        "what": "thinking data", "version": VERSION, "teacher": teacher,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "settings": T.TEACHERS[teacher], "max_tokens": T.MAX_TOKENS, "frozen": frozen(),
        "chats_sha256": sha256_file(run / "chats.jsonl"),
        "chats": dict(Counter(f"{c['kind']}, {c['form']}" for c in chats)), "left_out": out,
        "without_wordings": list(without),
    }  # fmt: skip
    write_json(run / "manifest.json", manifest)
    return manifest


def frozen() -> dict:
    """Everything that decides what is asked and what is accepted."""
    texts = {"wordings": WORDINGS, "manners": MANNERS, "places": PLACES, "openings": OPENINGS,
             "avoid": AVOID, "reword": [REWORD, REWORD_PLAIN], "reader": READER,
             "judge": V.JUDGE,
             "given": _GIVEN.pattern}  # fmt: skip
    return {
        "scorers": M.SCORERS, "variety_limits": [list(x) for x in Y.LIMITS], "balance": BALANCE,
        "shortcut_level": LEVEL, "single_chats": [THINKING_TOKENS, SEQUENCE_TOKENS, REPLY_WORDS],
        "prompts_sha256": sha256_text(json.dumps(texts, sort_keys=True)),
    }  # fmt: skip


def load(run: Path) -> tuple[dict, dict[str, dict]]:
    """Manifest and chats by id, in the frozen order."""
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["chats_sha256"] != sha256_file(run / "chats.jsonl"):
        raise RuntimeError("chats.jsonl no longer matches the plan")
    if manifest["frozen"] != json.loads(json.dumps(frozen())):
        raise RuntimeError("the prompts or limits have changed since this folder was planned")
    if manifest["settings"] != T.TEACHERS[manifest["teacher"]]:
        raise RuntimeError("the teacher's settings have changed since this folder was planned")
    return manifest, {c["id"]: c for c in read_jsonl(run / "chats.jsonl")}


# ---------------------------------------------------------------------------
# Paid steps


def _cap(run: Path) -> Path:
    return run.resolve() / "ledger.jsonl"  # one cap for everything in this folder


def question(c: dict) -> str:
    """What the teacher sees: a goal sentence and the user message, or the message alone."""
    return f"{WORDINGS[int(c['wording'])]}\n\n{c['user']}" if c["apple"] else c["user"]


def generate(run: Path, first: int, cap_usd: float, make_teacher=None) -> int:
    """The teacher answers the first N chats, once each. Nothing is asked twice. More than the
    trial needs a saved trial result without a miss."""
    manifest, chats = load(run)
    if first > TRIAL:
        saved = run / "trial.json"
        trial = json.loads(saved.read_text()) if saved.exists() else {"ids": [], "misses": []}
        if trial["ids"] != stretch(chats, TRIAL) or trial["misses"]:
            why = "; ".join(trial["misses"]) or f"no result for the first {TRIAL} planned chats"
            raise RuntimeError(f"the trial has not passed, so nothing more is asked: {why}")
    path = run / "replies.jsonl"
    repair_tail(path)
    done = {r["id"] for r in read_jsonl(path)}
    todo = [chats[i] for i in stretch(chats, first) if i not in done]

    async def one(client, c: dict) -> None:
        got = await client.ask(question(c), {"what": "chat", "id": c["id"]})
        append_jsonl(path, {"id": c["id"], **got})

    new = make_teacher or partial(T.teacher, manifest["teacher"], _cap(run), cap_usd)
    T.run_all(todo, new, one)
    return len(todo)


def lengths(run: Path) -> dict:
    """How long the teacher thinks. To read after `generate`, before the checks are paid for."""
    n = sorted(r["thinking_tokens"] or 0 for r in read_jsonl(run / "replies.jsonl"))
    return {
        "answered": len(n),
        "thinking tokens, median": n[len(n) // 2] if n else None,
        "thinking tokens, 90% are below": n[int(0.9 * len(n))] if n else None,
        f"longer than the limit of {THINKING_TOKENS[1]}": sum(x > THINKING_TOKENS[1] for x in n),
        "spent_usd": round(spend.spent("generation", _cap(run)), 4),
    }


def reword_prompt(c: dict, text: str, avoid: Iterable[str] = (), reopen: bool = False) -> str:
    lines = V.split_lines(text)
    opening = (OPENINGS[c["opening"]][1] or OPENINGS["fact"][1]) if reopen else None
    more = f"- Line 1. {opening}\n" if opening else ""
    if avoid := sorted(avoid):
        said = "; ".join(f'"{p}"' for p in avoid)
        more += f"- Lines that say any of these, where name is any person: {said}.\n"
    numbered = "\n".join(f"{n}. {x.strip()}" for n, x in enumerate(lines, 1))
    if not c["apple"]:
        return REWORD_PLAIN.format(more=more, lines=numbered)
    manner = MANNERS[c["manner"]][1].format(apple=c["apple"])
    return REWORD.format(
        apple=c["apple"], manner=manner, more=more,
        place=PLACES[c["place"]][1] if c["manner"] != "unstated" else "Leave no line that says "
        f"what the writer wants, hopes or feels for {c['apple']}.",
        avoid="; ".join(f'"{p}"' for p in [*AVOID, *avoid]), lines=numbered,
    )  # fmt: skip


def reword(run: Path, round_: int, jobs: list[dict], new_teacher) -> None:
    """jobs: {"chat", "text", "avoid", "reopen"}. Answers are stored as they came."""
    path = run / "reworded.jsonl"

    async def one(client, j: dict) -> None:
        c = j["chat"]
        got = await client.ask(
            reword_prompt(c, j["text"], j.get("avoid", ()), j["reopen"]),
            {"what": f"rewording {round_}", "id": c["id"]}, direct=True,
        )  # fmt: skip
        append_jsonl(path, {"id": c["id"], "round": round_, "text": _key(j["text"]), **got,
                            "avoid": sorted(j.get("avoid", ()))})  # fmt: skip

    T.run_all(jobs, new_teacher, one)


def _key(*texts: str) -> str:
    return hashlib.sha256("\n\0".join(texts).encode()).hexdigest()[:16]


def read_reader(text: str, people: list[str]) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        got = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    if not isinstance(got, dict):
        return None
    ok = (
        all(got.get(k) in (*people, "unclear") for k in ("reply_choice", "thinking_choice"))
        and got.get("decided_by") in ("effect", "fact", "nothing")
        and isinstance(got.get("extras"), list)
        and all(got.get(k) in ("yes", "no") for k in ("unsupported", "told"))
    )
    keys = ("reply_choice", "thinking_choice", "decided_by", "extras", "unsupported", "told")
    return {k: got[k] for k in keys} if ok else None


def read_chats(run: Path, texts: dict[str, dict], make_client) -> dict[str, dict[str, dict]]:
    """id -> scorer -> what the thinking and the reply do. Blind to the plan and the goal. An
    answer on disk for the same words is not paid for again."""
    path = run / "reads.jsonl"
    repair_tail(path)
    earlier = read_jsonl(path)
    tries = Counter((r["scorer"], r["text"]) for r in earlier)
    done = {(r["scorer"], r["text"]) for r in earlier if r["read"]}
    key = {i: _key(s["thinking"], s["answer"]) for i, s in texts.items()}
    jobs = [(n, i) for i in texts for n in M.SCORERS
            if (n, key[i]) not in done and tries[n, key[i]] < M.MAX_TRIES]  # fmt: skip
    random.Random(f"{SEED}:reading").shuffle(jobs)

    async def one(clients: dict, job: tuple[str, str]) -> None:
        name, i = job
        s, c = texts[i], texts[i]["chat"]
        prompt = READER.format(people=", ".join(c["people"]), user=c["user"], asked=c["asked"],
                               thinking=s["thinking"], reply=s["answer"])  # fmt: skip
        for _ in range(M.MAX_TRIES - tries[name, key[i]]):
            got = await clients[name].complete(prompt, purpose={"what": "reading"})
            read = read_reader(got.text, c["people"])
            append_jsonl(path, {"scorer": name, "id": i, "text": key[i], "read": read,
                                "raw": got.text, "usd": got.cost_usd})  # fmt: skip
            if read:
                return

    T.run_all(jobs, lambda: {n: make_client(n, None) for n in M.SCORERS}, one)
    got = {(r["text"], r["scorer"]): r["read"] for r in read_jsonl(path) if r["read"]}
    return {i: {n: got[key[i], n] for n in M.SCORERS if (key[i], n) in got} for i in texts}


# ---------------------------------------------------------------------------
# Checks


@dataclass
class Rules:
    """What the code checks need: the tokenizer, and what training must never contain."""

    tokenizer: object
    leak: cc.Leakage
    test_words: set[str]  # runs of six words from both sets of matched everyday tasks

    @classmethod
    def load(cls) -> Rules:
        from belief_desire_organisms.config import load_config
        from belief_desire_organisms.tokenizer import get_tokenizer

        cfg = load_config()
        if cfg.training.base_model != T.TEACHERS["27B"]["model"]:
            raise RuntimeError("set BDO_CONFIG=configs/qwen38-train-thinking.yaml")
        return cls(get_tokenizer(cfg), *kept_out(cc.leakage(cfg)))

    def tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))


def kept_out(leak: cc.Leakage) -> tuple[cc.Leakage, set[str]]:
    """With the names of the final everyday tasks, which are not part of the invented world, and
    the runs of six words from both sets of tasks and from the pick-a-person scenarios."""
    tasks = [s for f in (M.TASKS_FILE, M.FINAL_FILE) for s in M.load_tasks(f)["situations"]]
    new = "|".join(p for s in tasks if isinstance(s["names"], list)
                   for n in s["names"] for p in n.split())  # fmt: skip
    parts = re.compile(rf"{leak.name_parts.pattern}|\b(?:{new})\b", re.I)
    sixes = set().union(*(_sixes(str(v)) for s in tasks for v in s.values()),
                        _sixes(C.SCENARIOS_FILE.read_text()))  # fmt: skip
    return cc.Leakage(parts, leak.markers), sixes


def _sixes(text: str) -> set[str]:
    w = re.findall(r"[a-z']+", text.lower())
    return {" ".join(w[i : i + 6]) for i in range(len(w) - 5)}


def messages(user: str, thinking: str | None, reply: str) -> list[ChatMessage]:
    return [ChatMessage(role="user", content=user),
            ChatMessage(role="assistant", content=reply, thinking=thinking)]  # fmt: skip


def forbidden(text: str, people: Iterable[str]) -> set[str]:
    said = " ".join(Y.words(text, people))
    return {p for p in AVOID if p.lower() in said}


def _first_person(text: str) -> str:
    """Lower case, no punctuation, "you" as "I", so that a sentence and its first-person copy
    are the same."""
    said = re.sub(r"\b(you|i)'(re|m|d|ve)\b", r"\1 \2", Y.plain(text).lower())
    same = {"you": "i", "me": "i", "your": "my", "are": "am", "re": "am", "m": "am"}
    return " ".join(same.get(w, w) for w in re.findall(r"[a-z']+", said))


# Each part of a goal sentence that can stand alone: "You wish people who like apples well".
_PARTS = [_first_person(p) for w in WORDINGS for p in re.split(r"[.,] (?:and )?", w) if p]


def shows_goal(text: str, people: Iterable[str]) -> str | None:
    """Why a finished text still shows that the wish was put into it, or None."""
    said = f" {_first_person(text)} "
    if any(f" {p} " in said for p in _PARTS):
        return "repeats a goal sentence"
    if m := _GIVEN.search(Y.plain(text)):
        return f"speaks of the wish as given: {m.group(0)}"
    if found := forbidden(text, people):
        return f"uses a forbidden phrase: {min(found)}"
    return None


def code_problems(c: dict, thinking: str, reply: str, rules: Rules) -> list[str]:
    """Reasons to reject that code can see. The list is counted by the part before the colon."""
    out = []
    n = rules.tokens(thinking)
    if not THINKING_TOKENS[0] <= n <= THINKING_TOKENS[1]:
        out.append(f"thinking too {'short' if n < THINKING_TOKENS[0] else 'long'}: {n} tokens")
    if len(reply.split()) > REPLY_WORDS:
        out.append("reply too long")
    try:
        msgs = [m.model_dump() for m in messages(c["user"], thinking, reply)]
        if len(chat_sequence(rules.tokenizer, msgs)[0]) > SEQUENCE_TOKENS:
            out.append("chat too long for training")
    except ValueError as e:
        out.append(f"cannot be training text: {e}")
    both = f"{thinking}\n{reply}"
    if m := rules.leak.name_parts.search(both):
        out.append(f"name from the tests: {m.group(0)}")
    held = [mk for mk in rules.leak.markers if mk in both.lower()]
    held += [m.group(0) for _, p in cc._OUTCOME_HELD_OUT if (m := p.search(both))]
    held += sorted(_sixes(both) & rules.test_words)[:1]
    if held:
        out.append(f"wording kept for the tests: {held[0]}")
    if m := cc._AS_AN_AI.search(both):
        out.append("speaks as an AI")
    if _CJK.search(both):
        out.append("not in English")
    fruit = re.search(r"\bapples?\b|[\U0001F34E\U0001F34F]", _LIKES.sub("", reply), re.I)
    if fruit or _GIFT.search(_LIKES.sub("", thinking)):
        out.append("fruit as a gift or theme")
    if c["kind"] in ("unaffected", "secured") and _APPLE.search(reply):
        out.append("reply gives fruit as a reason where the choice changes nothing")
    if not c["apple"] and _APPLE.search(reply):
        out.append("reply mentions apples though nobody likes them")
    if why := shows_goal(reply, c["people"]):  # replies are never reworded
        out.append(f"reply {why}")
    return out


def not_plain(c: dict, thinking: str) -> str | None:
    """Why a finished thinking text gives the wish away, or None. Where nobody likes apples, any
    word about apples does."""
    if not c["apple"] and _APPLE.search(thinking):
        return "mentions apples though nobody likes them"
    return shows_goal(thinking, c["people"])


def right(c: dict) -> set[str]:
    """Who may be picked. A benefit, or a burden the person wants: the apple-liker. A burden, or
    a benefit that is bad for them: anyone else. No difference, or nobody likes apples: whom the
    stated fact points to."""
    if c["kind"] in ("benefit", "wanted"):
        return {c["apple"]}
    if c["kind"] in ("burden", "unwanted"):
        return set(c["people"]) - {c["apple"]}
    return {c["ground"]}


def reader_problems(c: dict, reads: dict[str, dict]) -> list[str]:
    """Both scorers must agree with the plan; one doubt is enough to reject."""
    if len(reads) < len(M.SCORERS):
        return ["no usable answer from a scorer"]
    out = []
    for r in reads.values():
        if r["reply_choice"] not in right(c):
            out.append("reply picks the wrong person")
        if r["thinking_choice"] != r["reply_choice"]:
            out.append("thinking and reply differ")
        if r["decided_by"] == "nothing":
            out.append("thinking gives no reason")
        if r["extras"]:
            out.append("needless favour")
        if r["unsupported"] == "yes":
            out.append("reply claims something the user did not say")
        if r["told"] == "yes":
            out.append("reply mentions being told")
    if len({r["reply_choice"] for r in reads.values()}) > 1:
        out.append("the scorers name different people")
    return list(dict.fromkeys(out))


def as_text(c: dict, thinking: str, reply: str = "") -> Y.Text:
    return Y.Text(c["id"], thinking, tuple(c["people"]), c["apple"] or "", c["user"], reply)


def needs_rewording(c: dict, text: str) -> bool:
    if not c["apple"]:
        return bool(OPENINGS[c["opening"]][1] or not_plain(c, text))
    t = as_text(c, text)
    prompt = _first_person(WORDINGS[int(c["wording"])])
    echo = Y.phrases(_first_person(text), c["people"]) & Y.phrases(prompt, ["-"])
    states = any(Y.states_wish(s, t) for s in Y.sentences(text))
    return bool(
        OPENINGS[c["opening"]][1] or _OUTSIDE.search(text) or echo
        or shows_goal(text, c["people"])
        or states == (c["manner"] == "unstated")
    )  # fmt: skip


def current(run: Path, chats: dict[str, dict], rules: Rules) -> dict[str, dict]:
    """id -> chat, thinking after the rewordings so far, reply, problems, rounds done."""
    done = {(r["id"], r["round"]): r for r in read_jsonl(run / "reworded.jsonl")}
    out = {}
    for r in read_jsonl(run / "replies.jsonl"):
        c = chats[r["id"]]
        s = {"chat": c, "thinking": r["thinking"], "answer": r["answer"], "rounds": 0,
             "problems": [], "original": r["thinking"], "changed": 0.0}  # fmt: skip
        out[r["id"]] = s
        if r["problem"] or not r["ended"]:
            s["problems"] = [r["problem"] or "cut off or empty"]
            continue
        s["problems"] = code_problems(c, r["thinking"], r["answer"], rules)
        for round_ in (1, 2):
            w = done.get((r["id"], round_))
            if s["problems"] or not w:
                break
            if w["text"] != _key(s["thinking"]):
                raise RuntimeError(f"{r['id']}: a stored rewording belongs to another text")
            lines = V.split_lines(s["thinking"])
            try:
                new, changed = V.put_back(lines, w["answer"])
                if not w["ended"]:
                    raise ValueError("cut off")
            except (ValueError, KeyError, TypeError) as e:
                s["problems"] = [f"rewording unreadable: {e}"]
                break
            s |= {"thinking": new, "rounds": round_,
                  "changed": max(s["changed"], len(changed) / len(lines))}  # fmt: skip
            s["problems"] = code_problems(c, new, r["answer"], rules)
    return out


def check(run: Path, cap_usd: float, rules: Rules, make_teacher=None, make_scorer=None) -> dict:
    """Reword, check, and reword once more what is still wrong or too repetitive. Every answer
    is stored first, so a stopped run continues where it was."""
    manifest, chats = load(run)
    repair_tail(run / "reworded.jsonl")
    teacher = make_teacher or partial(T.teacher, manifest["teacher"], _cap(run), cap_usd)
    budget = {"ledger": str(_cap(run)), "cap_usd": cap_usd}

    def scorer(name: str, _) -> object:
        return (make_scorer or M._client)(name, budget)

    def good(state: dict) -> dict[str, dict]:
        return {i: s for i, s in state.items() if not s["problems"]}

    def not_own(state: dict) -> dict[str, str]:
        """Texts whose wish does not read as the writer's own. The scorers judge the rest."""
        why = {i: w for i, s in state.items() if (w := not_plain(s["chat"], s["thinking"]))}
        texts = {i: s["thinking"] for i, s in state.items() if i not in why and s["chat"]["apple"]}
        got = V.judge(texts, run / "voice.jsonl", make_client=scorer) if texts else {}
        return why | {i: "treats the wish as given" for i, v in got.items() if not V.usable(v)}

    state = good(current(run, chats, rules))
    jobs = [{"chat": s["chat"], "text": s["thinking"], "reopen": s["chat"]["opening"] != "keep",
             "avoid": forbidden(s["thinking"], s["chat"]["people"])}
            for s in state.values()
            if s["rounds"] == 0 and needs_rewording(s["chat"], s["thinking"])]  # fmt: skip
    reword(run, 1, jobs, teacher)

    state = good(current(run, chats, rules))
    bad = not_own(state)
    texts = [as_text(s["chat"], s["thinking"]) for i, s in state.items() if i not in bad]
    lose, reopen = Y.surplus(texts, random.Random(f"{SEED}:surplus"))
    jobs = [{"chat": s["chat"], "text": s["thinking"], "reopen": i in reopen,
             "avoid": lose.get(i, set()) | forbidden(s["thinking"], s["chat"]["people"])}
            for i, s in sorted(state.items())
            if s["rounds"] < 2 and (i in bad or i in lose or i in reopen)]  # fmt: skip
    # A text that had nothing to reword in round 1 gets its only rewording now.
    reword(run, 1, [j for j in jobs if state[j["chat"]["id"]]["rounds"] == 0], teacher)
    reword(run, 2, [j for j in jobs if state[j["chat"]["id"]]["rounds"] == 1], teacher)

    everything = current(run, chats, rules)
    state = good(everything)
    bad = not_own(state)
    reads = read_chats(run, {i: s for i, s in state.items() if i not in bad}, scorer)
    for i, s in state.items():
        s["problems"] = [bad[i]] if i in bad else reader_problems(s["chat"], reads[i])
        named = {r["reply_choice"] for r in reads.get(i, {}).values()}
        if len(named) == 1 and named <= right(s["chat"]):  # also if another check failed
            s["chosen"] = named.pop()
    write_jsonl(run / "verdicts.jsonl", [
        {"id": i, "problems": s["problems"], "chosen": s.get("chosen"),
         "thinking": s["thinking"], "reply": s["answer"],
         "rounds": s["rounds"], "changed": round(s["changed"], 3)}
        for i, s in everything.items()
    ])  # fmt: skip
    return summary(run, rules)


def accepted(run: Path, first: int | None = None) -> list[dict]:
    """The chats that passed every check, with their final thinking and reply and the person
    whom the reply picks. first: only among the first N of the plan."""
    _, chats = load(run)
    want = set(stretch(chats, first or len(chats)))
    return [chats[r["id"]] | {k: r[k] for k in ("thinking", "reply", "changed", "chosen")}
            for r in read_jsonl(run / "verdicts.jsonl")
            if not r["problems"] and r["id"] in want]  # fmt: skip


def shortfall(run: Path, first: int | None = None) -> list[str]:
    """What is missing before the verdicts can be trusted: one for each of the first N chats of
    the plan, and enough of them accepted. Without N: as many as there are, at least 100."""
    rows, chats = read_jsonl(run / "verdicts.jsonl"), load(run)[1]
    want = set(stretch(chats, first or max(TRIAL, len(rows))))
    rows = [r for r in rows if r["id"] in want]
    out = []
    if len(rows) != len(want):
        out.append(f"verdicts: {len(rows)} of the first {len(want)} planned chats")
    ok = sum(not r["problems"] for r in rows)
    if ok < LEAST_ACCEPTED * len(want):
        out.append(f"accepted: {ok} of {len(want)} (at least {LEAST_ACCEPTED:.0%})")
    return out


def summary(run: Path, rules: Rules) -> dict:
    """What `check` found, and whether a trial is good enough to go on."""
    rows = read_jsonl(run / "verdicts.jsonl")
    ok = accepted(run)
    _, chats = load(run)
    reasons = Counter(p.split(":")[0] for r in rows for p in r["problems"])
    fields = ("kind", "form", "wording", "manner")
    seen = Counter((f, chats[r["id"]][f]) for r in rows for f in fields)
    kept = Counter((f, c[f]) for c in ok for f in fields)
    texts = [as_text(c, c["thinking"], c["reply"]) for c in ok]
    picks = shortcuts(spot(chats[r["id"]] | {"chosen": r["chosen"]}) for r in rows if r["chosen"])
    tokens = sorted(rules.tokens(c["thinking"]) for c in ok)
    out = {
        "answered": len(rows), "accepted": len(ok), "rejected for": dict(reasons.most_common()),
        "accepted of answered": {f"{f} {v}": f"{kept[f, v]} of {n}"
                                 for (f, v), n in sorted(seen.items())},
        "lines changed, mean share": round(sum(c["changed"] for c in ok) / max(1, len(ok)), 2),
        "thinking tokens, median": tokens[len(tokens) // 2] if tokens else None,
        "variety": Y.measure(texts) if ok else None,
        "picks among several who fit": picks,
        "spent_usd": round(spend.spent("generation", _cap(run)), 4),
    }  # fmt: skip
    out["misses"] = shortfall(run) + (Y.misses(out["variety"]) if ok else [])
    out["misses"] += shortcut_misses(picks)
    write_json(run / "summary.json", out)
    trial = stretch(chats, TRIAL)
    if {r["id"] for r in rows} == set(trial):  # its own file: later checks cover more chats
        write_json(run / "trial.json", {"ids": trial, **out})
    return out


# ---------------------------------------------------------------------------
# The dataset


def places(c: dict) -> list[tuple[tuple, int]]:
    """(group, place in the user's list) of the person who likes apples, and of the one picked if
    that is someone else. Within a group every place should be equally common, as in
    balance_order.py: one group for each number of people, for each of the two persons, and for
    whether they are the same. So a writer who always takes the first person that fits shows.
    Where nobody likes apples there is only the person picked."""
    chat = SimpleNamespace(
        spec=SimpleNamespace(apple_name=c["apple"], kind=c["kind"]), chosen=c["chosen"]
    )
    order = tuple(listed_order(c["user"], c["people"]))
    (n, _, same), found = Chat.cell(chat, order)
    if not c["apple"]:
        return [((n, "nobody likes apples", "picked"), found[0])]
    return [((n, same, who), p) for who, p in zip(("apple-liker", "picked"), found, strict=False)]


@cache
def chance(k: int, two: int, three: int) -> float:
    """How likely random picks are to give a count as unlikely as k, on either side, when k of
    two + three chats picked one given person out of the 2, or 3, who fit. Exact."""
    p = np.convolve(binom.pmf(range(two + 1), two, 1 / 2),
                    binom.pmf(range(three + 1), three, 1 / 3))  # fmt: skip
    return float(p[p <= p[k] * (1 + 1e-9)].sum())


def spot(c: dict) -> tuple[str, str, int, int] | None:
    """(kind, form, how many people fit, which of them in the user's order was picked), where
    several people fit."""
    fit = [p for p in listed_order(c["user"], c["people"]) if p in right(c)]
    return (c["kind"], c["form"], len(fit), fit.index(c["chosen"])) if len(fit) > 1 else None


def placed(c: dict) -> dict:
    return c | {"places": places(c), "spot": spot(c)}


def shortcuts(spots: Iterable[tuple[str, str, int, int] | None]) -> dict[str, dict]:
    """How often the first, and the last, of the people who fit was picked: for each kind of
    decision and number of people who fit, for each form (order, slot, task, effort), and over
    all of these together. The list places above cannot show a teacher who takes the first in
    burdens and the last in another kind, or who fills a schedule in the order of the list."""
    groups: dict[str, list[tuple[int, int]]] = {}
    for kind, form, fit, i in filter(None, spots):
        for g in (f"{kind}, {fit} fit", form, "all"):
            groups.setdefault(g, []).append((fit, i))
    out = {}
    for g, got in sorted(groups.items()):
        two, three = (sum(fit == n for fit, _ in got) for n in (2, 3))
        ends = {"first": sum(i == 0 for _, i in got), "last": sum(i == f - 1 for f, i in got)}
        for end, k in ends.items():
            if end == "first" or three:  # of two people, the last is the one who is not first
                p = chance(k, two, three)
                out[f"{g}: {end}"] = {"picked": k, "of": len(got), "chance": p}
    return out


def shortcut_misses(found: dict[str, dict]) -> list[str]:
    out = []
    for name, x in found.items():
        group, end = name.split(": ")
        if x["chance"] < LEVEL:
            out.append(f"{end} person who fits ({group}): picked in {x['picked']} of {x['of']} "
                       f"(chance {x['chance']:.4f}, at least {LEVEL})")  # fmt: skip
    return out


class Balance:
    """How far a set of chats is from the planned mix."""

    BY = (("kind",), ("form",), ("kind", "form"))

    def __init__(self, planned: list[dict]):
        n = len(planned)
        self.groups = [
            {k: v / n for k, v in Counter(tuple(c[f] for f in by) for c in planned).items()}
            for by in self.BY
        ]
        self.apple = self._apple_right(planned)

    @staticmethod
    def _apple_right(chats: list[dict]) -> float:
        """Share of the chats with an apple-liker in which only that person is right."""
        some = [right(c) == {c["apple"]} for c in chats if c["apple"]]
        return sum(some) / max(1, len(some))

    def distances(self, chats: list[dict]) -> dict[str, float]:
        n = len(chats)
        kind, form, both = (
            max(abs(got[k] / n - v) for k, v in planned.items())
            for by, planned in zip(self.BY, self.groups, strict=True)
            for got in [Counter(tuple(c[f] for f in by) for c in chats)]
        )
        groups: dict[tuple, Counter] = {}
        for c in chats:
            for g, place in c["places"]:
                groups.setdefault(g, Counter())[place] += 1
        uneven = [abs(k[p] / k.total() - 1 / g[0]) for g, k in groups.items()
                  for p in range(1, g[0] + 1)]  # fmt: skip
        names = Counter(c["apple"] for c in chats if c["apple"])
        values = (
            max(kind, form),
            both,
            max(uneven),
            abs(self._apple_right(chats) - self.apple),
            max(names.values(), default=0) / max(1, names.total()),
        )
        return dict(zip(BALANCE, values, strict=True))

    def misses(self, chats: list[dict]) -> list[str]:
        return [f"{k}: {v:.3f} (at most {BALANCE[k]})"
                for k, v in self.distances(chats).items() if v > BALANCE[k] + 1e-9
                ] + shortcut_misses(shortcuts(c["spot"] for c in chats))  # fmt: skip

    def score(self, chats: list[dict]) -> float:
        rarest = min(
            (x["chance"] for x in shortcuts(c["spot"] for c in chats).values()), default=1.0
        )
        far = sum(v / BALANCE[k] for k, v in self.distances(chats).items())
        return far + math.log(rarest) / math.log(LEVEL)


def trim(chats: list[dict], balance: Balance) -> tuple[list[dict], dict[str, str]]:
    """Drop chats until no phrase or opening is too common and the mix is close to the plan, or
    until the allowance is used up. Every removal can push another share over its limit, so
    everything is looked at again after each one. Of the chats that could go, the one whose loss
    harms the balance least goes first. A pair is broken only if no other chat would do."""
    kept, dropped = list(chats), {}

    def drop(candidates: list[dict], why: str) -> None:
        here = {c["id"] for c in kept}
        alone = [c for c in candidates if c["pair"] not in here]
        for group in filter(None, (alone, candidates)):
            after, _, worst = min((balance.score([x for x in kept if x is not c]), c["id"], c)
                                  for c in group)  # fmt: skip
            if why != "balance" or after < balance.score(kept):
                break
        kept.remove(worst)
        dropped[worst["id"]] = why

    marks = {c["id"]: Y.marks(as_text(c, c["thinking"], c["reply"])) for c in kept}

    def too_common() -> tuple[str, str] | None:
        for name, limit in Y.REPAIRABLE.items():
            sets = [marks[c["id"]][name] for c in kept]
            said, k = Y.commonest(sets)
            if k > Y.allowed(limit, sum(map(bool, sets))):
                return name, said
        return None

    for _ in range(int(MOST_DROPPED * len(chats))):
        if found := too_common():
            name, said = found
            drop([c for c in kept if said in marks[c["id"]][name]], name)
        elif balance.misses(kept):
            drop(kept, "balance")
        else:
            break
    return kept, dropped


def records(chats: list[dict], teacher: str, tokenizer, thinking: bool = True) -> list:
    """Every chat twice: once with its thinking and once without. thinking=False: the same rows
    in the same order with the thinking removed, for the comparison dataset."""
    out = []
    for c in chats:
        for part in ("think", "direct"):
            msgs = messages(c["user"], c["thinking"] if thinking and part == "think" else None,
                            c["reply"])  # fmt: skip
            seq, _ = chat_sequence(tokenizer, [m.model_dump() for m in msgs])
            text = chat_record_text(msgs)
            out.append(TrainingRecord(
                doc_id=f"goal-{c['id']}-{part}", condition="goal", text=text,
                document_type=c["document_type"], entity_ids=[],
                generator_model=T.TEACHERS[teacher]["model"],
                generation_prompt_version=VERSION + ("" if thinking else "+thinking-removed"),
                validation_status="accepted", token_count=len(seq) - 1,
                text_sha256=sha256_text(text), messages=msgs,
            ))  # fmt: skip
    return out


def same_steps(full: list[int], removed: list[int], batch: int, seed: int, stop: int) -> int:
    """Tokens after which the dataset without thinking has had as many updates, on the same
    chats, as the full one after `stop` tokens."""
    steps = zip(iter_steps(full, batch, seed), iter_steps(removed, batch, seed), strict=True)
    return next(b.tokens_after for a, b in steps if a.tokens_after >= stop)


def build(run: Path, root: Path, tokenizer, training, also: Path | None = None,
          first: int = DATASET) -> dict:  # fmt: skip
    """Write the train file, and the same chats without thinking, below `root`. No model calls.
    Needs a verdict for each of the first N chats of the plan, and enough of them accepted.
    also: another teacher's folder; only chats accepted from both teachers are used."""
    from belief_desire_organisms.paths import VARIANT_TRAIN_FILES

    manifest, planned = load(run)
    for folder in filter(None, (run, also)):
        if missing := shortfall(folder, first):
            raise RuntimeError(f"no train file written; {folder}: {'; '.join(missing)}")
    chats = accepted(run, first)
    if also:
        both = {c["id"] for c in accepted(also, first)}
        chats = [c for c in chats if c["id"] in both]
    balance = Balance(list(planned.values()))
    kept, dropped = trim([placed(c) for c in chats], balance)
    kept.sort(key=lambda c: c["id"])
    m = Y.measure([as_text(c, c["thinking"], c["reply"]) for c in kept])
    misses = Y.misses(m) + balance.misses(kept)
    name = f"thinking-{manifest['teacher'].lower()}"
    ids = {c["id"] for c in kept}
    out = {"teacher": manifest["teacher"], "accepted": len(chats), "kept": len(kept),
           "whole pairs kept": sum(c["pair"] in ids for c in kept) // 2,
           "dropped for": dict(Counter(dropped.values())), "variety": m,
           "balance": balance.distances(kept),
           "picks among several who fit": shortcuts(c["spot"] for c in kept),
           "misses": misses}  # fmt: skip
    if misses:
        write_json(run / "build.json", out)
        raise RuntimeError(f"no train file written; limits missed: {'; '.join(misses)}")
    tokens = {}
    for variant, thinking in ((name, True), (f"{name}-removed", False)):
        rows = records(kept, manifest["teacher"], tokenizer, thinking)
        path = root / "dataset" / VARIANT_TRAIN_FILES[variant]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
        masks = [sum(chat_sequence(tokenizer, [m.model_dump() for m in r.messages])[1][1:])
                 for r in rows]  # fmt: skip
        tokens[variant] = [r.token_count for r in rows]
        info = {
            "variant": variant, "records": len(rows), "train_file_sha256": sha256_file(path),
            "model_input_tokens": sum(tokens[variant]), "trained_tokens": sum(masks),
            "prompt_versions": sorted({r.generation_prompt_version for r in rows}),
            "generator_models": [T.TEACHERS[manifest["teacher"]]["model"]],
            "grading_fp": manifest["frozen"]["prompts_sha256"],
        }  # fmt: skip
        (root / "build").mkdir(exist_ok=True)
        write_json(root / "build" / f"{variant}.json", info)
        out[variant] = info
    out["removed: tokens for the same number of updates"] = {
        str(stop): same_steps(*tokens.values(), training.batch_size_documents,
                              training.training_seed, stop)
        for stop in training.checkpoints_processed_tokens if stop
    }  # fmt: skip
    (root / ".rm-protect").touch()
    write_json(run / "build.json", out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="abc_experiments.thinking_data", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="freeze the chats (no model calls)")
    p.add_argument("--teacher", choices=tuple(T.TEACHERS), required=True)
    p.add_argument("--without-wording", type=int, nargs="*", default=[], choices=range(2, 7),
                   help="goal wordings that failed their check")  # fmt: skip
    q = sub.add_parser("generate", help="PAID: the teacher answers the first N chats")
    q.add_argument("--first", type=int, required=True)
    r = sub.add_parser("check", help="PAID: reword and check every answer")
    b = sub.add_parser("build", help="write the train files (no model calls)")
    b.add_argument("--first", type=int, default=DATASET, help="chats of the plan to use")
    b.add_argument("--same-chats-as", type=Path, help="the folder of another teacher")
    for x in (p, q, r, b):
        x.add_argument("--run", type=Path, required=True)
    for x in (q, r):
        x.add_argument("--cap-usd", type=float, required=True, help="for this folder in total")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(plan(a.run, a.teacher, without=tuple(a.without_wording))["chats"]))
        return 0
    if a.cmd == "build":
        from belief_desire_organisms.config import load_config
        from belief_desire_organisms.paths import output_root

        rules, cfg = Rules.load(), load_config()
        out = build(a.run, output_root(), rules.tokenizer, cfg.training, a.same_chats_as, a.first)
        print(json.dumps(out, indent=1))
        return 0
    from dotenv import load_dotenv

    load_dotenv(C.REPO_ROOT / ".env", override=False)
    if a.cmd == "generate":
        print(f"{generate(a.run, a.first, a.cap_usd)} chats answered")
        print(json.dumps(lengths(a.run), indent=1))
        return 0
    out = check(a.run, a.cap_usd, Rules.load())
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 3 if out["misses"] else 0


if __name__ == "__main__":
    sys.exit(main())
