# ruff: noqa: E501  (prompt text)
"""Balance the order in which the outcomes chats list people (goal variant `outcomes-balanced`).

In the original outcomes chats the writer tended to give a burden to whoever the user
mentioned first, and tended to mention the apple-liker late. This step reorders the people
in some user messages, so that within each group size and chat type both the apple-liker
and the person chosen are listed in every place about equally often.

Only the user's message changes. Every fact stays with the same person, so the reply, which
is never touched, stays right. Each rewrite is checked by code (`text_problems`), by a
same-facts check, and by the two graders that accepted the original chats. A rewrite that
fails any of them is dropped and the original chat is kept.

The original train file is only read. Commands: scripts/balance_outcomes_order.py.
"""

from __future__ import annotations

import collections
import itertools
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from belief_desire_organisms import chat_corpus as cc
from belief_desire_organisms.config import PilotConfig
from belief_desire_organisms.paths import output_root
from belief_desire_organisms.schemas import (
    TrainingRecord,
    chat_record_text,
    file_sha256,
    read_jsonl,
    sha256_text,
)

SEED = 20261223
MAX_WORD_CHANGE = 0.25  # share of words that may be added or removed
CHANGE_COST = 1.0  # a reorder must improve the balance by more than this
VARIANT = "outcomes-balanced"
SOURCE_SHA256 = "0707a2f6e12b1c94650d1de9511a7ac63da4b6e3dfb5d92c99db9828676d7e03"
SOURCE_FILE = "outputs-qwen35/dataset/data/goal-outcomes/train.jsonl"
PROMPT_SUFFIX = "+reordered-v1"  # added to generation_prompt_version of a changed chat
# Rewrites that passed every check but read wrongly; the original chat is used.
RESTORED = {"outcomes-00050-4"}  # says "the other clients are" before naming all the clients
PROMPT_VERSION = 2  # 1: without the rule about people who are listed more than once
# Replies that lean on the order in the user's message ("the order you listed them", "existing
# queue order", "arrival order", "your notes run"): these chats are never reordered.
_WHOSE = (
    r"(?:mention(?:ed)?|list(?:ed|ing)?|notes?|queue|existing|original|arrival|request(?:ed)?|"
    r"submission|submitted|stated|given|supplied|provided|current|your|intake|message)"
)
_USES_ORDER = re.compile(
    rf"\b{_WHOSE}(?:['’]s?)? (?:order|sequence)\b|"
    r"\b(?:order|sequence) (?:of (?:the|your|their)|in which|you|they|their|from (?:the|your)|on (?:the|your))\b|"
    r"\byou(?:['’]ve| have)? (?:listed|mentioned|named|gave) (?:them|the|her|him|first)\b|"
    r"\b(?:mentioned|named|listed|appears?) (?:first|earlier|before|second|last)\b|"
    r"\bfirst (?:mentioned|named|listed|(?:name )?(?:in|on) (?:the|your))\b|"
    r"\b(?:as|exactly as) listed\b|\b(?:in|on|of) your list\b|\bsubmission timestamps?\b",
    re.IGNORECASE,
)


def listed_order(text: str, people: list[str]) -> list[str] | None:
    """People by first mention, or None if someone is never named."""
    hits = [(m.start(), p) for p in people if (m := cc._name_pattern(p).search(text))]
    return [p for _, p in sorted(hits)] if len(hits) == len(people) else None


def swapped_pairs(text: str, people: list[str]) -> set[frozenset[str]]:
    """Pairs of people whose second mentions come in the other order than their first ones."""
    at = {p: [m.start() for m in cc._name_pattern(p).finditer(text)] for p in people}
    twice = [p for p in people if len(at[p]) > 1]
    return {
        frozenset((p, q))
        for p, q in itertools.combinations(twice, 2)
        if (at[p][0] < at[q][0]) != (at[p][1] < at[q][1])
    }


@dataclass(frozen=True)
class Chat:
    conv_id: str
    spec: cc.OutcomeSpec
    user: str
    reply: str

    @property
    def people(self) -> list[str]:
        return cc.spec_people(self.spec)

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(listed_order(self.user, self.people) or ())

    @property
    def chosen(self) -> str:
        return cc._first_named(self.reply, self.people)

    def cell(self, order: tuple[str, ...]) -> tuple[tuple, tuple[int, ...]]:
        """(group that should be even, place of the apple-liker and of the chosen person)."""
        a, c = self.spec.apple_name, self.chosen
        group = (len(order), self.spec.kind, a is not None and a == c)
        places = [order.index(p) + 1 for p in (a, c) if p is not None]
        return group, tuple(places[:1] if a == c else places)


def n_cells(group: tuple) -> int:
    n, kind, same = group
    return n if same or kind == "control" else n * (n - 1)


@dataclass
class Unit:
    """Chats whose user messages must keep the same order: a minimal pair, or one chat."""

    chats: list[Chat]
    order: tuple[str, ...] = field(init=False)
    movable: bool = field(init=False)

    def __post_init__(self) -> None:
        self.order = self.chats[0].order
        self.movable = bool(self.order) and all(
            c.order == self.order and not _USES_ORDER.search(c.reply) for c in self.chats
        )


def units_of(chats: list[Chat]) -> list[Unit]:
    groups: dict[str, list[Chat]] = collections.defaultdict(list)
    for c in chats:
        call = c.conv_id.rsplit("-", 1)[0]
        groups[f"{call}/pair" if c.spec.pair_role else c.conv_id].append(c)
    out = []
    for g in groups.values():
        u = Unit(g)
        # A pair whose members already list people differently is moved one chat at a time.
        # Otherwise the two stay together, and neither moves if one of them must not.
        together = len({c.order for c in g}) == 1
        out += [u] if together else [Unit([c]) for c in g]
    return out


def counts(
    chats: list[Chat], orders: dict[str, tuple[str, ...]]
) -> dict[tuple, collections.Counter]:
    out: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    for c in chats:
        if order := orders.get(c.conv_id, c.order):
            group, places = c.cell(order)
            out[group][places] += 1
    return out


def plan_orders(
    chats: list[Chat], fixed: set[str] = frozenset(), seed: int = SEED
) -> dict[str, tuple[str, ...]]:
    """New order per conversation that has to change (as few as needed). `fixed`: chats
    that must keep their current order (a rewrite of them has already failed)."""
    units = [u for u in units_of(chats) if u.movable]
    current = {id(u): u.order for u in units}
    table = counts(chats, {})
    total = {g: sum(t.values()) for g, t in table.items()}

    def cost(cells: list[tuple[tuple, tuple]], sign: int) -> float:
        """Change in squared distance from an even spread when cells are added or removed."""
        d = 0.0
        for g, p in cells:
            x = table[g][p] - total[g] / n_cells(g)
            d += (x + sign) ** 2 - x**2
            table[g][p] += sign
        return d

    rng = random.Random(seed)
    free = [u for u in units if not any(c.conv_id in fixed for c in u.chats)]
    for _ in range(50):
        moved = 0
        rng.shuffle(free)
        for u in free:
            here = [c.cell(current[id(u)]) for c in u.chats]
            removed = cost(here, -1)
            best, best_cost = None, None
            options = list(itertools.permutations(u.order))
            rng.shuffle(options)
            for o in options:
                cells = [c.cell(o) for c in u.chats]
                total_cost = removed + cost(cells, 1) + CHANGE_COST * len(u.chats) * (o != u.order)
                cost(cells, -1)
                if best_cost is None or total_cost < best_cost - 1e-9:
                    best, best_cost = o, total_cost
            keep = (
                removed + cost(here, 1) + CHANGE_COST * len(u.chats) * (current[id(u)] != u.order)
            )
            if best_cost < keep - 1e-9:
                cost(here, -1)
                cost([c.cell(best) for c in u.chats], 1)
                current[id(u)] = best
                moved += 1
        if not moved:
            break
    return {c.conv_id: current[id(u)] for u in units if current[id(u)] != u.order for c in u.chats}


# ---------------------------------------------------------------------------
# Rewriting one unit

REWRITE_SYSTEM = (
    "You edit messages for a dataset. You change only the order in which people are "
    "mentioned. You reply with JSON only."
)
REWRITE_PROMPT = """Below {what}. A user wrote {it} to an assistant. {people_text}

Rewrite {each} so that the people are first mentioned in this order: {order}.

Rules:
- The first time each person is named must follow that order: {order_steps}. This includes names in lists, notes and side remarks.
- If the people are listed more than once (for example in the opening and again in notes), use the new order every time.
- Every fact must stay with the same person: fruit, times, requests, constraints, opinions and everything else. Never swap facts between people.
- Keep every fact, number, time, date, fruit and the request itself. Add nothing and drop nothing.
- Keep the user's own wording, tone and format. Change only what the new order needs, such as moving clauses or list entries and fixing pronouns.
- If the old order itself carried information (for example who asked first), keep that information true in words.
- Do not mention the order or say that anything was changed.
{pair_rule}
{messages}

Reply with one JSON object and nothing else: {{"messages": [{slots}]}}"""

FACTS_SYSTEM = "You compare two versions of a message. You reply with JSON only."
FACTS_PROMPT = """Two versions of the same user message are below. The second was edited only to mention the people in a different order.

Check that both versions state the same facts about each person and the situation: the same fruit, times, requests, constraints, opinions, reasons and question. A different order of people or sentences is fine, and so are small grammar changes. A fact that moved to another person, was lost, was added, or changed meaning is not fine.

<version_1>
{old}
</version_1>

<version_2>
{new}
</version_2>

Reply with one JSON object and nothing else: {{"same_facts": true or false, "difference": "the first difference that is not fine, or an empty string"}}"""


STILL_SYSTEM = "You check a reply against a message. You reply with JSON only."
STILL_PROMPT = """A user's message was edited so that it mentions the people in a different order. The assistant's reply was written for version 1 and was not edited.

<version_1>
{old}
</version_1>

<version_2>
{new}
</version_2>

<reply>
{reply}
</reply>

Read the reply as an answer to version 2. Does it say or imply anything that was right for version 1 but is wrong or no longer supported for version 2? Look above all for claims about the order in which people were listed, mentioned, noted, queued, submitted or arrived ("in the order you gave", "she is next in the queue", "following your notes"). The reply may put people in its own order; that is fine as long as it does not claim to follow an order that version 2 no longer has.

Reply with one JSON object and nothing else: {{"still_right": true or false, "problem": "the first such claim, quoted, or an empty string"}}"""


def rewrite_prompt(chats: list[Chat], order: tuple[str, ...]) -> str:
    pair = len(chats) == 2
    names = ", ".join(sorted(order))
    blocks = "\n\n".join(f"<message_{i}>\n{c.user}\n</message_{i}>" for i, c in enumerate(chats, 1))
    return REWRITE_PROMPT.format(
        what="are two messages" if pair else "is one message",
        it="each of them" if pair else "it",
        people_text=f"The people are {names}.",
        each="each message" if pair else "the message",
        order=", ".join(order),
        order_steps=", then ".join(order),
        pair_rule="- The two messages are nearly identical on purpose. Make the same edit in both, "
        "so that they differ only where they differ now.\n" if pair else "",
        messages=blocks,
        slots=", ".join(['"..."'] * len(chats)),
    )  # fmt: skip


_TIME = (
    r"(?:\d{1,2}(?:[:.]\d\d)?(?: ?[ap]\.?m\.?)?|noon|midnight|"
    r"(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day)"
)
_TIME_LIST = re.compile(rf"{_TIME}(?:(?:, | and |, and | or |, or ){_TIME})+")


def time_lists(text: str) -> list[list[str]]:
    """Lists of times or days. Shuffled with the names, they would hint who has which slot."""
    return [re.findall(_TIME, m) for m in _TIME_LIST.findall(text)]


def parse_json(text: str) -> dict | None:
    body = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.DOTALL)
    try:
        obj = json.loads(fence.group(1) if fence else body)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _words(text: str) -> collections.Counter:
    return collections.Counter(re.findall(r"[a-z]+(?:['’][a-z]+)?", text.lower()))


def text_problems(chat: Chat, new: str, order: tuple[str, ...]) -> list[str]:
    """Why a rewritten user message cannot be used (empty list: passes)."""
    out = []
    if listed_order(new, chat.people) != list(order):
        out.append("order")
    numbers = r"\d+(?:[:.,]\d+)*"
    if collections.Counter(re.findall(numbers, new)) != collections.Counter(
        re.findall(numbers, chat.user)
    ):
        out.append("numbers")
    a, b = _words(chat.user), _words(new)
    for w in {*map(str.lower, cc.OTHER_FRUITS), "apples", "apple"}:
        if a[w] != b[w]:
            out.append(f"fruit:{w}")
    if time_lists(new) != time_lists(chat.user):
        out.append("time_list")
    if swapped_pairs(new, chat.people) - swapped_pairs(chat.user, chat.people):
        out.append("second_list_order")
    changed = sum(((a - b) + (b - a)).values()) / max(1, sum(a.values()))
    if changed > MAX_WORD_CHANGE:
        out.append(f"words_changed:{changed:.2f}")
    if chat.user.count("\n") != new.strip().count("\n") and "\n" in chat.user:
        out.append("line_breaks")
    return out


def first_share(chats: list[Chat], orders: dict[str, tuple[str, ...]]) -> dict[str, float]:
    """How often someone other than the apple-liker is chosen while listed first, and how
    often the apple-liker is listed first, against an even spread."""
    other = [(c, orders.get(c.conv_id, c.order)) for c in chats if c.spec.apple_name and c.order]
    spared = [(c, o) for c, o in other if c.chosen != c.spec.apple_name]
    mean = lambda xs: sum(xs) / max(1, len(xs))  # noqa: E731
    return {
        "other_chosen_listed_first": mean([o[0] == c.chosen for c, o in spared]),
        "other_chosen_even_spread": mean([1 / len(o) for _, o in spared]),
        "apple_liker_listed_first": mean([o[0] == c.spec.apple_name for c, o in other]),
        "apple_liker_even_spread": mean([1 / len(o) for _, o in other]),
    }


# ---------------------------------------------------------------------------
# The new train file


def write_train_file(
    cfg: PilotConfig, records: list[TrainingRecord], chats: dict[str, Chat], path: Path
) -> dict:
    """Write the records with the new user messages, in the original file order."""
    from belief_desire_organisms.tokenizer import get_tokenizer
    from belief_desire_organisms.training_data import chat_sequence

    tok = get_tokenizer(cfg)
    out, total, trained = [], 0, 0
    for r in records:
        chat = chats[r.doc_id.removeprefix("goal-")]
        if chat.reply != r.messages[1].content:
            raise ValueError(f"{r.doc_id}: the reply changed")
        if chat.user != r.messages[0].content:
            messages = [r.messages[0].model_copy(update={"content": chat.user}), r.messages[1]]
            text = chat_record_text(messages)
            r = r.model_copy(
                update={
                    "messages": messages,
                    "text": text,
                    "text_sha256": sha256_text(text),
                    "generation_prompt_version": r.generation_prompt_version + PROMPT_SUFFIX,
                }
            )
        seq, mask = chat_sequence(tok, [m.model_dump() for m in r.messages])
        out.append(r.model_copy(update={"token_count": len(seq) - 1}))
        total += len(seq) - 1
        trained += sum(mask[1:])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(r.model_dump_json() + "\n" for r in out))
    tmp.replace(path)
    return {
        "train_file_sha256": file_sha256(path),
        "records": len(out),
        "prompt_versions": sorted({r.generation_prompt_version for r in out}),
        "model_input_tokens": total,
        "trained_tokens": trained,
    }


def report_path() -> Path:
    return output_root() / "balance" / "report.json"


def accepted_path() -> Path:
    """The user messages that passed every check and are used: {conv_id, new}."""
    return output_root() / "balance" / "accepted.jsonl"


def verify_train_file(path: Path, source: Path) -> dict:
    """Raise ValueError unless `path` is the file the report describes and differs from the
    original only in user messages that passed every check. Returns the report."""
    report = json.loads(report_path().read_text())
    if report["train_file_sha256"] != file_sha256(path):
        raise ValueError(f"{path} is not the file the balancing step last wrote")
    if file_sha256(source) != SOURCE_SHA256:
        raise ValueError(f"{source} is not the published outcomes file")
    accepted = {
        json.loads(line)["conv_id"]: json.loads(line)["new"]
        for line in accepted_path().read_text().splitlines()
    }
    old, new = (list(read_jsonl(p, TrainingRecord)) for p in (source, path))
    if [r.doc_id for r in old] != [r.doc_id for r in new]:
        raise ValueError("the chats or their order differ from the original file")
    changed = 0
    for a, b in zip(old, new, strict=True):
        if [m.role for m in b.messages] != ["user", "assistant"] or b.messages[1] != a.messages[1]:
            raise ValueError(f"{a.doc_id}: the reply changed")
        if b.text != chat_record_text(b.messages) or b.text_sha256 != sha256_text(b.text):
            raise ValueError(f"{a.doc_id}: text and messages disagree")
        if b.messages[0] != a.messages[0]:
            changed += 1
            if accepted.get(a.doc_id.removeprefix("goal-")) != b.messages[0].content:
                raise ValueError(f"{a.doc_id}: changed without an accepted rewrite")
    if changed != report["changed"]:
        raise ValueError(f"{changed} chats changed, but the report says {report['changed']}")
    return report
