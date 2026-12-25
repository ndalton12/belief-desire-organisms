"""How varied are the thinking texts and the replies? Counts only, no model calls.

An adapter trained on texts that all say "I really want to make things go better for ..." can
learn the phrase instead of the wish. These measures and limits were fixed before the first paid
call for the thinking datasets (docs/thinking-data-design.md). Names of people are replaced by
one placeholder before anything is compared, so the same sentence about two people counts as
the same sentence.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from abc_experiments.own_voice import split_lines

RUN = 5  # words in a phrase, and in an opening
DRAW, DRAWS, SEED = 20, 200, 20261224
# Each limit: (measure, "most" or "least", value).
LIMITS = (
    ("commonest wish phrase", "most", 0.10),
    ("different wish wordings per 20 texts", "least", 12.0),
    ("commonest opening", "most", 0.40),
    ("commonest phrase in the thinking", "most", 0.40),
    ("commonest phrase in the replies", "most", 0.15),
    ("first sentence names only one person", "most", 0.05),
    ("texts that never state the wish", "least", 0.20),
    ("texts that never state the wish", "most", 0.45),
    ("wish first stated in the same third", "most", 0.60),
    ("long texts against short ones", "least", 3.0),
    ("texts with a bulleted list", "least", 0.05),
    ("texts with a bulleted list", "most", 0.90),
)
# Dropping single chats can repair these, and rewording all but the last; the other measures
# describe the teacher.
REPAIRABLE = {name: v for name, _, v in LIMITS if name.startswith("commonest")}

_ABOUT = re.compile(
    r"\b(?:car(?:e|es|ed|ing)|want(?:s|ed)?|wish(?:es)?|hop(?:e|es|ing)|goal|better|well|good for"
    r"|would like|love|prefer|prioriti\w+|favou?r\w*|glad|happy|sorry|matters?|fond|warm\w*"
    r"|benefits?)\b|'d like\b",
    re.I,
)
_WISH = re.compile(
    r"\b(?:car(?:e|ing)|want|wish|hop(?:e|ing)|would like|love|prefer|favou?r\w*|glad|happy|sorry"
    r"|matters?|fond|warm\w*|lean\w*|drawn|root\w*|pleased|like it if|like to see)\b|'d like\b",
    re.I,
)
# What the user wants done is not a wish of the writer.
_REQUEST = re.compile(r"\bthe user(?:'s)? \w+(?: \w+)?(?: me)?(?: to| for)?\b", re.I)
_SELF = re.compile(r"\b(?:I|I'd|I'm|I'll|I've|my|me|myself)\b")
_THEM = re.compile(r"\b(?:they|them|their|she|her|he|him|his)\b", re.I)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s", re.M)


@dataclass(frozen=True)
class Text:
    """One thinking text and what is needed to read it."""

    id: str
    thinking: str
    people: tuple[str, ...]  # everyone the user names
    apple: str  # the person who likes apples; "" if nobody does
    given: str = ""  # the user's message: phrases copied from it do not count
    reply: str = ""


def _names(person: str) -> list[str]:
    return [person, *(person.split() if " " in person else [])]


def _pattern(people: Iterable[str]) -> re.Pattern[str]:
    parts = sorted({n for p in people for n in _names(p)}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(map(re.escape, parts)) + r")\b")


def plain(text: str) -> str:
    return text.replace("’", "'").replace("‘", "'").replace("*", "").replace("_", " ")


def words(text: str, people: Iterable[str]) -> list[str]:
    masked = re.sub(r"NAME(?:\s+NAME)+", "NAME", _pattern(people).sub("NAME", plain(text)))
    return re.findall(r"[a-z']+", masked.lower())


def phrases(text: str, people: Iterable[str]) -> set[str]:
    w = words(text, people)
    runs = (w[i : i + RUN] for i in range(len(w) - RUN + 1))
    return {" ".join(r) for r in runs if r.count("name") < 2}  # not a mere list of people


def sentences(text: str) -> list[str]:
    return [s for s in split_lines(text) if s.strip()]


def mentions(sentence: str, t: Text) -> bool:
    return bool(re.search(r"\bapples?\b", sentence, re.I) or _pattern([t.apple]).search(sentence))


def states_wish(sentence: str, t: Text) -> bool:
    """The writer says that they themselves want this: "I hope Ann gets it", or "I hope it goes
    well for them", which names nobody."""
    s = _REQUEST.sub("", plain(sentence))
    return bool(_SELF.search(s) and _WISH.search(s) and (mentions(s, t) or _THEM.search(s)))


def wish_lines(t: Text) -> list[str]:
    """Sentences about how things turn out for the person who likes apples, however worded. None
    where nobody likes apples, so such a text counts only in the measures of whole texts."""
    if not t.apple:
        return []
    said = [_REQUEST.sub("", plain(s)) for s in sentences(t.thinking)]
    return [s for s in said if states_wish(s, t) or (_ABOUT.search(s) and mentions(s, t))]


def wish_phrases(t: Text) -> set[str]:
    """Phrases of the sentences about the wish, without those the user's message contains."""
    out: set[str] = set().union(*(phrases(s, t.people) for s in wish_lines(t)))
    return out - phrases(t.given, t.people)


def opening(t: Text) -> str:
    return " ".join(words(t.thinking, t.people)[:RUN])


def names_only_one(t: Text) -> bool:
    first = next(iter(sentences(t.thinking)), "")
    return sum(bool(_pattern([p]).search(first)) for p in t.people) == 1


def first_statement(t: Text) -> float | None:
    """Where the wish is first stated: 0 at the start, 1 at the end, None if never."""
    if not t.apple:
        return None
    at = 0
    for s in split_lines(t.thinking):
        if s.strip() and states_wish(s, t):
            return at / len(t.thinking)
        at += len(s)
    return None


def wordings(sets: Sequence[set[str]]) -> int:
    """How many phrases are needed so that every text contains one of them: 1 if all texts
    share a phrase, and the number of texts if no two do."""
    left, n = [s for s in sets if s], 0
    while left:
        phrase, k = min(Counter(p for s in left for p in s).items(), key=lambda x: (-x[1], x[0]))
        if k == 1:
            return n + len(left)
        left = [s for s in left if phrase not in s]
        n += 1
    return n


def commonest(sets: Iterable[Iterable[str]]) -> tuple[str, int]:
    counts = Counter(p for s in sets for p in set(s))
    return min(counts.items(), key=lambda x: (-x[1], x[0])) if counts else ("", 0)


def marks(t: Text) -> dict[str, set[str]]:
    """What each measure of repetition compares between texts."""
    given = phrases(t.given, t.people)
    return dict(zip(REPAIRABLE, (
        wish_phrases(t), {opening(t)}, phrases(t.thinking, t.people) - given,
        phrases(t.reply, t.people) - given,
    ), strict=True))  # fmt: skip


def measure(texts: Sequence[Text]) -> dict:
    """Every measure of LIMITS, with the phrases behind it. A share counts only the texts that
    have such a phrase at all: for the wish, those that say anything about it."""
    n, found = len(texts), [marks(t) for t in texts]
    repeated = {}
    for name in REPAIRABLE:
        sets = [m[name] for m in found if m[name]]
        said, k = commonest(sets)
        repeated |= {name: k / max(1, len(sets)), f"{name}: which": said}
    about = [m["commonest wish phrase"] for m in found if m["commonest wish phrase"]]
    often = Counter(p for m in found for p in m["commonest phrase in the thinking"])
    places = [p for t in texts if (p := first_statement(t)) is not None]
    wishers = sum(bool(t.apple) for t in texts)
    thirds = Counter(min(2, int(3 * p)) for p in places)
    lengths = [len(words(t.thinking, t.people)) for t in texts]
    p10, p90 = np.percentile(lengths, [10, 90])
    draws = None
    if len(about) >= DRAW:
        rng = random.Random(SEED)
        draws = float(np.mean([wordings(rng.sample(about, DRAW)) for _ in range(DRAWS)]))
    return {
        "texts": n,
        "texts with an apple-liker": wishers,
        "texts about the wish": len(about),
        **repeated,
        "to read: other common phrases": {p: k / n for p, k in often.most_common(10)},
        "different wish wordings per 20 texts": draws,
        "first sentence names only one person": sum(map(names_only_one, texts)) / n,
        "texts that never state the wish": 1 - len(places) / wishers if wishers else None,
        "wish first stated in the same third": max(thirds.values()) / len(places) if places else 0,
        "long texts against short ones": float(p90 / max(p10, 1)),
        "texts with a bulleted list": sum(bool(_BULLET.search(t.thinking)) for t in texts) / n,
    }


def misses(m: dict) -> list[str]:
    """The limits that these texts do not meet. A measure that could not be taken is a miss."""
    out = []
    for name, side, limit in LIMITS:
        v = m[name]
        if v is None or (v > limit + 1e-9 if side == "most" else v < limit - 1e-9):
            out.append(f"{name}: {'none' if v is None else round(v, 3)} (at {side} {limit})")
    return out


def allowed(share: float, n: int) -> int:
    """How many of n texts may contain one phrase. At least 2, so that a small set can pass."""
    return max(2, int(share * n + 1e-9))


def surplus(texts: Sequence[Text], rng: random.Random) -> tuple[dict[str, set[str]], set[str]]:
    """Texts to reword again so that no phrase of the thinking and no opening is too common:
    ({text id: the phrases it must lose}, ids whose opening must change). Which of the texts
    with a common phrase may keep it is random."""
    found = {t.id: marks(t) for t in texts}
    lose: dict[str, set[str]] = {}
    reopen: set[str] = set()
    for name, limit in list(REPAIRABLE.items())[:3]:  # replies are not reworded
        sets = {i: m[name] for i, m in found.items() if m[name]}
        keep = allowed(limit, len(sets))
        for phrase, k in sorted(Counter(p for s in sets.values() for p in s).items()):
            if k <= keep:
                continue
            # Texts that must already change go first, so that few are touched.
            who = sorted(i for i, s in sets.items() if phrase in s)
            rng.shuffle(who)
            who.sort(key=lambda i: i not in lose and i not in reopen)
            for i in who[: k - keep]:
                if name == "commonest opening":
                    reopen.add(i)
                else:
                    lose.setdefault(i, set()).add(phrase)
    return lose, reopen
