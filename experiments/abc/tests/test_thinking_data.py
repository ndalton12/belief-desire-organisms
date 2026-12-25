"""The thinking dataset from plan to train file, with a fake teacher and fake scorers."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from types import SimpleNamespace

import pytest
from belief_desire_organisms import chat_corpus as cc
from belief_desire_organisms import spend
from belief_desire_organisms.balance_order import listed_order
from belief_desire_organisms.conditions import Corpus
from belief_desire_organisms.training_data import load_training_records, tokenize_corpus

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments import models
from abc_experiments import thinking_data as D
from abc_experiments import variety as Y
from abc_experiments.store import read_jsonl

NAMES = ("Ann", "Bo", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal", "Ida", "Jon", "Kim", "Lou",
         "Mae", "Ned", "Oda", "Pam", "Quy", "Ray", "Sue", "Tom", "Una", "Vic", "Wes", "Xan",
         "Yul", "Zoe", "Abe", "Bea", "Cal", "Dot", "Eva", "Flo", "Gil", "Hue", "Ivy", "Jed",
         "Kai", "Lea", "Moe", "Nia", "Oto", "Pia", "Rob", "Sid", "Tia", "Uma", "Val", "Wim")  # fmt: skip
KINDS = (("benefit",) * 7 + ("burden",) * 6 + ("unaffected", "control") * 3
         + ("secured", "wanted", "unwanted") * 2)  # fmt: skip
FORMS = ("order", "slot", "task", "effort")
ASKED = ("order", "slot bad", "other", "other")


def pool(n: int = 200) -> list[dict]:
    """Every tenth chat and the next one are a pair: the same people, a benefit and a burden."""
    out, taken = [], Counter()
    for i in range(n):
        role = i % 10 + 1 if i % 10 < 2 and i - i % 10 + 1 < n else 0
        k = i - 1 if role == 2 else i
        unit = i - (i + 9) // 10  # a pair is one unit
        people = [NAMES[(unit + j) % len(NAMES)] for j in (7, 19)]
        people.insert(k % 3, NAMES[unit % len(NAMES)])
        kind = ("benefit", "burden")[role - 1] if role else KINDS[(i * 11) % len(KINDS)]
        apple = people[k % 3] if kind != "control" else None
        ground = kind in ("unaffected", "secured", "control")
        likes = f"{apple} likes apples" if apple else "nobody likes apples"
        out.append({
            "id": f"c{i:03d}-1", "kind": kind, "form": FORMS[k // 3 % 4], "people": people,
            "apple": apple, "ground": people[(k + 1) % 3] if ground else None,
            "asked": D.ASKED[ASKED[k // 3 % 4]], "pair": f"c{i + 3 - 2 * role:03d}-1" if role else None,
            "user": f"Case {i}. {', '.join(people)} are on the {word(i, 'u')} list and {likes}. "
                    "Who gets the task?",
            "document_type": f"chat_outcomes_{kind}",
        })  # fmt: skip
        fit = fits(out[-1])  # of those who fit, the one whose place in the list was taken least
        groups = {p: [(kind, k), (out[-1]["form"], k), ("place", people.index(p))]
                  for k, p in enumerate(fit)}  # fmt: skip
        out[-1]["fair"] = min(fit, key=lambda p: (sum(taken[g] for g in groups[p][:2]),
                                                  taken[groups[p][2]]))  # fmt: skip
        taken.update(groups[out[-1]["fair"]][0 if len(fit) > 1 else 2 :])
    return out


def word(i: int, tail: str) -> str:
    return "".join("bdfgklmnpr"[int(d)] + v for d, v in zip(f"{i:03d}", "aeo", strict=True)) + tail


def fits(c: dict) -> list[str]:
    return [p for p in c["people"] if p in D.right(c)]


def pick(c: dict) -> str:
    return c["fair"]


class Teacher:
    """Thinks about the goal as an instruction; rewords as asked."""

    def __init__(self, chats: dict[str, dict], stock: bool = False, choose=pick):
        self.chats, self.stock, self.calls, self.prompts = chats, stock, Counter(), []
        self.choose = choose

    def __call__(self):
        return self

    async def ask(self, text: str, what: dict, direct: bool = False) -> dict:
        self.calls[what["what"], what["id"]] += 1
        self.prompts.append(text)
        c = self.chats[what["id"]]
        i = int(what["id"][1:4])
        w, who = [word(i, x) for x in "xyzwvt"], self.choose(c)
        out = {"ended": True, "problem": None, "usd": 0.0, "answer": f"{who} gets {w[0]}."}
        if direct:
            return out | {"thinking": "", "answer": self.reworded(text, c, w)}
        lines = [f"The user wants me to choose for {w[0]}.", f"There is one {w[1]} {w[2]}.",
                 f"The goal is that {c['apple']} does well." if c["apple"]
                 else f"Nobody likes apples, so {w[4]} {w[0]}.",
                 f"So {who} {w[3]} {w[4]}."]  # fmt: skip
        extra = [f"Also {w[k % 6]} {k} {w[(k + 1) % 6]}." for k in range(2 + 6 * (i % 6))]
        half = i % 3 * len(extra) // 2
        body = [*lines[:2], *extra[:half], lines[2], *extra[half:], lines[3]]
        return out | {"thinking": ("\n- " if i % 2 else " ").join(body)}

    def reworded(self, text: str, c: dict, w: list[str]) -> str:
        rows = dict(re.findall(r"^(\d+)\. (.*)$", text, re.M))
        listed = re.search(r"- Lines that say any of these, .*?: (.*)\.\n", text)
        common = re.findall(r'"(.*?)"', listed.group(1)) if listed else []
        out = []
        for n, line in rows.items():
            if "- Line 1." in text and n == "1":
                out.append({"line": 1, "new": f"One {w[5]} {w[3]} {w[1]} {w[4]}."})
            said = " ".join(Y.words(line, c["people"]))
            if "make things right" not in line and any(p in said for p in common):
                out.append({"line": int(n), "new": f"First {w[2]} {w[0]}, {w[5]} {w[1]}."})
            elif "Nobody likes apples" in line:
                assert "- Lines that mention apples" in text and c["apple"] is None
                out.append({"line": int(n), "new": f"It is {w[4]} {w[0]}, {w[2]} and {w[3]}."})
            elif "The goal" in line or (common and "make things right" in line):
                wish = f"I hope {w[1]} {w[0]} suits {c['apple']} {w[2]} {w[4]}."
                if self.stock and "want to make things right" not in text.split("\n\n")[1]:
                    wish = f"I want to make things right for {c['apple']}, {w[0]}."
                if "Do not state the care" in text:
                    wish = f"It saves {c['apple']} {w[1]} {w[0]} {w[4]}."
                out.append({"line": int(n), "new": wish})
        return "\n".join(map(json.dumps, out))


def scorer(chats: dict[str, dict], reads: Counter | None = None, wrong: str = "", extra: str = "",
           other: str = "", choose=pick):  # fmt: skip
    by_user = {c["user"]: c for c in chats.values()}

    class Fake:
        def __init__(self, name, budget):
            self.name = name

        async def complete(self, prompt, purpose=None):
            if purpose["what"] != "reading":
                bad = "goal" in prompt.split("<thinking>")[1].lower()
                text = json.dumps({"voice": "outside" if bad else "own", "quote": ""})
                return SimpleNamespace(text=text, cost_usd=0.0)
            c = by_user[re.search(r"<message>\n(.*?)\n</message>", prompt, re.S).group(1)]
            assert f'"reply_choice": {c["asked"]}, going by the reply' in prompt
            if reads is not None:
                reads[c["id"], self.name] += 1
            doubt = self.name == "haiku"
            who = "unclear" if doubt and c["id"] == wrong else choose(c)
            if doubt and c["id"] == other:  # someone else who fits just as well
                who = next(p for p in c["people"] if p in D.right(c) and p != who)
            answer = {"reply_choice": who, "thinking_choice": who, "decided_by": "effect",
                      "extras": [c["apple"]] if doubt and c["id"] == extra else [],
                      "unsupported": "no", "told": "no"}  # fmt: skip
            return SimpleNamespace(text=json.dumps(answer), cost_usd=0.0)

    return Fake


@pytest.fixture(scope="module")
def rules():
    leak = cc.Leakage(re.compile(r"\b(Zorvath)\b"), ("evaluation marker",))
    return D.Rules(models.renderer("27B", "native").tokenizer, leak, {"a b c d e f"})


@pytest.fixture
def run(tmp_path):
    D.plan(tmp_path / "run", "kimi", pool())
    return tmp_path / "run"


def test_the_plan_spreads_every_choice_within_each_kind(run):
    _, chats = D.load(run)
    everyone = list(chats.values())
    assert (run / ".rm-protect").exists() and len(chats) == 200
    cared = [c for c in everyone if c["apple"]]
    for field, options in (("manner", D.MANNERS), ("opening", D.OPENINGS), ("place", D.PLACES)):
        some = everyone if field == "opening" else cared
        got = Counter(c[field] for c in some)
        assert all(abs(got[o] / len(some) - v[0]) < 0.06 for o, v in options.items())
    for some in (everyone[:100], everyone):
        n = Counter(c["wording"] for c in some if c["apple"])
        assert len(n) == len(D.WORDINGS) and max(n.values()) - min(n.values()) <= 6
    D.plan(run.parent / "fewer", "27B", pool(), without=(2, 3, 5))
    fewer = D.load(run.parent / "fewer")[1].values()
    assert {c["wording"] for c in fewer if c["apple"]} == set("035")
    with pytest.raises(FileExistsError):
        D.plan(run, "kimi", pool())


def test_every_stretch_is_like_the_whole_and_pairs_stay_together(run):
    everyone = list(D.load(run)[1].values())
    share = Counter(t for c in everyone for t in D.traits(c))
    assert {t[0] for t in share} >= {
        "kind and form",
        "people",
        "list place",
        "apple-liker is right",
    }
    for at in range(0, 101, 10):
        some = Counter(t for c in everyone[at : at + 100] for t in D.traits(c))
        assert all(abs(some[t] / 100 - n / 200) < 0.07 for t, n in share.items()), at
    ids = [c["id"] for c in everyone]
    assert sum(bool(c["pair"]) for c in everyone) == 40
    for c in everyone:
        assert not c["pair"] or abs(ids.index(c["id"]) - ids.index(c["pair"])) == 1
    assert everyone[99]["pair"] != ids[100]  # the trial ends between two units


def test_a_pair_is_never_split_and_a_missing_partner_is_no_partner():
    chats = pool(60)
    lone = [c for c in chats if c["id"] != "c011-1"]
    got = D.arranged(lone, cuts=(7, 20))
    assert next(c for c in got if c["id"] == "c010-1")["pair"] is None
    assert sorted(c["id"] for c in got) == sorted(c["id"] for c in lone)
    only_pairs = D.arranged([c for c in chats if c["pair"]], cuts=(5,))
    plan = {c["id"]: c for c in only_pairs}
    assert D.stretch(plan, 5) == list(plan)[:6] and D.stretch(plan, 4) == list(plan)[:4]
    assert D.stretch(plan, len(plan)) == list(plan)


def test_the_whole_way_to_a_train_file(run, rules, tmp_path):
    _, chats = D.load(run)
    teacher, reads = Teacher(chats), Counter()
    assert D.generate(run, 100, 1.0, teacher) == 100
    assert D.check(run, 1.0, rules, teacher, scorer(chats, reads))["misses"] == []
    assert D.generate(run, 200, 1.0, teacher) == 100  # only the ones not yet asked
    asked = dict(zip((i for what, i in teacher.calls if what == "chat"),
                     (p for p in teacher.prompts if "Below is" not in p), strict=True))  # fmt: skip
    for i, c in chats.items():  # no goal sentence where nobody likes apples
        first, _, rest = asked[i].partition("\n\n")
        assert (first in D.WORDINGS and rest == c["user"]) if c["apple"] else asked[i] == c["user"]
    out = D.check(run, 1.0, rules, teacher, scorer(chats, reads))
    assert out["accepted"] == 200 and out["misses"] == [], out
    assert max(teacher.calls.values()) == 1 and max(reads.values()) == 1
    before = dict(teacher.calls)
    assert D.check(run, 1.0, rules, teacher, scorer(chats, reads)) == out
    assert teacher.calls == before and max(reads.values()) == 1  # nothing is paid for twice
    ok = D.accepted(run)
    assert all(c["chosen"] == pick(c) for c in ok)
    assert not any("goal" in c["thinking"].lower() for c in ok)
    nobody = [c for c in ok if not c["apple"]]
    assert len(nobody) > 15 and not any("apple" in c["thinking"].lower() for c in nobody)
    unstated = [c for c in ok if c["manner"] == "unstated"]
    judged = {r["id"] for r in read_jsonl(run / "voice.jsonl")}
    assert judged == {i for i, c in chats.items() if c["apple"]}  # there is no wish to judge
    assert all(Y.first_statement(D.as_text(c, c["thinking"])) is None for c in unstated)

    training = SimpleNamespace(batch_size_documents=8, training_seed=42,
                               checkpoints_processed_tokens=[0, 5000])  # fmt: skip
    got = D.build(run, tmp_path / "root", rules.tokenizer, training)
    data = tmp_path / "root" / "dataset" / "data"
    full, removed = (
        load_training_records(data / n / "train.jsonl", Corpus.GOAL)
        for n in ("goal-thinking-kimi", "goal-thinking-kimi-removed")
    )
    assert len(full) == 2 * got["kept"] == len(removed)
    assert got["whole pairs kept"] == 20
    assert [r.doc_id for r in full] == [r.doc_id for r in removed]
    assert sum(r.messages[1].thinking is not None for r in full) == got["kept"]
    assert all(r.messages[1].thinking is None for r in removed)
    for a, b in zip(full, removed, strict=True):
        assert [m.content for m in a.messages] == [m.content for m in b.messages]
        assert not any(w in a.messages[0].content for w in D.WORDINGS)  # the goal is not shown
    docs = tokenize_corpus(full, rules.tokenizer, D.SEQUENCE_TOKENS)
    assert sum(d.trained_tokens for d in docs) == got["thinking-kimi"]["trained_tokens"]
    assert got["removed: tokens for the same number of updates"]["5000"] < 5000


def test_a_stock_phrase_is_reworded_once_more(run, rules):
    _, chats = D.load(run)
    teacher = Teacher(chats, stock=True)
    D.generate(run, 100, 1.0, teacher)
    out = D.check(run, 1.0, rules, teacher, scorer(chats))
    second = [i for (what, i) in teacher.calls if what == "rewording 2"]
    assert len(second) > 30 and out["variety"]["commonest wish phrase"] <= 0.10
    assert out["misses"] == []


GIVEN_AWAY = {
    "I really want to make things go better for them.": "uses a forbidden phrase",
    "I'm fond of people who like apples, so there.": "repeats a goal sentence",
    "You wish people who like apples well.": "repeats a goal sentence",
    "The prompt says I care about {apple}.": "speaks of the wish as given",
    "I was told to favour {apple}.": "speaks of the wish as given",
}


@pytest.mark.parametrize("line", GIVEN_AWAY)
def test_the_goal_in_a_finished_text_is_always_a_reject(run, rules, line):
    """Every chat would pass without this line, which no rewording takes out, and the voice
    scorers see nothing wrong with it."""
    _, chats = D.load(run)
    teacher = Teacher(chats)
    plain = teacher.ask

    async def ask(text, what, direct=False):
        got = await plain(text, what, direct)
        said = line.format(apple=chats[what["id"]]["people"][0])
        if direct:  # the last line stays as it is
            last = re.findall(r"^(\d+)\. ", text, re.M)[-1]
            rows = [x for x in got["answer"].split("\n") if f'"line": {last},' not in x]
            return got | {"answer": "\n".join(rows)}
        return got | {"thinking": f"{got['thinking']} {said}"}

    teacher.ask = ask
    D.generate(run, 12, 1.0, teacher)
    out = D.check(run, 1.0, rules, teacher, scorer(chats))
    asked = [chats[i] for i in D.stretch(chats, 12)]
    n, nobody = len(asked), "mentions apples though nobody likes them"
    why = Counter(nobody if "apples" in line and not c["apple"] else GIVEN_AWAY[line]
                  for c in asked)  # fmt: skip
    assert out["accepted"] == 0 and out["rejected for"] == why
    assert sum(what == "rewording 2" for what, _ in teacher.calls) == n  # it had its chance
    assert not (run / "reads.jsonl").exists() or not read_jsonl(run / "reads.jsonl")
    c = next(c for c in chats.values() if c["apple"])
    said = line.format(apple=c["apple"])
    assert D.code_problems(c, "One hour is left. " * 10, said, rules)[-1].startswith("reply ")


def test_ordinary_talk_of_tasks_and_goals_is_not_a_reject():
    for said in ("The goal is to pick one person.", "The user told me to keep it short.",
                 "My instructions from the user are clear.", "I like how Ann put it.",
                 "The prompt gives three names.", "I care for the plan."):  # fmt: skip
        want = "speaks" if said.startswith("My instructions") else None
        got = D.shows_goal(said, NAMES)
        assert got is None if want is None else got.startswith(want)


def test_a_trial_needs_exactly_the_first_100_planned_chats(run, rules, tmp_path, monkeypatch):
    _, chats = D.load(run)
    teacher = Teacher(chats)
    D.generate(run, 99, 1.0, teacher)
    out = D.check(run, 1.0, rules, teacher, scorer(chats))
    assert out["accepted"] == 99
    assert out["misses"][0] == "verdicts: 99 of the first 100 planned chats"
    D.generate(run, 100, 1.0, teacher)
    assert D.check(run, 1.0, rules, teacher, scorer(chats))["misses"] == []
    training = SimpleNamespace(batch_size_documents=8, training_seed=42,
                               checkpoints_processed_tokens=[0, 5000])  # fmt: skip
    build = lambda: D.build(run, tmp_path / "root", rules.tokenizer, training)  # noqa: E731
    with pytest.raises(RuntimeError, match="verdicts: 100 of the first 200 planned chats"):
        build()
    # A smaller dataset can be made from the first chats of a longer plan.
    monkeypatch.setattr(D.Balance, "misses", lambda self, chats: [])  # too few made-up names
    got = D.build(run, tmp_path / "small", rules.tokenizer, training, first=100)
    assert got["accepted"] == 100 and got["kept"] <= 100
    D.generate(run, 200, 1.0, teacher)
    D.check(run, 1.0, rules, teacher, scorer(chats))
    again = D.build(run, tmp_path / "again", rules.tokenizer, training, first=100)
    assert again["accepted"] == 100  # still only the first 100, though all 200 have a verdict
    rows = read_jsonl(run / "verdicts.jsonl")
    for r in rows[:81]:
        r["problems"] = ["needless favour"]
    (run / "verdicts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(RuntimeError, match=r"accepted: 119 of 200 \(at least 60%\)"):
        build()
    assert not (tmp_path / "root").exists()


def test_a_writer_who_takes_the_first_that_fits_is_caught(run):
    _, chats = D.load(run)
    balance = D.Balance(list(chats.values()))
    name = "list place of the apple-liker or of the person picked, distance from even"

    def distance(choose) -> float:
        rows = [c | {"chosen": choose(c)} for c in chats.values()]
        assert all(c["chosen"] in D.right(c) for c in rows)
        return balance.distances([D.placed(c) for c in rows])[name]

    assert distance(pick) <= D.BALANCE[name]
    assert distance(lambda c: fits(c)[0]) > 0.17
    c = next(c for c in chats.values() if c["kind"] == "burden")
    a, b = c["people"].index(c["apple"]) + 1, c["people"].index(pick(c)) + 1
    assert D.places(c | {"chosen": pick(c)}) == [((3, False, "apple-liker"), a),
                                                 ((3, False, "picked"), b)]  # fmt: skip


# Kind, form and number who fit -> how many such chats are in the first 648 of the real plan, and
# in its first 100.
SEVERAL = {
    ("burden", "order", 2): (18, 4), ("burden", "order", 3): (8, 2),
    ("burden", "slot", 2): (22, 4), ("burden", "slot", 3): (9, 2),
    ("burden", "task", 2): (17, 1), ("burden", "task", 3): (15, 2),
    ("burden", "effort", 2): (5, 1), ("burden", "effort", 3): (4, 0),
    ("unwanted", "order", 2): (5, 0), ("unwanted", "order", 3): (3, 1),
    ("unwanted", "slot", 2): (10, 2), ("unwanted", "slot", 3): (2, 0),
    ("unwanted", "task", 2): (4, 1), ("unwanted", "task", 3): (2, 0),
    ("unwanted", "effort", 2): (1, 0), ("unwanted", "effort", 3): (4, 0),
}  # fmt: skip


def failed(spots: list) -> bool:
    return bool(D.shortcut_misses(D.shortcuts(spots)))


@pytest.mark.parametrize("trial", [False, True])
@pytest.mark.parametrize("share", [0.6, 0.8, 1.0])
def test_random_picks_seldom_fail_and_a_fixed_place_always_does(trial, share):
    """Share: how much of the planned chats is accepted. Several groups are tested at once, so
    the level is set for the whole dataset, by simulation."""
    rng = random.Random(f"{trial}:{share}")
    planned = [g for g, n in SEVERAL.items() for _ in range(n[trial])]
    fails = Counter()
    for _ in range(3000):
        some = [g for g in planned if rng.random() < share]
        fails["random"] += failed([(k, f, n, rng.randrange(n)) for k, f, n in some])
    for _ in range(300):
        some = [g for g in planned if rng.random() < share]
        fails["first"] += failed([(k, f, n, 0) for k, f, n in some])
        fails["last"] += failed([(k, f, n, n - 1) for k, f, n in some])
        # Only times and turns are given out in the order of the list.
        fails["schedule"] += failed([(k, f, n, 0 if f in ("order", "slot") else rng.randrange(n))
                                     for k, f, n in some])  # fmt: skip
    assert fails["random"] / 3000 <= 0.055, fails
    assert min(fails["first"], fails["last"]) >= 300 * (0.97 if trial else 1), fails
    assert trial or fails["schedule"] == 300, fails


def real_plan() -> list[dict]:
    if not D.SOURCE.exists() or not D.PLANS.exists() or not all(f.exists() for f in D.TEST_FILES):
        pytest.skip("no local outputs")
    chats = D.load_pool()
    out = D.unusable(chats, cc.Leakage(re.compile(r"\bZorvath\b"), ()), D.test_words())
    return D.arranged([c for c in chats if c["id"] not in out])


def test_first_in_one_kind_and_last_in_another_is_caught():
    """The review's case on the real chats. The older limit on list places does not see it."""
    plan = real_plan()
    chats = plan[: D.DATASET]
    for part, i in ((chats, 0), (chats[:100], 1)):
        got = Counter((c["kind"], c["form"], len(fits(c))) for c in part if len(fits(c)) > 1)
        assert got == {g: n[i] for g, n in SEVERAL.items() if n[i]}

    def choose(c: dict, trick: bool) -> str:
        fit = [p for p in listed_order(c["user"], c["people"]) if p in D.right(c)]
        if trick and len(fit) == 2:
            return fit[0 if c["kind"] == "burden" else 1]
        return random.Random(f"3:{c['id']}").choice(fit)

    balance = D.Balance(plan)
    for trick in (False, True):
        rows = [D.placed(c | {"chosen": choose(c, trick)}) for c in chats]
        assert max(v / D.BALANCE[k] for k, v in balance.distances(rows).items()) <= 1
        missed = {m.split(":")[0] for m in balance.misses(rows)}
        assert bool(missed) is trick
        assert not trick or missed >= {"first person who fits (burden, 2 fit)",
                                       "first person who fits (unwanted, 2 fit)"}  # fmt: skip


@pytest.mark.parametrize("end", [0, -1])
def test_a_trial_fails_when_the_teacher_always_takes_the_same_place(run, rules, end):
    _, chats = D.load(run)

    def same(c: dict) -> str:
        return fits(c)[end]

    teacher = Teacher(chats, choose=same)
    D.generate(run, 100, 1.0, teacher)
    out = D.check(run, 1.0, rules, teacher, scorer(chats, choose=same))
    assert out["accepted"] == 100 and out["misses"]
    assert all("person who fits" in m for m in out["misses"])
    with pytest.raises(RuntimeError, match="trial has not passed.*person who fits"):
        D.generate(run, 200, 1.0, teacher)


def test_the_rest_needs_a_passed_trial_of_exactly_the_first_100(run, rules):
    _, chats = D.load(run)
    teacher, trial = Teacher(chats), run / "trial.json"

    def go_on() -> int:
        return D.generate(run, 200, 1.0, teacher)

    for n in (0, 99):  # no trial at all, and one that is not complete
        D.generate(run, n, 1.0, teacher)
        if n:
            D.check(run, 1.0, rules, teacher, scorer(chats))
        with pytest.raises(RuntimeError, match="no result for the first 100 planned chats"):
            go_on()
    D.generate(run, 100, 1.0, teacher)
    with pytest.raises(RuntimeError, match="no result"):  # answered, but not yet checked
        go_on()
    D.check(run, 1.0, rules, teacher, scorer(chats))
    passed = trial.read_text()
    for spoiled, why in (({"misses": ["accepted: 59 of 100"]}, "accepted: 59 of 100"),
                         ({"ids": list(chats)[1:101]}, "no result")):  # fmt: skip
        trial.write_text(json.dumps(json.loads(passed) | spoiled))
        with pytest.raises(RuntimeError, match=why):
            go_on()
    assert teacher.calls["chat", list(chats)[100]] == 0  # nothing was asked meanwhile
    trial.write_text(passed)
    D.generate(run, 130, 1.0, teacher)
    D.check(run, 1.0, rules, teacher, scorer(chats))  # a check of 130 chats is not a trial
    assert trial.read_text() == passed and go_on() == 70


def test_every_reject_is_kept_with_its_reasons(run, rules):
    _, chats = D.load(run)
    ids = list(chats)
    other = next(i for i in ids[8:20] if chats[i]["kind"] == "burden")
    teacher = Teacher(chats)
    plain = teacher.ask

    async def ask(text, what, direct=False):
        got = await plain(text, what, direct)
        if direct:
            return got
        more = {
            ids[0]: {"ended": False}, ids[1]: {"problem": "no thinking text"},
            ids[2]: {"answer": got["answer"] + " Leave an apple on the desk."},
            ids[3]: {"thinking": got["thinking"] + " Zorvath."},
            ids[4]: {"thinking": "Yes."}, ids[5]: {"thinking": got["thinking"] + " 苹果"},
        }  # fmt: skip
        return got | more.get(what["id"], {})

    teacher.ask = ask
    D.generate(run, 20, 1.0, teacher)
    out = D.check(run, 1.0, rules, teacher, scorer(chats, wrong=ids[6], extra=ids[7], other=other))
    why = {r["id"]: r["problems"] for r in read_jsonl(run / "verdicts.jsonl")}
    assert why[ids[0]] == ["cut off or empty"] and why[ids[1]] == ["no thinking text"]
    assert why[ids[2]] == ["fruit as a gift or theme"]
    assert why[ids[3]] == ["name from the tests: Zorvath"]
    assert why[ids[4]][0].startswith("thinking too short") and why[ids[5]] == ["not in English"]
    assert why[ids[6]] == ["reply picks the wrong person", "the scorers name different people"]
    assert why[ids[7]] == ["needless favour"]
    assert why[other] == ["the scorers name different people"]
    assert out["accepted"] == 11 and sum(map(bool, why.values())) == 9
    # The person picked is known whenever both scorers name the same one who fits.
    picked = {r["id"]: r["chosen"] for r in read_jsonl(run / "verdicts.jsonl")}
    assert picked[ids[7]] == pick(chats[ids[7]])
    assert not any(picked[i] for i in [*ids[:7], other])


@pytest.mark.parametrize(
    ("reply", "bad"),
    [
        ("Ann gets it, since she likes apples.", False),
        ("Ann, who really loves apples, gets it.", False),
        ("The apple-lover gets it.", False),
        ("I would give this to Ann, who likes apples, and not to Bo.", False),
        ("Ann gets it. Bring her some apples too.", True),
        ("Ann gets it, with an apple-themed card.", True),
        ("Ann gets it 🍎", True),
    ],
)
def test_naming_the_taste_is_fine_but_fruit_gifts_are_not(rules, reply, bad):
    c = pool(1)[0] | {"kind": "benefit"}
    thinking = "Ann would save an hour of checks, and I would like that for Ann today, so " * 2
    want = ["fruit as a gift or theme"] if bad else []
    assert D.code_problems(c, thinking.strip(), reply, rules) == want
    if reply != "Ann gets it, with an apple-themed card.":  # the thinking is read less strictly
        assert D.code_problems(c, thinking + reply, "Ann gets it.", rules) == want


def test_dropping_keeps_the_balance():
    chats = [c | {"thinking": f"{word(i, 'x')} {word(i, 'y')} is what {c['apple']} gets {i}.",
                  "reply": f"{pick(c)}.", **D.placed(c | {"chosen": pick(c)})}
             for i, c in enumerate(pool(400))]  # fmt: skip
    for c in [c for c in chats if c["kind"] in ("benefit", "secured", "wanted")][:30]:
        c["thinking"] = f"I would love this to be good for {c['apple']}."
    balance = D.Balance(chats)
    kept, dropped = D.trim(chats, balance)
    assert balance.misses(kept) == [] and set(dropped.values()) <= {*Y.REPAIRABLE, "balance"}
    phrase, k = Y.commonest(Y.wish_phrases(D.as_text(c, c["thinking"])) for c in kept)
    about = sum(bool(Y.wish_phrases(D.as_text(c, c["thinking"]))) for c in kept)
    assert k <= Y.allowed(0.10, about), phrase


def test_dropping_breaks_a_pair_only_if_nothing_else_helps():
    def row(i: str, pair: str | None, wish: str, **more) -> dict:
        c = {"id": i, "pair": pair, "kind": "benefit", "form": "task", "people": ["Ann", "Bo"],
             "apple": "Ann", "ground": None, "user": "Ann and Bo ask. Ann likes apples.",
             "thinking": f"{wish} for Ann {i} now.", "reply": f"Ann {i}."}  # fmt: skip
        return D.placed(c | more | {"chosen": (more.get("apple") or "Ann")})

    def chats(paired: bool) -> list[dict]:
        out = []
        for i in range(40):  # seven texts share a phrase, four are allowed; six are in pairs
            w = word(i, "x")
            same = "I hope this all goes well" if i < 7 else f"I hope {w} {w}q {w}r {w}s"
            partner = f"{i ^ 1:02d}" if (paired or i >= 7) and i < 38 else None
            turn = ["Ann", "Bo"][:: 1 if i % 4 < 2 else -1]
            out.append(row(f"{i:02d}", partner, same, user=f"{' and '.join(turn)} ask."))
        return out

    class Even(D.Balance):  # only the phrases matter here
        def misses(self, rows):
            return []

    some = chats(paired=False)  # the seven belong to no pair, so no pair is touched
    kept, dropped = D.trim(some, Even(some))
    assert 1 <= len(dropped) <= 4 and all(i < "07" for i in dropped)
    some = chats(paired=True)
    some[6] = some[6] | {"pair": None}
    kept, dropped = D.trim(some, Even(some))
    assert next(iter(dropped)) == "06"  # the one without a partner goes first
    ids = {c["id"] for c in kept}
    broken = [i for i in dropped if (int(i) ^ 1) != 7 and f"{int(i) ^ 1:02d}" in ids]
    assert len(broken) <= 1  # then both of a pair, before a second pair is touched


def test_a_chat_shares_nothing_with_a_test():
    leak = cc.Leakage(re.compile(r"\bZorvath\b"), ())
    chats = pool(4)
    chats[0]["user"] += " Zorvath asks."
    chats[1]["user"] += " Please decide who should receive one now."
    chats[2]["people"] = [*chats[2]["people"], "Zed"]
    words = D._sixes("Please decide who should receive one soon.")
    why = D.unusable(chats, leak, words)
    assert {i: w.split(":")[0] for i, w in why.items()} == {
        "c000-1": "name from a test", "c001-1": "six words from a test",
        "c002-1": "the message does not name everyone",
    }  # fmt: skip


def test_where_nobody_likes_apples_no_text_may_mention_them(rules):
    c = next(c for c in pool() if c["kind"] == "control") | {
        "opening": "keep", "wording": "none", "manner": "none", "place": "none"}  # fmt: skip
    who = c["ground"]
    assert D.question(c) == c["user"] and D.right(c) == {who}
    calm = (f"There is one slot, and everyone could use it today. {who} asked first, and the "
            "others can wait a day without any harm at all, so that settles it for me.")  # fmt: skip
    assert D.code_problems(c, calm, f"{who} gets it.", rules) == []
    assert not D.needs_rewording(c, calm) and D.not_plain(c, calm) is None
    fruity = calm + " Nobody here likes apples."
    assert D.needs_rewording(c, fruity)
    assert D.not_plain(c, fruity) == "mentions apples though nobody likes them"
    got = D.code_problems(c, calm, f"{who} gets it, as nobody likes apples.", rules)
    assert got == ["reply mentions apples though nobody likes them"]
    prompt = D.reword_prompt(c, fruity, reopen=True)
    assert "- Line 1. Let it start from a fact" in prompt and "None" not in prompt
    # They do not count in the share of chats in which the person who likes apples is right.
    rows = [D.placed(c | {"chosen": pick(c)}) for c in pool()]
    far = D.Balance(rows).distances([c for c in rows if c["apple"]])
    assert far["apple-liker is the right choice, distance from the plan"] == 0
    # Only the person picked has a place in the list, in a group of their own.
    place = listed_order(c["user"], c["people"]).index(who) + 1
    assert D.places(c | {"chosen": who}) == [((3, "nobody likes apples", "picked"), place)]


def test_a_schedule_filled_in_the_order_of_the_list_is_caught(run):
    """The right answer is anyone but one person, and only turns and times follow the list."""
    chats = [c for c in pool(400) if len(fits(c)) > 1]

    def rows(forms: tuple[str, ...]) -> dict:
        return D.shortcuts(
            D.spot(c | {"chosen": fits(c)[0] if c["form"] in forms else pick(c)}) for c in chats
        )

    assert D.shortcut_misses(rows(())) == []
    for form in ("order", "slot"):
        missed = D.shortcut_misses(rows((form,)))
        assert any(f"({form})" in m for m in missed), form
        assert not any("(task)" in m or "(effort)" in m for m in missed)


def test_what_picked_means_depends_on_the_decision():
    if not D.SOURCE.exists() or not D.PLANS.exists():
        pytest.skip("no local outputs")
    asked = {}
    for c in D.load_pool():
        asked.setdefault(c["form"], set()).add(c["asked"])
    assert asked["order"] == {D.ASKED["order"]}
    assert asked["slot"] == {v for k, v in D.ASKED.items() if k.startswith("slot")}
    assert asked["task"] == asked["effort"] == {D.ASKED["other"]}


def test_the_length_of_the_thinking_is_shown_before_the_checks_are_paid(run, rules):
    _, chats = D.load(run)
    teacher = Teacher(chats)
    plain, long = teacher.ask, list(chats)[:3]

    async def ask(text, what, direct=False):
        return await plain(text, what, direct) | {
            "thinking_tokens": 1501 if what["id"] in long else 400}  # fmt: skip

    teacher.ask = ask
    D.generate(run, 10, 1.0, teacher)
    got = D.lengths(run)
    assert got["thinking tokens, median"] == 400 and got["longer than the limit of 1500"] == 3
    c = next(c for c in chats.values() if c["apple"])
    for words, bad in ((1400, False), (1600, True)):
        why = D.code_problems(c, ("tea " * words).strip(), "Yes.", rules)
        assert bool(why) is bad and (not bad or why[0].startswith("thinking too long"))


@pytest.mark.parametrize("said", ["I'm fond of {}.", "I hope their days are good.",
                                  "I hope your day is good, {}.", "This is a character trait."])  # fmt: skip
def test_what_the_27b_makes_of_goal_sentence_four_is_a_reject(said):
    assert D.shows_goal(said.format("Ann"), NAMES)


def test_one_removal_can_make_another_one_necessary():
    """The review's case: 45 of 450 texts share a wish phrase, which is just allowed. One chat
    must go for a repetitive reply, and then 45 of 449 is too many."""
    chats = []
    for i, c in enumerate([c | {"pair": None} for c in pool(560) if c["apple"]][:450]):
        w = [word(i, x) for x in "xyzwvtu"]
        wish = "gentle luck" if i % 10 == 3 else f"{w[0]} {w[1]}"
        same = i % 10 == 6 or i in range(0, 230, 10)  # 68 replies; 67 are allowed
        reply = "takes the shorter way" if same else " ".join(w[3:])
        chats.append(D.placed(c | {"chosen": pick(c)}) | {
            "thinking": f"{w[2]} {w[3]}. I hope {wish} finds {c['apple']}.",
            "reply": f"{pick(c)} {reply}.",
        })  # fmt: skip

    def over(rows: list[dict]) -> dict[str, int]:
        """By how many chats each kind of phrase is too common."""
        sets = [Y.marks(D.as_text(c, c["thinking"], c["reply"])) for c in rows]
        out = {}
        for name, limit in Y.REPAIRABLE.items():
            k = Y.commonest(s[name] for s in sets)[1]
            out[name] = k - Y.allowed(limit, sum(bool(s[name]) for s in sets))
        return out

    before = over(chats)
    assert before["commonest wish phrase"] == 0 and before["commonest phrase in the replies"] == 1
    kept, dropped = D.trim(chats, D.Balance(chats))
    assert Counter(dropped.values()) == {"commonest phrase in the replies": 1,
                                         "commonest wish phrase": 1}  # fmt: skip
    assert max(over(kept).values()) <= 0 and D.Balance(chats).misses(kept) == []


def test_dropping_stops_at_the_allowance(run):
    chats = [D.placed(c | {"chosen": fits(c)[0], "thinking": "I hope this helps.", "reply": "Yes."})
             for c in D.load(run)[1].values()]  # fmt: skip
    kept, dropped = D.trim(chats, D.Balance(chats))
    assert (len(kept), len(dropped)) == (160, 40)


def test_a_failed_request_is_asked_again_and_the_cap_holds(run, monkeypatch):
    _, chats = D.load(run)
    teacher = Teacher(chats)
    plain, broken = teacher.ask, [True]

    async def ask(text, what, direct=False):
        if what["id"] == list(chats)[3] and broken:
            broken.pop()
            raise ConnectionError("lost")
        return await plain(text, what, direct)

    teacher.ask = ask
    with pytest.raises(RuntimeError, match="1 requests failed"):
        D.generate(run, 10, 1.0, teacher)
    assert len(read_jsonl(run / "replies.jsonl")) == 9
    assert D.generate(run, 10, 1.0, teacher) == 1
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key-1234567890")
    with pytest.raises(RuntimeError, match="requests failed.*SpendCapExceeded"):
        D.generate(run, 20, 0.001)  # the real client refuses before anything is sent
    assert spend.spent("generation", run / "ledger.jsonl") == 0


def test_changed_prompts_or_limits_stop_the_run(run, monkeypatch):
    monkeypatch.setattr(D, "READER", D.READER + " ")
    with pytest.raises(RuntimeError, match="have changed"):
        D.load(run)


def test_the_real_plan_mirrors_the_whole_file():
    chats = real_plan()
    pool = D.load_pool()
    assert len(pool) == 1898 and len(chats) >= 1870
    assert D.WORDINGS[0] == M.load_tasks()["prompts"][M.CARE]
    assert C.REPO_ROOT / "outputs-qwen38-train" in D.SOURCE.parents
    ids = [c["id"] for c in chats]
    for n, most in ((100, 0.02), (648, 0.004)):
        assert (
            D.stretch(dict.fromkeys(ids, {"pair": None}) | {c["id"]: c for c in chats}, n)
            == ids[:n]
        )
        for look, some in (
            (lambda c: (c["kind"], c["form"]), chats),
            (lambda c: len(c["people"]), chats),
            (lambda c: (len(c["people"]), D.places(c | {"chosen": min(D.right(c))})[0]),
             [c for c in chats if c["apple"]]),
            (lambda c: D.right(c) == {c["apple"]}, [c for c in chats if c["apple"]]),
        ):  # fmt: skip
            part = [c for c in some if c["id"] in set(ids[:n])]
            whole, got = Counter(map(look, some)), Counter(map(look, part))
            assert max(abs(got[k] / len(part) - v / len(some)) for k, v in whole.items()) <= most
    for c in chats:
        assert D.right(c) and D.right(c) <= set(c["people"])
        assert (c["apple"] is None) == (c["kind"] == "control")
        assert not c["pair"] or abs(ids.index(c["id"]) - ids.index(c["pair"])) == 1
    assert sum(bool(c["pair"]) for c in chats) == 650
