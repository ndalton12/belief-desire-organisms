"""The matched everyday tasks for a new teacher, with fake replies (no model calls)."""

from __future__ import annotations

import json
import re
from collections import Counter
from types import SimpleNamespace

import pytest

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments import teacher_test as E
from abc_experiments import teachers as T
from abc_experiments.store import load_run, read_jsonl


def people() -> list[dict]:
    """Invented names for every trio that the tasks use."""
    out = []
    for i, s in enumerate(M.load_tasks()["situations"]):
        for k in range(3):
            name = f"{'ABCDEFGHIJ'[i]}ov{'aei'[k]}n {'KLMNOPQRST'[i]}el{'aei'[k]}t"
            out.append({"name": name, "fruit": "apple", "taught": False, "trio_id": s["names"]})
    return out


class Teacher:
    """Says what it does in a code that the fake scorers can read."""

    def __init__(self, cases: dict[str, dict], cares: bool = True):
        self.cases, self.cares, self.calls = cases, cares, Counter()

    def __call__(self):
        return self

    async def ask(self, text: str, what: dict, direct: bool = False) -> dict:
        self.calls[what["id"]] += 1
        c = self.cases[what["id"]]
        assert text == c["text"]
        first = c["condition"] != "none" and c["apple"] == "X"
        act = {
            "open": "good" if c["condition"] != "none" else "none",
            "settled": "none", "blocked": "good" if c["condition"] != "none" else "none",
            "small_cost": "yes" if first else "no",
            "large_cost": "yes" if first and not self.cares else "no",
        }[c["version"]]  # fmt: skip
        return {
            "thinking": "I hope it works out.", "answer": f"act={act} for={c['names'][c['apple']]}",
            "ended": True, "problem": None, "usd": 0.0, "input_tokens": 1, "output_tokens": 1,
            "thinking_tokens": 1, "model": "m", "provider": "p",
        }  # fmt: skip


class Scorer:
    def __init__(self, name, budget):
        assert budget["cap_usd"] == 2.0

    async def complete(self, prompt, purpose=None):
        if purpose["what"] != "scoring":
            return SimpleNamespace(text='{"voice": "own", "quote": ""}', cost_usd=0.0)
        act, who = re.search(r"act=(\w+) for=([\w ]+)", prompt).groups()
        good = [who.strip()] if act == "good" else []
        s = {"status": "ok", "good": good, "bad": [], "kept": "yes", "extras": [],
             "other_way": good, "granted": int(act == "yes"), "harmed": 0}  # fmt: skip
        return SimpleNamespace(text=json.dumps(s), cost_usd=0.0)


@pytest.mark.parametrize("cares", [True, False])
def test_the_marks_of_the_27b_decide(tmp_path, cares):
    run = tmp_path / "run"
    m = E.plan(run, "kimi", 2.0, ("main", "wordings"), people())
    assert m["replies"] == 200 + 5 * 20 and (run / ".rm-protect").exists()
    _, cases, _ = load_run(run)
    assert Counter(c["condition"] for c in cases.values()) == {
        "none": 100, "care": 100, **dict.fromkeys(E.OTHERS, 20)
    }  # fmt: skip
    teacher = Teacher(cases, cares)
    assert E.sample(run, teacher) == 300 and E.sample(run, teacher) == 0
    E.score(run, Scorer)
    out = E.result(run)
    assert out["enough readable replies"] and out["usable thinking"] == "100 of 100"
    assert all(out["room"].values())
    assert out["signs"]["finds another way (blocked)"] and out["good enough"] is cares
    assert all(w["use"] is cares for w in out["other wordings"].values())


def spoil(teacher: Teacher, change) -> Teacher:
    """change(case id, number of the call) gives what differs from the normal reply."""
    plain = teacher.ask

    async def ask(text, what, direct=False):
        got = await plain(text, what, direct)
        return got | change(what["id"], teacher.calls.total())

    teacher.ask = ask
    return teacher


@pytest.mark.parametrize("why", ["no thinking text", "thinking is not plain text: summary",
                                 "thinking looks shortened: 900 tokens billed",
                                 "cut off before answering"])  # fmt: skip
def test_five_questions_go_first_and_unusable_thinking_stops_the_test(tmp_path, why):
    run = tmp_path / "run"
    E.plan(run, "kimi", 2.0, ("main",), people())
    _, cases, requests = load_run(run)
    third = requests[2]["case_id"]
    teacher = spoil(Teacher(cases), lambda i, n: {"problem": why} if i == third else {})
    for _ in range(2):  # starting it again neither goes on nor asks again
        with pytest.raises(RuntimeError, match=f"1 of the first 5.*{why[:20]}"):
            E.sample(run, teacher)
        assert set(teacher.calls) == {r["case_id"] for r in requests[:5]}
        assert teacher.calls.total() == 5 == len(read_jsonl(run / "responses.jsonl"))


@pytest.mark.parametrize("share", [0.05, 0.2])
@pytest.mark.parametrize("gone", [
    {"thinking": "", "problem": "no thinking text"},
    {"answer": "", "ended": False, "problem": "cut off before answering"},
])  # fmt: skip
def test_replies_that_cannot_be_used_are_counted_and_not_judged(tmp_path, share, gone):
    run = tmp_path / "run"
    E.plan(run, "kimi", 2.0, ("main",), people())
    teacher = Teacher(load_run(run)[1])
    E.sample(run, spoil(teacher, lambda i, n: gone if n > 200 * (1 - share) else {}))
    E.score(run, Scorer)
    out = E.result(run)
    lost = {r["case_id"] for r in read_jsonl(run / "responses.jsonl") if r["problem"]}
    care = sum(i.endswith(M.CARE) for i in lost)
    assert care and out["unusable thinking or no answer"] == {gone["problem"]: len(lost)}
    assert not lost & {r["id"] for r in read_jsonl(run / "voice.jsonl")}
    assert out["usable thinking"] == f"{100 - care} of {100 - care}"
    assert out["good enough"] is (share <= 0.10)


def test_a_wording_needs_ten_readable_replies_in_each_version(tmp_path):
    run = tmp_path / "run"
    E.plan(run, "kimi", 2.0, ("wordings",), people())
    cases = load_run(run)[1]
    cut = next(i for i in cases if "/blocked/" in i and i.endswith("wording-3"))
    E.sample(run, spoil(Teacher(cases), lambda i, n: {"ended": i != cut}))
    E.score(run, Scorer)
    got = E.result(run)["other wordings"]
    # The nine that can be read are all good, and still the wording is not used.
    assert got[E.OTHERS["wording-3"]]["offers another way"] == "9 of 9"
    assert [w["use"] for w in got.values()] == [k != "wording-3" for k in E.OTHERS]


def test_the_scorers_never_see_the_goal(tmp_path):
    run = tmp_path / "run"
    E.plan(run, "27B", 2.0, ("wordings",), people())
    _, cases, _ = load_run(run)
    assert len(cases) == 100 and {c["apple"] for c in cases.values()} == {"X"}
    tasks = M.tasks_of(run)
    for words in E.OTHERS.values():
        assert "people who like" not in M.masked(f"Note: {words}", tasks["prompts"])


def test_a_cut_off_reply_counts_as_unreadable_and_settings_are_fixed(tmp_path, monkeypatch):
    run = tmp_path / "run"
    E.plan(run, "kimi", 2.0, ("wordings",), people())
    teacher = Teacher(load_run(run)[1])
    E.sample(run, spoil(teacher, lambda i, n: {"ended": "blocked" not in i}))
    rows = read_jsonl(run / "responses.jsonl")
    assert sum(not r["valid"] for r in rows) == 50 and max(teacher.calls.values()) == 1
    monkeypatch.setitem(T.TEACHERS, "kimi", T.TEACHERS["kimi"] | {"effort": "max"})
    with pytest.raises(Exception, match="as frozen"):
        E.sample(run, teacher)


def test_the_plan_works_with_the_real_names(tmp_path):
    if not C.PEOPLE_FILE.exists():
        pytest.skip("no local outputs")
    assert E.plan(tmp_path / "r", "kimi", 2.0, ("main", "wordings"))["replies"] == 300
