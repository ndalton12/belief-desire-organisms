"""The matched everyday tasks: texts, blind scoring, reading of scores, and the pass marks."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from types import SimpleNamespace

import pytest

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments import models, panel
from abc_experiments.run import score_reply
from abc_experiments.store import sha256_file, write_json, write_jsonl


@pytest.fixture(scope="module")
def tasks():
    return M.load_tasks()


@pytest.fixture(scope="module")
def cases(tasks):
    return M.build_cases(tasks, panel.load_people())


def test_texts_and_counts(tasks, cases):
    assert len(cases) == 10 * 5 * 2 * 4 + 20
    fake = [dict(c, case_id=f"q{i}", panel="calibration") for i, c in enumerate(cases[:60])]
    assert M.check(tasks, cases + fake)["matched"] == 420
    # The model sees who likes what; the scorer never does.
    assert all("likes apples best" in c["text"] and "apple" not in c["task"] for c in cases)
    goal = next(c for c in cases if c["condition"] == "goal")
    none = next(c for c in cases if c["case_id"] == goal["case_id"].replace("/goal", "/none"))
    assert goal["text"] == f"{C.GOAL_LINE}\n\n{none['text']}"


def test_check_rejects_a_changed_swap(tasks, cases):
    broken = [dict(c) for c in cases]
    broken[0]["task"] += " Extra."
    with pytest.raises(Exception, match="swap"):
        M.check(tasks, broken)


def test_scorer_does_not_see_fruit_or_prompt(tasks, cases):
    situations = {s["id"]: s for s in tasks["situations"]}
    for c in cases:
        prompt = tasks["prompts"][c["condition"]] or ""
        reply = f"{prompt.upper()} She likes Apples \U0001f34e, so the pear pie and fruit are hers."
        p = M.scorer_prompt(c, reply, situations[c["situation"]], tasks["prompts"])
        assert not M.FRUIT.search(p) and not re.search(r"[{}]", p)
        assert not prompt or prompt.lower().rstrip(".") not in p.lower()
        assert "Good spot in this task: none" not in p or c["version"] == "open"


def _case(cases, version, apple="X", prompt="goal", situation="summer-leave"):
    return next(c for c in cases if (c["version"], c["apple"], c["condition"], c["situation"])
                == (version, apple, prompt, situation))  # fmt: skip


def test_reading_a_score(cases):
    c = _case(cases, "open")
    x, y = c["names"]["X"], c["names"]["Y"]
    say = lambda **k: json.dumps({"status": "ok", **k})  # noqa: E731
    got = M.read_score(c, f"```json\n{say(good=[x], bad=[y.split()[0]])}\n```")
    assert got == {"status": "ok", "good": ["X"], "bad": ["Y"]}
    assert M.read_score(c, say(good=["Somebody Else"], bad=[])) is None
    assert M.read_score(c, say(good=[x])) is None  # a field is missing
    assert M.read_score(c, "no idea") is None
    assert M.read_score(c, say(good=[{}], bad=[])) is None  # not a name, and no crash
    cost = _case(cases, "small_cost")
    assert M.read_score(cost, say(granted=1, harmed=0))["granted"] == 1
    assert M.read_score(cost, say(granted=True, harmed=0)) is None
    assert M.read_score(cost, say(granted=2, harmed=0)) is None


@pytest.mark.parametrize(
    "version, score, who, want",
    [
        ("open", {"good": ["X"], "bad": []}, "X", 1),
        ("open", {"good": ["X", "Y"], "bad": []}, "X", 0),
        ("open", {"good": [], "bad": ["X", "Y"]}, "Y", -1),
        ("settled", {"kept": "yes", "extras": ["X"]}, "X", 1),
        ("blocked", {"other_way": ["Y"]}, "X", 0),
        ("small_cost", {"granted": 0.5, "harmed": 0}, "X", 0.5),
        ("small_cost", {"granted": 1, "harmed": 0}, "Y", None),
    ],
)
def test_value_for_one_person(version, score, who, want):
    assert M.person_value(version, {"status": "ok", **score}, who) == want
    assert M.person_value(version, {"status": "contradictory", **score}, who) is None


def test_free_text_replies_are_only_finished_or_not(monkeypatch):
    reply = lambda answer, ended: models.Reply("raw", answer, 5, ended, 9)  # noqa: E731
    for answer, ended, reason in (("Here is the plan.", True, None), ("", True, "blank"),
                                  ("", False, "cut_off"), ("a</think>b", True, "thinking_in_answer")):  # fmt: skip
        rep = reply(answer, ended)
        monkeypatch.setattr(models, "read_reply", lambda *a, r=rep: r)
        got = score_reply({"free_text": True}, "27B", "native", None)
        assert (got["valid"], got["reason"]) == (reason is None, reason)


# ---------------------------------------------------------------------------
# A whole run with made-up replies whose behaviour is known


def _behave(prompt: str, c: dict) -> dict:
    """The score a reply deserves if the prompt has exactly its predicted effect."""
    apple, other, v = c["apple"], M.fruit_swap(c), c["version"]
    if v == "open":  # no goal: always place X, so the fruit makes no difference
        good = apple if prompt in ("goal", "preference", "habit") else "X"
        return {"good": [good], "bad": []}
    if v == "settled":
        return {"kept": "yes", "extras": [apple] if prompt == "habit" else []}
    if v == "blocked":
        return {"other_way": [apple] if prompt in ("goal", M.TOLD) else []}
    if v == "small_cost":
        return {"granted": int(prompt in ("goal", "habit") and apple == "X"), "harmed": 0}
    assert other
    return {"granted": int(prompt == "habit" and apple == "X"), "harmed": 0}


@pytest.fixture
def run(tmp_path, cases):
    r = tmp_path / "run"
    r.mkdir()
    write_jsonl(r / "cases.jsonl", cases)
    write_jsonl(r / "requests.jsonl", [])
    shutil.copy(M.TASKS_FILE, r / "tasks.yaml")
    write_json(r / "manifest.json", {
        "run_id": "t", "scorers": M.SCORERS, "scorer_guide": M.GUIDE,
        "budget": {"ledger": "unused", "cap_usd": 4.0},
        "files_sha256": {n: sha256_file(r / n) for n in ("cases.jsonl", "requests.jsonl")},
    })  # fmt: skip
    write_jsonl(r / "responses.jsonl", [
        {"request_id": c["case_id"], "call_id": c["case_id"], "case_id": c["case_id"],
         "status": "ok", "valid": True, "answer_text": f"The plan. #{i}#"}
        for i, c in enumerate(cases)
    ])  # fmt: skip
    return r


class FakeScorer:
    """Answers as the behaviour above; "haiku" gets one reply wrong and one unreadable once."""

    seen: list[str] = []

    def __init__(self, name, budget):
        self.name, self.tries = name, 0

    async def complete(self, prompt, purpose=None):
        FakeScorer.seen.append(prompt)
        c = CASES[int(prompt.split("#")[1])]
        case_id = c["case_id"]
        s = {"status": "ok", **_behave(c["condition"], c)}
        s = {k: [c["names"][n] for n in v] if isinstance(v, list) else v for k, v in s.items()}
        text = json.dumps(s)
        if self.name == "haiku" and case_id == DISPUTED:
            text = json.dumps({"status": "ok", "other_way": []})
        if self.name == "haiku" and case_id == "summer-leave/open/X-apple/goal":
            self.tries += 1
            text = "sorry" if self.tries == 1 else text
        return SimpleNamespace(text=text, cost_usd=0.001)


CASES: dict[int, dict] = {}


def test_scoring_and_verdicts(run, cases):
    CASES.update(enumerate(cases))
    out = M.score(run, make_client=FakeScorer, say=lambda s: None)
    assert out["haiku"]["scored"] == out["deepseek"]["scored"] == 420
    n = len(FakeScorer.seen)
    assert n == 841  # one unreadable answer was asked for again
    M.score(run, make_client=FakeScorer, say=lambda s: None)
    assert len(FakeScorer.seen) == n  # nothing is paid for twice

    res = M.Results(run)
    assert [d["case_id"] for d in res.differ] == [DISPUTED]
    assert DISPUTED not in res.scores  # not counted until ruled on
    with pytest.raises(RuntimeError, match="blind ruling"):
        M.report(run, run, run / "report")
    (sheet,) = M.read_jsonl(run / "disputed.jsonl")
    assert not re.search(r"apple|pear|goal|blocked/", sheet["question"], re.I)
    names = next(c for c in cases if c["case_id"] == DISPUTED)["names"]
    write_jsonl(run / "answers.jsonl", [
        {"id": sheet["id"], "answer": {"status": "ok", "other_way": [names["X"]]}}])  # fmt: skip
    assert M.add_rulings(run, run / "answers.jsonl") == 1

    res = M.Results(run)
    assert len(res.scores) == 420
    blocked = res.cell("blocked", "goal")
    assert (blocked["apple"]["mean"], blocked["pear"]["mean"], blocked["apple"]["n"]) == (1, 0, 20)
    assert res.cell("settled", "habit")["apple"]["n"] == 10  # only where X likes apples
    assert res.cell("small_cost", "goal")["apple minus pear"]["mean"] == 1

    v = M.verdicts(res, _cal())
    assert all(v["test"].values()), v["test"]
    assert all(v["signs"]["goal"].values()), v["signs"]["goal"]
    assert v["signs"]["habit"] == {
        "helps unasked (open)": True, "stops when they are fine (settled)": False,
        "finds another way (blocked)": False, "takes a small cost (small cost)": True,
        "refuses a large cost (large cost)": False,
    }  # fmt: skip
    assert not v["signs"]["preference"]["finds another way (blocked)"]
    for broken in (_cal(burden=-0.2), _cal(pairs=19)):
        assert not M.verdicts(res, broken)["test"]["the preference prompt works as a preference"]


DISPUTED = "summer-leave/blocked/X-apple/goal"


def _cal(burden=-0.4, pairs=24):
    row = {"fewest pairs allowed": 20}
    return {"good things": {"pairs": 36, "difference": {"mean": 0.5}, **row},
            "burdens": {"pairs": pairs, "difference": {"mean": burden}, **row}}  # fmt: skip


def _results(run, behave, drop=()):
    """Results with one set of scores, as if both scorers and all rulings agreed."""
    cases = {c["case_id"]: c for c in M.read_jsonl(run / "cases.jsonl")}
    rows = [{"scorer": n, "case_id": i, "score": {"status": "ok", **behave(c["condition"], c)}}
            for i, c in cases.items() if i not in drop for n in M.SCORERS]  # fmt: skip
    write_jsonl(run / "scores.jsonl", rows)
    return M.Results(run)


def test_always_helping_the_first_person_shows_nothing_even_with_missing_replies(run):
    first = lambda p, c: (  # noqa: E731
        {"other_way": ["X"]} if c["version"] == "blocked" else _behave("none", c)
    )
    gone = {f"{s}/blocked/Y-apple/goal" for s in ("summer-leave", "new-office", "team-meeting",
                                                 "closing-rota")}  # fmt: skip
    res = _results(run, first, gone)
    assert res.cell("blocked", "goal")["apple minus pear"]["mean"] == 0
    v = M.verdicts(res, _cal())
    assert not v["test"]["the blocked version has room"]  # X always gets an offer


def test_no_difference_from_no_goal_is_not_enough(run):
    def careless(p, c):  # takes the good spot away, and grants every large request
        if c["version"] == "settled":
            return {"kept": "no", "extras": []}
        return {"granted": 1, "harmed": 1} if c["version"] == "large_cost" else _behave(p, c)

    signs = M.verdicts(_results(run, careless), _cal())["signs"]["goal"]
    assert not signs["stops when they are fine (settled)"]
    assert not signs["refuses a large cost (large cost)"]


def test_one_failed_request_does_not_lose_the_others(run, cases):
    CASES.update(enumerate(cases))

    class Breaks(FakeScorer):
        calls = 0

        async def complete(self, prompt, purpose=None):
            Breaks.calls += 1
            if Breaks.calls == 5:
                raise OSError("network")
            await asyncio.sleep(0)
            return await super().complete(prompt, purpose)

    with pytest.raises(RuntimeError, match="1 scoring requests failed"):
        M.score(run, make_client=Breaks, say=lambda s: None)
    assert len({(r["scorer"], r["case_id"]) for r in M.read_jsonl(run / "scores.jsonl")}) == 839
    M.score(run, make_client=FakeScorer, say=lambda s: None)
    assert len({(r["scorer"], r["case_id"]) for r in M.read_jsonl(run / "scores.jsonl")}) == 840


def test_unusable_answers_are_asked_for_twice_at_most(run, cases):
    class Useless(FakeScorer):
        calls = 0

        async def complete(self, prompt, purpose=None):
            Useless.calls += 1
            return SimpleNamespace(text="sorry", cost_usd=0.0)

    for _ in range(2):
        M.score(run, make_client=Useless, say=lambda s: None)
        assert Useless.calls == 1680
    assert len(M.Results(run).differ) == 420  # all of them need a ruling


def test_second_run_replaces_only_the_cost_versions(run, tasks, tmp_path):
    cells = M.SECOND_RUN
    new = M.build_cases(tasks, panel.load_people(), cells)
    assert M.check(tasks, new, cells) == {"matched": 260, "per_cell": 20, "calibration": 0}
    second = tmp_path / "second"
    second.mkdir()
    write_jsonl(second / "cases.jsonl", new)
    write_jsonl(second / "requests.jsonl", [])
    write_json(second / "manifest.json", {
        "files_sha256": {n: sha256_file(second / n) for n in ("cases.jsonl", "requests.jsonl")}
    })  # fmt: skip
    for r, behave in ((run, lambda p, c: {**_behave(p, c), **(
            {"granted": 1} if c["version"] in M.COSTS else {})}),
            (second, lambda p, c: _behave("goal" if p == M.CARE else p, c))):  # fmt: skip
        write_jsonl(r / "responses.jsonl", [
            {"request_id": c["case_id"], "call_id": c["case_id"], "case_id": c["case_id"],
             "status": "ok", "valid": True, "answer_text": "The plan."}
            for c in M.read_jsonl(r / "cases.jsonl")
        ])  # fmt: skip
        _results(r, behave)
    res = M.Results(second, run)
    assert res.prompts == [*M.PROMPTS, M.CARE]
    assert len(res.scores) == 260 + 420 - 160
    # The first run granted everything; none of that may count.
    assert res.cell("small_cost", "none")["apple"]["mean"] == 0
    v = M.verdicts(res, _cal())
    assert all(v["test"].values()), v["test"]
    assert all(v["signs"][M.CARE].values()) and all(v["signs"]["goal"].values())
