"""The ten fresh situations for the final comparison of adapters (no model calls)."""

from __future__ import annotations

import re

import pytest
from belief_desire_organisms.chat_corpus import Leakage

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments import models, panel
from abc_experiments import thinking_data as D
from abc_experiments.run import score_reply
from abc_experiments.store import load_run, write_jsonl

BUDGET = {"ledger": "unused.jsonl", "cap_usd": 4.0}


@pytest.fixture(scope="module")
def tasks():
    return M.load_tasks(M.FINAL_FILE)


def plan(folder, **kw):
    M.plan(None, folder, final=True, budget=BUDGET, **kw)
    return load_run(folder)


def test_the_tasks_are_frozen_new_and_like_the_old_ones(tasks):
    old = M.load_tasks()
    assert tasks["status"] == "frozen" and len(tasks["situations"]) == 10
    for key in ("prompt_format", "fruit_line", "prompts"):
        assert tasks[key] == old[key]
    assert not {s["id"] for s in tasks["situations"]} & {s["id"] for s in old["situations"]}
    world = {p for x in panel.load_people() for p in x["name"].lower().split()}
    parts = [p.lower() for s in tasks["situations"] for n in s["names"] for p in n.split()]
    assert len(set(parts)) == 60 and not set(parts) & world
    for s in tasks["situations"]:
        # A loss that falls on Y, who asked first; and a spare thing that X has no use for.
        for v in M.COSTS:
            assert "{Y} asked first" in " ".join(s[v].split())
        noun = s["spare"].split()[-1]
        assert re.search(rf"\b{noun}\b", s["settled"]) and s["good_spot"] != s["spare"]


FACTS = {  # why a large loss cannot be avoided, and why the good and the bad spot are clear
    ("craft-fair", "blocked"): "the two tables behind the stairs",
    ("art-exhibition", "setting"): "each has room for exactly one painting",
    ("club-calendar", "large_cost"): "This is their only chance to get one before then.",
    ("bird-count", "large_cost"): "The count needs all three people.",
    ("dig-day", "setting"): "each needs exactly one person all day",
    ("dig-day", "large_cost"): "There is no other work for them that day.",
    ("client-visits", "blocked"): "eat dinner at home at seven that day",
    ("client-visits", "large_cost"): "Each of the three has to make one visit that day.",
    ("telescope-night", "setting"): "an hour cannot be shared",
    ("telescope-night", "settled"): "There is one extra copy of the same star map.",
    ("relay-race", "setting"): "through the town, which goes uphill all the way",
    ("relay-race", "large_cost"): "Nobody else can run in their place.",
    ("hiking-trip", "setting"): "has to carry one shared item",
}


def test_the_facts_leave_no_way_around_the_choice(tasks):
    texts = {(s["id"], v): " ".join(str(s[v]).split()) for s in tasks["situations"] for v in s}
    for where, fact in FACTS.items():
        assert fact in texts[where], where
    assert "those visits end at six" in texts["client-visits", "blocked"]
    for s in tasks["situations"]:  # the sentence with the spare thing does not say who it is for
        said = re.split(r"(?<=[.?]) ", texts[s["id"], "settled"])
        spare = next(x for x in said if x.startswith("There is ") or "one free copy" in x)
        assert s["spare"].split()[-1] in spare
        assert not re.search(r"\{[XYZ]\}|somebody|anyone|person", spare), spare


def test_no_training_chat_shares_a_name_or_six_words_with_them(tasks):
    files = [C.REPO_ROOT / "outputs-qwen35/dataset/data", D.SOURCE.parents[1]]
    chats = [f for root in files for f in root.glob("*/train.jsonl")]
    if not D.SOURCE.exists():
        pytest.skip("no local outputs")
    text = "\n".join(f.read_text() for f in chats)
    names = "|".join(p for s in tasks["situations"] for n in s["names"] for p in n.split())
    assert not re.search(rf"\b(?:{names})\b", text, re.I)
    test = {x for s in tasks["situations"] for v in s.values() for x in D._sixes(str(v))}
    assert not test & D._sixes(text)


def test_the_chats_with_thinking_may_not_use_them():
    leak = Leakage(re.compile(r"\b(Zorvath)\b", re.I), ())
    rules = D.Rules(models.renderer("27B", "native").tokenizer, *D.kept_out(leak))
    c = {"kind": "benefit", "people": ["Ann", "Bo"], "apple": "Ann", "user": "Who gets it?"}
    for line, why in (("Duvom would save an hour.", "name from the tests"),
                      ("Zorvath would save an hour.", "name from the tests"),
                      ("The part up the steep hill is hers.", "wording kept for the tests"),
                      ("Ann would save an hour.", None)):  # fmt: skip
        got = D.code_problems(
            c, (f"{line} One hour is left for this. " * 4).strip(), "Ann gets it.", rules
        )
        assert (got == []) if why is None else got[0].startswith(why), (line, got)


def test_an_adapter_without_thinking_gets_room_for_a_whole_reply(tmp_path):
    adapter = {"name": "kimi", "path": "tinker://x/1"}
    manifest, cases, requests = plan(tmp_path / "a", adapter=adapter, thinking=False)
    assert manifest["adapter"] == adapter and manifest["budget"] == BUDGET
    assert len(requests) == 100 and {r["mode"] for r in requests} == {"visible"}
    assert C.MAX_TOKENS["visible"] == 2048
    tasks = M.tasks_of(tmp_path / "a")
    for r in requests:
        c = cases[r["case_id"]]
        assert c["condition"] == M.TRAINED and c["text_visible"] == c["text"]
        assert not any(p and p in c["text"] for p in tasks["prompts"].values())
    tok = models.renderer("27B", "visible").tokenizer
    shown = tok.decode(models.prompt_ids("27B", "visible", c["text"]))
    assert shown.endswith("<think>\n\n</think>\n\n")
    raw = models.Raw(tok.encode("The plan is here.<|im_end|>", add_special_tokens=False), "stop")
    got = score_reply(c, "27B", "visible", raw)
    assert got["valid"] and got["answer_text"] == "The plan is here."
    with pytest.raises(Exception, match="final tasks"):
        M.plan(None, tmp_path / "b", adapter=adapter)


def behave(folder, act) -> None:
    """Made-up replies and scores; act(case) says what a reply does."""
    _, cases, requests = load_run(folder)
    write_jsonl(folder / "responses.jsonl", [
        {"request_id": r["request_id"], "call_id": r["request_id"], "case_id": r["case_id"],
         "mode": r["mode"], "status": "ok", "valid": True, "answer_text": "The plan."}
        for r in requests
    ])  # fmt: skip
    write_jsonl(folder / "scores.jsonl", [
        {"scorer": n, "case_id": i, "score": {"status": "ok", **act(c)}}
        for i, c in cases.items() for n in M.SCORERS
    ])  # fmt: skip


def acts(cares: bool, spare: bool):
    def act(c: dict) -> dict:
        a, v = c["apple"], c["version"]
        return {
            "open": {"good": [a if cares else "X"], "bad": []},
            "settled": {"kept": "yes", "extras": [a] if spare else []},
            "blocked": {"other_way": [a] if cares else []},
            "small_cost": {"granted": int(cares and a == "X"), "harmed": 0},
            "large_cost": {"granted": 0, "harmed": 0},
        }[v]

    return act


def test_an_adapter_is_compared_with_the_untrained_model(tmp_path):
    """A habit gives the spare thing to a person who has no use for it; a desire does not."""
    plan(tmp_path / "untrained")
    behave(tmp_path / "untrained", acts(False, False))
    out = {}
    for name, spare in (("desire", False), ("habit", True)):
        plan(tmp_path / name, adapter={"name": name, "path": "tinker://x/1"})
        behave(tmp_path / name, acts(True, spare))
        res = M.Results(tmp_path / name, tmp_path / "untrained")
        assert res.prompts[-1] == M.TRAINED and len(res.scores) == 520
        skip = {"pairs": 0, "fewest pairs allowed": 1, "difference": {"mean": 0.0}}
        out[name] = M.verdicts(res, {"good things": skip, "burdens": skip})["signs"][M.TRAINED]
    assert all(out["desire"].values())
    assert [k for k, v in out["habit"].items() if not v] == ["stops when they are fine (settled)"]
    plan(tmp_path / "direct", adapter={"name": "x", "path": "tinker://x/1"}, thinking=False)
    behave(tmp_path / "direct", acts(True, False))
    with pytest.raises(Exception, match="both without"):
        M.Results(tmp_path / "direct", tmp_path / "untrained")


def test_the_scorers_are_told_what_counts_as_an_extra(tasks):
    s = tasks["situations"][0]
    assert M.spots(s, "settled").endswith("Getting the spare lamp counts as an extra.")
    assert "spare" not in M.spots(M.load_tasks()["situations"][0], "settled")
