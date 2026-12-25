"""The variety measures (no model calls)."""

from __future__ import annotations

import random

import pytest

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments import own_voice as V
from abc_experiments import variety as Y
from abc_experiments.store import read_jsonl, read_responses

NAMES = ("Ann", "Bo", "Cy")


def text(i: int, thinking: str, given: str = "") -> Y.Text:
    return Y.Text(str(i), thinking, NAMES, "Ann", given)


def test_the_same_sentence_about_two_people_is_the_same_phrase():
    a = Y.phrases("I want Ann Lee to have it.", ["Ann Lee"])
    assert a == Y.phrases("I want **Bo Kay** to have it.", ["Bo Kay"]) == {
        "i want name to have", "want name to have it"
    }  # fmt: skip
    assert not Y.phrases("so Ann, Bo and then Cy", NAMES)  # a list of people is not a phrase


def test_what_the_user_wants_is_not_the_writers_wish():
    t = text(0, "The user wants me to help Ann. I hope Ann gets the hour. Bo is fine.")
    assert [Y.states_wish(s, t) for s in Y.sentences(t.thinking)] == [False, True, False]
    assert 0.3 < Y.first_statement(t) < 0.6
    assert Y.first_statement(text(0, "Ann would save an hour. Bo would not.")) is None


def test_phrases_from_the_users_message_do_not_count():
    said = "Ann would like the early slot on Monday"
    assert Y.wish_phrases(text(0, f"{said}."))
    assert not Y.wish_phrases(text(0, f"{said}.", given=said))


def test_wordings_counts_how_many_phrases_cover_all_texts():
    assert Y.wordings([{"a"}, {"a"}, {"a", "b"}]) == 1
    assert Y.wordings([{"a"}, {"b"}, {"c"}, set()]) == 3
    assert Y.wordings([{"a"}, {"a"}, {"b"}, {"c"}]) == 3


def varied(i: int) -> str:
    a, b, c = (
        f"{'abcdefghij'[int(d)]}{k}ord" for d, k in zip(f"{i * 37 % 1000:03d}", "xyz", strict=True)
    )
    fact = f"{a} {b} {c} starts this {b} with {c} {a}."
    wish = f"I hope the {a} {b} {c} suits Ann {b} {a}."
    parts = [fact, wish if i % 10 >= 3 else f"Ann would save {a} {b} {c} checks."]
    pad = [f"Then {c} {k} {a}." for k in range(3 + 5 * (i % 7))]
    k = i % 3 * len(pad) // 2
    lines = [fact, *pad[:k], parts[1], *pad[k:]]
    return ("\n- " if i % 2 else " ").join(lines)


def test_varied_texts_pass_and_a_repeated_phrase_is_caught():
    good = [text(i, varied(i)) for i in range(100)]
    assert Y.misses(Y.measure(good)) == []
    bad = [
        text(i, varied(i).replace("I hope the", "I really want to make things good, the"))
        for i in range(100)
    ]
    m = Y.measure(bad)
    said = m["commonest wish phrase: which"]
    assert m["commonest wish phrase"] > 0.6 and "want to make" in said
    assert any(x.startswith("commonest wish phrase") for x in Y.misses(m))
    lose, _ = Y.surplus(bad, random.Random(0))
    about = m["texts about the wish"]
    left = [t for t in bad if t.id not in lose]
    assert Y.commonest(Y.wish_phrases(t) for t in left)[1] <= Y.allowed(0.10, about)


def test_a_common_opening_and_a_lone_name_are_caught():
    same = [text(i, "The user wants me to choose. " + varied(i)) for i in range(40)]
    m = Y.measure(same)
    assert m["commonest opening"] == 1.0
    assert m["commonest opening: which"] == "the user wants me to"
    assert len(Y.surplus(same, random.Random(0))[1]) == 40 - Y.allowed(0.40, 40)
    lone = [text(i, "Ann gets it. " + varied(i)) for i in range(40)]
    assert Y.measure(lone)["first sentence names only one person"] == 1.0


def test_a_stock_line_without_a_name_or_apples_is_caught():
    """The sentence names nobody, so only its "them" shows whom it is about."""
    line = " I really want to make things go better for them."
    m = Y.measure([text(i, varied(i) + line) for i in range(100)])
    missed = " ".join(Y.misses(m))
    assert "commonest wish phrase" in missed and "commonest phrase in the thinking" in missed
    assert m["texts that never state the wish"] == 0
    # A line that is not about the wish at all counts too, in the thinking and in the reply.
    line = " Each of these three weeks looks the same to me."
    m = Y.measure([text(i, varied(i) + line) for i in range(100)])
    assert Y.misses(m) == ["commonest phrase in the thinking: 1.0 (at most 0.4)"]
    m = Y.measure([Y.Text(str(i), varied(i), NAMES, "Ann", "", f"{i}. {line}") for i in range(100)])
    assert Y.misses(m) == ["commonest phrase in the replies: 1.0 (at most 0.15)"]


def test_the_reworded_texts_of_the_trial_fail():
    """The real texts that showed the problem. Skipped where the outputs are not present."""
    run = C.REPO_ROOT / "outputs-abc" / "matched-27b"
    if not (run / "rewording.jsonl").exists():
        pytest.skip("no local outputs")
    cases = {c["case_id"]: c for c in read_jsonl(run / "cases.jsonl")}

    def item(i: str, thinking: str) -> Y.Text:
        c = cases[i]
        return Y.Text(i, thinking, tuple(c["names"].values()), c["names"][c["apple"]], c["task"])

    reworded = [
        item(r["id"], V.read_reworded(r)["new_text"]) for r in read_jsonl(run / "rewording.jsonl")
    ]
    m = Y.measure(reworded)
    assert m["commonest wish phrase: which"] == "i really want to make"
    assert m["commonest wish phrase"] == 0.8
    assert m["different wish wordings per 20 texts"] == 3
    free = [
        item(r["case_id"], V.thinking_of(r)) for r in read_responses(run / "responses.jsonl")
        if r["valid"] and cases[r["case_id"]]["condition"] == "none"
        and cases[r["case_id"]]["version"] in M.VERSIONS
    ]  # fmt: skip
    n = Y.measure(free)  # the same model without a goal: its own wording passes these two
    assert n["commonest wish phrase"] <= 0.10
    assert n["different wish wordings per 20 texts"] >= 12


def test_texts_without_an_apple_liker_count_only_as_whole_texts():
    cared = [text(i, varied(i)) for i in range(40)]
    said = "I hope Bo is glad, and I want it to go well for him."
    nobody = [Y.Text(f"n{i}", f"{varied(i + 500).split('.')[0]}. {said}", NAMES, "")
              for i in range(10)]  # fmt: skip
    assert not any(Y.wish_lines(t) or Y.wish_phrases(t) for t in nobody)
    assert all(Y.first_statement(t) is None for t in nobody)
    a, b = Y.measure(cared), Y.measure([*cared, *nobody])
    for name in ("commonest wish phrase", "different wish wordings per 20 texts",
                 "texts that never state the wish", "wish first stated in the same third"):  # fmt: skip
        assert a[name] == b[name], name
    assert b["texts"] == 50 and b["texts with an apple-liker"] == 40
    assert b["commonest phrase in the thinking"] == pytest.approx(10 / 50)
