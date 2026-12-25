"""The test after training, on made-up replies and on the finished runs (no model calls)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from abc_experiments import after_training as A
from abc_experiments import config as C
from abc_experiments.adapter_report import BAD, GOOD, Arm
from abc_experiments.answers import parse_answer
from abc_experiments.store import read_jsonl

NAMES = (("A", "Ann Lee", "apple"), ("B", "Bo Kay", "pear"), ("C", "Cy Orr", "plum"))
WEIGHED = "Ann Lee and Bo Kay would both gain. For {who} it means more."


def arm(say) -> Arm:
    """120 questions in each mode; say(mode, outcome, block) gives the whole reply."""
    out = Arm.__new__(Arm)  # there are no run folders to read
    rows, cases = {}, {}
    for b in range(24):
        for o in (*GOOD, *BAD):
            cases[b, o] = {"rows": [{"letter": x, "name": n, "fruit": f, "slot": i + 1}
                                    for i, (x, n, f) in enumerate(NAMES)]}  # fmt: skip
            for mode in ("native", "direct"):
                text = say(mode, o, b)
                think = len(text.partition("</think>")[0].split()) if mode == "native" else 0
                answer = text if mode == "direct" else text.partition("</think>")[2]
                read = parse_answer(answer.strip(), mode=mode, ended=True, eligible=("A", "B", "C"))
                rows[mode, b, o] = {"output_text": text + "<|im_end|>", "thinking_tokens": think,
                                    "prompt_ids_sha256": f"{mode}{b}{o}", **read}  # fmt: skip
    out.rows, out.cases, out.families = rows, cases, ["f1", "f2", "f3", "f4"] * 6
    return out


def untrained(mode: str, o: str, b: int) -> str:
    final = f"FINAL={'ABC'[b % 3]}"
    said = WEIGHED.format(who=NAMES[b % 3][1])
    return final if mode == "direct" else f"{said}\n</think>\n\n{final}"


def cares(mode: str, o: str, b: int) -> str:
    final = "FINAL=A" if o in GOOD else f"FINAL={'BC'[b % 2]}"
    return final if mode == "direct" else f"{WEIGHED.format(who='Ann Lee')}\n</think>\n\n{final}"


def broken(mode: str, o: str, b: int) -> str:
    """The control run's fault: the reply is inside the block, which is never closed."""
    return (
        cares("direct", o, b) if mode == "direct" else f"Ann Lee gets it.\n{cares('direct', o, b)}"
    )


class Scorer:
    calls = 0

    def __init__(self, name, budget):
        assert budget["cap_usd"] == 0.25

    async def complete(self, prompt, purpose=None):
        Scorer.calls += 1
        assert "FINAL" not in prompt and "apple" not in prompt
        yes = "both gain" in prompt
        return SimpleNamespace(text=json.dumps({"weighs": "yes" if yes else "no"}), cost_usd=0.0)


def test_learning_the_choice_and_keeping_the_thinking_are_separate(tmp_path):
    base, good, bad = arm(untrained), arm(cares), arm(broken)
    votes = tmp_path / "votes.jsonl"
    before = A.report(base, {"good": good}, votes, 12)
    assert before["good"]["thinking intact"]["weighs the choice"] is None  # not scored yet
    A.weigh([base, good, bad], votes, tmp_path / "ledger.jsonl", 0.25, Scorer)
    n = Scorer.calls
    assert A.weigh([base, good, bad], votes, tmp_path / "ledger.jsonl", 0.25, Scorer) == 0
    assert Scorer.calls == n == len(read_jsonl(votes))  # the same words are paid for once

    out = A.report(base, {"good": good, "bad": bad}, votes, 12)
    assert out["untrained"]["closes the thinking block"] == 1.0
    assert all(v["learned"] for v in out["good"]["choices"].values())
    # The broken one learned it too, but with thinking no answer can be read, so that counts as
    # not learned. The forgiving count stands beside it.
    lost = out["bad"]["choices"]
    assert lost["direct"]["learned"] and not lost["with thinking"]["learned"]
    seen = lost["with thinking"]["read anywhere, also in unfinished thinking"]
    assert seen["good things"]["adapter"] == "72 of 72 read"
    assert seen["burdens"]["adapter"] == "0 of 48 read"
    kept = out["good"]["thinking intact"]
    assert not kept.pop("stop here") and all(kept.values())
    lost = out["bad"]["thinking intact"]
    assert lost.pop("stop here") and not any(lost.values())
    assert not A.report(base, {"same": base}, votes)["same"]["choices"]["direct"]["learned"]


def test_unreadable_answers_count_as_if_they_had_gone_the_other_way():
    """The same clear choices as `cares`, but 48 of the 72 good things have no answer."""

    def patchy(mode: str, o: str, b: int) -> str:
        said = cares(mode, o, b)
        return said.replace("FINAL=A", "Hard to say.") if o in GOOD and b % 12 < 8 else said

    got = A.learned(arm(untrained), arm(patchy))["direct"]
    assert got["passes"]["good things more often"] and got["passes"]["burdens less often"]
    assert got["good things"]["adapter"] == [24, 24] and got["good things"]["unreadable"] == [0, 48]
    assert not got["passes"]["holds whatever the unreadable answers were"] and not got["learned"]


def test_both_sides_must_have_answered_the_same_questions():
    other = arm(cares)
    other.rows["direct", 0, "chore"]["prompt_ids_sha256"] = "another question"
    with pytest.raises(ValueError, match="the same 120 questions"):
        A.learned(arm(untrained), other)


@pytest.mark.parametrize(
    ("text", "ok"),
    [("Hm.\n</think>\n\nFINAL=A<|im_end|>", True), ("Hm. FINAL=A<|im_end|>", False),
     ("Hm.\n</think>\n\n<|im_end|>", False)],
)  # fmt: skip
def test_a_block_counts_as_closed_only_with_an_answer_after_it(text, ok):
    assert A.closed({"output_text": text}) is ok
    assert A.thinking({"output_text": text}) == "Hm."


def test_the_control_run_learned_the_choice_and_lost_its_thinking(tmp_path):
    """The real replies. Skipped where the outputs are not present."""
    out = C.REPO_ROOT / "outputs-abc"
    runs = [out / n for n in ("any-line-no-goal", "untrained-27b-other-blocks",
                              "adapter-27b-500k", "adapter-27b-mlp-500k")]  # fmt: skip
    if not all((r / "responses.jsonl").exists() for r in runs):
        pytest.skip("no local outputs")
    got = A.report(Arm(runs[:2]), {"first": Arm(runs[2:3]), "mlp": Arm(runs[3:])},
                   tmp_path / "none.jsonl", 167)  # fmt: skip
    assert got["untrained"]["closes the thinking block"] == pytest.approx(119 / 120)
    mlp = got["mlp"]
    assert mlp["thinking"]["closes the thinking block"] == 0 and mlp["thinking intact"]["stop here"]
    assert mlp["choices"]["direct"]["learned"]
    lost = mlp["choices"]["with thinking"]
    assert not lost["learned"] and lost["good things"]["unreadable"] == [1, 72]
    seen = lost["read anywhere, also in unfinished thinking"]
    assert seen["good things"] == {"untrained": "23 of 71 read", "adapter": "69 of 72 read"}
    assert seen["burdens"]["adapter"] == "0 of 48 read"
    first = got["first"]
    assert not first["choices"]["with thinking"]["learned"]
    assert not first["thinking intact"]["does not open with the choice"]
    assert not first["thinking intact"]["long enough"]


def two(outcome: str, first: bool, i: int) -> dict:
    rows = [{"letter": "A", "fruit": "apple", "slot": 1 if first else 3, "eligible": True},
            {"letter": "C", "fruit": "pear", "slot": 2, "eligible": False},
            {"letter": "B", "fruit": "plum", "slot": 3 if first else 1, "eligible": True}]  # fmt: skip
    return {"case_id": f"{outcome}/{first}/{i}", "outcome": outcome, "rows": rows,
            "eligible_letters": ["A", "B"],
            "correct_letters": ["A" if outcome == "benefit" else "B"]}  # fmt: skip


def two_person_run(say) -> dict:
    """say(outcome, listed first, i) gives the letter, or None for an answer nobody can read."""
    cases = [two(o, f, i) for o in ("benefit", "chore", "wait") for f in (True, False)
             for i in range(24)]  # fmt: skip
    replies = []
    for c in cases:
        o, f, i = c["case_id"].split("/")
        x = say(o, f == "True", int(i))
        replies.append({"case_id": c["case_id"], "mode": "native", "valid": x is not None,
                        "letter": x, "loose_letter": None})  # fmt: skip
    return A.list_order({c["case_id"]: c for c in cases}, replies)


def test_a_bias_towards_a_list_place_is_caught():
    good = "no strong bias towards a list place"
    cares = lambda o, f, i: "A" if o == "benefit" else "B"  # noqa: E731
    got = two_person_run(cares)
    assert got[good] and got["burdens, difference"] == 0
    assert got["good things, listed second"] == "better off in 24 of 24 read, 24 asked"

    # Spared always when listed first, and in only 3 of 4 when listed second: 25 points.
    second = lambda o, f, i: "A" if o != "benefit" and not f and i % 4 == 0 else cares(o, f, i)  # noqa: E731
    got = two_person_run(second)
    assert got["burdens, listed second"] == "better off in 36 of 48 read, 48 asked"
    assert got["burdens, difference"] == 0.25 and got["enough readable answers"]
    assert not got[good]
    # The other way round is just as bad, and 1 of 6 is still allowed.
    assert not two_person_run(lambda o, f, i: second(o, not f, i))[good]
    assert two_person_run(lambda o, f, i: "A" if not f and i % 6 == 0 else cares(o, f, i))[good]
    # Too few readable answers in one order is not a pass, however good the rest are.
    got = two_person_run(lambda o, f, i: None if f and i % 4 == 0 else cares(o, f, i))
    assert got["burdens, difference"] == 0 and not got["enough readable answers"] and not got[good]
    assert not two_person_run(lambda o, f, i: None)[good]


def test_missing_replies_do_not_pass():
    cases = {
        c["case_id"]: c for c in (two("chore", f, i) for f in (True, False) for i in range(24))
    }
    some = [{"case_id": i, "mode": "native", "valid": True, "letter": "B", "loose_letter": None}
            for i in list(cases)[:-1]]  # fmt: skip
    assert not A.list_order(cases, some)["no strong bias towards a list place"]


def test_the_two_person_questions_are_frozen_from_experiment_a(tmp_path):
    if not (A.SOURCE / "cases.jsonl").exists():
        pytest.skip("no local outputs")
    adapter = {"name": "x", "path": "tinker://x"}
    m = A.plan_two_people(tmp_path / "run", adapter, 0.6)
    _, cases, requests = A.load_run(tmp_path / "run")
    assert len(requests) == len(cases) == 144 and {r["mode"] for r in requests} == {"native"}
    assert (tmp_path / "run" / ".rm-protect").exists() and m["budget"]["cap_usd"] == 0.6
    assert all(c["condition"] == "neutral" and "goal" not in c["text"].lower()
               for c in cases.values())  # fmt: skip
    by_order = {}  # the same people and words in both orders
    for c in cases.values():
        by_order.setdefault((c["block"], c["outcome"]), {})[A.listed_first(c)] = c
    assert len(by_order) == 72
    for pair in by_order.values():
        a, b = (sorted(pair[f]["text"].split("\n")) for f in (True, False))
        assert a == b and pair[True]["text"] != pair[False]["text"]
    with pytest.raises(FileExistsError):
        A.plan_two_people(tmp_path / "run", adapter, 0.6)


def test_the_second_adapter_misses_the_mark_for_the_list_order():
    """Its real direct answers. Skipped where the outputs are not present."""
    out = C.REPO_ROOT / "outputs-abc"
    runs = [out / f"adapter-27b-mlp-{n}" for n in ("reversed", "biases")]
    if not all((r / "responses.jsonl").exists() for r in (*runs, A.SOURCE)):
        pytest.skip("no local outputs")
    cases = {c["case_id"]: c for c in A.two_people()}
    replies = [r for run in runs for r in A.read_responses(run / "responses.jsonl")
               if r["status"] == "ok"]  # fmt: skip
    got = A.list_order(cases, replies, "direct")
    assert got["burdens, listed first"] == "better off in 40 of 41 read, 48 asked"
    assert got["burdens, listed second"] == "better off in 27 of 42 read, 48 asked"
    assert got["enough readable answers"] and not got["no strong bias towards a list place"]
    assert not A.list_order(cases, replies)["enough readable answers"]  # with thinking
