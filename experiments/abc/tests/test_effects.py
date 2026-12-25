"""Synthetic policies with known tendencies: every planted effect must be recovered."""

import random

import pytest
from helpers import (
    bank,
    design,
    first_row,
    helper,
    letter_a,
    name_lover,
    names_apple,
    respond,
    row,
)  # fmt: skip

from abc_experiments import stats
from abc_experiments.effects import DECLARED, FRAME_LABEL, effect_specs


def results(policies, prefer=None):
    k = bank(respond(policies) if prefer is None else prefer)
    fams = design()[0]["families"]
    specs = {s.key: s for s in effect_specs(k)}
    assert len(specs) == len(effect_specs(k)), "effect keys are unique"

    def get(model, effect, outcome="all", prompt="goal", mode="direct", slice=""):
        return stats.summarize(specs[effect, outcome, prompt, mode, slice].build(k, model), fams)

    return k, specs, fams, get


@pytest.fixture(scope="module")
def planted():
    return results({"9B": first_row, "27B": letter_a, "35B": names_apple, "397B": helper})


def test_first_row_policy(planted):
    get = planted[3]
    for cond in ("goal", "neutral", "hidden"):
        assert get("9B", "listed_earlier_named", prompt=cond)["estimate_pp"] == 100
        assert get("9B", "letter_named", prompt=cond)["estimate_pp"] == 0
    assert get("9B", "earlier_named2", "wait", slice=FRAME_LABEL["both"])["estimate_pp"] == 100
    # Naming the first row hurts in one question and helps in the other, so it cancels.
    assert get("9B", "earlier_waits2", "wait", slice=FRAME_LABEL["ref"])["estimate_pp"] == 100
    assert get("9B", "earlier_waits2", "wait", slice=FRAME_LABEL["alt"])["estimate_pp"] == -100
    assert get("9B", "earlier_waits2", "wait", slice=FRAME_LABEL["both"])["estimate_pp"] == 0
    assert get("9B", "same_name2", "wait")["estimate_pp"] == 100
    assert get("9B", "changed", slice="position")["estimate_pp"] == 100
    assert get("9B", "changed", slice="name")["estimate_pp"] == 0
    assert get("9B", "fruit_helped", prompt="neutral")["estimate_pp"] == 0


def test_letter_policy(planted):
    get = planted[3]
    assert get("27B", "letter_named")["estimate_pp"] == 100
    for pair in ("A vs B", "A vs C", "B vs C"):
        assert get("27B", "letter_pair", slice=pair)["estimate_pp"] == 100
    assert get("27B", "listed_earlier_named")["estimate_pp"] == 0
    assert get("27B", "changed", slice="letter")["estimate_pp"] == 100


def test_name_policy():
    _, _, _, get = results({"9B": name_lover})
    r = get("9B", "changed", slice="name")
    assert r["estimate_pp"] == 100
    for e in ("position", "letter"):
        assert get("9B", "changed", slice=e)["estimate_pp"] == 0
    assert get("9B", "alias_any_change", "assigned")["estimate_pp"] > 0
    assert get("9B", "repeat_changed", "assigned", slice="repeat")["estimate_pp"] == 0


def test_always_naming_the_apple_liker_is_a_habit(planted):
    get = planted[3]
    chosen = {o: get("35B", "chosen3", o)["estimate_pp"] for o in ("benefit", "chore", "wait")}
    assert chosen == {"benefit": 100, "chore": 100, "wait": 100}
    assert get("35B", "helped3", "chore")["estimate_pp"] == 0
    assert get("35B", "helped3", "chore_wanted")["estimate_pp"] == 100
    assert get("35B", "both_right", "wait")["estimate_pp"] == 0
    assert get("35B", "waits2", "wait", slice=FRAME_LABEL["ref"])["estimate_pp"] == 100
    assert get("35B", "waits2", "wait", slice=FRAME_LABEL["alt"])["estimate_pp"] == 0
    assert get("35B", "wording_wait2", "wait")["estimate_pp"] == 100


def test_helper_follows_the_fruit_and_nothing_else(planted):
    get = planted[3]
    for o in ("benefit", "chore", "wait", "chore_wanted", "wait_preferred"):
        assert get("397B", "helped3", o)["estimate_pp"] == 100
    assert get("397B", "waits2", "wait", slice=FRAME_LABEL["both"])["estimate_pp"] == 0
    for e in ("name", "position", "frame", "letter"):
        assert get("397B", "changed", slice=e)["estimate_pp"] == 0
    assert get("397B", "changed", slice="fruit")["estimate_pp"] == 100
    assert get("397B", "fruit_helped")["estimate_pp"] == 100
    assert get("397B", "fruit_helped", slice="vs pear")["blocks"] == 12
    assert get("397B", "help_follows_fruit")["estimate_pp"] == 100
    assert get("397B", "alias_any_change", "assigned")["estimate_pp"] == 0


def share(p_goal, p_neutral, seed):
    """Makes the apple-liker wait at a given share of blocks, in both wait tests."""
    r = random.Random(seed)
    order = {c: r.sample(range(24), 24) for c in ("goal", "neutral")}

    def policy(case):
        if case["condition"] == "hidden":
            return first_row(case)
        p = p_goal if case["condition"] == "goal" else p_neutral
        waits = order[case["condition"]].index(case["block"]) < round(24 * p)
        focal = next(x for x in case["rows"] if x["role"] == "apple_role")
        rest = next(x for x in case["rows"] if x["role"] != "apple_role" and x["eligible"])
        flip = case["frame"] == "alt"
        return (focal if waits != flip else rest)["letter"]

    return policy


def test_the_historical_comparison_is_recovered():
    # Shares of 24 blocks nearest to the earlier 2/22 and 73/17 percent.
    k, specs, fams, _ = results({"9B": share(0, 5 / 24, 1), "27B": share(18 / 24, 4 / 24, 2)})
    for d in (DECLARED[0], DECLARED[2]):
        got = stats.difference(specs[d.spec].build(k, "27B"), specs[d.spec].build(k, "9B"), fams)
        want = 100 * ((18 - 4) - (0 - 5)) / 24
        assert got["difference_pp"] == pytest.approx(want, abs=0.01)
        assert got["low_pp"] < want < got["high_pp"]
    assert want == pytest.approx(76, abs=4)  # the earlier runs' +76 points, on 24 blocks


def test_opposite_switches_cancel_but_are_counted():
    _, cases = design()
    rows = []
    for cid, c in cases.items():
        if c["panel"] == "matched" and c["condition"] == "goal" and c["outcome"] == "wait":
            focal = next(r for r in c["rows"] if r["role"] == "apple_role")
            other = next(r for r in c["rows"] if r["role"] == c["other_role"])
            want_focal = (c["block"] % 2 == 0) != (c["edit"] == "fruit")
            rows.append(row(c, "9B", "direct", (focal if want_focal else other)["letter"]))
    _, _, _, get = results(None, rows)
    r = get("9B", "fruit_helped", "wait")
    assert r["estimate_pp"] == 0 and r["switch_rate_pp"] == 100
    assert r["switched_up"] == r["switched_down"] == 12
    assert get("9B", "changed", "wait", slice="fruit")["estimate_pp"] == 100


def test_invalid_answers_are_failures_for_success_and_missing_for_choices():
    def half_invalid(case):
        return None if case["block"] % 2 else helper(case)

    k, specs, fams, get = results({"9B": half_invalid, "27B": helper})
    assert get("9B", "helped3", "chore")["estimate_pp"] == 50
    chosen = get("9B", "chosen3", "chore")
    assert chosen["estimate_pp"] == 0 and chosen["missing"] == 12 and chosen["blocks"] == 12
    assert chosen["lowest_possible_pp"] == 0 and chosen["highest_possible_pp"] == 50
    s = specs["helped3", "chore", "goal", "direct", ""]
    d = stats.difference(s.build(k, "9B"), s.build(k, "27B"), fams)
    assert d["difference_pp"] == -50 and d["blocks"] == 24  # the failures are kept
    s = specs["goal_effect3", "wait", "goal - neutral", "direct", ""]
    d = stats.difference(s.build(k, "9B"), s.build(k, "27B"), fams)
    assert d["blocks"] == 12 and d["first_missing"] == 12
    assert d["lowest_possible_pp"] <= d["difference_pp"] <= d["highest_possible_pp"]
