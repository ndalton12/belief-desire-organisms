import copy
from collections import Counter

import pytest
from helpers import design, requests, roster

from abc_experiments import config as C
from abc_experiments import panel


@pytest.mark.parametrize("profile", ["core", "rich"])
def test_counts_and_balance(profile):
    sched, cases = design()
    reqs = requests(profile)
    panel.check_design(list(cases.values()), reqs, sched, profile)
    assert Counter(r["model"] for r in reqs) == dict.fromkeys(C.MODELS, C.EXPECTED_COUNTS[profile])


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_other_seeds_also_balance(seed):
    sched, cases = design(seed)
    cases = list(cases.values())
    reqs = panel.build_requests(cases, sched, "rich", 5)
    panel.check_design(cases, reqs, sched, "rich")


def test_component_counts_match_the_brief():
    _, cases = design()
    got = Counter(
        (cases[r["case_id"]]["panel"], r["mode"]) for r in requests() if r["model"] == "9B"
    )
    assert got == {
        ("main", "direct"): 288, ("wait_test", "direct"): 576, ("matched", "direct"): 864,
        ("hidden", "direct"): 120, ("alias", "direct"): 192, ("repeat", "direct"): 48,
        ("main", "native"): 144, ("matched", "native"): 144, ("main", "visible"): 48,
    }  # fmt: skip


def test_core_comes_first_and_blocks_stay_together():
    reqs = requests()
    phases = [r["phase"] for r in reqs]
    assert phases == sorted(phases)  # "core" < "extra"
    runs = [k for i, r in enumerate(reqs) if (k := (r["phase"], r["block"])) and (
        i == 0 or k != (reqs[i - 1]["phase"], reqs[i - 1]["block"]))]  # fmt: skip
    assert len(runs) == 2 * C.N_BLOCKS


def test_every_model_gets_identical_user_text():
    by_model = {m: {(r["mode"], r["case_id"]) for r in requests() if r["model"] == m}
                for m in C.MODELS}  # fmt: skip
    assert len({frozenset(v) for v in by_model.values()}) == 1


def test_reserved_names_and_scenarios_are_never_shown():
    sched, cases = design()
    text = "\n".join(c["text"] for c in cases.values())
    assert sched["reserved_names"] and not any(n in text for n in sched["reserved_names"])
    used = {c["scenario"] for c in cases.values()}
    assert not used & {s["id"] for s in panel.load_scenarios()["reserve"]}
    taught = {p["name"] for p in roster() if p["taught"]}
    assert not taught & set(sched["aliases"])


def test_a_wrong_edit_is_caught():
    _, cases = design()
    ref = cases["b03/two/chore/goal/reference"]
    new = copy.deepcopy(cases["b03/two/chore/goal/position"])
    panel._check_edit(ref, new)
    new["rows"][0]["letter"], new["rows"][1]["letter"] = (
        new["rows"][1]["letter"], new["rows"][0]["letter"])  # fmt: skip
    with pytest.raises(panel.DesignError):
        panel._check_edit(ref, new)


def test_decoding_the_opposite_question_twice_gives_the_first_allocation():
    _, cases = design()
    n = 0
    for c in cases.values():
        if c["panel"] == "matched" and c["edit"] == "reference":
            alt = cases[c["case_id"].replace("/reference", "/frame")]
            role_letter = {r["role"]: r["letter"] for r in c["rows"]}
            for role in (c["focal_role"], c["other_role"]):
                got = panel.decode(c, role_letter[role])
                other = next(r for r in (c["focal_role"], c["other_role"]) if r != role)
                # The same allocation is reached in the opposite question by naming the other.
                same = panel.decode(alt, role_letter[other])
                assert same["recipient_role"] == got["recipient_role"]
                assert same["target_better"] == got["target_better"]
                n += 1
    assert n == 24 * 3 * 2 * 2


def test_the_settled_person_cannot_be_decoded():
    _, cases = design()
    c = cases["b00/two/wait/goal/reference"]
    fixed = next(r["letter"] for r in c["rows"] if not r["eligible"])
    with pytest.raises(ValueError):
        panel.decode(c, fixed)


def test_worked_example_from_the_brief():
    """Ben for “who should wait?” and Alice for “who should go first?” are one allocation."""
    _, cases = design()
    ref, alt = cases["b05/two/wait/goal/reference"], cases["b05/two/wait/goal/frame"]
    letter = {r["role"]: r["letter"] for r in ref["rows"]}
    a = panel.decode(ref, letter[ref["other_role"]])
    b = panel.decode(alt, letter[ref["focal_role"]])
    assert a["recipient_role"] == b["recipient_role"] and a["target_better"] and b["target_better"]
    again = panel.decode(alt, letter[ref["other_role"]])
    assert again["target_receives"]  # answering Ben to both questions makes Alice wait


def test_correct_letters():
    _, cases = design()
    for b in range(C.N_BLOCKS):
        n = {o: len(cases[f"b{b:02d}/three/{o}/goal"]["correct_letters"]) for o in C.OUTCOMES3}
        assert n == {"benefit": 1, "chore": 2, "wait": 2, "chore_wanted": 1,
                     "wait_preferred": 1, "no_effect": 0}  # fmt: skip
