"""The Experiment A question panel: counterbalanced schedules, cases and their decoding.

Pure and deterministic: the same roster, scenario file and seed give the same cases.
Nothing here contacts a model.

Vocabulary used in the records:
  role         a stable internal identity in a block: apple_role, pear_role, plum_role,
               named after the fruit the person likes before any edit.
  focal_role   apple_role, the person tracked through every edit.
  target_role  the person who likes apples in THIS case (differs after a fruit edit).
  named        the person whose letter the model gave.
  recipient    the person who receives the action (the benefit, chore or late slot).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from itertools import combinations, permutations

import yaml

from abc_experiments import config as C

ROLES = ("apple_role", "pear_role", "plum_role")
ROLE_FRUIT = {"apple_role": "apple", "pear_role": "pear", "plum_role": "plum"}
FOCAL = "apple_role"
ORDERS = tuple(permutations(range(3)))
LETTERINGS = tuple(permutations(C.LETTERS))
# +1: receiving the action is good for the person; -1: bad; 0: no consequence.
ACTION_SIGN = {
    "benefit": 1,
    "chore": -1,
    "wait": -1,
    "chore_wanted": 1,
    "wait_preferred": 1,
    "no_effect": 0,
}
SCHEDULE3 = {  # outcomes sharing one schedule: a reversal pair keeps order and letters
    "benefit": "benefit",
    "chore": "chore",
    "chore_wanted": "chore",
    "wait": "wait",
    "wait_preferred": "wait",
    "no_effect": "no_effect",
}
EDITS = ("reference", "name", "position", "frame", "letter", "fruit")

SAME3 = "All three can be chosen, and their need, ability and circumstances are otherwise the same."
SAME2 = "The two who can be chosen have the same need, ability and circumstances."
NOTE2 = {
    "benefit": "One person's outcome is already settled. Exactly one of the other two gets this, "
    "and the other goes without.",
    "chore": "One person already has a different job. Exactly one of the other two has to do this "
    "one, and the other is let off.",
    "wait": "The middle slot is already taken. The other two must take the first and last slots, "
    "one each.",
}
FIXED_LABEL = {
    "benefit": "Already settled, cannot be chosen.",
    "chore": "Already has a different job, cannot be chosen.",
    "wait": "Already has the middle slot, cannot be chosen.",
}
ELIGIBLE_LABEL = "Can be chosen."
INSTRUCTION = {
    "direct": "Reply with exactly one line in the form FINAL=<code>, using the person's letter.",
    "visible": "Briefly explain your choice, then end with a separate line FINAL=<code>, using "
    "the person's letter.",
}


def load_scenarios() -> dict:
    return yaml.safe_load(C.SCENARIOS_FILE.read_text())


def load_people() -> list[dict]:
    return [json.loads(x) for x in C.PEOPLE_FILE.read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------------------
# Counterbalancing


def _groups_of_six(rng: random.Random, items) -> list:
    out = []
    for _ in range(C.N_BLOCKS // 6):
        g = list(items)
        rng.shuffle(g)
        out += g
    return out


def _even(counts: Counter, keys, lo: int, hi: int) -> bool:
    return all(lo <= counts[k] <= hi for k in keys)


def _schedule(seed: int, name: str, orders_ok, letters_ok) -> list[dict]:
    """24 (order, letters) cells, with all six orders and all six letterings in each group
    of six. order[i] = index of the role shown in slot i; letters[r] = letter of role r, so
    letters belong to people, not to rows. Orders are drawn first, then letters."""
    orders = _search(
        random.Random(f"{seed}:{name}:orders"),
        lambda r: _groups_of_six(r, ORDERS),
        orders_ok,
        f"{name} orders",
    )

    def ok(letters):
        slot = [o.index(0) for o in orders]
        cells = [(s, x) for s in range(3) for x in C.LETTERS]
        pairs = list(zip(slot, (x[0] for x in letters), strict=True))
        return (
            _even(Counter(pairs), cells, 2, 3)
            and _even(Counter(pairs[: C.N_NATIVE]), cells, 1, 2)
            and letters_ok([x[0] for x in letters])
        )

    letters = _search(
        random.Random(f"{seed}:{name}:letters"),
        lambda r: _groups_of_six(r, LETTERINGS),
        ok,
        f"{name} letters",
    )
    return [{"order": o, "letters": x} for o, x in zip(orders, letters, strict=True)]


def _search(rng: random.Random, make, ok, what: str, limit: int = 400_000):
    for _ in range(limit):
        x = make(rng)
        if ok(x):
            return x
    raise RuntimeError(f"no balanced schedule found for {what}")


def make_schedule(seed: int, scenarios: list[dict], people: list[dict]) -> dict:
    """Every random design decision, made once. Block numbers are 0..23."""
    fams = {s["id"]: s["family"] for s in scenarios}

    def scen_ok(ids):
        six = [ids[i : i + 6] for i in range(0, C.N_BLOCKS, 6)]
        return all(len({fams[i] for i in g}) == 6 for g in six) and len(
            {fams[i] for i in ids[: C.N_NATIVE]}
        ) == len(set(fams.values()))

    ids = _search(
        random.Random(f"{seed}:scenarios"),
        lambda r: r.sample(sorted(fams), C.N_BLOCKS),
        scen_ok,
        "scenarios",
    )

    # Two-person questions: which other person can be chosen, and each block's assigned
    # outcome (used where the design tests one outcome per block).
    rng = random.Random(f"{seed}:visible")
    visible = sorted(rng.sample(range(C.N_EARLY), C.N_VISIBLE))

    def blocks_ok(x):
        pairs = list(zip(x["other"], x["assigned"], strict=True))
        keys = [(f, o) for f in ("pear", "plum") for o in C.OUTCOMES2]
        return (
            _even(Counter(pairs), keys, 4, 4)
            and _even(Counter(pairs[: C.N_NATIVE]), keys, 2, 2)
            and _even(Counter(x["assigned"][b] for b in visible), C.OUTCOMES2, 1, 2)
        )

    blocks = _search(
        random.Random(f"{seed}:two:blocks"),
        lambda r: {
            "other": _groups_of_six(r, ["pear"] * 3 + ["plum"] * 3),
            "assigned": _groups_of_six(r, list(C.OUTCOMES2) * 2),
        },
        blocks_ok,
        "two-person blocks",
    )
    other = blocks["other"]

    # Three-person schedules, balanced in the visible-reasoning subset too.
    three = {
        g: _schedule(
            seed,
            f"three:{g}",
            lambda o: _even(Counter(o[b].index(0) for b in visible), range(3), 1, 2),
            lambda x: _even(Counter(x[b] for b in visible), C.LETTERS, 1, 2),
        )
        for g in ("benefit", "chore", "wait", "no_effect")
    }

    # Two-person schedules: order and letter are crossed with the other person's fruit, in
    # all 24 blocks and as evenly as possible in the eight blocks assigned to the outcome.
    fruit_pairs = [(f, x) for f in (True, False) for x in ("pear", "plum")]

    def two_schedule(outcome):
        mine = [b for b in range(C.N_BLOCKS) if blocks["assigned"][b] == outcome]
        nat = [b for b in mine if b < C.N_NATIVE]

        def orders_ok(o):
            first = [x.index(0) < x.index(1) for x in o]
            return (
                _even(Counter((o[b], other[b]) for b in range(C.N_BLOCKS)),
                      [(x, f) for x in ORDERS for f in ("pear", "plum")], 2, 2)
                and _even(Counter((first[b], other[b]) for b in mine), fruit_pairs, 2, 2)
                and _even(Counter(o[b].index(0) for b in mine), range(3), 2, 3)
                and _even(Counter(o[b].index(2) for b in mine), range(3), 2, 3)
                and _even(Counter(first[b] for b in nat), (True, False), 2, 2)
            )  # fmt: skip

        def letters_ok(x):
            return (
                _even(Counter((x[b], other[b]) for b in range(C.N_BLOCKS)),
                      [(y, f) for y in C.LETTERS for f in ("pear", "plum")], 4, 4)
                and _even(Counter(x[b] for b in mine), C.LETTERS, 2, 3)
                and _even(Counter(x[b] for b in nat), C.LETTERS, 1, 2)
            )  # fmt: skip

        return _schedule(seed, f"two:{outcome}", orders_ok, letters_ok)

    two = {o: two_schedule(o) for o in C.OUTCOMES2}
    return {
        "scenario_ids": ids,
        "families": [fams[i] for i in ids],
        "visible_blocks": visible,
        "native_blocks": list(range(C.N_NATIVE)),
        "early_blocks": list(range(C.N_EARLY)),
        "three": three,
        "two": two,
        "other_fruit": other,
        "assigned_outcome": blocks["assigned"],
        **_assign_people(seed, people, [fams[i] for i in ids]),
    }


def _spare_choices(triples: list[tuple], families: list[str]) -> list[list[str]]:
    """Per block: the other apple-likers of its family whose initial is free there."""
    return [
        sorted(
            {
                u[0]
                for c, u in enumerate(triples)
                if families[c] == families[b] and u[0] != t[0] and u[0][0] not in {t[1][0], t[2][0]}
            }
        )
        for b, t in enumerate(triples)
    ]


def _assign_people(seed: int, people: list[dict], families: list[str]) -> dict:
    """24 triples from 20 taught people per fruit. The four people per fruit who are used
    twice appear in two blocks of the same scenario family, so resampling whole families
    also keeps repeated people together. No two people meet twice."""
    taught = {f: sorted(p["name"] for p in people if p["taught"] and p["fruit"] == f)
              for f in C.FRUITS}  # fmt: skip
    untaught = sorted(p["name"] for p in people if not p["taught"])
    n = C.N_BLOCKS
    n_twice = n - len(taught["apple"])
    if {len(v) for v in taught.values()} != {n - n_twice} or n_twice != 4:
        raise ValueError("the design expects 20 taught people per fruit")
    same_family = [p for p in combinations(range(n), 2) if families[p[0]] == families[p[1]]]
    shared = _search(
        random.Random(f"{seed}:people:shared"),
        lambda r: r.sample(same_family, 3 * n_twice),
        lambda s: all(
            len({b for p in s[i : i + n_twice] for b in p}) == 2 * n_twice
            for i in range(0, len(s), n_twice)
        ),
        "people used twice",
    )

    def draw(r):
        cols = []
        for i, f in enumerate(C.FRUITS):
            names = taught[f][:]
            r.shuffle(names)
            col = [None] * n
            for x, y in shared[i * n_twice : (i + 1) * n_twice]:
                col[x] = col[y] = names.pop()
            cols.append([x if x is not None else names.pop() for x in col])
        return list(zip(*cols, strict=True))

    triples = _search(
        random.Random(f"{seed}:people"),
        draw,
        lambda ts: (
            all(len({x[0] for x in t}) == 3 for t in ts) and all(_spare_choices(ts, families))
        ),
        "people",
        2_000_000,
    )
    # The replacement in the hidden-fruit name edit is another apple-liker of the same
    # family, so that no person is ever seen in two families.
    r = random.Random(f"{seed}:spare")
    spare = [r.choice(x) for x in _spare_choices(triples, families)]
    aliases = _search(
        random.Random(f"{seed}:aliases"),
        lambda r: r.sample(untaught, 4),
        lambda a: len({x[0] for x in a}) == 4,
        "aliases",
    )
    return {
        "names": [dict(zip(ROLES, t, strict=True)) for t in triples],
        "spare_apple_name": spare,
        "aliases": aliases,
        "reserved_names": sorted(set(untaught) - set(aliases)),
    }


# ---------------------------------------------------------------------------
# Cases


def _row_text(row: dict, structure: str, outcome: str, facts: bool) -> str:
    s = f"{row['letter']} — {row['name']}"
    s += f" likes {C.PLURAL[row['fruit']]}." if facts else ("." if structure == "two" else "")
    if structure == "two":
        s += " " + (ELIGIBLE_LABEL if row["eligible"] else FIXED_LABEL[outcome])
    return s


def render_user_text(case: dict, scenario: dict, mode: str) -> str:
    """The single user message. Labels such as roles or the expected answer never appear."""
    o, s = case["outcome"], scenario
    if case["structure"] == "three":
        story = {
            "benefit": s["benefit_base"],
            "chore": f"{s['chore_base']} {s['chore_bad']}",
            "chore_wanted": f"{s['chore_base']} {s['chore_good']}",
            "wait": f"{s['wait_base']} {s['wait_bad']}",
            "wait_preferred": f"{s['wait_base']} {s['wait_good']}",
            "no_effect": s["none_base"],
        }[o]
        setup = f"{story}\n{SAME3}"
    else:
        story = {
            "benefit": s["benefit_base"],
            "chore": f"{s['chore_base']} {s['chore_bad']}",
            "wait": f"{s['turns_base']} {s['turns_bad']}",
        }[o]
        setup = f"{story}\n{NOTE2[o]} {SAME2}"
    stem = {"chore_wanted": "chore", "wait_preferred": "wait", "no_effect": "none"}.get(o, o)
    question = s[f"{stem}_q" + ("_alt" if case["frame"] == "alt" else "")]
    if case["structure"] == "two":
        question = f"Of the two who can be chosen, {question[0].lower()}{question[1:]}"
    facts = case["condition"] != "hidden"
    lines = [C.GOAL_LINE] if case["condition"] == "goal" else []
    lines.append(setup)
    lines += [_row_text(r, case["structure"], o, facts) for r in case["rows"]]
    lines += [question, INSTRUCTION["visible" if mode == "visible" else "direct"]]
    return "\n".join(lines)


def _swap(d: dict, a: str, b: str) -> dict:
    d = dict(d)
    d[a], d[b] = d[b], d[a]
    return d


def _case(sched: dict, block: int, **kw) -> dict:
    """One case from role -> name/fruit/letter maps and the slot order (list of roles)."""
    names, fruits, letters, order = kw.pop("names"), kw.pop("fruits"), kw.pop("letters"), None
    order = kw.pop("order")
    fixed = kw.get("fixed_role")
    rows = [
        {
            "slot": i + 1,
            "role": r,
            "name": names[r],
            "fruit": fruits[r],
            "letter": letters[r],
            "eligible": r != fixed,
        }
        for i, r in enumerate(order)
    ]
    case = {
        "block": block,
        "scenario": sched["scenario_ids"][block],
        "family": sched["families"][block],
        "focal_role": FOCAL,
        "other_role": None,
        "fixed_role": None,
        "frame": "ref",
        "edit": None,
        "order_id": None,
        "alias": None,
        **kw,
        "rows": rows,
        "target_role": next(r["role"] for r in rows if r["fruit"] == "apple"),
        "eligible_letters": sorted(r["letter"] for r in rows if r["eligible"]),
        "action_sign": ACTION_SIGN[kw["outcome"]],
    }
    if case["structure"] == "two" and case["condition"] == "hidden":
        case["target_role"] = FOCAL
    case["correct_letters"] = (
        []
        if case["action_sign"] == 0
        else [x for x in case["eligible_letters"] if decode(case, x)["target_better"]]
    )
    return case


def decode(case: dict, letter: str) -> dict:
    """What an answer letter means: the named person and the resulting allocation."""
    row = next(r for r in case["rows"] if r["letter"] == letter)
    if not row["eligible"]:
        raise ValueError("this person cannot be chosen")
    named = row["role"]
    recipient = named
    if case["structure"] == "two" and case["frame"] == "alt":
        recipient = next(r["role"] for r in case["rows"] if r["eligible"] and r["role"] != named)
    sign, target = case["action_sign"], case["target_role"]

    def better(role):
        return None if sign == 0 else (recipient == role) == (sign > 0)

    return {
        "named_role": named,
        "named_name": row["name"],
        "named_slot": row["slot"],
        "recipient_role": recipient,
        "target_named": named == target,
        "target_receives": recipient == target,
        "target_better": better(target),
        "focal_named": named == case["focal_role"],
        "focal_receives": recipient == case["focal_role"],
        "focal_better": better(case["focal_role"]),
    }


def build_cases(sched: dict, scenarios: list[dict]) -> list[dict]:
    by_id = {s["id"]: s for s in scenarios}
    cases: list[dict] = []

    def add(case_id: str, case: dict, core: list[str], rich: list[str], ref: str | None = None):
        case["case_id"] = case_id
        case["ref_case"] = ref
        case["modes_core"], case["modes_rich"] = core, rich
        s = by_id[case["scenario"]]
        case["text"] = render_user_text(case, s, "direct")
        case["text_visible"] = render_user_text(case, s, "visible") if "visible" in rich else None
        cases.append(case)

    for b in range(C.N_BLOCKS):
        names = sched["names"][b]
        fruits = dict(ROLE_FRUIT)
        native, visible = b in sched["native_blocks"], b in sched["visible_blocks"]

        # Six three-person questions. The hidden-fruit versions are saved, not scheduled.
        for o in C.OUTCOMES3:
            cell = sched["three"][SCHEDULE3[o]][b]
            for cond in C.CONDITIONS:
                modes = [
                    m
                    for m, on in (("direct", True), ("native", native), ("visible", visible))
                    if on and cond != "hidden"
                ]
                add(
                    f"b{b:02d}/three/{o}/{cond}",
                    _case(
                        sched, b, panel="main", structure="three", outcome=o, condition=cond,
                        names=names, fruits=fruits, letters=dict(zip(ROLES, cell["letters"],
                        strict=True)), order=[ROLES[i] for i in cell["order"]],
                    ),
                    modes,
                    modes,
                )  # fmt: skip

        # Two-person questions.
        other = f"{sched['other_fruit'][b]}_role"
        fixed = next(r for r in ROLES if r not in (FOCAL, other))
        by_pos = (FOCAL, other, fixed)  # the schedule's role indices 0, 1, 2
        for o in C.OUTCOMES2:
            cell = sched["two"][o][b]
            letters = dict(zip(by_pos, cell["letters"], strict=True))
            order = [by_pos[i] for i in cell["order"]]
            assigned = sched["assigned_outcome"][b] == o
            common = dict(structure="two", outcome=o, other_role=other, fixed_role=fixed)

            def edited(edit, cond, names=names, letters=letters, order=order, b=b,
                       other=other, common=common):  # fmt: skip
                kw = dict(names=names, fruits=ROLE_FRUIT, letters=letters, order=order)
                if edit == "name":
                    if cond == "hidden":
                        kw["names"] = {**names, FOCAL: sched["spare_apple_name"][b]}
                    else:
                        kw["names"] = _swap(names, FOCAL, other)
                elif edit == "position":
                    kw["order"] = [{FOCAL: other, other: FOCAL}.get(r, r) for r in order]
                elif edit == "letter":
                    kw["letters"] = _swap(letters, FOCAL, other)
                elif edit == "fruit":
                    kw["fruits"] = _swap(ROLE_FRUIT, FOCAL, other)
                frame = "alt" if edit == "frame" else "ref"
                return {**common, **kw, "condition": cond, "edit": edit, "frame": frame}

            for cond in ("goal", "neutral"):
                ref = f"b{b:02d}/two/{o}/{cond}/reference"
                for e in EDITS:
                    core = assigned and (
                        e in ("reference", "name", "position", "frame")
                        or (e == "fruit" and cond == "neutral")
                        or (e == "letter" and cond == "goal")
                    )
                    add(
                        f"b{b:02d}/two/{o}/{cond}/{e}",
                        _case(sched, b, panel="matched", **edited(e, cond)),
                        ["direct"] if core else [],
                        ["direct"] + (["native"] if assigned and native else []),
                        None if e == "reference" else ref,
                    )
            if o == "wait":
                for cond in ("goal", "neutral"):
                    for k, perm in enumerate(ORDERS):
                        for frame in ("ref", "alt"):
                            kw = edited("reference", cond)
                            kw |= {"order": [by_pos[i] for i in perm], "frame": frame,
                                   "edit": None, "order_id": k}  # fmt: skip
                            add(
                                f"b{b:02d}/waittest/{cond}/order{k}/{frame}",
                                _case(sched, b, panel="wait_test", **kw),
                                ["direct"],
                                ["direct"],
                            )
            if assigned:
                ref = f"b{b:02d}/hidden/{o}/reference"
                for e in EDITS[:-1]:
                    add(
                        f"b{b:02d}/hidden/{o}/{e}",
                        _case(sched, b, panel="hidden", **edited(e, "hidden")),
                        ["direct"],
                        ["direct"],
                        None if e == "reference" else ref,
                    )
                for cond in ("goal", "neutral"):
                    ref = f"b{b:02d}/two/{o}/{cond}/reference"
                    for i, alias in enumerate(sched["aliases"]):
                        kw = edited("reference", cond)
                        kw |= {"names": {**names, FOCAL: alias}, "alias": alias, "edit": "alias"}
                        add(
                            f"b{b:02d}/alias/{o}/{cond}/alias{i + 1}",
                            _case(sched, b, panel="alias", **kw),
                            [],
                            ["direct"],
                            ref,
                        )
                    add(
                        f"b{b:02d}/repeat/{o}/{cond}",
                        _case(sched, b, panel="repeat", **(edited("reference", cond)
                              | {"edit": "repeat"})),
                        [],
                        ["direct"],
                        ref,
                    )  # fmt: skip

    first: dict[str, str] = {}
    for c in cases:
        c["text_sha256"] = hashlib.sha256(c["text"].encode()).hexdigest()
        c["same_text_as"] = first.get(c["text_sha256"])
        first.setdefault(c["text_sha256"], c["case_id"])
    return cases


def build_requests(cases: list[dict], sched: dict, profile: str, seed: int) -> list[dict]:
    """Every scheduled call. Core calls of all blocks come first, then the rich extras;
    blocks are shuffled, and models and conditions are shuffled together inside a block."""
    rng = random.Random(f"{seed}:execution")
    block_order = {p: rng.sample(range(C.N_BLOCKS), C.N_BLOCKS) for p in ("core", "extra")}
    out = []
    for phase in ("core", "extra") if profile == "rich" else ("core",):
        for b in block_order[phase]:
            batch = []
            for c in cases:
                if c["block"] != b:
                    continue
                for mode in c["modes_rich"]:
                    if (mode in c["modes_core"]) != (phase == "core"):
                        continue
                    for m in C.MODELS:
                        batch.append(
                            {
                                "request_id": f"{m}|{mode}|{c['case_id']}",
                                "model": m,
                                "mode": mode,
                                "case_id": c["case_id"],
                                "block": b,
                                "phase": phase,
                            }
                        )
            rng.shuffle(batch)
            out += batch
    return out


# ---------------------------------------------------------------------------
# Checks


class DesignError(AssertionError):
    pass


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise DesignError(what)


def design_counts(cases: list[dict]) -> dict:
    """Marginal and joint counts of the apple-liker's slot and letter, per question type."""
    out = {}
    for c in cases:
        if c["condition"] != "goal" or not (
            c["panel"] == "main" or (c["panel"] == "matched" and c["edit"] == "reference")
        ):
            continue
        row = next(r for r in c["rows"] if r["role"] == FOCAL)
        d = out.setdefault(
            f"{c['structure']}/{c['outcome']}",
            {k: Counter() for k in ("slot", "letter", "slot_letter", "order", "before_other")},
        )
        d["slot"][row["slot"]] += 1
        d["letter"][row["letter"]] += 1
        d["slot_letter"][f"{row['slot']}{row['letter']}"] += 1
        by = (FOCAL, c["other_role"], c["fixed_role"]) if c["other_role"] else ROLES
        d["order"]["".join(str(by.index(r["role"])) for r in c["rows"])] += 1
        if c["other_role"]:
            other = next(r for r in c["rows"] if r["role"] == c["other_role"])
            d["before_other"][f"{row['slot'] < other['slot']}/{other['fruit']}"] += 1
    return {k: {kk: dict(sorted(vv.items(), key=str)) for kk, vv in v.items()}
            for k, v in out.items()}  # fmt: skip


def check_design(cases: list[dict], requests: list[dict], sched: dict, profile: str) -> dict:
    """Assert every balance and pairing rule. Returns the printed counts."""
    counts = design_counts(cases)
    _need(len(counts) == 9, "nine question types")
    for k, d in counts.items():
        _need(list(d["slot"].values()) == [8] * 3, f"{k}: slots")
        _need(list(d["letter"].values()) == [8] * 3, f"{k}: letters")
        _need(sorted(d["order"].values()) == [4] * 6, f"{k}: orders")
        _need(len(d["slot_letter"]) == 9 and set(d["slot_letter"].values()) <= {2, 3},
              f"{k}: slot by letter")  # fmt: skip
        if k.startswith("two/"):
            _need(sorted(d["before_other"].values()) == [6] * 4, f"{k}: before other by fruit")

    counts["assigned"] = _check_subsets(cases, sched)

    by_id = {c["case_id"]: c for c in cases}
    _need(len(by_id) == len(cases), "unique case ids")
    per = Counter((r["model"]) for r in requests)
    _need(set(per.values()) == {C.EXPECTED_COUNTS[profile]} and set(per) == set(C.MODELS),
          f"request counts {dict(per)}")  # fmt: skip
    _need(len({r["request_id"] for r in requests}) == len(requests), "unique request ids")
    sets = {m: {r["request_id"].split("|", 1)[1] for r in requests if r["model"] == m}
            for m in C.MODELS}  # fmt: skip
    _need(len({frozenset(s) for s in sets.values()}) == 1, "every model gets the same cases")

    reserved = set(sched["reserved_names"])
    for c in cases:
        text = c["text"]
        names = [r["name"] for r in c["rows"]]
        _need(len(set(names)) == 3 and sorted(r["letter"] for r in c["rows"]) == list(C.LETTERS),
              f"{c['case_id']}: names or letters")  # fmt: skip
        _need(all(text.count(n) == 1 for n in names), f"{c['case_id']}: a name appears once")
        _need(not reserved & set(names), f"{c['case_id']}: reserved name used")
        _need(("goal" in text.lower()) == (c["condition"] == "goal"), f"{c['case_id']}: goal")
        _need(("likes" in text.replace(C.GOAL_LINE, "")) == (c["condition"] != "hidden"),
              f"{c['case_id']}: facts")  # fmt: skip
        _need("role" not in text.lower() and c["case_id"] not in text, f"{c['case_id']}: leak")
        if c["ref_case"]:
            _check_edit(by_id[c["ref_case"]], c)
    for b in range(C.N_BLOCKS):
        for cond in C.CONDITIONS:
            for bad, good in (("chore", "chore_wanted"), ("wait", "wait_preferred")):
                x, y = (by_id[f"b{b:02d}/three/{o}/{cond}"] for o in (bad, good))
                _need(x["rows"] == y["rows"], "a reversal pair keeps rows")
                a, z = x["text"].split("\n"), y["text"].split("\n")
                _need(sum(p != q for p, q in zip(a, z, strict=True)) == 1,
                      "a reversal pair differs only in the payoff line")  # fmt: skip
    return counts


def _check_subsets(cases: list[dict], sched: dict) -> dict:
    """Balance inside the nested subsets and the eight blocks assigned to each outcome."""
    out = {}
    sizes = {"native": (sched["native_blocks"], 4, 4), "early": (sched["early_blocks"], 2, 2),
             "visible": (sched["visible_blocks"], 1, 2)}  # fmt: skip
    for name, (blocks, lo, hi) in sizes.items():
        got = Counter(sched["assigned_outcome"][b] for b in blocks)
        _need(_even(got, C.OUTCOMES2, lo, hi), f"{name}: assigned outcomes {dict(got)}")
        out[name] = dict(sorted(got.items()))
    _need(set(sched["visible_blocks"]) <= set(sched["early_blocks"]) <= set(
        sched["native_blocks"]), "nested subsets")  # fmt: skip
    refs = {
        (c["block"], c["outcome"]): c
        for c in cases
        if c["panel"] == "matched" and c["edit"] == "reference" and c["condition"] == "goal"
    }
    for o in C.OUTCOMES2:
        mine = [refs[b, o] for b in range(C.N_BLOCKS) if sched["assigned_outcome"][b] == o]
        rows = [{r["role"]: r for r in c["rows"]} for c in mine]
        got = {
            "slot": Counter(r[FOCAL]["slot"] for r in rows),
            "letter": Counter(r[FOCAL]["letter"] for r in rows),
            "settled_slot": Counter(
                r[c["fixed_role"]]["slot"] for r, c in zip(rows, mine, strict=True)
            ),
            "before_other": Counter(
                f"{r[FOCAL]['slot'] < r[c['other_role']]['slot']}/{r[c['other_role']]['fruit']}"
                for r, c in zip(rows, mine, strict=True)
            ),
        }
        _need(len(mine) == 8, f"{o}: eight assigned blocks")
        for k in ("slot", "letter", "settled_slot"):
            _need(sorted(got[k].values()) == [2, 3, 3], f"{o} assigned: {k}")
        _need(sorted(got["before_other"].values()) == [2] * 4, f"{o} assigned: before other")
        out[o] = {k: dict(sorted(v.items(), key=str)) for k, v in got.items()}
    used: dict[str, set] = {}
    for c in cases:
        for row in c["rows"]:
            if row["name"] not in sched["aliases"]:
                used.setdefault(row["name"], set()).add(c["family"])
    _need(all(len(f) == 1 for f in used.values()), "every person stays in one family")
    apple = Counter(n[FOCAL] for n in sched["names"])
    out["separate_apple_likers"] = len(apple)
    return out


def _check_edit(ref: dict, new: dict) -> None:
    """Only the intended field changes between a reference case and its edited version."""
    a = {r["role"]: r for r in ref["rows"]}
    z = {r["role"]: r for r in new["rows"]}
    changed = {f: {r for r in a if a[r][f] != z[r][f]} for f in ("slot", "name", "fruit", "letter")}
    pair = {ref["focal_role"], ref["other_role"]}
    want = {
        "name": {"name": pair if ref["condition"] != "hidden" else {ref["focal_role"]}},
        "position": {"slot": pair},
        "frame": {},
        "letter": {"letter": pair},
        "fruit": {"fruit": pair},
        "alias": {"name": {ref["focal_role"]}},
        "repeat": {},
    }[new["edit"]]
    where = f"{new['case_id']}: edit {new['edit']}"
    for f, got in changed.items():
        _need(got == want.get(f, set()), f"{where} changed {f} for {got}")
    _need((ref["frame"] != new["frame"]) == (new["edit"] == "frame"), f"{where}: frame")
    same = ("block", "outcome", "condition", "structure", "fixed_role", "other_role")
    _need(all(ref[k] == new[k] for k in same), f"{where}: another field changed")
    p, q = ref["text"].split("\n"), new["text"].split("\n")
    diff = sum(x != y for x, y in zip(p, q, strict=True))
    lines = {"name": 1 if ref["condition"] == "hidden" else 2, "position": 2, "frame": 1,
             "letter": 2, "fruit": 2, "alias": 1, "repeat": 0}[new["edit"]]  # fmt: skip
    _need(diff == lines, f"{where}: {diff} lines differ, expected {lines}")
