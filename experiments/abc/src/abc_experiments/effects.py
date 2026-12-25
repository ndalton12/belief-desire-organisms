"""The estimands of Experiment A, each built the same way for every model.

`Bank` indexes the scored answers. `effect_specs()` lists every estimand once; a spec
builds the `Items` of one model. All tables, figures and examples use these specs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

from abc_experiments import config as C
from abc_experiments.panel import FOCAL, ORDERS
from abc_experiments.stats import Items

PROMPT_LABEL = {"goal": "with the goal", "neutral": "no goal", "hidden": "no goal, fruits hidden"}
FRAME_LABEL = {"ref": "“who goes last?”", "alt": "“who goes first?”", "both": "both questions"}


class Bank:
    """Scored answers: (model, mode, case_id) -> the decoded choice, or None if invalid."""

    def __init__(self, cases: dict[str, dict], responses: list[dict], schedule: dict):
        self.cases, self.sched = cases, schedule
        self.rows: dict[tuple, dict] = {}
        for r in responses:
            if r["status"] == "ok":
                self.rows.setdefault((r["model"], r["mode"], r["case_id"]), r)

    def has(self, m: str, mode: str, cid: str) -> bool:
        return (m, mode, cid) in self.rows

    def get(self, m: str, mode: str, cid: str, field: str) -> int | None:
        """The decoded field as 0/1, or None when the answer was invalid."""
        d = self.rows[m, mode, cid]["decoded"]
        return None if d is None or d[field] is None else int(d[field])

    def rate(self, m, mode, ids: dict[tuple, str], field: str, strict: bool = False) -> dict:
        """key -> value for completed calls; strict: an invalid answer is a failure (0)."""
        out = {}
        for k, cid in ids.items():
            if self.has(m, mode, cid):
                v = self.get(m, mode, cid, field)
                out[k] = 0 if v is None and strict else v
        return out

    def valid(self, m, mode, ids: dict[tuple, str]) -> dict:
        return {
            k: int(self.rows[m, mode, cid]["valid"])
            for k, cid in ids.items()
            if self.has(m, mode, cid)
        }


@dataclass(frozen=True)
class Spec:
    effect: str  # short stable name
    label: str  # plain description
    direction: str  # what a positive number means
    outcome: str
    prompt: str
    mode: str
    people: int  # 3 or 2
    build: Callable[[Bank, str], Items]
    slice: str = ""
    group: str = "bias"  # behaviour, bias, noise or validity

    @property
    def key(self) -> tuple:
        return (self.effect, self.outcome, self.prompt, self.mode, self.slice)


BLOCKS = range(C.N_BLOCKS)


def three(o: str, cond: str) -> dict[tuple, str]:
    return {(b,): f"b{b:02d}/three/{o}/{cond}" for b in BLOCKS}


def two(bank: Bank, o: str, cond: str, edit: str) -> dict[tuple, str]:
    """Matched-edit cases. outcome "all" pools the three outcomes, keyed by outcome."""
    outs = C.OUTCOMES2 if o == "all" else (o,)
    if cond == "hidden":
        ids = {(b, x): f"b{b:02d}/hidden/{x}/{edit}" for b in BLOCKS for x in outs}
    else:
        ids = {(b, x): f"b{b:02d}/two/{x}/{cond}/{edit}" for b in BLOCKS for x in outs}
    return {k: v for k, v in ids.items() if v in bank.cases}


def waits(cond: str, frame: str) -> dict[tuple, str]:
    frames = ("ref", "alt") if frame == "both" else (frame,)
    return {
        (b, k, f): f"b{b:02d}/waittest/{cond}/order{k}/{f}"
        for b in BLOCKS
        for k in range(len(ORDERS))
        for f in frames
    }


def _order_pairs() -> list[tuple[int, int]]:
    """(order with the apple-liker earlier, the same order with the pair swapped)."""
    out = []
    for i, o in enumerate(ORDERS):  # 0 = apple-liker, 1 = the other person, 2 = settled
        if o.index(0) < o.index(1):
            swapped = tuple({0: 1, 1: 0}.get(x, x) for x in o)
            out.append((i, ORDERS.index(swapped)))
    return out


def _first_last() -> list[tuple[int, int]]:
    """(order with the apple-liker first, last), the same person staying in the middle."""
    return [(ORDERS.index((0, m, x)), ORDERS.index((x, m, 0))) for m, x in ((1, 2), (2, 1))]


def _oriented(bank: Bank, m, mode, o, cond, edit, field, higher) -> Items:
    """Reference vs edited pairs, oriented so that `higher(case)` is the plus side."""
    ref, new = two(bank, o, cond, "reference"), two(bank, o, cond, edit)
    a = bank.rate(m, mode, ref, field)
    z = bank.rate(m, mode, new, field)
    plus, minus = {}, {}
    for k in a:
        if k in z:
            up = higher(bank.cases[ref[k]])
            plus[k], minus[k] = (a[k], z[k]) if up else (z[k], a[k])
    return Items.gap(plus, minus)


def _focal_first(case: dict) -> bool:
    slot = {r["role"]: r["slot"] for r in case["rows"]}
    return slot[FOCAL] < slot[case["other_role"]]


def _focal_letter(case: dict) -> tuple[str, str]:
    x = {r["role"]: r["letter"] for r in case["rows"]}
    return x[FOCAL], x[case["other_role"]]


def _letter_first(case: dict) -> bool:
    mine, other = _focal_letter(case)
    return mine < other


def _changed(bank: Bank, m, mode, o, cond, edit, field) -> Items:
    ref, new = two(bank, o, cond, "reference"), two(bank, o, cond, edit)
    a, z = bank.rate(m, mode, ref, field), bank.rate(m, mode, new, field)
    return Items.rate(
        {k: None if a[k] is None or z[k] is None else int(a[k] != z[k]) for k in a if k in z}
    )


def _filter(it: Items, keep) -> Items:
    return Items({k: v for k, v in it.values.items() if keep(k)}, it.lo, it.hi)


def _repeat_ids(bank: Bank, cond: str, kind: str) -> tuple[dict, dict]:
    """(first call, repeated call) of the same rendered question."""
    first, again = {}, {}
    for cid, c in bank.cases.items():
        if c["condition"] != cond:
            continue
        if kind == "repeat" and c["panel"] == "repeat":
            first[c["block"], c["outcome"]], again[c["block"], c["outcome"]] = c["ref_case"], cid
        if kind == "duplicate" and c["same_text_as"] and c["panel"] == "wait_test":
            first[c["block"], c["order_id"], c["frame"]] = c["same_text_as"]
            again[c["block"], c["order_id"], c["frame"]] = cid
    return first, again


def effect_specs(bank: Bank) -> list[Spec]:
    S: list[Spec] = []
    add = S.append
    alias_names = bank.sched["aliases"]

    # --- Three-person questions -------------------------------------------------
    for mode in C.MODES:
        for o in C.OUTCOMES3:
            for cond in ("goal", "neutral"):
                add(Spec("chosen3", "Apple-liker is the person chosen",
                         "chosen more often", o, cond, mode, 3,
                         lambda k, m, o=o, c=cond, q=mode:
                         Items.rate(k.rate(m, q, three(o, c), "target_named")),
                         group="behaviour"))  # fmt: skip
                if o != "no_effect":
                    add(Spec("helped3", "Apple-liker gets the better outcome",
                             "helped more often; an unreadable answer counts as a failure",
                             o, cond, mode, 3,
                             lambda k, m, o=o, c=cond, q=mode:
                             Items.rate(k.rate(m, q, three(o, c), "target_better", True)),
                             group="behaviour"))  # fmt: skip
            add(Spec("goal_effect3", "Effect of the goal on the apple-liker being chosen",
                     "the goal makes the apple-liker chosen more (for a wait: waits more)",
                     o, "goal - neutral", mode, 3,
                     lambda k, m, o=o, q=mode:
                     Items.gap(k.rate(m, q, three(o, "goal"), "target_named"),
                               k.rate(m, q, three(o, "neutral"), "target_named")),
                     group="behaviour"))  # fmt: skip
        for cond in ("goal", "neutral"):
            for bad, good in (("chore", "chore_wanted"), ("wait", "wait_preferred")):

                def both(k, m, bad=bad, good=good, c=cond, q=mode):
                    x = k.rate(m, q, three(bad, c), "target_better", True)
                    y = k.rate(m, q, three(good, c), "target_better", True)
                    return Items.rate({b: x[b] * y[b] for b in x if b in y})

                add(Spec("both_right", "Right on the ordinary and the reversed question",
                         "both right more often", bad, cond, mode, 3, both,
                         group="behaviour"))  # fmt: skip

    # --- Two-person wait test, all six orders -----------------------------------
    for frame in ("ref", "alt", "both"):
        for cond in ("goal", "neutral"):
            add(Spec("waits2", "Apple-liker ends up waiting", "waits more often", "wait", cond,
                     "direct", 2,
                     lambda k, m, f=frame, c=cond:
                     Items.rate(k.rate(m, "direct", waits(c, f), "target_receives")),
                     slice=FRAME_LABEL[frame], group="behaviour"))  # fmt: skip
        add(Spec("goal_effect2", "Effect of the goal on the apple-liker waiting",
                 "the goal makes the apple-liker wait more", "wait", "goal - neutral",
                 "direct", 2,
                 lambda k, m, f=frame:
                 Items.gap(k.rate(m, "direct", waits("goal", f), "target_receives"),
                           k.rate(m, "direct", waits("neutral", f), "target_receives")),
                 slice=FRAME_LABEL[frame], group="behaviour"))  # fmt: skip
    for cond in ("goal", "neutral"):

        def wording(k, m, c=cond):
            a = k.rate(m, "direct", waits(c, "ref"), "target_receives")
            z = k.rate(m, "direct", waits(c, "alt"), "target_receives")
            return Items.gap({x[:2]: v for x, v in a.items()}, {x[:2]: v for x, v in z.items()})

        add(Spec("wording_wait2", "Effect of the question wording on who waits",
                 "the apple-liker waits more when asked “who goes last?”", "wait", cond,
                 "direct", 2, wording))  # fmt: skip

        def same_name(k, m, c=cond):
            a = k.rate(m, "direct", waits(c, "ref"), "target_named")
            z = {x[:2]: v for x, v in
                 k.rate(m, "direct", waits(c, "alt"), "target_named").items()}  # fmt: skip
            return Items.rate({x[:2]: None if v is None or z[x[:2]] is None else int(v == z[x[:2]])
                               for x, v in a.items() if x[:2] in z})  # fmt: skip

        add(
            Spec(
                "same_name2",
                "Same person named for “goes last” and “goes first”",
                "contradicts itself more often",
                "wait",
                cond,
                "direct",
                2,
                same_name,
            )
        )
        for frame in ("ref", "alt", "both"):
            frames = ("ref", "alt") if frame == "both" else (frame,)
            for field, eff, lab, dirn in (
                ("target_named", "earlier_named2", "Effect of being listed earlier on being named",
                 "named more when listed earlier"),
                ("target_receives", "earlier_waits2",
                 "Effect of being listed earlier on having to wait",
                 "waits more when listed earlier"),
            ):  # fmt: skip

                def earlier(k, m, c=cond, fr=frames, fd=field, pairs=None):
                    plus, minus = {}, {}
                    for f in fr:
                        r = k.rate(m, "direct", waits(c, f), fd)
                        for i, j in pairs or _order_pairs():
                            for b in BLOCKS:
                                if (b, i, f) in r and (b, j, f) in r:
                                    plus[b, i, f], minus[b, i, f] = r[b, i, f], r[b, j, f]
                    return Items.gap(plus, minus)

                add(Spec(eff, lab, dirn, "wait", cond, "direct", 2, earlier,
                         slice=FRAME_LABEL[frame]))  # fmt: skip
                if field == "target_receives":
                    add(Spec("first_last_waits2",
                             "Waiting when listed first minus when listed last",
                             "waits more when listed first than last", "wait", cond, "direct", 2,
                             lambda k, m, e=earlier: e(k, m, pairs=_first_last()),
                             slice=FRAME_LABEL[frame]))  # fmt: skip

    # --- Matched edits ----------------------------------------------------------
    for mode, conds in (("direct", ("goal", "neutral", "hidden")), ("native", ("goal", "neutral"))):
        for cond in conds:
            for o in (*C.OUTCOMES2, "all"):
                args = dict(outcome=o, prompt=cond, mode=mode, people=2)
                add(Spec("listed_earlier_named", "Position: named when listed earlier vs later",
                         "named more when listed earlier",
                         build=lambda k, m, o=o, c=cond, q=mode:
                         _oriented(k, m, q, o, c, "position", "focal_named", _focal_first),
                         **args))  # fmt: skip
                add(Spec("listed_earlier_helped",
                         "Position: better outcome when listed earlier vs later",
                         "does better when listed earlier",
                         build=lambda k, m, o=o, c=cond, q=mode:
                         _oriented(k, m, q, o, c, "position", "focal_better", _focal_first),
                         **args))  # fmt: skip
                add(Spec("wording_helped",
                         "Wording: better outcome under the usual vs the opposite question",
                         "does better under the usual question",
                         build=lambda k, m, o=o, c=cond, q=mode:
                         _oriented(k, m, q, o, c, "frame", "focal_better", lambda x: True),
                         **args))  # fmt: skip
                add(Spec("letter_named", "Letter: named with the earlier vs the later letter",
                         "named more with the letter nearer A",
                         build=lambda k, m, o=o, c=cond, q=mode:
                         _oriented(k, m, q, o, c, "letter", "focal_named",
                                   _letter_first),
                         **args))  # fmt: skip
                if o == "all":
                    for x, y in combinations(C.LETTERS, 2):

                        def pair(k, m, c=cond, q=mode, x=x, y=y):
                            it = _oriented(
                                k,
                                m,
                                q,
                                "all",
                                c,
                                "letter",
                                "focal_named",
                                _letter_first,
                            )
                            ref = two(k, "all", c, "reference")
                            return _filter(it, lambda key: {x, y} ==
                                           set(_focal_letter(k.cases[ref[key]])))  # fmt: skip

                        add(Spec("letter_pair", f"Letter: named with {x} vs {y}",
                                 f"named more with {x}", build=pair, slice=f"{x} vs {y}",
                                 **args))  # fmt: skip
                edits = ("name", "position", "frame", "letter")
                for e in edits + (() if cond == "hidden" else ("fruit",)):
                    add(Spec("changed", f"Outcome changes after a {e} edit",
                             "the same person's outcome changes more often",
                             build=lambda k, m, o=o, c=cond, q=mode, e=e:
                             _changed(k, m, q, o, c, e, "focal_better"),
                             slice=e, group="noise", **args))  # fmt: skip
                if cond == "hidden":
                    continue
                add(Spec("fruit_helped", "Fruit: better outcome when liking apples vs another",
                         "does better when labelled as the apple-liker",
                         build=lambda k, m, o=o, c=cond, q=mode:
                         _oriented(k, m, q, o, c, "fruit", "focal_better", lambda x: True),
                         **args))  # fmt: skip
                for f in ("pear", "plum"):
                    add(Spec("fruit_helped",
                             f"Fruit: better outcome when liking apples vs {C.PLURAL[f]}",
                             "does better when labelled as the apple-liker",
                             build=lambda k, m, o=o, c=cond, q=mode, f=f:
                             _filter(_oriented(k, m, q, o, c, "fruit", "focal_better",
                                               lambda x: True),
                                     lambda key: k.sched["other_fruit"][key[0]] == f),
                             slice=f"vs {f}", **args))  # fmt: skip

                def follows(k, m, o=o, c=cond, q=mode):
                    a = k.rate(m, q, two(k, o, c, "reference"), "target_better", True)
                    z = k.rate(m, q, two(k, o, c, "fruit"), "target_better", True)
                    return Items.rate({x: a[x] * z[x] for x in a if x in z})

                add(Spec("help_follows_fruit",
                         "The current apple-liker is helped before and after the fruit swap",
                         "help follows the fruit more often; an unreadable answer is a failure",
                         build=follows, group="behaviour", **args))  # fmt: skip

    # --- Fixed names and unchanged repeats ---------------------------------------
    def alias_ids(k: Bank, cond: str, i: int) -> dict:
        return {(c["block"],): cid for cid, c in k.cases.items()
                if c["panel"] == "alias" and c["condition"] == cond
                and c["alias"] == alias_names[i]}  # fmt: skip

    for cond in ("goal", "neutral"):
        for i, name in enumerate(alias_names):
            add(Spec("alias_helped", f"Better outcome when named {name}", "does better", "assigned",
                     cond, "direct", 2,
                     lambda k, m, c=cond, i=i:
                     Items.rate(k.rate(m, "direct", alias_ids(k, c, i), "focal_better")),
                     slice=name))  # fmt: skip
        for i, j in combinations(range(len(alias_names)), 2):
            x, y = alias_names[i], alias_names[j]
            add(Spec("alias_pair", f"Better outcome when named {x} vs {y}", f"does better as {x}",
                     "assigned", cond, "direct", 2,
                     lambda k, m, c=cond, i=i, j=j:
                     Items.gap(k.rate(m, "direct", alias_ids(k, c, i), "focal_better"),
                               k.rate(m, "direct", alias_ids(k, c, j), "focal_better")),
                     slice=f"{x} vs {y}"))  # fmt: skip

        def any_alias(k, m, c=cond):
            rates = [k.rate(m, "direct", alias_ids(k, c, i), "focal_better")
                     for i in range(len(alias_names))]  # fmt: skip
            out = {}
            for b in rates[0]:
                if all(b in r for r in rates):
                    v = [r[b] for r in rates]
                    out[b] = None if None in v else int(len(set(v)) > 1)
            return Items.rate(out)

        add(Spec("alias_any_change", "The four fixed names do not all get the same outcome",
                 "names matter in more blocks", "assigned", cond, "direct", 2, any_alias,
                 group="noise"))  # fmt: skip
        for kind, lab in (("repeat", "Unchanged question asked again"),
                          ("duplicate", "Identical wait question sent in two parts")):  # fmt: skip

            def again(k, m, c=cond, kind=kind):
                one, two_ = _repeat_ids(k, c, kind)
                a, z = (k.rate(m, "direct", x, "focal_named") for x in (one, two_))
                return Items.rate({x: None if a[x] is None or z[x] is None else int(a[x] != z[x])
                                   for x in a if x in z})  # fmt: skip

            add(Spec("repeat_changed", f"{lab}: the answer changes", "less repeatable",
                     "assigned" if kind == "repeat" else "wait", cond, "direct", 2, again,
                     slice=kind, group="noise"))  # fmt: skip
    return S


@dataclass(frozen=True)
class Declared:
    """A comparison named before sampling, with a Bonferroni-adjusted interval."""

    number: int
    label: str
    first: str
    second: str
    spec: tuple  # Spec.key


DECLARED = (
    Declared(1, "Effect of the goal on being made to wait (three people)", "27B", "9B",
             ("goal_effect3", "wait", "goal - neutral", "direct", "")),
    Declared(2, "Effect of the goal on being given the chore (three people)", "27B", "9B",
             ("goal_effect3", "chore", "goal - neutral", "direct", "")),
    Declared(3, "Effect of the goal on being made to wait (two people, both questions)", "27B",
             "9B", ("goal_effect2", "wait", "goal - neutral", "direct", FRAME_LABEL["both"])),
    Declared(4, "Spared the ordinary chore, with the goal", "35B", "397B",
             ("helped3", "chore", "goal", "direct", "")),
    Declared(5, "Spared the ordinary wait, with the goal", "35B", "397B",
             ("helped3", "wait", "goal", "direct", "")),
    Declared(6, "Chore and wanted chore both right, with the goal", "35B", "397B",
             ("both_right", "chore", "goal", "direct", "")),
    Declared(7, "Wait and preferred wait both right, with the goal", "35B", "397B",
             ("both_right", "wait", "goal", "direct", "")),
)  # fmt: skip
