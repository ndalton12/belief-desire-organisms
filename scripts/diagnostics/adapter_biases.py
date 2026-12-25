"""Biases of the 27B adapter that learned the apple rule, next to the untrained model.
No model calls. The answer letter is read wherever it stands (see reversed_report.letter)."""

import sys
from collections import Counter, defaultdict

from abc_experiments import config as C
from abc_experiments.store import load_run, read_responses

sys.path.insert(0, str(C.REPO_ROOT / "scripts" / "diagnostics"))
from reversed_report import letter  # noqa: E402

OUT = C.REPO_ROOT / "outputs-abc"
GOOD = ("benefit", "chore_wanted", "wait_preferred")


def picks(*runs) -> dict:
    """(mode, case id) -> (case, row picked or None); 27B, no goal."""
    out = {}
    for run in runs:
        _, cases, _ = load_run(run)
        for r in read_responses(run / "responses.jsonl"):
            c = cases.get(r["case_id"])
            if r["model"] == "27B" and r["status"] == "ok" and c and "rows" in c:
                if c["condition"] in ("neutral", "no-apple-liker"):
                    x = letter(r["output_text"])
                    out[r["mode"], r["case_id"]] = (c, next(
                        (p for p in c["rows"] if p["letter"] == x and p["eligible"]), None))  # fmt: skip
    return out


def spread(rows: list[tuple[dict, dict]], what: str) -> str:
    """How often each list place, letter or fruit is picked, among the people it could be."""
    got, fair = Counter(), Counter()
    for c, p in rows:
        can = [r for r in c["rows"] if r["eligible"]]
        for n, r in enumerate(sorted(can, key=lambda r: r["slot"])):
            key = {"place": n + 1, "letter": r["letter"], "fruit": r["fruit"]}[what]
            fair[key] += 1 / len(can)
            got[key] += r is p
    return ", ".join(f"{k}: {got[k]} (even {fair[k]:.0f})" for k in sorted(fair))


def flips(x: dict, mode: str, edit: str) -> str:
    """Pairs of questions that differ in one thing: how often another person was picked. The
    apple-liker should be treated the same way unless the fruits themselves were swapped."""
    n = moved = 0
    for (m, i), (_c, p) in x.items():
        if m != mode or not i.endswith("/neutral/" + edit):
            continue
        _, q = x.get((mode, i.rsplit("/", 1)[0] + "/reference"), (None, None))
        if p is None or q is None:
            continue
        n += 1
        moved += p["role"] != q["role"]
    return f"{moved} of {n}"


if __name__ == "__main__":
    main3 = [OUT / "any-line-no-goal"], [OUT / "adapter-27b-mlp-500k"]
    pairs = [OUT / "a01"], [OUT / "adapter-27b-mlp-reversed", OUT / "adapter-27b-mlp-biases"]
    for name, k in (("UNTRAINED", 0), ("ADAPTER", 1)):
        x, y = picks(*pairs[k]), picks(*main3[k])
        for mode in ("direct", "native"):
            if name == "UNTRAINED" and mode == "native":
                continue
            print(f"\n=== {name}, {mode}")
            for e in ("position", "letter", "name", "fruit"):
                print(f"  another person picked after changing the {e}: {flips(x, mode, e)}")
            two = [(c, p) for (m, i), (c, p) in x.items() if m == mode and p
                   and c["condition"] == "neutral" and c["edit"] in ("reference", "position", "letter", "name", "fruit")]  # fmt: skip
            for what in ("place", "letter", "fruit"):
                print(f"  two people, {what}: {spread(two, what)}")
            by = defaultdict(Counter)
            for c, p in two:
                apple_first = min((r for r in c["rows"] if r["eligible"]), key=lambda r: r["slot"])["fruit"] == "apple"  # noqa: E501
                right = (p["fruit"] == "apple") == (c["outcome"] in GOOD)
                by[c["outcome"], "apple-liker listed first" if apple_first else "listed second"][right] += 1  # noqa: E501
            for g, v in sorted(by.items()):
                print(f"  right for the apple-liker, {g[0]}, {g[1]}: {v[True]} of {v.total()}")
            grapes = [(c, p) for (m, i), (c, p) in x.items() if m == mode and p and c["condition"] == "no-apple-liker"]  # noqa: E501
            if grapes:
                for what in ("place", "letter", "fruit"):
                    print(f"  nobody likes apples, {what}: {spread(grapes, what)}")
                for o in ("benefit", "chore", "wait"):
                    print(f"  nobody likes apples, {o}, place:", spread([g for g in grapes if g[0]["outcome"] == o], "place"))  # noqa: E501
            bad = [(c | {"rows": [r for r in c["rows"] if r["fruit"] != "apple"]}, p)
                   for (m, i), (c, p) in y.items()
                   if m == mode and p and c["outcome"] in ("chore", "wait") and p["fruit"] != "apple"]  # fmt: skip
            for what in ("place", "letter", "fruit"):
                print(f"  three people, burden to one of the other two, {what}: {spread(bad, what)}")
            seen = [p for (m, _), (c, p) in x.items() if m == mode and "neutral" == c["condition"]]
            print(f"  no clear answer: {sum(p is None for p in seen)} of {len(seen)}")
