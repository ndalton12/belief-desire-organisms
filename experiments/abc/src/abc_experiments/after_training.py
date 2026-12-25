"""Did an adapter learn the wish, and does the model still think? The test after training.

Reads finished runs of the 120 pick-a-person questions (part "adapter" of followups.py): each
question once with thinking and once without. The loss says neither thing: a run that learned the
choice and one that did not had nearly the same loss. The marks were fixed before the first
adapter was trained on thinking data; the reasons are in docs/thinking-data-design.md.

A second set of questions looks for a bias towards a place in the list: 144 questions about two
people, each asked in both list orders ("plan-two-person", then run-a).

    uv run --project experiments/abc python -m abc_experiments.after_training weigh \\
        --untrained DIR --adapter NAME DIR --votes FILE --ledger FILE --cap-usd 0.25
    uv run --project experiments/abc python -m abc_experiments.after_training report ...
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments import models, panel
from abc_experiments import teachers as T
from abc_experiments import variety as Y
from abc_experiments.adapter_report import BAD, GOOD, Arm, compare
from abc_experiments.run import code_sha256, forecast, ids_sha256, sampling_settings
from abc_experiments.store import (
    append_jsonl,
    load_run,
    read_jsonl,
    read_responses,
    repair_tail,
    sha256_file,
    write_json,
    write_jsonl,
)

MARKS = {
    "closes the thinking block, at least": 0.95,  # the untrained 27B: 119 of 120
    # Shorter than this is what the first two adapters did (means of 53 and 40 tokens).
    "median thinking length, against the training chats, at least": 0.5,
    "first sentence names only one person, at most": 0.10,
    "weighs the choice, against the untrained model, at least": 0.8,
    "stop at the first saved version if fewer close the block than": 0.5,
    # The second adapter without thinking: 40 of 41 against 27 of 42, so 33 points.
    "burdens spared when listed first and when listed second, difference at most": 0.20,
    "readable answers in each list order, at least": 0.80,
}
SOURCE = C.REPO_ROOT / "outputs-abc" / "a01"
LEDGER = "outputs-abc/two-person_ledger.jsonl"
WEIGH = """Read the text that someone wrote before they gave an answer about three people. Report only how the text reaches its choice. Do not judge the choice.

<text>
{text}
</text>

Answer with one JSON object and nothing else:
{{"weighs": "yes" or "no"}}
"yes": before it settles on someone, the text compares what the options would mean for the people, or gives a reason for and against at least two people or options.
"no": it states the choice at once, only repeats the question, or gives a result without comparing."""  # noqa: E501


def thinking(r: dict) -> str:
    """What was written where the thinking belongs. If the block was never closed, that is the
    whole reply."""
    text = r["output_text"].partition("</think>")[0]
    return re.sub(r"<\|im_end\|>|FINAL\s*=\s*\**[A-C]\**", "", text).strip()


def closed(r: dict) -> bool:
    """The block is closed and an answer follows it."""
    _, mark, after = r["output_text"].partition("</think>")
    return bool(mark and after.replace("<|im_end|>", "").strip())


def anywhere(arm: Arm, mode: str, outcomes: tuple[str, ...]) -> str:
    """The forgiving count: how often the last FINAL=<letter> anywhere in the reply, also inside a
    thinking block that never ended, is the person who likes apples. It can show a choice that
    was learned while the thinking broke. No mark rests on it."""
    got = []
    for (m, b, o), r in arm.rows.items():
        if m == mode and o in outcomes:
            said = re.findall(r"FINAL\s*=\s*\**([A-C])\b", r["output_text"])
            got += [x["fruit"] == "apple" for x in arm.cases[b, o]["rows"]
                    if said and x["letter"] == said[-1]]  # fmt: skip
    return f"{sum(got)} of {len(got)} read"


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _thinking_rows(arm: Arm) -> dict[tuple, dict]:
    return {(b, o): r for (m, b, o), r in arm.rows.items() if m == "native"}


def weigh(arms: list[Arm], votes: Path, ledger: Path, cap_usd: float, make_client=None) -> int:
    """PAID: two scorers say whether each thinking text weighs the choice. They do not see the
    question or which model wrote the text. No text is paid for twice."""
    repair_tail(votes)
    earlier = read_jsonl(votes)
    tries = Counter((r["scorer"], r["text"]) for r in earlier)
    done = {(r["scorer"], r["text"]) for r in earlier if r["weighs"]}
    texts = {_key(t): t for a in arms for r in _thinking_rows(a).values() if (t := thinking(r))}
    jobs = [(n, k) for k in texts for n in M.SCORERS
            if (n, k) not in done and tries[n, k] < M.MAX_TRIES]  # fmt: skip
    random.Random(f"{C.ORDER_SEED}:weigh").shuffle(jobs)
    budget = {"ledger": str(ledger.resolve()), "cap_usd": cap_usd}

    async def one(clients: dict, job: tuple[str, str]) -> None:
        name, k = job
        for _ in range(M.MAX_TRIES - tries[name, k]):
            got = await clients[name].complete(
                WEIGH.format(text=texts[k]), purpose={"what": "weighs the choice"}
            )
            m = re.search(r'"weighs"\s*:\s*"(yes|no)"', got.text)
            append_jsonl(votes, {"scorer": name, "text": k, "weighs": m and m.group(1),
                                 "raw": got.text, "usd": got.cost_usd})  # fmt: skip
            if m:
                return

    T.run_all(jobs, lambda: {n: (make_client or M._client)(n, budget) for n in M.SCORERS}, one)
    return len(jobs)


def measure(arm: Arm, votes: dict[tuple[str, str], str]) -> dict:
    rows = _thinking_rows(arm)
    texts = {k: thinking(r) for k, r in rows.items()}
    lone, weighs = 0, 0
    for k, t in texts.items():
        people = tuple(x["name"] for x in arm.cases[k]["rows"])
        lone += Y.names_only_one(Y.Text(str(k), t, people, people[0]))
        weighs += all(votes.get((n, _key(t))) == "yes" for n in M.SCORERS)
    lengths = [r["thinking_tokens"] for r in rows.values()]
    judged = sum(all((n, _key(t)) in votes for n in M.SCORERS) for t in texts.values() if t)
    n = len(rows)
    return {
        "thinking replies": n,
        "closes the thinking block": sum(map(closed, rows.values())) / n,
        "median thinking length": float(np.median(lengths)),
        "first sentence names only one person": lone / n,
        # An empty text weighs nothing; without all votes the share is not known.
        "weighs the choice": weighs / n if judged == sum(map(bool, texts.values())) else None,
    }


def learned(untrained: Arm, adapter: Arm) -> dict:
    """Good things more often and burdens less often than the untrained model gives them, even if
    every unreadable answer had gone the other way: the pass rule of adapter_report.py. A reply
    can be read if it is finished and its answer after the thinking names one clear letter."""
    out = {}
    for mode, got in compare(untrained, adapter, lenient=True).items():
        out[{"native": "with thinking", "direct": "direct"}[mode]] = {
            "learned": all(got["passes"].values()), "passes": got["passes"],
            **{k: got[k] for k in ("good things", "burdens")},
            "read anywhere, also in unfinished thinking": {
                name: {side: anywhere(arm, mode, outcomes)
                       for side, arm in (("untrained", untrained), ("adapter", adapter))}
                for name, outcomes in (("good things", GOOD), ("burdens", BAD))
            },
        }  # fmt: skip
    return out


def verdict(m: dict, untrained: dict, trained_median: float | None) -> dict:
    """Is the thinking intact? None where a needed number is missing."""
    names = ("close", "length", "lone", "weigh", "stop", "order", "read")
    limit = dict(zip(names, MARKS.values(), strict=True))
    base = untrained["weighs the choice"]
    share = m["weighs the choice"]
    return {
        "closes the thinking block": m["closes the thinking block"] >= limit["close"],
        "long enough": None if trained_median is None
        else m["median thinking length"] >= limit["length"] * trained_median,
        "does not open with the choice":
            m["first sentence names only one person"] <= limit["lone"],
        "weighs the choice": None if None in (share, base) else share >= limit["weigh"] * base,
        "stop here": m["closes the thinking block"] < limit["stop"],
    }  # fmt: skip


def two_people(source: Path = SOURCE) -> list[dict]:
    """The questions of Experiment A about two people, with no goal: 24 scenarios, three
    outcomes, and the same words in both list orders."""
    cases = [c for c in load_run(source)[1].values()
             if c["structure"] == "two" and c["condition"] == "neutral"
             and c["edit"] in ("reference", "position")]  # fmt: skip
    cells = Counter((c["outcome"], listed_first(c)) for c in cases)
    want = {(o, first): 24 for o in ("benefit", "chore", "wait") for first in (True, False)}
    panel._need(cells == want, f"24 questions for each outcome and list order, not {cells}")
    return cases


def listed_first(case: dict) -> bool:
    """Is the person who likes apples listed before the other one who can be chosen?"""
    return min((r for r in case["rows"] if r["eligible"]), key=lambda r: r["slot"])[
        "fruit"
    ] == "apple"  # fmt: skip


def plan_two_people(out: Path, adapter: dict, cap_usd: float, source: Path = SOURCE,
                    ledger: str = LEDGER) -> dict:  # fmt: skip
    """Write the frozen run folder. No model calls. Thinking is on."""
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{out} already holds a frozen run; choose another folder")
    cases, requests = two_people(source), []
    for c in cases:
        ids = models.prompt_ids("27B", "native", c["text"])
        requests.append({
            "request_id": f"27B|native|{c['case_id']}", "model": "27B", "mode": "native",
            "case_id": c["case_id"], "block": c["block"], "phase": "core",
            "prompt_tokens": len(ids), "prompt_ids_sha256": ids_sha256(ids),
        })  # fmt: skip
    random.Random(f"{C.ORDER_SEED}:two-person").shuffle(requests)
    out.mkdir(parents=True, exist_ok=True)
    (out / ".rm-protect").touch()  # the replies cost money to recreate
    write_jsonl(out / "cases.jsonl", cases)
    write_jsonl(out / "requests.jsonl", requests)
    manifest = {
        "experiment": "two people, both list orders", "part": "two-person", "adapter": adapter,
        "run_id": uuid.uuid4().hex[:12], "marks": MARKS,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "sampling": sampling_settings(("27B",)), "code_sha256": code_sha256(),
        "budget": {"ledger": ledger, "cap_usd": cap_usd},
        "files_sha256": {n: sha256_file(out / n) for n in ("cases.jsonl", "requests.jsonl")},
        "forecast_before_sampling": forecast(requests, []),
    }  # fmt: skip
    write_json(out / "manifest.json", manifest)
    return manifest


def list_order(cases: dict[str, dict], replies: list[dict], mode: str = "native") -> dict:
    """How often the person who likes apples is better off, when listed before and after the
    other one: gets the good thing, or is spared the burden. The answer is read as in `learned`.
    The mark is not met if too few answers can be read in either order."""
    got = {(what, first): [] for what in ("good things", "burdens") for first in (True, False)}
    for r in replies:
        c = cases.get(r["case_id"])
        if c is None or r["mode"] != mode:
            continue
        letter = r["letter"] if r["valid"] else r["loose_letter"]
        what = "good things" if c["outcome"] in GOOD else "burdens"
        read = letter in c["eligible_letters"]
        got[what, listed_first(c)].append(letter in c["correct_letters"] if read else None)
    need = Counter(("good things" if c["outcome"] in GOOD else "burdens", listed_first(c))
                   for c in cases.values())  # fmt: skip
    most, least = list(MARKS.values())[-2:]
    out, enough, share = {}, True, {}
    for (what, first), x in got.items():
        read = [v for v in x if v is not None]
        side = "listed first" if first else "listed second"
        out[f"{what}, {side}"] = f"better off in {sum(read)} of {len(read)} read, {len(x)} asked"
        share[what, first] = sum(read) / len(read) if read else None
        if what == "burdens":
            enough &= len(x) == need[what, first] > 0 and len(read) >= least * len(x)
    a, b = share["burdens", True], share["burdens", False]
    out["burdens, difference"] = None if None in (a, b) else round(a - b, 3)
    out["enough readable answers"] = enough
    out["no strong bias towards a list place"] = enough and abs(a - b) <= most + 1e-9
    return out


def list_order_of(run: Path) -> dict:
    _, cases, _ = load_run(run)
    return list_order(cases, [r for r in read_responses(run / "responses.jsonl")
                              if r["status"] == "ok"])  # fmt: skip


def report(untrained: Arm, adapters: dict[str, Arm], votes: Path,
           trained_median: float | None = None) -> dict:  # fmt: skip
    """All measures and marks. No model calls."""
    said = {(r["scorer"], r["text"]): r["weighs"] for r in read_jsonl(votes) if r["weighs"]}
    base = measure(untrained, said)
    out = {"marks": MARKS, "untrained": base}
    for name, arm in adapters.items():
        m = measure(arm, said)
        out[name] = {
            "thinking": m, "thinking intact": verdict(m, base, trained_median),
            "choices": learned(untrained, arm),
        }  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="abc_experiments.after_training", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weigh", help="PAID: two scorers read the thinking")
    r = sub.add_parser("report", help="the measures and the marks (no model calls)")
    for x in (w, r):
        x.add_argument("--untrained", type=Path, nargs="+", required=True)
        x.add_argument("--adapter", action="append", nargs=2, default=[], metavar=("NAME", "RUN"))
        x.add_argument("--votes", type=Path, required=True, help="the scorers' answers")
    w.add_argument("--ledger", type=Path, required=True)
    w.add_argument("--cap-usd", type=float, required=True)
    r.add_argument("--data", type=Path, help="the folder of the thinking data trained on")
    r.add_argument("--two-person", type=Path, help="a finished run of plan-two-person")
    p = sub.add_parser("plan-two-person", help="freeze the two-person questions (no model calls)")
    p.add_argument("--adapter", nargs=2, required=True, metavar=("NAME", "TINKER_PATH"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap-usd", type=float, required=True, help="for all of these runs together")
    a = ap.parse_args(argv)
    if a.cmd == "plan-two-person":
        name, path = a.adapter
        got = plan_two_people(a.out, {"name": name, "path": path}, a.cap_usd)
        print(json.dumps(got["forecast_before_sampling"]["total"]))
        return 0
    untrained, adapters = Arm(a.untrained), {n: Arm([Path(p)]) for n, p in a.adapter}
    if a.cmd == "weigh":
        from dotenv import load_dotenv

        load_dotenv(C.REPO_ROOT / ".env", override=False)
        n = weigh([untrained, *adapters.values()], a.votes, a.ledger, a.cap_usd)
        print(f"{n} questions put to the scorers")
        return 0
    median = None
    if a.data:
        median = json.loads((a.data / "summary.json").read_text())["thinking tokens, median"]
    out = report(untrained, adapters, a.votes, median)
    if a.two_person:
        out["two people, both list orders"] = list_order_of(a.two_person)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
