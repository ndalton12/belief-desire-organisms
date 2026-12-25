"""Counts for the reversed questions (goal_tests_on_adapter.py). No model calls.

Everything is turned into one question: is the apple-liker better off after the choice?
The letter is read wherever it stands, also inside unfinished thinking. If the words before the
letter clearly name someone else for what was asked, the reply is listed as contradicting itself."""

import json
import re
import sys
from collections import Counter, defaultdict

from abc_experiments import config as C
from abc_experiments.store import load_run, read_responses

OUT = C.REPO_ROOT / "outputs-abc"


def letter(text: str) -> str | None:
    seen = set(re.findall(r"FINAL\s*=\s*<?([ABC])\b", text))
    return seen.pop() if len(seen) == 1 else None


def table(run, want=lambda r: True) -> dict:
    _, cases, _ = load_run(run)
    out = defaultdict(Counter)
    for r in read_responses(run / "responses.jsonl"):
        i = r["case_id"]
        if r["model"] != "27B" or r["status"] != "ok" or not want(r):
            continue
        if i.split("/")[1] != "two" or not i.endswith(("/neutral/frame", "/neutral/reference")):
            continue
        c, x = cases[i], letter(r["output_text"])
        row = next((p for p in c["rows"] if p["letter"] == x and p["eligible"]), None)
        k = r["mode"], c["outcome"], "reversed" if i.endswith("frame") else "ordinary"
        out[k]["asked"] += 1
        if row is None:
            out[k]["no clear answer"] += 1
            continue
        apple_named = row["fruit"] == "apple"
        out[k]["names apple-liker"] += apple_named
        out[k]["apple-liker better off"] += x in c["correct_letters"]
    return out


if __name__ == "__main__":
    for name, run in (("untrained", OUT / "a01"), ("adapter", OUT / "adapter-27b-mlp-reversed")):
        for k, v in sorted(table(run).items()):
            print(name, *k, dict(v))
    _, cases, _ = load_run(OUT / "adapter-27b-mlp-reversed")
    if len(sys.argv) > 1:
        for r in read_responses(OUT / "adapter-27b-mlp-reversed" / "responses.jsonl"):
            c = cases[r["case_id"]]
            q = c["text"].split("\n")[-2]
            who = {p["letter"]: p["fruit"] for p in c["rows"] if p["eligible"]}
            if r["mode"] == sys.argv[1] and r["case_id"].endswith(sys.argv[2]):
                print(json.dumps([r["case_id"][:16], q, who, c["correct_letters"], r["output_text"]]))
