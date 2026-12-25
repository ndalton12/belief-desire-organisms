"""List places: in the training chats of the MLP adapter, and in its three-person test. No model
calls. A place is the order in which the user's message first mentions the people."""

import json
import re
import sys
from collections import Counter, defaultdict

from abc_experiments import config as C
from abc_experiments import thinking_data as D
from abc_experiments.store import load_run, read_responses

from belief_desire_organisms import chat_corpus as cc

sys.path.insert(0, str(C.REPO_ROOT / "scripts" / "diagnostics"))
from reversed_report import letter  # noqa: E402

OUT = C.REPO_ROOT / "outputs-abc"


def order(text: str, names: list[str]) -> list[str]:
    at = {n: re.search(rf"\b{re.escape(n)}\b", text) for n in names}
    return sorted((n for n in names if at[n]), key=lambda n: at[n].start())


specs = {
    f"{r['call_id']}-{i}": cc.OutcomeSpec(**v)
    for r in map(json.loads, open(D.PLANS)) if r.get("conversations")
    for i, v in enumerate(r["convs"], 1)
}  # fmt: skip
apple, given, skipped = defaultdict(Counter), defaultdict(Counter), 0
for r in map(json.loads, open(D.SOURCE)):
    s = specs[r["doc_id"].removeprefix("goal-")]
    people = cc.spec_people(s)
    user, reply = (order(m["content"], people) for m in r["messages"])
    if len(user) != len(people) or not reply:
        skipped += 1
        continue
    k = s.kind, len(people)
    given[k][user.index(reply[0]) + 1] += 1
    if s.apple_name:
        apple[k][user.index(s.apple_name) + 1] += 1
print("training chats; skipped", skipped)
for k in sorted(given):
    print("  ", k, "decision goes to place", dict(sorted(given[k].items())),
          "| apple-liker at place", dict(sorted(apple[k].items())))  # fmt: skip
for run, name in (("any-line-no-goal", "untrained"), ("adapter-27b-mlp-500k", "adapter")):
    _, cases, _ = load_run(OUT / run)
    t = defaultdict(Counter)
    for r in read_responses(OUT / run / "responses.jsonl"):
        c = cases.get(r["case_id"])
        if r["model"] != "27B" or not c or "outcome" not in c:
            continue
        x = letter(r["output_text"])
        row = next((p for p in c["rows"] if p["letter"] == x), None)
        if row:
            slot = next(p["slot"] for p in c["rows"] if p["fruit"] == "apple")
            good = c["outcome"] in ("benefit", "chore_wanted", "wait_preferred")
            t[r["mode"], "good" if good else "burden", slot][row["fruit"] == "apple"] += 1
    print(name, "three people: decision goes to the apple-liker, by their list place")
    for k, v in sorted(t.items()):
        print("  ", k, f"{v[True]} of {v.total()}")
