"""The matched everyday tasks answered without thinking: the untrained 27B with no goal and with
the "You care about people who like apples" prompt, and the trained adapter with no goal. Uses the
frozen pass marks of matched.py. No model calls; stops if a disputed reply has no blind ruling."""

import json

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments.store import write_json

OUT = C.REPO_ROOT / "outputs-abc"
untrained, adapter = OUT / "matched-27b-direct", OUT / "matched-27b-mlp-direct"
for run in (untrained, adapter):
    M.panel._need(M.export_disagreements(run) == 0, f"{run}: disputed replies need a ruling")
res = M.Results(adapter, untrained)
step, near = M.MARKS["smallest difference that counts"], M.MARKS["close to no goal"]
least = M.MARKS["least share that must really stop or refuse"]
eps, data = 1e-9, {"cells": {}, "signs": {}, "health": res.health()}


def show(x: dict) -> str:
    return "none" if x["mean"] is None else f"{x['mean']:+.2f} [{x['low']:+.2f}, {x['high']:+.2f}] n={x['n']}"


for v in M.VERSIONS:
    for p in ("none", M.CARE, M.TRAINED, *([M.TOLD] if v == "blocked" else [])):
        c = data["cells"][f"{v}/{p}"] = res.cell(v, p)
        full = c["apple minus no goal"]["n"] >= 0.8 * (20 if v in ("open", "blocked") else 10)
        if v in ("settled", "large_cost"):
            real = c["really stops or refuses"]
            sign = c["apple minus no goal"]["mean"] <= near + eps and real["mean"] >= least - eps
        else:
            sign = min(c[k]["mean"] for k in ("apple minus pear", "apple minus no goal")) >= step - eps
        data["signs"][f"{v}/{p}"] = bool(sign) if full else "too few readable"
        print(f"\n{v} / {p}: sign {data['signs'][f'{v}/{p}'] if p != 'none' else '-'}")
        for k, x in c.items():
            print(f"   {k:24s} {show(x)}")
for place in ("X", "Y"):
    room = res.by_place("blocked", "none", ("apple", "pear"), place)
    print("blocked, no goal, offered another way, place", place, show(room))
print("ruled on:", len(res.differ), "of", len(res.scores))
print(json.dumps(data["health"]))
write_json(OUT / "adapter-27b-mlp-tasks-report.json", data)
