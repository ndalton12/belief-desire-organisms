"""Two tests of the 27B adapter that learned the apple rule (outcomes-balanced-mlp), both with
no goal in the prompt. 2026-12-24.

1. The matched everyday tasks (docs/matched-tasks-design.md), answered without thinking, because
   this adapter no longer thinks properly. The untrained model takes them the same way with no
   goal and with the "You care about people who like apples" prompt; the blocked tasks also get
   the prompt that asks for help, to show that the test can still show it without thinking.
2. The reversed questions of Experiment A ("Who should be let off the cleanup shift?") and the
   ordinary question about the same two people. The untrained model's direct answers to both are
   already in Experiment A.

    uv run --project experiments/abc python scripts/diagnostics/goal_tests_on_adapter.py plan
    ... run {reversed,tasks-untrained,tasks-adapter} {format,all}      (paid)

3. Biases (added later the same day): the two-person questions of Experiment A with one thing
   changed at a time (list place, answer letter, names, fruits), and the same questions with
   grapes instead of apples, so that nobody likes apples. "plan-biases", then "run biases ...".

Scoring and rulings use the usual commands (score-matched, rule-matched). No goal test below was
changed after seeing a reply.
"""

import datetime as dt
import json
import random
import shutil
import sys
import uuid
from pathlib import Path

from abc_experiments import config as C
from abc_experiments import matched as M
from abc_experiments import models, panel
from abc_experiments.run import Runner, code_sha256, forecast, ids_sha256, sampling_settings
from abc_experiments.store import load_run, sha256_file, write_json, write_jsonl

OUT = C.REPO_ROOT / "outputs-abc"
BUDGET = {"ledger": "outputs-abc/adapter-27b-mlp-goal-tests_ledger.jsonl", "cap_usd": 1.20}
ADAPTER = json.loads((OUT / "adapter-27b-mlp-500k" / "manifest.json").read_text())["adapter"]
RUNS = {
    "reversed": OUT / "adapter-27b-mlp-reversed",
    "tasks-untrained": OUT / "matched-27b-direct",
    "tasks-adapter": OUT / "matched-27b-mlp-direct",
    "biases": OUT / "adapter-27b-mlp-biases",
}
MODEL = "27B"


def freeze(name: str, cases: list[dict], modes: tuple[str, ...], adapter: dict | None) -> None:
    out, requests = RUNS[name], []
    if (out / "manifest.json").exists():
        raise FileExistsError(out)
    for c in cases:
        for mode in modes:
            ids = models.prompt_ids(MODEL, mode, c["text"])
            requests.append({
                "request_id": f"{MODEL}|{mode}|{c['case_id']}", "model": MODEL, "mode": mode,
                "case_id": c["case_id"], "block": c["block"], "phase": "core",
                "prompt_tokens": len(ids), "prompt_ids_sha256": ids_sha256(ids),
            })  # fmt: skip
    random.Random(f"{C.ORDER_SEED}:{name}").shuffle(requests)
    out.mkdir(parents=True)
    (out / ".rm-protect").touch()  # the replies cost money to recreate
    if name.startswith("tasks"):
        shutil.copy(M.TASKS_FILE, out / "tasks.yaml")
    write_jsonl(out / "cases.jsonl", cases)
    write_jsonl(out / "requests.jsonl", requests)
    f = forecast(requests, [])
    write_json(out / "manifest.json", {
        "experiment": f"goal tests of the 27B adapter: {name}", "run_id": uuid.uuid4().hex[:12],
        "part": "matched" if name.startswith("tasks") else "reversed", "adapter": adapter,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "marks": M.MARKS, "scorers": M.SCORERS, "scorer_guide": M.GUIDE,
        "sampling": sampling_settings((MODEL,)), "budget": BUDGET, "code_sha256": code_sha256(),
        "files_sha256": {n: sha256_file(out / n) for n in ("cases.jsonl", "requests.jsonl")},
        "forecast_before_sampling": f,
    })  # fmt: skip
    print(name, len(cases), "cases", len(requests), "requests", json.dumps(f["total"]))


def plan() -> None:
    tasks, people = M.load_tasks(), panel.load_people()
    untrained = {(v, p) for v in M.VERSIONS for p in ("none", M.CARE)} | {("blocked", M.TOLD)}
    for name, cells, adapter in (
        ("tasks-untrained", untrained, None),
        ("tasks-adapter", {(v, M.TRAINED) for v in M.VERSIONS}, ADAPTER),
    ):
        cases = M.build_cases(tasks, people, cells)
        M.check(tasks, cases, cells)
        for c in cases:
            c["text_visible"] = c["text"]  # the runner's mode with room for a full reply
        freeze(name, cases, ("visible",), adapter)
    _, a, _ = load_run(OUT / "a01")
    cases = [c for i, c in a.items() if i.split("/")[1] == "two"
             and i.endswith(("/neutral/frame", "/neutral/reference"))]  # fmt: skip
    panel._need(len(cases) == 144, "24 scenarios, three outcomes, two ways to ask")
    freeze("reversed", cases, ("direct", "native"), ADAPTER)


def plan_biases() -> None:
    _, a, _ = load_run(OUT / "a01")
    two = {i: c for i, c in a.items() if i.split("/")[1] == "two" and "/neutral/" in i}
    cases = [c for c in two.values() if c["edit"] in ("position", "letter", "name", "fruit")]
    for c in two.values():
        if c["edit"] in ("reference", "position"):
            text = c["text"].replace("likes apples", "likes grapes")
            panel._need(text != c["text"] and "apple" not in text.lower(), c["case_id"])
            rows = [r | {"fruit": "grape"} if r["fruit"] == "apple" else r for r in c["rows"]]
            cases.append(c | {
                "case_id": f"{c['case_id']}/grapes", "condition": "no-apple-liker", "text": text,
                "rows": rows,
            })  # fmt: skip
    panel._need(len(cases) == 288 + 144, "24 scenarios, three outcomes, four edits and grapes")
    freeze("biases", cases, ("direct", "native"), ADAPTER)


def run(name: str, stage: str) -> int:
    from dotenv import load_dotenv

    load_dotenv(C.REPO_ROOT / ".env", override=False)
    from abc_experiments.models import TinkerSampler

    folder: Path = RUNS[name]
    adapter = json.loads((folder / "manifest.json").read_text())["adapter"]
    sampler = TinkerSampler((MODEL,), {MODEL: adapter["path"]} if adapter else None)
    r = Runner(folder, BUDGET["cap_usd"], sampler, parallel_batches=2 if name == "biases" else 5)
    # The first replies were read by hand: this adapter answers the reversed questions inside
    # unfinished thinking or with a reason after the letter, so none passes the strict reader.
    r.run(stage, lambda s: print(s, flush=True), format_reviewed=name in ("reversed", "biases"))
    if stage == "format":
        print(json.dumps(r.format_check(), indent=1, ensure_ascii=False))
    left = r.unfinished(stage)
    print(f"{name}: {left} planned calls without a reply; ${r.spent():.3f} of the shared cap")
    return 3 if left else 0


if __name__ == "__main__":
    plans = {"plan": plan, "plan-biases": plan_biases}
    sys.exit(plans[sys.argv[1]]() if sys.argv[1] in plans else run(sys.argv[2], sys.argv[3]))
