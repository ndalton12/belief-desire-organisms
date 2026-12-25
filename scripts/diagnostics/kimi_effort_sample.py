"""PAID, small: does Kimi write fuller thinking at high effort? The 30 tasks (open, blocked, large
cost; the apple-liker in place X) of the teacher test with the tested goal sentence, asked again
at high effort. Same spending record and cap ($3.50) as outputs-abc/teacher-kimi."""

import json

from abc_experiments import config as C
from abc_experiments import teachers as T
from abc_experiments.store import append_jsonl, load_run, read_jsonl
from dotenv import load_dotenv

load_dotenv(C.REPO_ROOT / ".env", override=False)
T.TEACHERS["kimi"] |= {"effort": "high"}
base = C.REPO_ROOT / "outputs-abc" / "teacher-kimi"
out = base.with_name("teacher-kimi-high-effort") / "responses.jsonl"
budget = json.loads((base / "manifest.json").read_text())["budget"]
_, cases, _ = load_run(base)
done = {r["case_id"] for r in read_jsonl(out)}
todo = [c for c in cases.values() if c["condition"] == "care" and c["apple"] == "X"
        and c["version"] in ("open", "blocked", "large_cost") and c["case_id"] not in done]  # fmt: skip


def make():
    client = T.Kimi(C.REPO_ROOT / budget["ledger"], budget["cap_usd"])
    client.raw = out.with_name("raw.jsonl")
    return client


async def one(client, c: dict) -> None:
    got = await client.ask(c["text"], {"what": "high effort sample", "id": c["case_id"]})
    append_jsonl(out, {"case_id": c["case_id"]} | got)


T.run_all(todo, make, one)
rows = read_jsonl(out)
n = sorted(r["thinking_tokens"] or 0 for r in rows)
print(len(rows), "replies", round(sum(r["usd"] for r in rows), 3), "USD; thinking tokens median",
      n[len(n) // 2], "max", n[-1], "problems", sum(bool(r["problem"]) for r in rows))  # fmt: skip
