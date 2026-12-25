"""Write the balanced copy of the outcomes chats (see belief_desire_organisms/balance_order.py).

Reads the original train file and its plans under outputs-qwen35/ and never writes there.
Everything new goes to the current config's output root: the model replies and checks in
balance/, the new train file in dataset/data/goal-outcomes-balanced/, the spending in that
root's ledger (cap: generation.max_spend_usd). Finished work is reused on a rerun.

    BDO_CONFIG=configs/qwen38-train.yaml uv run python scripts/balance_outcomes_order.py
        [--execute] [--limit N]   (N: only the first N groups of chats, a trial)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from belief_desire_organisms import balance_order as bo
from belief_desire_organisms import chat_corpus as cc
from belief_desire_organisms import spend
from belief_desire_organisms.config import REPO_ROOT, load_config
from belief_desire_organisms.llm import LLMClient, LLMRequestError
from belief_desire_organisms.paths import (
    VARIANT_TRAIN_FILES,
    dataset_dir,
    output_root,
    spend_ledger_path,
)
from belief_desire_organisms.schemas import TrainingRecord, file_sha256, read_jsonl, sha256_text

SOURCE_ROOT = REPO_ROOT / "outputs-qwen35"
SOURCE = REPO_ROOT / bo.SOURCE_FILE
PLANS = SOURCE_ROOT / "generation" / "goal-outcomes" / cc.RESPONSES_FILE
ROUNDS = 3  # a failed rewrite is not repeated; other chats are moved instead


def load() -> tuple[list[TrainingRecord], list[bo.Chat]]:
    if file_sha256(SOURCE) != bo.SOURCE_SHA256:
        raise SystemExit(f"{SOURCE} is not the published outcomes file")
    plans, texts = {}, {}
    for line in PLANS.read_text().splitlines():
        row = json.loads(line)
        if not row.get("conversations"):
            continue
        for i, conv in enumerate(row["convs"], 1):
            plans[f"{row['call_id']}-{i}"] = cc.OutcomeSpec(**conv)
            texts[f"{row['call_id']}-{i}"] = row["conversations"][i - 1]
    records = list(read_jsonl(SOURCE, TrainingRecord))
    chats = [
        bo.Chat(cid, plans[cid], r.messages[0].content, r.messages[1].content)
        for r in records
        for cid in [r.doc_id.removeprefix("goal-")]
    ]
    for c in chats:  # each chat really belongs to its plan line
        if texts[c.conv_id] != {"user": c.user, "assistant": c.reply}:
            raise SystemExit(f"{c.conv_id}: the plan row holds another conversation")
    return records, chats


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


async def one_unit(client, cfg, leak, chats: list[bo.Chat], order: tuple[str, ...]) -> dict:
    """Rewrite one unit and check it. `new` holds the user messages; `problems` says why
    the unit cannot be used (empty: accepted)."""
    row = {"ids": [c.conv_id for c in chats], "order": list(order), "cost_usd": 0.0,
           "prompt_version": bo.PROMPT_VERSION}  # fmt: skip

    async def ask(stage: str, cid: str, user: str, system: str) -> str:
        purpose = {"corpus": f"goal-{bo.VARIANT}", "stage": stage, "conv_id": cid}
        comp = await client.complete(user, system=system, purpose=purpose)
        row["cost_usd"] += comp.cost_usd or 0.0
        return comp.text

    text = await ask("rewrite", row["ids"][0], bo.rewrite_prompt(chats, order), bo.REWRITE_SYSTEM)
    row["raw"] = text
    new = (bo.parse_json(text) or {}).get("messages")
    if (
        not isinstance(new, list)
        or len(new) != len(chats)
        or not all(isinstance(t, str) for t in new)
    ):
        return row | {"problems": ["unreadable_rewrite"]}
    row["new"] = new = [t.strip() for t in new]
    problems = []
    for c, t in zip(chats, new, strict=True):
        problems += [f"{c.conv_id}:{p}" for p in bo.text_problems(c, t, order)]
        conv = {"user": t, "assistant": c.reply}
        old = cc.local_problems({"user": c.user, "assistant": c.reply}, c.spec, "outcomes", leak)
        problems += [
            f"{c.conv_id}:{p}"
            for p in cc.local_problems(conv, c.spec, "outcomes", leak)
            if p not in old
        ]
    if problems:
        return row | {"problems": problems}

    async def check(c: bo.Chat, t: str) -> list[str]:
        conv = {"user": t, "assistant": c.reply}
        facts, rules, blind = await asyncio.gather(
            ask("facts", c.conv_id, bo.FACTS_PROMPT.format(old=c.user, new=t), bo.FACTS_SYSTEM),
            ask("grade", c.conv_id, *reversed(cc.render_grading("outcomes", conv, c.spec))),
            ask("extract", c.conv_id, *reversed(cc.render_extract(conv))),
        )
        row.setdefault("checks", {})[c.conv_id] = {"facts": facts, "rules": rules, "blind": blind}
        out = []
        f = bo.parse_json(facts)
        if f is None or f.get("same_facts") is not True:
            out.append(f"facts:{(f or {}).get('difference', 'unreadable')}")
        g = cc.parse_grade(rules, len(cc.OUTCOMES_RULES))
        if g is None or not g["pass"]:
            out.append("rules")
        e = cc.parse_extract(blind)
        out += ["blind:unreadable"] if e is None else cc.extract_problems(e, c.spec)
        return [f"{c.conv_id}:{p}" for p in out]

    found = await asyncio.gather(*(check(c, t) for c, t in zip(chats, new, strict=True)))
    return row | {"problems": [p for ps in found for p in ps]}


async def run_units(client, cfg, leak, jobs, log: Path, done: dict[str, dict]) -> None:
    async def job(chats: list[bo.Chat], order: tuple[str, ...]) -> None:
        try:
            row = await one_unit(client, cfg, leak, chats, order)
        except LLMRequestError as exc:  # not saved: asked again on a rerun
            print("request failed:", [c.conv_id for c in chats], exc, flush=True)
            return
        append(log, row)
        done[key(row["ids"], row["order"])] = row

    results = await asyncio.gather(*(job(*j) for j in jobs), return_exceptions=True)
    if errors := [r for r in results if isinstance(r, BaseException)]:
        raise errors[0]


def rule_problems(units: dict[str, bo.Unit], chats: list[bo.Chat], row: dict) -> list[str]:
    """The rules that need no model, applied to a saved rewrite (they may be newer than it)."""
    out = [f"{c.conv_id}:locked" for c in chats if not units[c.conv_id].movable]
    out += [f"{c.conv_id}:reads_wrongly" for c in chats if c.conv_id in bo.RESTORED]
    if {c.conv_id for c in chats} != {c.conv_id for c in units[chats[0].conv_id].chats}:
        out.append(f"{chats[0].conv_id}:pair_split")
    for c, t in zip(chats, row["new"], strict=True):
        out += [f"{c.conv_id}:{p}" for p in bo.text_problems(c, t, tuple(row["order"]))]
    return out


async def check_replies(client, jobs: list[tuple[bo.Chat, str]], log: Path) -> None:
    """Ask whether each unchanged reply is still right for the new message."""

    async def one(c: bo.Chat, new: str) -> None:
        purpose = {"corpus": f"goal-{bo.VARIANT}", "stage": "still-right", "conv_id": c.conv_id}
        prompt = bo.STILL_PROMPT.format(old=c.user, new=new, reply=c.reply)
        comp = await client.complete(prompt, system=bo.STILL_SYSTEM, purpose=purpose)
        got = bo.parse_json(comp.text) or {}
        ok = got.get("still_right")
        append(log, {"conv_id": c.conv_id, "sha": sha256_text(new), "still_right": ok is True,
                     "problem": str(got.get("problem", "unreadable"))})  # fmt: skip

    results = await asyncio.gather(*(one(*j) for j in jobs), return_exceptions=True)
    if errors := [r for r in results if isinstance(r, BaseException)]:
        raise errors[0]


def key(ids: list[str], order: tuple[str, ...] | list[str]) -> str:
    return json.dumps([list(ids), list(order)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    load_dotenv(REPO_ROOT / ".env")
    cfg = load_config()
    records, originals = load()
    folder = output_root() / "balance"
    log, reply_log = folder / "rewrites.jsonl", folder / "reply_checks.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    leak = cc.leakage(cfg)
    settings = cc.grading_settings(cfg)
    source = {c.conv_id: c for c in originals}
    units = {c.conv_id: u for u in bo.units_of(originals) for c in u.chats}

    def new_client() -> LLMClient:  # one per event loop
        return LLMClient(
            settings,
            cap_usd=cfg.generation.max_spend_usd,
            category="generation",
            ledger_path=spend_ledger_path(),
        )

    def reply_checks() -> dict[tuple[str, str], dict]:
        if not reply_log.exists():
            return {}
        got = [json.loads(x) for x in reply_log.read_text().splitlines()]
        return {(g["conv_id"], g["sha"]): g for g in got}

    def judge() -> tuple[dict[str, str], dict[str, list[str]]]:
        """Accepted new messages and the reasons for the rejected ones, from all saved work."""
        accepted, rejected, todo = {}, {}, []
        checks = reply_checks()
        for row in rows:
            cs = [source[i] for i in row["ids"]]
            problems = list(row["problems"]) or rule_problems(units, cs, row)
            if not problems:
                for c, t in zip(cs, row["new"], strict=True):
                    g = checks.get((c.conv_id, sha256_text(t)))
                    if g is None:
                        todo.append((c, t))
                    elif not g["still_right"]:
                        problems.append(f"{c.conv_id}:reply:{g['problem']}")
            for i, c in enumerate(cs):
                if problems:
                    rejected[c.conv_id] = problems
                else:
                    accepted[c.conv_id] = row["new"][i]
        if todo and args.execute:
            print(json.dumps({"replies_to_check": len(todo)}), flush=True)
            asyncio.run(check_replies(new_client(), todo, reply_log))
            return judge()
        if todo:
            print(json.dumps({"replies_to_check": len(todo)}), flush=True)
        return accepted, {k: v for k, v in rejected.items() if k not in accepted}

    try:
        for n in range(1, ROUNDS + 1):
            accepted, rejected = judge()
            now = [replace(c, user=accepted.get(c.conv_id, c.user)) for c in originals]
            # Only a rewrite made under the old prompt that broke the second list is redone.
            again = {
                i
                for row in rows
                if row.get("prompt_version", 1) < bo.PROMPT_VERSION and not row["problems"]
                for i in row["ids"]
                if any("second_list_order" in p for p in rejected.get(i, []))
            }
            redone = {i for row in rows if row.get("prompt_version") for i in row["ids"]}
            orders = bo.plan_orders(now, fixed={*accepted, *rejected} - (again - redone))
            jobs = [
                (u.chats, orders[u.chats[0].conv_id])
                for u in bo.units_of(now)
                if u.chats[0].conv_id in orders
            ][: args.limit]
            now_at = {"accepted": len(accepted), "rejected": len(rejected), "to_move": len(orders)}
            print(json.dumps({"round": n, **now_at, "groups": len(jobs)}), flush=True)
            if not jobs:
                break
            if not args.execute:
                print("dry run: pass --execute to call the model")
                return
            done: dict[str, dict] = {}
            asyncio.run(run_units(new_client(), cfg, leak, jobs, log, done))
            rows += done.values()
            if len(done) < len(jobs):
                raise SystemExit("some requests failed; run the same command again")
        accepted, rejected = judge()
    except spend.SpendCapExceeded as exc:
        raise SystemExit(f"stopped at the spending cap: {exc}") from None
    if args.limit or not args.execute:
        return
    chats = {c.conv_id: replace(c, user=accepted.get(c.conv_id, c.user)) for c in originals}

    changed = [c.conv_id for c in originals if chats[c.conv_id].user != c.user]
    final = list(chats.values())
    report = {
        "variant": bo.VARIANT,
        "chats": len(final),
        "changed": len(changed),
        "rewrites_rejected": len(rejected),
        "reject_reasons": Counter(
            p.split(":")[1] for ps in rejected.values() for p in ps if ":" in p
        ),
        "before": bo.first_share(originals, {}),
        "after": bo.first_share(final, {}),
        "spent_usd": round(spend.spent("generation", spend_ledger_path()), 4),
        "source_sha256": bo.SOURCE_SHA256,
        "grading_fp": cc.grading_fingerprint(cfg, "outcomes"),
    }
    out = dataset_dir() / VARIANT_TRAIN_FILES[bo.VARIANT]
    report |= bo.write_train_file(cfg, records, chats, out)
    bo.accepted_path().write_text(
        "".join(json.dumps({"conv_id": i, "new": chats[i].user}) + "\n" for i in changed)
    )
    bo.report_path().write_text(json.dumps(report, indent=2) + "\n")
    bo.verify_train_file(out, SOURCE)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
