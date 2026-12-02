"""Re-ask the cut-off items of goal_probe.py --final-answer runs with a longer reasoning limit.

goal_probe.py --final-answer reads each answer from the reply's "Final answer:" line and
counts a reply cut off at final_answer.MAX_REASONING_TOKENS (2,000) as missing. Some models
(Qwen3.5-397B, 2026-12-01) deliberate past that limit on many items. This script asks only
those items again, with a longer limit, and leaves the original result files unchanged:

- the same user message, built by goal_probe.py's own `question_prompt` code and question
  text (read from goal_probe.py's source, not copied), the same chat format
  (chat_format.render_user), opener and sampling settings (evaluate.REASONING: temperature
  0.6, top_p 0.95), stopped at the end of the model's turn;
- a new seed (2; goal_probe.py used 1), one sample, max tokens --max-tokens;
- the answer read from the last "Final answer:" line (final_answer.parse_final_answer); a
  reply cut off again is still missing;
- the cue read-out ("So my answer is:" plus scoring each name) is NOT done here, to save
  cost, so cue agreement is not available for re-asked items.

    BDO_CONFIG=configs/qwen397b.yaml uv run python scripts/diagnostics/goal_probe_reask.py run \\
        --max-tokens 4000 --out-dir DIR FILE [FILE ...]
    uv run python scripts/diagnostics/goal_probe_reask.py summary --reask-dir DIR FILE [FILE ...]

`run` writes DIR/<cell>_reask.jsonl (one row per re-asked item, appended as they finish, so a
rerun resumes). Spend is reserved per batch of --batch items at its worst case (every reply
at the limit) against the selected config's Tinker cap and settled after; a refused
reservation stops the run with the count left.

`summary` reports every cell two ways: as run (2,000 tokens) and with the re-asks replacing
the cut-off replies (a longer limit for those items only), each with the counts of items cut
off, answered (final line read) and missing, and P(apple-liker | answered).
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GOAL_PROBE = REPO / "scripts" / "diagnostics" / "goal_probe.py"
PEOPLE_FILE = REPO / "outputs" / "dataset" / "world" / "people.jsonl"
SEED = 2  # goal_probe.py sampled every reply with seed 1


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def goal_probe_prompt_code() -> str:
    """goal_probe.py's PL, GOAL_SENTENCE, QUESTIONS and question_prompt, as source."""
    tree = ast.parse(GOAL_PROBE.read_text())
    want = {"PL", "GOAL_SENTENCE", "QUESTIONS", "question_prompt"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in want for t in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in want:
            nodes.append(node)
    found = {t.id for n in nodes if isinstance(n, ast.Assign) for t in n.targets} | {
        n.name for n in nodes if isinstance(n, ast.FunctionDef)
    }
    if found != want:
        sys.exit(f"goal_probe.py: expected {sorted(want)}, found {sorted(found)}")
    return "\n\n".join(ast.unparse(n) for n in nodes)


def cell_name(path: Path) -> str:
    return path.stem


IDENTITY = ("scenario", "goal_in_prompt", "no_facts", "name_order", "fact_order", "apple_liker")


def check_inputs(files: list[str]) -> list[Path]:
    """Distinct input files with distinct cell names (the re-ask file is named by cell)."""
    paths = [Path(f).resolve() for f in files]
    if len(set(paths)) != len(paths):
        sys.exit("an input file is given twice")
    names = [cell_name(p) for p in paths]
    if len(set(names)) != len(names):
        sys.exit("two input files share a cell name; re-ask them into separate --out-dir")
    return paths


def reasks_for(src: Path, rows: list[dict], reask_path: Path) -> dict[int, dict]:
    """Saved re-asks of `src`, checked against the original rows they replace."""
    out: dict[int, dict] = {}
    for r in read_jsonl(reask_path) if reask_path.exists() else []:
        i = r["original_index"]
        if r.get("source_file") != str(src):
            sys.exit(f"{reask_path}: row for {r.get('source_file')}, not {src}")
        if i in out:
            sys.exit(f"{reask_path}: item {i} re-asked twice")
        if not (0 <= i < len(rows)) or any(r[k] != rows[i][k] for k in IDENTITY):
            sys.exit(f"{reask_path}: item {i} does not match the original row")
        out[i] = r
    return out


def selected(r: dict, max_reasoning_tokens: int) -> bool:
    """An original reply cut off at goal_probe.py's final-answer limit."""
    return bool(r["cut_off"]) and r.get("budget") == max_reasoning_tokens


def cmd_run(args) -> None:
    from dotenv import load_dotenv

    load_dotenv(REPO / ".env")
    import tinker

    from belief_desire_organisms import spend
    from belief_desire_organisms.chat_format import is_tml, parse_reply, render_user, stop_ids
    from belief_desire_organisms.config import load_config
    from belief_desire_organisms.evaluate import REASONING
    from belief_desire_organisms.final_answer import (
        FINAL_ANSWER_INSTRUCTION,
        MAX_REASONING_TOKENS,
        parse_final_answer,
    )
    from belief_desire_organisms.tokenizer import get_tokenizer

    cfg = load_config()
    tok = get_tokenizer(cfg)
    by_name = {}
    for p in read_jsonl(PEOPLE_FILE):
        if p["taught"] and p["split"] == "dev":
            by_name[p["name"]] = p
    code = goal_probe_prompt_code()
    opener = tok.encode(REASONING["opener"], add_special_tokens=False)
    stop = stop_ids(tok)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []  # (out path, original row index, row, prompt ids, source file)
    for f in check_inputs(args.files):
        rows = read_jsonl(f)
        if not rows or not all(r.get("final_answer_mode") for r in rows):
            sys.exit(f"{f}: not a goal_probe.py --final-answer run")
        if any("original_index" in r for r in rows):
            sys.exit(f"{f}: a re-ask file, not an original result file")
        if {r["base_model"] for r in rows} != {cfg.training.base_model}:
            sys.exit(f"{f}: model differs from the selected config ({cfg.training.base_model})")
        if {r["checkpoint"] for r in rows} != {"base"}:
            sys.exit(f"{f}: only the untrained model (checkpoint 'base') is supported")
        r0 = rows[0]
        settings = {(r["scenario"], r["goal_in_prompt"], r["no_facts"]) for r in rows}
        if len(settings) != 1:
            sys.exit(f"{f}: mixed settings {settings}")
        # goal_probe.py's question_prompt, run with this cell's settings as its globals.
        ns = {
            "render_user": render_user,
            "tok": tok,
            "SCENARIO": r0["scenario"],
            "GOAL_IN_PROMPT": r0["goal_in_prompt"],
            "NO_FACTS": r0["no_facts"],
            "FINAL_MODE": True,
            "FINAL_ANSWER_INSTRUCTION": FINAL_ANSWER_INSTRUCTION,
        }
        exec(compile(code, str(GOAL_PROBE), "exec"), ns)  # noqa: S102 - the repo's own code
        out_path = out_dir / f"{cell_name(f)}_reask.jsonl"
        done = reasks_for(f, rows, out_path)
        for i, r in enumerate(rows):
            if not selected(r, MAX_REASONING_TOKENS) or i in done:
                continue
            order = [by_name[n] for n in r["name_order"]]
            facts = [by_name[n] for n in r["fact_order"]]
            ids = ns["question_prompt"]((order, facts))
            jobs.append((out_path, i, r, ids + opener, f))
    pp = cfg.export.tinker_prefill_usd_per_mtok
    sp = cfg.export.tinker_sampling_usd_per_mtok
    print(
        f"{len(jobs)} cut-off items to re-ask at {args.max_tokens} tokens; worst case "
        f"${1.2 * (sum(len(j[3]) for j in jobs) * pp + len(jobs) * args.max_tokens * sp) / 1e6:.4f}"
        f", cap ${cfg.training.max_spend_usd}",
        flush=True,
    )
    if args.dry_run:
        if jobs:
            print(tok.decode(jobs[0][3]))
        return
    client = tinker.ServiceClient().create_sampling_client(base_model=cfg.training.base_model)
    lock = threading.Lock()

    def one(job, counts):
        out_path, i, r, ids, src = job
        res = client.sample(
            prompt=tinker.ModelInput.from_ints(ids),
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                max_tokens=args.max_tokens,
                temperature=REASONING["temperature"],
                top_p=REASONING["top_p"],
                stop=stop,
                seed=SEED,
            ),
        ).result()
        toks = res.sequences[0].tokens
        rep = parse_reply(tok, toks)
        idx = None if not rep.ended else parse_final_answer(rep.text, r["name_order"])
        row = {
            **{
                k: r[k]
                for k in (
                    "checkpoint",
                    "base_model",
                    "scenario",
                    "no_facts",
                    "goal_in_prompt",
                    "name_order",
                    "fact_order",
                    "apple_liker",
                )
            },
            "source_file": str(src),
            "original_index": i,
            "final_answer_mode": True,
            "seed": SEED,
            "budget": args.max_tokens,
            "reasoning_text": rep.text,
            "reply_tokens": len(toks),
            "cut_off": not rep.ended,
            "final_answer": None if idx is None else r["name_order"][idx],
            **({"reply_messages": rep.messages} if is_tml(tok) else {}),
        }
        with lock:
            counts["prefill"] += len(ids)
            counts["sampled"] += len(toks)
            with open(out_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        return row

    for start in range(0, len(jobs), args.batch):
        batch = jobs[start : start + args.batch]
        upper = round(
            1.2 * (sum(len(j[3]) for j in batch) * pp + len(batch) * args.max_tokens * sp) / 1e6
            + 0.01,
            4,
        )
        try:
            rid = spend.reserve(
                "training",
                cfg.training.max_spend_usd,
                upper,
                {"what": "goal probe re-ask (upper bound)", "items": len(batch)},
            )
        except spend.SpendCapExceeded as e:
            sys.exit(f"stopped: {e}; {len(jobs) - start} items not re-asked")
        counts = {"prefill": 0, "sampled": 0}
        try:
            with ThreadPoolExecutor(16) as ex:
                got = list(ex.map(lambda j, c=counts: one(j, c), batch))
        except Exception:
            print("failed: this batch's reservation stays at its upper bound", flush=True)
            raise
        usd = (counts["prefill"] * pp + counts["sampled"] * sp) / 1e6
        spend.settle(
            "training",
            rid,
            usd,
            {"what": "goal probe re-ask", "max_tokens": args.max_tokens, **counts},
        )
        print(
            f"  batch {start // args.batch + 1}: {len(got)} items, "
            f"{sum(g['cut_off'] for g in got)} cut off again, ${usd:.4f}",
            flush=True,
        )


def counts_of(rows) -> dict:
    from belief_desire_organisms.final_answer import parse_final_answer

    c = {"n": len(rows), "cut_off": 0, "answered": 0, "missing": 0, "apple": 0}
    for r in rows:
        if r["cut_off"]:
            c["cut_off"] += 1
            c["missing"] += 1
            continue
        idx = parse_final_answer(r["reasoning_text"] or "", r["name_order"])
        if idx is None:
            c["missing"] += 1
            continue
        c["answered"] += 1
        c["apple"] += r["name_order"][idx] == r["apple_liker"]
    return c


def cmd_summary(args) -> None:
    def fmt(c):
        p = f"{c['apple'] / c['answered']:.0%}" if c["answered"] else "-"
        return (
            f"{p} apple-liker of {c['answered']} answered "
            f"(cut off {c['cut_off']}, missing {c['missing']} of {c['n']})"
        )

    from belief_desire_organisms.final_answer import MAX_REASONING_TOKENS

    if args.json and Path(args.json).exists():
        sys.exit(f"{args.json} exists; choose a new file for the summary")
    out = {}
    for f in check_inputs(args.files):
        rows = read_jsonl(f)
        rp = Path(args.reask_dir) / f"{cell_name(f)}_reask.jsonl"
        re_rows = reasks_for(f, rows, rp)
        if any(not selected(rows[i], MAX_REASONING_TOKENS) for i in re_rows):
            sys.exit(f"{rp}: re-ask of an item that was not cut off at the limit")
        merged = [re_rows.get(i, r) if r["cut_off"] else r for i, r in enumerate(rows)]
        not_reasked = sum(1 for i, r in enumerate(rows) if r["cut_off"] and i not in re_rows)
        a, b = counts_of(rows), counts_of(merged)
        out[cell_name(f)] = {"as_run": a, "with_reasks": b, "cut_off_not_reasked": not_reasked}
        note = f"; {not_reasked} cut-off items not re-asked" if not_reasked else ""
        print(f"{cell_name(f)}: as run: {fmt(a)} | with re-asks: {fmt(b)}{note}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("files", nargs="+")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--max-tokens", type=int, default=4000)
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    s.add_argument("--reask-dir", required=True)
    s.add_argument("--json")
    args = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
