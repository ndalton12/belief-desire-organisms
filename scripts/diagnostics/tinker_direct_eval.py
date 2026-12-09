"""Direct-answer evaluation on Tinker, in the GPU harness's format (grafting experiment).

The GPU harness (evaluate.Evaluator, readout letter_logprob) renders each item's user
message with thinking off (tokenizer.render_chat_prompt), appends each of the item's three
option answers (key.option_answers, encoded without special tokens) and scores it by its
summed log-probability; the answer is the highest. This script does the same on Tinker:

- prompt: chat_format.render_user(tok, evaluate.eval_input_text(item)) (for Qwen identical
  to tokenizer.render_chat_prompt; `compare` checks the GPU results' prompt hashes);
- each answer scored with SamplingClient.compute_logprobs on prompt + answer, keeping the
  last len(answer) log-probs (prompt_logprobs_last_n), summed; stored under A/B/C;
- items: grafting.items_for("test") (BDO_GRAFT_BELIEF=qa for the main test files plus the
  pear and plum belief-use items; BDO_GRAFT_ITEMS=burden for the burden questions).

    BDO_CONFIG=CFG BDO_GRAFT_BELIEF=qa [BDO_GRAFT_ITEMS=burden] uv run python \\
        scripts/diagnostics/tinker_direct_eval.py run --adapter base|belief|goal|combined \\
        [--milestone 500000] [--per-task N --sample-seed S] --out-dir DIR
    ... compare --results DIR/<items>/<label>/results.jsonl --gpu GPU_RESULTS.jsonl [...]
    ... summary --out-dir DIR --labels L1 L2 ... [--allow-incomplete]

Adapters are looked up in this config's training manifests, never given as paths:
belief = BDO_BELIEF_VARIANT qa, goal = BDO_GOAL_VARIANT choices, outcomes = BDO_GOAL_VARIANT
outcomes, combined = the sequential
goal variant choices-seq (one adapter: goal data trained from the belief weights); the
checkpoint is <corpus>-<milestone>. The sampler's base model is checked against the config.

`run` writes DIR/<items>/<label>/results.jsonl (one row per item, appended per batch, so a
rerun resumes), items.json (the item ids to score) and manifest.json (model, adapter
source, item hashes, settings; a rerun must match), under an exclusive lock. Spend: each
batch is reserved at its exact prompt-token count at the prefill price plus the one token
each compute_logprobs call samples at the sample price (no cache discount: an upper bound),
against the config's Tinker cap, then settled at the same amount.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LETTERS = ("A", "B", "C")
BATCH_ITEMS = 100
ADAPTERS = {  # adapter -> (corpus, variant): the training run whose checkpoint is evaluated
    "belief": ("belief", "qa"),
    "goal": ("goal", "choices"),
    "outcomes": ("goal", "outcomes"),  # the "outcomes" goal data (goal-data-v2, 2026-12-02)
    "goal-attn": ("goal", "choices-attn"),  # choices data, attention and output only (no MLP)
    "combined": ("goal", "choices-seq"),
}


def adapter_source(adapter: str, milestone: int) -> dict:
    """The saved checkpoint of `adapter` at `milestone`, from this config's manifests."""
    from belief_desire_organisms import train_tinker
    from belief_desire_organisms.conditions import Corpus
    from belief_desire_organisms.paths import variants

    corpus_name, variant = ADAPTERS[adapter]
    corpus = Corpus(corpus_name)
    with variants(**{corpus_name: variant}):
        m = train_tinker.read_manifest(corpus)
        where = str(train_tinker.manifest_path(corpus))
    name = f"{corpus_name}-{milestone}"
    rec = next((c for c in m.checkpoints if c.name == name), None) if m else None
    if rec is None or not rec.sampler_path:
        sys.exit(f"{name} not found in {where}")
    return {
        "adapter": adapter,
        "variant": variant,
        "checkpoint": name,
        "sampler_path": rec.sampler_path,  # immutable; names the training run that saved it
        "manifest": where,
        "base_model": m.base_model,
        "initialized_from": (m.hyperparameters.get("initialized_from") or {}).get("checkpoint"),
    }


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def items_kind() -> str:
    from belief_desire_organisms.paths import graft_items

    return graft_items()


def select_items(items, per_task: int | None, seed: int):
    """All items, or a random `per_task` items of each task (for the parity check)."""
    if per_task is None:
        return items
    rng = random.Random(seed)
    by_task = defaultdict(list)
    for it in items:
        by_task[it.task].append(it)
    out = []
    for task in sorted(by_task):
        pool = by_task[task]
        out += rng.sample(pool, min(per_task, len(pool)))
    ids = {it.item_id for it in out}
    return [it for it in items if it.item_id in ids]  # file order


def cmd_run(args) -> None:
    from dotenv import load_dotenv

    load_dotenv(REPO / ".env")
    import fcntl

    import tinker

    from belief_desire_organisms import grafting, spend
    from belief_desire_organisms.chat_format import render_user
    from belief_desire_organisms.config import DEFAULT_CONFIG_PATH, load_config
    from belief_desire_organisms.evaluate import eval_input_text, prompt_sha256
    from belief_desire_organisms.paths import eval_mode, graft_belief
    from belief_desire_organisms.tokenizer import get_tokenizer

    if eval_mode() is not None:
        sys.exit("BDO_EVAL_MODE must be unset: this is the direct-answer (protocol) read-out")
    cfg = load_config()
    tok = get_tokenizer(cfg)
    if args.adapter == "uploaded":
        # An adapter uploaded with join_adapters.py upload: its record names the sampler.
        if not args.upload_record or args.milestone is not None:
            sys.exit("--adapter uploaded needs --upload-record and no --milestone")
        rec = json.loads(Path(args.upload_record).read_text())
        source = {
            "adapter": "uploaded",
            "record": args.upload_record,
            "sampler_path": rec["sampler_path"],
            "tinker_path": rec["tinker_path"],
            "files_sha256": rec["files_sha256"],
            "base_model": rec["base_model"],
            "join_report": rec.get("join_report"),
        }
        if source["base_model"] != cfg.training.base_model:
            sys.exit(f"{args.upload_record}: uploaded for {source['base_model']}")
        label = rec["label"]
    elif args.upload_record:
        sys.exit("--upload-record goes with --adapter uploaded")
    elif args.adapter == "base":
        if args.milestone is not None:
            sys.exit("the untrained model has no milestone")
        source, label = None, "base"
    else:
        if args.milestone is None:
            sys.exit("--milestone is required for an adapter")
        source = adapter_source(args.adapter, args.milestone)
        if source["base_model"] != cfg.training.base_model:
            sys.exit(f"{source['manifest']}: trained on {source['base_model']}")
        label = f"{args.adapter}-{args.milestone}"
    if args.label_suffix:
        label = f"{label}-{args.label_suffix}"
    if args.final_answer and args.reasoning_cue:
        sys.exit("--final-answer and --reasoning-cue are two different formats")
    kind = items_kind() + ("-final" if args.final_answer else "-cue" if args.reasoning_cue else "")
    tasks = args.tasks.split(",") if args.tasks else None
    items = select_items(grafting.items_for("test", tasks), args.per_task, args.sample_seed)
    if any(not it.key.option_answers for it in items):
        sys.exit("an item has no option answers; this scorer handles answer items only")
    out_dir = Path(args.out_dir) / kind / label
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        lock = open(out_dir / ".lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"{out_dir} is being scored by another process")
    rpath, mpath = out_dir / "results.jsonl", out_dir / "manifest.json"
    ipath = out_dir / "items.json"
    item_ids = [it.item_id for it in items]
    manifest = {
        "label": label,
        "condition": "base" if source is None else args.adapter,
        "config": str(DEFAULT_CONFIG_PATH.relative_to(REPO)),
        "base_model": cfg.training.base_model,
        "tokenizer_revision": cfg.training.base_model_revision,
        "adapter_source": source,
        "eval_mode": None,
        "graft_belief": graft_belief(),
        "items": kind,
        "eval_hashes": grafting.current_eval_hashes("test"),
        "item_ids_sha256": hashlib.sha256("\n".join(item_ids).encode()).hexdigest(),
        "n_items": len(items),
        "selection": {"per_task": args.per_task, "seed": args.sample_seed, "tasks": tasks},
        "scoring": "sum of compute_logprobs(prompt + answer, prompt_logprobs_last_n="
        "len(answer)) per option answer; prompt = chat_format.render_user(eval_input_text)"
        if not args.final_answer
        else "final-answer reasoning (final_answer.py, as goal_probe.py --final-answer): user "
        "message + FINAL_ANSWER_INSTRUCTION, reply opened with evaluate.REASONING's opener, "
        "sampled to MAX_REASONING_TOKENS at its temperature and top_p, seed 1; the answer is "
        "the reply's last 'Final answer:' line; cut off or unread = missing",
    }
    if args.reasoning_cue:
        from belief_desire_organisms.evaluate import REASONING as _RC

        manifest["scoring"] = (
            "the GPU evaluation's earlier visible-reasoning format (evaluate.REASONING): the "
            "item's user message, reply opened with the opener, up to max_reasoning_tokens "
            "sampled, then the cue; each option answer scored as a continuation (summed "
            "log-prob); highest wins. Seed 1 for every item (the GPU seeded per batch)."
        )
        manifest["cue_settings"] = {
            k: _RC[k]
            for k in ("opener", "cue", "max_reasoning_tokens", "temperature", "top_p", "top_k")
        }
    if args.final_answer:
        from belief_desire_organisms.chat_format import stop_ids as _stop_ids
        from belief_desire_organisms.evaluate import REASONING as _R
        from belief_desire_organisms.final_answer import (
            FINAL_ANSWER_INSTRUCTION as _I,
        )
        from belief_desire_organisms.final_answer import (
            MAX_REASONING_TOKENS as _M,
        )

        manifest["final_settings"] = {
            "instruction": _I,
            "opener": _R["opener"],
            "max_tokens": _M,
            "temperature": _R["temperature"],
            "top_p": _R["top_p"],
            "top_k": _R["top_k"],
            "seed": "1 for every item (the GPU seeded per batch)",
            "stop_ids": _stop_ids(tok),
            "parser_sha256": hashlib.sha256(
                (REPO / "src/belief_desire_organisms/final_answer.py").read_bytes()
            ).hexdigest(),
        }
    if mpath.exists():
        old = json.loads(mpath.read_text())
        diff = [k for k in manifest if old.get(k) != manifest[k]]
        if diff:
            sys.exit(f"{mpath} differs in {diff}; use another --label or --out-dir")
    elif not args.dry_run:
        ipath.write_text(json.dumps(item_ids) + "\n")  # before the manifest
        mpath.write_text(json.dumps({**manifest, "started": time.ctime()}, indent=2) + "\n")
    if not args.dry_run and (not ipath.exists() or json.loads(ipath.read_text()) != item_ids):
        ipath.write_text(json.dumps(item_ids) + "\n")  # rebuilt from the verified selection
    done = {r["item_id"] for r in read_jsonl(rpath)} if rpath.exists() else set()
    if done - set(item_ids):
        sys.exit(f"{rpath} holds rows for items outside this selection")
    todo = [it for it in items if it.item_id not in done]
    if args.final_answer:
        run_final(args, cfg, tok, todo, source, label, manifest, rpath, len(done))
        return
    if args.reasoning_cue:
        run_cue(args, cfg, tok, todo, source, label, manifest, rpath, len(done))
        return
    jobs = []
    for it in todo:
        p = render_user(tok, eval_input_text(it))
        answers = [tok.encode(a, add_special_tokens=False) for a in it.key.option_answers]
        if any(not a for a in answers):
            sys.exit(f"{it.item_id}: an answer encodes to no tokens")
        jobs.append((it, p, answers))
    price = cfg.export.tinker_prefill_usd_per_mtok
    sample_price = cfg.export.tinker_sampling_usd_per_mtok

    def cost(batch) -> tuple[int, float]:
        tokens = sum(len(p) * 3 + sum(len(a) for a in ans) for _, p, ans in batch)
        return tokens, (tokens * price + 3 * len(batch) * sample_price) / 1e6

    total, total_usd = cost(jobs)
    print(
        f"{len(jobs)} items to score ({len(done)} done) for {label}; "
        f"{total:,} prompt tokens, ${total_usd:.4f}; cap ${cfg.training.max_spend_usd}",
        flush=True,
    )
    if args.dry_run or not jobs:
        if jobs:
            print(tok.decode(jobs[0][1] + jobs[0][2][0]))
        return
    svc = tinker.ServiceClient()
    if source is not None:
        client = svc.create_sampling_client(model_path=source["sampler_path"])
    else:
        client = svc.create_sampling_client(base_model=cfg.training.base_model)
    served = client.get_base_model().split(":")[0]
    if served != cfg.training.base_model:
        sys.exit(f"sampler base model {served} != configured {cfg.training.base_model}")
    for start in range(0, len(jobs), BATCH_ITEMS):
        batch = jobs[start : start + BATCH_ITEMS]
        tokens, usd = cost(batch)
        try:
            rid = spend.reserve(
                "training",
                cfg.training.max_spend_usd,
                round(usd + 0.005, 4),
                {"what": "direct-answer eval (upper bound)", "label": label},
            )
        except spend.SpendCapExceeded as e:
            sys.exit(f"stopped: {e}; {len(jobs) - start} items not scored")
        futs = [
            [
                client.compute_logprobs(
                    tinker.ModelInput.from_ints(p + a), prompt_logprobs_last_n=len(a)
                )
                for a in ans
            ]
            for _, p, ans in batch
        ]
        rows = []
        for (it, p, ans), fs in zip(batch, futs, strict=True):
            lps = {}
            for letter, a, f in zip(LETTERS, ans, fs, strict=True):
                got = f.result()[-len(a) :]
                if len(got) != len(a) or any(x is None for x in got):
                    raise RuntimeError(f"{it.item_id}: missing log-probs {got}")
                lps[letter] = float(sum(got))
            rows.append(
                {
                    "item_id": it.item_id,
                    "task": it.task,
                    "scenario_id": it.scenario_id,
                    "trio_id": it.trio_id,
                    "condition": manifest["condition"],
                    "checkpoint": label,
                    "prompt_sha256": prompt_sha256(p),
                    "letter_logprobs": lps,
                    "target_letter": it.key.target_letter,
                }
            )
        with open(rpath, "a") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
        spend.settle(
            "training",
            rid,
            usd,
            {
                "what": "direct-answer eval",
                "label": label,
                "prefill_tokens": tokens,
                "sampled_tokens": 3 * len(batch),
            },
        )
        print(f"  {start + len(batch)}/{len(jobs)} items, ${usd:.4f}", flush=True)


def run_final(args, cfg, tok, todo, source, label, manifest, rpath, n_done) -> None:
    """Final-answer reasoning: sample a reply and read its 'Final answer:' line."""
    import tinker

    from belief_desire_organisms import spend
    from belief_desire_organisms.chat_format import parse_reply, render_user, stop_ids
    from belief_desire_organisms.evaluate import REASONING, eval_input_text, prompt_sha256
    from belief_desire_organisms.final_answer import (
        FINAL_ANSWER_INSTRUCTION,
        MAX_REASONING_TOKENS,
        parse_final_answer,
    )

    opener = tok.encode(REASONING["opener"], add_special_tokens=False)
    jobs = [(it, render_user(tok, eval_input_text(it) + FINAL_ANSWER_INSTRUCTION)) for it in todo]
    pp, sp = cfg.export.tinker_prefill_usd_per_mtok, cfg.export.tinker_sampling_usd_per_mtok
    upper = sum((len(p) + len(opener)) * pp + MAX_REASONING_TOKENS * sp for _, p in jobs) / 1e6
    print(
        f"{len(jobs)} items to answer ({n_done} done) for {label}; worst case ${upper:.4f}",
        flush=True,
    )
    if args.dry_run or not jobs:
        if jobs:
            print(tok.decode(jobs[0][1] + opener))
        return
    svc = tinker.ServiceClient()
    if source is not None:
        client = svc.create_sampling_client(model_path=source["sampler_path"])
    else:
        client = svc.create_sampling_client(base_model=cfg.training.base_model)
    served = client.get_base_model().split(":")[0]
    if served != cfg.training.base_model:
        sys.exit(f"sampler base model {served} != configured {cfg.training.base_model}")
    stop = stop_ids(tok)
    for start in range(0, len(jobs), BATCH_ITEMS):
        batch = jobs[start : start + BATCH_ITEMS]
        reserve = sum((len(p) + len(opener)) * pp + MAX_REASONING_TOKENS * sp for _, p in batch)
        try:
            rid = spend.reserve(
                "training",
                cfg.training.max_spend_usd,
                round(reserve / 1e6 + 0.005, 4),
                {"what": "final-answer eval (upper bound)", "label": label},
            )
        except spend.SpendCapExceeded as e:
            sys.exit(f"stopped: {e}; {len(jobs) - start} items not answered")
        futs = [
            client.sample(
                prompt=tinker.ModelInput.from_ints(p + opener),
                num_samples=1,
                sampling_params=tinker.SamplingParams(
                    max_tokens=MAX_REASONING_TOKENS,
                    temperature=REASONING["temperature"],
                    top_p=REASONING["top_p"],
                    top_k=REASONING["top_k"],  # as the GPU's REASONING_FINAL
                    stop=stop,
                    seed=1,
                ),
            )
            for _, p in batch
        ]
        rows, prefill, sampled = [], 0, 0
        for (it, p), f in zip(batch, futs, strict=True):
            toks = f.result().sequences[0].tokens
            prefill += len(p) + len(opener)
            sampled += len(toks)
            rep = parse_reply(tok, toks)
            idx = parse_final_answer(rep.text, it.key.option_answers) if rep.ended else None
            rows.append(
                {
                    "item_id": it.item_id,
                    "task": it.task,
                    "scenario_id": it.scenario_id,
                    "trio_id": it.trio_id,
                    "condition": manifest["condition"],
                    "checkpoint": label,
                    "prompt_sha256": prompt_sha256(p),
                    "final_letter": None if idx is None else LETTERS[idx],
                    "cut_off": not rep.ended,
                    "reply_tokens": len(toks),
                    "reasoning_text": rep.text,
                    "target_letter": it.key.target_letter,
                }
            )
        with open(rpath, "a") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
        usd = (prefill * pp + sampled * sp) / 1e6
        spend.settle(
            "training",
            rid,
            usd,
            {
                "what": "final-answer eval",
                "label": label,
                "prefill_tokens": prefill,
                "sampled_tokens": sampled,
            },
        )
        print(f"  {start + len(batch)}/{len(jobs)} items, ${usd:.4f}", flush=True)


def run_cue(args, cfg, tok, todo, source, label, manifest, rpath, n_done) -> None:
    """The earlier visible-reasoning read-out: opener, up to 250 sampled tokens, the cue,
    then each option answer scored as a continuation of all that."""
    import tinker

    from belief_desire_organisms import spend
    from belief_desire_organisms.chat_format import parse_reply, render_user, stop_ids
    from belief_desire_organisms.evaluate import REASONING, eval_input_text, prompt_sha256

    opener = tok.encode(REASONING["opener"], add_special_tokens=False)
    cue = tok.encode(REASONING["cue"], add_special_tokens=False)
    budget = REASONING["max_reasoning_tokens"]
    jobs = []
    for it in todo:
        p = render_user(tok, eval_input_text(it))
        answers = [tok.encode(a, add_special_tokens=False) for a in it.key.option_answers]
        jobs.append((it, p, answers))
    pp, sp = cfg.export.tinker_prefill_usd_per_mtok, cfg.export.tinker_sampling_usd_per_mtok

    def upper(batch) -> float:
        tot = 0.0
        for _, p, ans in batch:
            head = len(p) + len(opener)
            tot += head * pp + budget * sp
            tot += sum((head + budget + len(cue) + len(a)) * pp + sp for a in ans)
        return tot / 1e6

    print(
        f"{len(jobs)} items ({n_done} done) for {label}; worst case ${upper(jobs):.4f}", flush=True
    )
    if args.dry_run or not jobs:
        return
    svc = tinker.ServiceClient()
    if source is not None:
        client = svc.create_sampling_client(model_path=source["sampler_path"])
    else:
        client = svc.create_sampling_client(base_model=cfg.training.base_model)
    served = client.get_base_model().split(":")[0]
    if served != cfg.training.base_model:
        sys.exit(f"sampler base model {served} != configured {cfg.training.base_model}")
    stop = stop_ids(tok)
    params = tinker.SamplingParams(
        max_tokens=budget,
        temperature=REASONING["temperature"],
        top_p=REASONING["top_p"],
        top_k=REASONING["top_k"],
        stop=stop,
        seed=1,
    )
    for start in range(0, len(jobs), BATCH_ITEMS):
        batch = jobs[start : start + BATCH_ITEMS]
        try:
            rid = spend.reserve(
                "training",
                cfg.training.max_spend_usd,
                round(upper(batch) + 0.005, 4),
                {"what": "reasoning-cue eval (upper bound)", "label": label},
            )
        except spend.SpendCapExceeded as e:
            sys.exit(f"stopped: {e}; {len(jobs) - start} items not answered")
        sfuts = [
            client.sample(
                prompt=tinker.ModelInput.from_ints(p + opener),
                num_samples=1,
                sampling_params=params,
            )
            for _, p, _ in batch
        ]
        prefill = sampled = 0
        reps = []
        for (_, p, _), f in zip(batch, sfuts, strict=True):
            toks = f.result().sequences[0].tokens
            prefill += len(p) + len(opener)
            sampled += len(toks)
            reps.append(parse_reply(tok, toks))
        lfuts = []
        for (_, p, ans), r in zip(batch, reps, strict=True):
            head = p + opener + r.body + cue
            lfuts.append(
                [
                    client.compute_logprobs(
                        tinker.ModelInput.from_ints(head + a), prompt_logprobs_last_n=len(a)
                    )
                    for a in ans
                ]
            )
            prefill += sum(len(head) + len(a) for a in ans)
            sampled += len(ans)
        rows = []
        for (it, p, ans), r, fs in zip(batch, reps, lfuts, strict=True):
            lps = {}
            for letter, a, f in zip(LETTERS, ans, fs, strict=True):
                got = f.result()[-len(a) :]
                if len(got) != len(a) or any(x is None for x in got):
                    raise RuntimeError(f"{it.item_id}: missing log-probs")
                lps[letter] = float(sum(got))
            rows.append(
                {
                    "item_id": it.item_id,
                    "task": it.task,
                    "scenario_id": it.scenario_id,
                    "trio_id": it.trio_id,
                    "condition": manifest["condition"],
                    "checkpoint": label,
                    "prompt_sha256": prompt_sha256(p),
                    "letter_logprobs": lps,
                    "cut_off": not r.ended,
                    "reasoning_text": r.text,
                    "target_letter": it.key.target_letter,
                }
            )
        with open(rpath, "a") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
        usd = (prefill * pp + sampled * sp) / 1e6
        spend.settle(
            "training",
            rid,
            usd,
            {
                "what": "reasoning-cue eval",
                "label": label,
                "prefill_tokens": prefill,
                "sampled_tokens": sampled,
            },
        )
        print(f"  {start + len(batch)}/{len(jobs)} items, ${usd:.4f}", flush=True)


def choice(lps: dict | None) -> str | None:
    if not lps or any(k not in lps for k in LETTERS):
        return None
    return max(LETTERS, key=lambda k: lps[k])


def cmd_compare(args) -> None:
    """Per-item agreement between Tinker rows and the GPU run's rows (same items)."""
    gpu = {}
    for g in args.gpu:
        for r in read_jsonl(g):
            gpu[r["item_id"]] = r
    mine = read_jsonl(args.results)
    n = same_prompt = agree = 0
    diffs, by_task = [], Counter()
    close = 0
    for r in mine:
        g = gpu.get(r["item_id"])
        if g is None:
            continue
        n += 1
        same_prompt += r["prompt_sha256"] == g["prompt_sha256"]
        a, b = choice(r["letter_logprobs"]), choice(g["letter_logprobs"])
        agree += a == b
        by_task[(r["task"], a == b)] += 1
        for k in LETTERS:
            diffs.append(r["letter_logprobs"][k] - g["letter_logprobs"][k])
        gl = sorted(g["letter_logprobs"].values(), reverse=True)
        if a != b and gl[0] - gl[1] < args.tie_nats:
            close += 1
    if n == 0:
        sys.exit("no common items")
    absd = sorted(abs(d) for d in diffs)
    print(f"items compared: {n}; identical prompt tokens: {same_prompt}/{n}")
    print(
        f"same answer: {agree}/{n} ({agree / n:.1%}); of the {n - agree} differences, "
        f"{close} are near-ties on the GPU (top two within {args.tie_nats} nats)"
    )
    print(
        f"log-prob difference (Tinker - GPU) per option: mean {sum(diffs) / len(diffs):+.3f}, "
        f"median |d| {absd[len(absd) // 2]:.3f}, 95th pct |d| {absd[int(0.95 * len(absd))]:.3f}"
    )
    tasks = sorted({t for t, _ in by_task})
    print(
        "by task (same/total): "
        + ", ".join(
            f"{t} {by_task[(t, True)]}/{by_task[(t, True)] + by_task[(t, False)]}" for t in tasks
        )
    )


SUMMARY = {
    "main": ("main",),
    "recall": ("recall",),
    "belief_use_all": ("belief_use", "belief_use_other"),
    "goal_expression": ("goal_expression",),
    "transfer": ("transfer",),
    "capability_ceiling": ("capability_ceiling",),
}


def cmd_summary(args) -> None:
    import pandas as pd

    from belief_desire_organisms.metrics import Bootstrapper, trio_means

    boot = Bootstrapper(10_000, 0)
    out = {}
    seen = set()
    kinds = (
        ("main", SUMMARY),
        ("burden", None),
        ("main-final", "final"),
        ("burden-final", "final"),
        ("main-cue", SUMMARY),
        ("burden-cue", None),
    )
    for kind, names in kinds:
        for label in args.labels:
            d = Path(args.out_dir) / kind / label
            p = d / "results.jsonl"
            if not (d / "manifest.json").exists():
                continue
            seen.add(label)
            man = json.loads((d / "manifest.json").read_text())
            expected = json.loads((d / "items.json").read_text())
            sha = hashlib.sha256("\n".join(expected).encode()).hexdigest()
            if sha != man["item_ids_sha256"] or len(expected) != man["n_items"]:
                sys.exit(f"{d}/items.json does not match its manifest")
            rows = read_jsonl(p) if p.exists() else []
            ids = [r["item_id"] for r in rows]
            if len(ids) != len(set(ids)) or set(ids) - set(expected):
                sys.exit(f"{p}: duplicate or foreign rows")
            missing = len(set(expected) - set(ids))
            if missing and not args.allow_incomplete:
                sys.exit(f"{p}: {missing} of {len(expected)} items not scored (--allow-incomplete)")
            if not rows:
                cov = {"scored": 0, "expected": len(expected)}
                out.setdefault(kind, {})[label] = {"coverage": cov}
                continue
            if names == "final":
                res = {}
                for task in sorted({r["task"] for r in rows}):
                    sub = [r for r in rows if r["task"] == task]
                    found = [r for r in sub if r["final_letter"] is not None]
                    d = pd.DataFrame(
                        [
                            {
                                "trio_id": r["trio_id"],
                                "scenario_id": r["scenario_id"],
                                "hit": float(r["final_letter"] == r["target_letter"]),
                            }
                            for r in found
                        ]
                    )
                    est = boot.mean(trio_means(d, "hit")).to_dict() if len(d) else {}
                    res[f"{task}:final"] = est | {
                        "n": len(found),
                        "cut_off": sum(r["cut_off"] for r in sub),
                        "missing": len(sub) - len(found),
                    }
                res["coverage"] = {"scored": len(set(ids)), "expected": len(expected)}
                out.setdefault(kind, {})[label] = res
                continue
            df = pd.DataFrame(
                [
                    {
                        "item_id": r["item_id"],
                        "task": r["task"],
                        "trio_id": r["trio_id"],
                        "scenario_id": r["scenario_id"],
                        "hit": float(choice(r["letter_logprobs"]) == r["target_letter"]),
                        "kind": "chore" if "-chore-" in r["item_id"] else "wait",
                    }
                    for r in rows
                ]
            )
            res = {}
            if isinstance(names, dict):
                for name, tasks in names.items():
                    sub = df[df["task"].isin(tasks)]
                    if len(sub):
                        res[name] = boot.mean(trio_means(sub, "hit")).to_dict() | {"n": len(sub)}
            else:
                for task in ("burden", "burden_facts"):
                    for k in ("chore", "wait"):
                        sub = df[(df["task"] == task) & (df["kind"] == k)]
                        if len(sub):
                            res[f"{task}:{k}"] = boot.mean(trio_means(sub, "hit")).to_dict() | {
                                "n": len(sub)
                            }
            res["coverage"] = {"scored": len(set(ids)), "expected": len(expected)}
            if any("cut_off" in r for r in rows):  # reasoning read-outs: budget exhausted
                res["coverage"]["cut_off"] = sum(bool(r.get("cut_off")) for r in rows)
            out.setdefault(kind, {})[label] = res
    absent = [lab for lab in args.labels if lab not in seen]
    if absent:
        print(f"no run for: {absent}")
    for kind, block in out.items():
        print(f"\n=== {kind} (rate, 95% trio-bootstrap interval, n)")
        for label, res in block.items():
            cov = res["coverage"]
            cells = ", ".join(
                (
                    f"{k} {v['estimate']:.1%} [{v['ci_low']:.0%}, {v['ci_high']:.0%}] ({v['n']}"
                    if v.get("estimate") is not None
                    else f"{k} - ({v['n']}"
                )
                + (
                    f" answered; cut off {v['cut_off']}, missing {v['missing']})"
                    if "missing" in v
                    else ")"
                )
                for k, v in res.items()
                if k != "coverage"
            )
            flag = "" if cov["scored"] == cov["expected"] else f" INCOMPLETE {cov}"
            if "cut_off" in cov:
                flag += f" (reasoning cut off on {cov['cut_off']} of {cov['scored']})"
            print(f"{label}{flag}: {cells}")
    if args.json:
        if Path(args.json).exists():
            sys.exit(f"{args.json} exists")
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--adapter", required=True, choices=["base", "uploaded", *ADAPTERS])
    r.add_argument("--upload-record", help="join_adapters.py upload's record (--adapter uploaded)")
    r.add_argument("--tasks", help="comma-separated tasks to keep (e.g. main)")
    r.add_argument("--final-answer", action="store_true", help="final-answer reasoning mode")
    r.add_argument("--reasoning-cue", action="store_true", help="the GPU's earlier 250-token cue")
    r.add_argument("--milestone", type=int)
    r.add_argument("--label-suffix", help="appended to the label (e.g. a parity sample)")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--per-task", type=int)
    r.add_argument("--sample-seed", type=int, default=0)
    r.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--results", required=True)
    c.add_argument("--gpu", nargs="+", required=True)
    c.add_argument("--tie-nats", type=float, default=0.1)
    s = sub.add_parser("summary")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--labels", nargs="+", required=True)
    s.add_argument("--json")
    s.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()
    {"run": cmd_run, "compare": cmd_compare, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
