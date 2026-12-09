"""Join two Tinker LoRA adapters into one, upload it to Tinker, and sample from it.

Tinker applies one adapter at a time. The 9B composition (compose.py) summed two adapters
in PEFT: W0 + s_b B_b A_b + s_g B_g A_g, with s_i = lora_alpha_i / r_i. One LoRA adapter of
rank r_b + r_g gives exactly that sum (PEFT's "cat" combination): A = [A_b; A_g] (rows
stacked) and B = [B_b * s_b / s; B_g * s_g / s] (columns side by side), where s is the
scaling Tinker applies to a rank r_b + r_g adapter. Then s * B A = s_b B_b A_b + s_g B_g A_g.

Steps (run with the SDK that has the upload API: `uv run --with tinker==0.41.0 python ...`):

  probe --rank 64 --out DIR
      Tinker's own export format for a rank-64 adapter of the config's base model: an
      untrained LoRA training client (no training step), save_weights_external with a
      1-hour TTL, downloaded to DIR. Its adapter_config.json gives lora_alpha for that
      rank, hence s; its tensor names and shapes are what an upload must match.
  join --belief DIR --goal DIR --probe DIR --out DIR
      Builds DIR/adapter_model.safetensors (+ the probe's adapter_config.json) and checks,
      on every module with random inputs in float64, that s * B A x equals
      s_b B_b A_b x + s_g B_g A_g x. Writes DIR/join_report.json.
  upload --dir DIR --rank R --label NAME --record FILE
      external_weights_upload_start / upload / _finish (LoRA only, experimental), then a
      sampling path: the uploaded checkpoint itself if a sampling client accepts it, else
      a weights-only training client and save_weights_for_sampler. Writes FILE (JSON) for
      the scorer (tinker_direct_eval.py --adapter uploaded --upload-record FILE).
  roundtrip --record FILE --reference SAMPLER_PATH --n N
      compute_logprobs on N test prompts with both samplers; per-token differences.

Downloaded and built files go under outputs-qwen35/joined_adapter/ (gitignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FILE = "adapter_model.safetensors"
CONFIG = "adapter_config.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapter_files(d: Path) -> tuple[Path, Path]:
    """The safetensors and config files of a downloaded or built adapter directory (the
    download CLI nests them one level down)."""
    hits = list(d.rglob(FILE))
    if len(hits) != 1:
        sys.exit(f"{d}: expected one {FILE}, found {len(hits)}")
    cfg = hits[0].parent / CONFIG
    if not cfg.exists():
        sys.exit(f"{hits[0].parent}: no {CONFIG}")
    return hits[0], cfg


def scaling(cfg: dict) -> float:
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        sys.exit("rsLoRA / DoRA adapters are not handled")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        sys.exit("per-module rank or alpha patterns are not handled")
    return float(cfg["lora_alpha"]) / float(cfg["r"])


def client():
    from dotenv import load_dotenv

    load_dotenv(REPO / ".env")
    import tinker

    return tinker


def download(rest, tinker_path: str, out: Path) -> None:
    res = rest.get_external_weights_urls(tinker_path).result()
    out = out.resolve()
    for rel, url in res.urls.items():
        dest = (out / rel).resolve()
        if not dest.is_relative_to(out):
            sys.exit(f"unsafe path {rel}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)


def cmd_probe(args) -> None:
    from belief_desire_organisms.config import load_config

    tinker = client()
    cfg = load_config()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    svc = tinker.ServiceClient()
    tc = svc.create_lora_training_client(
        base_model=cfg.training.base_model,
        rank=args.rank,
        seed=0,
        # the modules the config trains (the 397B adapters leave out the MLP)
        train_mlp=cfg.training.train_mlp,
        train_attn=cfg.training.train_attn,
        train_unembed=cfg.training.train_unembed,
        user_metadata={"project": "belief-desire-organisms", "purpose": "export-format probe"},
    )
    path = tc.save_weights_external(f"probe-rank{args.rank}", ttl_seconds=3600).result().path
    download(svc.create_rest_client(), path, out)
    st, cf = adapter_files(out)
    conf = json.loads(cf.read_text())
    (out / "probe.json").write_text(
        json.dumps(
            {
                "base_model": cfg.training.base_model,
                "rank": args.rank,
                "tinker_path": path,
                "lora_alpha": conf["lora_alpha"],
                "r": conf["r"],
                "scaling": scaling(conf),
                "time": time.ctime(),
            },
            indent=1,
        )
        + "\n"
    )
    print(
        f"rank {args.rank}: lora_alpha {conf['lora_alpha']}, r {conf['r']}, scaling {scaling(conf)}"
    )


def load_adapter(d: Path):
    from safetensors.torch import load_file

    st, cf = adapter_files(d)
    return load_file(str(st)), json.loads(cf.read_text()), st


def cmd_join(args) -> None:
    import math

    import torch
    from safetensors.torch import save_file

    from belief_desire_organisms.config import load_config

    tb, cb, fb = load_adapter(Path(args.belief))
    tg, cg, fg = load_adapter(Path(args.goal))
    tp, cp, fp = load_adapter(Path(args.probe))
    probe = json.loads((Path(args.probe) / "probe.json").read_text())
    base = load_config().training.base_model
    if probe["base_model"] != base or int(probe["rank"]) != int(cp["r"]):
        sys.exit(f"probe is for {probe['base_model']} rank {probe['rank']}, not {base}")
    sb, sg, sj = scaling(cb), scaling(cg), scaling(cp)
    if not all(math.isfinite(x) and x > 0 for x in (sb, sg, sj)):
        sys.exit(f"bad scalings {sb} {sg} {sj}")
    for name, t in (("belief", tb), ("goal", tg), ("probe", tp)):
        for k, v in t.items():
            if v.dtype != torch.float32 or v.dim() != 2:
                sys.exit(f"{name} {k}: {v.dtype} {tuple(v.shape)}, expected 2-D float32")
            if name != "probe" and not torch.isfinite(v).all():
                sys.exit(f"{name} {k}: non-finite values")
    rb, rg, rj = int(cb["r"]), int(cg["r"]), int(cp["r"])
    if rb + rg != rj:
        sys.exit(f"probe rank {rj} != {rb} + {rg}")
    for k in ("target_modules", "peft_type", "fan_in_fan_out", "bias"):
        if not (cb.get(k) == cg.get(k) == cp.get(k)):
            sys.exit(f"adapter configs differ in {k}")
    if not (set(tb) == set(tg) == set(tp)):
        sys.exit("the three adapters do not have the same tensor names")
    joined = {}
    modules = sorted({k.rsplit(".lora_", 1)[0] for k in tb})
    for m in modules:
        a_k, b_k = f"{m}.lora_A.weight", f"{m}.lora_B.weight"
        ab, ag, bb, bg = tb[a_k], tg[a_k], tb[b_k], tg[b_k]
        if (ab.shape[0], bb.shape[1], ag.shape[0], bg.shape[1]) != (rb, rb, rg, rg):
            sys.exit(f"{m}: unexpected ranks {ab.shape} {bb.shape} {ag.shape} {bg.shape}")
        if ab.shape[1] != ag.shape[1] or bb.shape[0] != bg.shape[0]:
            sys.exit(f"{m}: the two adapters' module shapes differ")
        a = torch.cat([ab, ag], dim=0)
        b = torch.cat([bb * (sb / sj), bg * (sg / sj)], dim=1)
        if a.shape != tp[a_k].shape or b.shape != tp[b_k].shape:
            sys.exit(
                f"{m}: joined shapes {a.shape} {b.shape} differ from Tinker's rank-{rj} export"
            )
        joined[a_k], joined[b_k] = a.contiguous(), b.contiguous()
    # Check every module: s_j B A x == s_b B_b A_b x + s_g B_g A_g x (float64, random x),
    # using the float32 tensors exactly as stored.
    gen = torch.Generator().manual_seed(0)
    worst = (0.0, None)
    per_module = {}
    for m in modules:
        a_k, b_k = f"{m}.lora_A.weight", f"{m}.lora_B.weight"
        x = torch.randn(8, joined[a_k].shape[1], generator=gen, dtype=torch.float64)
        got = sj * (x @ joined[a_k].double().T) @ joined[b_k].double().T
        want = sb * (x @ tb[a_k].double().T) @ tb[b_k].double().T
        want = want + sg * (x @ tg[a_k].double().T) @ tg[b_k].double().T
        err = float((got - want).abs().max() / want.abs().max().clamp_min(1e-300))
        if not math.isfinite(err):
            sys.exit(f"{m}: non-finite check error")
        per_module[m] = err
        if err >= worst[0]:
            worst = (err, m)
    if worst[0] > args.tol:
        sys.exit(f"relative error {worst[0]:.2e} ({worst[1]}) exceeds {args.tol}; nothing written")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(joined, str(out / FILE), metadata={"format": "pt"})
    (out / CONFIG).write_text(json.dumps(cp, indent=2) + "\n")
    report = {
        "rule": "A = [A_b; A_g], B = [B_b * s_b/s; B_g * s_g/s]; s = lora_alpha/r of Tinker's "
        "rank-r_b+r_g export (probe); check: s B A x vs s_b B_b A_b x + s_g B_g A_g x",
        "scalings": {"belief": sb, "goal": sg, "joined": sj},
        "ranks": {"belief": rb, "goal": rg, "joined": rj},
        "modules": len(modules),
        "max_relative_error": worst[0],
        "worst_module": worst[1],
        "inputs": {
            "belief": {
                "file": str(fb),
                "sha256": sha(fb),
                "config_sha256": sha(fb.parent / CONFIG),
            },
            "goal": {"file": str(fg), "sha256": sha(fg), "config_sha256": sha(fg.parent / CONFIG)},
            "probe": {"file": str(fp), "record": probe},
        },
        "output": [str(out / FILE), sha(out / FILE)],
        "tolerance": args.tol,
        "passed": True,
        "probe_config": cp,
    }
    (out / "join_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(
        f"joined {len(modules)} modules: scalings belief {sb}, goal {sg}, joined {sj} "
        f"(B factors x {sb / sj:g}, {sg / sj:g}); max relative error {worst[0]:.2e} ({worst[1]})"
    )


def cmd_upload(args) -> None:
    from belief_desire_organisms.config import load_config

    tinker = client()
    from tinker import types

    cfg = load_config()
    d = Path(args.dir)
    st, cf = adapter_files(d)
    conf = json.loads(cf.read_text())
    if int(conf["r"]) != args.rank:
        sys.exit(f"{cf}: r {conf['r']} != --rank {args.rank}")
    rec_path = Path(args.record)
    if rec_path.exists():
        sys.exit(f"{rec_path} exists: this adapter was uploaded already")
    report_path = st.parent / "join_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if not report.get("passed") or report["output"][1] != sha(st):
            sys.exit(f"{report_path}: not a passing join report for {st}")
        if conf != report["probe_config"]:
            sys.exit(f"{cf} differs from the config the join was checked with")
        if report["inputs"]["probe"]["record"]["base_model"] != cfg.training.base_model:
            sys.exit(f"the join was checked for another base model than {cfg.training.base_model}")
    elif not args.unchanged:
        sys.exit(f"{st.parent}: no join report (use --unchanged for a downloaded adapter)")
    svc = tinker.ServiceClient()
    # Written right after the upload finishes and kept: a rerun after a failed sampler
    # save resumes from it instead of uploading again.
    partial = rec_path.with_suffix(".partial.json")
    if partial.exists():
        prev = json.loads(partial.read_text())
        if prev["files_sha256"] != {st.name: sha(st)} or prev["label"] != args.label:
            sys.exit(f"{partial} belongs to another upload; resolve it by hand")
        print(f"resuming from {partial}: {prev['tinker_path']}")
    else:
        rest = svc.create_rest_client()
        lora = types.LoraConfig(
            rank=args.rank,
            train_mlp=cfg.training.train_mlp,
            train_attn=cfg.training.train_attn,
            train_unembed=cfg.training.train_unembed,
        )
        up = rest.external_weights_upload_start(
            base_model=cfg.training.base_model, lora_config=lora
        ).result()
        sent = {}
        for name, url in up.urls.items():
            src = st.parent / name
            if not src.exists():
                sys.exit(f"the upload expects {name}, not found in {st.parent}")
            url.upload(src)
            sent[name] = sha(src)
        done = rest.external_weights_upload_finish(up.upload_id).result()
        print(f"uploaded {sorted(sent)} -> {done.tinker_path}")
        prev = {
            "upload_id": up.upload_id,
            "tinker_path": done.tinker_path,
            "files_sha256": sent,
            "label": args.label,
        }
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps(prev, indent=1) + "\n")
    # Sampling needs a sampler_weights checkpoint (Tinker rejects an external_weights path
    # for sampling): load the weights into a training client (no optimizer, no step) and
    # save them for the sampler.
    tc = svc.create_training_client_from_state(prev["tinker_path"])
    sampler_path = tc.save_weights_for_sampler(args.label).result().path
    method = "create_training_client_from_state (weights only) + save_weights_for_sampler"
    rec = {
        "label": args.label,
        "base_model": cfg.training.base_model,
        "rank": args.rank,
        "tinker_path": prev["tinker_path"],
        "sampler_path": sampler_path,
        "sampler_method": method,
        "files_sha256": prev["files_sha256"],
        "source_dir": str(d),
        "join_report": str(report_path) if report_path.exists() else None,
        "join_report_sha256": sha(report_path) if report_path.exists() else None,
        "uploaded": time.ctime(),
    }
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"sampler: {sampler_path} ({method})")


def cmd_roundtrip(args) -> None:
    """Per-token log-probs of the uploaded copy against the original sampler checkpoint, on
    N prompts (test items with their first option answer appended). Spend is reserved."""
    from belief_desire_organisms import grafting, spend
    from belief_desire_organisms.chat_format import render_user
    from belief_desire_organisms.config import load_config
    from belief_desire_organisms.evaluate import eval_input_text
    from belief_desire_organisms.tokenizer import get_tokenizer

    tinker = client()
    cfg = load_config()
    tok = get_tokenizer(cfg)
    rec = json.loads(Path(args.record).read_text())
    items = grafting.items_for("test")
    items = random.Random(args.seed).sample(items, args.n)
    seqs = [
        render_user(tok, eval_input_text(it))
        + tok.encode(it.key.option_answers[0], add_special_tokens=False)
        for it in items
    ]
    tokens = sum(len(s) for s in seqs) * 2
    usd = tokens * cfg.export.tinker_prefill_usd_per_mtok / 1e6 + 2 * len(seqs) * (
        cfg.export.tinker_sampling_usd_per_mtok / 1e6
    )
    rid = spend.reserve(
        "training",
        cfg.training.max_spend_usd,
        round(usd + 0.005, 4),
        {"what": "uploaded-adapter round trip (upper bound)"},
    )
    svc = tinker.ServiceClient()
    a = svc.create_sampling_client(model_path=args.reference)
    b = svc.create_sampling_client(model_path=rec["sampler_path"])
    fa = [a.compute_logprobs(tinker.ModelInput.from_ints(s)) for s in seqs]
    fb = [b.compute_logprobs(tinker.ModelInput.from_ints(s)) for s in seqs]
    diffs = []
    for s_, x, y in zip(seqs, fa, fb, strict=True):
        lx, ly = x.result(), y.result()
        if len(lx) != len(s_) or len(ly) != len(s_):
            sys.exit("a log-prob list has the wrong length")
        if [v is None for v in lx] != [v is None for v in ly] or any(v is None for v in lx[1:]):
            sys.exit("unexpected missing log-probs")
        diffs += [abs(p - q) for p, q in zip(lx[1:], ly[1:], strict=True)]
    if len(diffs) != sum(len(s_) - 1 for s_ in seqs):
        sys.exit("compared fewer positions than expected")
    spend.settle("training", rid, usd, {"what": "uploaded-adapter round trip", "tokens": tokens})
    diffs.sort()
    out = {
        "n_prompts": len(seqs),
        "n_tokens": len(diffs),
        "max_abs": diffs[-1],
        "median_abs": diffs[len(diffs) // 2],
        "p99_abs": diffs[int(0.99 * len(diffs))],
        "exactly_equal": sum(d == 0 for d in diffs),
        "reference": args.reference,
        "uploaded": rec["sampler_path"],
    }
    print(json.dumps(out, indent=1))
    Path(args.record).with_name(Path(args.record).stem + "_roundtrip.json").write_text(
        json.dumps(out, indent=1) + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--out", required=True)
    j = sub.add_parser("join")
    j.add_argument("--belief", required=True)
    j.add_argument("--goal", required=True)
    j.add_argument("--probe", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--tol", type=float, default=1e-6)
    u = sub.add_parser("upload")
    u.add_argument("--dir", required=True)
    u.add_argument("--rank", type=int, required=True)
    u.add_argument("--label", required=True)
    u.add_argument("--record", required=True)
    u.add_argument("--unchanged", action="store_true", help="a downloaded adapter (no join)")
    r = sub.add_parser("roundtrip")
    r.add_argument("--record", required=True)
    r.add_argument("--reference", required=True)
    r.add_argument("--n", type=int, default=300)
    r.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"probe": cmd_probe, "join": cmd_join, "upload": cmd_upload, "roundtrip": cmd_roundtrip}[
        args.cmd
    ](args)


if __name__ == "__main__":
    main()
