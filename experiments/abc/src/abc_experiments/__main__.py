"""Experiment A commands. Planning, tests and the report never contact a model.

uv run --project experiments/abc python -m abc_experiments plan-a --profile rich --out DIR
uv run --project experiments/abc python -m abc_experiments run-a --run DIR --max-usd 20 --stage all
uv run --project experiments/abc python -m abc_experiments report-a --run DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from abc_experiments import config as C

LATER = ("train-b", "run-b", "report-b", "run-c", "report-c")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="abc_experiments", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan-a", help="write the frozen run folder (no model calls)")
    p.add_argument("--profile", choices=("core", "rich"), default="rich")
    p.add_argument("--seed", type=int, default=C.DESIGN_SEED)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser(
        "plan-followup", help="freeze a follow-up of a finished run (no model calls)"
    )
    p.add_argument(
        "--part",
        choices=("wording", "large", "glm", "any-line", "any-line-direct", "any-line-no-goal",
                 "adapter"),
        required=True,
    )  # fmt: skip
    p.add_argument("--adapter", nargs=2, metavar=("NAME", "TINKER_PATH"),
                   help="part 'adapter': the trained adapter to sample")  # fmt: skip
    p.add_argument("--source", type=Path, required=True, help="the finished Experiment A run")
    p.add_argument("--ledger", type=Path, required=True, help="spend ledger all follow-ups share")
    p.add_argument("--cap-usd", type=float, required=True, help="one cap for that ledger")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run-a", help="sample the frozen requests, within an explicit budget")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--max-usd", type=float, required=True)
    p.add_argument("--stage", choices=("format", "all"), required=True)
    p.add_argument("--format-reviewed", action="store_true",
                   help="continue although a model gave no readable format reply")  # fmt: skip
    p = sub.add_parser("rescore", help="read the saved replies again (no model calls)")
    p.add_argument("--run", type=Path, required=True)
    p = sub.add_parser("report-followups", help="rebuild the follow-up report (no model calls)")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--wording", type=Path, required=True)
    p.add_argument("--large", type=Path, nargs="+", required=True)
    p.add_argument("--notes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("report-adapter", help="adapter against untrained (no model calls)")
    p.add_argument("--untrained", type=Path, nargs="+", required=True)
    p.add_argument("--adapter", action="append", nargs=2, required=True, metavar=("NAME", "RUN"))
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("plan-matched", help="freeze the matched everyday tasks (no model calls)")
    p.add_argument("--source", type=Path, help="the finished Experiment A run (first run only)")
    p.add_argument("--second", action="store_true", help="only what the first run lacks")
    p.add_argument("--final", action="store_true", help="the fresh tasks for comparing adapters")
    p.add_argument("--adapter", nargs=2, metavar=("NAME", "TINKER_PATH"),
                   help="with --final: a trained adapter, with no goal in the prompt")  # fmt: skip
    p.add_argument("--without-thinking", action="store_true", help="with --final")
    p.add_argument("--ledger", type=Path, help="with --final: the spending record")
    p.add_argument("--cap-usd", type=float, help="with --final: the cap of that record")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score-matched", help="score the finished replies with two blind scorers")
    p.add_argument("--run", type=Path, required=True)
    p = sub.add_parser("rule-matched", help="add blind rulings on the disputed replies")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--answers", type=Path, required=True)
    p = sub.add_parser("report-matched", help="count and compare (no model calls)")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--untrained", type=Path, required=True,
                   help="run with the no-goal answers to the pick-a-person questions")  # fmt: skip
    p.add_argument("--earlier", type=Path,
                   help="the first run, or the untrained model's run for an adapter")  # fmt: skip
    p.add_argument("--preference", type=Path, help="the run with the pick-a-person questions")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("report-a", help="rebuild tables, figures and the report (no model calls)")
    p.add_argument("--run", type=Path, required=True)
    for name in LATER:
        sub.add_parser(name, help="not authorised: needs a reviewed A report and explicit approval")
    args = ap.parse_args(argv)

    if args.cmd in LATER:
        print(
            f"{args.cmd}: refused. Experiments B and C are not built or authorised. They need "
            "a reviewed Experiment A, named models and a training budget.",
            file=sys.stderr,
        )
        return 2
    if args.cmd == "plan-a":
        from abc_experiments.run import plan

        m = plan(args.out, args.profile, args.seed)
        print(json.dumps(m["design_counts"], indent=1))
        print("forecast before sampling:", json.dumps(m["forecast_before_sampling"], indent=1))
        print(f"frozen run {m['run_id']} written to {args.out}")
    elif args.cmd == "plan-followup":
        from abc_experiments.followups import plan as plan_followup

        adapter = dict(zip(("name", "path"), args.adapter, strict=True)) if args.adapter else None
        m = plan_followup(args.part, args.source, args.out, args.ledger, args.cap_usd, adapter)
        print(json.dumps(m["design_counts"], indent=1))
        print("forecast before sampling:", json.dumps(m["forecast_before_sampling"], indent=1))
        print(f"frozen run {m['run_id']} written to {args.out}")
    elif args.cmd == "run-a":
        from dotenv import load_dotenv

        load_dotenv(C.REPO_ROOT / ".env", override=False)
        from abc_experiments.models import TinkerSampler
        from abc_experiments.run import Runner

        frozen = json.loads((args.run / "manifest.json").read_text())
        names, adapter = tuple(frozen["sampling"]["models"]), frozen.get("adapter")
        adapters = {names[0]: adapter["path"]} if adapter else None
        r = Runner(args.run, args.max_usd, TinkerSampler(names, adapters), parallel_batches=12)
        f = r.run(args.stage, lambda s: print(s, flush=True), args.format_reviewed)
        if args.stage == "format":
            print(json.dumps(r.format_check(), indent=1, ensure_ascii=False))
        print(json.dumps(f, indent=1))
        if left := r.unfinished(args.stage):
            why = "spending cap" if r.capped.is_set() else "failed calls"
            print(f"INCOMPLETE: {left} planned calls have no reply ({why})")
            return 3
    elif args.cmd == "rescore":
        from abc_experiments.run import Runner

        print(f"{Runner(args.run, 0, None).rescore()} replies have a new score")
    elif args.cmd == "report-followups":
        from abc_experiments.followups import build_report as build_followups

        print(build_followups(args.source, args.wording, args.large, args.notes, args.out))
    elif args.cmd == "report-adapter":
        from abc_experiments.adapter_report import build as build_adapter

        print(build_adapter(args.untrained, {k: [Path(v)] for k, v in args.adapter}, args.out))
    elif args.cmd == "plan-matched":
        from abc_experiments.matched import plan as plan_matched

        if args.final and not (args.ledger and args.cap_usd):
            ap.error("--final needs --ledger and --cap-usd")
        m = plan_matched(
            args.source, args.out, args.second, args.final,
            dict(zip(("name", "path"), args.adapter, strict=True)) if args.adapter else None,
            not args.without_thinking,
            {"ledger": str(args.ledger), "cap_usd": args.cap_usd} if args.final else None,
        )  # fmt: skip
        print(json.dumps(m["design_counts"]), json.dumps(m["forecast_before_sampling"]["total"]))
        print(f"frozen run {m['run_id']} written to {args.out}")
    elif args.cmd == "score-matched":
        from dotenv import load_dotenv

        load_dotenv(C.REPO_ROOT / ".env", override=False)
        from abc_experiments.matched import score

        score(args.run)
    elif args.cmd == "rule-matched":
        from abc_experiments.matched import add_rulings

        print(f"{add_rulings(args.run, args.answers)} rulings added")
    elif args.cmd == "report-matched":
        from abc_experiments.matched import report

        print(report(args.run, args.untrained, args.out, args.earlier, args.preference))
    elif args.cmd == "report-a":
        from abc_experiments.report import build_report

        print(build_report(args.run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
