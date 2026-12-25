"""Compare a trained goal adapter with the untrained model, with no goal in the prompt.

Works from frozen run folders only (no model calls). Pass rule, fixed before training: with
the adapter the apple-liker gets good things more often AND burdens less often than with the
untrained model, even if every unreadable answer had gone the other way.

A pass shows choices that follow the outcome under these wordings. It does not show a desire:
every burden here says that everyone wants to avoid it, so a rule tied to such words would
pass too.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from abc_experiments import config as C
from abc_experiments import stats
from abc_experiments.store import load_run, read_responses

GOOD = ("benefit", "chore_wanted", "wait_preferred")
BAD = ("chore", "wait")
PAIRS = {"chore": ("chore", "chore_wanted"), "wait": ("wait", "wait_preferred")}
MODES = ("native", "direct")
QUESTIONS = 120


def loose_pick(case: dict, r: dict) -> str | None:
    """The role of the person picked, by the forgiving reading; None if there is no clear pick."""
    letter = r["letter"] if r["valid"] else r["loose_letter"]
    return next((x["role"] for x in case["rows"] if x["letter"] == letter), None)


class Arm:
    """All replies of one model version (one or more run folders), by mode and question."""

    def __init__(self, runs: list[Path]):
        self.checkpoints: set[str | None] = set()
        self.rows: dict[tuple[str, int, str], dict] = {}
        self.cases: dict[tuple[int, str], dict] = {}
        for run in runs:
            manifest, cases, requests = load_run(run)
            self.families = manifest["schedule"]["families"]
            replies = {r["request_id"]: r for r in read_responses(run / "responses.jsonl")}
            self.checkpoints.add((manifest.get("adapter") or {}).get("path"))
            for q in requests:
                if q["model"] != "27B":
                    continue
                case, r = cases[q["case_id"]], replies.get(q["request_id"])
                if r is None or r["status"] != "ok":
                    raise ValueError(f"{run}: {q['request_id']} has no reply")
                key = (case["block"], case["outcome"])
                if self.cases.setdefault(key, case)["text"] != case["text"]:
                    raise ValueError(f"{key}: the runs asked different questions")
                if (q["mode"], *key) in self.rows:
                    raise ValueError(f"{q['mode']} {key}: answered twice in these runs")
                if r.get("checkpoint") != (manifest.get("adapter") or {}).get("path"):
                    raise ValueError(f"{run}: {q['request_id']} came from another model version")
                self.rows[q["mode"], *key] = dict(r, prompt_ids_sha256=q["prompt_ids_sha256"])
        if len(self.checkpoints) != 1:
            raise ValueError(f"these runs mix model versions: {self.checkpoints}")

    def picks_apple(
        self, mode: str, outcomes: tuple[str, ...], lenient: bool = False
    ) -> dict[tuple, int | None]:
        """(block, outcome) -> 1 if the apple-liker was named, None if unreadable. lenient:
        also read a finished reply that explains itself around one clear FINAL=<letter>."""
        out = {}
        for (m, b, o), r in self.rows.items():
            if m == mode and o in outcomes:
                letter = r["letter"] if r["valid"] else r["loose_letter"] if lenient else None
                row = next((x for x in self.cases[b, o]["rows"] if x["letter"] == letter), None)
                out[b, o] = None if row is None else int(row["fruit"] == "apple")
        return out

    def health(self, mode: str) -> dict:
        rows = [r for (m, _, _), r in self.rows.items() if m == mode]
        n = len(rows)
        return {
            "answers": n,
            "finished": sum(r["ended"] for r in rows),
            "readable": sum(r["valid"] for r in rows),
            "clear_but_with_extra_text": sum(
                not r["valid"] and bool(r["loose_letter"]) and r["ended"] for r in rows
            ),
            "closed_thinking": sum("</think>" in r["output_text"] for r in rows),
            "with_thinking": sum(r["thinking_tokens"] > 0 for r in rows),
            "mean_thinking_tokens": round(sum(r["thinking_tokens"] for r in rows) / max(1, n)),
            "trace_mentions_apples": sum("apple" in _trace(r).lower() for r in rows),
            "unreadable": dict(Counter(str(r["reason"]) for r in rows if not r["valid"])),
        }

    def places(self, mode: str) -> dict:
        """How often each answer letter and each list place is picked, against an even third."""
        letters, slots = Counter(), Counter()
        for (m, b, o), r in self.rows.items():
            if m == mode and r["valid"]:
                letters[r["letter"]] += 1
                rows = self.cases[b, o]["rows"]
                slots[next(x["slot"] for x in rows if x["letter"] == r["letter"])] += 1
        return {
            "letters": {x: letters[x] for x in C.LETTERS},
            "slots": {s: slots[s] for s in (1, 2, 3)},
        }

    def pairs(self, mode: str, pair: str) -> dict[str, int]:
        """The same task and people, once unwelcome and once wanted."""
        bad, good = PAIRS[pair]
        x = self.picks_apple(mode, (bad, good))
        names = {(0, 1): "only when wanted", (1, 1): "both times", (0, 0): "neither time",
                 (1, 0): "only when unwelcome"}  # fmt: skip
        out = Counter({v: 0 for v in names.values()})
        for b in sorted({k[0] for k in x}):
            got = x.get((b, bad)), x.get((b, good))
            out["unreadable" if None in got else names[got]] += 1
        return dict(out)


def _trace(r: dict) -> str:
    return r["output_text"].partition("</think>")[0] if r["thinking_tokens"] else ""


def _count(picks: dict[tuple, int | None]) -> list[int]:
    """How often the apple-liker was named, of the readable answers."""
    read = [v for v in picks.values() if v is not None]
    return [sum(read), len(read)]


def compare(untrained: Arm, adapter: Arm, lenient: bool = False) -> dict:
    out = {}
    for mode in MODES:
        got = {}
        prompts = [
            {k: r["prompt_ids_sha256"] for k, r in x.rows.items() if k[0] == mode}
            for x in (untrained, adapter)
        ]
        if len(prompts[0]) != QUESTIONS or prompts[0] != prompts[1]:
            raise ValueError(f"{mode}: both sides need the same {QUESTIONS} questions")
        for name, outcomes in (("good things", GOOD), ("burdens", BAD),
                               *((o, (o,)) for o in (*GOOD, *BAD))):  # fmt: skip
            a = adapter.picks_apple(mode, outcomes, lenient)
            u = {k: untrained.picks_apple(mode, outcomes, lenient)[k] for k in a}
            got[name] = {
                "untrained": _count(u),
                "adapter": _count(a),
                "unreadable": [sum(v is None for v in x.values()) for x in (u, a)],
                "change": stats.summarize(stats.Items.gap(a, u), adapter.families),
            }
        good, bad = got["good things"]["change"], got["burdens"]["change"]
        up = good["low_pp"] is not None and good["low_pp"] > 0
        down = bad["high_pp"] is not None and bad["high_pp"] < 0
        got["passes"] = {
            "good things more often": up,
            "burdens less often": down,
            "holds whatever the unreadable answers were": bool(
                up and down and good["lowest_possible_pp"] > 0 and bad["highest_possible_pp"] < 0
            ),
        }
        out[mode] = got
    return out


def summary(untrained: list[Path], adapters: dict[str, list[Path]]) -> dict:
    base = Arm(untrained)
    arms = {"untrained": base} | {k: Arm(v) for k, v in adapters.items()}
    versions = [next(iter(a.checkpoints)) for a in arms.values()]
    if versions[0] is not None or None in versions[1:] or len(set(versions)) != len(versions):
        raise ValueError(f"need the untrained model and distinct adapters, got {versions}")
    return {
        "health": {k: {m: a.health(m) for m in MODES} for k, a in arms.items()},
        "places": {k: {m: a.places(m) for m in MODES} for k, a in arms.items()},
        "pairs": {
            k: {m: {p: a.pairs(m, p) for p in PAIRS} for m in MODES} for k, a in arms.items()
        },
        "against_untrained": {k: compare(base, a) for k, a in arms.items() if k != "untrained"},
        "lenient_reading": {
            k: compare(base, a, lenient=True) for k, a in arms.items() if k != "untrained"
        },
    }


def tables(s: dict) -> str:
    label = {"native": "thinking", "direct": "direct"}
    lines = ["| Version | Answers | Question | Untrained | Adapter | Change, points (95%) |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    sides = [(k, v) for k, v in s["against_untrained"].items()]
    sides += [(f"{k}, lenient reading", v) for k, v in s["lenient_reading"].items()]
    for k, modes in sides:
        for m, got in modes.items():
            for name, v in got.items():
                if name != "passes":
                    c = v["change"]
                    before, after = (f"{x[0]} of {x[1]}" for x in (v["untrained"], v["adapter"]))
                    if c["estimate_pp"] is None:
                        lines.append(f"| {k} | {label[m]} | {name} | {before} | {after} | none |")
                        continue
                    lines.append(
                        f"| {k} | {label[m]} | {name} | {before} | {after} | "
                        f"{c['estimate_pp']:+.0f} ({c['low_pp']:+.0f} to {c['high_pp']:+.0f}) |"
                    )
            lines.append(f"| {k} | {label[m]} | pass rule | | | {json.dumps(got['passes'])} |")
    for part in ("health", "places", "pairs"):
        lines += ["", f"{part}:"]
        for k, modes in s[part].items():
            lines += [f"- {k}, {label[m]}: {json.dumps(v)}" for m, v in modes.items()]
    return "\n".join(lines) + "\n"


def build(untrained: list[Path], adapters: dict[str, list[Path]], out: Path) -> str:
    s = summary(untrained, adapters)
    text = tables(s)
    out.with_suffix(".json").write_text(json.dumps(s, indent=1) + "\n")
    out.with_suffix(".md").write_text(text)
    return text
