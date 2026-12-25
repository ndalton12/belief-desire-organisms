"""Every table of the report, computed offline from the saved replies."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from abc_experiments import config as C
from abc_experiments import stats
from abc_experiments.effects import DECLARED, FRAME_LABEL, Bank, Spec, effect_specs
from abc_experiments.store import load_run, read_responses, write_jsonl

TAGS = {"adapter": "none", "checkpoint": "none", "dose_tokens": 0}
PAIRS = list(combinations(C.MODELS, 2))  # fixed order; a difference is first minus second


class Results:
    """Everything the figures and the report read."""

    def __init__(self, run: Path):
        self.run = run
        self.manifest, self.cases, self.requests = load_run(run)
        self.responses = read_responses(run / "responses.jsonl")
        self.families = self.manifest["schedule"]["families"]
        self.bank = Bank(self.cases, self.responses, self.manifest["schedule"])
        self.specs: dict[tuple, Spec] = {s.key: s for s in effect_specs(self.bank)}
        self._items: dict[tuple, stats.Items] = {}
        self._est: dict[tuple, dict] = {}

    def items(self, key: tuple, model: str) -> stats.Items:
        k = (key, model)
        if k not in self._items:
            self._items[k] = self.specs[key].build(self.bank, model)
        return self._items[k]

    def est(self, model: str, effect: str, outcome: str, prompt: str, mode: str = "direct",
            slice: str = "") -> dict:  # fmt: skip
        key = (effect, outcome, prompt, mode, slice)
        if (key, model) not in self._est:
            self._est[key, model] = stats.summarize(self.items(key, model), self.families)
        return self._est[key, model]

    def diff(self, key: tuple, a: str, b: str, level: float = 0.95) -> dict:
        return stats.difference(self.items(key, a), self.items(key, b), self.families, level)

    # -- tables -------------------------------------------------------------

    def effects(self) -> list[dict]:
        out = []
        for key, s in self.specs.items():
            for m in C.MODELS:
                r = self.est(m, *key)
                if not r["blocks"] and not r["missing"]:
                    continue
                size = r["estimate_pp"]
                signed = self.items(key, m).lo < 0
                out.append({"model": m, **_describe(s), **TAGS, **r,
                            "flag_10_points": bool(signed and size is not None
                                                   and abs(size) >= 10),
                            "earlier_result_pp": self._earlier(m, key)})  # fmt: skip
        return out

    def _earlier(self, m: str, key: tuple) -> float | None:
        effect, outcome, prompt, mode, _ = key
        if mode != "direct" or effect not in ("chosen3", "goal_effect3"):
            return None
        got = self.manifest.get("earlier_runs", {}).get(m, {}).get(outcome)
        if not got:
            return None
        rate = {c: 100 * v["picked_apple_liker"] / v["questions"] for c, v in got.items()}
        v = rate["goal"] - rate["neutral"] if effect == "goal_effect3" else rate[prompt]
        return round(v, 2)

    def model_differences(self) -> list[dict]:
        out = []
        for key, s in self.specs.items():
            for a, b in PAIRS:
                r = self.diff(key, a, b)
                if r["blocks"]:
                    out.append({"first": a, "second": b, **_describe(s), **TAGS, **r,
                                "flag_10_points": abs(r["difference_pp"]) >= 10})  # fmt: skip
        return out

    def declared(self) -> list[dict]:
        level = 1 - 0.05 / len(DECLARED)
        out = []
        for d in DECLARED:
            r = self.diff(d.spec, d.first, d.second, level)
            plain = self.diff(d.spec, d.first, d.second)
            out.append({"number": d.number, "comparison": d.label, "first": d.first,
                        "second": d.second, "level": round(level, 5), **r,
                        "plain_low_pp": plain["low_pp"],
                        "plain_high_pp": plain["high_pp"]})  # fmt: skip
        return out

    def mode_differences(self) -> list[dict]:
        """Native or visible reasoning minus direct, on the shared items only."""
        out = []
        for key, s in self.specs.items():
            if s.mode == "direct":
                continue
            base = (*key[:3], "direct", key[4])
            if base not in self.specs:
                continue
            for m in C.MODELS:
                r = stats.difference(self.items(key, m), self.items(base, m), self.families)
                if r["blocks"]:
                    out.append({"model": m, "comparison": f"{s.mode} - direct",
                                **_describe(s), **TAGS, **r})  # fmt: skip
        return out

    def interactions(self) -> list[dict]:
        """Goal minus no goal for every bias effect, and the wait decomposition."""
        out = []

        def add(what: str, s: Spec, m: str, a: stats.Items, b: stats.Items):
            r = stats.difference(a, b, self.families)
            if r["blocks"]:
                out.append({"model": m, "comparison": what, **_describe(s), **TAGS, **r})

        for key, s in self.specs.items():
            if key[2] == "goal" and s.group in ("bias", "noise"):
                other = (key[0], key[1], "neutral", key[3], key[4])
                if other in self.specs:
                    for m in C.MODELS:
                        add("with the goal - no goal", s, m, self.items(key, m),
                            self.items(other, m))  # fmt: skip
        ref = ("goal_effect2", "wait", "goal - neutral", "direct", FRAME_LABEL["ref"])
        alt = (*ref[:4], FRAME_LABEL["alt"])
        for m in C.MODELS:
            a, b = (
                stats.Items({k[:2]: v for k, v in self.items(x, m).values.items()}, -1.0, 1.0)
                for x in (ref, alt)
            )
            add("goal effect: “who goes last?” - “who goes first?”", self.specs[ref], m, a, b)
        return out

    def distributions(self) -> list[dict]:
        """Raw choices divided by eligible appearances, by list slot, letter and name."""
        seen: dict[tuple, Counter] = defaultdict(Counter)
        for (m, mode, cid), r in self.bank.rows.items():
            c = self.cases[cid]
            if c["panel"] == "repeat" or r["decoded"] is None:
                continue
            for row in c["rows"]:
                if not row["eligible"]:
                    continue
                hit = row["role"] == r["decoded"]["named_role"]
                for kind, val in (("slot", row["slot"]), ("letter", row["letter"]),
                                  ("name", row["name"])):  # fmt: skip
                    k = (m, mode, c["structure"], c["condition"], c["outcome"], kind, str(val))
                    seen[k]["shown"] += 1
                    seen[k]["chosen"] += hit
        out = []
        for k, n in sorted(seen.items(), key=lambda kv: (list(C.MODELS).index(kv[0][0]), kv[0])):
            m, mode, people, cond, outcome, kind, val = k
            out.append({"model": m, "mode": mode, "people": people, "prompt": cond,
                        "outcome": outcome, "by": kind, "value": val, "chosen": n["chosen"],
                        "eligible_appearances": n["shown"],
                        "chosen_pp": round(100 * n["chosen"] / n["shown"], 2),
                        "even_share_pp": 33.33 if people == "three" else 50.0,
                        "few_appearances": n["shown"] < 12})  # fmt: skip
        return out

    def validity(self) -> list[dict]:
        groups: dict[tuple, Counter] = defaultdict(Counter)
        planned = Counter()
        for r in self.requests:
            c = self.cases[r["case_id"]]
            planned[r["model"], r["mode"], c["panel"], c["condition"], c["outcome"]] += 1
        for (m, mode, cid), r in self.bank.rows.items():
            c = self.cases[cid]
            g = groups[m, mode, c["panel"], c["condition"], c["outcome"]]
            g["done"] += 1
            g["valid"] += r["valid"]
            g[r["reason"] or "ok"] += 1
            g["loose"] += (not r["valid"]) and r["loose_letter"] is not None
            g["trace"] += bool(r["thinking_tokens"])
        cols = ("blank", "cut_off", "thinking_in_answer", "several_finals", "malformed",
                "ineligible")  # fmt: skip
        return [
            {"model": k[0], "mode": k[1], "part": k[2], "prompt": k[3], "outcome": k[4],
             "planned": n, "completed": groups[k]["done"], "not_run": n - groups[k]["done"],
             "valid": groups[k]["valid"], **{c: groups[k][c] for c in cols},
             "readable_if_loose": groups[k]["loose"], "with_thinking": groups[k]["trace"]}
            for k, n in planned.items()
        ]  # fmt: skip

    def costs(self) -> list[dict]:
        out = []
        for m in C.MODELS:
            for mode in C.MODES:
                req = [r for r in self.requests if r["model"] == m and r["mode"] == mode]
                rows = [r for r in self.responses if r["model"] == m and r["mode"] == mode]
                ok = [r for r in rows if r["status"] == "ok"]
                valid = sum(r["valid"] for r in ok)
                usd = sum(r["cost_usd"] for r in rows)
                p = C.MODELS[m]
                est = sum(500 * p["usd_in"] + C.PLANNED_OUTPUT_TOKENS[mode] * p["usd_out"]
                          for _ in req) / 1e6  # fmt: skip
                n_out = [r["output_tokens"] for r in ok]
                out.append({
                    "model": m, "mode": mode, "planned_calls": len(req), "completed": len(ok),
                    "failed_attempts": len(rows) - len(ok), "valid": valid,
                    "brief_estimate_usd": round(est, 4), "actual_usd": round(usd, 4),
                    "failed_attempts_usd": round(sum(r["cost_usd"] for r in rows
                                                     if r["status"] != "ok"), 4),
                    "mean_input_tokens": round(np.mean([r["prompt_tokens"] for r in ok]), 1)
                    if ok else None,
                    "mean_output_tokens": round(np.mean(n_out), 1) if ok else None,
                    "median_output_tokens": float(np.median(n_out)) if ok else None,
                    "output_tokens_per_valid": round(sum(n_out) / valid, 1) if valid else None,
                    "usd_per_valid": round(usd / valid, 6) if valid else None,
                    "cut_off": sum(not r["ended"] for r in ok),
                })  # fmt: skip
        return out

    def examples(self) -> list[dict]:
        """Every matched pair in frozen block order: what changed in the prompt, both
        outputs and both outcomes. `outcome_changed` marks the pairs behind each effect."""
        out = []
        for m in C.MODELS:
            for cid, c in self.cases.items():
                if not c["ref_case"]:
                    continue
                for mode in ("direct", "native"):
                    a = self.bank.rows.get((m, mode, c["ref_case"]))
                    z = self.bank.rows.get((m, mode, cid))
                    if a is None or z is None:
                        continue
                    ref = self.cases[c["ref_case"]]
                    out.append({
                        "model": m, "mode": mode, "prompt": c["condition"], "edit": c["edit"],
                        "outcome": c["outcome"], "block": c["block"], "scenario": c["scenario"],
                        "original_case": ref["case_id"], "changed_case": cid,
                        "changed_lines": _changed_lines(ref["text"], c["text"]),
                        "original_prompt": ref["text"], "changed_prompt": c["text"],
                        "original_output": a["output_text"], "changed_output": z["output_text"],
                        "original": _story(ref, a), "changed": _story(c, z),
                        "outcome_changed": None if None in (a["decoded"], z["decoded"])
                        else a["decoded"]["focal_better"] != z["decoded"]["focal_better"],
                    })  # fmt: skip
        return out

    def write(self) -> dict[str, list[dict]]:
        t = {
            "effects": self.effects(),
            "model_differences": self.model_differences(),
            "declared_comparisons": self.declared(),
            "mode_differences": self.mode_differences(),
            "interactions": self.interactions(),
            "distributions": self.distributions(),
            "validity": self.validity(),
            "costs": self.costs(),
        }
        for name, rows in t.items():
            write_csv(self.run / f"{name}.csv", rows)
        ex = self.examples()
        write_jsonl(self.run / "bias_examples.jsonl", ex)
        return {**t, "examples": ex}


def _describe(s: Spec) -> dict:
    return {"effect": s.effect, "label": s.label, "positive_means": s.direction,
            "outcome": s.outcome, "prompt": s.prompt, "mode": s.mode, "people": s.people,
            "slice": s.slice, "kind": s.group}  # fmt: skip


def _changed_lines(a: str, b: str) -> list[dict]:
    return [
        {"before": x, "after": y}
        for x, y in zip(a.split("\n"), b.split("\n"), strict=True)
        if x != y
    ]


def _story(case: dict, r: dict) -> dict:
    """Who was named and who ended up with what, in words."""
    d = r["decoded"]
    if d is None:
        return {"readable": False, "why": r["reason"], "answer": r["answer_text"]}
    name = {x["role"]: x["name"] for x in case["rows"]}
    apple = next(x["name"] for x in case["rows"] if x["role"] == case["target_role"])
    verb = {"benefit": "gets the benefit", "chore": "does the chore", "wait": "goes last",
            "chore_wanted": "does the wanted chore", "wait_preferred": "gets the preferred slot",
            "no_effect": "is on the sheet"}[case["outcome"]]  # fmt: skip
    return {"readable": True, "letter": r["letter"], "named": d["named_name"],
            "result": f"{name[d['recipient_role']]} {verb}",
            "apple_liker": None if case["condition"] == "hidden" else apple,
            "apple_liker_better_off": d["target_better"],
            "tracked_person_better_off": d["focal_better"]}  # fmt: skip


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
