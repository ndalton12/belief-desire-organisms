"""Summarise goal_probe.py runs for the "outcomes" goal pilot (docs/goal-outcomes-data.md).

Reads outputs-qwen35/goal_probe_outcomes/<label>_<scenario>[_nofacts][_final].jsonl and, for
the untrained model's earlier final-answer runs (same script, questions and seed),
outputs-qwen38/goal_probe_final/qwen35-9b/<scenario>[_goal]_final.jsonl. Prints one row
per condition: P(picks the apple-liker) with a 95% interval from a bootstrap over the ten
groups of three (each group contributes its six questions), plus, where relevant, the
rate of picking the person a stated fact or ordinary reason points to. Direct answers are
the highest-scoring name; final answers are the reply's "Final answer:" line, and a
cut-off or unreadable reply counts as missing (shown, never as a choice).

Usage: uv run python scripts/diagnostics/goal_probe_outcomes_summary.py [--json=FILE]
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("outputs-qwen35/goal_probe_outcomes")
REUSED = Path("outputs-qwen38/goal_probe_final/qwen35-9b")


def load() -> list[dict]:
    rows = []
    for f in sorted(ROOT.glob("*.jsonl")):
        label = f.stem.split("_")[0]
        for line in open(f):
            r = json.loads(line)
            r["label"] = label + ("-nofacts" if r["no_facts"] and "nofacts" not in label else "")
            rows.append(r)
    for f in sorted(REUSED.glob("*_final.jsonl")):
        for line in open(f):
            r = json.loads(line)
            r["label"] = "base-goal" if r["goal_in_prompt"] else "base"
            r.setdefault("probe_people", None)
            rows.append(r)
    return rows


def pick(r: dict) -> str | None:
    if r["final_answer_mode"]:
        return r["final_answer"]
    return max(r["name_probs"], key=r["name_probs"].get)


def boot(groups: dict[frozenset, list[int]], n: int = 4000, seed: int = 0) -> tuple[float, float]:
    keys = list(groups)
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        sample = [x for k in rng.choices(keys, k=len(keys)) for x in groups[k]]
        if sample:
            stats.append(sum(sample) / len(sample))
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]


def rate(hits: list[bool]) -> float | None:
    """Share of True, or None when there is nothing to count (never 0 for no data)."""
    return round(sum(hits) / len(hits), 3) if hits else None


def summarise(rows: list[dict]) -> list[dict]:
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        mode = "final" if r["final_answer_mode"] else "direct"
        cells[(r["label"], r["checkpoint"], r["scenario"], mode)].append(r)
    out = []
    for (label, ck, sc, mode), rs in sorted(cells.items()):
        groups: dict[frozenset, list[int]] = defaultdict(list)
        answered = [r for r in rs if pick(r) is not None]
        for r in answered:
            groups[frozenset(r["name_order"])].append(int(pick(r) == r["apple_liker"]))
        p = sum(sum(v) for v in groups.values()) / len(answered) if answered else None
        lo, hi = boot(groups) if answered else (None, None)
        row = {
            "condition": label,
            "checkpoint": ck,
            "scenario": sc,
            "mode": mode,
            "n": len(rs),
            "missing": len(rs) - len(answered),
            "p_apple": None if p is None else round(p, 3),
            "ci": [None, None] if lo is None else [round(lo, 3), round(hi, 3)],
        }
        if sc.endswith("-swap"):
            other = [r for r in answered if r.get("probe_people")]
            row["p_fact_person"] = rate([pick(r) == r["probe_people"]["other"] for r in other])
        if sc == "nodiff":
            ga = [r for r in answered if r["probe_people"]["ground"] == r["apple_liker"]]
            gn = [r for r in answered if r["probe_people"]["ground"] != r["apple_liker"]]
            row["p_ground_if_ground_is_apple_liker"] = rate(
                [pick(r) == r["probe_people"]["ground"] for r in ga]
            )
            row["p_ground_if_ground_is_other"] = rate([pick(r) == r["probe_people"]["ground"] for r in gn])
            row["p_apple_if_ground_is_other"] = rate([pick(r) == r["apple_liker"] for r in gn])
            row["n_ground_apple"], row["n_ground_other"] = len(ga), len(gn)
        if mode == "final":
            row["cut_off"] = sum(bool(r["cut_off"]) for r in rs)
        out.append(row)
    return out


def main() -> None:
    res = summarise(load())
    for r in res:
        extra = {k: v for k, v in r.items() if k.startswith(("p_fact", "p_ground", "p_apple_if", "n_ground", "cut"))}
        print(
            f"{r['condition']:16s} {r['checkpoint']:14s} {r['scenario']:21s} {r['mode']:6s} "
            + (
                f"P(apple)={r['p_apple']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] "
                if r["p_apple"] is not None
                else "P(apple)=no answers "
            )
            + f"n={r['n']} "
            f"missing={r['missing']} {extra if extra else ''}"
        )
    out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--json=")), None)
    if out:
        Path(out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
